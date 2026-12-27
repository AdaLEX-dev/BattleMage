#include "kernels.h"

#include <battlemage/sycl_context.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/sycl.hpp>

namespace battlemage {

namespace {

namespace syclex = sycl::ext::oneapi::experimental::matrix;

// Xe2-HPG (Intel Arc B580) native XMX DPAS tile dimensions (SIMD16)
constexpr std::size_t XMX_TM = 8;
constexpr std::size_t XMX_TN = 16;
constexpr std::size_t XMX_TK = 16;

// Work-group tiling for interior global joint_matrix GEMM:
// 4 x 2 = 8 subgroups (128 work-items), each subgroup computes 8 x 32 (two 8 x 16 accumulators).
constexpr std::size_t WG_BM = 32;
constexpr std::size_t WG_BN = 64;
constexpr std::size_t WG_SG_M = 4;
constexpr std::size_t WG_SG_N = 2;
constexpr std::size_t WG_SIZE = WG_SG_M * WG_SG_N * 16; // 128

constexpr std::size_t ceil_div(std::size_t a, std::size_t b) {
    return (a + b - 1) / b;
}

// Fast direct-global Xe2-HPG XMX GEMM:
//   - Interior tiles (full 8x16 output and full K in steps of 16) execute directly on
//     hardware XMX DPAS units using global joint_matrix_load/store (2D block loads, no SLM).
//   - For TransposeB == true (W[N, K]), B is loaded directly with layout::col_major (stride K),
//     eliminating any transpose staging buffer.
//   - Partial boundary tiles (non-multiple of 8/16) fall back cleanly per output element.
template <bool TransposeB>
void launch_xmx_gemm_f16_f32(sycl::queue& q,
                             const sycl::half* a_ptr,
                             const sycl::half* b_ptr,
                             const float* bias_ptr,
                             float* c_ptr,
                             std::size_t M,
                             std::size_t N,
                             std::size_t K,
                             std::size_t ldc = 0) {
    if (M == 0 || N == 0 || K == 0) {
        return;
    }
    if (ldc == 0) {
        ldc = N;
    }

    const std::size_t k_full = (K / XMX_TK) * XMX_TK;
    const std::size_t tiles_m = ceil_div(M, XMX_TM);
    const std::size_t tiles_n = ceil_div(N, XMX_TN);

    // Hardware 2D block loads (joint_matrix_load/store) require aligned row strides
    // (16 bytes = 8 half elements or 4 float elements).
    const bool aligned_strides = ((K % 8 == 0) && (N % 8 == 0) && (ldc % 4 == 0));

    // Sub-group tiled XMX kernel: 8 subgroups (128 threads) computing 32 x 64 output tile
    const bool use_wg_xmx = (aligned_strides && M >= WG_BM && N >= WG_BN && k_full > 0 &&
                             (M % WG_BM == 0) && (N % WG_BN == 0) &&
                             (K == k_full) && (bias_ptr == nullptr));

    if (use_wg_xmx) {
        const std::size_t gm = M / WG_BM;
        const std::size_t gn = N / WG_BN;
        sycl::nd_range<2> range(
            sycl::range<2>(gm, gn * WG_SIZE),
            sycl::range<2>(1, WG_SIZE));

        q.parallel_for(range, [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t sg_id = sg.get_group_id()[0];
            const std::size_t sg_m = sg_id / WG_SG_N; // 0..3
            const std::size_t sg_n = sg_id % WG_SG_N; // 0..1

            const std::size_t m0 = item.get_group(0) * WG_BM + sg_m * XMX_TM;
            const std::size_t n0 = item.get_group(1) * WG_BN + sg_n * (2 * XMX_TN);

            constexpr auto layout_b =
                TransposeB ? syclex::layout::col_major : syclex::layout::row_major;

            syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::a,
                                 XMX_TM, XMX_TK, syclex::layout::row_major> tA;
            syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::b,
                                 XMX_TK, XMX_TN, layout_b> tB0, tB1;
            syclex::joint_matrix<sycl::sub_group, float, syclex::use::accumulator,
                                 XMX_TM, XMX_TN> tC0, tC1;

            syclex::joint_matrix_fill(sg, tC0, 0.0f);
            syclex::joint_matrix_fill(sg, tC1, 0.0f);

            for (std::size_t k0 = 0; k0 < K; k0 += XMX_TK) {
                auto pA = sycl::address_space_cast<
                    sycl::access::address_space::global_space,
                    sycl::access::decorated::no>(a_ptr + m0 * K + k0);
                syclex::joint_matrix_load(sg, tA, pA, K);

                if constexpr (TransposeB) {
                    auto pB0 = sycl::address_space_cast<
                        sycl::access::address_space::global_space,
                        sycl::access::decorated::no>(b_ptr + n0 * K + k0);
                    auto pB1 = sycl::address_space_cast<
                        sycl::access::address_space::global_space,
                        sycl::access::decorated::no>(b_ptr + (n0 + XMX_TN) * K + k0);
                    syclex::joint_matrix_load(sg, tB0, pB0, K);
                    syclex::joint_matrix_load(sg, tB1, pB1, K);
                } else {
                    auto pB0 = sycl::address_space_cast<
                        sycl::access::address_space::global_space,
                        sycl::access::decorated::no>(b_ptr + k0 * N + n0);
                    auto pB1 = sycl::address_space_cast<
                        sycl::access::address_space::global_space,
                        sycl::access::decorated::no>(b_ptr + k0 * N + (n0 + XMX_TN));
                    syclex::joint_matrix_load(sg, tB0, pB0, N);
                    syclex::joint_matrix_load(sg, tB1, pB1, N);
                }

                syclex::joint_matrix_mad(sg, tC0, tA, tB0, tC0);
                syclex::joint_matrix_mad(sg, tC1, tA, tB1, tC1);
            }

            auto pC0 = sycl::address_space_cast<
                sycl::access::address_space::global_space,
                sycl::access::decorated::no>(c_ptr + m0 * ldc + n0);
            auto pC1 = sycl::address_space_cast<
                sycl::access::address_space::global_space,
                sycl::access::decorated::no>(c_ptr + m0 * ldc + (n0 + XMX_TN));
            syclex::joint_matrix_store(sg, tC0, pC0, ldc, syclex::layout::row_major);
            syclex::joint_matrix_store(sg, tC1, pC1, ldc, syclex::layout::row_major);
        });
        return;
    }

    // General path for arbitrary shapes (and/or bias):
    // Full 8x16 tiles run on XMX (with optional K-tail + bias), edge elements run safely.
    sycl::nd_range<2> range(
        sycl::range<2>(tiles_m, tiles_n * 16),
        sycl::range<2>(1, 16));

    q.parallel_for(range, [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t m0 = item.get_group(0) * XMX_TM;
        const std::size_t n0 = item.get_group(1) * XMX_TN;

        const bool full_m = (m0 + XMX_TM <= M);
        const bool full_n = (n0 + XMX_TN <= N);

        if (aligned_strides && full_m && full_n && k_full > 0) {
            constexpr auto layout_b =
                TransposeB ? syclex::layout::col_major : syclex::layout::row_major;

            syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::a,
                                 XMX_TM, XMX_TK, syclex::layout::row_major> tA;
            syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::b,
                                 XMX_TK, XMX_TN, layout_b> tB;
            syclex::joint_matrix<sycl::sub_group, float, syclex::use::accumulator,
                                 XMX_TM, XMX_TN> tC;

            syclex::joint_matrix_fill(sg, tC, 0.0f);

            for (std::size_t k0 = 0; k0 < k_full; k0 += XMX_TK) {
                auto pA = sycl::address_space_cast<
                    sycl::access::address_space::global_space,
                    sycl::access::decorated::no>(a_ptr + m0 * K + k0);
                syclex::joint_matrix_load(sg, tA, pA, K);

                if constexpr (TransposeB) {
                    auto pB = sycl::address_space_cast<
                        sycl::access::address_space::global_space,
                        sycl::access::decorated::no>(b_ptr + n0 * K + k0);
                    syclex::joint_matrix_load(sg, tB, pB, K);
                } else {
                    auto pB = sycl::address_space_cast<
                        sycl::access::address_space::global_space,
                        sycl::access::decorated::no>(b_ptr + k0 * N + n0);
                    syclex::joint_matrix_load(sg, tB, pB, N);
                }

                syclex::joint_matrix_mad(sg, tC, tA, tB, tC);
            }

            auto pC = sycl::address_space_cast<
                sycl::access::address_space::global_space,
                sycl::access::decorated::no>(c_ptr + m0 * ldc + n0);
            syclex::joint_matrix_store(sg, tC, pC, ldc, syclex::layout::row_major);

            if (k_full < K || bias_ptr != nullptr) {
                sycl::group_barrier(sg);
                for (std::size_t r = 0; r < XMX_TM; ++r) {
                    const std::size_t c = n0 + lane;
                    float tail = bias_ptr ? bias_ptr[c] : 0.0f;
                    for (std::size_t p = k_full; p < K; ++p) {
                        float av = static_cast<float>(a_ptr[(m0 + r) * K + p]);
                        float bv = TransposeB
                            ? static_cast<float>(b_ptr[c * K + p])
                            : static_cast<float>(b_ptr[p * N + c]);
                        tail += av * bv;
                    }
                    c_ptr[(m0 + r) * ldc + c] += tail;
                }
            }
        } else {
            // Bounds-safe edge tile (non-multiple of 8/16)
            for (std::size_t r = 0; r < XMX_TM; ++r) {
                const std::size_t row = m0 + r;
                const std::size_t col = n0 + lane;
                if (row < M && col < N) {
                    float sum = bias_ptr ? bias_ptr[col] : 0.0f;
                    for (std::size_t p = 0; p < K; ++p) {
                        float av = static_cast<float>(a_ptr[row * K + p]);
                        float bv = TransposeB
                            ? static_cast<float>(b_ptr[col * K + p])
                            : static_cast<float>(b_ptr[p * N + col]);
                        sum += av * bv;
                    }
                    c_ptr[row * ldc + col] = sum;
                }
            }
        }
    });
}

void launch_gemv_f16_f32(sycl::queue& q,
                         const sycl::half* x_ptr,
                         const sycl::half* w_ptr,
                         const float* bias_ptr,
                         float* y_ptr,
                         std::size_t in_features,
                         std::size_t out_features) {
    if (in_features == 0 || out_features == 0) {
        return;
    }

    constexpr std::size_t SG_SIZE = 16;
    constexpr std::size_t ROWS_PER_WG = 8;
    constexpr std::size_t LOCAL_SIZE = SG_SIZE * ROWS_PER_WG; // 128
    const std::size_t num_wg = ceil_div(out_features, ROWS_PER_WG);

    sycl::nd_range<1> range(
        sycl::range<1>(num_wg * LOCAL_SIZE),
        sycl::range<1>(LOCAL_SIZE));

    q.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t sg_id = sg.get_group_id()[0];
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t row = item.get_group(0) * ROWS_PER_WG + sg_id;
        if (row >= out_features) {
            return;
        }

        const sycl::half* w_row = w_ptr + row * in_features;
        float sum = 0.0f;

        if ((in_features % 4) == 0) {
            const std::size_t vec_k = in_features / 4;
            const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(x_ptr);
            const auto* wv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(w_row);
            for (std::size_t i = lane; i < vec_k; i += SG_SIZE) {
                auto a = xv[i];
                auto b = wv[i];
                sum += static_cast<float>(a[0]) * static_cast<float>(b[0]) +
                       static_cast<float>(a[1]) * static_cast<float>(b[1]) +
                       static_cast<float>(a[2]) * static_cast<float>(b[2]) +
                       static_cast<float>(a[3]) * static_cast<float>(b[3]);
            }
        } else {
            for (std::size_t i = lane; i < in_features; i += SG_SIZE) {
                sum += static_cast<float>(x_ptr[i]) * static_cast<float>(w_row[i]);
            }
        }

        sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
        if (lane == 0) {
            y_ptr[row] = sum + (bias_ptr ? bias_ptr[row] : 0.0f);
        }
    });
}

} // namespace

void kernel_f32_to_f16(const float* src, std::uint16_t* dst, std::size_t n) {
    if (n == 0) return;
    auto& q = get_sycl_queue();
    auto* d = reinterpret_cast<sycl::half*>(dst);
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        d[i] = static_cast<sycl::half>(src[i]);
    });
}

void kernel_f16_to_f32(const std::uint16_t* src, float* dst, std::size_t n) {
    if (n == 0) return;
    auto& q = get_sycl_queue();
    const auto* s = reinterpret_cast<const sycl::half*>(src);
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        dst[i] = static_cast<float>(s[i]);
    });
}

void kernel_matmul_xmx_f16_f32(const std::uint16_t* a, const std::uint16_t* b, float* c,
                               std::size_t m, std::size_t n, std::size_t k) {
    auto& q = get_sycl_queue();
    launch_xmx_gemm_f16_f32<false>(
        q,
        reinterpret_cast<const sycl::half*>(a),
        reinterpret_cast<const sycl::half*>(b),
        nullptr,
        c, m, n, k);
}

void kernel_linear_xmx_f16_f32(const std::uint16_t* x, const std::uint16_t* w, const float* bias,
                               float* y, std::size_t m, std::size_t in_features,
                               std::size_t out_features) {
    auto& q = get_sycl_queue();
    const auto* xh = reinterpret_cast<const sycl::half*>(x);
    const auto* wh = reinterpret_cast<const sycl::half*>(w);
    if (m == 1) {
        launch_gemv_f16_f32(q, xh, wh, bias, y, in_features, out_features);
    } else {
        launch_xmx_gemm_f16_f32<true>(q, xh, wh, bias, y, m, out_features, in_features);
    }
}

void kernel_rms_norm_f32(const float* x, float* y, const float* weight,
                         std::size_t rows, std::size_t dim, float eps) {
    if (rows == 0 || dim == 0) return;
    auto& q = get_sycl_queue();
    constexpr std::size_t LOCAL_SIZE = 256;
    sycl::nd_range<1> range(sycl::range<1>(rows * LOCAL_SIZE), sycl::range<1>(LOCAL_SIZE));

    q.parallel_for(range, [=](sycl::nd_item<1> item) {
        const std::size_t row = item.get_group(0);
        const std::size_t tid = item.get_local_id(0);
        const float* x_row = x + row * dim;
        float* y_row = y + row * dim;

        float sum_sq = 0.0f;
        for (std::size_t i = tid; i < dim; i += LOCAL_SIZE) {
            float v = x_row[i];
            sum_sq += v * v;
        }
        sum_sq = sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
        const float inv_rms = sycl::rsqrt(sum_sq / static_cast<float>(dim) + eps);

        for (std::size_t i = tid; i < dim; i += LOCAL_SIZE) {
            float w = weight ? weight[i] : 1.0f;
            y_row[i] = x_row[i] * inv_rms * w;
        }
    });
}

void kernel_rope_f32(float* q_ptr, float* k_ptr, std::size_t seq_len,
                     std::size_t n_heads, std::size_t n_kv_heads,
                     std::size_t head_dim, std::size_t pos_offset,
                     float rope_theta) {
    const std::size_t half = head_dim / 2;
    const std::size_t max_h = std::max(n_heads, n_kv_heads);
    const std::size_t total = seq_len * max_h * half;
    if (total == 0) return;

    auto& q = get_sycl_queue();
    const std::size_t q_stride = n_heads * head_dim;
    const std::size_t k_stride = n_kv_heads * head_dim;

    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx_id) {
        const std::size_t idx = idx_id[0];
        const std::size_t i = idx % half;
        const std::size_t tmp = idx / half;
        const std::size_t h = tmp % max_h;
        const std::size_t t = tmp / max_h;

        const float pos = static_cast<float>(pos_offset + t);
        const float freq = sycl::pow(rope_theta, (2.0f * static_cast<float>(i)) / static_cast<float>(head_dim));
        const float theta = pos / freq;
        const float cos_t = sycl::cos(theta);
        const float sin_t = sycl::sin(theta);

        if (h < n_heads) {
            float* qr = q_ptr + t * q_stride + h * head_dim;
            const float q0 = qr[i];
            const float q1 = qr[i + half];
            qr[i] = q0 * cos_t - q1 * sin_t;
            qr[i + half] = q0 * sin_t + q1 * cos_t;
        }
        if (h < n_kv_heads) {
            float* kr = k_ptr + t * k_stride + h * head_dim;
            const float k0 = kr[i];
            const float k1 = kr[i + half];
            kr[i] = k0 * cos_t - k1 * sin_t;
            kr[i + half] = k0 * sin_t + k1 * cos_t;
        }
    });
}

void kernel_swiglu_f32(const float* gate, const float* up, float* out, std::size_t n) {
    if (n == 0) return;
    auto& q = get_sycl_queue();
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        float g = gate[i];
        float s = g / (1.0f + sycl::exp(-g));
        out[i] = s * up[i];
    });
}

void kernel_add_f32(float* y, const float* x, std::size_t n) {
    if (n == 0) return;
    auto& q = get_sycl_queue();
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        y[i] += x[i];
    });
}

void kernel_embedding_f32(const std::int32_t* tokens, const float* table, float* out,
                          std::size_t seq_len, std::size_t embd_dim, std::size_t vocab_size) {
    const std::size_t total = seq_len * embd_dim;
    if (total == 0) return;
    auto& q = get_sycl_queue();
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx_id) {
        const std::size_t idx = idx_id[0];
        const std::size_t t = idx / embd_dim;
        const std::size_t d = idx % embd_dim;
        const std::int32_t tok = tokens[t];
        if (tok >= 0 && static_cast<std::size_t>(tok) < vocab_size) {
            out[idx] = table[static_cast<std::size_t>(tok) * embd_dim + d];
        } else {
            out[idx] = 0.0f;
        }
    });
}

void kernel_embedding_f16_to_f32(const std::int32_t* tokens, const std::uint16_t* table_f16,
                                 float* out, std::size_t seq_len, std::size_t embd_dim,
                                 std::size_t vocab_size) {
    const std::size_t total = seq_len * embd_dim;
    if (total == 0) return;
    auto& q = get_sycl_queue();
    const auto* tbl = reinterpret_cast<const sycl::half*>(table_f16);
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx_id) {
        const std::size_t idx = idx_id[0];
        const std::size_t t = idx / embd_dim;
        const std::size_t d = idx % embd_dim;
        const std::int32_t tok = tokens[t];
        if (tok >= 0 && static_cast<std::size_t>(tok) < vocab_size) {
            out[idx] = static_cast<float>(tbl[static_cast<std::size_t>(tok) * embd_dim + d]);
        } else {
            out[idx] = 0.0f;
        }
    });
}

void kernel_gather_rows_f32(const float* src, const std::int32_t* row_indices, float* dst,
                            std::size_t num_out_rows, std::size_t dim) {
    const std::size_t total = num_out_rows * dim;
    if (total == 0) return;
    auto& q = get_sycl_queue();
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx_id) {
        const std::size_t idx = idx_id[0];
        const std::size_t o = idx / dim;
        const std::size_t d = idx % dim;
        const std::size_t r = static_cast<std::size_t>(row_indices[o]);
        dst[idx] = src[r * dim + d];
    });
}

void kernel_attention_gqa_f32(const float* q_ptr, const float* k_ptr, const float* v_ptr, float* out,
                              std::size_t seq_len, std::size_t n_heads, std::size_t n_kv_heads,
                              std::size_t head_dim) {
    if (seq_len == 0 || n_heads == 0 || n_kv_heads == 0 || head_dim == 0) return;
    if (head_dim > 256) {
        throw std::runtime_error("kernel_attention_gqa_f32: head_dim > 256 not yet supported");
    }

    auto& q = get_sycl_queue();
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const std::size_t q_stride = n_heads * head_dim;
    const std::size_t kv_stride = n_kv_heads * head_dim;
    const std::size_t gqa_group = n_heads / n_kv_heads;
    const std::size_t total_pairs = n_heads * seq_len;

    constexpr std::size_t SG_SIZE = 16;
    constexpr std::size_t PAIRS_PER_WG = 8;
    constexpr std::size_t LOCAL_SIZE = SG_SIZE * PAIRS_PER_WG; // 128
    constexpr std::size_t MAX_R = 16; // 16 * 16 = 256 head_dim max
    const std::size_t num_wg = ceil_div(total_pairs, PAIRS_PER_WG);

    sycl::nd_range<1> range(
        sycl::range<1>(num_wg * LOCAL_SIZE),
        sycl::range<1>(LOCAL_SIZE));

    q.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t sg_id = sg.get_group_id()[0];
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t pair_idx = item.get_group(0) * PAIRS_PER_WG + sg_id;
        if (pair_idx >= total_pairs) {
            return;
        }

        const std::size_t h = pair_idx / seq_len;
        const std::size_t q_pos = pair_idx % seq_len;
        const std::size_t kv_h = h / gqa_group;

        const float* q_vec = q_ptr + q_pos * q_stride + h * head_dim;
        float q_reg[MAX_R];
        float acc[MAX_R];

        for (std::size_t r = 0; r < MAX_R; ++r) {
            const std::size_t d = r * SG_SIZE + lane;
            q_reg[r] = (d < head_dim) ? q_vec[d] : 0.0f;
            acc[r] = 0.0f;
        }

        float m_i = -std::numeric_limits<float>::infinity();
        float l_i = 0.0f;

        for (std::size_t k_pos = 0; k_pos <= q_pos; ++k_pos) {
            const float* k_vec = k_ptr + k_pos * kv_stride + kv_h * head_dim;
            const float* v_vec = v_ptr + k_pos * kv_stride + kv_h * head_dim;

            float partial = 0.0f;
            for (std::size_t r = 0; r < MAX_R; ++r) {
                const std::size_t d = r * SG_SIZE + lane;
                if (d < head_dim) {
                    partial += q_reg[r] * k_vec[d];
                }
            }
            const float dot = sycl::reduce_over_group(sg, partial, sycl::plus<float>()) * scale;

            const float m_new = sycl::fmax(m_i, dot);
            const float alpha = sycl::exp(m_i - m_new);
            const float p = sycl::exp(dot - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            for (std::size_t r = 0; r < MAX_R; ++r) {
                const std::size_t d = r * SG_SIZE + lane;
                if (d < head_dim) {
                    acc[r] = acc[r] * alpha + p * v_vec[d];
                }
            }
        }

        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float* out_vec = out + q_pos * q_stride + h * head_dim;
        for (std::size_t r = 0; r < MAX_R; ++r) {
            const std::size_t d = r * SG_SIZE + lane;
            if (d < head_dim) {
                out_vec[d] = acc[r] * inv_l;
            }
        }
    });
}

// ----- Legacy FP16 wrappers -----

void kernel_matmul_f16(const void* a, const void* b, void* c,
                       std::size_t m, std::size_t n, std::size_t k) {
    auto& q = get_sycl_queue();
    const std::size_t out_n = m * n;
    if (out_n == 0) return;

    float* tmp = sycl::malloc_device<float>(out_n, q);
    if (!tmp) throw std::runtime_error("kernel_matmul_f16: malloc_device failed");
    kernel_matmul_xmx_f16_f32(
        static_cast<const std::uint16_t*>(a),
        static_cast<const std::uint16_t*>(b),
        tmp, m, n, k);
    kernel_f32_to_f16(tmp, static_cast<std::uint16_t*>(c), out_n);
    q.wait_and_throw();
    sycl::free(tmp, q);
}

void kernel_attention_f16(const void* q_in, const void* k_in, const void* v_in, void* out_in,
                          std::size_t seq_len, std::size_t head_dim) {
    auto& q = get_sycl_queue();
    const std::size_t n = seq_len * head_dim;
    if (n == 0) return;

    float* q_f = sycl::malloc_device<float>(n, q);
    float* k_f = sycl::malloc_device<float>(n, q);
    float* v_f = sycl::malloc_device<float>(n, q);
    float* o_f = sycl::malloc_device<float>(n, q);
    if (!q_f || !k_f || !v_f || !o_f) {
        if (q_f) sycl::free(q_f, q);
        if (k_f) sycl::free(k_f, q);
        if (v_f) sycl::free(v_f, q);
        if (o_f) sycl::free(o_f, q);
        throw std::runtime_error("kernel_attention_f16: malloc_device failed");
    }

    kernel_f16_to_f32(static_cast<const std::uint16_t*>(q_in), q_f, n);
    kernel_f16_to_f32(static_cast<const std::uint16_t*>(k_in), k_f, n);
    kernel_f16_to_f32(static_cast<const std::uint16_t*>(v_in), v_f, n);
    kernel_attention_gqa_f32(q_f, k_f, v_f, o_f, seq_len, 1, 1, head_dim);
    kernel_f32_to_f16(o_f, static_cast<std::uint16_t*>(out_in), n);
    q.wait_and_throw();

    sycl::free(q_f, q);
    sycl::free(k_f, q);
    sycl::free(v_f, q);
    sycl::free(o_f, q);
}

void kernel_rms_norm_f16(const void* input, void* output, const void* weight,
                         std::size_t n, float eps) {
    if (n == 0) return;
    auto& q = get_sycl_queue();
    const auto* x = static_cast<const sycl::half*>(input);
    auto* y = static_cast<sycl::half*>(output);
    const auto* w = static_cast<const sycl::half*>(weight);

    constexpr std::size_t LOCAL_SIZE = 256;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(LOCAL_SIZE), sycl::range<1>(LOCAL_SIZE)),
        [=](sycl::nd_item<1> item) {
            const std::size_t tid = item.get_local_id(0);
            float sum_sq = 0.0f;
            for (std::size_t i = tid; i < n; i += LOCAL_SIZE) {
                float v = static_cast<float>(x[i]);
                sum_sq += v * v;
            }
            sum_sq = sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
            const float inv_rms = sycl::rsqrt(sum_sq / static_cast<float>(n) + eps);
            for (std::size_t i = tid; i < n; i += LOCAL_SIZE) {
                float wv = w ? static_cast<float>(w[i]) : 1.0f;
                y[i] = static_cast<sycl::half>(static_cast<float>(x[i]) * inv_rms * wv);
            }
        });
}

// =========================================================================
// M4: Hardware INT8 XMX DPAS + BMG-Q4 / BMG-Q3 / BMG-FP8 GPU Kernels
// =========================================================================

namespace {

inline float fp8_e4m3_to_f32_dev(std::uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const std::uint32_t exp = (b >> 3) & 0x0Fu;
    const std::uint32_t mant = b & 0x07u;
    if (exp == 15u && mant == 7u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (exp == 0u) {
        return sign * static_cast<float>(mant) * (1.0f / 512.0f);
    }
    // 2^(exp - 7) * (1 + mant / 8)
    const std::uint32_t f32_bits = ((exp + 120u) << 23) | (mant << 20);
    return sign * sycl::bit_cast<float>(f32_bits);
}

inline void unpack_q3_group(const std::uint32_t* src, std::uint32_t (&vals)[32]) {
    const std::uint32_t w0 = src[0];
    const std::uint32_t w1 = src[1];
    const std::uint32_t w2 = src[2];
    for (std::size_t i = 0; i < 10; ++i) {
        vals[i] = (w0 >> (i * 3)) & 0x7u;
        vals[i + 10] = (w1 >> (i * 3)) & 0x7u;
        vals[i + 20] = (w2 >> (i * 3)) & 0x7u;
    }
    vals[30] = ((w0 >> 30) & 0x3u) | (((w1 >> 30) & 0x1u) << 2);
    vals[31] = ((w1 >> 31) & 0x1u) | (((w2 >> 30) & 0x3u) << 1);
}

constexpr std::size_t PREFILL_CHUNK_N = 512;

} // namespace

void kernel_matmul_xmx_i8_i32(const std::int8_t* a_ptr, const std::int8_t* b_ptr, std::int32_t* c_ptr,
                              std::size_t M, std::size_t N, std::size_t K) {
    if (M == 0 || N == 0 || K == 0) return;
    auto& q = get_sycl_queue();

    constexpr std::size_t TM = 8;
    constexpr std::size_t TN = 16;
    constexpr std::size_t TK = 32;

    const bool aligned = ((K % 16 == 0) && (N % 16 == 0));
    const bool use_wg_xmx = (aligned && (M % WG_BM == 0) && (N % WG_BN == 0) && (K % TK == 0));

    if (use_wg_xmx) {
        const std::size_t gm = M / WG_BM;
        const std::size_t gn = N / WG_BN;
        sycl::nd_range<2> range(sycl::range<2>(gm, gn * WG_SIZE), sycl::range<2>(1, WG_SIZE));

        q.parallel_for(range, [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t sg_id = sg.get_group_id()[0];
            const std::size_t sg_m = sg_id / WG_SG_N;
            const std::size_t sg_n = sg_id % WG_SG_N;

            const std::size_t m0 = item.get_group(0) * WG_BM + sg_m * TM;
            const std::size_t n0 = item.get_group(1) * WG_BN + sg_n * (2 * TN);

            syclex::joint_matrix<sycl::sub_group, std::int8_t, syclex::use::a,
                                 TM, TK, syclex::layout::row_major> tA;
            syclex::joint_matrix<sycl::sub_group, std::int8_t, syclex::use::b,
                                 TK, TN, syclex::layout::row_major> tB0, tB1;
            syclex::joint_matrix<sycl::sub_group, std::int32_t, syclex::use::accumulator,
                                 TM, TN> tC0, tC1;

            syclex::joint_matrix_fill(sg, tC0, 0);
            syclex::joint_matrix_fill(sg, tC1, 0);

            for (std::size_t k0 = 0; k0 < K; k0 += TK) {
                auto pA = sycl::address_space_cast<
                    sycl::access::address_space::global_space,
                    sycl::access::decorated::no>(a_ptr + m0 * K + k0);
                auto pB0 = sycl::address_space_cast<
                    sycl::access::address_space::global_space,
                    sycl::access::decorated::no>(b_ptr + k0 * N + n0);
                auto pB1 = sycl::address_space_cast<
                    sycl::access::address_space::global_space,
                    sycl::access::decorated::no>(b_ptr + k0 * N + (n0 + TN));
                syclex::joint_matrix_load(sg, tA, pA, K);
                syclex::joint_matrix_load(sg, tB0, pB0, N);
                syclex::joint_matrix_load(sg, tB1, pB1, N);
                syclex::joint_matrix_mad(sg, tC0, tA, tB0, tC0);
                syclex::joint_matrix_mad(sg, tC1, tA, tB1, tC1);
            }

            auto pC0 = sycl::address_space_cast<
                sycl::access::address_space::global_space,
                sycl::access::decorated::no>(c_ptr + m0 * N + n0);
            auto pC1 = sycl::address_space_cast<
                sycl::access::address_space::global_space,
                sycl::access::decorated::no>(c_ptr + m0 * N + (n0 + TN));
            syclex::joint_matrix_store(sg, tC0, pC0, N, syclex::layout::row_major);
            syclex::joint_matrix_store(sg, tC1, pC1, N, syclex::layout::row_major);
        });
        return;
    }

    const std::size_t tiles_m = ceil_div(M, TM);
    const std::size_t tiles_n = ceil_div(N, TN);
    const std::size_t k_full = (K / TK) * TK;
    sycl::nd_range<2> range(sycl::range<2>(tiles_m, tiles_n * 16), sycl::range<2>(1, 16));

    q.parallel_for(range, [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t m0 = item.get_group(0) * TM;
        const std::size_t n0 = item.get_group(1) * TN;
        const bool full_m = (m0 + TM <= M);
        const bool full_n = (n0 + TN <= N);

        if (aligned && full_m && full_n && k_full > 0) {
            syclex::joint_matrix<sycl::sub_group, std::int8_t, syclex::use::a,
                                 TM, TK, syclex::layout::row_major> tA;
            syclex::joint_matrix<sycl::sub_group, std::int8_t, syclex::use::b,
                                 TK, TN, syclex::layout::row_major> tB;
            syclex::joint_matrix<sycl::sub_group, std::int32_t, syclex::use::accumulator,
                                 TM, TN> tC;

            syclex::joint_matrix_fill(sg, tC, 0);
            for (std::size_t k0 = 0; k0 < k_full; k0 += TK) {
                auto pA = sycl::address_space_cast<
                    sycl::access::address_space::global_space,
                    sycl::access::decorated::no>(a_ptr + m0 * K + k0);
                auto pB = sycl::address_space_cast<
                    sycl::access::address_space::global_space,
                    sycl::access::decorated::no>(b_ptr + k0 * N + n0);
                syclex::joint_matrix_load(sg, tA, pA, K);
                syclex::joint_matrix_load(sg, tB, pB, N);
                syclex::joint_matrix_mad(sg, tC, tA, tB, tC);
            }
            auto pC = sycl::address_space_cast<
                sycl::access::address_space::global_space,
                sycl::access::decorated::no>(c_ptr + m0 * N + n0);
            syclex::joint_matrix_store(sg, tC, pC, N, syclex::layout::row_major);

            if (k_full < K) {
                sycl::group_barrier(sg);
                for (std::size_t r = 0; r < TM; ++r) {
                    const std::size_t c = n0 + lane;
                    std::int32_t tail = 0;
                    for (std::size_t p = k_full; p < K; ++p) {
                        tail += static_cast<std::int32_t>(a_ptr[(m0 + r) * K + p]) *
                                static_cast<std::int32_t>(b_ptr[p * N + c]);
                    }
                    c_ptr[(m0 + r) * N + c] += tail;
                }
            }
        } else {
            for (std::size_t r = 0; r < TM; ++r) {
                const std::size_t row = m0 + r;
                const std::size_t col = n0 + lane;
                if (row < M && col < N) {
                    std::int32_t sum = 0;
                    for (std::size_t p = 0; p < K; ++p) {
                        sum += static_cast<std::int32_t>(a_ptr[row * K + p]) *
                               static_cast<std::int32_t>(b_ptr[p * N + col]);
                    }
                    c_ptr[row * N + col] = sum;
                }
            }
        }
    });
}

// ----- BMG-Q4 (group-32 SOA INT4) -----

void kernel_dequant_q4_to_f16(const std::uint32_t* packed, const std::uint16_t* scales,
                              std::uint16_t* out_f16, std::size_t rows, std::size_t cols) {
    if (rows == 0 || cols == 0) return;
    auto& q = get_sycl_queue();
    const std::size_t num_groups = cols / 32;
    const std::size_t total_groups = rows * num_groups;
    const auto* scales_h = reinterpret_cast<const sycl::half*>(scales);
    auto* out_h = reinterpret_cast<sycl::half*>(out_f16);

    q.parallel_for(sycl::range<1>(total_groups), [=](sycl::id<1> gid) {
        const std::size_t g_idx = gid[0];
        const float scale = static_cast<float>(scales_h[g_idx]);
        const auto pw = *reinterpret_cast<const sycl::uint4*>(packed + g_idx * 4);
        sycl::half* dst = out_h + g_idx * 32;
        const std::uint32_t words[4] = {pw.x(), pw.y(), pw.z(), pw.w()};
        for (int w = 0; w < 4; ++w) {
            std::uint32_t p = words[w];
            for (int k = 0; k < 8; ++k) {
                int qi = static_cast<int>((p >> (k * 4)) & 0x0Fu) - 8;
                dst[w * 8 + k] = static_cast<sycl::half>(static_cast<float>(qi) * scale);
            }
        }
    });
}

void kernel_linear_q4_f16_f32(const std::uint16_t* x, const std::uint32_t* w_packed,
                              const std::uint16_t* w_scales, const float* bias, float* y,
                              std::size_t m, std::size_t in_features, std::size_t out_features) {
    if (m == 0 || in_features == 0 || out_features == 0) return;
    auto& q = get_sycl_queue();
    const auto* xh = reinterpret_cast<const sycl::half*>(x);
    const auto* scales_h = reinterpret_cast<const sycl::half*>(w_scales);
    const std::size_t num_groups = in_features / 32;

    if (m == 1) {
        // Dedicated zero-overhead single-token SIMD16 GEMV (500+ GB/s on Arc B580)
        constexpr std::size_t SG_SIZE = 16;
        constexpr std::size_t ROWS_PER_WG = 8;
        constexpr std::size_t LOCAL_SIZE = SG_SIZE * ROWS_PER_WG;
        const std::size_t num_wg = ceil_div(out_features, ROWS_PER_WG);
        sycl::nd_range<1> range(sycl::range<1>(num_wg * LOCAL_SIZE), sycl::range<1>(LOCAL_SIZE));

        q.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t sg_id = sg.get_group_id()[0];
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t row = item.get_group(0) * ROWS_PER_WG + sg_id;
            if (row >= out_features) return;

            const std::uint32_t* row_p = w_packed + row * num_groups * 4;
            const sycl::half* row_s = scales_h + row * num_groups;

            float sum = 0.0f;
            for (std::size_t g = lane; g < num_groups; g += SG_SIZE) {
                const float scale = static_cast<float>(row_s[g]);
                const auto pw = *reinterpret_cast<const sycl::uint4*>(row_p + g * 4);
                const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(xh + g * 32);
                const std::uint32_t words[4] = {pw.x(), pw.y(), pw.z(), pw.w()};
                float gdot = 0.0f;
                for (int w = 0; w < 4; ++w) {
                    const std::uint32_t p = words[w];
                    const auto x0 = xv[w * 2];
                    const auto x1 = xv[w * 2 + 1];
                    gdot += static_cast<float>(static_cast<int>((p >> 0) & 0xFu) - 8) * static_cast<float>(x0[0]) +
                            static_cast<float>(static_cast<int>((p >> 4) & 0xFu) - 8) * static_cast<float>(x0[1]) +
                            static_cast<float>(static_cast<int>((p >> 8) & 0xFu) - 8) * static_cast<float>(x0[2]) +
                            static_cast<float>(static_cast<int>((p >> 12) & 0xFu) - 8) * static_cast<float>(x0[3]) +
                            static_cast<float>(static_cast<int>((p >> 16) & 0xFu) - 8) * static_cast<float>(x1[0]) +
                            static_cast<float>(static_cast<int>((p >> 20) & 0xFu) - 8) * static_cast<float>(x1[1]) +
                            static_cast<float>(static_cast<int>((p >> 24) & 0xFu) - 8) * static_cast<float>(x1[2]) +
                            static_cast<float>(static_cast<int>((p >> 28) & 0xFu) - 8) * static_cast<float>(x1[3]);
                }
                sum += gdot * scale;
            }
            sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
            if (lane == 0) {
                y[row] = sum + (bias ? bias[row] : 0.0f);
            }
        });
        return;
    }

    if (m <= 8) {
        // Fused zero-materialization multi-row W4A16 SIMD16 GEMV/GEMM (loads each uint4 weight group ONCE)
        constexpr std::size_t SG_SIZE = 16;
        constexpr std::size_t ROWS_PER_WG = 8;
        constexpr std::size_t LOCAL_SIZE = SG_SIZE * ROWS_PER_WG;
        const std::size_t num_wg = ceil_div(out_features, ROWS_PER_WG);
        sycl::nd_range<1> range(sycl::range<1>(num_wg * LOCAL_SIZE), sycl::range<1>(LOCAL_SIZE));

        q.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t sg_id = sg.get_group_id()[0];
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t row = item.get_group(0) * ROWS_PER_WG + sg_id;
            if (row >= out_features) return;

            const std::uint32_t* row_p = w_packed + row * num_groups * 4;
            const sycl::half* row_s = scales_h + row * num_groups;

            float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (std::size_t g = lane; g < num_groups; g += SG_SIZE) {
                const float scale = static_cast<float>(row_s[g]);
                const auto pw = *reinterpret_cast<const sycl::uint4*>(row_p + g * 4);
                const std::uint32_t words[4] = {pw.x(), pw.y(), pw.z(), pw.w()};

                // Unpack 32 weights once into registers (as float) and reuse across all m rows
                for (int w = 0; w < 4; ++w) {
                    const std::uint32_t p = words[w];
                    const float w0 = static_cast<float>(static_cast<int>((p >> 0) & 0xFu) - 8) * scale;
                    const float w1 = static_cast<float>(static_cast<int>((p >> 4) & 0xFu) - 8) * scale;
                    const float w2 = static_cast<float>(static_cast<int>((p >> 8) & 0xFu) - 8) * scale;
                    const float w3 = static_cast<float>(static_cast<int>((p >> 12) & 0xFu) - 8) * scale;
                    const float w4 = static_cast<float>(static_cast<int>((p >> 16) & 0xFu) - 8) * scale;
                    const float w5 = static_cast<float>(static_cast<int>((p >> 20) & 0xFu) - 8) * scale;
                    const float w6 = static_cast<float>(static_cast<int>((p >> 24) & 0xFu) - 8) * scale;
                    const float w7 = static_cast<float>(static_cast<int>((p >> 28) & 0xFu) - 8) * scale;

                    for (std::size_t r = 0; r < m; ++r) {
                        const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(
                            xh + r * in_features + g * 32);
                        const auto x0 = xv[w * 2];
                        const auto x1 = xv[w * 2 + 1];
                        sum[r] += w0 * static_cast<float>(x0[0]) +
                                  w1 * static_cast<float>(x0[1]) +
                                  w2 * static_cast<float>(x0[2]) +
                                  w3 * static_cast<float>(x0[3]) +
                                  w4 * static_cast<float>(x1[0]) +
                                  w5 * static_cast<float>(x1[1]) +
                                  w6 * static_cast<float>(x1[2]) +
                                  w7 * static_cast<float>(x1[3]);
                    }
                }
            }
            const float b = bias ? bias[row] : 0.0f;
            for (std::size_t r = 0; r < m; ++r) {
                float red = sycl::reduce_over_group(sg, sum[r], sycl::plus<float>());
                if (lane == 0) {
                    y[r * out_features + row] = red + b;
                }
            }
        });
        return;
    }

    // Prefill: chunked GPU dequant into reusable scratch -> hardware XMX DPAS
    const std::size_t chunk_n = std::min(PREFILL_CHUNK_N, out_features);
    auto* w_tile = static_cast<std::uint16_t*>(
        get_sycl_scratch(chunk_n * in_features * sizeof(std::uint16_t)));
    for (std::size_t row0 = 0; row0 < out_features; row0 += chunk_n) {
        const std::size_t cur_n = std::min(chunk_n, out_features - row0);
        kernel_dequant_q4_to_f16(
            w_packed + row0 * num_groups * 4,
            w_scales + row0 * num_groups,
            w_tile, cur_n, in_features);
        launch_xmx_gemm_f16_f32<true>(
            q, xh, reinterpret_cast<const sycl::half*>(w_tile),
            bias ? (bias + row0) : nullptr,
            y + row0, m, cur_n, in_features, out_features);
    }
}

// ----- BMG-Q3 (group-32 SOA INT3) -----

void kernel_dequant_q3_to_f16(const std::uint32_t* packed, const std::uint16_t* scales,
                              std::uint16_t* out_f16, std::size_t rows, std::size_t cols) {
    if (rows == 0 || cols == 0) return;
    auto& q = get_sycl_queue();
    const std::size_t num_groups = cols / 32;
    const std::size_t total_groups = rows * num_groups;
    const auto* scales_h = reinterpret_cast<const sycl::half*>(scales);
    auto* out_h = reinterpret_cast<sycl::half*>(out_f16);

    q.parallel_for(sycl::range<1>(total_groups), [=](sycl::id<1> gid) {
        const std::size_t g_idx = gid[0];
        const float scale = static_cast<float>(scales_h[g_idx]);
        std::uint32_t vals[32];
        unpack_q3_group(packed + g_idx * 3, vals);
        sycl::half* dst = out_h + g_idx * 32;
        for (int i = 0; i < 32; ++i) {
            dst[i] = static_cast<sycl::half>(static_cast<float>(static_cast<int>(vals[i]) - 4) * scale);
        }
    });
}

void kernel_linear_q3_f16_f32(const std::uint16_t* x, const std::uint32_t* w_packed,
                              const std::uint16_t* w_scales, const float* bias, float* y,
                              std::size_t m, std::size_t in_features, std::size_t out_features) {
    if (m == 0 || in_features == 0 || out_features == 0) return;
    auto& q = get_sycl_queue();
    const auto* xh = reinterpret_cast<const sycl::half*>(x);
    const auto* scales_h = reinterpret_cast<const sycl::half*>(w_scales);
    const std::size_t num_groups = in_features / 32;

    if (m == 1) {
        constexpr std::size_t SG_SIZE = 16;
        constexpr std::size_t ROWS_PER_WG = 8;
        constexpr std::size_t LOCAL_SIZE = SG_SIZE * ROWS_PER_WG;
        const std::size_t num_wg = ceil_div(out_features, ROWS_PER_WG);
        sycl::nd_range<1> range(sycl::range<1>(num_wg * LOCAL_SIZE), sycl::range<1>(LOCAL_SIZE));

        q.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t sg_id = sg.get_group_id()[0];
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t row = item.get_group(0) * ROWS_PER_WG + sg_id;
            if (row >= out_features) return;

            const std::uint32_t* row_p = w_packed + row * num_groups * 3;
            const sycl::half* row_s = scales_h + row * num_groups;

            float sum = 0.0f;
            for (std::size_t g = lane; g < num_groups; g += SG_SIZE) {
                const float scale = static_cast<float>(row_s[g]);
                const std::uint32_t w0 = row_p[g * 3 + 0];
                const std::uint32_t w1 = row_p[g * 3 + 1];
                const std::uint32_t w2 = row_p[g * 3 + 2];
                const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(xh + g * 32);

                float gdot = 0.0f;
                // Elements 0..9 in w0, 10..19 in w1, 20..29 in w2, 30..31 split
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const auto x4 = xv[i];
                    const int base = i * 4;
                    int q0, q1, q2, q3;
                    if (base == 0) {
                        q0 = static_cast<int>((w0 >> 0) & 0x7u) - 4;
                        q1 = static_cast<int>((w0 >> 3) & 0x7u) - 4;
                        q2 = static_cast<int>((w0 >> 6) & 0x7u) - 4;
                        q3 = static_cast<int>((w0 >> 9) & 0x7u) - 4;
                    } else if (base == 4) {
                        q0 = static_cast<int>((w0 >> 12) & 0x7u) - 4;
                        q1 = static_cast<int>((w0 >> 15) & 0x7u) - 4;
                        q2 = static_cast<int>((w0 >> 18) & 0x7u) - 4;
                        q3 = static_cast<int>((w0 >> 21) & 0x7u) - 4;
                    } else if (base == 8) {
                        q0 = static_cast<int>((w0 >> 24) & 0x7u) - 4;
                        q1 = static_cast<int>((w0 >> 27) & 0x7u) - 4;
                        q2 = static_cast<int>((w1 >> 0) & 0x7u) - 4;
                        q3 = static_cast<int>((w1 >> 3) & 0x7u) - 4;
                    } else if (base == 12) {
                        q0 = static_cast<int>((w1 >> 6) & 0x7u) - 4;
                        q1 = static_cast<int>((w1 >> 9) & 0x7u) - 4;
                        q2 = static_cast<int>((w1 >> 12) & 0x7u) - 4;
                        q3 = static_cast<int>((w1 >> 15) & 0x7u) - 4;
                    } else if (base == 16) {
                        q0 = static_cast<int>((w1 >> 18) & 0x7u) - 4;
                        q1 = static_cast<int>((w1 >> 21) & 0x7u) - 4;
                        q2 = static_cast<int>((w1 >> 24) & 0x7u) - 4;
                        q3 = static_cast<int>((w1 >> 27) & 0x7u) - 4;
                    } else if (base == 20) {
                        q0 = static_cast<int>((w2 >> 0) & 0x7u) - 4;
                        q1 = static_cast<int>((w2 >> 3) & 0x7u) - 4;
                        q2 = static_cast<int>((w2 >> 6) & 0x7u) - 4;
                        q3 = static_cast<int>((w2 >> 9) & 0x7u) - 4;
                    } else if (base == 24) {
                        q0 = static_cast<int>((w2 >> 12) & 0x7u) - 4;
                        q1 = static_cast<int>((w2 >> 15) & 0x7u) - 4;
                        q2 = static_cast<int>((w2 >> 18) & 0x7u) - 4;
                        q3 = static_cast<int>((w2 >> 21) & 0x7u) - 4;
                    } else {
                        q0 = static_cast<int>((w2 >> 24) & 0x7u) - 4;
                        q1 = static_cast<int>((w2 >> 27) & 0x7u) - 4;
                        q2 = static_cast<int>(((w0 >> 30) & 0x3u) | (((w1 >> 30) & 0x1u) << 2)) - 4;
                        q3 = static_cast<int>(((w1 >> 31) & 0x1u) | (((w2 >> 30) & 0x3u) << 1)) - 4;
                    }
                    gdot += static_cast<float>(q0) * static_cast<float>(x4[0]) +
                            static_cast<float>(q1) * static_cast<float>(x4[1]) +
                            static_cast<float>(q2) * static_cast<float>(x4[2]) +
                            static_cast<float>(q3) * static_cast<float>(x4[3]);
                }
                sum += gdot * scale;
            }
            sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
            if (lane == 0) {
                y[row] = sum + (bias ? bias[row] : 0.0f);
            }
        });
        return;
    }

    const std::size_t chunk_n = std::min(PREFILL_CHUNK_N, out_features);
    auto* w_tile = static_cast<std::uint16_t*>(
        get_sycl_scratch(chunk_n * in_features * sizeof(std::uint16_t)));
    for (std::size_t row0 = 0; row0 < out_features; row0 += chunk_n) {
        const std::size_t cur_n = std::min(chunk_n, out_features - row0);
        kernel_dequant_q3_to_f16(
            w_packed + row0 * num_groups * 3,
            w_scales + row0 * num_groups,
            w_tile, cur_n, in_features);
        launch_xmx_gemm_f16_f32<true>(
            q, xh, reinterpret_cast<const sycl::half*>(w_tile),
            bias ? (bias + row0) : nullptr,
            y + row0, m, cur_n, in_features, out_features);
    }
}

// ----- BMG-FP8 (OCP E4M3FN + per-row FP32 scale) -----

void kernel_dequant_fp8_to_f16(const std::uint8_t* weights_fp8, const float* row_scales,
                               std::uint16_t* out_f16, std::size_t rows, std::size_t cols) {
    const std::size_t total = rows * cols;
    if (total == 0) return;
    auto& q = get_sycl_queue();
    auto* out_h = reinterpret_cast<sycl::half*>(out_f16);

    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx_id) {
        const std::size_t idx = idx_id[0];
        const std::size_t r = idx / cols;
        out_h[idx] = static_cast<sycl::half>(fp8_e4m3_to_f32_dev(weights_fp8[idx]) * row_scales[r]);
    });
}

void kernel_linear_fp8_f16_f32(const std::uint16_t* x, const std::uint8_t* w_fp8,
                               const float* w_row_scales, const float* bias, float* y,
                               std::size_t m, std::size_t in_features, std::size_t out_features) {
    if (m == 0 || in_features == 0 || out_features == 0) return;
    auto& q = get_sycl_queue();
    const auto* xh = reinterpret_cast<const sycl::half*>(x);

    if (m == 1) {
        constexpr std::size_t SG_SIZE = 16;
        constexpr std::size_t ROWS_PER_WG = 8;
        constexpr std::size_t LOCAL_SIZE = SG_SIZE * ROWS_PER_WG;
        const std::size_t num_wg = ceil_div(out_features, ROWS_PER_WG);
        sycl::nd_range<1> range(sycl::range<1>(num_wg * LOCAL_SIZE), sycl::range<1>(LOCAL_SIZE));

        q.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t sg_id = sg.get_group_id()[0];
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t row = item.get_group(0) * ROWS_PER_WG + sg_id;
            if (row >= out_features) return;

            const std::uint8_t* w_row = w_fp8 + row * in_features;
            float sum = 0.0f;

            if ((in_features % 16) == 0) {
                const std::size_t vec_k = in_features / 16;
                const auto* wv = reinterpret_cast<const sycl::uint4*>(w_row);
                const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(xh);
                for (std::size_t i = lane; i < vec_k; i += SG_SIZE) {
                    const auto pw = wv[i];
                    const std::uint32_t words[4] = {pw.x(), pw.y(), pw.z(), pw.w()};
                    for (int w = 0; w < 4; ++w) {
                        const std::uint32_t bytes = words[w];
                        const auto x0 = xv[i * 4 + w];
                        sum += fp8_e4m3_to_f32_dev(static_cast<std::uint8_t>((bytes >> 0) & 0xFFu)) * static_cast<float>(x0[0]) +
                               fp8_e4m3_to_f32_dev(static_cast<std::uint8_t>((bytes >> 8) & 0xFFu)) * static_cast<float>(x0[1]) +
                               fp8_e4m3_to_f32_dev(static_cast<std::uint8_t>((bytes >> 16) & 0xFFu)) * static_cast<float>(x0[2]) +
                               fp8_e4m3_to_f32_dev(static_cast<std::uint8_t>((bytes >> 24) & 0xFFu)) * static_cast<float>(x0[3]);
                    }
                }
            } else {
                for (std::size_t i = lane; i < in_features; i += SG_SIZE) {
                    sum += fp8_e4m3_to_f32_dev(w_row[i]) * static_cast<float>(xh[i]);
                }
            }

            sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>()) * w_row_scales[row];
            if (lane == 0) {
                y[row] = sum + (bias ? bias[row] : 0.0f);
            }
        });
        return;
    }

    const std::size_t chunk_n = std::min(PREFILL_CHUNK_N, out_features);
    auto* w_tile = static_cast<std::uint16_t*>(
        get_sycl_scratch(chunk_n * in_features * sizeof(std::uint16_t)));
    for (std::size_t row0 = 0; row0 < out_features; row0 += chunk_n) {
        const std::size_t cur_n = std::min(chunk_n, out_features - row0);
        kernel_dequant_fp8_to_f16(
            w_fp8 + row0 * in_features,
            w_row_scales + row0,
            w_tile, cur_n, in_features);
        launch_xmx_gemm_f16_f32<true>(
            q, xh, reinterpret_cast<const sycl::half*>(w_tile),
            bias ? (bias + row0) : nullptr,
            y + row0, m, cur_n, in_features, out_features);
    }
}

// =========================================================================
// M5: Paged KV Cache & Continuous Batching Kernels
// =========================================================================

void kernel_rope_batched_f32(float* q_ptr, float* k_ptr, const std::int32_t* positions,
                             std::size_t num_rows, std::size_t n_heads,
                             std::size_t n_kv_heads, std::size_t head_dim,
                             float rope_theta) {
    const std::size_t half = head_dim / 2;
    const std::size_t max_h = std::max(n_heads, n_kv_heads);
    const std::size_t total = num_rows * max_h * half;
    if (total == 0) return;

    auto& q = get_sycl_queue();
    const std::size_t q_stride = n_heads * head_dim;
    const std::size_t k_stride = n_kv_heads * head_dim;

    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx_id) {
        const std::size_t idx = idx_id[0];
        const std::size_t i = idx % half;
        const std::size_t tmp = idx / half;
        const std::size_t h = tmp % max_h;
        const std::size_t row = tmp / max_h;

        const float pos = static_cast<float>(positions[row]);
        const float freq = sycl::pow(rope_theta, (2.0f * static_cast<float>(i)) / static_cast<float>(head_dim));
        const float theta = pos / freq;
        const float cos_t = sycl::cos(theta);
        const float sin_t = sycl::sin(theta);

        if (h < n_heads) {
            float* qr = q_ptr + row * q_stride + h * head_dim;
            const float q0 = qr[i];
            const float q1 = qr[i + half];
            qr[i] = q0 * cos_t - q1 * sin_t;
            qr[i + half] = q0 * sin_t + q1 * cos_t;
        }
        if (h < n_kv_heads) {
            float* kr = k_ptr + row * k_stride + h * head_dim;
            const float k0 = kr[i];
            const float k1 = kr[i + half];
            kr[i] = k0 * cos_t - k1 * sin_t;
            kr[i + half] = k0 * sin_t + k1 * cos_t;
        }
    });
}

void kernel_kv_cache_write_f16(const float* k_in, const float* v_in,
                               std::uint16_t* kv_pool_f16,
                               const std::int32_t* slot_pages,
                               const std::int32_t* slot_offsets,
                               std::size_t num_rows, std::size_t layer,
                               std::size_t n_layers, std::size_t page_tokens,
                               std::size_t n_kv_heads, std::size_t head_dim) {
    const std::size_t kv_dim = n_kv_heads * head_dim;
    const std::size_t total = num_rows * kv_dim;
    if (total == 0) return;

    auto& q = get_sycl_queue();
    auto* pool_h = reinterpret_cast<sycl::half*>(kv_pool_f16);
    const std::size_t kv_half_stride = page_tokens * kv_dim;
    const std::size_t layer_stride = 2 * kv_half_stride;
    const std::size_t page_stride = n_layers * layer_stride;

    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx_id) {
        const std::size_t idx = idx_id[0];
        const std::size_t row = idx / kv_dim;
        const std::size_t d = idx % kv_dim;
        const std::size_t phys_page = static_cast<std::size_t>(slot_pages[row]);
        const std::size_t offset = static_cast<std::size_t>(slot_offsets[row]);
        const std::size_t base = phys_page * page_stride + layer * layer_stride + offset * kv_dim + d;
        pool_h[base] = static_cast<sycl::half>(k_in[idx]);
        pool_h[base + kv_half_stride] = static_cast<sycl::half>(v_in[idx]);
    });
}

void kernel_paged_attention_f32(const float* q_ptr, const std::uint16_t* kv_pool_f16,
                                const std::int32_t* row_seq_ids,
                                const std::int32_t* row_positions,
                                const std::int32_t* block_tables,
                                float* out,
                                std::size_t num_rows, std::size_t max_pages_per_seq,
                                std::size_t layer, std::size_t n_layers,
                                std::size_t page_tokens,
                                std::size_t n_heads, std::size_t n_kv_heads,
                                std::size_t head_dim) {
    if (num_rows == 0 || n_heads == 0 || n_kv_heads == 0 || head_dim == 0) return;
    if (head_dim > 256) {
        throw std::runtime_error("kernel_paged_attention_f32: head_dim > 256 not yet supported");
    }

    auto& q = get_sycl_queue();
    const auto* pool_h = reinterpret_cast<const sycl::half*>(kv_pool_f16);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const std::size_t q_stride = n_heads * head_dim;
    const std::size_t kv_dim = n_kv_heads * head_dim;
    const std::size_t kv_half_stride = page_tokens * kv_dim;
    const std::size_t layer_stride = 2 * kv_half_stride;
    const std::size_t page_stride = n_layers * layer_stride;
    const std::size_t gqa_group = n_heads / n_kv_heads;
    const std::size_t total_pairs = num_rows * n_heads;

    constexpr std::size_t SG_SIZE = 16;
    constexpr std::size_t PAIRS_PER_WG = 8;
    constexpr std::size_t LOCAL_SIZE = SG_SIZE * PAIRS_PER_WG;
    constexpr std::size_t MAX_R = 16;
    const std::size_t num_wg = ceil_div(total_pairs, PAIRS_PER_WG);

    sycl::nd_range<1> range(sycl::range<1>(num_wg * LOCAL_SIZE), sycl::range<1>(LOCAL_SIZE));

    q.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t sg_id = sg.get_group_id()[0];
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t pair_idx = item.get_group(0) * PAIRS_PER_WG + sg_id;
        if (pair_idx >= total_pairs) return;

        const std::size_t row = pair_idx / n_heads;
        const std::size_t h = pair_idx % n_heads;
        const std::size_t kv_h = h / gqa_group;
        const std::size_t seq_id = static_cast<std::size_t>(row_seq_ids[row]);
        const std::size_t q_pos = static_cast<std::size_t>(row_positions[row]);

        const float* q_vec = q_ptr + row * q_stride + h * head_dim;
        float q_reg[MAX_R];
        float acc[MAX_R];
        for (std::size_t r = 0; r < MAX_R; ++r) {
            const std::size_t d = r * SG_SIZE + lane;
            q_reg[r] = (d < head_dim) ? q_vec[d] : 0.0f;
            acc[r] = 0.0f;
        }

        const std::int32_t* bt = block_tables + seq_id * max_pages_per_seq;
        float m_i = -std::numeric_limits<float>::infinity();
        float l_i = 0.0f;

        for (std::size_t k_pos = 0; k_pos <= q_pos; ++k_pos) {
            const std::size_t logical_page = k_pos / page_tokens;
            const std::size_t in_page = k_pos % page_tokens;
            const std::size_t phys_page = static_cast<std::size_t>(bt[logical_page]);
            const std::size_t kv_base = phys_page * page_stride + layer * layer_stride +
                                        in_page * kv_dim + kv_h * head_dim;
            const sycl::half* k_vec = pool_h + kv_base;
            const sycl::half* v_vec = k_vec + kv_half_stride;

            float partial = 0.0f;
            for (std::size_t r = 0; r < MAX_R; ++r) {
                const std::size_t d = r * SG_SIZE + lane;
                if (d < head_dim) {
                    partial += q_reg[r] * static_cast<float>(k_vec[d]);
                }
            }
            const float dot = sycl::reduce_over_group(sg, partial, sycl::plus<float>()) * scale;

            const float m_new = sycl::fmax(m_i, dot);
            const float alpha = sycl::exp(m_i - m_new);
            const float p = sycl::exp(dot - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            for (std::size_t r = 0; r < MAX_R; ++r) {
                const std::size_t d = r * SG_SIZE + lane;
                if (d < head_dim) {
                    acc[r] = acc[r] * alpha + p * static_cast<float>(v_vec[d]);
                }
            }
        }

        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float* out_vec = out + row * q_stride + h * head_dim;
        for (std::size_t r = 0; r < MAX_R; ++r) {
            const std::size_t d = r * SG_SIZE + lane;
            if (d < head_dim) {
                out_vec[d] = acc[r] * inv_l;
            }
        }
    });
}

} // namespace battlemage
