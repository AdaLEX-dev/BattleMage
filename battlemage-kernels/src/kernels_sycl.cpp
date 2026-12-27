#include "kernels.h"

#include <battlemage/sycl_context.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

namespace battlemage {

namespace {

namespace syclex = sycl::ext::oneapi::experimental::matrix;
namespace syclexp = sycl::ext::oneapi::experimental;
namespace esimd_ns = sycl::ext::intel::esimd;
namespace esimd_xmx = sycl::ext::intel::esimd::xmx;

// Xe2-HPG (Intel Arc B580) native XMX DPAS tile dimensions (SIMD16)
constexpr std::size_t XMX_TM = 8;
constexpr std::size_t XMX_TN = 16;
constexpr std::size_t XMX_TK = 16;

// Ultra-high-intensity prefill XMX work-group tiling:
// 4 x 2 = 8 subgroups (128 work-items), each subgroup computes 32 x 64 (4x4 = 16 DPAS tiles)
constexpr std::size_t WG3_BM = 128;
constexpr std::size_t WG3_BN = 128;

// High-intensity prefill XMX work-group tiling:
// 4 x 2 = 8 subgroups (128 work-items), each subgroup computes 16 x 64 (2x4 = 8 DPAS tiles)
constexpr std::size_t WG2_BM = 64;
constexpr std::size_t WG2_BN = 128;

// Mid-size work-group tiling for interior global joint_matrix GEMM:
// 4 x 2 = 8 subgroups (128 work-items), each subgroup computes 8 x 32 (two 8 x 16 accumulators).
constexpr std::size_t WG_BM = 32;
constexpr std::size_t WG_BN = 64;
constexpr std::size_t WG_SG_M = 4;
constexpr std::size_t WG_SG_N = 2;
constexpr std::size_t WG_SIZE = WG_SG_M * WG_SG_N * 16; // 128

constexpr float LOG2E_F = 1.4426950408889634f;

constexpr std::size_t ceil_div(std::size_t a, std::size_t b) {
    return (a + b - 1) / b;
}

// ----- ESIMD 2D-block-load FP16 GEMM (zero-SLM, prefetch_2d, L2 swizzle, transposed W) -----
template <int GRF, int MT = 2, int NT = 2>
void launch_esimd_f16_gemm(sycl::queue& q,
                           const sycl::half* X, std::size_t ldx,
                           const sycl::half* W, std::size_t ldw,
                           float* Y, std::size_t ldy,
                           std::size_t M, std::size_t N, std::size_t K) {
    constexpr int TM = MT * 8;   // 16 rows per thread (MT=2)
    constexpr int TN = NT * 16;  // 32 cols per thread (NT=2)
    constexpr int WGM = 4, WGN = 4, WG = WGM * WGN; // 64 x 128 per WG
    constexpr int BM = WGM * TM, BN = WGN * TN;
    constexpr int kPanelN = 8;

    const std::size_t nbm = (M + BM - 1) / BM;
    const std::size_t nbn = (N + BN - 1) / BN;
    const unsigned a_w = static_cast<unsigned>(ldx * 2 - 1);
    const unsigned a_h = static_cast<unsigned>(M - 1);
    const unsigned a_p = a_w;
    const unsigned b_w = static_cast<unsigned>(ldw * 2 - 1);
    const unsigned b_h = static_cast<unsigned>(N - 1);
    const unsigned b_p = b_w;
    const unsigned y_w = static_cast<unsigned>(N * 4 - 1);
    const unsigned y_h = static_cast<unsigned>(M - 1);
    const unsigned y_p = static_cast<unsigned>(ldy * 4 - 1);

    const std::uint32_t* Au = reinterpret_cast<const std::uint32_t*>(X);
    const std::uint32_t* Wu = reinterpret_cast<const std::uint32_t*>(W);

    q.submit([&](sycl::handler& h) {
        struct EsimdF16GemmKernel {
            const std::uint32_t* Au;
            const std::uint32_t* Wu;
            float* Y;
            std::size_t M, N, K;
            unsigned a_w, a_h, a_p, b_w, b_h, b_p, y_w, y_h, y_p;
            std::size_t nbm, nbn;

            auto get(syclexp::properties_tag) const {
                return syclexp::properties{sycl::ext::intel::experimental::grf_size<GRF>};
            }

            void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
                const int wg_id = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int tm = lid / WGN;
                const int tn = lid % WGN;

                const int nbm_i = static_cast<int>(nbm);
                const int nbn_i = static_cast<int>(nbn);
                const int wg_per_full = kPanelN * nbm_i;
                const int full_panels = nbn_i / kPanelN;
                int bm, bn;
                if (wg_id < full_panels * wg_per_full) {
                    const int p = wg_id / wg_per_full;
                    const int rem = wg_id - p * wg_per_full;
                    bm = rem / kPanelN;
                    bn = p * kPanelN + (rem % kPanelN);
                } else {
                    const int rem = wg_id - full_panels * wg_per_full;
                    const int rem_n = nbn_i - full_panels * kPanelN;
                    bm = rem / rem_n;
                    bn = full_panels * kPanelN + (rem % rem_n);
                }

                const int m0 = bm * BM + tm * TM;
                const int n0 = bn * BN + tn * TN;
                if (m0 >= static_cast<int>(M) || n0 >= static_cast<int>(N)) return;

                esimd_ns::simd<float, 128> acc[MT][NT];
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) acc[i][j] = 0.0f;

                const auto pfp = syclexp::properties{
                    esimd_ns::cache_hint_L1<esimd_ns::cache_hint::cached>,
                    esimd_ns::cache_hint_L2<esimd_ns::cache_hint::cached>};

                for (std::size_t k = 0; k < K; k += 16) {
                    const int kd = static_cast<int>(k >> 1);
                    esimd_ns::simd<std::uint32_t, TM * 8> a =
                        esimd_ns::load_2d<std::uint32_t, 8, TM, 1, false, false>(
                            Au, a_w, a_h, a_p, kd, m0);
                    esimd_ns::simd<int, 128> b[NT];
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        esimd_ns::simd<std::uint32_t, 128> bw =
                            esimd_ns::load_2d<std::uint32_t, 8, 16, 1, true, false>(
                                Wu, b_w, b_h, b_p, kd, n0 + 16 * j);
                        b[j] = bw.template bit_cast_view<int>();
                    }
                    if (k + 32 < K) {
                        const int kp = static_cast<int>((k + 32) >> 1);
                        esimd_ns::prefetch_2d<std::uint32_t, 8, TM, 1>(Au, a_w, a_h, a_p, kp, m0, pfp);
                        #pragma unroll
                        for (int j = 0; j < NT; ++j)
                            esimd_ns::prefetch_2d<std::uint32_t, 8, 16, 1>(Wu, b_w, b_h, b_p, kp, n0 + 16 * j, pfp);
                    }
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        esimd_ns::simd<std::uint32_t, 64> au = a.template select<64, 1>(64 * i);
                        esimd_ns::simd<int, 64> ai = au.template bit_cast_view<int>();
                        #pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            acc[i][j] = esimd_xmx::dpas<8, 8, float, float, int, int,
                                                        esimd_xmx::dpas_argument_type::fp16,
                                                        esimd_xmx::dpas_argument_type::fp16>(
                                acc[i][j], b[j], ai);
                        }
                    }
                }
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        esimd_ns::store_2d<float, 16, 8>(
                            Y, y_w, y_h, y_p, n0 + 16 * j, m0 + 8 * i, acc[i][j]);
                    }
                }
            }
        };

        h.parallel_for(
            sycl::nd_range<1>(nbm * nbn * WG, WG),
            EsimdF16GemmKernel{Au, Wu, Y, M, N, K,
                               a_w, a_h, a_p, b_w, b_h, b_p, y_w, y_h, y_p, nbm, nbn});
    });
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

    // Tier 0: zero-SLM ESIMD 2D-block-load FP16 GEMM (transposed W loads + 2-step prefetch + L2 swizzle)
    // Requires contiguous row-major A[M, K], W[N, K] (TransposeB), C[M, N] with 64B-aligned bases,
    // K % 16 == 0 (and K divisible by 8 for uint32 half2 pitch), N % 16 == 0 / M >= 16, no bias.
    if constexpr (TransposeB) {
        const bool esimd_aligned =
            (bias_ptr == nullptr) && (ldc == N) &&
            (K % 16 == 0) && (K >= 16) && (M >= 16) && (N >= 16) &&
            ((reinterpret_cast<std::uintptr_t>(a_ptr) & 63u) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(b_ptr) & 63u) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(c_ptr) & 63u) == 0) &&
            (N * sizeof(float) % 64 == 0);
        if (esimd_aligned) {
            const std::size_t nbm = ceil_div(M, 64);
            const std::size_t nbn = ceil_div(N, 128);
            if (nbm * nbn >= 8) {
                if (M >= 256 && N >= 4096) {
                    launch_esimd_f16_gemm<256, 4, 2>(
                        q, reinterpret_cast<const sycl::half*>(a_ptr), K,
                        reinterpret_cast<const sycl::half*>(b_ptr), K,
                        c_ptr, N, M, N, K);
                } else {
                    launch_esimd_f16_gemm<128, 2, 2>(
                        q, reinterpret_cast<const sycl::half*>(a_ptr), K,
                        reinterpret_cast<const sycl::half*>(b_ptr), K,
                        c_ptr, N, M, N, K);
                }
                return;
            }
        }
    }

    // Hardware 2D block loads (joint_matrix_load/store) require aligned row strides
    // (16 bytes = 8 half elements or 4 float elements).
    const bool aligned_strides = ((K % 8 == 0) && (N % 8 == 0) && (ldc % 4 == 0));

    // Tier 1: Ultra-high-intensity XMX kernel: 8 subgroups (128 threads) computing 128 x 128
    // (each subgroup holds 4 x 4 = 16 accumulators -> 2.0 DPAS/load, +50% intensity vs 64x128).
    // Uses 256-GRF mode on Xe2-HPG (~176 GRFs used -> zero spills).
    const bool use_wg3_xmx = (aligned_strides && M >= WG3_BM && N >= WG3_BN && k_full > 0 &&
                              (M % WG3_BM == 0) && (N % WG3_BN == 0) &&
                              (K == k_full) && (bias_ptr == nullptr));

    if (use_wg3_xmx) {
        const std::size_t gm = M / WG3_BM;
        const std::size_t gn = N / WG3_BN;
        sycl::nd_range<2> range(
            sycl::range<2>(gm, gn * WG_SIZE),
            sycl::range<2>(1, WG_SIZE));

        struct XMXGemm128x128Kernel {
            const sycl::half* a_ptr;
            const sycl::half* b_ptr;
            float* c_ptr;
            std::size_t N;
            std::size_t K;
            std::size_t ldc;

            auto get(syclexp::properties_tag) const {
                return syclexp::properties{sycl::ext::intel::experimental::grf_size<256>};
            }

            [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> item) const {
                auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_id()[0];
                const std::size_t sg_m = sg_id / WG_SG_N; // 0..3
                const std::size_t sg_n = sg_id % WG_SG_N; // 0..1

                const std::size_t m0 = item.get_group(0) * WG3_BM + sg_m * (4 * XMX_TM);
                const std::size_t n0 = item.get_group(1) * WG3_BN + sg_n * (4 * XMX_TN);

                constexpr auto layout_b =
                    TransposeB ? syclex::layout::col_major : syclex::layout::row_major;

                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::a,
                                     XMX_TM, XMX_TK, syclex::layout::row_major> tA[4];
                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::b,
                                     XMX_TK, XMX_TN, layout_b> tB[4];
                syclex::joint_matrix<sycl::sub_group, float, syclex::use::accumulator,
                                     XMX_TM, XMX_TN> tC[4][4];

                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        syclex::joint_matrix_fill(sg, tC[i][j], 0.0f);
                    }
                }

                for (std::size_t k0 = 0; k0 < K; k0 += XMX_TK) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        auto pA = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(a_ptr + (m0 + i * XMX_TM) * K + k0);
                        syclex::joint_matrix_load(sg, tA[i], pA, K);
                    }

                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if constexpr (TransposeB) {
                            auto pB = sycl::address_space_cast<
                                sycl::access::address_space::global_space,
                                sycl::access::decorated::no>(b_ptr + (n0 + j * XMX_TN) * K + k0);
                            syclex::joint_matrix_load(sg, tB[j], pB, K);
                        } else {
                            auto pB = sycl::address_space_cast<
                                sycl::access::address_space::global_space,
                                sycl::access::decorated::no>(b_ptr + k0 * N + (n0 + j * XMX_TN));
                            syclex::joint_matrix_load(sg, tB[j], pB, N);
                        }
                    }

                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            syclex::joint_matrix_mad(sg, tC[i][j], tA[i], tB[j], tC[i][j]);
                        }
                    }
                }

                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        auto pC = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(c_ptr + (m0 + i * XMX_TM) * ldc + (n0 + j * XMX_TN));
                        syclex::joint_matrix_store(sg, tC[i][j], pC, ldc, syclex::layout::row_major);
                    }
                }
            }
        };

        q.parallel_for(range, XMXGemm128x128Kernel{a_ptr, b_ptr, c_ptr, N, K, ldc});
        return;
    }

    // Tier 2: High-intensity XMX kernel: 8 subgroups (128 threads) computing 64 x 128 output tile
    // (each subgroup holds 2 x 4 = 8 accumulators -> 2x compute-to-load ratio vs 32x64).
    // Uses 256-GRF mode on Xe2-HPG to keep all tiles resident with zero register spills.
    const bool use_wg2_xmx = (aligned_strides && M >= WG2_BM && N >= WG2_BN && k_full > 0 &&
                              (M % WG2_BM == 0) && (N % WG2_BN == 0) &&
                              (K == k_full) && (bias_ptr == nullptr));

    if (use_wg2_xmx) {
        const std::size_t gm = M / WG2_BM;
        const std::size_t gn = N / WG2_BN;
        sycl::nd_range<2> range(
            sycl::range<2>(gm, gn * WG_SIZE),
            sycl::range<2>(1, WG_SIZE));

        struct XMXGemm64x128Kernel {
            const sycl::half* a_ptr;
            const sycl::half* b_ptr;
            float* c_ptr;
            std::size_t N;
            std::size_t K;
            std::size_t ldc;

            auto get(syclexp::properties_tag) const {
                return syclexp::properties{sycl::ext::intel::experimental::grf_size<256>};
            }

            [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> item) const {
                auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_id()[0];
                const std::size_t sg_m = sg_id / WG_SG_N; // 0..3
                const std::size_t sg_n = sg_id % WG_SG_N; // 0..1

                const std::size_t m0 = item.get_group(0) * WG2_BM + sg_m * (2 * XMX_TM);
                const std::size_t n0 = item.get_group(1) * WG2_BN + sg_n * (4 * XMX_TN);

                constexpr auto layout_b =
                    TransposeB ? syclex::layout::col_major : syclex::layout::row_major;

                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::a,
                                     XMX_TM, XMX_TK, syclex::layout::row_major> tA[2];
                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::b,
                                     XMX_TK, XMX_TN, layout_b> tB[4];
                syclex::joint_matrix<sycl::sub_group, float, syclex::use::accumulator,
                                     XMX_TM, XMX_TN> tC[2][4];

                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        syclex::joint_matrix_fill(sg, tC[i][j], 0.0f);
                    }
                }

                for (std::size_t k0 = 0; k0 < K; k0 += XMX_TK) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        auto pA = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(a_ptr + (m0 + i * XMX_TM) * K + k0);
                        syclex::joint_matrix_load(sg, tA[i], pA, K);
                    }

                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if constexpr (TransposeB) {
                            auto pB = sycl::address_space_cast<
                                sycl::access::address_space::global_space,
                                sycl::access::decorated::no>(b_ptr + (n0 + j * XMX_TN) * K + k0);
                            syclex::joint_matrix_load(sg, tB[j], pB, K);
                        } else {
                            auto pB = sycl::address_space_cast<
                                sycl::access::address_space::global_space,
                                sycl::access::decorated::no>(b_ptr + k0 * N + (n0 + j * XMX_TN));
                            syclex::joint_matrix_load(sg, tB[j], pB, N);
                        }
                    }

                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            syclex::joint_matrix_mad(sg, tC[i][j], tA[i], tB[j], tC[i][j]);
                        }
                    }
                }

                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        auto pC = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(c_ptr + (m0 + i * XMX_TM) * ldc + (n0 + j * XMX_TN));
                        syclex::joint_matrix_store(sg, tC[i][j], pC, ldc, syclex::layout::row_major);
                    }
                }
            }
        };

        q.parallel_for(range, XMXGemm64x128Kernel{a_ptr, b_ptr, c_ptr, N, K, ldc});
        return;
    }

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
                     float rope_theta, const float* rope_freqs, bool neox) {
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
        float inv_freq = sycl::pow(rope_theta, (2.0f * static_cast<float>(i)) / static_cast<float>(head_dim));
        if (rope_freqs) {
            const float ff = rope_freqs[i];
            if (ff != 0.0f) inv_freq *= ff;
        }
        const float theta = pos / inv_freq;
        const float cos_t = sycl::cos(theta);
        const float sin_t = sycl::sin(theta);
        const std::size_t i0 = neox ? i : (2u * i);
        const std::size_t i1 = neox ? (i + half) : (2u * i + 1u);

        if (h < n_heads) {
            float* qr = q_ptr + t * q_stride + h * head_dim;
            const float q0 = qr[i0];
            const float q1 = qr[i1];
            qr[i0] = q0 * cos_t - q1 * sin_t;
            qr[i1] = q0 * sin_t + q1 * cos_t;
        }
        if (h < n_kv_heads) {
            float* kr = k_ptr + t * k_stride + h * head_dim;
            const float k0 = kr[i0];
            const float k1 = kr[i1];
            kr[i0] = k0 * cos_t - k1 * sin_t;
            kr[i1] = k0 * sin_t + k1 * cos_t;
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
    if ((n % 4) == 0) {
        const std::size_t n4 = n / 4;
        auto* y4 = reinterpret_cast<sycl::vec<float, 4>*>(y);
        const auto* x4 = reinterpret_cast<const sycl::vec<float, 4>*>(x);
        q.parallel_for(sycl::range<1>(n4), [=](sycl::id<1> i) {
            y4[i] = y4[i] + x4[i];
        });
        return;
    }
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

void kernel_rms_norm_to_f16(const float* x, std::uint16_t* y_f16, const float* weight,
                            std::size_t rows, std::size_t dim, float eps) {
    if (rows == 0 || dim == 0) return;
    auto& q = get_sycl_queue();
    auto* yh = reinterpret_cast<sycl::half*>(y_f16);
    constexpr std::size_t LOCAL_SIZE = 256;
    sycl::nd_range<1> range(sycl::range<1>(rows * LOCAL_SIZE), sycl::range<1>(LOCAL_SIZE));

    if ((dim % 4) == 0) {
        const std::size_t dim4 = dim / 4;
        q.parallel_for(range, [=](sycl::nd_item<1> item) {
            const std::size_t row = item.get_group(0);
            const std::size_t tid = item.get_local_id(0);
            const auto* x4 = reinterpret_cast<const sycl::vec<float, 4>*>(x + row * dim);
            const auto* w4 = weight ? reinterpret_cast<const sycl::vec<float, 4>*>(weight) : nullptr;
            auto* y4 = reinterpret_cast<sycl::vec<sycl::half, 4>*>(yh + row * dim);

            float sum_sq = 0.0f;
            for (std::size_t i = tid; i < dim4; i += LOCAL_SIZE) {
                const auto v = x4[i];
                sum_sq += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
            }
            sum_sq = sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
            const float inv_rms = sycl::rsqrt(sum_sq / static_cast<float>(dim) + eps);

            for (std::size_t i = tid; i < dim4; i += LOCAL_SIZE) {
                const auto v = x4[i];
                const auto w = w4 ? w4[i] : sycl::vec<float, 4>(1.0f);
                y4[i] = sycl::vec<sycl::half, 4>(
                    static_cast<sycl::half>(v[0] * inv_rms * w[0]),
                    static_cast<sycl::half>(v[1] * inv_rms * w[1]),
                    static_cast<sycl::half>(v[2] * inv_rms * w[2]),
                    static_cast<sycl::half>(v[3] * inv_rms * w[3]));
            }
        });
        return;
    }

    q.parallel_for(range, [=](sycl::nd_item<1> item) {
        const std::size_t row = item.get_group(0);
        const std::size_t tid = item.get_local_id(0);
        const float* x_row = x + row * dim;
        sycl::half* y_row = yh + row * dim;

        float sum_sq = 0.0f;
        for (std::size_t i = tid; i < dim; i += LOCAL_SIZE) {
            const float v = x_row[i];
            sum_sq += v * v;
        }
        sum_sq = sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
        const float inv_rms = sycl::rsqrt(sum_sq / static_cast<float>(dim) + eps);

        for (std::size_t i = tid; i < dim; i += LOCAL_SIZE) {
            const float w = weight ? weight[i] : 1.0f;
            y_row[i] = static_cast<sycl::half>(x_row[i] * inv_rms * w);
        }
    });
}

void kernel_add_rms_norm_to_f16(float* hidden, const float* delta, std::uint16_t* y_f16,
                                const float* weight, std::size_t rows, std::size_t dim, float eps) {
    if (rows == 0 || dim == 0) return;
    auto& q = get_sycl_queue();
    auto* yh = reinterpret_cast<sycl::half*>(y_f16);
    constexpr std::size_t LOCAL_SIZE = 256;
    sycl::nd_range<1> range(sycl::range<1>(rows * LOCAL_SIZE), sycl::range<1>(LOCAL_SIZE));

    if ((dim % 4) == 0) {
        const std::size_t dim4 = dim / 4;
        q.parallel_for(range, [=](sycl::nd_item<1> item) {
            const std::size_t row = item.get_group(0);
            const std::size_t tid = item.get_local_id(0);
            auto* h4 = reinterpret_cast<sycl::vec<float, 4>*>(hidden + row * dim);
            const auto* d4 = reinterpret_cast<const sycl::vec<float, 4>*>(delta + row * dim);
            const auto* w4 = weight ? reinterpret_cast<const sycl::vec<float, 4>*>(weight) : nullptr;
            auto* y4 = reinterpret_cast<sycl::vec<sycl::half, 4>*>(yh + row * dim);

            float sum_sq = 0.0f;
            for (std::size_t i = tid; i < dim4; i += LOCAL_SIZE) {
                const auto v = h4[i] + d4[i];
                h4[i] = v;
                sum_sq += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
            }
            sum_sq = sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
            const float inv_rms = sycl::rsqrt(sum_sq / static_cast<float>(dim) + eps);

            for (std::size_t i = tid; i < dim4; i += LOCAL_SIZE) {
                const auto v = h4[i];
                const auto w = w4 ? w4[i] : sycl::vec<float, 4>(1.0f);
                y4[i] = sycl::vec<sycl::half, 4>(
                    static_cast<sycl::half>(v[0] * inv_rms * w[0]),
                    static_cast<sycl::half>(v[1] * inv_rms * w[1]),
                    static_cast<sycl::half>(v[2] * inv_rms * w[2]),
                    static_cast<sycl::half>(v[3] * inv_rms * w[3]));
            }
        });
        return;
    }

    q.parallel_for(range, [=](sycl::nd_item<1> item) {
        const std::size_t row = item.get_group(0);
        const std::size_t tid = item.get_local_id(0);
        float* h_row = hidden + row * dim;
        const float* d_row = delta + row * dim;
        sycl::half* y_row = yh + row * dim;

        float sum_sq = 0.0f;
        for (std::size_t i = tid; i < dim; i += LOCAL_SIZE) {
            const float v = h_row[i] + d_row[i];
            h_row[i] = v;
            sum_sq += v * v;
        }
        sum_sq = sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
        const float inv_rms = sycl::rsqrt(sum_sq / static_cast<float>(dim) + eps);

        for (std::size_t i = tid; i < dim; i += LOCAL_SIZE) {
            const float w = weight ? weight[i] : 1.0f;
            y_row[i] = static_cast<sycl::half>(h_row[i] * inv_rms * w);
        }
    });
}

void kernel_swiglu_split_to_f16(const float* gate_up, std::uint16_t* out_f16,
                                std::size_t rows, std::size_t ffn_dim) {
    const std::size_t total = rows * ffn_dim;
    if (total == 0) return;
    auto& q = get_sycl_queue();
    auto* oh = reinterpret_cast<sycl::half*>(out_f16);
    const std::size_t row_stride = 2 * ffn_dim;
    if ((ffn_dim % 4) == 0) {
        const std::size_t ffn4 = ffn_dim / 4;
        const std::size_t total4 = rows * ffn4;
        const std::size_t row_stride4 = 2 * ffn4;
        auto* out4 = reinterpret_cast<sycl::vec<sycl::half, 4>*>(oh);
        q.parallel_for(sycl::range<1>(total4), [=](sycl::id<1> idx_id) {
            const std::size_t idx = idx_id[0];
            const std::size_t r = idx / ffn4;
            const std::size_t d = idx % ffn4;
            const auto* base4 = reinterpret_cast<const sycl::vec<float, 4>*>(gate_up + r * row_stride);
            const auto gv = base4[d];
            const auto uv = base4[d + ffn4];
            sycl::vec<sycl::half, 4> res;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float g = gv[k];
                const float s = g / (1.0f + sycl::native::exp2(-g * LOG2E_F));
                res[k] = static_cast<sycl::half>(s * uv[k]);
            }
            out4[idx] = res;
        });
        (void)row_stride4;
        return;
    }
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx_id) {
        const std::size_t idx = idx_id[0];
        const std::size_t r = idx / ffn_dim;
        const std::size_t d = idx % ffn_dim;
        const float* base = gate_up + r * row_stride;
        const float g = base[d];
        const float u = base[d + ffn_dim];
        const float s = g / (1.0f + sycl::native::exp2(-g * LOG2E_F));
        oh[idx] = static_cast<sycl::half>(s * u);
    });
}

void kernel_split_qkv_f32(const float* qkv, float* q_out, float* k_out, float* v_out,
                          std::size_t num_rows, std::size_t embd_dim, std::size_t kv_dim) {
    const std::size_t qkv_dim = embd_dim + 2 * kv_dim;
    const std::size_t total = num_rows * qkv_dim;
    if (total == 0) return;
    auto& q = get_sycl_queue();
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx_id) {
        const std::size_t idx = idx_id[0];
        const std::size_t r = idx / qkv_dim;
        const std::size_t c = idx % qkv_dim;
        const float val = qkv[idx];
        if (c < embd_dim) {
            q_out[r * embd_dim + c] = val;
        } else if (c < embd_dim + kv_dim) {
            k_out[r * kv_dim + (c - embd_dim)] = val;
        } else {
            v_out[r * kv_dim + (c - embd_dim - kv_dim)] = val;
        }
    });
}

void kernel_argmax_f32(const float* logits, std::int32_t* out_ids,
                       std::size_t batch_size, std::size_t vocab_size) {
    if (batch_size == 0 || vocab_size == 0) return;
    auto& q = get_sycl_queue();
    constexpr std::size_t LOCAL_SIZE = 256;
    constexpr std::size_t NUM_SG = LOCAL_SIZE / 16;
    sycl::nd_range<1> range(sycl::range<1>(batch_size * LOCAL_SIZE), sycl::range<1>(LOCAL_SIZE));

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_val(NUM_SG, h);
        sycl::local_accessor<std::int32_t, 1> sm_idx(NUM_SG, h);
        h.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t b = item.get_group(0);
            const std::size_t tid = item.get_local_id(0);
            const std::size_t sg_id = sg.get_group_id()[0];
            const std::size_t lane = sg.get_local_id()[0];
            const float* row = logits + b * vocab_size;

            float best_v = -std::numeric_limits<float>::infinity();
            std::int32_t best_i = 0;
            if ((vocab_size % 4) == 0) {
                const std::size_t v4 = vocab_size / 4;
                const auto* row4 = reinterpret_cast<const sycl::vec<float, 4>*>(row);
                for (std::size_t i = tid; i < v4; i += LOCAL_SIZE) {
                    const auto vec = row4[i];
                    const std::int32_t base = static_cast<std::int32_t>(i * 4);
                    if (vec[0] > best_v) { best_v = vec[0]; best_i = base + 0; }
                    if (vec[1] > best_v) { best_v = vec[1]; best_i = base + 1; }
                    if (vec[2] > best_v) { best_v = vec[2]; best_i = base + 2; }
                    if (vec[3] > best_v) { best_v = vec[3]; best_i = base + 3; }
                }
            } else {
                for (std::size_t i = tid; i < vocab_size; i += LOCAL_SIZE) {
                    const float v = row[i];
                    if (v > best_v) {
                        best_v = v;
                        best_i = static_cast<std::int32_t>(i);
                    }
                }
            }

            // Subgroup butterfly reduction keeping smallest index on ties
            #pragma unroll
            for (std::uint32_t offset = 8; offset > 0; offset >>= 1) {
                const float ov = sycl::shift_group_left(sg, best_v, offset);
                const std::int32_t oi = sycl::shift_group_left(sg, best_i, offset);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0) {
                sm_val[sg_id] = best_v;
                sm_idx[sg_id] = best_i;
            }
            sycl::group_barrier(item.get_group());

            if (sg_id == 0) {
                float gv = sm_val[lane];
                std::int32_t gi = sm_idx[lane];
                #pragma unroll
                for (std::uint32_t offset = 8; offset > 0; offset >>= 1) {
                    const float ov = sycl::shift_group_left(sg, gv, offset);
                    const std::int32_t oi = sycl::shift_group_left(sg, gi, offset);
                    if (ov > gv || (ov == gv && oi < gi)) {
                        gv = ov;
                        gi = oi;
                    }
                }
                if (lane == 0) {
                    out_ids[b] = gi;
                }
            }
        });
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

} // namespace

void kernel_matmul_xmx_i8_i32(const std::int8_t* a_ptr, const std::int8_t* b_ptr, std::int32_t* c_ptr,
                              std::size_t M, std::size_t N, std::size_t K) {
    if (M == 0 || N == 0 || K == 0) return;
    auto& q = get_sycl_queue();

    constexpr std::size_t TM = 8;
    constexpr std::size_t TN = 16;
    constexpr std::size_t TK = 32;

    const bool aligned = ((K % 16 == 0) && (N % 16 == 0));
    const bool use_wg2_i8 = (aligned && M >= WG2_BM && N >= WG2_BN &&
                             (M % WG2_BM == 0) && (N % WG2_BN == 0) && (K % TK == 0));
    if (use_wg2_i8) {
        const std::size_t gm = M / WG2_BM;
        const std::size_t gn = N / WG2_BN;
        sycl::nd_range<2> range(sycl::range<2>(gm, gn * WG_SIZE), sycl::range<2>(1, WG_SIZE));

        struct XMXI8Gemm64x128Kernel {
            const std::int8_t* a_ptr;
            const std::int8_t* b_ptr;
            std::int32_t* c_ptr;
            std::size_t N;
            std::size_t K;

            auto get(syclexp::properties_tag) const {
                return syclexp::properties{sycl::ext::intel::experimental::grf_size<256>};
            }

            [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> item) const {
                auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_id()[0];
                const std::size_t sg_m = sg_id / WG_SG_N;
                const std::size_t sg_n = sg_id % WG_SG_N;

                const std::size_t m0 = item.get_group(0) * WG2_BM + sg_m * (2 * TM);
                const std::size_t n0 = item.get_group(1) * WG2_BN + sg_n * (4 * TN);

                syclex::joint_matrix<sycl::sub_group, std::int8_t, syclex::use::a,
                                     TM, TK, syclex::layout::row_major> tA[2];
                syclex::joint_matrix<sycl::sub_group, std::int8_t, syclex::use::b,
                                     TK, TN, syclex::layout::row_major> tB[4];
                syclex::joint_matrix<sycl::sub_group, std::int32_t, syclex::use::accumulator,
                                     TM, TN> tC[2][4];

                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        syclex::joint_matrix_fill(sg, tC[i][j], 0);
                    }
                }
                for (std::size_t k0 = 0; k0 < K; k0 += TK) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        auto pA = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(a_ptr + (m0 + i * TM) * K + k0);
                        syclex::joint_matrix_load(sg, tA[i], pA, K);
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        auto pB = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(b_ptr + k0 * N + (n0 + j * TN));
                        syclex::joint_matrix_load(sg, tB[j], pB, N);
                    }
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            syclex::joint_matrix_mad(sg, tC[i][j], tA[i], tB[j], tC[i][j]);
                        }
                    }
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        auto pC = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(c_ptr + (m0 + i * TM) * N + (n0 + j * TN));
                        syclex::joint_matrix_store(sg, tC[i][j], pC, N, syclex::layout::row_major);
                    }
                }
            }
        };

        q.parallel_for(range, XMXI8Gemm64x128Kernel{a_ptr, b_ptr, c_ptr, N, K});
        return;
    }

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

void kernel_embedding_q4_to_f32(const std::int32_t* tokens, const std::uint32_t* packed,
                                const std::uint16_t* scales, float* out,
                                std::size_t seq_len, std::size_t embd_dim, std::size_t vocab_size) {
    const std::size_t num_groups = embd_dim / 32;
    const std::size_t total_words = seq_len * num_groups * 4;
    if (total_words == 0) return;
    auto& q = get_sycl_queue();
    const auto* scales_h = reinterpret_cast<const sycl::half*>(scales);

    q.parallel_for(sycl::range<1>(total_words), [=](sycl::id<1> id) {
        const std::size_t idx = id[0];
        const std::size_t w = idx & 3u;
        const std::size_t g_flat = idx >> 2;
        const std::size_t g = g_flat % num_groups;
        const std::size_t t = g_flat / num_groups;
        const std::int32_t tok = tokens[t];
        float* dst = out + t * embd_dim + g * 32 + w * 8;
        if (tok < 0 || static_cast<std::size_t>(tok) >= vocab_size) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) dst[k] = 0.0f;
            return;
        }
        const std::size_t rg = static_cast<std::size_t>(tok) * num_groups + g;
        const float scale = static_cast<float>(scales_h[rg]);
        const std::uint32_t p = packed[rg * 4 + w];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            dst[k] = static_cast<float>(static_cast<int>((p >> (k * 4)) & 0xFu) - 8) * scale;
        }
    });
}

void kernel_embedding_q3_to_f32(const std::int32_t* tokens, const std::uint32_t* packed,
                                const std::uint16_t* scales, float* out,
                                std::size_t seq_len, std::size_t embd_dim, std::size_t vocab_size) {
    const std::size_t num_groups = embd_dim / 32;
    const std::size_t total_groups = seq_len * num_groups;
    if (total_groups == 0) return;
    auto& q = get_sycl_queue();
    const auto* scales_h = reinterpret_cast<const sycl::half*>(scales);

    q.parallel_for(sycl::range<1>(total_groups), [=](sycl::id<1> id) {
        const std::size_t idx = id[0];
        const std::size_t g = idx % num_groups;
        const std::size_t t = idx / num_groups;
        const std::int32_t tok = tokens[t];
        float* dst = out + t * embd_dim + g * 32;
        if (tok < 0 || static_cast<std::size_t>(tok) >= vocab_size) {
            for (int i = 0; i < 32; ++i) dst[i] = 0.0f;
            return;
        }
        const std::size_t rg = static_cast<std::size_t>(tok) * num_groups + g;
        const float scale = static_cast<float>(scales_h[rg]);
        std::uint32_t vals[32];
        unpack_q3_group(packed + rg * 3, vals);
        for (int i = 0; i < 32; ++i) {
            dst[i] = static_cast<float>(static_cast<int>(vals[i]) - 4) * scale;
        }
    });
}

void kernel_embedding_fp8_to_f32(const std::int32_t* tokens, const std::uint8_t* weights_fp8,
                                 const float* row_scales, float* out,
                                 std::size_t seq_len, std::size_t embd_dim, std::size_t vocab_size) {
    const std::size_t total = seq_len * embd_dim;
    if (total == 0) return;
    auto& q = get_sycl_queue();
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
        const std::size_t idx = id[0];
        const std::size_t t = idx / embd_dim;
        const std::size_t d = idx % embd_dim;
        const std::int32_t tok = tokens[t];
        if (tok >= 0 && static_cast<std::size_t>(tok) < vocab_size) {
            const std::size_t r = static_cast<std::size_t>(tok);
            out[idx] = fp8_e4m3_to_f32_dev(weights_fp8[r * embd_dim + d]) * row_scales[r];
        } else {
            out[idx] = 0.0f;
        }
    });
}

void kernel_dequant_q4_to_f16(const std::uint32_t* packed, const std::uint16_t* scales,
                              std::uint16_t* out_f16, std::size_t rows, std::size_t cols) {
    if (rows == 0 || cols == 0) return;
    auto& q = get_sycl_queue();
    const std::size_t num_groups = cols / 32;
    const std::size_t total_words = rows * num_groups * 4;
    const auto* scales_h = reinterpret_cast<const sycl::half*>(scales);
    auto* out_v8 = reinterpret_cast<sycl::vec<sycl::half, 8>*>(out_f16);

    // 1 work-item per uint32_t (8 nibbles -> 1 coalesced 16-byte half8 store)
    q.parallel_for(sycl::range<1>(total_words), [=](sycl::id<1> wid) {
        const std::size_t idx = wid[0];
        const std::size_t g_idx = idx >> 2;
        const float scale = static_cast<float>(scales_h[g_idx]);
        const std::uint32_t p = packed[idx];
        sycl::vec<sycl::half, 8> v;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int qi = static_cast<int>((p >> (k * 4)) & 0x0Fu) - 8;
            v[k] = static_cast<sycl::half>(static_cast<float>(qi) * scale);
        }
        out_v8[idx] = v;
    });
}

namespace {

// Fused Zero-Staging W4A16 XMX Prefill Kernel for BMG-Q4 (v6):
// - Cooperative coalesced 32B-sector uint4 loads + 4x-reduced half2 unpack into 18 KiB SLM
//   (128 rows x 36 half2 stride = 144 B, 16B-aligned -> zero 32-bank conflicts on BOTH
//   128-bit SLM stores and 128-bit SLM loads!).
// - Zero unpack ALU inside DPAS loop; full 4x4 back-to-back 16-DPAS systolic burst
//   matching XMXGemm128x128Kernel, M-fastest L2 launch order (~112 GRFs in 256-GRF mode).
template <int SG_M_TILES>
void launch_w4a16_xmx_gemm_f16_f32(sycl::queue& q,
                                   const sycl::half* a_ptr,
                                   const std::uint32_t* w_packed,
                                   const sycl::half* scales_h,
                                   float* c_ptr,
                                   std::size_t M,
                                   std::size_t N,
                                   std::size_t K) {
    constexpr std::size_t BM = WG_SG_M * SG_M_TILES * XMX_TM;
    constexpr std::size_t BN = WG_SG_N * 4 * XMX_TN; // 128
    constexpr std::size_t SM_ROW_STRIDE = 36;        // 36 half2 = 144 B: 16B-aligned, 4 mod 32 -> conflict-free

    const std::size_t gm = M / BM;
    const std::size_t gn = N / BN;
    sycl::nd_range<1> range(
        sycl::range<1>(gm * gn * WG_SIZE),
        sycl::range<1>(WG_SIZE));

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half2, 1> sm_b2(128 * SM_ROW_STRIDE, h);

        struct FusedW4A16XMXKernel {
            const sycl::half* a_ptr;
            const std::uint32_t* w_packed;
            const sycl::half* scales_h;
            float* c_ptr;
            std::size_t N;
            std::size_t K;
            std::size_t gm;
            sycl::local_accessor<sycl::half2, 1> sm_b2;

            auto get(syclexp::properties_tag) const {
                return syclexp::properties{sycl::ext::intel::experimental::grf_size<256>};
            }

            [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
                const std::size_t wg_id = item.get_group(0);
                const std::size_t bn_idx = wg_id / gm;
                const std::size_t bm_idx = wg_id % gm;

                auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_id()[0];
                const std::size_t lane = sg.get_local_id()[0];
                const std::size_t sg_m = sg_id / WG_SG_N;
                const std::size_t sg_n = sg_id % WG_SG_N;

                const std::size_t m0 = bm_idx * BM + sg_m * (SG_M_TILES * XMX_TM);
                const std::size_t wg_n0 = bn_idx * BN;
                const std::size_t n0 = wg_n0 + sg_n * (4 * XMX_TN);
                const std::size_t num_groups = K / 32;

                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::a,
                                     XMX_TM, XMX_TK, syclex::layout::row_major> tA[SG_M_TILES];
                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::b,
                                     XMX_TK, XMX_TN, syclex::layout::row_major> tB[4];
                syclex::joint_matrix<sycl::sub_group, float, syclex::use::accumulator,
                                     XMX_TM, XMX_TN> tC[SG_M_TILES][4];

                #pragma unroll
                for (int i = 0; i < SG_M_TILES; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        syclex::joint_matrix_fill(sg, tC[i][j], 0.0f);
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    syclex::joint_matrix_fill(sg, tB[j], sycl::half(0.0f));
                }

                const sycl::half2 h_bias_c(static_cast<sycl::half>(-1032.0f),
                                           static_cast<sycl::half>(-1032.0f));

                for (std::size_t g0 = 0; g0 < num_groups; g0 += 2) {
                    // 1) Cooperative coalesced 32B-sector load + half2 unpack + 16B-aligned SLM store
                    const std::size_t sub_row = lane >> 1;
                    const std::size_t sub_dg = lane & 1;
                    #pragma unroll
                    for (std::size_t step = 0; step < 2; ++step) {
                        const std::size_t r = step * 64 + sg_id * 8 + sub_row;
                        const std::size_t n_row = wg_n0 + r;
                        const std::size_t g_cur = g0 + sub_dg;
                        const std::size_t rg = n_row * num_groups + g_cur;
                        const auto pw = *reinterpret_cast<const sycl::vec<std::uint32_t, 4>*>(
                            w_packed + rg * 4);
                        const sycl::half h_sc = scales_h[rg];
                        const sycl::half2 h_sc2(h_sc, h_sc);
                        const std::size_t dst = r * SM_ROW_STRIDE + sub_dg * 16;

                        auto unpack_store = [&](std::uint32_t p, std::size_t off) {
                            const auto q04 = (sycl::bit_cast<sycl::half2>((p & 0x000F000Fu) | 0x64006400u) + h_bias_c) * h_sc2;
                            const auto q15 = (sycl::bit_cast<sycl::half2>(((p >> 4) & 0x000F000Fu) | 0x64006400u) + h_bias_c) * h_sc2;
                            const auto q26 = (sycl::bit_cast<sycl::half2>(((p >> 8) & 0x000F000Fu) | 0x64006400u) + h_bias_c) * h_sc2;
                            const auto q37 = (sycl::bit_cast<sycl::half2>(((p >> 12) & 0x000F000Fu) | 0x64006400u) + h_bias_c) * h_sc2;
                            *reinterpret_cast<sycl::vec<sycl::half, 8>*>(&sm_b2[dst + off + 0]) =
                                sycl::vec<sycl::half, 8>(
                                    q04[0], q15[0], q26[0], q37[0],
                                    q04[1], q15[1], q26[1], q37[1]);
                        };
                        unpack_store(pw.x(), 0);
                        unpack_store(pw.y(), 4);
                        unpack_store(pw.z(), 8);
                        unpack_store(pw.w(), 12);
                    }
                    sycl::group_barrier(item.get_group());

                    // 2) Pure zero-unpack 4x4 DPAS burst over 4 K=16 steps (K_BLOCK = 64)
                    for (std::size_t tk = 0; tk < 4; ++tk) {
                        const std::size_t k0 = g0 * 32 + tk * XMX_TK;
                        #pragma unroll
                        for (int i = 0; i < SG_M_TILES; ++i) {
                            auto pA = sycl::address_space_cast<
                                sycl::access::address_space::global_space,
                                sycl::access::decorated::no>(a_ptr + (m0 + i * XMX_TM) * K + k0);
                            syclex::joint_matrix_load(sg, tA[i], pA, K);
                        }
                        const std::size_t k_base = tk * 8;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const std::size_t r_local = sg_n * 64 + j * 16 + lane;
                            const std::size_t base_idx = r_local * SM_ROW_STRIDE + k_base;
                            auto wd = sycl::ext::oneapi::detail::get_wi_data(sg, tB[j]);
                            const auto v0 = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(&sm_b2[base_idx + 0]);
                            const auto v1 = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(&sm_b2[base_idx + 4]);
                            wd[0]  = v0[0]; wd[1]  = v0[1]; wd[2]  = v0[2]; wd[3]  = v0[3];
                            wd[4]  = v0[4]; wd[5]  = v0[5]; wd[6]  = v0[6]; wd[7]  = v0[7];
                            wd[8]  = v1[0]; wd[9]  = v1[1]; wd[10] = v1[2]; wd[11] = v1[3];
                            wd[12] = v1[4]; wd[13] = v1[5]; wd[14] = v1[6]; wd[15] = v1[7];
                        }
                        #pragma unroll
                        for (int i = 0; i < SG_M_TILES; ++i) {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                syclex::joint_matrix_mad(sg, tC[i][j], tA[i], tB[j], tC[i][j]);
                            }
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                #pragma unroll
                for (int i = 0; i < SG_M_TILES; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        auto pC = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(c_ptr + (m0 + i * XMX_TM) * N + (n0 + j * XMX_TN));
                        syclex::joint_matrix_store(sg, tC[i][j], pC, N, syclex::layout::row_major);
                    }
                }
            }
        };

        h.parallel_for(range, FusedW4A16XMXKernel{
            a_ptr, w_packed, scales_h, c_ptr, N, K, gm, sm_b2});
    });
}

// Fused Zero-Staging W4A16 Prefill Gate+Up+SwiGLU -> FP16 Kernel for BMG-Q4:
// - Computes 64 gate columns + 64 up columns (128 total columns) per workgroup for BM=128.
// - Fits in 64 accumulator GRFs (tC_g[4][2] + tC_u[4][2]) + 16 tA + 16 tB = ~96 GRFs -> zero spills!
// - 17 KiB SLM (64 gate + 64 up rows x 34 half2 stride), shared tA[4] halving activation traffic,
//   and fused in-register SwiGLU storing FP16 directly (zero FP32 ffn_gu round-trip).
template <int SG_M_TILES>
void launch_w4a16_gate_up_swiglu_f16(sycl::queue& q,
                                     const sycl::half* a_ptr,
                                     const std::uint32_t* w_packed,
                                     const sycl::half* scales_h,
                                     sycl::half* out_h,
                                     std::size_t M,
                                     std::size_t ffn_dim,
                                     std::size_t K) {
    constexpr std::size_t BM = WG_SG_M * SG_M_TILES * XMX_TM;
    constexpr std::size_t BN = WG_SG_N * 2 * XMX_TN; // 64 gate + 64 up
    constexpr std::size_t SM_ROW_STRIDE = 36;        // 36 half2 = 144 B: 16B-aligned, 4 mod 32 -> conflict-free

    const std::size_t gm = M / BM;
    const std::size_t gn = ffn_dim / BN;
    sycl::nd_range<1> range(
        sycl::range<1>(gm * gn * WG_SIZE),
        sycl::range<1>(WG_SIZE));

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half2, 1> sm_b2(128 * SM_ROW_STRIDE, h);

        struct FusedW4A16GateUpSwiGLUKernel {
            const sycl::half* a_ptr;
            const std::uint32_t* w_packed;
            const sycl::half* scales_h;
            sycl::half* out_h;
            std::size_t ffn_dim;
            std::size_t K;
            std::size_t gm;
            sycl::local_accessor<sycl::half2, 1> sm_b2;

            auto get(syclexp::properties_tag) const {
                return syclexp::properties{sycl::ext::intel::experimental::grf_size<256>};
            }

            [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
                const std::size_t wg_id = item.get_group(0);
                const std::size_t bn_idx = wg_id / gm;
                const std::size_t bm_idx = wg_id % gm;

                auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_id()[0];
                const std::size_t lane = sg.get_local_id()[0];
                const std::size_t sg_m = sg_id / WG_SG_N;
                const std::size_t sg_n = sg_id % WG_SG_N;

                const std::size_t m0 = bm_idx * BM + sg_m * (SG_M_TILES * XMX_TM);
                const std::size_t wg_n0 = bn_idx * BN;
                const std::size_t n0 = wg_n0 + sg_n * (2 * XMX_TN);
                const std::size_t num_groups = K / 32;

                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::a,
                                     XMX_TM, XMX_TK, syclex::layout::row_major> tA[SG_M_TILES];
                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::b,
                                     XMX_TK, XMX_TN, syclex::layout::row_major> tB0, tB1;
                syclex::joint_matrix<sycl::sub_group, float, syclex::use::accumulator,
                                     XMX_TM, XMX_TN> tC_g[SG_M_TILES][2];
                syclex::joint_matrix<sycl::sub_group, float, syclex::use::accumulator,
                                     XMX_TM, XMX_TN> tC_u[SG_M_TILES][2];

                #pragma unroll
                for (int i = 0; i < SG_M_TILES; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        syclex::joint_matrix_fill(sg, tC_g[i][j], 0.0f);
                        syclex::joint_matrix_fill(sg, tC_u[i][j], 0.0f);
                    }
                }
                syclex::joint_matrix_fill(sg, tB0, sycl::half(0.0f));
                syclex::joint_matrix_fill(sg, tB1, sycl::half(0.0f));

                const sycl::half2 h_bias_c(static_cast<sycl::half>(-1032.0f),
                                           static_cast<sycl::half>(-1032.0f));

                for (std::size_t g0 = 0; g0 < num_groups; g0 += 2) {
                    const std::size_t sub_row = lane >> 1;
                    const std::size_t sub_dg = lane & 1;
                    const std::size_t g_cur = g0 + sub_dg;
                    // step=0: 64 gate rows -> slm[0..63], step=1: 64 up rows -> slm[64..127]
                    #pragma unroll
                    for (std::size_t step = 0; step < 2; ++step) {
                        const std::size_t r = sg_id * 8 + sub_row;
                        const std::size_t n_row = wg_n0 + r + (step == 0 ? 0 : ffn_dim);
                        const std::size_t rg = n_row * num_groups + g_cur;
                        const auto pw = *reinterpret_cast<const sycl::vec<std::uint32_t, 4>*>(
                            w_packed + rg * 4);
                        const sycl::half h_sc = scales_h[rg];
                        const sycl::half2 h_sc2(h_sc, h_sc);
                        const std::size_t dst = (step * 64 + r) * SM_ROW_STRIDE + sub_dg * 16;
                        auto store_grp = [&](std::uint32_t p, std::size_t off) {
                            const auto q04 = (sycl::bit_cast<sycl::half2>((p & 0x000F000Fu) | 0x64006400u) + h_bias_c) * h_sc2;
                            const auto q15 = (sycl::bit_cast<sycl::half2>(((p >> 4) & 0x000F000Fu) | 0x64006400u) + h_bias_c) * h_sc2;
                            const auto q26 = (sycl::bit_cast<sycl::half2>(((p >> 8) & 0x000F000Fu) | 0x64006400u) + h_bias_c) * h_sc2;
                            const auto q37 = (sycl::bit_cast<sycl::half2>(((p >> 12) & 0x000F000Fu) | 0x64006400u) + h_bias_c) * h_sc2;
                            *reinterpret_cast<sycl::vec<sycl::half, 8>*>(&sm_b2[dst + off + 0]) =
                                sycl::vec<sycl::half, 8>(
                                    q04[0], q15[0], q26[0], q37[0],
                                    q04[1], q15[1], q26[1], q37[1]);
                        };
                        store_grp(pw.x(), 0);
                        store_grp(pw.y(), 4);
                        store_grp(pw.z(), 8);
                        store_grp(pw.w(), 12);
                    }
                    sycl::group_barrier(item.get_group());

                    for (std::size_t tk = 0; tk < 4; ++tk) {
                        const std::size_t k0 = g0 * 32 + tk * XMX_TK;
                        #pragma unroll
                        for (int i = 0; i < SG_M_TILES; ++i) {
                            auto pA = sycl::address_space_cast<
                                sycl::access::address_space::global_space,
                                sycl::access::decorated::no>(a_ptr + (m0 + i * XMX_TM) * K + k0);
                            syclex::joint_matrix_load(sg, tA[i], pA, K);
                        }
                        const std::size_t k_base = tk * 8;
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const std::size_t r_gate = sg_n * 32 + j * 16 + lane;
                            const std::size_t r_up = 64 + r_gate;
                            const std::size_t b_gate = r_gate * SM_ROW_STRIDE + k_base;
                            const std::size_t b_up = r_up * SM_ROW_STRIDE + k_base;

                            auto wd_g = sycl::ext::oneapi::detail::get_wi_data(sg, tB0);
                            const auto vg0 = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(&sm_b2[b_gate + 0]);
                            const auto vg1 = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(&sm_b2[b_gate + 4]);
                            wd_g[0]  = vg0[0]; wd_g[1]  = vg0[1]; wd_g[2]  = vg0[2]; wd_g[3]  = vg0[3];
                            wd_g[4]  = vg0[4]; wd_g[5]  = vg0[5]; wd_g[6]  = vg0[6]; wd_g[7]  = vg0[7];
                            wd_g[8]  = vg1[0]; wd_g[9]  = vg1[1]; wd_g[10] = vg1[2]; wd_g[11] = vg1[3];
                            wd_g[12] = vg1[4]; wd_g[13] = vg1[5]; wd_g[14] = vg1[6]; wd_g[15] = vg1[7];
                            auto wd_u = sycl::ext::oneapi::detail::get_wi_data(sg, tB1);
                            const auto vu0 = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(&sm_b2[b_up + 0]);
                            const auto vu1 = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(&sm_b2[b_up + 4]);
                            wd_u[0]  = vu0[0]; wd_u[1]  = vu0[1]; wd_u[2]  = vu0[2]; wd_u[3]  = vu0[3];
                            wd_u[4]  = vu0[4]; wd_u[5]  = vu0[5]; wd_u[6]  = vu0[6]; wd_u[7]  = vu0[7];
                            wd_u[8]  = vu1[0]; wd_u[9]  = vu1[1]; wd_u[10] = vu1[2]; wd_u[11] = vu1[3];
                            wd_u[12] = vu1[4]; wd_u[13] = vu1[5]; wd_u[14] = vu1[6]; wd_u[15] = vu1[7];
                            #pragma unroll
                            for (int i = 0; i < SG_M_TILES; ++i) {
                                syclex::joint_matrix_mad(sg, tC_g[i][j], tA[i], tB0, tC_g[i][j]);
                                syclex::joint_matrix_mad(sg, tC_u[i][j], tA[i], tB1, tC_u[i][j]);
                            }
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                // Fused SwiGLU + hardware XMX FP16 2D block store (zero get_coord, zero scalar stores)
                #pragma unroll
                for (int i = 0; i < SG_M_TILES; ++i) {
                    const std::size_t row_base = m0 + i * XMX_TM;
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const std::size_t col_base = n0 + j * XMX_TN;
                        auto wd_g = sycl::ext::oneapi::detail::get_wi_data(sg, tC_g[i][j]);
                        auto wd_u = sycl::ext::oneapi::detail::get_wi_data(sg, tC_u[i][j]);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float g = static_cast<float>(wd_g[e]);
                            const float u = static_cast<float>(wd_u[e]);
                            const float silu = g / (1.0f + sycl::native::exp2(-g * LOG2E_F));
                            wd_g[e] = silu * u;
                        }
                        syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::accumulator,
                                             XMX_TM, XMX_TN> tOut_h;
                        syclex::joint_matrix_copy(sg, tC_g[i][j], tOut_h);
                        auto pOut = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(out_h + row_base * ffn_dim + col_base);
                        syclex::joint_matrix_store(sg, tOut_h, pOut, ffn_dim, syclex::layout::row_major);
                    }
                }
            }
        };

        h.parallel_for(range, FusedW4A16GateUpSwiGLUKernel{
            a_ptr, w_packed, scales_h, out_h, ffn_dim, K, gm, sm_b2});
    });
}

} // namespace

void kernel_linear_q4_f16_f32(const std::uint16_t* x, const std::uint32_t* w_packed,
                              const std::uint16_t* w_scales, const float* bias, float* y,
                              std::size_t m, std::size_t in_features, std::size_t out_features) {
    if (m == 0 || in_features == 0 || out_features == 0) return;
    auto& q = get_sycl_queue();
    const auto* xh = reinterpret_cast<const sycl::half*>(x);
    const auto* scales_h = reinterpret_cast<const sycl::half*>(w_scales);
    const std::size_t num_groups = in_features / 32;

    if (m == 1) {
        // Dedicated zero-overhead single-token SIMD16 GEMV with ROWS_PER_SG=2 + xsum trick
        constexpr std::size_t SG_SIZE = 16;
        if (out_features >= 2048 && (out_features % 2 == 0)) {
            constexpr std::size_t PAIRS_PER_WG = 8; // 8 subgroups/WG matching 8 XVEs/Xe-core
            constexpr std::size_t LOCAL_SIZE = SG_SIZE * PAIRS_PER_WG;
            const std::size_t num_pairs = out_features / 2;
            const std::size_t num_wg = ceil_div(num_pairs, PAIRS_PER_WG);
            sycl::nd_range<1> range(sycl::range<1>(num_wg * LOCAL_SIZE), sycl::range<1>(LOCAL_SIZE));

            q.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_id()[0];
                const std::size_t lane = sg.get_local_id()[0];
                const std::size_t row0 = (item.get_group(0) * PAIRS_PER_WG + sg_id) * 2;
                if (row0 >= out_features) return;

                const std::uint32_t* p0 = w_packed + row0 * num_groups * 4;
                const sycl::half* s0 = scales_h + row0 * num_groups;
                const std::uint32_t* p1 = p0 + num_groups * 4;
                const sycl::half* s1 = s0 + num_groups;

                float sum0 = 0.0f;
                float sum1 = 0.0f;
                #pragma unroll 2
                for (std::size_t g = lane; g < num_groups; g += SG_SIZE) {
                    const float sc0 = static_cast<float>(s0[g]);
                    const float sc1 = static_cast<float>(s1[g]);
                    const auto pw0 = *reinterpret_cast<const sycl::uint4*>(p0 + g * 4);
                    const auto pw1 = *reinterpret_cast<const sycl::uint4*>(p1 + g * 4);
                    const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(xh + g * 32);
                    const std::uint32_t w0[4] = {pw0.x(), pw0.y(), pw0.z(), pw0.w()};
                    const std::uint32_t w1[4] = {pw1.x(), pw1.y(), pw1.z(), pw1.w()};
                    float d0 = 0.0f;
                    float d1 = 0.0f;
                    float xsum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const auto x0 = xv[w * 2];
                        const auto x1 = xv[w * 2 + 1];
                        const float xf0 = static_cast<float>(x0[0]);
                        const float xf1 = static_cast<float>(x0[1]);
                        const float xf2 = static_cast<float>(x0[2]);
                        const float xf3 = static_cast<float>(x0[3]);
                        const float xf4 = static_cast<float>(x1[0]);
                        const float xf5 = static_cast<float>(x1[1]);
                        const float xf6 = static_cast<float>(x1[2]);
                        const float xf7 = static_cast<float>(x1[3]);
                        xsum += xf0 + xf1 + xf2 + xf3 + xf4 + xf5 + xf6 + xf7;
                        const std::uint32_t a = w0[w];
                        const std::uint32_t b = w1[w];
                        d0 += static_cast<float>((a >> 0) & 0xFu) * xf0 +
                              static_cast<float>((a >> 4) & 0xFu) * xf1 +
                              static_cast<float>((a >> 8) & 0xFu) * xf2 +
                              static_cast<float>((a >> 12) & 0xFu) * xf3 +
                              static_cast<float>((a >> 16) & 0xFu) * xf4 +
                              static_cast<float>((a >> 20) & 0xFu) * xf5 +
                              static_cast<float>((a >> 24) & 0xFu) * xf6 +
                              static_cast<float>((a >> 28) & 0xFu) * xf7;
                        d1 += static_cast<float>((b >> 0) & 0xFu) * xf0 +
                              static_cast<float>((b >> 4) & 0xFu) * xf1 +
                              static_cast<float>((b >> 8) & 0xFu) * xf2 +
                              static_cast<float>((b >> 12) & 0xFu) * xf3 +
                              static_cast<float>((b >> 16) & 0xFu) * xf4 +
                              static_cast<float>((b >> 20) & 0xFu) * xf5 +
                              static_cast<float>((b >> 24) & 0xFu) * xf6 +
                              static_cast<float>((b >> 28) & 0xFu) * xf7;
                    }
                    const float z = 8.0f * xsum;
                    sum0 += (d0 - z) * sc0;
                    sum1 += (d1 - z) * sc1;
                }
                sum0 = sycl::reduce_over_group(sg, sum0, sycl::plus<float>());
                sum1 = sycl::reduce_over_group(sg, sum1, sycl::plus<float>());
                if (lane == 0) {
                    y[row0] = sum0 + (bias ? bias[row0] : 0.0f);
                    y[row0 + 1] = sum1 + (bias ? bias[row0 + 1] : 0.0f);
                }
            });
            return;
        }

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
                float xsum = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const std::uint32_t p = words[w];
                    const auto x0 = xv[w * 2];
                    const auto x1 = xv[w * 2 + 1];
                    const float xf0 = static_cast<float>(x0[0]);
                    const float xf1 = static_cast<float>(x0[1]);
                    const float xf2 = static_cast<float>(x0[2]);
                    const float xf3 = static_cast<float>(x0[3]);
                    const float xf4 = static_cast<float>(x1[0]);
                    const float xf5 = static_cast<float>(x1[1]);
                    const float xf6 = static_cast<float>(x1[2]);
                    const float xf7 = static_cast<float>(x1[3]);
                    xsum += xf0 + xf1 + xf2 + xf3 + xf4 + xf5 + xf6 + xf7;
                    gdot += static_cast<float>((p >> 0) & 0xFu) * xf0 +
                            static_cast<float>((p >> 4) & 0xFu) * xf1 +
                            static_cast<float>((p >> 8) & 0xFu) * xf2 +
                            static_cast<float>((p >> 12) & 0xFu) * xf3 +
                            static_cast<float>((p >> 16) & 0xFu) * xf4 +
                            static_cast<float>((p >> 20) & 0xFu) * xf5 +
                            static_cast<float>((p >> 24) & 0xFu) * xf6 +
                            static_cast<float>((p >> 28) & 0xFu) * xf7;
                }
                sum += (gdot - 8.0f * xsum) * scale;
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

            // Prefill: ESIMD 2D-block-load FP16 GEMM directly from quantized BMG-Q4 weights when aligned
            // (quantize A[M,K] -> Q8, W[N,K] -> Q8 in group-32 or use BMG-Q4 direct? For now keep fused W4A16).
    // Prefill: fused zero-staging W4A16 XMX DPAS when shapes are aligned and no bias
    if (bias == nullptr && (in_features % 128 == 0) && (out_features % WG3_BN == 0)) {
        if (m >= WG3_BM && (m % WG3_BM == 0)) {
            launch_w4a16_xmx_gemm_f16_f32<4>(
                q, xh, w_packed, scales_h, y, m, out_features, in_features);
            return;
        }
        if (m >= WG2_BM && (m % WG2_BM == 0)) {
            launch_w4a16_xmx_gemm_f16_f32<2>(
                q, xh, w_packed, scales_h, y, m, out_features, in_features);
            return;
        }
    }

    // Fallback prefill: chunked GPU dequant into reusable scratch -> hardware XMX DPAS
    constexpr std::size_t PREFILL_CHUNK_N = 8192;
    const std::size_t chunk_n = std::min<std::size_t>(out_features, PREFILL_CHUNK_N);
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

void kernel_linear_q4_gate_up_swiglu_f16(const std::uint16_t* x,
                                         const std::uint32_t* w_packed,
                                         const std::uint16_t* w_scales,
                                         std::uint16_t* out_f16,
                                         std::size_t m,
                                         std::size_t in_features,
                                         std::size_t ffn_dim) {
    if (m == 0 || in_features == 0 || ffn_dim == 0) return;
    auto& q = get_sycl_queue();
    const auto* xh = reinterpret_cast<const sycl::half*>(x);
    const auto* scales_h = reinterpret_cast<const sycl::half*>(w_scales);
    auto* out_h = reinterpret_cast<sycl::half*>(out_f16);

    if (m > 1 && (in_features % 128 == 0) && (ffn_dim % 64 == 0)) {
        if (m >= 16 && (in_features % 32 == 0) && (ffn_dim % 8 == 0)) {
            kernel_linear_q4_w4a8_gate_up_swiglu_f16(x, w_packed, w_scales, out_f16, m, in_features, ffn_dim);
            return;
        }
        if (m >= WG3_BM && (m % WG3_BM == 0)) {
            launch_w4a16_gate_up_swiglu_f16<4>(q, xh, w_packed, scales_h, out_h, m, ffn_dim, in_features);
            return;
        }
        if (m >= WG2_BM && (m % WG2_BM == 0)) {
            launch_w4a16_gate_up_swiglu_f16<2>(q, xh, w_packed, scales_h, out_h, m, ffn_dim, in_features);
            return;
        }
        return;
    }
    if (m > 1) return;
    const std::size_t num_groups = in_features / 32;

    constexpr std::size_t SG_SIZE = 16;
    constexpr std::size_t ROWS_PER_WG = 8;
    constexpr std::size_t LOCAL_SIZE = SG_SIZE * ROWS_PER_WG;
    const std::size_t num_wg = ceil_div(ffn_dim, ROWS_PER_WG);
    sycl::nd_range<1> range(sycl::range<1>(num_wg * LOCAL_SIZE), sycl::range<1>(LOCAL_SIZE));

    q.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t sg_id = sg.get_group_id()[0];
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t row = item.get_group(0) * ROWS_PER_WG + sg_id;
        if (row >= ffn_dim) return;

        const std::uint32_t* gate_p = w_packed + row * num_groups * 4;
        const sycl::half* gate_s = scales_h + row * num_groups;
        const std::uint32_t* up_p = w_packed + (row + ffn_dim) * num_groups * 4;
        const sycl::half* up_s = scales_h + (row + ffn_dim) * num_groups;

        float sum_g = 0.0f;
        float sum_u = 0.0f;
        #pragma unroll 2
        for (std::size_t g = lane; g < num_groups; g += SG_SIZE) {
            const float sg_scale = static_cast<float>(gate_s[g]);
            const float su_scale = static_cast<float>(up_s[g]);
            const auto pg = *reinterpret_cast<const sycl::uint4*>(gate_p + g * 4);
            const auto pu = *reinterpret_cast<const sycl::uint4*>(up_p + g * 4);
            const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(xh + g * 32);
            const std::uint32_t wg[4] = {pg.x(), pg.y(), pg.z(), pg.w()};
            const std::uint32_t wu[4] = {pu.x(), pu.y(), pu.z(), pu.w()};
            float dg = 0.0f;
            float du = 0.0f;
            float xsum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const auto x0 = xv[w * 2];
                const auto x1 = xv[w * 2 + 1];
                const float xf0 = static_cast<float>(x0[0]);
                const float xf1 = static_cast<float>(x0[1]);
                const float xf2 = static_cast<float>(x0[2]);
                const float xf3 = static_cast<float>(x0[3]);
                const float xf4 = static_cast<float>(x1[0]);
                const float xf5 = static_cast<float>(x1[1]);
                const float xf6 = static_cast<float>(x1[2]);
                const float xf7 = static_cast<float>(x1[3]);
                xsum += xf0 + xf1 + xf2 + xf3 + xf4 + xf5 + xf6 + xf7;
                const std::uint32_t gv = wg[w];
                const std::uint32_t uv = wu[w];
                dg += static_cast<float>((gv >> 0) & 0xFu) * xf0 +
                      static_cast<float>((gv >> 4) & 0xFu) * xf1 +
                      static_cast<float>((gv >> 8) & 0xFu) * xf2 +
                      static_cast<float>((gv >> 12) & 0xFu) * xf3 +
                      static_cast<float>((gv >> 16) & 0xFu) * xf4 +
                      static_cast<float>((gv >> 20) & 0xFu) * xf5 +
                      static_cast<float>((gv >> 24) & 0xFu) * xf6 +
                      static_cast<float>((gv >> 28) & 0xFu) * xf7;
                du += static_cast<float>((uv >> 0) & 0xFu) * xf0 +
                      static_cast<float>((uv >> 4) & 0xFu) * xf1 +
                      static_cast<float>((uv >> 8) & 0xFu) * xf2 +
                      static_cast<float>((uv >> 12) & 0xFu) * xf3 +
                      static_cast<float>((uv >> 16) & 0xFu) * xf4 +
                      static_cast<float>((uv >> 20) & 0xFu) * xf5 +
                      static_cast<float>((uv >> 24) & 0xFu) * xf6 +
                      static_cast<float>((uv >> 28) & 0xFu) * xf7;
            }
            const float z = 8.0f * xsum;
            sum_g += (dg - z) * sg_scale;
            sum_u += (du - z) * su_scale;
        }
        sum_g = sycl::reduce_over_group(sg, sum_g, sycl::plus<float>());
        sum_u = sycl::reduce_over_group(sg, sum_u, sycl::plus<float>());
        if (lane == 0) {
            const float silu = sum_g / (1.0f + sycl::native::exp2(-sum_g * LOG2E_F));
            out_h[row] = static_cast<sycl::half>(silu * sum_u);
        }
    });
}

// =========================================================================
// v0.7: W4A8 s4 x s8 ESIMD XMX Prefill (direct BMG-Q4 weights, on-the-fly Q8 activations)
// =========================================================================

namespace {

// Dynamic per-32-group INT8 quantization of FP16 activations [M, K] -> tile-VNNI layout
// [tm_pad][K/32][64 int32] + scales [tm_pad][K/32][8 fp32].
// Rows >= M are zero-padded up to tm_pad*8.
struct QuantRowsQ8TileKernel {
    const std::uint16_t* x_f16;
    std::int32_t* out_tile;
    float* out_scales;
    std::size_t M, K, ng, tm_pad;

    void operator()(sycl::id<1> idx) const {
        const std::size_t m = idx[0] / ng;
        const std::size_t g = idx[0] % ng;
        const std::size_t ti = m / 8;
        const std::size_t r = m % 8;
        std::int32_t* dst = out_tile + (ti * ng + g) * 64 + r * 8;
        if (m >= M) {
            #pragma unroll
            for (int d = 0; d < 8; ++d) dst[d] = 0;
            out_scales[(ti * ng + g) * 8 + r] = 0.0f;
            return;
        }
        (void)tm_pad;
        const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 8>*>(x_f16 + m * K + g * 32);
        float vals[32];
        float amax = 0.0f;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            const auto h8 = xv[v];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float f = static_cast<float>(h8[j]);
                vals[v * 8 + j] = f;
                const float av = sycl::fabs(f);
                if (av > amax) amax = av;
            }
        }
        const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
        out_scales[(ti * ng + g) * 8 + r] = sc;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            std::uint32_t w = 0;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float v = vals[d * 4 + b] * inv;
                int q = static_cast<int>(v + (v >= 0.0f ? 0.5f : -0.5f));
                q = q > 127 ? 127 : (q < -127 ? -127 : q);
                w |= (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q))) << (b * 8));
            }
            dst[d] = static_cast<std::int32_t>(w);
        }
    }
};

// Direct BMG-Q4 W4A8 s4 x s8 GEMM using ESIMD load_2d transpose + dpas.
// C[M, N] (fp32) = A_tile[ceil(M/8)][ng][64 int32] * Q8 scales * (W4[N][ng][4 uint32] ^ 0x88888888) * W16 scales.
template <int MT, int NT, bool CHECK_BOUNDS>
struct W4A8DirectKernel {
    const std::int32_t* A;      // [tm_pad][ng][64 int32]
    const std::uint32_t* W;     // [N][ng][4] uint32 (BMG-Q4 excess-8 nibbles)
    const float* x_scales;      // [tm_pad][ng][8 fp32]
    const std::uint16_t* w_scales; // [N][ng] fp16
    float* C;
    int M, N, K;
    int tm_pad, tiles_m, tiles_n;

    auto get(syclexp::properties_tag) const {
        return syclexp::properties{sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int tid = static_cast<int>(it.get_global_id(0));
        const int tx = tid % tiles_m;
        const int ty = tid / tiles_m;
        if (tx >= tiles_m || ty >= tiles_n) return;
        const int tm0 = tx * MT;
        const int tn0 = ty * NT;
        const int ng = K >> 5;
        const unsigned w_pitch = static_cast<unsigned>(ng * 16 - 1);
        const unsigned w_width = 15u;
        const unsigned w_height = CHECK_BOUNDS ? static_cast<unsigned>(N - 1) : 65535u;

        esimd_ns::simd<float, 128> facc[MT][NT];
        #pragma unroll
        for (int i = 0; i < MT; ++i)
            #pragma unroll
            for (int j = 0; j < NT; ++j) facc[i][j] = 0.0f;

        const esimd_ns::simd<std::uint32_t, 16> lane16(0, 1);
        const std::uint32_t ng_u = static_cast<std::uint32_t>(ng);
        const std::uint32_t n_max = CHECK_BOUNDS ? static_cast<std::uint32_t>(N - 1) : 0u;
        const esimd_ns::simd<std::uint32_t, 16> col_base0 = static_cast<std::uint32_t>(tn0 * 16) + lane16;

        #pragma unroll 1
        for (int g = 0; g < ng; ++g) {
            esimd_ns::simd<int, 64> a[MT];
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                a[i] = esimd_ns::block_load<int, 64>(A + ((tm0 + i) * ng + g) * 64);
            }

            // Preload B tiles + scales for all NT tiles in this group, then DPAS.
            esimd_ns::simd<int, 64> b_reg[NT];
            esimd_ns::simd<float, 16> ws_reg[NT];
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int n_base = (tn0 + j) * 16;
                esimd_ns::simd<std::uint32_t, 64> bw = esimd_ns::load_2d<std::uint32_t, 4, 16, 1, true, false>(
                    W + static_cast<std::size_t>(g) * 4, w_width, w_height, w_pitch, 0, n_base);
                b_reg[j] = bw.template bit_cast_view<int>();
                b_reg[j] ^= static_cast<int>(0x88888888u);

                esimd_ns::simd<std::uint32_t, 16> col_base =
                    CHECK_BOUNDS ? esimd_ns::min(col_base0 + static_cast<std::uint32_t>(j * 16), n_max)
                                 : (col_base0 + static_cast<std::uint32_t>(j * 16));
                const esimd_ns::simd<std::uint32_t, 16> soffs =
                    (col_base * ng_u + static_cast<std::uint32_t>(g)) * 2u;
                esimd_ns::simd<std::uint16_t, 16> s16 = esimd_ns::gather<std::uint16_t, 16>(w_scales, soffs);
                esimd_ns::simd<sycl::half, 16> sh = s16.template bit_cast_view<sycl::half>();
                ws_reg[j] = sh;
            }

            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                const float* xsp = x_scales + ((tm0 + i) * ng + g) * 8;
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    esimd_ns::simd<int, 128> d = esimd_xmx::dpas<8, 8, int, int, int, int,
                                                                 esimd_xmx::dpas_argument_type::s4,
                                                                 esimd_xmx::dpas_argument_type::s8>(
                        esimd_ns::simd<int, 128>(0), b_reg[j], a[i]);
                    esimd_ns::simd<float, 128> df = static_cast<esimd_ns::simd<float, 128>>(d);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        facc[i][j].template select<16, 1>(r * 16) +=
                            df.template select<16, 1>(r * 16) * (ws_reg[j] * xsp[r]);
                    }
                }
            }
        }
        if constexpr (!CHECK_BOUNDS) {
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int n = (tn0 + j) * 16;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int m = (tm0 + i) * 8 + r;
                        esimd_ns::block_store(
                            C + static_cast<std::size_t>(m) * N + n,
                            facc[i][j].template select<16, 1>(r * 16));
                    }
                }
        } else {
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int n = (tn0 + j) * 16;
                    if (n >= N) continue;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int m = (tm0 + i) * 8 + r;
                        if (m < M) {
                            const auto v = facc[i][j].template select<16, 1>(r * 16);
                            float* dst = C + static_cast<std::size_t>(m) * N + n;
                            const int lim = (n + 16 <= N) ? 16 : (N - n);
                            for (int k = 0; k < lim; ++k) dst[k] = v[k];
                        }
                    }
                }
        }
    }
};
} // namespace

void kernel_quantize_rows_q8_tile_f16(const std::uint16_t* x_f16, std::int32_t* out_tile,
                                      float* out_scales, std::size_t M, std::size_t K) {
    if (M == 0 || K == 0) return;
    const std::size_t tm = (M + 7) / 8;
    const std::size_t ng = K / 32;
    auto& q = get_sycl_queue();
    q.parallel_for(sycl::range<1>(tm * 8 * ng),
                   QuantRowsQ8TileKernel{x_f16, out_tile, out_scales, M, K, ng, tm});
}

namespace {
void quantize_rows_q8_tile_pad(const std::uint16_t* x_f16, std::int32_t* out_tile,
                               float* out_scales, std::size_t M, std::size_t K,
                               std::size_t tm_pad) {
    const std::size_t ng = K / 32;
    auto& q = get_sycl_queue();
    q.parallel_for(sycl::range<1>(tm_pad * 8 * ng),
                   QuantRowsQ8TileKernel{x_f16, out_tile, out_scales, M, K, ng, tm_pad});
}
} // namespace

namespace {
void w4a8_gemm_launch(const std::uint16_t* x_f16, const std::uint32_t* w_packed,
                      const std::uint16_t* w_scales, float* y,
                      std::size_t M, std::size_t K, std::size_t N,
                      void* scratch_base) {
    const std::size_t tm = (M + 7) / 8;
    const std::size_t ng = K / 32;
    const std::size_t tn = N / 16;
    bool use_3x3 = false;
    if (tm % 3 == 0 && tn % 3 == 0 && M >= 96) {
        use_3x3 = true;
    } else if (!(tm % 4 == 0 && tn % 2 == 0) && tm >= 3 && tn >= 3 && M >= 96) {
        use_3x3 = true;
    }
    const std::size_t tx = use_3x3 ? ((tm + 2) / 3) : ((tm + 3) / 4);
    const std::size_t mt = use_3x3 ? 3 : 4;
    const std::size_t nt = use_3x3 ? 3 : 2;
    const std::size_t ty = (tn + nt - 1) / nt;
    const std::size_t tm_pad = tx * mt;
    const bool exact_bounds = (tm_pad == tm && (tn % nt == 0));

    const std::size_t tile_bytes = tm_pad * ng * 64 * sizeof(std::int32_t);
    const std::size_t scale_bytes = tm_pad * ng * 8 * sizeof(float);
    const std::size_t scale_off = (tile_bytes + 63u) & ~std::size_t(63u);
    auto* base = static_cast<std::uint8_t*>(scratch_base);
    auto* x_tile = reinterpret_cast<std::int32_t*>(base);
    auto* x_scales = reinterpret_cast<float*>(base + scale_off);

    quantize_rows_q8_tile_pad(x_f16, x_tile, x_scales, M, K, tm_pad);

    auto& q = get_sycl_queue();
    const std::size_t total = tx * ty;
    const std::size_t wg = 16;
    const std::size_t nwg = (total + wg - 1) / wg;
    const int M_i = static_cast<int>(M), N_i = static_cast<int>(N), K_i = static_cast<int>(K);
    const int tm_pad_i = static_cast<int>(tm_pad), tx_i = static_cast<int>(tx), ty_i = static_cast<int>(ty);
    if (use_3x3) {
        if (exact_bounds) {
            q.parallel_for(sycl::nd_range<1>(nwg * wg, wg),
                           W4A8DirectKernel<3, 3, false>{x_tile, w_packed, x_scales, w_scales, y,
                                                         M_i, N_i, K_i, tm_pad_i, tx_i, ty_i});
        } else {
            q.parallel_for(sycl::nd_range<1>(nwg * wg, wg),
                           W4A8DirectKernel<3, 3, true>{x_tile, w_packed, x_scales, w_scales, y,
                                                        M_i, N_i, K_i, tm_pad_i, tx_i, ty_i});
        }
    } else {
        if (exact_bounds) {
            q.parallel_for(sycl::nd_range<1>(nwg * wg, wg),
                           W4A8DirectKernel<4, 2, false>{x_tile, w_packed, x_scales, w_scales, y,
                                                         M_i, N_i, K_i, tm_pad_i, tx_i, ty_i});
        } else {
            q.parallel_for(sycl::nd_range<1>(nwg * wg, wg),
                           W4A8DirectKernel<4, 2, true>{x_tile, w_packed, x_scales, w_scales, y,
                                                        M_i, N_i, K_i, tm_pad_i, tx_i, ty_i});
        }
    }
}
} // namespace

void kernel_linear_q4_w4a8_f16_f32(const std::uint16_t* x_f16, const std::uint32_t* w_packed,
                                   const std::uint16_t* w_scales, float* y,
                                   std::size_t M, std::size_t K, std::size_t N) {
    if (M == 0 || K == 0 || N == 0) return;
    if ((K % 32) != 0 || (N % 16) != 0) {
        std::vector<std::uint16_t> wf16(N * K);
        kernel_dequant_q4_to_f16(w_packed, w_scales, wf16.data(), N, K);
        kernel_linear_xmx_f16_f32(x_f16, wf16.data(), nullptr, y, M, K, N);
        return;
    }
    const std::size_t tm_pad_bound = ((M + 7) / 8 + 3) * 4;
    const std::size_t ng = K / 32;
    const std::size_t need = ((tm_pad_bound * ng * 64 * 4 + 63u) & ~std::size_t(63u)) +
                             tm_pad_bound * ng * 8 * 4;
    auto* scratch = get_sycl_scratch(need);
    w4a8_gemm_launch(x_f16, w_packed, w_scales, y, M, K, N, scratch);
}

void kernel_linear_q4_w4a8_gate_up_swiglu_f16(const std::uint16_t* x_f16,
                                              const std::uint32_t* w_packed,
                                              const std::uint16_t* w_scales,
                                              std::uint16_t* out_f16,
                                              std::size_t M, std::size_t K, std::size_t ffn_dim) {
    if (M == 0 || K == 0 || ffn_dim == 0) return;
    const std::size_t N = 2 * ffn_dim;
    if ((K % 32) != 0 || (N % 16) != 0) {
        std::vector<std::uint16_t> wf16(N * K);
        kernel_dequant_q4_to_f16(w_packed, w_scales, wf16.data(), N, K);
        std::vector<float> gu(M * N);
        kernel_linear_xmx_f16_f32(x_f16, wf16.data(), nullptr, gu.data(), M, K, N);
        std::vector<std::uint16_t> tmp_out(M * ffn_dim);
        for (std::size_t r = 0; r < M; ++r) {
            const float* g_row = gu.data() + r * N;
            const float* u_row = g_row + ffn_dim;
            auto* o_row = reinterpret_cast<sycl::half*>(tmp_out.data() + r * ffn_dim);
            for (std::size_t d = 0; d < ffn_dim; ++d) {
                const float g = g_row[d];
                const float s = g / (1.0f + std::exp(-g));
                o_row[d] = static_cast<sycl::half>(s * u_row[d]);
            }
        }
        std::memcpy(out_f16, tmp_out.data(), tmp_out.size() * sizeof(std::uint16_t));
        return;
    }
    const std::size_t tm_pad_bound = ((M + 7) / 8 + 3) * 4;
    const std::size_t ng = K / 32;
    const std::size_t x_off = (tm_pad_bound * ng * 64 * 4 + 63u) & ~std::size_t(63u);
    const std::size_t x_need = x_off + tm_pad_bound * ng * 8 * 4;
    const std::size_t y_off = (x_need + 63u) & ~std::size_t(63u);
    const std::size_t y_bytes = M * N * sizeof(float);
    auto* scratch = static_cast<std::uint8_t*>(get_sycl_scratch(y_off + y_bytes));
    auto* gu = reinterpret_cast<float*>(scratch + y_off);
    w4a8_gemm_launch(x_f16, w_packed, w_scales, gu, M, K, N, scratch);
    kernel_swiglu_split_to_f16(gu, out_f16, M, ffn_dim);
}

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
        if (out_features >= 2048 && (out_features % 2 == 0)) {
            constexpr std::size_t PAIRS_PER_WG = 8; // 8 subgroups/WG matching 8 XVEs/Xe-core
            constexpr std::size_t LOCAL_SIZE = SG_SIZE * PAIRS_PER_WG;
            const std::size_t num_pairs = out_features / 2;
            const std::size_t num_wg = ceil_div(num_pairs, PAIRS_PER_WG);
            sycl::nd_range<1> range(sycl::range<1>(num_wg * LOCAL_SIZE), sycl::range<1>(LOCAL_SIZE));

            q.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_id()[0];
                const std::size_t lane = sg.get_local_id()[0];
                const std::size_t row0 = (item.get_group(0) * PAIRS_PER_WG + sg_id) * 2;
                if (row0 >= out_features) return;

                const std::uint32_t* p0 = w_packed + row0 * num_groups * 3;
                const sycl::half* s0 = scales_h + row0 * num_groups;
                const std::uint32_t* p1 = p0 + num_groups * 3;
                const sycl::half* s1 = s0 + num_groups;

                float sum0 = 0.0f;
                float sum1 = 0.0f;
                #pragma unroll 2
                for (std::size_t g = lane; g < num_groups; g += SG_SIZE) {
                    const float sc0 = static_cast<float>(s0[g]);
                    const float sc1 = static_cast<float>(s1[g]);
                    const std::uint32_t a0 = p0[g * 3 + 0], a1 = p0[g * 3 + 1], a2 = p0[g * 3 + 2];
                    const std::uint32_t b0 = p1[g * 3 + 0], b1 = p1[g * 3 + 1], b2 = p1[g * 3 + 2];
                    const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(xh + g * 32);

                    float d0 = 0.0f, d1 = 0.0f, xsum = 0.0f;
                    auto acc4 = [&](int i, std::uint32_t qa0, std::uint32_t qa1, std::uint32_t qa2, std::uint32_t qa3,
                                    std::uint32_t qb0, std::uint32_t qb1, std::uint32_t qb2, std::uint32_t qb3) {
                        const auto x4 = xv[i];
                        const float xf0 = static_cast<float>(x4[0]);
                        const float xf1 = static_cast<float>(x4[1]);
                        const float xf2 = static_cast<float>(x4[2]);
                        const float xf3 = static_cast<float>(x4[3]);
                        xsum += xf0 + xf1 + xf2 + xf3;
                        d0 += static_cast<float>(qa0) * xf0 + static_cast<float>(qa1) * xf1 +
                              static_cast<float>(qa2) * xf2 + static_cast<float>(qa3) * xf3;
                        d1 += static_cast<float>(qb0) * xf0 + static_cast<float>(qb1) * xf1 +
                              static_cast<float>(qb2) * xf2 + static_cast<float>(qb3) * xf3;
                    };
                    acc4(0, (a0 >> 0) & 7u, (a0 >> 3) & 7u, (a0 >> 6) & 7u, (a0 >> 9) & 7u,
                            (b0 >> 0) & 7u, (b0 >> 3) & 7u, (b0 >> 6) & 7u, (b0 >> 9) & 7u);
                    acc4(1, (a0 >> 12) & 7u, (a0 >> 15) & 7u, (a0 >> 18) & 7u, (a0 >> 21) & 7u,
                            (b0 >> 12) & 7u, (b0 >> 15) & 7u, (b0 >> 18) & 7u, (b0 >> 21) & 7u);
                    acc4(2, (a0 >> 24) & 7u, (a0 >> 27) & 7u, (a1 >> 0) & 7u, (a1 >> 3) & 7u,
                            (b0 >> 24) & 7u, (b0 >> 27) & 7u, (b1 >> 0) & 7u, (b1 >> 3) & 7u);
                    acc4(3, (a1 >> 6) & 7u, (a1 >> 9) & 7u, (a1 >> 12) & 7u, (a1 >> 15) & 7u,
                            (b1 >> 6) & 7u, (b1 >> 9) & 7u, (b1 >> 12) & 7u, (b1 >> 15) & 7u);
                    acc4(4, (a1 >> 18) & 7u, (a1 >> 21) & 7u, (a1 >> 24) & 7u, (a1 >> 27) & 7u,
                            (b1 >> 18) & 7u, (b1 >> 21) & 7u, (b1 >> 24) & 7u, (b1 >> 27) & 7u);
                    acc4(5, (a2 >> 0) & 7u, (a2 >> 3) & 7u, (a2 >> 6) & 7u, (a2 >> 9) & 7u,
                            (b2 >> 0) & 7u, (b2 >> 3) & 7u, (b2 >> 6) & 7u, (b2 >> 9) & 7u);
                    acc4(6, (a2 >> 12) & 7u, (a2 >> 15) & 7u, (a2 >> 18) & 7u, (a2 >> 21) & 7u,
                            (b2 >> 12) & 7u, (b2 >> 15) & 7u, (b2 >> 18) & 7u, (b2 >> 21) & 7u);
                    acc4(7, (a2 >> 24) & 7u, (a2 >> 27) & 7u,
                            ((a0 >> 30) & 3u) | (((a1 >> 30) & 1u) << 2),
                            ((a1 >> 31) & 1u) | (((a2 >> 30) & 3u) << 1),
                            (b2 >> 24) & 7u, (b2 >> 27) & 7u,
                            ((b0 >> 30) & 3u) | (((b1 >> 30) & 1u) << 2),
                            ((b1 >> 31) & 1u) | (((b2 >> 30) & 3u) << 1));

                    const float z = 4.0f * xsum;
                    sum0 += (d0 - z) * sc0;
                    sum1 += (d1 - z) * sc1;
                }
                sum0 = sycl::reduce_over_group(sg, sum0, sycl::plus<float>());
                sum1 = sycl::reduce_over_group(sg, sum1, sycl::plus<float>());
                if (lane == 0) {
                    y[row0] = sum0 + (bias ? bias[row0] : 0.0f);
                    y[row0 + 1] = sum1 + (bias ? bias[row0 + 1] : 0.0f);
                }
            });
            return;
        }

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

    constexpr std::size_t PREFILL_CHUNK_N = 8192;
    const std::size_t chunk_n = std::min<std::size_t>(out_features, PREFILL_CHUNK_N);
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

    constexpr std::size_t PREFILL_CHUNK_N = 8192;
    const std::size_t chunk_n = std::min<std::size_t>(out_features, PREFILL_CHUNK_N);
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
                             float rope_theta, const float* rope_freqs, bool neox) {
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
        float inv_freq = sycl::pow(rope_theta, (2.0f * static_cast<float>(i)) / static_cast<float>(head_dim));
        if (rope_freqs) {
            const float ff = rope_freqs[i];
            if (ff != 0.0f) inv_freq *= ff;
        }
        const float theta = pos / inv_freq;
        const float cos_t = sycl::cos(theta);
        const float sin_t = sycl::sin(theta);
        const std::size_t i0 = neox ? i : (2u * i);
        const std::size_t i1 = neox ? (i + half) : (2u * i + 1u);

        if (h < n_heads) {
            float* qr = q_ptr + row * q_stride + h * head_dim;
            const float q0 = qr[i0];
            const float q1 = qr[i1];
            qr[i0] = q0 * cos_t - q1 * sin_t;
            qr[i1] = q0 * sin_t + q1 * cos_t;
        }
        if (h < n_kv_heads) {
            float* kr = k_ptr + row * k_stride + h * head_dim;
            const float k0 = kr[i0];
            const float k1 = kr[i1];
            kr[i0] = k0 * cos_t - k1 * sin_t;
            kr[i1] = k0 * sin_t + k1 * cos_t;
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

void kernel_rope_qkv_and_kv_write_f16(const float* qkv, float* q_out,
                                      std::uint16_t* kv_pool_f16,
                                      const std::int32_t* positions,
                                      const std::int32_t* slot_pages,
                                      const std::int32_t* slot_offsets,
                                      std::size_t num_rows, std::size_t layer,
                                      std::size_t n_layers, std::size_t page_tokens,
                                      std::size_t n_heads, std::size_t n_kv_heads,
                                      std::size_t head_dim, float rope_theta,
                                      std::uint16_t* q_out_f16,
                                      const float* rope_freqs, bool neox) {
    const std::size_t half = head_dim / 2;
    const std::size_t max_h = std::max(n_heads, n_kv_heads);
    const std::size_t total = num_rows * max_h * half;
    if (total == 0) return;

    auto& q = get_sycl_queue();
    auto* pool_h = reinterpret_cast<sycl::half*>(kv_pool_f16);
    auto* q_h = reinterpret_cast<sycl::half*>(q_out_f16);
    const std::size_t embd_dim = n_heads * head_dim;
    const std::size_t kv_dim = n_kv_heads * head_dim;
    const std::size_t qkv_dim = embd_dim + 2 * kv_dim;
    const std::size_t kv_half_stride = page_tokens * kv_dim;
    const std::size_t layer_stride = 2 * kv_half_stride;
    const std::size_t page_stride = n_layers * layer_stride;
    const float inv_freq_scale =
        static_cast<float>(-2.0 * std::log2(static_cast<double>(rope_theta)) / static_cast<double>(head_dim));

    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx_id) {
        const std::size_t idx = idx_id[0];
        const std::size_t i = idx % half;
        const std::size_t tmp = idx / half;
        const std::size_t h = tmp % max_h;
        const std::size_t row = tmp / max_h;

        float inv_freq = sycl::native::exp2(static_cast<float>(i) * inv_freq_scale);
        if (rope_freqs) {
            const float ff = rope_freqs[i];
            if (ff != 0.0f) inv_freq /= ff;
        }
        const float theta = static_cast<float>(positions[row]) * inv_freq;
        const float cos_t = sycl::native::cos(theta);
        const float sin_t = sycl::native::sin(theta);
        const std::size_t i0 = neox ? i : (2u * i);
        const std::size_t i1 = neox ? (i + half) : (2u * i + 1u);

        const float* qkv_row = qkv + row * qkv_dim;

        if (h < n_heads) {
            const float* qr = qkv_row + h * head_dim;
            const std::size_t q_off = row * embd_dim + h * head_dim;
            const float q0 = qr[i0];
            const float q1 = qr[i1];
            const float ro0 = q0 * cos_t - q1 * sin_t;
            const float ro1 = q0 * sin_t + q1 * cos_t;
            if (q_out) {
                q_out[q_off + i0] = ro0;
                q_out[q_off + i1] = ro1;
            }
            if (q_h) {
                q_h[q_off + i0] = static_cast<sycl::half>(ro0);
                q_h[q_off + i1] = static_cast<sycl::half>(ro1);
            }
        }
        if (h < n_kv_heads) {
            const float* kr = qkv_row + embd_dim + h * head_dim;
            const float* vr = qkv_row + embd_dim + kv_dim + h * head_dim;
            const float k0 = kr[i0];
            const float k1 = kr[i1];
            const std::size_t phys_page = static_cast<std::size_t>(slot_pages[row]);
            const std::size_t offset = static_cast<std::size_t>(slot_offsets[row]);
            const std::size_t base = phys_page * page_stride + layer * layer_stride +
                                     offset * kv_dim + h * head_dim;
            pool_h[base + i0] = static_cast<sycl::half>(k0 * cos_t - k1 * sin_t);
            pool_h[base + i1] = static_cast<sycl::half>(k0 * sin_t + k1 * cos_t);
            pool_h[base + kv_half_stride + i0] = static_cast<sycl::half>(vr[i0]);
            pool_h[base + kv_half_stride + i1] = static_cast<sycl::half>(vr[i1]);
        }
    });
}

namespace {

// Helper to store either float or sycl::half from float
template <typename OutT>
inline OutT cast_attn_out(float v) {
    return static_cast<OutT>(v);
}

// Tier 0: Hardware Xe2-HPG FlashAttention-2 XMX Prefill Kernel for HEAD_DIM in {64, 128}
// 8 subgroups per WG covering BQ=64 consecutive query rows of the SAME head h (shared L1/L2 K/V!).
// Each subgroup runs Q[8,D] x K[16,D]^T -> online softmax in registers -> P[8,16] x V[16,D] on XMX DPAS.
template <int HEAD_DIM, typename OutT>
void launch_paged_attention_xmx_prefill(sycl::queue& q,
                                        const float* q_f32,
                                        const sycl::half* q_f16,
                                        const sycl::half* pool_h,
                                        const std::int32_t* row_seq_ids,
                                        const std::int32_t* row_positions,
                                        const std::int32_t* block_tables,
                                        OutT* out_ptr,
                                        std::size_t num_rows,
                                        std::size_t max_pages_per_seq,
                                        std::size_t layer,
                                        std::size_t n_layers,
                                        std::size_t page_tokens,
                                        std::size_t n_heads,
                                        std::size_t n_kv_heads) {
    constexpr std::size_t SG_SIZE = 16;
    constexpr std::size_t SG_PER_WG = 8;
    constexpr std::size_t Q_PER_SG = 8;
    constexpr std::size_t BQ = SG_PER_WG * Q_PER_SG; // 64
    constexpr std::size_t LOCAL_SIZE = SG_SIZE * SG_PER_WG; // 128
    constexpr int ND = HEAD_DIM / 16; // 4 for D=64, 8 for D=128
    constexpr int NVECS = HEAD_DIM / (SG_SIZE * 4); // 1 for D=64, 2 for D=128

    const float scale_log2 = (1.0f / std::sqrt(static_cast<float>(HEAD_DIM))) * LOG2E_F;
    const std::size_t q_stride = n_heads * HEAD_DIM;
    const std::size_t kv_dim = n_kv_heads * HEAD_DIM;
    const std::size_t kv_half_stride = page_tokens * kv_dim;
    const std::size_t layer_stride = 2 * kv_half_stride;
    const std::size_t page_stride = n_layers * layer_stride;
    const std::size_t gqa_group = n_heads / n_kv_heads;
    const std::size_t num_q_blocks = ceil_div(num_rows, BQ);

    sycl::nd_range<2> range(
        sycl::range<2>(num_q_blocks, n_heads * LOCAL_SIZE),
        sycl::range<2>(1, LOCAL_SIZE));

    struct FlashAttn2XMXKernel {
        const float* q_f32;
        const sycl::half* q_f16;
        const sycl::half* pool_h;
        const std::int32_t* row_seq_ids;
        const std::int32_t* row_positions;
        const std::int32_t* block_tables;
        OutT* out_ptr;
        std::size_t num_rows;
        std::size_t max_pages_per_seq;
        std::size_t layer;
        std::size_t page_tokens;
        std::size_t n_heads;
        std::size_t q_stride;
        std::size_t kv_dim;
        std::size_t kv_half_stride;
        std::size_t layer_stride;
        std::size_t page_stride;
        std::size_t gqa_group;
        float scale_log2;

        auto get(syclexp::properties_tag) const {
            return syclexp::properties{sycl::ext::intel::experimental::grf_size<256>};
        }

        [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> item) const {
            auto sg = item.get_sub_group();
            const std::size_t sg_id = sg.get_group_id()[0];
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t head = item.get_group(1);
            const std::size_t kv_h = head / gqa_group;
            const std::size_t r0 = item.get_group(0) * BQ + sg_id * Q_PER_SG;
            if (r0 >= num_rows) return;

            const std::size_t head_layer_off = layer * layer_stride + kv_h * HEAD_DIM;

            // Verify all 8 rows belong to the same sequence with contiguous causal positions
            bool fast_8 = (r0 + Q_PER_SG <= num_rows);
            const std::int32_t seq0 = row_seq_ids[r0];
            const std::int32_t pos0 = row_positions[r0];
            if (fast_8) {
                #pragma unroll
                for (std::size_t rr = 1; rr < Q_PER_SG; ++rr) {
                    if (row_seq_ids[r0 + rr] != seq0 ||
                        row_positions[r0 + rr] != pos0 + static_cast<std::int32_t>(rr)) {
                        fast_8 = false;
                    }
                }
            }

            if (fast_8) {
                const std::size_t seq_id = static_cast<std::size_t>(seq0);
                const std::size_t q_pos0 = static_cast<std::size_t>(pos0);
                const std::int32_t* bt = block_tables + seq_id * max_pages_per_seq;
                const std::size_t num_k_tiles = (q_pos0 + Q_PER_SG + 15) / 16;

                // Load Q[8, HEAD_DIM] directly from global memory into XMX A registers once
                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::a,
                                     8, 16, syclex::layout::row_major> tQ[ND];
                syclex::joint_matrix<sycl::sub_group, float, syclex::use::accumulator,
                                     8, 16> tO[ND];

                const sycl::half* q_base = q_f16 + r0 * q_stride + head * HEAD_DIM;
                #pragma unroll
                for (int d = 0; d < ND; ++d) {
                    auto pQ = sycl::address_space_cast<
                        sycl::access::address_space::global_space,
                        sycl::access::decorated::no>(q_base + d * 16);
                    syclex::joint_matrix_load(sg, tQ[d], pQ, q_stride);
                    syclex::joint_matrix_fill(sg, tO[d], 0.0f);
                }

                float m[8] = {-1.0e30f, -1.0e30f, -1.0e30f, -1.0e30f,
                              -1.0e30f, -1.0e30f, -1.0e30f, -1.0e30f};
                float l[8] = {0.0f, 0.0f, 0.0f, 0.0f,
                              0.0f, 0.0f, 0.0f, 0.0f};

                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::b,
                                     16, 16, syclex::layout::col_major> tK;
                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::b,
                                     16, 16, syclex::layout::row_major> tV;
                syclex::joint_matrix<sycl::sub_group, float, syclex::use::accumulator,
                                     8, 16> tS;
                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::a,
                                     8, 16, syclex::layout::row_major> tP;

                for (std::size_t kt = 0; kt < num_k_tiles; ++kt) {
                    const std::size_t k0 = kt * 16;
                    const std::size_t lp = k0 / page_tokens;
                    const std::size_t in_page = k0 % page_tokens;
                    const std::size_t phys_page = static_cast<std::size_t>(bt[lp]);
                    const sycl::half* k_tile = pool_h + phys_page * page_stride + head_layer_off +
                                               in_page * kv_dim;
                    const sycl::half* v_tile = k_tile + kv_half_stride;

                    // 1) S[8,16] = Q[8,D] x K[16,D]^T on XMX DPAS
                    syclex::joint_matrix_fill(sg, tS, 0.0f);
                    #pragma unroll
                    for (int d = 0; d < ND; ++d) {
                        auto pK = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(k_tile + d * 16);
                        syclex::joint_matrix_load(sg, tK, pK, kv_dim);
                        syclex::joint_matrix_mad(sg, tS, tQ[d], tK, tS);
                    }

                    // 2) Online Softmax in registers (exact coordinate mapping)
                    auto wd_s = sycl::ext::oneapi::detail::get_wi_data(sg, tS);
                    float s_row[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        auto [rr, cc] = wd_s[i].get_coord();
                        const bool valid = (k0 + cc <= q_pos0 + rr);
                        s_row[rr] = valid ? (static_cast<float>(wd_s[i]) * scale_log2) : -1.0e30f;
                    }

                    float alphas[8];
                    float p_row[8];
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float m_tile = sycl::reduce_over_group(sg, s_row[r], sycl::maximum<float>());
                        const float m_new = sycl::fmax(m[r], m_tile);
                        const float alpha = (l[r] > 0.0f) ? sycl::native::exp2(m[r] - m_new) : 0.0f;
                        const float p = (s_row[r] > -1.0e29f) ? sycl::native::exp2(s_row[r] - m_new) : 0.0f;
                        const float l_tile = sycl::reduce_over_group(sg, p, sycl::plus<float>());
                        l[r] = l[r] * alpha + l_tile;
                        m[r] = m_new;
                        alphas[r] = alpha;
                        p_row[r] = p;
                    }

                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        auto [rr, cc] = wd_s[i].get_coord();
                        (void)cc;
                        wd_s[i] = p_row[rr];
                    }

                    // Rescale O[8,D] accumulators in registers
                    #pragma unroll
                    for (int d = 0; d < ND; ++d) {
                        auto wd_o = sycl::ext::oneapi::detail::get_wi_data(sg, tO[d]);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            auto [rr, cc] = wd_o[i].get_coord();
                            (void)cc;
                            wd_o[i] = static_cast<float>(wd_o[i]) * alphas[rr];
                        }
                    }

                    // Convert FP32 probabilities P[8,16] -> FP16 XMX A register fragment
                    syclex::joint_matrix_copy(sg, tS, tP);

                    // 3) O[8,D] += P[8,16] x V[16,D] on XMX DPAS
                    #pragma unroll
                    for (int d = 0; d < ND; ++d) {
                        auto pV = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(v_tile + d * 16);
                        syclex::joint_matrix_load(sg, tV, pV, kv_dim);
                        syclex::joint_matrix_mad(sg, tO[d], tP, tV, tO[d]);
                    }
                }

                // 4) Final normalize and store OutT
                float inv_l[8];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    inv_l[r] = (l[r] > 0.0f) ? (1.0f / l[r]) : 0.0f;
                }

                OutT* out_base = out_ptr + r0 * q_stride + head * HEAD_DIM;
                #pragma unroll
                for (int d = 0; d < ND; ++d) {
                    auto wd_o = sycl::ext::oneapi::detail::get_wi_data(sg, tO[d]);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        auto [rr, cc] = wd_o[i].get_coord();
                        out_base[rr * q_stride + d * 16 + cc] =
                            cast_attn_out<OutT>(static_cast<float>(wd_o[i]) * inv_l[rr]);
                    }
                }
                return;
            }

            // Boundary / non-contiguous row fallback (exact half4 vectorized page-outer loop)
            const std::size_t r_end = std::min(r0 + Q_PER_SG, num_rows);
            for (std::size_t row = r0; row < r_end; ++row) {
                const std::size_t seq_id = static_cast<std::size_t>(row_seq_ids[row]);
                const std::size_t q_pos = static_cast<std::size_t>(row_positions[row]);
                const std::size_t num_pages = (q_pos / page_tokens) + 1;
                const std::int32_t* bt = block_tables + seq_id * max_pages_per_seq;

                const auto* qh4 = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(
                    q_f16 + row * q_stride + head * HEAD_DIM);
                sycl::vec<float, 4> q_reg[NVECS];
                sycl::vec<float, 4> acc[NVECS];
                #pragma unroll
                for (int v = 0; v < NVECS; ++v) {
                    const auto qv = qh4[v * SG_SIZE + lane];
                    q_reg[v] = sycl::vec<float, 4>(static_cast<float>(qv[0]), static_cast<float>(qv[1]),
                                                   static_cast<float>(qv[2]), static_cast<float>(qv[3]));
                    acc[v] = sycl::vec<float, 4>(0.0f);
                }

                float m_i = -1.0e30f;
                float l_i = 0.0f;

                for (std::size_t lp = 0; lp < num_pages; ++lp) {
                    const std::size_t phys_page = static_cast<std::size_t>(bt[lp]);
                    const std::size_t p_start = lp * page_tokens;
                    const std::size_t p_end = std::min(page_tokens, (q_pos + 1) - p_start);
                    const std::size_t page_base = phys_page * page_stride + head_layer_off;

                    for (std::size_t off = 0; off < p_end; ++off) {
                        const sycl::half* k_ptr_t = pool_h + page_base + off * kv_dim;
                        const sycl::half* v_ptr_t = k_ptr_t + kv_half_stride;
                        const auto* k_v4 = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(k_ptr_t);
                        const auto* v_v4 = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(v_ptr_t);

                        float partial = 0.0f;
                        #pragma unroll
                        for (int v = 0; v < NVECS; ++v) {
                            const auto kv = k_v4[v * SG_SIZE + lane];
                            partial += q_reg[v][0] * static_cast<float>(kv[0]) +
                                       q_reg[v][1] * static_cast<float>(kv[1]) +
                                       q_reg[v][2] * static_cast<float>(kv[2]) +
                                       q_reg[v][3] * static_cast<float>(kv[3]);
                        }
                        const float score_log2 = sycl::reduce_over_group(sg, partial, sycl::plus<float>()) * scale_log2;

                        const float m_new = sycl::fmax(m_i, score_log2);
                        const float alpha = (l_i > 0.0f) ? sycl::native::exp2(m_i - m_new) : 0.0f;
                        const float p = sycl::native::exp2(score_log2 - m_new);
                        l_i = l_i * alpha + p;
                        m_i = m_new;

                        #pragma unroll
                        for (int v = 0; v < NVECS; ++v) {
                            const auto vv = v_v4[v * SG_SIZE + lane];
                            acc[v][0] = acc[v][0] * alpha + p * static_cast<float>(vv[0]);
                            acc[v][1] = acc[v][1] * alpha + p * static_cast<float>(vv[1]);
                            acc[v][2] = acc[v][2] * alpha + p * static_cast<float>(vv[2]);
                            acc[v][3] = acc[v][3] * alpha + p * static_cast<float>(vv[3]);
                        }
                    }
                }

                const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                OutT* out_vec = out_ptr + row * q_stride + head * HEAD_DIM;
                #pragma unroll
                for (int v = 0; v < NVECS; ++v) {
                    const std::size_t d0 = (v * SG_SIZE + lane) * 4;
                    out_vec[d0 + 0] = cast_attn_out<OutT>(acc[v][0] * inv_l);
                    out_vec[d0 + 1] = cast_attn_out<OutT>(acc[v][1] * inv_l);
                    out_vec[d0 + 2] = cast_attn_out<OutT>(acc[v][2] * inv_l);
                    out_vec[d0 + 3] = cast_attn_out<OutT>(acc[v][3] * inv_l);
                }
            }
        }
    };

    q.parallel_for(range, FlashAttn2XMXKernel{
        q_f32, q_f16, pool_h, row_seq_ids, row_positions, block_tables, out_ptr,
        num_rows, max_pages_per_seq, layer, page_tokens, n_heads,
        q_stride, kv_dim, kv_half_stride, layer_stride, page_stride, gqa_group, scale_log2});
}

// Tier 1: FlashDecoding Split-K Work-Group Kernel for HEAD_DIM in {64, 128}
// 1 workgroup (16 subgroups = 256 threads) per (row, head), half4 coalesced K/V loads,
// page-outer/token-inner loop (ZERO integer division inside inner loop), exact SLM merge.
template <int HEAD_DIM, typename OutT>
void launch_paged_attention_flash_decode(sycl::queue& q,
                                         const float* q_ptr,
                                         const sycl::half* pool_h,
                                         const std::int32_t* row_seq_ids,
                                         const std::int32_t* row_positions,
                                         const std::int32_t* block_tables,
                                         OutT* out_ptr,
                                         std::size_t num_rows,
                                         std::size_t max_pages_per_seq,
                                         std::size_t layer,
                                         std::size_t n_layers,
                                         std::size_t page_tokens,
                                         std::size_t n_heads,
                                         std::size_t n_kv_heads) {
    constexpr std::size_t SG_SIZE = 16;
    constexpr std::size_t NUM_SG = 16;
    constexpr std::size_t LOCAL_SIZE = SG_SIZE * NUM_SG; // 256
    constexpr int NVECS = HEAD_DIM / (SG_SIZE * 4); // 1 for D=64, 2 for D=128

    const float scale = (1.0f / std::sqrt(static_cast<float>(HEAD_DIM))) * LOG2E_F;
    const std::size_t q_stride = n_heads * HEAD_DIM;
    const std::size_t kv_dim = n_kv_heads * HEAD_DIM;
    const std::size_t kv_half_stride = page_tokens * kv_dim;
    const std::size_t layer_stride = 2 * kv_half_stride;
    const std::size_t page_stride = n_layers * layer_stride;
    const std::size_t gqa_group = n_heads / n_kv_heads;
    const std::size_t total_pairs = num_rows * n_heads;

    sycl::nd_range<1> range(sycl::range<1>(total_pairs * LOCAL_SIZE), sycl::range<1>(LOCAL_SIZE));

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_m(NUM_SG, h);
        sycl::local_accessor<float, 1> sm_l(NUM_SG, h);
        sycl::local_accessor<float, 1> sm_o(NUM_SG * HEAD_DIM, h);

        h.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t pair_idx = item.get_group(0);
            const std::size_t sg_id = sg.get_group_id()[0];
            const std::size_t lane = sg.get_local_id()[0];

            const std::size_t row = pair_idx / n_heads;
            const std::size_t head = pair_idx % n_heads;
            const std::size_t kv_h = head / gqa_group;
            const std::size_t seq_id = static_cast<std::size_t>(row_seq_ids[row]);
            const std::size_t q_pos = static_cast<std::size_t>(row_positions[row]);
            const std::size_t num_pages = (q_pos / page_tokens) + 1;
            const std::int32_t* bt = block_tables + seq_id * max_pages_per_seq;

            const auto* q_v4 = reinterpret_cast<const sycl::vec<float, 4>*>(
                q_ptr + row * q_stride + head * HEAD_DIM);

            sycl::vec<float, 4> q_reg[NVECS];
            sycl::vec<float, 4> acc[NVECS];
            #pragma unroll
            for (int v = 0; v < NVECS; ++v) {
                q_reg[v] = q_v4[v * SG_SIZE + lane];
                acc[v] = sycl::vec<float, 4>(0.0f);
            }

            float m_i = -1.0e30f;
            float l_i = 0.0f;

            const std::size_t head_layer_off = layer * layer_stride + kv_h * HEAD_DIM;

            if (num_pages >= 4) {
                // Page-outer / token-inner: ZERO integer division inside hot loop!
                for (std::size_t lp = sg_id; lp < num_pages; lp += NUM_SG) {
                    const std::size_t phys_page = static_cast<std::size_t>(bt[lp]);
                    const std::size_t p_start = lp * page_tokens;
                    const std::size_t p_end = std::min(page_tokens, (q_pos + 1) - p_start);
                    const std::size_t page_base = phys_page * page_stride + head_layer_off;

                    for (std::size_t off = 0; off < p_end; ++off) {
                        const sycl::half* k_ptr_t = pool_h + page_base + off * kv_dim;
                        const sycl::half* v_ptr_t = k_ptr_t + kv_half_stride;
                        const auto* k_v4 = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(k_ptr_t);
                        const auto* v_v4 = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(v_ptr_t);

                        float partial = 0.0f;
                        #pragma unroll
                        for (int v = 0; v < NVECS; ++v) {
                            const auto kv = k_v4[v * SG_SIZE + lane];
                            partial += q_reg[v][0] * static_cast<float>(kv[0]) +
                                       q_reg[v][1] * static_cast<float>(kv[1]) +
                                       q_reg[v][2] * static_cast<float>(kv[2]) +
                                       q_reg[v][3] * static_cast<float>(kv[3]);
                        }
                        const float score_log2 = sycl::reduce_over_group(sg, partial, sycl::plus<float>()) * scale;

                        const float m_new = sycl::fmax(m_i, score_log2);
                        const float alpha = (l_i > 0.0f) ? sycl::native::exp2(m_i - m_new) : 0.0f;
                        const float p = sycl::native::exp2(score_log2 - m_new);
                        l_i = l_i * alpha + p;
                        m_i = m_new;

                        #pragma unroll
                        for (int v = 0; v < NVECS; ++v) {
                            const auto vv = v_v4[v * SG_SIZE + lane];
                            acc[v][0] = acc[v][0] * alpha + p * static_cast<float>(vv[0]);
                            acc[v][1] = acc[v][1] * alpha + p * static_cast<float>(vv[1]);
                            acc[v][2] = acc[v][2] * alpha + p * static_cast<float>(vv[2]);
                            acc[v][3] = acc[v][3] * alpha + p * static_cast<float>(vv[3]);
                        }
                    }
                }
            } else {
                // Short context (< 4 pages): stride individual tokens across all 16 subgroups
                for (std::size_t k_pos = sg_id; k_pos <= q_pos; k_pos += NUM_SG) {
                    const std::size_t lp = k_pos / page_tokens;
                    const std::size_t off = k_pos % page_tokens;
                    const std::size_t phys_page = static_cast<std::size_t>(bt[lp]);
                    const sycl::half* k_ptr_t = pool_h + phys_page * page_stride + head_layer_off + off * kv_dim;
                    const sycl::half* v_ptr_t = k_ptr_t + kv_half_stride;
                    const auto* k_v4 = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(k_ptr_t);
                    const auto* v_v4 = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(v_ptr_t);

                    float partial = 0.0f;
                    #pragma unroll
                    for (int v = 0; v < NVECS; ++v) {
                        const auto kv = k_v4[v * SG_SIZE + lane];
                        partial += q_reg[v][0] * static_cast<float>(kv[0]) +
                                   q_reg[v][1] * static_cast<float>(kv[1]) +
                                   q_reg[v][2] * static_cast<float>(kv[2]) +
                                   q_reg[v][3] * static_cast<float>(kv[3]);
                    }
                    const float score_log2 = sycl::reduce_over_group(sg, partial, sycl::plus<float>()) * scale;

                    const float m_new = sycl::fmax(m_i, score_log2);
                    const float alpha = (l_i > 0.0f) ? sycl::native::exp2(m_i - m_new) : 0.0f;
                    const float p = sycl::native::exp2(score_log2 - m_new);
                    l_i = l_i * alpha + p;
                    m_i = m_new;

                    #pragma unroll
                    for (int v = 0; v < NVECS; ++v) {
                        const auto vv = v_v4[v * SG_SIZE + lane];
                        acc[v][0] = acc[v][0] * alpha + p * static_cast<float>(vv[0]);
                        acc[v][1] = acc[v][1] * alpha + p * static_cast<float>(vv[1]);
                        acc[v][2] = acc[v][2] * alpha + p * static_cast<float>(vv[2]);
                        acc[v][3] = acc[v][3] * alpha + p * static_cast<float>(vv[3]);
                    }
                }
            }

            if (lane == 0) {
                sm_m[sg_id] = m_i;
                sm_l[sg_id] = l_i;
            }
            float* sg_o = &sm_o[sg_id * HEAD_DIM];
            #pragma unroll
            for (int v = 0; v < NVECS; ++v) {
                const std::size_t d0 = (v * SG_SIZE + lane) * 4;
                sg_o[d0 + 0] = acc[v][0];
                sg_o[d0 + 1] = acc[v][1];
                sg_o[d0 + 2] = acc[v][2];
                sg_o[d0 + 3] = acc[v][3];
            }
            sycl::group_barrier(item.get_group());

            if (sg_id == 0) {
                const float my_l = sm_l[lane];
                const float my_m = (my_l > 0.0f) ? sm_m[lane] : -1.0e30f;
                const float m_global = sycl::reduce_over_group(sg, my_m, sycl::maximum<float>());

                float weights[NUM_SG];
                float l_total = 0.0f;
                #pragma unroll
                for (std::size_t s = 0; s < NUM_SG; ++s) {
                    const float ls = sm_l[s];
                    if (ls > 0.0f) {
                        const float ws = sycl::native::exp2(sm_m[s] - m_global);
                        weights[s] = ws;
                        l_total += ls * ws;
                    } else {
                        weights[s] = 0.0f;
                    }
                }
                const float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;

                OutT* out_vec = out_ptr + row * q_stride + head * HEAD_DIM;
                #pragma unroll
                for (int v = 0; v < NVECS; ++v) {
                    const std::size_t d0 = (v * SG_SIZE + lane) * 4;
                    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                    #pragma unroll
                    for (std::size_t s = 0; s < NUM_SG; ++s) {
                        const float ws = weights[s];
                        if (ws > 0.0f) {
                            const float* src = &sm_o[s * HEAD_DIM + d0];
                            o0 += ws * src[0];
                            o1 += ws * src[1];
                            o2 += ws * src[2];
                            o3 += ws * src[3];
                        }
                    }
                    out_vec[d0 + 0] = cast_attn_out<OutT>(o0 * inv_l);
                    out_vec[d0 + 1] = cast_attn_out<OutT>(o1 * inv_l);
                    out_vec[d0 + 2] = cast_attn_out<OutT>(o2 * inv_l);
                    out_vec[d0 + 3] = cast_attn_out<OutT>(o3 * inv_l);
                }
            }
        });
    });
}

// Tier 2: Vectorized Page-Outer Prefill Kernel for HEAD_DIM in {64, 128}
template <int HEAD_DIM, typename OutT>
void launch_paged_attention_prefill_vec(sycl::queue& q,
                                        const float* q_ptr,
                                        const sycl::half* pool_h,
                                        const std::int32_t* row_seq_ids,
                                        const std::int32_t* row_positions,
                                        const std::int32_t* block_tables,
                                        OutT* out_ptr,
                                        std::size_t num_rows,
                                        std::size_t max_pages_per_seq,
                                        std::size_t layer,
                                        std::size_t n_layers,
                                        std::size_t page_tokens,
                                        std::size_t n_heads,
                                        std::size_t n_kv_heads) {
    constexpr std::size_t SG_SIZE = 16;
    constexpr std::size_t PAIRS_PER_WG = 8;
    constexpr std::size_t LOCAL_SIZE = SG_SIZE * PAIRS_PER_WG;
    constexpr int NVECS = HEAD_DIM / (SG_SIZE * 4);

    const float scale = (1.0f / std::sqrt(static_cast<float>(HEAD_DIM))) * LOG2E_F;
    const std::size_t q_stride = n_heads * HEAD_DIM;
    const std::size_t kv_dim = n_kv_heads * HEAD_DIM;
    const std::size_t kv_half_stride = page_tokens * kv_dim;
    const std::size_t layer_stride = 2 * kv_half_stride;
    const std::size_t page_stride = n_layers * layer_stride;
    const std::size_t gqa_group = n_heads / n_kv_heads;
    const std::size_t total_pairs = num_rows * n_heads;
    const std::size_t num_wg = ceil_div(total_pairs, PAIRS_PER_WG);

    sycl::nd_range<1> range(sycl::range<1>(num_wg * LOCAL_SIZE), sycl::range<1>(LOCAL_SIZE));

    q.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t sg_id = sg.get_group_id()[0];
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t pair_idx = item.get_group(0) * PAIRS_PER_WG + sg_id;
        if (pair_idx >= total_pairs) return;

        const std::size_t row = pair_idx / n_heads;
        const std::size_t head = pair_idx % n_heads;
        const std::size_t kv_h = head / gqa_group;
        const std::size_t seq_id = static_cast<std::size_t>(row_seq_ids[row]);
        const std::size_t q_pos = static_cast<std::size_t>(row_positions[row]);
        const std::size_t num_pages = (q_pos / page_tokens) + 1;
        const std::int32_t* bt = block_tables + seq_id * max_pages_per_seq;
        const std::size_t head_layer_off = layer * layer_stride + kv_h * HEAD_DIM;

        const auto* q_v4 = reinterpret_cast<const sycl::vec<float, 4>*>(
            q_ptr + row * q_stride + head * HEAD_DIM);
        sycl::vec<float, 4> q_reg[NVECS];
        sycl::vec<float, 4> acc[NVECS];
        #pragma unroll
        for (int v = 0; v < NVECS; ++v) {
            q_reg[v] = q_v4[v * SG_SIZE + lane];
            acc[v] = sycl::vec<float, 4>(0.0f);
        }

        float m_i = -1.0e30f;
        float l_i = 0.0f;

        for (std::size_t lp = 0; lp < num_pages; ++lp) {
            const std::size_t phys_page = static_cast<std::size_t>(bt[lp]);
            const std::size_t p_start = lp * page_tokens;
            const std::size_t p_end = std::min(page_tokens, (q_pos + 1) - p_start);
            const std::size_t page_base = phys_page * page_stride + head_layer_off;

            for (std::size_t off = 0; off < p_end; ++off) {
                const sycl::half* k_ptr_t = pool_h + page_base + off * kv_dim;
                const sycl::half* v_ptr_t = k_ptr_t + kv_half_stride;
                const auto* k_v4 = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(k_ptr_t);
                const auto* v_v4 = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(v_ptr_t);

                float partial = 0.0f;
                #pragma unroll
                for (int v = 0; v < NVECS; ++v) {
                    const auto kv = k_v4[v * SG_SIZE + lane];
                    partial += q_reg[v][0] * static_cast<float>(kv[0]) +
                               q_reg[v][1] * static_cast<float>(kv[1]) +
                               q_reg[v][2] * static_cast<float>(kv[2]) +
                               q_reg[v][3] * static_cast<float>(kv[3]);
                }
                const float score_log2 = sycl::reduce_over_group(sg, partial, sycl::plus<float>()) * scale;

                const float m_new = sycl::fmax(m_i, score_log2);
                const float alpha = (l_i > 0.0f) ? sycl::native::exp2(m_i - m_new) : 0.0f;
                const float p = sycl::native::exp2(score_log2 - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;

                #pragma unroll
                for (int v = 0; v < NVECS; ++v) {
                    const auto vv = v_v4[v * SG_SIZE + lane];
                    acc[v][0] = acc[v][0] * alpha + p * static_cast<float>(vv[0]);
                    acc[v][1] = acc[v][1] * alpha + p * static_cast<float>(vv[1]);
                    acc[v][2] = acc[v][2] * alpha + p * static_cast<float>(vv[2]);
                    acc[v][3] = acc[v][3] * alpha + p * static_cast<float>(vv[3]);
                }
            }
        }

        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        OutT* out_vec = out_ptr + row * q_stride + head * HEAD_DIM;
        #pragma unroll
        for (int v = 0; v < NVECS; ++v) {
            const std::size_t d0 = (v * SG_SIZE + lane) * 4;
            out_vec[d0 + 0] = cast_attn_out<OutT>(acc[v][0] * inv_l);
            out_vec[d0 + 1] = cast_attn_out<OutT>(acc[v][1] * inv_l);
            out_vec[d0 + 2] = cast_attn_out<OutT>(acc[v][2] * inv_l);
            out_vec[d0 + 3] = cast_attn_out<OutT>(acc[v][3] * inv_l);
        }
    });
}

// Tier 3: Generic Fallback (arbitrary head_dim <= 256, page-outer loop)
template <typename OutT>
void launch_paged_attention_generic(sycl::queue& q,
                                    const float* q_ptr,
                                    const sycl::half* pool_h,
                                    const std::int32_t* row_seq_ids,
                                    const std::int32_t* row_positions,
                                    const std::int32_t* block_tables,
                                    OutT* out_ptr,
                                    std::size_t num_rows,
                                    std::size_t max_pages_per_seq,
                                    std::size_t layer,
                                    std::size_t n_layers,
                                    std::size_t page_tokens,
                                    std::size_t n_heads,
                                    std::size_t n_kv_heads,
                                    std::size_t head_dim) {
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
        const std::size_t num_pages = (q_pos / page_tokens) + 1;

        const float* q_vec = q_ptr + row * q_stride + h * head_dim;
        float q_reg[MAX_R];
        float acc[MAX_R];
        for (std::size_t r = 0; r < MAX_R; ++r) {
            const std::size_t d = r * SG_SIZE + lane;
            q_reg[r] = (d < head_dim) ? q_vec[d] : 0.0f;
            acc[r] = 0.0f;
        }

        const std::int32_t* bt = block_tables + seq_id * max_pages_per_seq;
        const std::size_t head_layer_off = layer * layer_stride + kv_h * head_dim;
        float m_i = -std::numeric_limits<float>::infinity();
        float l_i = 0.0f;

        for (std::size_t lp = 0; lp < num_pages; ++lp) {
            const std::size_t phys_page = static_cast<std::size_t>(bt[lp]);
            const std::size_t p_start = lp * page_tokens;
            const std::size_t p_end = std::min(page_tokens, (q_pos + 1) - p_start);
            const std::size_t page_base = phys_page * page_stride + head_layer_off;

            for (std::size_t in_page = 0; in_page < p_end; ++in_page) {
                const sycl::half* k_vec = pool_h + page_base + in_page * kv_dim;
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
                const float alpha = (l_i > 0.0f) ? sycl::exp(m_i - m_new) : 0.0f;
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
        }

        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        OutT* out_vec = out_ptr + row * q_stride + h * head_dim;
        for (std::size_t r = 0; r < MAX_R; ++r) {
            const std::size_t d = r * SG_SIZE + lane;
            if (d < head_dim) {
                out_vec[d] = cast_attn_out<OutT>(acc[r] * inv_l);
            }
        }
    });
}

template <typename OutT>
void dispatch_paged_attention(const float* q_ptr, const std::uint16_t* kv_pool_f16,
                              const std::int32_t* row_seq_ids,
                              const std::int32_t* row_positions,
                              const std::int32_t* block_tables,
                              OutT* out_ptr,
                              std::size_t num_rows, std::size_t max_pages_per_seq,
                              std::size_t layer, std::size_t n_layers,
                              std::size_t page_tokens,
                              std::size_t n_heads, std::size_t n_kv_heads,
                              std::size_t head_dim,
                              const std::uint16_t* q_f16 = nullptr) {
    if (num_rows == 0 || n_heads == 0 || n_kv_heads == 0 || head_dim == 0) return;
    if (head_dim > 256) {
        throw std::runtime_error("kernel_paged_attention: head_dim > 256 not yet supported");
    }

    auto& q = get_sycl_queue();
    const auto* pool_h = reinterpret_cast<const sycl::half*>(kv_pool_f16);
    const std::size_t total_pairs = num_rows * n_heads;
    const bool xmx_ok = (q_f16 != nullptr && num_rows >= 32 &&
                         page_tokens >= 16 && (page_tokens % 16 == 0));

    if (head_dim == 64) {
        if (xmx_ok) {
            launch_paged_attention_xmx_prefill<64, OutT>(
                q, q_ptr, reinterpret_cast<const sycl::half*>(q_f16), pool_h,
                row_seq_ids, row_positions, block_tables, out_ptr,
                num_rows, max_pages_per_seq, layer, n_layers, page_tokens, n_heads, n_kv_heads);
        } else if (total_pairs <= 256) {
            launch_paged_attention_flash_decode<64, OutT>(
                q, q_ptr, pool_h, row_seq_ids, row_positions, block_tables, out_ptr,
                num_rows, max_pages_per_seq, layer, n_layers, page_tokens, n_heads, n_kv_heads);
        } else {
            launch_paged_attention_prefill_vec<64, OutT>(
                q, q_ptr, pool_h, row_seq_ids, row_positions, block_tables, out_ptr,
                num_rows, max_pages_per_seq, layer, n_layers, page_tokens, n_heads, n_kv_heads);
        }
        return;
    }
    if (head_dim == 128) {
        if (xmx_ok) {
            launch_paged_attention_xmx_prefill<128, OutT>(
                q, q_ptr, reinterpret_cast<const sycl::half*>(q_f16), pool_h,
                row_seq_ids, row_positions, block_tables, out_ptr,
                num_rows, max_pages_per_seq, layer, n_layers, page_tokens, n_heads, n_kv_heads);
        } else if (total_pairs <= 256) {
            launch_paged_attention_flash_decode<128, OutT>(
                q, q_ptr, pool_h, row_seq_ids, row_positions, block_tables, out_ptr,
                num_rows, max_pages_per_seq, layer, n_layers, page_tokens, n_heads, n_kv_heads);
        } else {
            launch_paged_attention_prefill_vec<128, OutT>(
                q, q_ptr, pool_h, row_seq_ids, row_positions, block_tables, out_ptr,
                num_rows, max_pages_per_seq, layer, n_layers, page_tokens, n_heads, n_kv_heads);
        }
        return;
    }

    launch_paged_attention_generic<OutT>(
        q, q_ptr, pool_h, row_seq_ids, row_positions, block_tables, out_ptr,
        num_rows, max_pages_per_seq, layer, n_layers, page_tokens, n_heads, n_kv_heads, head_dim);
}

} // namespace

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
    dispatch_paged_attention<float>(
        q_ptr, kv_pool_f16, row_seq_ids, row_positions, block_tables, out,
        num_rows, max_pages_per_seq, layer, n_layers, page_tokens, n_heads, n_kv_heads, head_dim);
}

void kernel_paged_attention_f16_out(const float* q_ptr, const std::uint16_t* kv_pool_f16,
                                    const std::int32_t* row_seq_ids,
                                    const std::int32_t* row_positions,
                                    const std::int32_t* block_tables,
                                    std::uint16_t* out_f16,
                                    std::size_t num_rows, std::size_t max_pages_per_seq,
                                    std::size_t layer, std::size_t n_layers,
                                    std::size_t page_tokens,
                                    std::size_t n_heads, std::size_t n_kv_heads,
                                    std::size_t head_dim,
                                    const std::uint16_t* q_f16) {
    dispatch_paged_attention<sycl::half>(
        q_ptr, kv_pool_f16, row_seq_ids, row_positions, block_tables,
        reinterpret_cast<sycl::half*>(out_f16),
        num_rows, max_pages_per_seq, layer, n_layers, page_tokens, n_heads, n_kv_heads, head_dim, q_f16);
}

// =========================================================================
// v0.7: Quantized Paged KV Cache (KV-Q8: int8 codes + fp16 scale per 64-dim group)
// =========================================================================

void kernel_rope_qkv_and_kv_write_q8(const float* qkv, float* q_out,
                                     std::uint8_t* kv_code_pool,
                                     std::uint16_t* kv_scale_pool,
                                     const std::int32_t* positions,
                                     const std::int32_t* slot_pages,
                                     const std::int32_t* slot_offsets,
                                     std::size_t num_rows, std::size_t layer,
                                     std::size_t n_layers, std::size_t page_tokens,
                                     std::size_t n_heads, std::size_t n_kv_heads,
                                     std::size_t head_dim, float rope_theta,
                                     std::uint16_t* q_out_f16,
                                     const float* rope_freqs, bool neox) {
    if (num_rows == 0 || n_heads == 0 || n_kv_heads == 0 || head_dim == 0) return;
    auto& q = get_sycl_queue();
    const std::size_t half = head_dim / 2;
    const std::size_t embd_dim = n_heads * head_dim;
    const std::size_t kv_dim = n_kv_heads * head_dim;
    const std::size_t qkv_dim = embd_dim + 2 * kv_dim;
    const float inv_freq_scale =
        static_cast<float>(-2.0 * std::log2(static_cast<double>(rope_theta)) / static_cast<double>(head_dim));

    // 1) Q RoPE + optional FP16 output for XMX attention prefill
    {
        const std::size_t total_q = num_rows * n_heads * half;
        if (total_q > 0) {
            auto* q_h = reinterpret_cast<sycl::half*>(q_out_f16);
            q.parallel_for(sycl::range<1>(total_q), [=](sycl::id<1> idx_id) {
                const std::size_t idx = idx_id[0];
                const std::size_t i = idx % half;
                const std::size_t tmp = idx / half;
                const std::size_t h = tmp % n_heads;
                const std::size_t row = tmp / n_heads;

                float inv_freq = sycl::native::exp2(static_cast<float>(i) * inv_freq_scale);
                if (rope_freqs) {
                    const float ff = rope_freqs[i];
                    if (ff != 0.0f) inv_freq /= ff;
                }
                const float theta = static_cast<float>(positions[row]) * inv_freq;
                const float cos_t = sycl::native::cos(theta);
                const float sin_t = sycl::native::sin(theta);
                const std::size_t i0 = neox ? i : (2u * i);
                const std::size_t i1 = neox ? (i + half) : (2u * i + 1u);

                const float* qr = qkv + row * qkv_dim + h * head_dim;
                const float q0 = qr[i0];
                const float q1 = qr[i1];
                const float ro0 = q0 * cos_t - q1 * sin_t;
                const float ro1 = q0 * sin_t + q1 * cos_t;
                const std::size_t q_off = row * embd_dim + h * head_dim;
                if (q_out) {
                    q_out[q_off + i0] = ro0;
                    q_out[q_off + i1] = ro1;
                }
                if (q_h) {
                    q_h[q_off + i0] = static_cast<sycl::half>(ro0);
                    q_h[q_off + i1] = static_cast<sycl::half>(ro1);
                }
            });
        }
    }

    // 2) K RoPE + V copy + per-64-group INT8 quantization into paged pools
    const std::size_t ng = (head_dim + 63) / 64;
    const std::size_t code_half = page_tokens * kv_dim;
    const std::size_t code_layer = 2 * code_half;
    const std::size_t code_page = n_layers * code_layer;
    const std::size_t scale_tok = n_kv_heads * ng;
    const std::size_t scale_half = page_tokens * scale_tok;
    const std::size_t scale_layer = 2 * scale_half;
    const std::size_t scale_page = n_layers * scale_layer;
    constexpr std::size_t SG_SIZE = 16;
    const std::size_t groups = num_rows * n_kv_heads * ng * 2;
    const std::size_t total_threads = groups * SG_SIZE;

    q.parallel_for(sycl::nd_range<1>(total_threads, SG_SIZE),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t gidx = item.get_group(0);
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t is_v = gidx % 2;
        const std::size_t tmp1 = gidx / 2;
        const std::size_t g = tmp1 % ng;
        const std::size_t tmp2 = tmp1 / ng;
        const std::size_t h = tmp2 % n_kv_heads;
        const std::size_t row = tmp2 / n_kv_heads;

        const std::size_t d0 = g * 64;
        const std::size_t d1 = sycl::min(head_dim, d0 + 64);
        const std::size_t count = d1 - d0;

        const std::size_t phys_page = static_cast<std::size_t>(slot_pages[row]);
        const std::size_t offset = static_cast<std::size_t>(slot_offsets[row]);
        const std::size_t cbase = phys_page * code_page + layer * code_layer +
                                  is_v * code_half + offset * kv_dim + h * head_dim + d0;
        const std::size_t sbase = phys_page * scale_page + layer * scale_layer +
                                  is_v * scale_half + offset * scale_tok + h * ng + g;

        const float* src = qkv + row * qkv_dim + embd_dim + is_v * kv_dim + h * head_dim;

        float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float local_amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::size_t local = lane * 4 + static_cast<std::size_t>(k);
            if (local < count) {
                const std::size_t d = d0 + local;
                float val;
                if (is_v) {
                    val = src[d];
                } else {
                    const std::size_t i0 = neox ? (d % half) : (d & ~std::size_t(1));
                    const std::size_t i1 = neox ? (i0 + half) : (i0 + 1);
                    const std::size_t pair_i = neox ? i0 : (d >> 1);
                    float inv_f = sycl::native::exp2(static_cast<float>(pair_i) * inv_freq_scale);
                    if (rope_freqs) {
                        const float ff = rope_freqs[pair_i];
                        if (ff != 0.0f) inv_f /= ff;
                    }
                    const float theta = static_cast<float>(positions[row]) * inv_f;
                    const float c = sycl::native::cos(theta);
                    const float s = sycl::native::sin(theta);
                    const float x0 = src[i0];
                    const float x1 = src[i1];
                    val = (d == i0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
                }
                vals[k] = val;
                const float av = sycl::fabs(val);
                if (av > local_amax) local_amax = av;
            }
        }
        const float amax = sycl::reduce_over_group(sg, local_amax, sycl::maximum<float>());
        const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
        if (lane == 0) {
            const sycl::half sh = static_cast<sycl::half>(sc);
            kv_scale_pool[sbase] = sycl::bit_cast<std::uint16_t>(sh);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::size_t local = lane * 4 + static_cast<std::size_t>(k);
            if (local < count) {
                const float v = vals[k] * inv;
                int qi = static_cast<int>(v + (v >= 0.0f ? 0.5f : -0.5f));
                qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
                kv_code_pool[cbase + local] = static_cast<std::uint8_t>(static_cast<std::int8_t>(qi));
            }
        }
    });
}

namespace {
// Direct INT8-reading FlashDecoding Split-K PagedAttention for KV-Q8 pools (INT8 codes + FP16 scales/groups)
template <int HEAD_DIM, typename OutT>
void launch_paged_attention_q8_flash_decode(sycl::queue& q,
                                            const float* q_ptr,
                                            const std::uint8_t* code_pool,
                                            const sycl::half* scale_pool,
                                            const std::int32_t* row_seq_ids,
                                            const std::int32_t* row_positions,
                                            const std::int32_t* block_tables,
                                            OutT* out_ptr,
                                            std::size_t num_rows,
                                            std::size_t max_pages_per_seq,
                                            std::size_t layer,
                                            std::size_t n_layers,
                                            std::size_t page_tokens,
                                            std::size_t n_heads,
                                            std::size_t n_kv_heads) {
    constexpr std::size_t SG_SIZE = 16;
    constexpr std::size_t NUM_SG = 16;
    constexpr std::size_t LOCAL_SIZE = SG_SIZE * NUM_SG; // 256
    constexpr std::size_t NG = (HEAD_DIM + 63) / 64;
    constexpr int NVECS = HEAD_DIM / (SG_SIZE * 4); // 1 for D=64, 2 for D=128

    const float scale = (1.0f / std::sqrt(static_cast<float>(HEAD_DIM))) * LOG2E_F;
    const std::size_t q_stride = n_heads * HEAD_DIM;
    const std::size_t kv_dim = n_kv_heads * HEAD_DIM;
    const std::size_t code_half = page_tokens * kv_dim;
    const std::size_t code_layer = 2 * code_half;
    const std::size_t code_page = n_layers * code_layer;
    const std::size_t scale_tok = n_kv_heads * NG;
    const std::size_t scale_half = page_tokens * scale_tok;
    const std::size_t scale_layer = 2 * scale_half;
    const std::size_t scale_page = n_layers * scale_layer;
    const std::size_t gqa_group = n_heads / n_kv_heads;
    const std::size_t total_pairs = num_rows * n_heads;

    sycl::nd_range<1> range(sycl::range<1>(total_pairs * LOCAL_SIZE), sycl::range<1>(LOCAL_SIZE));

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_m(NUM_SG, h);
        sycl::local_accessor<float, 1> sm_l(NUM_SG, h);
        sycl::local_accessor<float, 1> sm_o(NUM_SG * HEAD_DIM, h);

        h.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t pair_idx = item.get_group(0);
            const std::size_t sg_id = sg.get_group_id()[0];
            const std::size_t lane = sg.get_local_id()[0];

            const std::size_t row = pair_idx / n_heads;
            const std::size_t head = pair_idx % n_heads;
            const std::size_t kv_h = head / gqa_group;
            const std::size_t seq_id = static_cast<std::size_t>(row_seq_ids[row]);
            const std::size_t q_pos = static_cast<std::size_t>(row_positions[row]);
            const std::size_t num_pages = (q_pos / page_tokens) + 1;
            const std::int32_t* bt = block_tables + seq_id * max_pages_per_seq;

            const auto* q_v4 = reinterpret_cast<const sycl::vec<float, 4>*>(
                q_ptr + row * q_stride + head * HEAD_DIM);
            sycl::vec<float, 4> q_reg[NVECS];
            sycl::vec<float, 4> acc[NVECS];
            #pragma unroll
            for (int v = 0; v < NVECS; ++v) {
                q_reg[v] = q_v4[v * SG_SIZE + lane];
                acc[v] = sycl::vec<float, 4>(0.0f);
            }

            float m_i = -1.0e30f;
            float l_i = 0.0f;

            const std::size_t c_layer_off = layer * code_layer + kv_h * HEAD_DIM;
            const std::size_t s_layer_off = layer * scale_layer + kv_h * NG;

            for (std::size_t kp = sg_id; kp <= q_pos; kp += NUM_SG) {
                const std::size_t lp = kp / page_tokens;
                const std::size_t off = kp % page_tokens;
                const std::size_t phys = static_cast<std::size_t>(bt[lp]);
                const std::uint8_t* k_code = code_pool + phys * code_page + c_layer_off + off * kv_dim;
                const std::uint8_t* v_code = k_code + code_half;
                const sycl::half* k_sc = scale_pool + phys * scale_page + s_layer_off + off * scale_tok;
                const sycl::half* v_sc = k_sc + scale_half;

                float partial = 0.0f;
                #pragma unroll
                for (int v = 0; v < NVECS; ++v) {
                    const std::size_t d0 = (v * SG_SIZE + lane) * 4;
                    const std::size_t grp = d0 >> 6;
                    const float sc = static_cast<float>(k_sc[grp]);
                    const auto* k4 = reinterpret_cast<const sycl::vec<std::int8_t, 4>*>(k_code + d0);
                    const auto kv = k4[0];
                    partial += (q_reg[v][0] * static_cast<float>(kv[0]) +
                                q_reg[v][1] * static_cast<float>(kv[1]) +
                                q_reg[v][2] * static_cast<float>(kv[2]) +
                                q_reg[v][3] * static_cast<float>(kv[3])) * sc;
                }
                const float score_log2 = sycl::reduce_over_group(sg, partial, sycl::plus<float>()) * scale;

                const float m_new = sycl::fmax(m_i, score_log2);
                const float alpha = (l_i > 0.0f) ? sycl::native::exp2(m_i - m_new) : 0.0f;
                const float p = sycl::native::exp2(score_log2 - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;

                #pragma unroll
                for (int v = 0; v < NVECS; ++v) {
                    const std::size_t d0 = (v * SG_SIZE + lane) * 4;
                    const std::size_t grp = d0 >> 6;
                    const float sc = static_cast<float>(v_sc[grp]) * p;
                    const auto* v4 = reinterpret_cast<const sycl::vec<std::int8_t, 4>*>(v_code + d0);
                    const auto vv = v4[0];
                    acc[v][0] = acc[v][0] * alpha + sc * static_cast<float>(vv[0]);
                    acc[v][1] = acc[v][1] * alpha + sc * static_cast<float>(vv[1]);
                    acc[v][2] = acc[v][2] * alpha + sc * static_cast<float>(vv[2]);
                    acc[v][3] = acc[v][3] * alpha + sc * static_cast<float>(vv[3]);
                }
            }

            if (lane == 0) {
                sm_m[sg_id] = m_i;
                sm_l[sg_id] = l_i;
            }
            float* sg_o = &sm_o[sg_id * HEAD_DIM];
            #pragma unroll
            for (int v = 0; v < NVECS; ++v) {
                const std::size_t d0 = (v * SG_SIZE + lane) * 4;
                sg_o[d0 + 0] = acc[v][0];
                sg_o[d0 + 1] = acc[v][1];
                sg_o[d0 + 2] = acc[v][2];
                sg_o[d0 + 3] = acc[v][3];
            }
            sycl::group_barrier(item.get_group());

            if (sg_id == 0) {
                const float my_l = sm_l[lane];
                const float my_m = (my_l > 0.0f) ? sm_m[lane] : -1.0e30f;
                const float m_global = sycl::reduce_over_group(sg, my_m, sycl::maximum<float>());

                float weights[NUM_SG];
                float l_total = 0.0f;
                #pragma unroll
                for (std::size_t s = 0; s < NUM_SG; ++s) {
                    const float ls = sm_l[s];
                    if (ls > 0.0f) {
                        const float ws = sycl::native::exp2(sm_m[s] - m_global);
                        weights[s] = ws;
                        l_total += ls * ws;
                    } else {
                        weights[s] = 0.0f;
                    }
                }
                const float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;

                OutT* out_vec = out_ptr + row * q_stride + head * HEAD_DIM;
                #pragma unroll
                for (int v = 0; v < NVECS; ++v) {
                    const std::size_t d0 = (v * SG_SIZE + lane) * 4;
                    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                    #pragma unroll
                    for (std::size_t s = 0; s < NUM_SG; ++s) {
                        const float ws = weights[s];
                        if (ws > 0.0f) {
                            const float* src = &sm_o[s * HEAD_DIM + d0];
                            o0 += ws * src[0];
                            o1 += ws * src[1];
                            o2 += ws * src[2];
                            o3 += ws * src[3];
                        }
                    }
                    out_vec[d0 + 0] = cast_attn_out<OutT>(o0 * inv_l);
                    out_vec[d0 + 1] = cast_attn_out<OutT>(o1 * inv_l);
                    out_vec[d0 + 2] = cast_attn_out<OutT>(o2 * inv_l);
                    out_vec[d0 + 3] = cast_attn_out<OutT>(o3 * inv_l);
                }
            }
        });
    });
}

// Multi-row / prefill INT8-reading PagedAttention for KV-Q8 (1 WG = 8 subgroups per 8 rows)
template <int HEAD_DIM, typename OutT>
void launch_paged_attention_q8_prefill(sycl::queue& q,
                                       const float* q_ptr,
                                       const std::uint8_t* code_pool,
                                       const sycl::half* scale_pool,
                                       const std::int32_t* row_seq_ids,
                                       const std::int32_t* row_positions,
                                       const std::int32_t* block_tables,
                                       OutT* out_ptr,
                                       std::size_t num_rows,
                                       std::size_t max_pages_per_seq,
                                       std::size_t layer,
                                       std::size_t n_layers,
                                       std::size_t page_tokens,
                                       std::size_t n_heads,
                                       std::size_t n_kv_heads) {
    constexpr std::size_t SG_SIZE = 16;
    constexpr std::size_t PAIRS_PER_WG = 8;
    constexpr std::size_t LOCAL_SIZE = SG_SIZE * PAIRS_PER_WG;
    constexpr std::size_t NG = (HEAD_DIM + 63) / 64;
    constexpr int NVECS = HEAD_DIM / (SG_SIZE * 4);

    const float scale = (1.0f / std::sqrt(static_cast<float>(HEAD_DIM))) * LOG2E_F;
    const std::size_t q_stride = n_heads * HEAD_DIM;
    const std::size_t kv_dim = n_kv_heads * HEAD_DIM;
    const std::size_t code_half = page_tokens * kv_dim;
    const std::size_t code_layer = 2 * code_half;
    const std::size_t code_page = n_layers * code_layer;
    const std::size_t scale_tok = n_kv_heads * NG;
    const std::size_t scale_half = page_tokens * scale_tok;
    const std::size_t scale_layer = 2 * scale_half;
    const std::size_t scale_page = n_layers * scale_layer;
    const std::size_t gqa_group = n_heads / n_kv_heads;
    const std::size_t total_pairs = num_rows * n_heads;
    const std::size_t num_wg = ceil_div(total_pairs, PAIRS_PER_WG);

    sycl::nd_range<1> range(sycl::range<1>(num_wg * LOCAL_SIZE), sycl::range<1>(LOCAL_SIZE));

    q.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t sg_id = sg.get_group_id()[0];
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t pair_idx = item.get_group(0) * PAIRS_PER_WG + sg_id;
        if (pair_idx >= total_pairs) return;

        const std::size_t row = pair_idx / n_heads;
        const std::size_t head = pair_idx % n_heads;
        const std::size_t kv_h = head / gqa_group;
        const std::size_t seq_id = static_cast<std::size_t>(row_seq_ids[row]);
        const std::size_t q_pos = static_cast<std::size_t>(row_positions[row]);
        const std::size_t num_pages = (q_pos / page_tokens) + 1;
        const std::int32_t* bt = block_tables + seq_id * max_pages_per_seq;
        const std::size_t c_layer_off = layer * code_layer + kv_h * HEAD_DIM;
        const std::size_t s_layer_off = layer * scale_layer + kv_h * NG;

        const auto* q_v4 = reinterpret_cast<const sycl::vec<float, 4>*>(
            q_ptr + row * q_stride + head * HEAD_DIM);
        sycl::vec<float, 4> q_reg[NVECS];
        sycl::vec<float, 4> acc[NVECS];
        #pragma unroll
        for (int v = 0; v < NVECS; ++v) {
            q_reg[v] = q_v4[v * SG_SIZE + lane];
            acc[v] = sycl::vec<float, 4>(0.0f);
        }

        float m_i = -1.0e30f;
        float l_i = 0.0f;

        for (std::size_t lp = 0; lp < num_pages; ++lp) {
            const std::size_t phys = static_cast<std::size_t>(bt[lp]);
            const std::size_t p_start = lp * page_tokens;
            const std::size_t p_end = std::min(page_tokens, (q_pos + 1) - p_start);
            for (std::size_t off = 0; off < p_end; ++off) {
                const std::uint8_t* k_code = code_pool + phys * code_page + c_layer_off + off * kv_dim;
                const std::uint8_t* v_code = k_code + code_half;
                const sycl::half* k_sc = scale_pool + phys * scale_page + s_layer_off + off * scale_tok;
                const sycl::half* v_sc = k_sc + scale_half;

                float partial = 0.0f;
                #pragma unroll
                for (int v = 0; v < NVECS; ++v) {
                    const std::size_t d0 = (v * SG_SIZE + lane) * 4;
                    const std::size_t grp = d0 >> 6;
                    const float sc = static_cast<float>(k_sc[grp]);
                    const auto* k4 = reinterpret_cast<const sycl::vec<std::int8_t, 4>*>(k_code + d0);
                    const auto kv = k4[0];
                    partial += (q_reg[v][0] * static_cast<float>(kv[0]) +
                                q_reg[v][1] * static_cast<float>(kv[1]) +
                                q_reg[v][2] * static_cast<float>(kv[2]) +
                                q_reg[v][3] * static_cast<float>(kv[3])) * sc;
                }
                const float score_log2 = sycl::reduce_over_group(sg, partial, sycl::plus<float>()) * scale;

                const float m_new = sycl::fmax(m_i, score_log2);
                const float alpha = (l_i > 0.0f) ? sycl::native::exp2(m_i - m_new) : 0.0f;
                const float p = sycl::native::exp2(score_log2 - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;

                #pragma unroll
                for (int v = 0; v < NVECS; ++v) {
                    const std::size_t d0 = (v * SG_SIZE + lane) * 4;
                    const std::size_t grp = d0 >> 6;
                    const float sc = static_cast<float>(v_sc[grp]) * p;
                    const auto* v4 = reinterpret_cast<const sycl::vec<std::int8_t, 4>*>(v_code + d0);
                    const auto vv = v4[0];
                    acc[v][0] = acc[v][0] * alpha + sc * static_cast<float>(vv[0]);
                    acc[v][1] = acc[v][1] * alpha + sc * static_cast<float>(vv[1]);
                    acc[v][2] = acc[v][2] * alpha + sc * static_cast<float>(vv[2]);
                    acc[v][3] = acc[v][3] * alpha + sc * static_cast<float>(vv[3]);
                }
            }
        }

        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        OutT* out_vec = out_ptr + row * q_stride + head * HEAD_DIM;
        #pragma unroll
        for (int v = 0; v < NVECS; ++v) {
            const std::size_t d0 = (v * SG_SIZE + lane) * 4;
            out_vec[d0 + 0] = cast_attn_out<OutT>(acc[v][0] * inv_l);
            out_vec[d0 + 1] = cast_attn_out<OutT>(acc[v][1] * inv_l);
            out_vec[d0 + 2] = cast_attn_out<OutT>(acc[v][2] * inv_l);
            out_vec[d0 + 3] = cast_attn_out<OutT>(acc[v][3] * inv_l);
        }
    });
}
} // namespace

void kernel_paged_attention_q8_f16_out(const float* q_ptr,
                                       const std::uint8_t* kv_code_pool,
                                       const std::uint16_t* kv_scale_pool,
                                       const std::int32_t* row_seq_ids,
                                       const std::int32_t* row_positions,
                                       const std::int32_t* block_tables,
                                       std::uint16_t* out_f16,
                                       std::size_t num_rows, std::size_t max_pages_per_seq,
                                       std::size_t layer, std::size_t n_layers,
                                       std::size_t page_tokens,
                                       std::size_t n_heads, std::size_t n_kv_heads,
                                       std::size_t head_dim) {
    if (num_rows == 0 || n_heads == 0 || n_kv_heads == 0 || head_dim == 0) return;
    auto& q = get_sycl_queue();
    const auto* sp = reinterpret_cast<const sycl::half*>(kv_scale_pool);
    auto* out_h = reinterpret_cast<sycl::half*>(out_f16);
    if (head_dim == 64) {
        if (num_rows <= 8) {
            launch_paged_attention_q8_flash_decode<64, sycl::half>(
                q, q_ptr, kv_code_pool, sp, row_seq_ids, row_positions, block_tables, out_h,
                num_rows, max_pages_per_seq, layer, n_layers, page_tokens, n_heads, n_kv_heads);
        } else {
            launch_paged_attention_q8_prefill<64, sycl::half>(
                q, q_ptr, kv_code_pool, sp, row_seq_ids, row_positions, block_tables, out_h,
                num_rows, max_pages_per_seq, layer, n_layers, page_tokens, n_heads, n_kv_heads);
        }
    } else if (head_dim == 128) {
        if (num_rows <= 8) {
            launch_paged_attention_q8_flash_decode<128, sycl::half>(
                q, q_ptr, kv_code_pool, sp, row_seq_ids, row_positions, block_tables, out_h,
                num_rows, max_pages_per_seq, layer, n_layers, page_tokens, n_heads, n_kv_heads);
        } else {
            launch_paged_attention_q8_prefill<128, sycl::half>(
                q, q_ptr, kv_code_pool, sp, row_seq_ids, row_positions, block_tables, out_h,
                num_rows, max_pages_per_seq, layer, n_layers, page_tokens, n_heads, n_kv_heads);
        }
    } else {
        // Generic fallback for head_dim not in {64, 128}
        const std::size_t ng = (head_dim + 63) / 64;
        const std::size_t q_stride = n_heads * head_dim;
        const std::size_t kv_dim = n_kv_heads * head_dim;
        const std::size_t code_half = page_tokens * kv_dim;
        const std::size_t code_layer = 2 * code_half;
        const std::size_t code_page = n_layers * code_layer;
        const std::size_t scale_tok = n_kv_heads * ng;
        const std::size_t scale_half = page_tokens * scale_tok;
        const std::size_t scale_layer = 2 * scale_half;
        const std::size_t scale_page = n_layers * scale_layer;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const std::size_t gqa_group = n_heads / n_kv_heads;
        q.parallel_for(sycl::range<1>(num_rows * n_heads), [=](sycl::id<1> idx) {
            const std::size_t row = idx[0] / n_heads;
            const std::size_t hh = idx[0] % n_heads;
            const std::size_t kv_h = hh / gqa_group;
            const std::size_t seq_id = static_cast<std::size_t>(row_seq_ids[row]);
            const std::size_t q_pos = static_cast<std::size_t>(row_positions[row]);
            const std::int32_t* bt = block_tables + seq_id * max_pages_per_seq;
            const float* qv = q_ptr + row * q_stride + hh * head_dim;

            float max_s = -1.0e30f;
            float sum = 0.0f;
            for (std::size_t kp = 0; kp <= q_pos; ++kp) {
                const std::size_t phys = static_cast<std::size_t>(bt[kp / page_tokens]);
                const std::size_t off = kp % page_tokens;
                const std::size_t cb = phys * code_page + layer * code_layer + off * kv_dim + kv_h * head_dim;
                const std::size_t sb = phys * scale_page + layer * scale_layer + off * scale_tok + kv_h * ng;
                float dot = 0.0f;
                for (std::size_t g = 0; g < ng; ++g) {
                    const float sc = static_cast<float>(sp[sb + g]);
                    const std::size_t d0 = g * 64;
                    const std::size_t d1 = std::min(head_dim, d0 + 64);
                    float gdot = 0.0f;
                    for (std::size_t d = d0; d < d1; ++d)
                        gdot += qv[d] * static_cast<float>(static_cast<std::int8_t>(kv_code_pool[cb + d]));
                    dot += gdot * sc;
                }
                const float s = dot * scale;
                if (s > max_s) max_s = s;
            }
            for (std::size_t kp = 0; kp <= q_pos; ++kp) {
                const std::size_t phys = static_cast<std::size_t>(bt[kp / page_tokens]);
                const std::size_t off = kp % page_tokens;
                const std::size_t cb = phys * code_page + layer * code_layer + off * kv_dim + kv_h * head_dim;
                const std::size_t sb = phys * scale_page + layer * scale_layer + off * scale_tok + kv_h * ng;
                float dot = 0.0f;
                for (std::size_t g = 0; g < ng; ++g) {
                    const float sc = static_cast<float>(sp[sb + g]);
                    const std::size_t d0 = g * 64;
                    const std::size_t d1 = std::min(head_dim, d0 + 64);
                    float gdot = 0.0f;
                    for (std::size_t d = d0; d < d1; ++d)
                        gdot += qv[d] * static_cast<float>(static_cast<std::int8_t>(kv_code_pool[cb + d]));
                    dot += gdot * sc;
                }
                sum += sycl::exp(dot * scale - max_s);
            }
            const float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
            for (std::size_t d = 0; d < head_dim; ++d) {
                const std::size_t g = d >> 6;
                float acc = 0.0f;
                for (std::size_t kp = 0; kp <= q_pos; ++kp) {
                    const std::size_t phys = static_cast<std::size_t>(bt[kp / page_tokens]);
                    const std::size_t off = kp % page_tokens;
                    const std::size_t cb = phys * code_page + layer * code_layer + code_half + off * kv_dim + kv_h * head_dim;
                    const std::size_t sb = phys * scale_page + layer * scale_layer + scale_half + off * scale_tok + kv_h * ng;
                    const float sc = static_cast<float>(sp[sb + g]);
                    const std::size_t kcb = phys * code_page + layer * code_layer + off * kv_dim + kv_h * head_dim;
                    const std::size_t ksb = phys * scale_page + layer * scale_layer + off * scale_tok + kv_h * ng;
                    float dot = 0.0f;
                    for (std::size_t gg = 0; gg < ng; ++gg) {
                        const float ksc = static_cast<float>(sp[ksb + gg]);
                        const std::size_t d0 = gg * 64;
                        const std::size_t d1 = std::min(head_dim, d0 + 64);
                        float gd = 0.0f;
                        for (std::size_t dd = d0; dd < d1; ++dd)
                            gd += qv[dd] * static_cast<float>(static_cast<std::int8_t>(kv_code_pool[kcb + dd]));
                        dot += gd * ksc;
                    }
                    const float w = sycl::exp(dot * scale - max_s);
                    acc += w * static_cast<float>(static_cast<std::int8_t>(kv_code_pool[cb + d])) * sc;
                }
                reinterpret_cast<sycl::half*>(out_f16)[row * q_stride + hh * head_dim + d] =
                    static_cast<sycl::half>(acc * inv);
            }
        });
    }
}

// =========================================================================
// v0.8: Native-quant GGUF MoE expert GEMV on device (no weight transcode)
// Reads raw Q4_K/Q5_K/Q6_K/IQ4_XS blocks directly from VRAM slot pool.
// =========================================================================

namespace {

// Non-linear IQ4 lookup table (GGUF kvalues_iq4nl).
inline float iq4nl_lookup(int idx) {
    switch (idx) {
        case 0: return -127.0f; case 1: return -104.0f; case 2: return -83.0f;
        case 3: return -65.0f;  case 4: return -49.0f;  case 5: return -35.0f;
        case 6: return -22.0f;  case 7: return -10.0f;  case 8: return 1.0f;
        case 9: return 13.0f;   case 10: return 25.0f;  case 11: return 38.0f;
        case 12: return 53.0f;  case 13: return 69.0f;  case 14: return 89.0f;
        default: return 113.0f;
    }
}

// GGML Q4_K/Q5_K sub-block (0..7) 6-bit scale/min unpack.
inline void k_scale_min_dev(int j, const std::uint8_t* q, std::uint8_t& d, std::uint8_t& m) {
    if (j < 4) {
        d = static_cast<std::uint8_t>(q[j] & 63u);
        m = static_cast<std::uint8_t>(q[j + 4] & 63u);
    } else {
        d = static_cast<std::uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Dot a row of raw GGUF quantized weights with fp16 activation vector `xh[cols]`.
// Only the elements at indices (lane, lane+SG, ...) are accumulated by this lane.
inline float row_dot_quant_dev(const std::uint8_t* rowp, std::uint32_t ty, std::size_t cols,
                               const sycl::half* xh, std::size_t lane, std::size_t SG) {
    float out = 0.0f;
    if (ty == 12 || ty == 13) { // Q4_K / Q5_K
        const bool is_q5 = (ty == 13);
        const std::size_t nb = cols / 256;
        const std::size_t bsz = is_q5 ? 176 : 144;
        for (std::size_t blk = 0; blk < nb; ++blk) {
            const std::uint8_t* p = rowp + blk * bsz;
            const float d0 = static_cast<float>(*reinterpret_cast<const sycl::half*>(p));
            const float dm = static_cast<float>(*reinterpret_cast<const sycl::half*>(p + 2));
            const std::uint8_t* sc = p + 4;
            const std::uint8_t* qh = is_q5 ? (p + 16) : nullptr;
            const std::uint8_t* qlb = p + (is_q5 ? 48 : 16);
            std::uint8_t u1 = 1, u2 = 2;
            for (int jj = 0; jj < 4; ++jj) {
                std::uint8_t s1, m1, s2, m2;
                k_scale_min_dev(jj * 2 + 0, sc, s1, m1);
                k_scale_min_dev(jj * 2 + 1, sc, s2, m2);
                const float d1 = d0 * static_cast<float>(s1);
                const float mn1 = dm * static_cast<float>(m1);
                const float d2 = d0 * static_cast<float>(s2);
                const float mn2 = dm * static_cast<float>(m2);
                const std::uint8_t* qg = qlb + jj * 32;
                const std::size_t xoff = blk * 256 + static_cast<std::size_t>(jj) * 64;
                for (int l = static_cast<int>(lane); l < 32; l += static_cast<int>(SG)) {
                    float q1 = static_cast<float>(qg[l] & 0x0Fu);
                    float q2 = static_cast<float>(qg[l] >> 4);
                    if (is_q5) {
                        if (qh[l] & u1) q1 += 16.0f;
                        if (qh[l] & u2) q2 += 16.0f;
                    }
                    out += (d1 * q1 - mn1) * static_cast<float>(xh[xoff + l]);
                    out += (d2 * q2 - mn2) * static_cast<float>(xh[xoff + 32 + l]);
                }
                if (is_q5) {
                    u1 = static_cast<std::uint8_t>(u1 << 2);
                    u2 = static_cast<std::uint8_t>(u2 << 2);
                }
            }
        }
    } else if (ty == 14) { // Q6_K
        const std::size_t nb = cols / 256;
        for (std::size_t blk = 0; blk < nb; ++blk) {
            const std::uint8_t* p = rowp + blk * 210;
            const float d0 = static_cast<float>(*reinterpret_cast<const sycl::half*>(p + 208));
            for (int n = 0; n < 256; n += 128) {
                const std::uint8_t* ql = p + (n / 128) * 64;
                const std::uint8_t* qh = p + 128 + (n / 128) * 32;
                const std::int8_t* sc = reinterpret_cast<const std::int8_t*>(p + 192) + (n / 128) * 8;
                for (int l = static_cast<int>(lane); l < 32; l += static_cast<int>(SG)) {
                    const int is = l / 16;
                    const int q1 = ((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    const std::size_t xoff = blk * 256 + static_cast<std::size_t>(n);
                    out += d0 * static_cast<float>(sc[is + 0]) * static_cast<float>(q1) * static_cast<float>(xh[xoff + l]);
                    out += d0 * static_cast<float>(sc[is + 2]) * static_cast<float>(q2) * static_cast<float>(xh[xoff + l + 32]);
                    out += d0 * static_cast<float>(sc[is + 4]) * static_cast<float>(q3) * static_cast<float>(xh[xoff + l + 64]);
                    out += d0 * static_cast<float>(sc[is + 6]) * static_cast<float>(q4) * static_cast<float>(xh[xoff + l + 96]);
                }
            }
        }
    } else if (ty == 23) { // IQ4_XS
        const std::size_t nb = cols / 256;
        for (std::size_t blk = 0; blk < nb; ++blk) {
            const std::uint8_t* p = rowp + blk * 136;
            const float d0 = static_cast<float>(*reinterpret_cast<const sycl::half*>(p));
            const std::uint16_t sh = static_cast<std::uint16_t>(p[2]) |
                                     static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[3]) << 8);
            const std::uint8_t* sl = p + 4;
            const std::uint8_t* qs = p + 8;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
                const float dl = d0 * static_cast<float>(ls - 32);
                const std::uint8_t* qg = qs + ib * 16;
                const std::size_t xoff = blk * 256 + static_cast<std::size_t>(ib) * 32;
                for (int l = static_cast<int>(lane); l < 16; l += static_cast<int>(SG)) {
                    out += dl * iq4nl_lookup(qg[l] & 0x0Fu) * static_cast<float>(xh[xoff + l]);
                    out += dl * iq4nl_lookup(qg[l] >> 4) * static_cast<float>(xh[xoff + 16 + l]);
                }
            }
        }
    }
    return out;
}

} // namespace

void kernel_moe_native_f16(const std::uint16_t* x_f16,
                           const std::uint8_t* slot_base,
                           const std::uint32_t* exp_desc,
                           float* y_f32,
                           std::size_t n_exp, std::size_t embd, std::size_t ffn,
                           std::uint32_t gate_type, std::uint32_t down_type) {
    if (n_exp == 0 || embd == 0 || ffn == 0) return;
    auto& q = get_sycl_queue();
    const sycl::half* xh = reinterpret_cast<const sycl::half*>(x_f16);

    auto row_bytes = [](std::uint32_t ty, std::size_t cols) -> std::size_t {
        switch (ty) {
            case 12: return (cols / 256) * 144;
            case 13: return (cols / 256) * 176;
            case 14: return (cols / 256) * 210;
            case 23: return (cols / 256) * 136;
            default: return 0;
        }
    };
    const std::size_t gu_row_bytes = row_bytes(gate_type, embd);
    const std::size_t dn_row_bytes = row_bytes(down_type, ffn);
    if (gu_row_bytes == 0 || dn_row_bytes == 0) return;

    const std::size_t act_bytes = n_exp * ffn * sizeof(float);
    float* act = static_cast<float*>(get_sycl_scratch(act_bytes));

    // Phase 1: gate + up + SwiGLU per (expert, row)
    {
        const std::size_t total_rows = n_exp * ffn;
        constexpr std::size_t SG = 16;
        const std::size_t num_wg = (total_rows + 7) / 8;
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg * SG * 8), sycl::range<1>(SG * 8)),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t row = item.get_group(0) * 8 + sg.get_group_id()[0];
            if (row >= total_rows) return;
            const std::size_t ei = row / ffn;
            const std::size_t r = row % ffn;
            const std::uint32_t* d = exp_desc + ei * 8;
            const std::uint64_t pg = static_cast<std::uint64_t>(d[0]) | (static_cast<std::uint64_t>(d[1]) << 32);
            const std::uint64_t pu = static_cast<std::uint64_t>(d[2]) | (static_cast<std::uint64_t>(d[3]) << 32);
            const std::uint8_t* wg = slot_base + pg + r * gu_row_bytes;
            const std::uint8_t* wu = slot_base + pu + r * gu_row_bytes;
            float acc_g = row_dot_quant_dev(wg, gate_type, embd, xh, lane, SG);
            float acc_u = row_dot_quant_dev(wu, gate_type, embd, xh, lane, SG);
            acc_g = sycl::reduce_over_group(sg, acc_g, sycl::plus<float>());
            acc_u = sycl::reduce_over_group(sg, acc_u, sycl::plus<float>());
            if (lane == 0) {
                const float sig = 1.0f / (1.0f + sycl::exp(-acc_g));
                act[ei * ffn + r] = acc_g * sig * acc_u;
            }
        });
    }

    // Phase 2: down projection per expert, weighted sum into y[embd]
    {
        constexpr std::size_t SG = 16;
        const std::size_t num_wg = (embd + 7) / 8;
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg * SG * 8), sycl::range<1>(SG * 8)),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t r = item.get_group(0) * 8 + sg.get_group_id()[0];
            if (r >= embd) return;
            float acc = 0.0f;
            for (std::size_t ei = 0; ei < n_exp; ++ei) {
                const std::uint32_t* d = exp_desc + ei * 8;
                const std::uint64_t pd = static_cast<std::uint64_t>(d[4]) | (static_cast<std::uint64_t>(d[5]) << 32);
                const float w = sycl::bit_cast<float>(d[7]);
                const std::uint8_t* wd = slot_base + pd + r * dn_row_bytes;
                const float* act_e = act + ei * ffn;
                // Reuse row_dot_quant_dev by converting? act_e is float; use a small float-activation
                // overload here to avoid extra casts. Implement inline for Q4_K/Q5_K/Q6_K on float act.
                float part = 0.0f;
                if (down_type == 12 || down_type == 13) {
                    const bool is_q5 = (down_type == 13);
                    const std::size_t nb = ffn / 256;
                    const std::size_t bsz = is_q5 ? 176 : 144;
                    for (std::size_t blk = 0; blk < nb; ++blk) {
                        const std::uint8_t* p = wd + blk * bsz;
                        const float d0 = static_cast<float>(*reinterpret_cast<const sycl::half*>(p));
                        const float dm = static_cast<float>(*reinterpret_cast<const sycl::half*>(p + 2));
                        const std::uint8_t* sc = p + 4;
                        const std::uint8_t* qh = is_q5 ? (p + 16) : nullptr;
                        const std::uint8_t* qlb = p + (is_q5 ? 48 : 16);
                        std::uint8_t u1 = 1, u2 = 2;
                        for (int jj = 0; jj < 4; ++jj) {
                            std::uint8_t s1, m1, s2, m2;
                            k_scale_min_dev(jj * 2 + 0, sc, s1, m1);
                            k_scale_min_dev(jj * 2 + 1, sc, s2, m2);
                            const float d1 = d0 * static_cast<float>(s1);
                            const float mn1 = dm * static_cast<float>(m1);
                            const float d2 = d0 * static_cast<float>(s2);
                            const float mn2 = dm * static_cast<float>(m2);
                            const std::uint8_t* qg = qlb + jj * 32;
                            const std::size_t xoff = blk * 256 + static_cast<std::size_t>(jj) * 64;
                            for (int l = static_cast<int>(lane); l < 32; l += static_cast<int>(SG)) {
                                float q1 = static_cast<float>(qg[l] & 0x0Fu);
                                float q2 = static_cast<float>(qg[l] >> 4);
                                if (is_q5) {
                                    if (qh[l] & u1) q1 += 16.0f;
                                    if (qh[l] & u2) q2 += 16.0f;
                                }
                                part += (d1 * q1 - mn1) * act_e[xoff + l];
                                part += (d2 * q2 - mn2) * act_e[xoff + 32 + l];
                            }
                            if (is_q5) {
                                u1 = static_cast<std::uint8_t>(u1 << 2);
                                u2 = static_cast<std::uint8_t>(u2 << 2);
                            }
                        }
                    }
                } else if (down_type == 14) {
                    const std::size_t nb = ffn / 256;
                    for (std::size_t blk = 0; blk < nb; ++blk) {
                        const std::uint8_t* p = wd + blk * 210;
                        const float d0 = static_cast<float>(*reinterpret_cast<const sycl::half*>(p + 208));
                        for (int n = 0; n < 256; n += 128) {
                            const std::uint8_t* ql = p + (n / 128) * 64;
                            const std::uint8_t* qh = p + 128 + (n / 128) * 32;
                            const std::int8_t* sc = reinterpret_cast<const std::int8_t*>(p + 192) + (n / 128) * 8;
                            for (int l = static_cast<int>(lane); l < 32; l += static_cast<int>(SG)) {
                                const int is = l / 16;
                                const int q1 = ((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                                const int q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                                const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                                const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                                const std::size_t xoff = blk * 256 + static_cast<std::size_t>(n);
                                part += d0 * static_cast<float>(sc[is + 0]) * static_cast<float>(q1) * act_e[xoff + l];
                                part += d0 * static_cast<float>(sc[is + 2]) * static_cast<float>(q2) * act_e[xoff + l + 32];
                                part += d0 * static_cast<float>(sc[is + 4]) * static_cast<float>(q3) * act_e[xoff + l + 64];
                                part += d0 * static_cast<float>(sc[is + 6]) * static_cast<float>(q4) * act_e[xoff + l + 96];
                            }
                        }
                    }
                }
                part = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                if (lane == 0) acc += w * part;
            }
            if (lane == 0) y_f32[r] = acc;
        });
    }
}

void kernel_gdn_state_update_f32(float* state, const float* q, const float* k, const float* v,
                                 const float* gate, const float* beta, float* out_rows,
                                 std::size_t n_v, std::size_t n_k, std::size_t S,
                                 bool reset_state) {
    if (n_v == 0 || S == 0) return;
    auto& qq = get_sycl_queue();
    constexpr std::size_t SG = 16;
    constexpr std::size_t ROWS_PER_WG = 8;
    const std::size_t total_rows = n_v * S;
    const std::size_t num_wg = ceil_div(total_rows, ROWS_PER_WG);
    const float q_scale = 1.0f / sycl::sqrt(static_cast<float>(S));
    const std::size_t nk = n_k;
    const bool reset = reset_state;
    qq.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg * SG * ROWS_PER_WG),
                                      sycl::range<1>(SG * ROWS_PER_WG)),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t row = item.get_group(0) * ROWS_PER_WG + sg.get_group_id()[0];
        if (row >= total_rows) return;
        const std::size_t h = row / S;
        const std::size_t j = row % S;
        const std::size_t kh = h % nk;
        const float g = reset ? 0.0f : sycl::exp(gate[h]);
        const float b = beta[h];
        const float* qh = q + kh * S;
        const float* khp = k + kh * S;
        float* rowp = state + (h * S + j) * S;

        float acc_k = 0.0f;
        for (std::size_t i = lane; i < S; i += SG) {
            const float r = reset ? 0.0f : rowp[i] * g;
            rowp[i] = r;
            acc_k += r * khp[i];
        }
        acc_k = sycl::reduce_over_group(sg, acc_k, sycl::plus<float>());
        const float delta = (v[h * S + j] - acc_k) * b;

        float acc_q = 0.0f;
        for (std::size_t i = lane; i < S; i += SG) {
            const float r = rowp[i] + khp[i] * delta;
            rowp[i] = r;
            acc_q += r * qh[i];
        }
        acc_q = sycl::reduce_over_group(sg, acc_q, sycl::plus<float>());
        if (lane == 0) {
            out_rows[row] = acc_q * q_scale;
        }
    });
}

void kernel_gdn_norm_gate_f16(const float* oh, const float* z, const float* norm,
                              std::uint16_t* out_f16, std::size_t n_v, std::size_t S,
                              float eps) {
    if (n_v == 0 || S == 0) return;
    auto& q = get_sycl_queue();
    auto* dst = reinterpret_cast<sycl::half*>(out_f16);
    const std::size_t wg = 128;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_v * wg), sycl::range<1>(wg)),
                   [=](sycl::nd_item<1> item) {
        const std::size_t h = item.get_group(0);
        const std::size_t tid = item.get_local_id(0);
        const float* ohp = oh + h * S;
        const float* zp = z + h * S;
        float* dummy = nullptr;
        (void)dummy;
        float ss = 0.0f;
        for (std::size_t i = tid; i < S; i += wg) ss += ohp[i] * ohp[i];
        ss = sycl::reduce_over_group(item.get_group(), ss, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(ss / static_cast<float>(S) + eps);
        sycl::half* outp = dst + h * S;
        for (std::size_t i = tid; i < S; i += wg) {
            const float gate = 1.0f / (1.0f + sycl::exp(-zp[i]));
            outp[i] = static_cast<sycl::half>(ohp[i] * inv * norm[i] * gate);
        }
    });
}

void kernel_hc_down_post_f32(const float* down_out, std::uint16_t* lo_f16, float* inject,
                             int hc, int hc_lr, bool has_inject) {
    auto& q = get_sycl_queue();
    const int n_total = hc_lr + (has_inject ? hc : 0);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    auto* lo = reinterpret_cast<sycl::half*>(lo_f16);
    q.parallel_for(sycl::range<1>(static_cast<std::size_t>(n_total)), [=](sycl::id<1> idx) {
        const int r = static_cast<int>(idx[0]);
        const float v = down_out[r] * inv_hc;
        if (r < hc_lr) {
            const float sig = 1.0f / (1.0f + sycl::exp(-v));
            lo[r] = static_cast<sycl::half>(v * sig);
        } else if (has_inject) {
            inject[r - hc_lr] = 2.0f / (1.0f + sycl::exp(-v));
        }
    });
}

void kernel_hc_mix_final_f32(const float* xn, const float* gate, float* mixed, int hc, int embd) {
    auto& q = get_sycl_queue();
    const float inv_hc = 1.0f / static_cast<float>(hc);
    q.parallel_for(sycl::range<1>(static_cast<std::size_t>(embd)), [=](sycl::id<1> idx) {
        const int i = static_cast<int>(idx[0]);
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) {
            const float g = gate[static_cast<std::size_t>(s) * embd + i];
            const float sig = 1.0f / (1.0f + sycl::exp(-g));
            acc += xn[static_cast<std::size_t>(s) * embd + i] * sig;
        }
        mixed[i] = acc * inv_hc;
    });
}

void kernel_hc_mix_final_f32_f16(const float* xn, const float* gate, float* mixed,
                                 std::uint16_t* mixed_f16, int hc, int embd) {
    auto& q = get_sycl_queue();
    const float inv_hc = 1.0f / static_cast<float>(hc);
    auto* out16 = reinterpret_cast<sycl::half*>(mixed_f16);
    q.parallel_for(sycl::range<1>(static_cast<std::size_t>(embd)), [=](sycl::id<1> idx) {
        const int i = static_cast<int>(idx[0]);
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) {
            const float g = gate[static_cast<std::size_t>(s) * embd + i];
            const float sig = 1.0f / (1.0f + sycl::exp(-g));
            acc += xn[static_cast<std::size_t>(s) * embd + i] * sig;
        }
        const float v = acc * inv_hc;
        if (mixed) mixed[i] = v;
        out16[i] = static_cast<sycl::half>(v);
    });
}

void kernel_hc_broadcast_f32(const float* emb, float* res_hc, int hc, int embd) {
    if (hc <= 0 || embd <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t total = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
    const std::size_t e = static_cast<std::size_t>(embd);
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const std::size_t i = idx[0];
        res_hc[i] = emb[i % e];
    });
}

void kernel_hc_combine_f32(float* res_hc, const float* block_out, const float* inject,
                           int hc, int embd) {
    if (hc <= 0 || embd <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t total = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
    const std::size_t e = static_cast<std::size_t>(embd);
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const std::size_t idx0 = idx[0];
        const std::size_t s = idx0 / e;
        const std::size_t i = idx0 % e;
        res_hc[idx0] += block_out[i] * inject[s];
    });
}

void kernel_hc_xn_f32_f16(const float* res_hc, const float* w_norm,
                          float* xn_f32, std::uint16_t* xn_f16,
                          int hc, int embd, float eps) {
    auto& q = get_sycl_queue();
    auto* xn16 = reinterpret_cast<sycl::half*>(xn_f16);
    // One work-group per stream, 256 threads.
    constexpr std::size_t WG = 256;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(hc) * WG),
                                     sycl::range<1>(WG)),
                   [=](sycl::nd_item<1> item) {
        const int s = static_cast<int>(item.get_group(0));
        const std::size_t tid = item.get_local_id(0);
        const float* xs = res_hc + static_cast<std::size_t>(s) * embd;
        const float* ws = w_norm + static_cast<std::size_t>(s) * embd;
        float* yf = xn_f32 + static_cast<std::size_t>(s) * embd;
        float ss = 0.0f;
        for (int i = static_cast<int>(tid); i < embd; i += static_cast<int>(WG)) {
            ss += xs[i] * xs[i];
        }
        ss = sycl::reduce_over_group(item.get_group(), ss, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(ss / static_cast<float>(embd) + eps);
        for (int i = static_cast<int>(tid); i < embd; i += static_cast<int>(WG)) {
            const float v = xs[i] * inv * ws[i];
            yf[i] = v;
            xn16[static_cast<std::size_t>(s) * embd + i] = static_cast<sycl::half>(v);
        }
    });
}

void kernel_gdn_prep_f32(const float* qkvz, const float* ba, const float* conv_w,
                         float* hist, const float* dt, const float* a,
                         float* qn, float* kn, float* v_conv, float* beta, float* gate,
                         int qkv_dim, int z_dim, int conv_channels, int n_k, int n_v,
                         int S, int d_conv, float eps, bool reset_hist) {
    (void)z_dim;
    auto& q = get_sycl_queue();
    const int hist_rows = d_conv - 1;
    const int key_dim = n_k * S;
    // One work-group of S threads per output head (q, k, v); each thread handles one channel.
    // Fuses: depthwise conv1d + SiLU + L2 norm (for q/k) + in-place conv-history shift.
    const int total_heads = 2 * n_k + n_v;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(total_heads * S)),
                                     sycl::range<1>(static_cast<std::size_t>(S))),
                   [=](sycl::nd_item<1> item) {
        const int hh = static_cast<int>(item.get_group(0));
        const int c = static_cast<int>(item.get_local_id(0));
        const bool is_q = (hh < n_k);
        const bool is_k = (!is_q && hh < 2 * n_k);
        const int head = is_q ? hh : (is_k ? (hh - n_k) : (hh - 2 * n_k));
        const int ch = is_q ? (head * S + c)
                            : (is_k ? (key_dim + head * S + c) : (2 * key_dim + head * S + c));
        const float* wc = conv_w + static_cast<std::size_t>(ch) * d_conv;
        float acc = 0.0f;
        if (!reset_hist) {
            for (int k = 0; k < hist_rows; ++k) {
                acc += wc[k] * hist[static_cast<std::size_t>(k) * conv_channels + ch];
            }
        }
        acc += wc[hist_rows] * qkvz[ch];
        // Shift conv history for this channel (thread owns channel ch exclusively).
        for (int k = 0; k < hist_rows - 1; ++k) {
            hist[static_cast<std::size_t>(k) * conv_channels + ch] =
                reset_hist ? 0.0f : hist[static_cast<std::size_t>(k + 1) * conv_channels + ch];
        }
        if (hist_rows > 0) {
            hist[static_cast<std::size_t>(hist_rows - 1) * conv_channels + ch] = qkvz[ch];
        }
        const float silu = acc / (1.0f + sycl::exp(-acc));
        float* out_head = is_q ? (qn + head * S)
                               : (is_k ? (kn + head * S) : (v_conv + head * S));
        if (is_q || is_k) {
            // L2 norm across the S elements of this head.
            float ssq = silu * silu;
            ssq = sycl::reduce_over_group(item.get_group(), ssq, sycl::plus<float>());
            out_head[c] = silu / sycl::sqrt(ssq + eps);
        } else {
            out_head[c] = silu;
        }
        // beta/gate computed once by group 0 (n_v elements).
        if (hh == 0 && c < n_v) {
            const float b = ba[c];
            beta[c] = 1.0f / (1.0f + sycl::exp(-b));
            const float al = ba[n_v + c] + dt[c];
            float sp;
            if (al > 20.0f) sp = al;
            else if (al < -20.0f) sp = sycl::exp(al);
            else sp = sycl::log(1.0f + sycl::exp(al));
            gate[c] = sp * a[c];
        }
    });
    (void)qkv_dim;
}

void kernel_qsa_attention_step_f32(float* kcache, float* vcache, std::size_t max_tok,
                                   const float* q_norm, const float* k_new, const float* v_new,
                                   const float* gate_q, const std::uint8_t* keep_mask,
                                   float* out_gated, std::size_t pos,
                                   std::size_t n_heads, std::size_t n_kv, std::size_t hd,
                                   std::uint16_t* out_gated_f16) {
    (void)max_tok;
    if (n_heads == 0 || n_kv == 0 || hd == 0) return;
    auto& q = get_sycl_queue();
    const std::size_t kv_dim = n_kv * hd;
    // Append k_new/v_new into the device cache for row `pos`.
    q.memcpy(kcache + pos * kv_dim, k_new, kv_dim * sizeof(float));
    q.memcpy(vcache + pos * kv_dim, v_new, kv_dim * sizeof(float));
    const std::size_t total_tok = pos + 1;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(hd));
    const std::size_t gqa = n_heads / n_kv;
    constexpr std::size_t SG = 16;
    constexpr std::size_t HEADS_PER_WG = 8;
    const std::size_t num_wg = ceil_div(n_heads, HEADS_PER_WG);
    float* scores_scratch = static_cast<float*>(get_sycl_scratch(
        static_cast<std::size_t>(n_heads) * total_tok * sizeof(float)));
    // Phase A: compute QK scores per token (parallel over heads x tokens).
    q.parallel_for(sycl::nd_range<1>(ceil_div(n_heads * total_tok, 256) * 256, 256),
                   [=](sycl::nd_item<1> item) {
        const std::size_t idx = item.get_global_id(0);
        if (idx >= n_heads * total_tok) return;
        const std::size_t h = idx / total_tok;
        const std::size_t t = idx % total_tok;
        if (keep_mask && !keep_mask[t]) {
            scores_scratch[h * total_tok + t] = -1e30f;
            return;
        }
        const std::size_t kv_h = h / gqa;
        const float* qh = q_norm + h * hd;
        const float* kt = kcache + t * kv_dim + kv_h * hd;
        float dot = 0.0f;
        for (std::size_t d = 0; d < hd; ++d) dot += qh[d] * kt[d];
        scores_scratch[h * total_tok + t] = dot * scale;
    });
    // Phase B: softmax + weighted V sum + gate, one subgroup per (head, hd-slice).
    q.parallel_for(sycl::nd_range<1>(std::size_t(num_wg) * HEADS_PER_WG * SG,
                                     HEADS_PER_WG * SG),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t h = item.get_group(0) * HEADS_PER_WG + sg.get_group_id()[0];
        if (h >= n_heads) return;
        const std::size_t kv_h = h / gqa;
        float* sc = scores_scratch + h * total_tok;
        float mx = -1e30f;
        for (std::size_t t = lane; t < total_tok; t += SG) mx = sycl::fmax(mx, sc[t]);
        mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
        float sum = 0.0f;
        for (std::size_t t = lane; t < total_tok; t += SG) {
            const float e = sycl::exp(sc[t] - mx);
            sum += e;
        }
        sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
        const float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
        // Normalize scores in-place into probabilities (per subgroup's head).
        for (std::size_t t = lane; t < total_tok; t += SG) {
            sc[t] = (keep_mask && !keep_mask[t]) ? 0.0f : (sycl::exp(sc[t] - mx) * inv);
        }
        sycl::group_barrier(sg);
        float* oh = out_gated ? (out_gated + h * hd) : nullptr;
        sycl::half* oh16 = out_gated_f16 ? (reinterpret_cast<sycl::half*>(out_gated_f16) + h * hd) : nullptr;
        // Each lane handles a slice of hd dims: lane, lane+16, ...
        for (std::size_t d = lane; d < hd; d += SG) {
            float acc = 0.0f;
            for (std::size_t t = 0; t < total_tok; ++t) {
                const float p = sc[t];
                if (p == 0.0f) continue;
                acc += p * vcache[t * kv_dim + kv_h * hd + d];
            }
            const float g = gate_q[h * hd + d];
            const float sig = 1.0f / (1.0f + sycl::exp(-g));
            const float val = acc * sig;
            if (oh) oh[d] = val;
            if (oh16) oh16[d] = static_cast<sycl::half>(val);
        }
    });
}

namespace {

// BMG-Q4 (excess-8 INT4, group-32, fp16 scale) row dot with fp16 activation shared across
// multiple rows by a subgroup: lane handles groups g = lane, lane+SG, ...
inline float bmgq4_row_dot_dev(const std::uint32_t* row_packed, const sycl::half* row_scales,
                               const sycl::half* xh, std::size_t cols, std::size_t lane,
                               std::size_t SG) {
    const std::size_t ng = cols / 32;
    float sum = 0.0f;
    for (std::size_t g = lane; g < ng; g += SG) {
        const float sc = static_cast<float>(row_scales[g]);
        const auto pw = *reinterpret_cast<const sycl::uint4*>(row_packed + g * 4);
        const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(xh + g * 32);
        const std::uint32_t words[4] = {pw.x(), pw.y(), pw.z(), pw.w()};
        float gdot = 0.0f;
        float xsum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const std::uint32_t p = words[w];
            const auto x0 = xv[w * 2];
            const auto x1 = xv[w * 2 + 1];
            const float xf0 = static_cast<float>(x0[0]);
            const float xf1 = static_cast<float>(x0[1]);
            const float xf2 = static_cast<float>(x0[2]);
            const float xf3 = static_cast<float>(x0[3]);
            const float xf4 = static_cast<float>(x1[0]);
            const float xf5 = static_cast<float>(x1[1]);
            const float xf6 = static_cast<float>(x1[2]);
            const float xf7 = static_cast<float>(x1[3]);
            xsum += xf0 + xf1 + xf2 + xf3 + xf4 + xf5 + xf6 + xf7;
            gdot += static_cast<float>((p >> 0) & 0xFu) * xf0 +
                    static_cast<float>((p >> 4) & 0xFu) * xf1 +
                    static_cast<float>((p >> 8) & 0xFu) * xf2 +
                    static_cast<float>((p >> 12) & 0xFu) * xf3 +
                    static_cast<float>((p >> 16) & 0xFu) * xf4 +
                    static_cast<float>((p >> 20) & 0xFu) * xf5 +
                    static_cast<float>((p >> 24) & 0xFu) * xf6 +
                    static_cast<float>((p >> 28) & 0xFu) * xf7;
        }
        sum += (gdot - 8.0f * xsum) * sc;
    }
    return sum;
}

} // namespace

void kernel_moe_bmg_q4_f16(const std::uint16_t* x_f16,
                           const std::uint8_t* slot_base,
                           const std::uint32_t* desc,
                           float* y_f32,
                           std::size_t n_exp, std::size_t embd, std::size_t ffn) {
    if (n_exp == 0 || embd == 0 || ffn == 0) return;
    auto& q = get_sycl_queue();
    const sycl::half* xh = reinterpret_cast<const sycl::half*>(x_f16);
    const std::size_t ng_e = embd / 32; // groups per gate/up row
    const std::size_t ng_f = ffn / 32;  // groups per down row
    float* act = static_cast<float*>(get_sycl_scratch(n_exp * ffn * sizeof(float)));

    // Phase 1: gate + up + SwiGLU per (expert, row)
    {
        const std::size_t total_rows = n_exp * ffn;
        constexpr std::size_t SG = 16;
        const std::size_t num_wg = ceil_div(total_rows, 8);
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg * SG * 8), sycl::range<1>(SG * 8)),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t row = item.get_group(0) * 8 + sg.get_group_id()[0];
            if (row >= total_rows) return;
            const std::size_t ei = row / ffn;
            const std::size_t r = row % ffn;
            const std::uint32_t* d = desc + ei * 16;
            const std::uint64_t pg = static_cast<std::uint64_t>(d[0]) | (static_cast<std::uint64_t>(d[1]) << 32);
            const std::uint64_t psg = static_cast<std::uint64_t>(d[2]) | (static_cast<std::uint64_t>(d[3]) << 32);
            const std::uint64_t pu = static_cast<std::uint64_t>(d[4]) | (static_cast<std::uint64_t>(d[5]) << 32);
            const std::uint64_t psu = static_cast<std::uint64_t>(d[6]) | (static_cast<std::uint64_t>(d[7]) << 32);
            const auto* gpack = reinterpret_cast<const std::uint32_t*>(slot_base + pg) + r * ng_e * 4;
            const auto* gsc = reinterpret_cast<const sycl::half*>(slot_base + psg) + r * ng_e;
            const auto* upack = reinterpret_cast<const std::uint32_t*>(slot_base + pu) + r * ng_e * 4;
            const auto* usc = reinterpret_cast<const sycl::half*>(slot_base + psu) + r * ng_e;
            float g = bmgq4_row_dot_dev(gpack, gsc, xh, embd, lane, SG);
            float u = bmgq4_row_dot_dev(upack, usc, xh, embd, lane, SG);
            g = sycl::reduce_over_group(sg, g, sycl::plus<float>());
            u = sycl::reduce_over_group(sg, u, sycl::plus<float>());
            if (lane == 0) {
                act[ei * ffn + r] = (g / (1.0f + sycl::exp(-g))) * u;
            }
        });
    }

    // Phase 2: down projection per (expert, row) and accumulate weighted sum into y[embd].
    // Use atomic-free approach: one subgroup per output row r, loop over experts.
    {
        constexpr std::size_t SG = 16;
        const std::size_t num_wg = ceil_div(embd, 8);
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg * SG * 8), sycl::range<1>(SG * 8)),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t r = item.get_group(0) * 8 + sg.get_group_id()[0];
            if (r >= embd) return;
            float acc = 0.0f;
            for (std::size_t ei = 0; ei < n_exp; ++ei) {
                const std::uint32_t* d = desc + ei * 16;
                const std::uint64_t pd = static_cast<std::uint64_t>(d[8]) | (static_cast<std::uint64_t>(d[9]) << 32);
                const std::uint64_t psd = static_cast<std::uint64_t>(d[10]) | (static_cast<std::uint64_t>(d[11]) << 32);
                const float w = sycl::bit_cast<float>(d[13]);
                const auto* dpack = reinterpret_cast<const std::uint32_t*>(slot_base + pd) + r * ng_f * 4;
                const auto* dsc = reinterpret_cast<const sycl::half*>(slot_base + psd) + r * ng_f;
                const float* act_e = act + ei * ffn;
                float part = 0.0f;
                for (std::size_t g = lane; g < ng_f; g += SG) {
                    const float sc = static_cast<float>(dsc[g]);
                    const auto pw = *reinterpret_cast<const sycl::uint4*>(dpack + g * 4);
                    const std::uint32_t words[4] = {pw.x(), pw.y(), pw.z(), pw.w()};
                    float gdot = 0.0f;
                    float xsum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const std::uint32_t p = words[w];
                        const float* ab = act_e + g * 32 + w * 8;
                        const float a0 = ab[0], a1 = ab[1], a2 = ab[2], a3 = ab[3];
                        const float a4 = ab[4], a5 = ab[5], a6 = ab[6], a7 = ab[7];
                        xsum += a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
                        gdot += static_cast<float>((p >> 0) & 0xFu) * a0 +
                                static_cast<float>((p >> 4) & 0xFu) * a1 +
                                static_cast<float>((p >> 8) & 0xFu) * a2 +
                                static_cast<float>((p >> 12) & 0xFu) * a3 +
                                static_cast<float>((p >> 16) & 0xFu) * a4 +
                                static_cast<float>((p >> 20) & 0xFu) * a5 +
                                static_cast<float>((p >> 24) & 0xFu) * a6 +
                                static_cast<float>((p >> 28) & 0xFu) * a7;
                    }
                    part += (gdot - 8.0f * xsum) * sc;
                }
                part = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                if (lane == 0) acc += w * part;
            }
            if (lane == 0) y_f32[r] = acc;
        });
    }
}

void kernel_moe_shexp_swiglu_f16(const float* gate, const float* up,
                                 std::uint16_t* act_f16, std::size_t n_ff) {
    if (n_ff == 0) return;
    auto& q = get_sycl_queue();
    auto* out = reinterpret_cast<sycl::half*>(act_f16);
    q.parallel_for(sycl::range<1>(n_ff), [=](sycl::id<1> idx) {
        const std::size_t i = idx[0];
        const float g = gate[i];
        const float s = g / (1.0f + sycl::exp(-g));
        out[i] = static_cast<sycl::half>(s * up[i]);
    });
}

void kernel_moe_shexp_combine_f32(const float* down, float share, float* out, std::size_t embd) {
    if (embd == 0) return;
    auto& q = get_sycl_queue();
    q.parallel_for(sycl::range<1>(embd), [=](sycl::id<1> idx) {
        out[idx[0]] = down[idx[0]] * share;
    });
}

void kernel_add_inplace_f32(float* out, const float* a, std::size_t n) {
    if (n == 0) return;
    auto& q = get_sycl_queue();
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
        out[idx[0]] += a[idx[0]];
    });
}

void kernel_moe_combine_f32(const float* routed, const float* shexp_down, float share,
                            float* out, std::size_t embd) {
    if (embd == 0) return;
    auto& q = get_sycl_queue();
    q.parallel_for(sycl::range<1>(embd), [=](sycl::id<1> idx) {
        const std::size_t i = idx[0];
        out[i] = routed[i] + share * shexp_down[i];
    });
}

void kernel_moe_combine_share_f32(const float* routed, const float* shexp_down,
                                  const float* x, const float* gate_vec,
                                  float* out, std::size_t embd) {
    if (embd == 0) return;
    auto& q = get_sycl_queue();
    constexpr std::size_t WG = 256;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(WG), sycl::range<1>(WG)),
                   [=](sycl::nd_item<1> item) {
        const std::size_t tid = item.get_local_id(0);
        float d = 0.0f;
        if (gate_vec && x) {
            for (std::size_t k = tid; k < embd; k += WG) d += x[k] * gate_vec[k];
            d = sycl::reduce_over_group(item.get_group(), d, sycl::plus<float>());
        }
        const float share = (gate_vec && x) ? (1.0f / (1.0f + sycl::exp(-d))) : 1.0f;
        for (std::size_t i = tid; i < embd; i += WG) {
            out[i] = (routed ? routed[i] : 0.0f) + share * shexp_down[i];
        }
    });
}

} // namespace battlemage
