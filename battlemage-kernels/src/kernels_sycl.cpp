#include "kernels.h"

#include <battlemage/sycl_context.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

namespace battlemage {
inline const char* bm_getenv_cstr(const char* name) {
#ifdef _WIN32
    thread_local std::string bufs[8];
    thread_local unsigned next_slot = 0;
    char* p = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&p, &len, name) == 0 && p != nullptr) {
        std::string& s = bufs[next_slot++ & 7u];
        s.assign(p);
        std::free(p);
        return s.c_str();
    }
    return nullptr;
#else
    return std::getenv(name);
#endif
}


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

namespace {
template <int M_FIXED>
void launch_linear_q4_low_m_f16_f32(sycl::queue& q,
                                    const sycl::half* xh,
                                    const std::uint32_t* w_packed,
                                    const sycl::half* scales_h,
                                    const float* bias,
                                    float* y,
                                    std::size_t in_features,
                                    std::size_t out_features) {
    constexpr std::size_t SG_SIZE = 16;
    const std::size_t num_groups = in_features / 32;
    const std::size_t pairs_per_wg = (out_features >= 2048) ? 8u : 4u;
    const std::size_t local_size = SG_SIZE * pairs_per_wg;
    const std::size_t num_pairs = out_features / 2;
    const std::size_t num_wg = ceil_div(num_pairs, pairs_per_wg);
    sycl::nd_range<1> range(sycl::range<1>(num_wg * local_size), sycl::range<1>(local_size));
    q.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t sg_id = sg.get_group_id()[0];
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t row0 = (item.get_group(0) * pairs_per_wg + sg_id) * 2;
        if (row0 >= out_features) return;
        const std::uint32_t* p0 = w_packed + row0 * num_groups * 4;
        const sycl::half* s0 = scales_h + row0 * num_groups;
        const std::uint32_t* p1 = p0 + num_groups * 4;
        const sycl::half* s1 = s0 + num_groups;
        float sum0[M_FIXED], sum1[M_FIXED];
        #pragma unroll
        for (int r = 0; r < M_FIXED; ++r) { sum0[r] = 0.0f; sum1[r] = 0.0f; }
        for (std::size_t g = lane; g < num_groups; g += SG_SIZE) {
            const float sc0 = static_cast<float>(s0[g]);
            const float sc1 = static_cast<float>(s1[g]);
            const auto pw0 = *reinterpret_cast<const sycl::uint4*>(p0 + g * 4);
            const auto pw1 = *reinterpret_cast<const sycl::uint4*>(p1 + g * 4);
            const std::uint32_t w0[4] = {pw0.x(), pw0.y(), pw0.z(), pw0.w()};
            const std::uint32_t w1[4] = {pw1.x(), pw1.y(), pw1.z(), pw1.w()};
            float gd0[M_FIXED], gd1[M_FIXED], xs[M_FIXED];
            #pragma unroll
            for (int r = 0; r < M_FIXED; ++r) { gd0[r] = 0.0f; gd1[r] = 0.0f; xs[r] = 0.0f; }
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const std::uint32_t q0 = w0[w];
                const std::uint32_t q1 = w1[w];
                const float f0_0 = static_cast<float>((q0 >> 0) & 0xFu);
                const float f0_1 = static_cast<float>((q0 >> 4) & 0xFu);
                const float f0_2 = static_cast<float>((q0 >> 8) & 0xFu);
                const float f0_3 = static_cast<float>((q0 >> 12) & 0xFu);
                const float f0_4 = static_cast<float>((q0 >> 16) & 0xFu);
                const float f0_5 = static_cast<float>((q0 >> 20) & 0xFu);
                const float f0_6 = static_cast<float>((q0 >> 24) & 0xFu);
                const float f0_7 = static_cast<float>((q0 >> 28) & 0xFu);
                const float f1_0 = static_cast<float>((q1 >> 0) & 0xFu);
                const float f1_1 = static_cast<float>((q1 >> 4) & 0xFu);
                const float f1_2 = static_cast<float>((q1 >> 8) & 0xFu);
                const float f1_3 = static_cast<float>((q1 >> 12) & 0xFu);
                const float f1_4 = static_cast<float>((q1 >> 16) & 0xFu);
                const float f1_5 = static_cast<float>((q1 >> 20) & 0xFu);
                const float f1_6 = static_cast<float>((q1 >> 24) & 0xFu);
                const float f1_7 = static_cast<float>((q1 >> 28) & 0xFu);
                #pragma unroll
                for (int r = 0; r < M_FIXED; ++r) {
                    const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(
                        xh + static_cast<std::size_t>(r) * in_features + g * 32);
                    const auto x0 = xv[w * 2];
                    const auto x1 = xv[w * 2 + 1];
                    const float xf0 = static_cast<float>(x0[0]), xf1 = static_cast<float>(x0[1]);
                    const float xf2 = static_cast<float>(x0[2]), xf3 = static_cast<float>(x0[3]);
                    const float xf4 = static_cast<float>(x1[0]), xf5 = static_cast<float>(x1[1]);
                    const float xf6 = static_cast<float>(x1[2]), xf7 = static_cast<float>(x1[3]);
                    xs[r] += xf0 + xf1 + xf2 + xf3 + xf4 + xf5 + xf6 + xf7;
                    gd0[r] += f0_0 * xf0 + f0_1 * xf1 + f0_2 * xf2 + f0_3 * xf3 +
                              f0_4 * xf4 + f0_5 * xf5 + f0_6 * xf6 + f0_7 * xf7;
                    gd1[r] += f1_0 * xf0 + f1_1 * xf1 + f1_2 * xf2 + f1_3 * xf3 +
                              f1_4 * xf4 + f1_5 * xf5 + f1_6 * xf6 + f1_7 * xf7;
                }
            }
            #pragma unroll
            for (int r = 0; r < M_FIXED; ++r) {
                const float z = 8.0f * xs[r];
                sum0[r] += (gd0[r] - z) * sc0;
                sum1[r] += (gd1[r] - z) * sc1;
            }
        }
        const float b0 = bias ? bias[row0] : 0.0f;
        const float b1 = bias ? bias[row0 + 1] : 0.0f;
        #pragma unroll
        for (int r = 0; r < M_FIXED; ++r) {
            const float r0 = sycl::reduce_over_group(sg, sum0[r], sycl::plus<float>());
            const float r1 = sycl::reduce_over_group(sg, sum1[r], sycl::plus<float>());
            if (lane == 0) {
                float* yr = y + static_cast<std::size_t>(r) * out_features + row0;
                yr[0] = r0 + b0;
                yr[1] = r1 + b1;
            }
        }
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
        if (out_features >= 256 && (out_features % 2 == 0)) {
            const std::size_t pairs_per_wg = (out_features >= 2048) ? 8u : 4u;
            const std::size_t local_size = SG_SIZE * pairs_per_wg;
            const std::size_t num_pairs = out_features / 2;
            const std::size_t num_wg = ceil_div(num_pairs, pairs_per_wg);
            sycl::nd_range<1> range(sycl::range<1>(num_wg * local_size), sycl::range<1>(local_size));

            q.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_id()[0];
                const std::size_t lane = sg.get_local_id()[0];
                const std::size_t row0 = (item.get_group(0) * pairs_per_wg + sg_id) * 2;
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

    if (m >= 2 && m <= 8 && (out_features % 2) == 0 && out_features >= 64) {
        switch (m) {
            case 2: launch_linear_q4_low_m_f16_f32<2>(q, xh, w_packed, scales_h, bias, y, in_features, out_features); return;
            case 3: launch_linear_q4_low_m_f16_f32<3>(q, xh, w_packed, scales_h, bias, y, in_features, out_features); return;
            case 4: launch_linear_q4_low_m_f16_f32<4>(q, xh, w_packed, scales_h, bias, y, in_features, out_features); return;
            case 5: launch_linear_q4_low_m_f16_f32<5>(q, xh, w_packed, scales_h, bias, y, in_features, out_features); return;
            case 6: launch_linear_q4_low_m_f16_f32<6>(q, xh, w_packed, scales_h, bias, y, in_features, out_features); return;
            case 7: launch_linear_q4_low_m_f16_f32<7>(q, xh, w_packed, scales_h, bias, y, in_features, out_features); return;
            case 8: launch_linear_q4_low_m_f16_f32<8>(q, xh, w_packed, scales_h, bias, y, in_features, out_features); return;
            default: break;
        }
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
        const unsigned w_height = static_cast<unsigned>(N - 1);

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
    const std::size_t tn = (N + 15) / 16;
    const bool use_1x1 = (tm == 1 && N >= 16);
    bool use_3x3 = false;
    if (!use_1x1) {
        if (tm % 3 == 0 && tn % 3 == 0 && M >= 96) {
            use_3x3 = true;
        } else if (!(tm % 4 == 0 && tn % 2 == 0) && tm >= 3 && tn >= 3 && M >= 96) {
            use_3x3 = true;
        }
    }
    const std::size_t mt = use_1x1 ? 1 : (use_3x3 ? 3 : 4);
    const std::size_t nt = use_1x1 ? 1 : (use_3x3 ? 3 : 2);
    const std::size_t tx = use_1x1 ? 1 : (use_3x3 ? ((tm + 2) / 3) : ((tm + 3) / 4));
    const std::size_t ty = (tn + nt - 1) / nt;
    const std::size_t tm_pad = tx * mt;
    const bool exact_bounds = ((M % (mt * 8)) == 0 && (N % (nt * 16)) == 0);

    const std::size_t tile_bytes = tm_pad * ng * 64 * sizeof(std::int32_t);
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
    if (use_1x1) {
        if (exact_bounds) {
            q.parallel_for(sycl::nd_range<1>(nwg * wg, wg),
                           W4A8DirectKernel<1, 1, false>{x_tile, w_packed, x_scales, w_scales, y,
                                                         M_i, N_i, K_i, tm_pad_i, tx_i, ty_i});
        } else {
            q.parallel_for(sycl::nd_range<1>(nwg * wg, wg),
                           W4A8DirectKernel<1, 1, true>{x_tile, w_packed, x_scales, w_scales, y,
                                                        M_i, N_i, K_i, tm_pad_i, tx_i, ty_i});
        }
    } else if (use_3x3) {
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
    if ((K % 32) != 0 || K < 128) {
        kernel_linear_q4_f16_f32(x_f16, w_packed, w_scales, nullptr, y, M, K, N);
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
        (-2.0f * std::log2(rope_theta) / static_cast<float>(head_dim));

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
        (-2.0f * std::log2(rope_theta) / static_cast<float>(head_dim));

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
                                 bool reset_state, const std::int32_t* reset_flag_dev,
                                 float* state_out) {
    if (n_v == 0 || S == 0) return;
    auto& qq = get_sycl_queue();
    constexpr std::size_t SG = 16;
    constexpr std::size_t ROWS_PER_WG = 8;
    const std::size_t total_rows = n_v * S;
    const std::size_t num_wg = ceil_div(total_rows, ROWS_PER_WG);
    const float q_scale = 1.0f / sycl::sqrt(static_cast<float>(S));
    const std::size_t nk = n_k;
    const bool reset = reset_state;
    const std::int32_t* rflag = reset_flag_dev;
    float* st_dst = state_out ? state_out : state;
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
        const bool do_rst = reset || (rflag && (*rflag != 0));
        const float g = do_rst ? 0.0f : sycl::exp(gate[h]);
        const float b = beta[h];
        const float* qh = q + kh * S;
        const float* khp = k + kh * S;
        const float* row_in = state + (h * S + j) * S;
        float* row_out = st_dst + (h * S + j) * S;

        float acc_k = 0.0f;
        float acc_q = 0.0f;
        if (S <= 128) {
            float s_reg[8];
            float k_reg[8];
            int u = 0;
            for (std::size_t i = lane; i < S; i += SG, ++u) {
                const float r = do_rst ? 0.0f : row_in[i] * g;
                const float kv = khp[i];
                s_reg[u] = r;
                k_reg[u] = kv;
                acc_k += r * kv;
            }
            acc_k = sycl::reduce_over_group(sg, acc_k, sycl::plus<float>());
            const float delta = (v[h * S + j] - acc_k) * b;
            u = 0;
            for (std::size_t i = lane; i < S; i += SG, ++u) {
                const float r = s_reg[u] + k_reg[u] * delta;
                row_out[i] = r;
                acc_q += r * qh[i];
            }
        } else {
            for (std::size_t i = lane; i < S; i += SG) {
                const float r = do_rst ? 0.0f : row_in[i] * g;
                row_out[i] = r;
                acc_k += r * khp[i];
            }
            acc_k = sycl::reduce_over_group(sg, acc_k, sycl::plus<float>());
            const float delta = (v[h * S + j] - acc_k) * b;
            for (std::size_t i = lane; i < S; i += SG) {
                const float r = row_out[i] + khp[i] * delta;
                row_out[i] = r;
                acc_q += r * qh[i];
            }
        }
        acc_q = sycl::reduce_over_group(sg, acc_q, sycl::plus<float>());
        if (lane == 0) {
            out_rows[row] = acc_q * q_scale;
        }
    });
}

void kernel_gdn_state_update_f16_state(std::uint16_t* state_f16, const float* q, const float* k,
                                       const float* v, const float* gate, const float* beta,
                                       float* out_rows, std::size_t n_v, std::size_t n_k,
                                       std::size_t S, bool reset_state,
                                       const std::int32_t* reset_flag_dev,
                                       std::uint16_t* state_f16_out) {
    if (n_v == 0 || S == 0) return;
    auto& qq = get_sycl_queue();
    constexpr std::size_t SG = 16;
    constexpr std::size_t ROWS_PER_WG = 8;
    const std::size_t total_rows = n_v * S;
    const std::size_t num_wg = ceil_div(total_rows, ROWS_PER_WG);
    const float q_scale = 1.0f / sycl::sqrt(static_cast<float>(S));
    const std::size_t nk = n_k;
    const bool reset = reset_state;
    const std::int32_t* rflag = reset_flag_dev;
    auto* st_h = reinterpret_cast<sycl::half*>(state_f16);
    auto* st_out_h = state_f16_out ? reinterpret_cast<sycl::half*>(state_f16_out) : st_h;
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
        const bool do_rst = reset || (rflag && (*rflag != 0));
        const float g = do_rst ? 0.0f : sycl::exp(gate[h]);
        const float b = beta[h];
        const float* qh = q + kh * S;
        const float* khp = k + kh * S;
        const sycl::half* row_in = st_h + (h * S + j) * S;
        sycl::half* row_out = st_out_h + (h * S + j) * S;

        float acc_k = 0.0f;
        float acc_q = 0.0f;
        if (S <= 128) {
            float s_reg[8];
            float k_reg[8];
            int u = 0;
            for (std::size_t i = lane; i < S; i += SG, ++u) {
                const float r = do_rst ? 0.0f : (static_cast<float>(row_in[i]) * g);
                const float kv = khp[i];
                s_reg[u] = r;
                k_reg[u] = kv;
                acc_k += r * kv;
            }
            acc_k = sycl::reduce_over_group(sg, acc_k, sycl::plus<float>());
            const float delta = (v[h * S + j] - acc_k) * b;
            u = 0;
            for (std::size_t i = lane; i < S; i += SG, ++u) {
                const float r = s_reg[u] + k_reg[u] * delta;
                row_out[i] = static_cast<sycl::half>(r);
                acc_q += r * qh[i];
            }
        } else {
            for (std::size_t i = lane; i < S; i += SG) {
                const float r = do_rst ? 0.0f : (static_cast<float>(row_in[i]) * g);
                row_out[i] = static_cast<sycl::half>(r);
                acc_k += r * khp[i];
            }
            acc_k = sycl::reduce_over_group(sg, acc_k, sycl::plus<float>());
            const float delta = (v[h * S + j] - acc_k) * b;
            for (std::size_t i = lane; i < S; i += SG) {
                const float r = static_cast<float>(row_out[i]) + khp[i] * delta;
                row_out[i] = static_cast<sycl::half>(r);
                acc_q += r * qh[i];
            }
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

void kernel_hc_broadcast_from_host(const float* host_emb, float* res_hc, int hc, int embd) {
    if (!host_emb || hc <= 0 || embd <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t total = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
    const std::size_t e = static_cast<std::size_t>(embd);
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const std::size_t i = idx[0];
        res_hc[i] = host_emb[i % e];
    });
}

void kernel_f32_to_f16_from_host(const float* host_src, std::uint16_t* dev_dst, std::size_t n) {
    if (!host_src || !dev_dst || n == 0) return;
    auto& q = get_sycl_queue();
    auto* dst = reinterpret_cast<sycl::half*>(dev_dst);
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
        dst[idx[0]] = static_cast<sycl::half>(host_src[idx[0]]);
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
                         int S, int d_conv, float eps, bool reset_hist,
                         const std::int32_t* reset_flag_dev, float* hist_out) {
    (void)z_dim;
    auto& q = get_sycl_queue();
    const int hist_rows = d_conv - 1;
    const int key_dim = n_k * S;
    const int total_heads = 2 * n_k + n_v;
    const std::int32_t* rflag = reset_flag_dev;
    float* ho = hist_out ? hist_out : hist;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(total_heads * S)),
                                     sycl::range<1>(static_cast<std::size_t>(S))),
                   [=](sycl::nd_item<1> item) {
        const int hh = static_cast<int>(item.get_group(0));
        const int c = static_cast<int>(item.get_local_id(0));
        const bool rst = reset_hist || (rflag && (*rflag != 0));
        const bool is_q = (hh < n_k);
        const bool is_k = (!is_q && hh < 2 * n_k);
        const int head = is_q ? hh : (is_k ? (hh - n_k) : (hh - 2 * n_k));
        const int ch = is_q ? (head * S + c)
                            : (is_k ? (key_dim + head * S + c) : (2 * key_dim + head * S + c));
        const float* wc = conv_w + static_cast<std::size_t>(ch) * d_conv;
        float acc = 0.0f;
        if (!rst) {
            for (int k = 0; k < hist_rows; ++k) {
                acc += wc[k] * hist[static_cast<std::size_t>(k) * conv_channels + ch];
            }
        }
        acc += wc[hist_rows] * qkvz[ch];
        // Shift conv history for this channel (thread owns channel ch exclusively; supports out-of-place).
        for (int k = 0; k < hist_rows - 1; ++k) {
            ho[static_cast<std::size_t>(k) * conv_channels + ch] =
                rst ? 0.0f : hist[static_cast<std::size_t>(k + 1) * conv_channels + ch];
        }
        if (hist_rows > 0) {
            ho[static_cast<std::size_t>(hist_rows - 1) * conv_channels + ch] = qkvz[ch];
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

void kernel_gdn_prep_batch_f32(const float* qkvz_batch, const float* ba_batch, const float* conv_w,
                               const float* hist_in, GdnVerifySnapPtrs hist_snaps,
                               const float* dt, const float* a,
                               float* qn_batch, float* kn_batch, float* vc_batch,
                               float* beta_batch, float* gate_batch,
                               int M, int qkv_dim, int z_dim, int conv_channels,
                               int n_k, int n_v, int S, int d_conv, float eps,
                               int reset_m_idx) {
    if (M <= 0 || M > 8 || d_conv <= 0 || d_conv > 8) return;
    (void)z_dim;
    auto& q = get_sycl_queue();
    const int hist_rows = d_conv - 1;
    const int key_dim = n_k * S;
    const int val_dim = n_v * S;
    const int qkvz_rows = qkv_dim + z_dim;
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
        const float* wc = conv_w + static_cast<std::size_t>(ch) * static_cast<std::size_t>(d_conv);
        float h_reg[7];
        #pragma unroll
        for (int k = 0; k < 7; ++k) {
            h_reg[k] = (k < hist_rows)
                ? hist_in[static_cast<std::size_t>(k) * static_cast<std::size_t>(conv_channels) + static_cast<std::size_t>(ch)]
                : 0.0f;
        }
        for (int m = 0; m < M; ++m) {
            const bool rst = (m == reset_m_idx);
            const float* qkvz_m = qkvz_batch + static_cast<std::size_t>(m) * static_cast<std::size_t>(qkvz_rows);
            const float xm = qkvz_m[ch];
            float acc = wc[hist_rows] * xm;
            if (!rst) {
                for (int k = 0; k < hist_rows; ++k) acc += wc[k] * h_reg[k];
            }
            for (int k = 0; k < hist_rows - 1; ++k) {
                h_reg[k] = rst ? 0.0f : h_reg[k + 1];
            }
            if (hist_rows > 0) h_reg[hist_rows - 1] = xm;
            auto* ho = reinterpret_cast<float*>(hist_snaps.p[m]);
            for (int k = 0; k < hist_rows; ++k) {
                ho[static_cast<std::size_t>(k) * static_cast<std::size_t>(conv_channels) + static_cast<std::size_t>(ch)] = h_reg[k];
            }
            const float silu = acc / (1.0f + sycl::exp(-acc));
            float* out_head = is_q
                ? (qn_batch + static_cast<std::size_t>(m) * static_cast<std::size_t>(key_dim) + static_cast<std::size_t>(head * S))
                : (is_k ? (kn_batch + static_cast<std::size_t>(m) * static_cast<std::size_t>(key_dim) + static_cast<std::size_t>(head * S))
                        : (vc_batch + static_cast<std::size_t>(m) * static_cast<std::size_t>(val_dim) + static_cast<std::size_t>(head * S)));
            if (is_q || is_k) {
                float ssq = silu * silu;
                ssq = sycl::reduce_over_group(item.get_group(), ssq, sycl::plus<float>());
                out_head[c] = silu / sycl::sqrt(ssq + eps);
            } else {
                out_head[c] = silu;
            }
            if (hh == 0 && c < n_v) {
                const float* ba_m = ba_batch + static_cast<std::size_t>(m) * static_cast<std::size_t>(2 * n_v);
                const float b = ba_m[c];
                beta_batch[static_cast<std::size_t>(m) * static_cast<std::size_t>(n_v) + static_cast<std::size_t>(c)] =
                    1.0f / (1.0f + sycl::exp(-b));
                const float al = ba_m[n_v + c] + dt[c];
                float sp;
                if (al > 20.0f) sp = al;
                else if (al < -20.0f) sp = sycl::exp(al);
                else sp = sycl::log(1.0f + sycl::exp(al));
                gate_batch[static_cast<std::size_t>(m) * static_cast<std::size_t>(n_v) + static_cast<std::size_t>(c)] =
                    sp * a[c];
            }
        }
    });
}

void kernel_gdn_state_update_batch_f16_state(const std::uint16_t* state_f16_in,
                                             GdnVerifySnapPtrs state_snaps,
                                             const float* q_batch, const float* k_batch,
                                             const float* v_batch, const float* gate_batch,
                                             const float* beta_batch, float* out_rows_batch,
                                             int M, std::size_t n_v, std::size_t n_k,
                                             std::size_t S, int reset_m_idx) {
    if (M <= 0 || M > 8 || n_v == 0 || S == 0) return;
    auto& qq = get_sycl_queue();
    constexpr std::size_t SG = 16;
    constexpr std::size_t ROWS_PER_WG = 8;
    const std::size_t total_rows = n_v * S;
    const std::size_t num_wg = ceil_div(total_rows, ROWS_PER_WG);
    const float q_scale = 1.0f / sycl::sqrt(static_cast<float>(S));
    const std::size_t key_dim = n_k * S;
    const std::size_t val_dim = n_v * S;
    const auto* st_in_h = reinterpret_cast<const sycl::half*>(state_f16_in);
    static const bool vec_batch_on = []() {
        const char* e = bm_getenv_cstr("BATTLEMAGE_GDN_VEC_BATCH");
        return !e || e[0] != '0';
    }();
    const bool use_vec_batch = vec_batch_on;
    qq.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg * SG * ROWS_PER_WG),
                                      sycl::range<1>(SG * ROWS_PER_WG)),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t row = item.get_group(0) * ROWS_PER_WG + sg.get_group_id()[0];
        if (row >= total_rows) return;
        const std::size_t h = row / S;
        const std::size_t j = row % S;
        const std::size_t kh = h % n_k;
        const std::size_t row_off = (h * S + j) * S;
        const sycl::half* row_in = st_in_h + row_off;

        if (S == 128 && use_vec_batch) {
            const std::size_t i0 = lane * 8u;
            const auto h8_in = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(row_in + i0);
            float s_reg[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) s_reg[k] = static_cast<float>(h8_in[k]);
            for (int m = 0; m < M; ++m) {
                const bool do_rst = (m == reset_m_idx);
                const float g = do_rst ? 0.0f : sycl::exp(gate_batch[static_cast<std::size_t>(m) * n_v + h]);
                const float b = beta_batch[static_cast<std::size_t>(m) * n_v + h];
                const float* qh = q_batch + static_cast<std::size_t>(m) * key_dim + kh * S;
                const float* khp = k_batch + static_cast<std::size_t>(m) * key_dim + kh * S;
                const float v_hj = v_batch[static_cast<std::size_t>(m) * val_dim + h * S + j];
                auto* row_out = reinterpret_cast<sycl::half*>(state_snaps.p[m]) + row_off;
                const auto k0 = *reinterpret_cast<const sycl::float4*>(khp + i0);
                const auto k1 = *reinterpret_cast<const sycl::float4*>(khp + i0 + 4u);
                const float k_reg[8] = {k0.x(), k0.y(), k0.z(), k0.w(), k1.x(), k1.y(), k1.z(), k1.w()};
                float r_dec[8];
                float acc_k = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float r = do_rst ? 0.0f : (s_reg[k] * g);
                    r_dec[k] = r;
                    acc_k += r * k_reg[k];
                }
                acc_k = sycl::reduce_over_group(sg, acc_k, sycl::plus<float>());
                const float delta = (v_hj - acc_k) * b;
                const auto q0 = *reinterpret_cast<const sycl::float4*>(qh + i0);
                const auto q1 = *reinterpret_cast<const sycl::float4*>(qh + i0 + 4u);
                const float q_reg[8] = {q0.x(), q0.y(), q0.z(), q0.w(), q1.x(), q1.y(), q1.z(), q1.w()};
                sycl::vec<sycl::half, 8> rh;
                float acc_q = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const sycl::half rv = static_cast<sycl::half>(r_dec[k] + k_reg[k] * delta);
                    rh[k] = rv;
                    const float rf = static_cast<float>(rv);
                    s_reg[k] = rf;
                    acc_q += rf * q_reg[k];
                }
                *reinterpret_cast<sycl::vec<sycl::half, 8>*>(row_out + i0) = rh;
                acc_q = sycl::reduce_over_group(sg, acc_q, sycl::plus<float>());
                if (lane == 0) {
                    out_rows_batch[static_cast<std::size_t>(m) * val_dim + row] = acc_q * q_scale;
                }
            }
        } else if (S <= 128) {
            float s_reg[8];
            int u = 0;
            for (std::size_t i = lane; i < S; i += SG, ++u) {
                s_reg[u] = static_cast<float>(row_in[i]);
            }
            for (int m = 0; m < M; ++m) {
                const bool do_rst = (m == reset_m_idx);
                const float g = do_rst ? 0.0f : sycl::exp(gate_batch[static_cast<std::size_t>(m) * n_v + h]);
                const float b = beta_batch[static_cast<std::size_t>(m) * n_v + h];
                const float* qh = q_batch + static_cast<std::size_t>(m) * key_dim + kh * S;
                const float* khp = k_batch + static_cast<std::size_t>(m) * key_dim + kh * S;
                const float v_hj = v_batch[static_cast<std::size_t>(m) * val_dim + h * S + j];
                auto* row_out = reinterpret_cast<sycl::half*>(state_snaps.p[m]) + row_off;
                float acc_k = 0.0f;
                float r_dec[8];
                float k_reg[8];
                u = 0;
                for (std::size_t i = lane; i < S; i += SG, ++u) {
                    const float r = do_rst ? 0.0f : (s_reg[u] * g);
                    const float kv = khp[i];
                    r_dec[u] = r;
                    k_reg[u] = kv;
                    acc_k += r * kv;
                }
                acc_k = sycl::reduce_over_group(sg, acc_k, sycl::plus<float>());
                const float delta = (v_hj - acc_k) * b;
                float acc_q = 0.0f;
                u = 0;
                for (std::size_t i = lane; i < S; i += SG, ++u) {
                    const float r = r_dec[u] + k_reg[u] * delta;
                    const sycl::half rh = static_cast<sycl::half>(r);
                    row_out[i] = rh;
                    // Match serial FP16 kernel bit-for-bit across tokens.
                    s_reg[u] = static_cast<float>(rh);
                    acc_q += static_cast<float>(rh) * qh[i];
                }
                acc_q = sycl::reduce_over_group(sg, acc_q, sycl::plus<float>());
                if (lane == 0) {
                    out_rows_batch[static_cast<std::size_t>(m) * val_dim + row] = acc_q * q_scale;
                }
            }
        } else {
            for (int m = 0; m < M; ++m) {
                const bool do_rst = (m == reset_m_idx);
                const float g = do_rst ? 0.0f : sycl::exp(gate_batch[static_cast<std::size_t>(m) * n_v + h]);
                const float b = beta_batch[static_cast<std::size_t>(m) * n_v + h];
                const float* qh = q_batch + static_cast<std::size_t>(m) * key_dim + kh * S;
                const float* khp = k_batch + static_cast<std::size_t>(m) * key_dim + kh * S;
                const float v_hj = v_batch[static_cast<std::size_t>(m) * val_dim + h * S + j];
                const sycl::half* r_in = (m == 0) ? row_in : (reinterpret_cast<const sycl::half*>(state_snaps.p[m - 1]) + row_off);
                auto* r_out = reinterpret_cast<sycl::half*>(state_snaps.p[m]) + row_off;
                float acc_k = 0.0f;
                for (std::size_t i = lane; i < S; i += SG) {
                    const float r = do_rst ? 0.0f : (static_cast<float>(r_in[i]) * g);
                    r_out[i] = static_cast<sycl::half>(r);
                    acc_k += r * khp[i];
                }
                acc_k = sycl::reduce_over_group(sg, acc_k, sycl::plus<float>());
                const float delta = (v_hj - acc_k) * b;
                float acc_q = 0.0f;
                for (std::size_t i = lane; i < S; i += SG) {
                    const float r = static_cast<float>(r_out[i]) + khp[i] * delta;
                    const sycl::half rh = static_cast<sycl::half>(r);
                    r_out[i] = rh;
                    acc_q += static_cast<float>(rh) * qh[i];
                }
                acc_q = sycl::reduce_over_group(sg, acc_q, sycl::plus<float>());
                if (lane == 0) {
                    out_rows_batch[static_cast<std::size_t>(m) * val_dim + row] = acc_q * q_scale;
                }
            }
        }
    });
}

void kernel_gdn_state_update_batch_f32(const float* state_in,
                                       GdnVerifySnapPtrs state_snaps,
                                       const float* q_batch, const float* k_batch,
                                       const float* v_batch, const float* gate_batch,
                                       const float* beta_batch, float* out_rows_batch,
                                       int M, std::size_t n_v, std::size_t n_k,
                                       std::size_t S, int reset_m_idx) {
    if (M <= 0 || M > 8 || n_v == 0 || S == 0) return;
    auto& qq = get_sycl_queue();
    constexpr std::size_t SG = 16;
    constexpr std::size_t ROWS_PER_WG = 8;
    const std::size_t total_rows = n_v * S;
    const std::size_t num_wg = ceil_div(total_rows, ROWS_PER_WG);
    const float q_scale = 1.0f / sycl::sqrt(static_cast<float>(S));
    const std::size_t key_dim = n_k * S;
    const std::size_t val_dim = n_v * S;
    qq.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg * SG * ROWS_PER_WG),
                                      sycl::range<1>(SG * ROWS_PER_WG)),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t row = item.get_group(0) * ROWS_PER_WG + sg.get_group_id()[0];
        if (row >= total_rows) return;
        const std::size_t h = row / S;
        const std::size_t j = row % S;
        const std::size_t kh = h % n_k;
        const std::size_t row_off = (h * S + j) * S;
        const float* row_in = state_in + row_off;
        if (S <= 128) {
            float s_reg[8];
            int u = 0;
            for (std::size_t i = lane; i < S; i += SG, ++u) s_reg[u] = row_in[i];
            for (int m = 0; m < M; ++m) {
                const bool do_rst = (m == reset_m_idx);
                const float g = do_rst ? 0.0f : sycl::exp(gate_batch[static_cast<std::size_t>(m) * n_v + h]);
                const float b = beta_batch[static_cast<std::size_t>(m) * n_v + h];
                const float* qh = q_batch + static_cast<std::size_t>(m) * key_dim + kh * S;
                const float* khp = k_batch + static_cast<std::size_t>(m) * key_dim + kh * S;
                const float v_hj = v_batch[static_cast<std::size_t>(m) * val_dim + h * S + j];
                auto* row_out = reinterpret_cast<float*>(state_snaps.p[m]) + row_off;
                float acc_k = 0.0f;
                float r_dec[8];
                float k_reg[8];
                u = 0;
                for (std::size_t i = lane; i < S; i += SG, ++u) {
                    const float r = do_rst ? 0.0f : (s_reg[u] * g);
                    const float kv = khp[i];
                    r_dec[u] = r;
                    k_reg[u] = kv;
                    acc_k += r * kv;
                }
                acc_k = sycl::reduce_over_group(sg, acc_k, sycl::plus<float>());
                const float delta = (v_hj - acc_k) * b;
                float acc_q = 0.0f;
                u = 0;
                for (std::size_t i = lane; i < S; i += SG, ++u) {
                    const float r = r_dec[u] + k_reg[u] * delta;
                    row_out[i] = r;
                    s_reg[u] = r;
                    acc_q += r * qh[i];
                }
                acc_q = sycl::reduce_over_group(sg, acc_q, sycl::plus<float>());
                if (lane == 0) out_rows_batch[static_cast<std::size_t>(m) * val_dim + row] = acc_q * q_scale;
            }
        }
    });
}

void kernel_qsa_attention_step_f32(float* kcache, float* vcache, std::size_t max_tok,
                                   const float* q_norm, const float* k_new, const float* v_new,
                                   const float* gate_q, const std::uint8_t* keep_mask,
                                   float* out_gated, std::size_t pos,
                                   std::size_t n_heads, std::size_t n_kv, std::size_t hd,
                                   std::uint16_t* out_gated_f16, const std::int64_t* pos_dev) {
    if (n_heads == 0 || n_kv == 0 || hd == 0) return;
    auto& q = get_sycl_queue();
    const std::size_t kv_dim = n_kv * hd;
    const std::size_t pos_static = pos;
    const std::int64_t* pdev = pos_dev;
    const std::size_t cap_tok = (max_tok > 0) ? max_tok : (pos_static + 1);
    // Append k_new/v_new into the device cache for row `pos` (or live *pos_dev in a graph).
    if (pdev) {
        q.parallel_for(sycl::range<1>(kv_dim), [=](sycl::id<1> d) {
            const std::size_t p = static_cast<std::size_t>(*pdev);
            const std::size_t off = p * kv_dim + d[0];
            kcache[off] = k_new[d[0]];
            vcache[off] = v_new[d[0]];
        });
    } else {
        q.memcpy(kcache + pos_static * kv_dim, k_new, kv_dim * sizeof(float));
        q.memcpy(vcache + pos_static * kv_dim, v_new, kv_dim * sizeof(float));
    }
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(hd));
    const std::size_t gqa = n_heads / n_kv;
    constexpr std::size_t SG = 16;
    const std::size_t grid_tok = pdev ? std::max<std::size_t>(cap_tok, pos_static + 1)
                                      : (pos_static + 1);
    float* scores_scratch = static_cast<float*>(get_sycl_scratch(
        static_cast<std::size_t>(n_heads) * grid_tok * sizeof(float)));

    // Phase A: QK dot products, one subgroup per (head, token), fixed grid over cap_tok when
    // pos_dev is present so SYCL command_graph can replay across growing positions.
    if (hd >= 32) {
        const std::size_t pairs_per_wg = 16;
        const std::size_t total_pairs = n_heads * grid_tok;
        q.parallel_for(sycl::nd_range<1>(ceil_div(total_pairs, pairs_per_wg) * pairs_per_wg * SG,
                                         pairs_per_wg * SG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t pair = item.get_group(0) * pairs_per_wg + sg.get_group_id()[0];
            const std::size_t tt = pdev ? (static_cast<std::size_t>(*pdev) + 1) : (pos_static + 1);
            if (pair >= n_heads * tt) return;
            const std::size_t h = pair / tt;
            const std::size_t t = pair % tt;
            if (keep_mask && t < tt && !keep_mask[t]) {
                if (lane == 0) scores_scratch[h * grid_tok + t] = -1e30f;
                return;
            }
            const std::size_t kv_h = h / gqa;
            const float* qh = q_norm + h * hd;
            const float* kt = kcache + t * kv_dim + kv_h * hd;
            float part = 0.0f;
            for (std::size_t d = lane; d < hd; d += SG) part += qh[d] * kt[d];
            part = sycl::reduce_over_group(sg, part, sycl::plus<float>());
            if (lane == 0) scores_scratch[h * grid_tok + t] = part * scale;
        });
    } else {
        const std::size_t n_items = n_heads * grid_tok;
        q.parallel_for(sycl::nd_range<1>(ceil_div(n_items, 256) * 256, 256),
                       [=](sycl::nd_item<1> item) {
            const std::size_t idx = item.get_global_id(0);
            const std::size_t tt = pdev ? (static_cast<std::size_t>(*pdev) + 1) : (pos_static + 1);
            if (idx >= n_heads * tt) return;
            const std::size_t h = idx / tt;
            const std::size_t t = idx % tt;
            if (keep_mask && t < tt && !keep_mask[t]) {
                scores_scratch[h * grid_tok + t] = -1e30f;
                return;
            }
            const std::size_t kv_h = h / gqa;
            const float* qh = q_norm + h * hd;
            const float* kt = kcache + t * kv_dim + kv_h * hd;
            float dot = 0.0f;
            for (std::size_t d = 0; d < hd; ++d) dot += qh[d] * kt[d];
            scores_scratch[h * grid_tok + t] = dot * scale;
        });
    }

    // Phase B: softmax + weighted V sum + gate, one 256-thread WG per head (coalesced across hd).
    constexpr std::size_t WGB = 256;
    q.submit([&](sycl::handler& ch) {
        sycl::local_accessor<float, 1> slm_p(WGB, ch);
        ch.parallel_for(sycl::nd_range<1>(std::size_t(n_heads) * WGB, WGB),
                        [=](sycl::nd_item<1> item) {
            auto grp = item.get_group();
            const std::size_t h = item.get_group(0);
            const std::size_t tid = item.get_local_id(0);
            const std::size_t kv_h = h / gqa;
            const std::size_t tt = pdev ? (static_cast<std::size_t>(*pdev) + 1) : (pos_static + 1);
            float* sc = scores_scratch + h * grid_tok;
            float mx = -1e30f;
            for (std::size_t t = tid; t < tt; t += WGB) mx = sycl::fmax(mx, sc[t]);
            mx = sycl::reduce_over_group(grp, mx, sycl::maximum<float>());
            float sum = 0.0f;
            for (std::size_t t = tid; t < tt; t += WGB) sum += sycl::exp(sc[t] - mx);
            sum = sycl::reduce_over_group(grp, sum, sycl::plus<float>());
            const float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
            for (std::size_t t = tid; t < tt; t += WGB) {
                sc[t] = (keep_mask && t < tt && !keep_mask[t]) ? 0.0f : (sycl::exp(sc[t] - mx) * inv);
            }
            sycl::group_barrier(grp);
            float* oh = out_gated ? (out_gated + h * hd) : nullptr;
            sycl::half* oh16 = out_gated_f16 ? (reinterpret_cast<sycl::half*>(out_gated_f16) + h * hd) : nullptr;
            if (tt <= WGB) {
                for (std::size_t d = tid; d < hd; d += WGB) {
                    float acc = 0.0f;
                    const float* vbase = vcache + kv_h * hd + d;
                    for (std::size_t t = 0; t < tt; ++t) {
                        const float p = sc[t];
                        if (p != 0.0f) acc += p * vbase[t * kv_dim];
                    }
                    const float g = gate_q[h * hd + d];
                    const float sig = 1.0f / (1.0f + sycl::exp(-g));
                    const float val = acc * sig;
                    if (oh) oh[d] = val;
                    if (oh16) oh16[d] = static_cast<sycl::half>(val);
                }
            } else {
                const bool d_active = (tid < hd);
                float acc = 0.0f;
                float acc2 = 0.0f;
                const std::size_t d1 = tid;
                const std::size_t d2 = tid + WGB;
                const bool d2_active = (d2 < hd);
                const float* vbase1 = vcache + kv_h * hd + d1;
                const float* vbase2 = vcache + kv_h * hd + d2;
                for (std::size_t t0 = 0; t0 < tt; t0 += WGB) {
                    const std::size_t tile_n = sycl::min(WGB, tt - t0);
                    const float pv = (tid < tile_n) ? sc[t0 + tid] : 0.0f;
                    slm_p[tid] = pv;
                    const bool any_nz = sycl::any_of_group(grp, pv != 0.0f);
                    if (!any_nz) continue;
                    sycl::group_barrier(grp);
                    if (d_active) {
                        for (std::size_t k = 0; k < tile_n; ++k) {
                            const float p = slm_p[k];
                            if (p != 0.0f) acc += p * vbase1[(t0 + k) * kv_dim];
                        }
                    }
                    if (d2_active) {
                        for (std::size_t k = 0; k < tile_n; ++k) {
                            const float p = slm_p[k];
                            if (p != 0.0f) acc2 += p * vbase2[(t0 + k) * kv_dim];
                        }
                    }
                    sycl::group_barrier(grp);
                }
                if (d_active) {
                    const float g = gate_q[h * hd + d1];
                    const float val = acc * (1.0f / (1.0f + sycl::exp(-g)));
                    if (oh) oh[d1] = val;
                    if (oh16) oh16[d1] = static_cast<sycl::half>(val);
                }
                if (d2_active) {
                    const float g = gate_q[h * hd + d2];
                    const float val = acc2 * (1.0f / (1.0f + sycl::exp(-g)));
                    if (oh) oh[d2] = val;
                    if (oh16) oh16[d2] = static_cast<sycl::half>(val);
                }
            }
        });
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

// BMG-Q3 (group-32 symmetric INT3, zero-point 4, 3 uint32_t + FP16 scale) row dot with fp16 x.
inline float bmgq3_group32_dot_f16(const std::uint32_t* gp, float sc, const sycl::half* xh_g) {
    const std::uint32_t a0 = gp[0], a1 = gp[1], a2 = gp[2];
    const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(xh_g);
    float d0 = 0.0f, xsum = 0.0f;
    auto acc4 = [&](int i, std::uint32_t q0, std::uint32_t q1, std::uint32_t q2, std::uint32_t q3) {
        const auto x4 = xv[i];
        const float xf0 = static_cast<float>(x4[0]);
        const float xf1 = static_cast<float>(x4[1]);
        const float xf2 = static_cast<float>(x4[2]);
        const float xf3 = static_cast<float>(x4[3]);
        xsum += xf0 + xf1 + xf2 + xf3;
        d0 += static_cast<float>(q0) * xf0 + static_cast<float>(q1) * xf1 +
              static_cast<float>(q2) * xf2 + static_cast<float>(q3) * xf3;
    };
    acc4(0, (a0 >> 0) & 7u, (a0 >> 3) & 7u, (a0 >> 6) & 7u, (a0 >> 9) & 7u);
    acc4(1, (a0 >> 12) & 7u, (a0 >> 15) & 7u, (a0 >> 18) & 7u, (a0 >> 21) & 7u);
    acc4(2, (a0 >> 24) & 7u, (a0 >> 27) & 7u, (a1 >> 0) & 7u, (a1 >> 3) & 7u);
    acc4(3, (a1 >> 6) & 7u, (a1 >> 9) & 7u, (a1 >> 12) & 7u, (a1 >> 15) & 7u);
    acc4(4, (a1 >> 18) & 7u, (a1 >> 21) & 7u, (a1 >> 24) & 7u, (a1 >> 27) & 7u);
    acc4(5, (a2 >> 0) & 7u, (a2 >> 3) & 7u, (a2 >> 6) & 7u, (a2 >> 9) & 7u);
    acc4(6, (a2 >> 12) & 7u, (a2 >> 15) & 7u, (a2 >> 18) & 7u, (a2 >> 21) & 7u);
    acc4(7, (a2 >> 24) & 7u, (a2 >> 27) & 7u,
            ((a0 >> 30) & 3u) | (((a1 >> 30) & 1u) << 2),
            ((a1 >> 31) & 1u) | (((a2 >> 30) & 3u) << 1));
    return (d0 - 4.0f * xsum) * sc;
}

inline float bmgq3_row_dot_dev(const std::uint32_t* row_packed, const sycl::half* row_scales,
                               const sycl::half* xh, std::size_t cols, std::size_t lane,
                               std::size_t SG) {
    const std::size_t ng = cols / 32;
    float sum = 0.0f;
    for (std::size_t g = lane; g < ng; g += SG) {
        sum += bmgq3_group32_dot_f16(row_packed + g * 3, static_cast<float>(row_scales[g]), xh + g * 32);
    }
    return sum;
}

// BMG-Q2 (group-32 symmetric INT2, half-integer center 1.5, 2 uint32_t + FP16 scale).
inline float bmgq2_group32_dot_f16(const std::uint32_t* gp, float sc, const sycl::half* xh_g) {
    const std::uint32_t a0 = gp[0], a1 = gp[1];
    const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(xh_g);
    float d0 = 0.0f, xsum = 0.0f;
    auto acc8 = [&](int v0, std::uint32_t w) {
        const auto x0 = xv[v0];
        const auto x1 = xv[v0 + 1];
        const float f0 = static_cast<float>(x0[0]), f1 = static_cast<float>(x0[1]);
        const float f2 = static_cast<float>(x0[2]), f3 = static_cast<float>(x0[3]);
        const float f4 = static_cast<float>(x1[0]), f5 = static_cast<float>(x1[1]);
        const float f6 = static_cast<float>(x1[2]), f7 = static_cast<float>(x1[3]);
        xsum += f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7;
        d0 += static_cast<float>((w >> 0) & 3u) * f0 +
              static_cast<float>((w >> 2) & 3u) * f1 +
              static_cast<float>((w >> 4) & 3u) * f2 +
              static_cast<float>((w >> 6) & 3u) * f3 +
              static_cast<float>((w >> 8) & 3u) * f4 +
              static_cast<float>((w >> 10) & 3u) * f5 +
              static_cast<float>((w >> 12) & 3u) * f6 +
              static_cast<float>((w >> 14) & 3u) * f7;
    };
    acc8(0, a0);
    acc8(2, a0 >> 16);
    acc8(4, a1);
    acc8(6, a1 >> 16);
    return (d0 - 1.5f * xsum) * sc;
}

inline float bmgq2_row_dot_dev(const std::uint32_t* row_packed, const sycl::half* row_scales,
                               const sycl::half* xh, std::size_t cols, std::size_t lane,
                               std::size_t SG) {
    const std::size_t ng = cols / 32;
    float sum = 0.0f;
    for (std::size_t g = lane; g < ng; g += SG) {
        sum += bmgq2_group32_dot_f16(row_packed + g * 2, static_cast<float>(row_scales[g]), xh + g * 32);
    }
    return sum;
}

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
            const std::uint32_t qfmt = d[14] & 3u;
            const auto* gsc = reinterpret_cast<const sycl::half*>(slot_base + psg) + r * ng_e;
            const auto* usc = reinterpret_cast<const sycl::half*>(slot_base + psu) + r * ng_e;
            float g = 0.0f, u = 0.0f;
            if (qfmt == 1u) {
                const auto* gpack = reinterpret_cast<const std::uint32_t*>(slot_base + pg) + r * ng_e * 3;
                const auto* upack = reinterpret_cast<const std::uint32_t*>(slot_base + pu) + r * ng_e * 3;
                g = bmgq3_row_dot_dev(gpack, gsc, xh, embd, lane, SG);
                u = bmgq3_row_dot_dev(upack, usc, xh, embd, lane, SG);
            } else if (qfmt == 2u) {
                const auto* gpack = reinterpret_cast<const std::uint32_t*>(slot_base + pg) + r * ng_e * 2;
                const auto* upack = reinterpret_cast<const std::uint32_t*>(slot_base + pu) + r * ng_e * 2;
                g = bmgq2_row_dot_dev(gpack, gsc, xh, embd, lane, SG);
                u = bmgq2_row_dot_dev(upack, usc, xh, embd, lane, SG);
            } else {
                const auto* gpack = reinterpret_cast<const std::uint32_t*>(slot_base + pg) + r * ng_e * 4;
                const auto* upack = reinterpret_cast<const std::uint32_t*>(slot_base + pu) + r * ng_e * 4;
                g = bmgq4_row_dot_dev(gpack, gsc, xh, embd, lane, SG);
                u = bmgq4_row_dot_dev(upack, usc, xh, embd, lane, SG);
            }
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
                const std::uint32_t qfmt = d[14] & 3u;
                const auto* dsc = reinterpret_cast<const sycl::half*>(slot_base + psd) + r * ng_f;
                const float* act_e = act + ei * ffn;
                float part = 0.0f;
                if (qfmt == 1u) {
                    const auto* dpack = reinterpret_cast<const std::uint32_t*>(slot_base + pd) + r * ng_f * 3;
                    for (std::size_t g = lane; g < ng_f; g += SG) {
                        const float sc = static_cast<float>(dsc[g]);
                        const std::uint32_t a0 = dpack[g * 3 + 0], a1 = dpack[g * 3 + 1], a2 = dpack[g * 3 + 2];
                        const float* ab = act_e + g * 32;
                        float gdot = 0.0f, xsum = 0.0f;
                        auto acc4 = [&](int i, std::uint32_t q0, std::uint32_t q1, std::uint32_t q2, std::uint32_t q3) {
                            const float f0 = ab[i * 4 + 0], f1 = ab[i * 4 + 1], f2 = ab[i * 4 + 2], f3 = ab[i * 4 + 3];
                            xsum += f0 + f1 + f2 + f3;
                            gdot += static_cast<float>(q0) * f0 + static_cast<float>(q1) * f1 +
                                    static_cast<float>(q2) * f2 + static_cast<float>(q3) * f3;
                        };
                        acc4(0, (a0 >> 0) & 7u, (a0 >> 3) & 7u, (a0 >> 6) & 7u, (a0 >> 9) & 7u);
                        acc4(1, (a0 >> 12) & 7u, (a0 >> 15) & 7u, (a0 >> 18) & 7u, (a0 >> 21) & 7u);
                        acc4(2, (a0 >> 24) & 7u, (a0 >> 27) & 7u, (a1 >> 0) & 7u, (a1 >> 3) & 7u);
                        acc4(3, (a1 >> 6) & 7u, (a1 >> 9) & 7u, (a1 >> 12) & 7u, (a1 >> 15) & 7u);
                        acc4(4, (a1 >> 18) & 7u, (a1 >> 21) & 7u, (a1 >> 24) & 7u, (a1 >> 27) & 7u);
                        acc4(5, (a2 >> 0) & 7u, (a2 >> 3) & 7u, (a2 >> 6) & 7u, (a2 >> 9) & 7u);
                        acc4(6, (a2 >> 12) & 7u, (a2 >> 15) & 7u, (a2 >> 18) & 7u, (a2 >> 21) & 7u);
                        acc4(7, (a2 >> 24) & 7u, (a2 >> 27) & 7u,
                                ((a0 >> 30) & 3u) | (((a1 >> 30) & 1u) << 2),
                                ((a1 >> 31) & 1u) | (((a2 >> 30) & 3u) << 1));
                        part += (gdot - 4.0f * xsum) * sc;
                    }
                } else if (qfmt == 2u) {
                    const auto* dpack = reinterpret_cast<const std::uint32_t*>(slot_base + pd) + r * ng_f * 2;
                    for (std::size_t g = lane; g < ng_f; g += SG) {
                        const float sc = static_cast<float>(dsc[g]);
                        const std::uint32_t a0 = dpack[g * 2 + 0], a1 = dpack[g * 2 + 1];
                        const float* ab = act_e + g * 32;
                        float gdot = 0.0f, xsum = 0.0f;
                        auto acc4 = [&](int i, std::uint32_t q0, std::uint32_t q1, std::uint32_t q2, std::uint32_t q3) {
                            const float f0 = ab[i * 4 + 0], f1 = ab[i * 4 + 1], f2 = ab[i * 4 + 2], f3 = ab[i * 4 + 3];
                            xsum += f0 + f1 + f2 + f3;
                            gdot += static_cast<float>(q0) * f0 + static_cast<float>(q1) * f1 +
                                    static_cast<float>(q2) * f2 + static_cast<float>(q3) * f3;
                        };
                        acc4(0, (a0 >> 0) & 3u, (a0 >> 2) & 3u, (a0 >> 4) & 3u, (a0 >> 6) & 3u);
                        acc4(1, (a0 >> 8) & 3u, (a0 >> 10) & 3u, (a0 >> 12) & 3u, (a0 >> 14) & 3u);
                        acc4(2, (a0 >> 16) & 3u, (a0 >> 18) & 3u, (a0 >> 20) & 3u, (a0 >> 22) & 3u);
                        acc4(3, (a0 >> 24) & 3u, (a0 >> 26) & 3u, (a0 >> 28) & 3u, (a0 >> 30) & 3u);
                        acc4(4, (a1 >> 0) & 3u, (a1 >> 2) & 3u, (a1 >> 4) & 3u, (a1 >> 6) & 3u);
                        acc4(5, (a1 >> 8) & 3u, (a1 >> 10) & 3u, (a1 >> 12) & 3u, (a1 >> 14) & 3u);
                        acc4(6, (a1 >> 16) & 3u, (a1 >> 18) & 3u, (a1 >> 20) & 3u, (a1 >> 22) & 3u);
                        acc4(7, (a1 >> 24) & 3u, (a1 >> 26) & 3u, (a1 >> 28) & 3u, (a1 >> 30) & 3u);
                        part += (gdot - 1.5f * xsum) * sc;
                    }
                } else {
                    const auto* dpack = reinterpret_cast<const std::uint32_t*>(slot_base + pd) + r * ng_f * 4;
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

// ===== v0.9.5 Zero-Sync Qwen4 Fused Kernels =====

// Fused HC stream RMSNorm + low-rank down GEMV (replaces kernel_hc_xn_f32_f16 + wd GEMV).
// Each WG computes xn[hc*embd] into its own SLM (16 KiB for Qwen4), WG 0 writes xn_f32,
// then each SG computes ROWS_PER_WG rows of down_out = w_down @ xn. w_down is read once.
void kernel_hc_xn_wd_q4_f32(const float* res_hc, const float* w_norm,
                            float* xn_f32, const std::uint32_t* wd_packed,
                            const std::uint16_t* wd_scales, float* down_out,
                            int hc, int embd, int n_rows, float eps) {
    if (hc <= 0 || embd <= 0 || n_rows <= 0) return;
    auto& q = get_sycl_queue();
    constexpr std::size_t SG = 16;
    constexpr std::size_t ROWS_PER_WG = 8;
    const std::size_t hc_dim = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
    const std::size_t num_groups = hc_dim / 32;
    const std::size_t num_wg = ceil_div(static_cast<std::size_t>(n_rows), ROWS_PER_WG);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<std::uint16_t, 1> slm_xn(hc_dim, h);
        h.parallel_for(sycl::nd_range<1>(num_wg * SG * ROWS_PER_WG, SG * ROWS_PER_WG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto grp = item.get_group();
            auto sg = item.get_sub_group();
            const std::size_t wg = item.get_group(0);
            const std::size_t tid = item.get_local_id(0);
            const std::size_t wg_size = SG * ROWS_PER_WG;
            auto* slm = reinterpret_cast<sycl::half*>(slm_xn.get_multi_ptr<sycl::access::decorated::no>().get());

            for (int s = 0; s < hc; ++s) {
                const float* xs = res_hc + static_cast<std::size_t>(s) * embd;
                float ss = 0.0f;
                for (int i = static_cast<int>(tid); i < embd; i += static_cast<int>(wg_size)) {
                    ss += xs[i] * xs[i];
                }
                ss = sycl::reduce_over_group(grp, ss, sycl::plus<float>());
                const float inv = 1.0f / sycl::sqrt(ss / static_cast<float>(embd) + eps);
                const float* ws = w_norm + static_cast<std::size_t>(s) * embd;
                float* yf = (wg == 0) ? (xn_f32 + static_cast<std::size_t>(s) * embd) : nullptr;
                for (int i = static_cast<int>(tid); i < embd; i += static_cast<int>(wg_size)) {
                    const float v = xs[i] * inv * ws[i];
                    if (yf) yf[i] = v;
                    slm[static_cast<std::size_t>(s) * embd + i] = static_cast<sycl::half>(v);
                }
            }
            sycl::group_barrier(grp);

            const std::size_t sg_id = sg.get_group_id()[0];
            const std::size_t slane = sg.get_local_id()[0];
            const std::size_t row = wg * ROWS_PER_WG + sg_id;
            if (row >= static_cast<std::size_t>(n_rows)) return;
            const std::uint32_t* row_p = wd_packed + row * num_groups * 4;
            const sycl::half* row_s = reinterpret_cast<const sycl::half*>(wd_scales) + row * num_groups;
            float sum = 0.0f;
            for (std::size_t g = slane; g < num_groups; g += SG) {
                const float sc = static_cast<float>(row_s[g]);
                const auto pw = *reinterpret_cast<const sycl::uint4*>(row_p + g * 4);
                const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(slm + g * 32);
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
            sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
            if (slane == 0) down_out[row] = sum;
        });
    });
}

// Fused HC down-post + up GEMV + final mix (replaces down_post + wu GEMV + mix_final).
// Each WG computes lo_f16[hc_lr] in its own SLM (512 B for Qwen4); WG 0 writes inject[hc].
// Each subgroup handles one output position i in [0..embd), loops s=0..hc-1 computing
// gate[s,i] = dot(wu[s*embd+i], lo), then writes mixed[i] / mixed_f16[i].
void kernel_hc_up_mix_q4_f32(const float* down_out, const float* xn_f32,
                             const std::uint32_t* wu_packed, const std::uint16_t* wu_scales,
                             float* inject, float* mixed, std::uint16_t* mixed_f16,
                             int hc, int embd, int hc_lr, bool has_inject) {
    if (hc <= 0 || embd <= 0 || hc_lr <= 0) return;
    auto& q = get_sycl_queue();
    constexpr std::size_t SG = 16;
    constexpr std::size_t SGS_PER_WG = 8;
    const std::size_t wg_size = SG * SGS_PER_WG;
    const std::size_t num_groups = static_cast<std::size_t>(hc_lr) / 32;
    const std::size_t num_wg = ceil_div(static_cast<std::size_t>(embd), SGS_PER_WG);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int n_total = hc_lr + (has_inject ? hc : 0);
    const std::size_t hc_lr_z = static_cast<std::size_t>(hc_lr);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<std::uint16_t, 1> slm_lo(hc_lr_z, h);
        h.parallel_for(sycl::nd_range<1>(num_wg * wg_size, wg_size),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto grp = item.get_group();
            auto sg = item.get_sub_group();
            const std::size_t wg = item.get_group(0);
            const std::size_t tid = item.get_local_id(0);
            auto* lo_slm = reinterpret_cast<sycl::half*>(slm_lo.get_multi_ptr<sycl::access::decorated::no>().get());

            // Every WG computes lo_f16[0..hc_lr-1] in SLM; WG 0 also emits inject[hc].
            for (int r = static_cast<int>(tid); r < n_total; r += static_cast<int>(wg_size)) {
                const float v = down_out[r] * inv_hc;
                if (r < hc_lr) {
                    lo_slm[r] = static_cast<sycl::half>(v / (1.0f + sycl::exp(-v)));
                } else if (wg == 0 && has_inject && inject) {
                    inject[r - hc_lr] = 2.0f / (1.0f + sycl::exp(-v));
                }
            }
            sycl::group_barrier(grp);

            const std::size_t sg_id = sg.get_group_id()[0];
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t i = wg * SGS_PER_WG + sg_id;
            if (i >= static_cast<std::size_t>(embd)) return;

            // Use all 16 lanes: when num_groups == 8 (hc_lr=256), assign 2 lanes per group
            // (each lane processes 16 of the 32 weights in the group = uint2 packed, 16 halves).
            float acc = 0.0f;
            if (num_groups == 8) {
                const std::size_t gidx = lane >> 1;      // 0..7
                const std::size_t half = lane & 1u;      // 0 or 1 (16 weights each)
                for (int s = 0; s < hc; ++s) {
                    const std::size_t row = static_cast<std::size_t>(s) * static_cast<std::size_t>(embd) + i;
                    const std::uint32_t* gp = wu_packed + (row * num_groups + gidx) * 4 + half * 2;
                    const float sc = static_cast<float>(reinterpret_cast<const sycl::half*>(wu_scales)[row * num_groups + gidx]);
                    const auto pw = *reinterpret_cast<const sycl::uint2*>(gp);
                    const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(lo_slm + gidx * 32 + half * 16);
                    const std::uint32_t p0 = pw.x();
                    const std::uint32_t p1 = pw.y();
                    const auto x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
                    const float a0 = static_cast<float>(x0[0]), a1 = static_cast<float>(x0[1]);
                    const float a2 = static_cast<float>(x0[2]), a3 = static_cast<float>(x0[3]);
                    const float a4 = static_cast<float>(x1[0]), a5 = static_cast<float>(x1[1]);
                    const float a6 = static_cast<float>(x1[2]), a7 = static_cast<float>(x1[3]);
                    const float b0 = static_cast<float>(x2[0]), b1 = static_cast<float>(x2[1]);
                    const float b2 = static_cast<float>(x2[2]), b3 = static_cast<float>(x2[3]);
                    const float b4 = static_cast<float>(x3[0]), b5 = static_cast<float>(x3[1]);
                    const float b6 = static_cast<float>(x3[2]), b7 = static_cast<float>(x3[3]);
                    const float xsum = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 +
                                       b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7;
                    const float gdot =
                        static_cast<float>((p0 >> 0) & 0xFu) * a0 +
                        static_cast<float>((p0 >> 4) & 0xFu) * a1 +
                        static_cast<float>((p0 >> 8) & 0xFu) * a2 +
                        static_cast<float>((p0 >> 12) & 0xFu) * a3 +
                        static_cast<float>((p0 >> 16) & 0xFu) * a4 +
                        static_cast<float>((p0 >> 20) & 0xFu) * a5 +
                        static_cast<float>((p0 >> 24) & 0xFu) * a6 +
                        static_cast<float>((p0 >> 28) & 0xFu) * a7 +
                        static_cast<float>((p1 >> 0) & 0xFu) * b0 +
                        static_cast<float>((p1 >> 4) & 0xFu) * b1 +
                        static_cast<float>((p1 >> 8) & 0xFu) * b2 +
                        static_cast<float>((p1 >> 12) & 0xFu) * b3 +
                        static_cast<float>((p1 >> 16) & 0xFu) * b4 +
                        static_cast<float>((p1 >> 20) & 0xFu) * b5 +
                        static_cast<float>((p1 >> 24) & 0xFu) * b6 +
                        static_cast<float>((p1 >> 28) & 0xFu) * b7;
                    float part = (gdot - 8.0f * xsum) * sc;
                    part = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                    if (lane == 0) {
                        const float xv_i = xn_f32[row];
                        acc += xv_i / (1.0f + sycl::exp(-part));
                    }
                }
            } else {
                for (int s = 0; s < hc; ++s) {
                    const std::size_t row = static_cast<std::size_t>(s) * static_cast<std::size_t>(embd) + i;
                    const std::uint32_t* row_p = wu_packed + row * num_groups * 4;
                    const sycl::half* row_s = reinterpret_cast<const sycl::half*>(wu_scales) + row * num_groups;
                    float sum = 0.0f;
                    for (std::size_t g = lane; g < num_groups; g += SG) {
                        const float sc = static_cast<float>(row_s[g]);
                        const auto pw = *reinterpret_cast<const sycl::uint4*>(row_p + g * 4);
                        const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(lo_slm + g * 32);
                        const std::uint32_t words[4] = {pw.x(), pw.y(), pw.z(), pw.w()};
                        float gdot = 0.0f, xsum = 0.0f;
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
                    sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
                    if (lane == 0) {
                        const float xv_i = xn_f32[row];
                        acc += xv_i / (1.0f + sycl::exp(-sum));
                    }
                }
            }
            if (lane == 0) {
                const float v = acc * inv_hc;
                if (mixed) mixed[i] = v;
                if (mixed_f16) reinterpret_cast<sycl::half*>(mixed_f16)[i] = static_cast<sycl::half>(v);
            }
        });
    });
}

// Fused MoE combine_share + HC residual combine.
// res_hc[s, i] += ((routed ? routed[i] : 0) + share * (shexp_down ? shexp_down[i] : 0)) * inject[s].
// Null-safe so it can also add a CPU-miss correction (routed only) without re-adding shexp.
void kernel_moe_combine_share_hc_f32(const float* routed, const float* shexp_down,
                                     const float* x, const float* gate_vec,
                                     float* res_hc, const float* inject,
                                     std::size_t embd, int hc) {
    if (embd == 0 || hc <= 0) return;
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
            const float r = routed ? routed[i] : 0.0f;
            const float sh = shexp_down ? (share * shexp_down[i]) : 0.0f;
            const float out_i = r + sh;
            for (int s = 0; s < hc; ++s) {
                res_hc[static_cast<std::size_t>(s) * embd + i] += out_i * inject[s];
            }
        }
    });
}

// GPU-side MoE router + LocalMaxxer bias + BMG-Q4 descriptor builder (single WG of 256 threads).
// Writes descriptors using ABSOLUTE USM addresses (supports both VRAM arena and pinned host
// spillover slots in the same kernel invocation, slot_base=nullptr), appends the shared-expert
// slot as a final descriptor with weight=share, and records missing experts in out_miss_ids.
void kernel_hc_wd_post_q4_f16(const std::uint16_t* xn_f16,
                              const std::uint32_t* wd_packed,
                              const std::uint16_t* wd_scales,
                              std::uint16_t* lo_f16,
                              float* inject,
                              int hc, int embd, int hc_lr, bool has_inject) {
    if (hc <= 0 || embd <= 0 || hc_lr <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t n_rows = static_cast<std::size_t>(hc_lr + (has_inject ? hc : 0));
    const std::size_t in_features = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
    const std::size_t num_groups = in_features / 32;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const auto* xh = reinterpret_cast<const sycl::half*>(xn_f16);
    const auto* scales_h = reinterpret_cast<const sycl::half*>(wd_scales);
    auto* lo = reinterpret_cast<sycl::half*>(lo_f16);
    constexpr std::size_t SG = 16;

    if ((n_rows % 2) == 0 && num_groups >= 64) {
        // High-occupancy intra-WG split-K: 1 WG per row-pair, K_SPLITS=4 SGs (64 threads/WG,
        // 520 SGs total for n_rows=260 vs 132 previously) sharing xh & xsum across row0/row0+1.
        constexpr std::size_t K_SPLITS = 8;
        constexpr std::size_t WG_SZ = SG * K_SPLITS;
        const std::size_t num_wg = n_rows / 2;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm(2 * K_SPLITS, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg * WG_SZ),
                                             sycl::range<1>(WG_SZ)),
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_id()[0];
                const std::size_t lane = sg.get_local_id()[0];
                const std::size_t tid = sg_id * SG + lane;
                const std::size_t row0 = item.get_group(0) * 2;
                const std::uint32_t* p0 = wd_packed + row0 * num_groups * 4;
                const sycl::half* s0 = scales_h + row0 * num_groups;
                const std::uint32_t* p1 = p0 + num_groups * 4;
                const sycl::half* s1 = s0 + num_groups;
                float sum0 = 0.0f, sum1 = 0.0f;
                #pragma unroll 2
                for (std::size_t g = tid; g < num_groups; g += WG_SZ) {
                    const float sc0 = static_cast<float>(s0[g]);
                    const float sc1 = static_cast<float>(s1[g]);
                    const auto pw0 = *reinterpret_cast<const sycl::uint4*>(p0 + g * 4);
                    const auto pw1 = *reinterpret_cast<const sycl::uint4*>(p1 + g * 4);
                    const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(xh + g * 32);
                    const std::uint32_t w0[4] = {pw0.x(), pw0.y(), pw0.z(), pw0.w()};
                    const std::uint32_t w1[4] = {pw1.x(), pw1.y(), pw1.z(), pw1.w()};
                    float d0 = 0.0f, d1 = 0.0f, xsum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const auto x0 = xv[w * 2];
                        const auto x1 = xv[w * 2 + 1];
                        const float xf0 = static_cast<float>(x0[0]), xf1 = static_cast<float>(x0[1]);
                        const float xf2 = static_cast<float>(x0[2]), xf3 = static_cast<float>(x0[3]);
                        const float xf4 = static_cast<float>(x1[0]), xf5 = static_cast<float>(x1[1]);
                        const float xf6 = static_cast<float>(x1[2]), xf7 = static_cast<float>(x1[3]);
                        xsum += xf0 + xf1 + xf2 + xf3 + xf4 + xf5 + xf6 + xf7;
                        const std::uint32_t a = w0[w], b = w1[w];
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
                    sm[sg_id] = sum0;
                    sm[K_SPLITS + sg_id] = sum1;
                }
                sycl::group_barrier(item.get_group());
                if (tid == 0) {
                    float t0 = 0.0f, t1 = 0.0f;
                    #pragma unroll
                    for (std::size_t s = 0; s < K_SPLITS; ++s) {
                        t0 += sm[s];
                        t1 += sm[K_SPLITS + s];
                    }
                    auto emit = [&](std::size_t r, float raw) {
                        const float v = raw * inv_hc;
                        if (static_cast<int>(r) < hc_lr) {
                            lo[r] = static_cast<sycl::half>(v / (1.0f + sycl::exp(-v)));
                        } else if (has_inject && inject) {
                            inject[static_cast<int>(r) - hc_lr] = 2.0f / (1.0f + sycl::exp(-v));
                        }
                    };
                    emit(row0, t0);
                    emit(row0 + 1, t1);
                }
            });
        });
    } else if ((n_rows % 2) == 0) {
        constexpr std::size_t PAIRS_PER_WG = 4; // 64 threads/WG, high WG count for n_rows=256..260
        const std::size_t num_pairs = n_rows / 2;
        const std::size_t num_wg = ceil_div(num_pairs, PAIRS_PER_WG);
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg * SG * PAIRS_PER_WG),
                                         sycl::range<1>(SG * PAIRS_PER_WG)),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t sg_id = sg.get_group_id()[0];
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t row0 = (item.get_group(0) * PAIRS_PER_WG + sg_id) * 2;
            if (row0 >= n_rows) return;
            const std::uint32_t* p0 = wd_packed + row0 * num_groups * 4;
            const sycl::half* s0 = scales_h + row0 * num_groups;
            const std::uint32_t* p1 = p0 + num_groups * 4;
            const sycl::half* s1 = s0 + num_groups;
            float sum0 = 0.0f, sum1 = 0.0f;
            #pragma unroll 2
            for (std::size_t g = lane; g < num_groups; g += SG) {
                const float sc0 = static_cast<float>(s0[g]);
                const float sc1 = static_cast<float>(s1[g]);
                const auto pw0 = *reinterpret_cast<const sycl::uint4*>(p0 + g * 4);
                const auto pw1 = *reinterpret_cast<const sycl::uint4*>(p1 + g * 4);
                const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(xh + g * 32);
                const std::uint32_t w0[4] = {pw0.x(), pw0.y(), pw0.z(), pw0.w()};
                const std::uint32_t w1[4] = {pw1.x(), pw1.y(), pw1.z(), pw1.w()};
                float d0 = 0.0f, d1 = 0.0f, xsum = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const auto x0 = xv[w * 2];
                    const auto x1 = xv[w * 2 + 1];
                    const float xf0 = static_cast<float>(x0[0]), xf1 = static_cast<float>(x0[1]);
                    const float xf2 = static_cast<float>(x0[2]), xf3 = static_cast<float>(x0[3]);
                    const float xf4 = static_cast<float>(x1[0]), xf5 = static_cast<float>(x1[1]);
                    const float xf6 = static_cast<float>(x1[2]), xf7 = static_cast<float>(x1[3]);
                    xsum += xf0 + xf1 + xf2 + xf3 + xf4 + xf5 + xf6 + xf7;
                    const std::uint32_t a = w0[w], b = w1[w];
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
                auto emit = [&](std::size_t r, float raw) {
                    const float v = raw * inv_hc;
                    if (static_cast<int>(r) < hc_lr) {
                        lo[r] = static_cast<sycl::half>(v / (1.0f + sycl::exp(-v)));
                    } else if (has_inject && inject) {
                        inject[static_cast<int>(r) - hc_lr] = 2.0f / (1.0f + sycl::exp(-v));
                    }
                };
                emit(row0, sum0);
                emit(row0 + 1, sum1);
            }
        });
    } else {
        constexpr std::size_t ROWS_PER_WG = 8;
        const std::size_t num_wg = ceil_div(n_rows, ROWS_PER_WG);
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg * SG * ROWS_PER_WG),
                                         sycl::range<1>(SG * ROWS_PER_WG)),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t row = item.get_group(0) * ROWS_PER_WG + sg.get_group_id()[0];
            if (row >= n_rows) return;
            float sum = bmgq4_row_dot_dev(wd_packed + row * num_groups * 4,
                                          scales_h + row * num_groups, xh, in_features, lane, SG);
            sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
            if (lane == 0) {
                const float v = sum * inv_hc;
                if (static_cast<int>(row) < hc_lr) {
                    lo[row] = static_cast<sycl::half>(v / (1.0f + sycl::exp(-v)));
                } else if (has_inject && inject) {
                    inject[static_cast<int>(row) - hc_lr] = 2.0f / (1.0f + sycl::exp(-v));
                }
            }
        });
    }
}

void kernel_hc_wu_mix_q4_f16(const std::uint16_t* lo_f16,
                             const float* xn_f32,
                             const std::uint32_t* wu_packed,
                             const std::uint16_t* wu_scales,
                             float* mixed,
                             std::uint16_t* mixed_f16,
                             int hc, int embd, int hc_lr) {
    if (hc <= 0 || embd <= 0 || hc_lr <= 0) return;
    auto& q = get_sycl_queue();
    constexpr std::size_t SG = 16;
    constexpr std::size_t SGS_PER_WG = 8;
    const std::size_t wg_size = SG * SGS_PER_WG;
    const std::size_t num_groups = static_cast<std::size_t>(hc_lr) / 32;
    const std::size_t num_wg = ceil_div(static_cast<std::size_t>(embd), SGS_PER_WG);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const auto* lo_h = reinterpret_cast<const sycl::half*>(lo_f16);
    const auto* scales_h = reinterpret_cast<const sycl::half*>(wu_scales);
    auto* out16 = reinterpret_cast<sycl::half*>(mixed_f16);

    if (num_groups == 8 && (embd % 2) == 0) {
        // Fast zero-SLM, zero-barrier path for hc_lr=256 with ROWS_PER_SG=2:
        // keep lo_f16 in registers across all hc streams and both consecutive output columns.
        constexpr std::size_t PAIRS_PER_WG = 8;
        const std::size_t half_embd = static_cast<std::size_t>(embd) / 2;
        const std::size_t num_wg_pairs = ceil_div(half_embd, PAIRS_PER_WG);
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg_pairs * wg_size), sycl::range<1>(wg_size)),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t i0 = (item.get_group(0) * PAIRS_PER_WG + sg.get_group_id()[0]) * 2;
            if (i0 >= static_cast<std::size_t>(embd)) return;
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t gidx = lane >> 1;  // 0..7
            const std::size_t half = lane & 1u;  // 0 or 1 (16 weights each)
            const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(lo_h + gidx * 32 + half * 16);
            const auto x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
            const float a0 = static_cast<float>(x0[0]), a1 = static_cast<float>(x0[1]);
            const float a2 = static_cast<float>(x0[2]), a3 = static_cast<float>(x0[3]);
            const float a4 = static_cast<float>(x1[0]), a5 = static_cast<float>(x1[1]);
            const float a6 = static_cast<float>(x1[2]), a7 = static_cast<float>(x1[3]);
            const float b0 = static_cast<float>(x2[0]), b1 = static_cast<float>(x2[1]);
            const float b2 = static_cast<float>(x2[2]), b3 = static_cast<float>(x2[3]);
            const float b4 = static_cast<float>(x3[0]), b5 = static_cast<float>(x3[1]);
            const float b6 = static_cast<float>(x3[2]), b7 = static_cast<float>(x3[3]);
            const float xsum8 = 8.0f * (a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 +
                                        b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7);
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            for (int s = 0; s < hc; ++s) {
                const std::size_t row0 = static_cast<std::size_t>(s) * static_cast<std::size_t>(embd) + i0;
                const std::size_t row1 = row0 + 1;
                const auto pw0 = *reinterpret_cast<const sycl::uint2*>(wu_packed + (row0 * 8 + gidx) * 4 + half * 2);
                const auto pw1 = *reinterpret_cast<const sycl::uint2*>(wu_packed + (row1 * 8 + gidx) * 4 + half * 2);
                const float sc0 = static_cast<float>(scales_h[row0 * 8 + gidx]);
                const float sc1 = static_cast<float>(scales_h[row1 * 8 + gidx]);
                const std::uint32_t p00 = pw0.x(), p01 = pw0.y();
                const std::uint32_t p10 = pw1.x(), p11 = pw1.y();
                const float gdot0 =
                    static_cast<float>((p00 >> 0) & 0xFu) * a0 +
                    static_cast<float>((p00 >> 4) & 0xFu) * a1 +
                    static_cast<float>((p00 >> 8) & 0xFu) * a2 +
                    static_cast<float>((p00 >> 12) & 0xFu) * a3 +
                    static_cast<float>((p00 >> 16) & 0xFu) * a4 +
                    static_cast<float>((p00 >> 20) & 0xFu) * a5 +
                    static_cast<float>((p00 >> 24) & 0xFu) * a6 +
                    static_cast<float>((p00 >> 28) & 0xFu) * a7 +
                    static_cast<float>((p01 >> 0) & 0xFu) * b0 +
                    static_cast<float>((p01 >> 4) & 0xFu) * b1 +
                    static_cast<float>((p01 >> 8) & 0xFu) * b2 +
                    static_cast<float>((p01 >> 12) & 0xFu) * b3 +
                    static_cast<float>((p01 >> 16) & 0xFu) * b4 +
                    static_cast<float>((p01 >> 20) & 0xFu) * b5 +
                    static_cast<float>((p01 >> 24) & 0xFu) * b6 +
                    static_cast<float>((p01 >> 28) & 0xFu) * b7;
                const float gdot1 =
                    static_cast<float>((p10 >> 0) & 0xFu) * a0 +
                    static_cast<float>((p10 >> 4) & 0xFu) * a1 +
                    static_cast<float>((p10 >> 8) & 0xFu) * a2 +
                    static_cast<float>((p10 >> 12) & 0xFu) * a3 +
                    static_cast<float>((p10 >> 16) & 0xFu) * a4 +
                    static_cast<float>((p10 >> 20) & 0xFu) * a5 +
                    static_cast<float>((p10 >> 24) & 0xFu) * a6 +
                    static_cast<float>((p10 >> 28) & 0xFu) * a7 +
                    static_cast<float>((p11 >> 0) & 0xFu) * b0 +
                    static_cast<float>((p11 >> 4) & 0xFu) * b1 +
                    static_cast<float>((p11 >> 8) & 0xFu) * b2 +
                    static_cast<float>((p11 >> 12) & 0xFu) * b3 +
                    static_cast<float>((p11 >> 16) & 0xFu) * b4 +
                    static_cast<float>((p11 >> 20) & 0xFu) * b5 +
                    static_cast<float>((p11 >> 24) & 0xFu) * b6 +
                    static_cast<float>((p11 >> 28) & 0xFu) * b7;
                const float gate0 = sycl::reduce_over_group(sg, (gdot0 - xsum8) * sc0, sycl::plus<float>());
                const float gate1 = sycl::reduce_over_group(sg, (gdot1 - xsum8) * sc1, sycl::plus<float>());
                if (lane == 0) {
                    const float sig0 = 1.0f / (1.0f + sycl::exp(-gate0));
                    const float sig1 = 1.0f / (1.0f + sycl::exp(-gate1));
                    acc0 += xn_f32[row0] * sig0;
                    acc1 += xn_f32[row1] * sig1;
                }
            }
            if (lane == 0) {
                const float v0 = acc0 * inv_hc;
                const float v1 = acc1 * inv_hc;
                if (mixed) {
                    mixed[i0] = v0;
                    mixed[i0 + 1] = v1;
                }
                out16[i0] = static_cast<sycl::half>(v0);
                out16[i0 + 1] = static_cast<sycl::half>(v1);
            }
        });
    } else {
        // General fallback for arbitrary hc_lr (e.g., hc_lr=32 in TinyDims unit tests).
        const std::size_t cols = static_cast<std::size_t>(hc_lr);
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg * wg_size), sycl::range<1>(wg_size)),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t i = item.get_group(0) * SGS_PER_WG + sg.get_group_id()[0];
            if (i >= static_cast<std::size_t>(embd)) return;
            const std::size_t lane = sg.get_local_id()[0];
            float acc = 0.0f;
            for (int s = 0; s < hc; ++s) {
                const std::size_t row = static_cast<std::size_t>(s) * static_cast<std::size_t>(embd) + i;
                float gate = bmgq4_row_dot_dev(wu_packed + row * num_groups * 4,
                                               scales_h + row * num_groups, lo_h, cols, lane, SG);
                gate = sycl::reduce_over_group(sg, gate, sycl::plus<float>());
                if (lane == 0) {
                    const float sig = 1.0f / (1.0f + sycl::exp(-gate));
                    acc += xn_f32[row] * sig;
                }
            }
            if (lane == 0) {
                const float v = acc * inv_hc;
                if (mixed) mixed[i] = v;
                out16[i] = static_cast<sycl::half>(v);
            }
        });
    }
}

void kernel_moe_router_topk_desc(const float* logits,
                                 const std::uint32_t* slot_table,
                                 const float* x_f32,
                                 const float* gate_inp,
                                 std::uint32_t* desc_out,
                                 std::uint32_t* out_meta,
                                 std::uint32_t* out_sel_ids,
                                 std::uint32_t* out_miss_ids,
                                 float* out_miss_w,
                                 std::uint64_t vram_arena_base,
                                 std::uint64_t spill_base,
                                 std::uint64_t layer_base_off,
                                 std::uint64_t slot_size,
                                 std::uint64_t spill_slot_size,
                                 std::uint64_t g_off, std::uint64_t g_pb,
                                 std::uint64_t u_off, std::uint64_t u_pb,
                                 std::uint64_t d_off, std::uint64_t d_pb,
                                 std::uint64_t sh_gp, std::uint64_t sh_gs,
                                 std::uint64_t sh_up, std::uint64_t sh_us,
                                 std::uint64_t sh_dp, std::uint64_t sh_ds,
                                 float lam, int prot,
                                 std::uint32_t n_exp, std::uint32_t n_used, int embd,
                                 std::uint32_t* miss_flag_host, std::uint32_t* meta_host_out,
                                 std::uint64_t q3_layer_base_off, std::uint64_t q3_slot_size,
                                 std::uint64_t q3_g_off, std::uint64_t q3_g_pb,
                                 std::uint64_t q3_u_off, std::uint64_t q3_u_pb,
                                 std::uint64_t q3_d_off, std::uint64_t q3_d_pb,
                                 std::uint64_t q2_layer_base_off, std::uint64_t q2_slot_size,
                                 std::uint64_t q2_g_off, std::uint64_t q2_g_pb,
                                 std::uint64_t q2_u_off, std::uint64_t q2_u_pb,
                                 std::uint64_t q2_d_off, std::uint64_t q2_d_pb) {
    if (n_exp == 0 || n_used == 0) return;
    auto& q = get_sycl_queue();
    constexpr std::size_t WG = 256;
    const std::uint32_t nf_cap = n_used <= 16 ? n_used : 16;
    if (n_exp > WG) {
        // General fallback for n_exp > 256 (not used by Qwen4): single-thread scan.
        q.parallel_for(sycl::range<1>(1), [=](sycl::id<1>) {
            float mx = -1e30f;
            for (std::uint32_t e = 0; e < n_exp; ++e) mx = sycl::fmax(mx, logits[e]);
            float se = 0.0f;
            float lo = 1e30f, hi = -1e30f;
            for (std::uint32_t e = 0; e < n_exp; ++e) {
                const float pv = sycl::exp(logits[e] - mx);
                se += pv;
                lo = sycl::fmin(lo, pv);
                hi = sycl::fmax(hi, pv);
            }
            const float inv_se = se > 0.0f ? (1.0f / se) : 0.0f;
            const std::uint32_t keep = (lam > 0.0f && n_used > 1 &&
                                        static_cast<std::uint32_t>(prot) < n_used && hi > lo)
                ? static_cast<std::uint32_t>(prot) : n_used;
            const float bias = (lam > 0.0f && keep < n_used && hi > lo) ? (lam * (hi - lo)) : 0.0f;
            float wsum = 0.0f;
            std::uint32_t n_gpu = 0, n_miss = 0;
            auto put64 = [&](std::uint32_t* d, int at, std::uint64_t v) {
                d[at] = static_cast<std::uint32_t>(v & 0xFFFFFFFFu);
                d[at + 1] = static_cast<std::uint32_t>(v >> 32);
            };
            const float share = [&]() {
                if (!gate_inp || !x_f32) return 1.0f;
                float d = 0.0f;
                for (int k = 0; k < embd; ++k) d += x_f32[k] * gate_inp[k];
                return 1.0f / (1.0f + sycl::exp(-d));
            }();
            // Select top-nf_cap and collect weights.
            std::uint32_t sel[16];
            float wts[16];
            std::uint8_t used[256] = {};
            // (fallback path omitted for >256 experts)
            (void)used;
            for (std::uint32_t k = 0; k < nf_cap && k < 16; ++k) { sel[k] = 0; wts[k] = 0.0f; }
            for (std::uint32_t k = 0; k < nf_cap && k < 16; ++k) {
                int best = -1;
                float bv = -1e30f;
                for (std::uint32_t e = 0; e < n_exp; ++e) {
                    bool skip = false;
                    for (std::uint32_t j = 0; j < k; ++j) if (sel[j] == e) skip = true;
                    if (skip) continue;
                    const float raw = sycl::exp(logits[e] - mx);
                    float bonus = 0.0f;
                    if (k >= keep) {
                        const std::uint32_t sl = slot_table[e];
                        const int rk = (sl == 0xFFFFFFFFu) ? 0 : ((sl & 0x80000000u) ? 1 : 2);
                        bonus = (rk == 2) ? bias : ((rk == 1) ? 0.35f * bias : 0.0f);
                    }
                    const float sc = raw + bonus;
                    if (sc > bv) { bv = sc; best = static_cast<int>(e); }
                }
                sel[k] = static_cast<std::uint32_t>(best >= 0 ? best : 0);
            }
            for (std::uint32_t k = 0; k < nf_cap && k < 16; ++k) wsum += sycl::exp(logits[sel[k]] - mx) * inv_se;
            const float inv_w = wsum > 0.0f ? (1.0f / wsum) : 1.0f;
            for (std::uint32_t k = 0; k < nf_cap && k < 16; ++k) {
                const std::uint32_t e = sel[k];
                const float w = sycl::exp(logits[e] - mx) * inv_se * inv_w;
                wts[k] = w;
                if (out_sel_ids) out_sel_ids[k] = e;
                const std::uint32_t sl = slot_table[e];
                                if (sl != 0xFFFFFFFFu) {
                                    std::uint32_t* d = desc_out + n_gpu * 16;
                                    const bool is_spill = (sl & 0x80000000u) != 0;
                                    const bool is_q3 = !is_spill && ((sl & 0x40000000u) != 0);
                                    const bool is_q2 = !is_q3 && ((sl & 0x20000000u) != 0);
                                    if (is_q3) {
                                        const std::uint64_t sbase = vram_arena_base + q3_layer_base_off +
                                            static_cast<std::uint64_t>(sl & 0x3FFFFFFFu) * q3_slot_size;
                                        put64(d, 0, sbase + q3_g_off); put64(d, 2, sbase + q3_g_off + q3_g_pb);
                                        put64(d, 4, sbase + q3_u_off); put64(d, 6, sbase + q3_u_off + q3_u_pb);
                                        put64(d, 8, sbase + q3_d_off); put64(d, 10, sbase + q3_d_off + q3_d_pb);
                                        d[12] = e; d[13] = sycl::bit_cast<std::uint32_t>(w); d[14] = 1u; d[15] = 0;
                                    } else if (is_q2) {
                                        const std::uint64_t sbase = is_spill
                                            ? (spill_base + static_cast<std::uint64_t>(sl & 0x1FFFFFFFu) * spill_slot_size)
                                            : (vram_arena_base + q2_layer_base_off +
                                               static_cast<std::uint64_t>(sl & 0x1FFFFFFFu) * q2_slot_size);
                                        put64(d, 0, sbase + q2_g_off); put64(d, 2, sbase + q2_g_off + q2_g_pb);
                                        put64(d, 4, sbase + q2_u_off); put64(d, 6, sbase + q2_u_off + q2_u_pb);
                                        put64(d, 8, sbase + q2_d_off); put64(d, 10, sbase + q2_d_off + q2_d_pb);
                                        d[12] = e; d[13] = sycl::bit_cast<std::uint32_t>(w); d[14] = 2u; d[15] = 0;
                                    } else {
                                        const std::uint64_t sbase = is_spill
                                            ? (spill_base + static_cast<std::uint64_t>(sl & 0x7FFFFFFFu) * spill_slot_size)
                                            : (vram_arena_base + layer_base_off + static_cast<std::uint64_t>(sl) * slot_size);
                                        put64(d, 0, sbase + g_off); put64(d, 2, sbase + g_off + g_pb);
                                        put64(d, 4, sbase + u_off); put64(d, 6, sbase + u_off + u_pb);
                                        put64(d, 8, sbase + d_off); put64(d, 10, sbase + d_off + d_pb);
                                        d[12] = e; d[13] = sycl::bit_cast<std::uint32_t>(w); d[14] = 0; d[15] = 0;
                                    }
                                    ++n_gpu;
                } else {
                    if (out_miss_ids) out_miss_ids[n_miss] = e;
                    if (out_miss_w) out_miss_w[n_miss] = w;
                    ++n_miss;
                }
            }
            {
                std::uint32_t* d = desc_out + n_gpu * 16;
                put64(d, 0, sh_gp); put64(d, 2, sh_gs);
                put64(d, 4, sh_up); put64(d, 6, sh_us);
                put64(d, 8, sh_dp); put64(d, 10, sh_ds);
                d[12] = 0xFFFFFFFEu; d[13] = sycl::bit_cast<std::uint32_t>(share); d[14] = 0; d[15] = 0;
            }
            out_meta[0] = n_gpu + 1; out_meta[1] = n_miss; out_meta[2] = n_gpu; out_meta[3] = n_used;
            if (miss_flag_host && n_miss > 0) *miss_flag_host = 1u;
            if (meta_host_out) {
                meta_host_out[0] = n_gpu + 1; meta_host_out[1] = n_miss;
                meta_host_out[2] = n_gpu; meta_host_out[3] = n_used;
            }
        });
        return;
    }

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_p(WG, h);
        sycl::local_accessor<std::uint8_t, 1> sm_res(WG, h); // 2=VRAM, 1=spill, 0=miss
        sycl::local_accessor<std::uint32_t, 1> sm_sel(16, h);
        h.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> item) {
            auto grp = item.get_group();
            const std::size_t tid = item.get_local_id(0);
            const std::uint32_t e0 = static_cast<std::uint32_t>(tid);
            const bool valid = e0 < n_exp;
            const float lv = valid ? logits[e0] : -1e30f;
            const std::uint32_t sl0 = valid ? slot_table[e0] : 0xFFFFFFFFu;
            sm_res[tid] = valid ? ((sl0 == 0xFFFFFFFFu) ? 0u : ((sl0 & 0x80000000u) ? 1u : 2u)) : 0u;
            const float mx = sycl::reduce_over_group(grp, lv, sycl::maximum<float>());
            const float pv = valid ? sycl::exp(lv - mx) : 0.0f;
            sm_p[tid] = pv;
            const float total_se = sycl::reduce_over_group(grp, pv, sycl::plus<float>());
            const float total_lo = sycl::reduce_over_group(grp, valid ? pv : 1e30f, sycl::minimum<float>());
            const float total_hi = sycl::reduce_over_group(grp, valid ? pv : -1e30f, sycl::maximum<float>());

            float sg_dot = 0.0f;
            if (gate_inp && x_f32) {
                for (int k = static_cast<int>(tid); k < embd; k += static_cast<int>(WG)) {
                    sg_dot += x_f32[k] * gate_inp[k];
                }
                sg_dot = sycl::reduce_over_group(grp, sg_dot, sycl::plus<float>());
            }
            const float share = (gate_inp && x_f32) ? (1.0f / (1.0f + sycl::exp(-sg_dot))) : 1.0f;

            const float inv_se = total_se > 0.0f ? (1.0f / total_se) : 0.0f;
            const std::uint32_t keep = (lam > 0.0f && n_used > 1 &&
                                        static_cast<std::uint32_t>(prot) < n_used &&
                                        total_hi > total_lo)
                ? static_cast<std::uint32_t>(prot) : n_used;
            const float bias = (lam > 0.0f && keep < n_used && total_hi > total_lo)
                ? (lam * (total_hi - total_lo)) : 0.0f;
            const std::uint8_t rk = sm_res[tid];

            // Parallel top-k: single packed u64 max reduction per k (halves WG barriers).
            bool used = false;
            for (std::uint32_t k = 0; k < nf_cap; ++k) {
                float sc = -1e30f;
                if (valid && !used) {
                    sc = pv;
                    if (k >= keep) {
                        sc += (rk == 2u) ? bias : ((rk == 1u) ? (0.35f * bias) : 0.0f);
                    }
                }
                const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(sc);
                const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                const std::uint64_t key = (static_cast<std::uint64_t>(ord) << 32) | (0xFFFFFFFFu - e0);
                const std::uint64_t gkey = sycl::reduce_over_group(grp, key, sycl::maximum<std::uint64_t>());
                const int best = static_cast<int>(0xFFFFFFFFu - static_cast<std::uint32_t>(gkey & 0xFFFFFFFFull));
                if (tid == 0) sm_sel[k] = static_cast<std::uint32_t>(best);
                if (static_cast<int>(e0) == best) used = true;
            }
            sycl::group_barrier(grp);

            // Thread 0 writes compact descriptors and metadata (no private-memory arrays).
            if (tid == 0) {
                float wsum = 0.0f;
                for (std::uint32_t k = 0; k < nf_cap; ++k) {
                    wsum += sm_p[sm_sel[k]] * inv_se;
                }
                const float inv_w = wsum > 0.0f ? (1.0f / wsum) : 1.0f;
                std::uint32_t n_gpu = 0, n_miss = 0;
                auto put64 = [&](std::uint32_t* d, int at, std::uint64_t v) {
                    d[at] = static_cast<std::uint32_t>(v & 0xFFFFFFFFu);
                    d[at + 1] = static_cast<std::uint32_t>(v >> 32);
                };
                for (std::uint32_t k = 0; k < nf_cap; ++k) {
                    const std::uint32_t e = sm_sel[k];
                    const float w = sm_p[e] * inv_se * inv_w;
                    if (out_sel_ids) out_sel_ids[k] = e;
                        const std::uint32_t sl = slot_table[e];
                        if (sl != 0xFFFFFFFFu) {
                            std::uint32_t* d = desc_out + n_gpu * 16;
                            const bool is_spill = (sl & 0x80000000u) != 0;
                            const bool is_q3 = !is_spill && ((sl & 0x40000000u) != 0);
                            const bool is_q2 = !is_q3 && ((sl & 0x20000000u) != 0);
                            if (is_q3) {
                                const std::uint64_t sbase = vram_arena_base + q3_layer_base_off +
                                    static_cast<std::uint64_t>(sl & 0x3FFFFFFFu) * q3_slot_size;
                                put64(d, 0, sbase + q3_g_off); put64(d, 2, sbase + q3_g_off + q3_g_pb);
                                put64(d, 4, sbase + q3_u_off); put64(d, 6, sbase + q3_u_off + q3_u_pb);
                                put64(d, 8, sbase + q3_d_off); put64(d, 10, sbase + q3_d_off + q3_d_pb);
                                d[12] = e;
                                d[13] = sycl::bit_cast<std::uint32_t>(w);
                                d[14] = 1u; d[15] = 0;
                            } else if (is_q2) {
                                const std::uint64_t sbase = is_spill
                                    ? (spill_base + static_cast<std::uint64_t>(sl & 0x1FFFFFFFu) * spill_slot_size)
                                    : (vram_arena_base + q2_layer_base_off +
                                       static_cast<std::uint64_t>(sl & 0x1FFFFFFFu) * q2_slot_size);
                                put64(d, 0, sbase + q2_g_off); put64(d, 2, sbase + q2_g_off + q2_g_pb);
                                put64(d, 4, sbase + q2_u_off); put64(d, 6, sbase + q2_u_off + q2_u_pb);
                                put64(d, 8, sbase + q2_d_off); put64(d, 10, sbase + q2_d_off + q2_d_pb);
                                d[12] = e;
                                d[13] = sycl::bit_cast<std::uint32_t>(w);
                                d[14] = 2u; d[15] = 0;
                            } else {
                            const std::uint64_t sbase = is_spill
                                ? (spill_base + static_cast<std::uint64_t>(sl & 0x7FFFFFFFu) * spill_slot_size)
                                : (vram_arena_base + layer_base_off + static_cast<std::uint64_t>(sl) * slot_size);
                            put64(d, 0, sbase + g_off); put64(d, 2, sbase + g_off + g_pb);
                            put64(d, 4, sbase + u_off); put64(d, 6, sbase + u_off + u_pb);
                            put64(d, 8, sbase + d_off); put64(d, 10, sbase + d_off + d_pb);
                            d[12] = e;
                            d[13] = sycl::bit_cast<std::uint32_t>(w);
                            d[14] = 0; d[15] = 0;
                        }
                        ++n_gpu;
                    } else {
                        if (out_miss_ids) out_miss_ids[n_miss] = e;
                        if (out_miss_w) out_miss_w[n_miss] = w;
                        ++n_miss;
                    }
                }
                // Append shared expert descriptor at index n_gpu.
                {
                    std::uint32_t* d = desc_out + n_gpu * 16;
                    put64(d, 0, sh_gp); put64(d, 2, sh_gs);
                    put64(d, 4, sh_up); put64(d, 6, sh_us);
                    put64(d, 8, sh_dp); put64(d, 10, sh_ds);
                    d[12] = 0xFFFFFFFEu;
                    d[13] = sycl::bit_cast<std::uint32_t>(share);
                    d[14] = 0; d[15] = 0;
                }
                out_meta[0] = n_gpu + 1;
                out_meta[1] = n_miss;
                out_meta[2] = n_gpu;
                out_meta[3] = n_used;
                if (miss_flag_host && n_miss > 0) *miss_flag_host = 1u;
                if (meta_host_out) {
                    meta_host_out[0] = n_gpu + 1;
                    meta_host_out[1] = n_miss;
                    meta_host_out[2] = n_gpu;
                    meta_host_out[3] = n_used;
                }
            }
        });
    });
}

// Dynamic-count BMG-Q4 MoE kernel (routed + shared expert), directly writing into
// res_hc[s*embd + r] += acc * inject[s]. Eliminates intermediate routed/out buffers and
// combine + hc_combine launches. Descriptors use absolute addresses; `n_exp_dev[0]` is
// capped to `max_exp` (which includes the shared expert slot) and `is_shexp` is marked by
// expert id 0xFFFFFFFEu (its activation is kept separate and combined via n_routed).
namespace {
double* g_moe_p1_ms_sink = nullptr;
double* g_moe_p2_ms_sink = nullptr;
} // namespace

void set_moe_dyn_hc_subprofile_sinks(double* p1_ms_acc, double* p2_ms_acc) {
    g_moe_p1_ms_sink = p1_ms_acc;
    g_moe_p2_ms_sink = p2_ms_acc;
}

void kernel_moe_bmg_q4_f16_dyn_hc(const std::uint16_t* x_f16,
                                  const std::uint8_t* slot_base,
                                  const std::uint32_t* desc,
                                  const std::uint32_t* n_exp_dev,
                                  float* res_hc,
                                  const float* inject,
                                  std::size_t max_exp, std::size_t embd, std::size_t ffn,
                                  int hc) {
    if (max_exp == 0 || embd == 0 || ffn == 0 || hc <= 0) return;
    auto& q = get_sycl_queue();
    const bool do_prof = (g_moe_p1_ms_sink != nullptr && g_moe_p2_ms_sink != nullptr);
    std::chrono::high_resolution_clock::time_point tp0, tp1, tp2;
    if (do_prof) {
        q.wait();
        tp0 = std::chrono::high_resolution_clock::now();
    }
    const sycl::half* xh = reinterpret_cast<const sycl::half*>(x_f16);
    const std::size_t ng_e = embd / 32;
    const std::size_t ng_f = ffn / 32;
    const std::size_t ne_cap = max_exp; // includes shared expert at last slot
    sycl::half* act = static_cast<sycl::half*>(get_sycl_scratch(ne_cap * ffn * sizeof(sycl::half)));

    // Phase 1: ROWS_PER_SG=2 fusing gate[r0..r0+1] + up[r0..r0+1] (shares xh & xsum across 4 rows),
    // writing FP16 act scratch to halve Phase 2 act bandwidth.
    if ((ffn % 2) == 0) {
        const std::size_t half_ffn = ffn / 2;
        const std::size_t total_pairs = ne_cap * half_ffn;
        constexpr std::size_t SG = 16;
        constexpr std::size_t PAIRS_PER_WG = 8;
        const std::size_t num_wg = ceil_div(total_pairs, PAIRS_PER_WG);
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg * SG * PAIRS_PER_WG),
                                         sycl::range<1>(SG * PAIRS_PER_WG)),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t pair = item.get_group(0) * PAIRS_PER_WG + sg.get_group_id()[0];
            const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
            if (pair >= ne * half_ffn) return;
            const std::size_t ei = pair / half_ffn;
            const std::size_t r0 = (pair % half_ffn) * 2;
            const std::uint32_t* d = desc + ei * 16;
            const std::uint64_t pg = static_cast<std::uint64_t>(d[0]) | (static_cast<std::uint64_t>(d[1]) << 32);
            const std::uint64_t psg = static_cast<std::uint64_t>(d[2]) | (static_cast<std::uint64_t>(d[3]) << 32);
            const std::uint64_t pu = static_cast<std::uint64_t>(d[4]) | (static_cast<std::uint64_t>(d[5]) << 32);
            const std::uint64_t psu = static_cast<std::uint64_t>(d[6]) | (static_cast<std::uint64_t>(d[7]) << 32);
            const std::uint32_t qfmt = (d[14] & 3u) != 0 ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
            const auto* gsc0 = reinterpret_cast<const sycl::half*>(slot_base + psg) + r0 * ng_e;
            const auto* gsc1 = gsc0 + ng_e;
            const auto* usc0 = reinterpret_cast<const sycl::half*>(slot_base + psu) + r0 * ng_e;
            const auto* usc1 = usc0 + ng_e;
            float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
            if (qfmt == 1u) {
                const auto* gpack0 = reinterpret_cast<const std::uint32_t*>(slot_base + pg) + r0 * ng_e * 3;
                const auto* gpack1 = gpack0 + ng_e * 3;
                const auto* upack0 = reinterpret_cast<const std::uint32_t*>(slot_base + pu) + r0 * ng_e * 3;
                const auto* upack1 = upack0 + ng_e * 3;
                for (std::size_t g = lane; g < ng_e; g += SG) {
                    const sycl::half* xg = xh + g * 32;
                    sg0 += bmgq3_group32_dot_f16(gpack0 + g * 3, static_cast<float>(gsc0[g]), xg);
                    sg1 += bmgq3_group32_dot_f16(gpack1 + g * 3, static_cast<float>(gsc1[g]), xg);
                    su0 += bmgq3_group32_dot_f16(upack0 + g * 3, static_cast<float>(usc0[g]), xg);
                    su1 += bmgq3_group32_dot_f16(upack1 + g * 3, static_cast<float>(usc1[g]), xg);
                }
            } else if (qfmt == 2u) {
                const auto* gpack0 = reinterpret_cast<const std::uint32_t*>(slot_base + pg) + r0 * ng_e * 2;
                const auto* gpack1 = gpack0 + ng_e * 2;
                const auto* upack0 = reinterpret_cast<const std::uint32_t*>(slot_base + pu) + r0 * ng_e * 2;
                const auto* upack1 = upack0 + ng_e * 2;
                for (std::size_t g = lane; g < ng_e; g += SG) {
                    const sycl::half* xg = xh + g * 32;
                    sg0 += bmgq2_group32_dot_f16(gpack0 + g * 2, static_cast<float>(gsc0[g]), xg);
                    sg1 += bmgq2_group32_dot_f16(gpack1 + g * 2, static_cast<float>(gsc1[g]), xg);
                    su0 += bmgq2_group32_dot_f16(upack0 + g * 2, static_cast<float>(usc0[g]), xg);
                    su1 += bmgq2_group32_dot_f16(upack1 + g * 2, static_cast<float>(usc1[g]), xg);
                }
            } else {
                const auto* gpack0 = reinterpret_cast<const std::uint32_t*>(slot_base + pg) + r0 * ng_e * 4;
                const auto* gpack1 = gpack0 + ng_e * 4;
                const auto* upack0 = reinterpret_cast<const std::uint32_t*>(slot_base + pu) + r0 * ng_e * 4;
                const auto* upack1 = upack0 + ng_e * 4;
                #pragma unroll 2
                for (std::size_t g = lane; g < ng_e; g += SG) {
                    const float sc_g0 = static_cast<float>(gsc0[g]);
                    const float sc_g1 = static_cast<float>(gsc1[g]);
                    const float sc_u0 = static_cast<float>(usc0[g]);
                    const float sc_u1 = static_cast<float>(usc1[g]);
                    const auto pwg0 = *reinterpret_cast<const sycl::uint4*>(gpack0 + g * 4);
                    const auto pwg1 = *reinterpret_cast<const sycl::uint4*>(gpack1 + g * 4);
                    const auto pwu0 = *reinterpret_cast<const sycl::uint4*>(upack0 + g * 4);
                    const auto pwu1 = *reinterpret_cast<const sycl::uint4*>(upack1 + g * 4);
                    const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(xh + g * 32);
                    const std::uint32_t wg0[4] = {pwg0.x(), pwg0.y(), pwg0.z(), pwg0.w()};
                    const std::uint32_t wg1[4] = {pwg1.x(), pwg1.y(), pwg1.z(), pwg1.w()};
                    const std::uint32_t wu0[4] = {pwu0.x(), pwu0.y(), pwu0.z(), pwu0.w()};
                    const std::uint32_t wu1[4] = {pwu1.x(), pwu1.y(), pwu1.z(), pwu1.w()};
                    float dg0 = 0.0f, dg1 = 0.0f, du0 = 0.0f, du1 = 0.0f, xsum = 0.0f;
                    #pragma unroll
                    for (int ww = 0; ww < 4; ++ww) {
                        const auto x0 = xv[ww * 2];
                        const auto x1 = xv[ww * 2 + 1];
                        const float xf0 = static_cast<float>(x0[0]), xf1 = static_cast<float>(x0[1]);
                        const float xf2 = static_cast<float>(x0[2]), xf3 = static_cast<float>(x0[3]);
                        const float xf4 = static_cast<float>(x1[0]), xf5 = static_cast<float>(x1[1]);
                        const float xf6 = static_cast<float>(x1[2]), xf7 = static_cast<float>(x1[3]);
                        xsum += xf0 + xf1 + xf2 + xf3 + xf4 + xf5 + xf6 + xf7;
                        const std::uint32_t a0 = wg0[ww], a1 = wg1[ww], b0 = wu0[ww], b1 = wu1[ww];
                        dg0 += static_cast<float>((a0 >> 0) & 0xFu) * xf0 +
                               static_cast<float>((a0 >> 4) & 0xFu) * xf1 +
                               static_cast<float>((a0 >> 8) & 0xFu) * xf2 +
                               static_cast<float>((a0 >> 12) & 0xFu) * xf3 +
                               static_cast<float>((a0 >> 16) & 0xFu) * xf4 +
                               static_cast<float>((a0 >> 20) & 0xFu) * xf5 +
                               static_cast<float>((a0 >> 24) & 0xFu) * xf6 +
                               static_cast<float>((a0 >> 28) & 0xFu) * xf7;
                        dg1 += static_cast<float>((a1 >> 0) & 0xFu) * xf0 +
                               static_cast<float>((a1 >> 4) & 0xFu) * xf1 +
                               static_cast<float>((a1 >> 8) & 0xFu) * xf2 +
                               static_cast<float>((a1 >> 12) & 0xFu) * xf3 +
                               static_cast<float>((a1 >> 16) & 0xFu) * xf4 +
                               static_cast<float>((a1 >> 20) & 0xFu) * xf5 +
                               static_cast<float>((a1 >> 24) & 0xFu) * xf6 +
                               static_cast<float>((a1 >> 28) & 0xFu) * xf7;
                        du0 += static_cast<float>((b0 >> 0) & 0xFu) * xf0 +
                               static_cast<float>((b0 >> 4) & 0xFu) * xf1 +
                               static_cast<float>((b0 >> 8) & 0xFu) * xf2 +
                               static_cast<float>((b0 >> 12) & 0xFu) * xf3 +
                               static_cast<float>((b0 >> 16) & 0xFu) * xf4 +
                               static_cast<float>((b0 >> 20) & 0xFu) * xf5 +
                               static_cast<float>((b0 >> 24) & 0xFu) * xf6 +
                               static_cast<float>((b0 >> 28) & 0xFu) * xf7;
                        du1 += static_cast<float>((b1 >> 0) & 0xFu) * xf0 +
                               static_cast<float>((b1 >> 4) & 0xFu) * xf1 +
                               static_cast<float>((b1 >> 8) & 0xFu) * xf2 +
                               static_cast<float>((b1 >> 12) & 0xFu) * xf3 +
                               static_cast<float>((b1 >> 16) & 0xFu) * xf4 +
                               static_cast<float>((b1 >> 20) & 0xFu) * xf5 +
                               static_cast<float>((b1 >> 24) & 0xFu) * xf6 +
                               static_cast<float>((b1 >> 28) & 0xFu) * xf7;
                    }
                    const float z = 8.0f * xsum;
                    sg0 += (dg0 - z) * sc_g0;
                    sg1 += (dg1 - z) * sc_g1;
                    su0 += (du0 - z) * sc_u0;
                    su1 += (du1 - z) * sc_u1;
                }
            }
            sg0 = sycl::reduce_over_group(sg, sg0, sycl::plus<float>());
            sg1 = sycl::reduce_over_group(sg, sg1, sycl::plus<float>());
            su0 = sycl::reduce_over_group(sg, su0, sycl::plus<float>());
            su1 = sycl::reduce_over_group(sg, su1, sycl::plus<float>());
            if (lane == 0) {
                act[ei * ffn + r0] = static_cast<sycl::half>((sg0 / (1.0f + sycl::exp(-sg0))) * su0);
                act[ei * ffn + r0 + 1] = static_cast<sycl::half>((sg1 / (1.0f + sycl::exp(-sg1))) * su1);
            }
        });
    } else {
        const std::size_t total_rows = ne_cap * ffn;
        constexpr std::size_t SG = 16;
        constexpr std::size_t ROWS_PER_WG = 8;
        const std::size_t num_wg = ceil_div(total_rows, ROWS_PER_WG);
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg * SG * ROWS_PER_WG),
                                         sycl::range<1>(SG * ROWS_PER_WG)),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t row = item.get_group(0) * ROWS_PER_WG + sg.get_group_id()[0];
            const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
            if (row >= ne * ffn) return;
            const std::size_t ei = row / ffn;
            const std::size_t r = row % ffn;
            const std::uint32_t* d = desc + ei * 16;
            const std::uint64_t pg = static_cast<std::uint64_t>(d[0]) | (static_cast<std::uint64_t>(d[1]) << 32);
            const std::uint64_t psg = static_cast<std::uint64_t>(d[2]) | (static_cast<std::uint64_t>(d[3]) << 32);
            const std::uint64_t pu = static_cast<std::uint64_t>(d[4]) | (static_cast<std::uint64_t>(d[5]) << 32);
            const std::uint64_t psu = static_cast<std::uint64_t>(d[6]) | (static_cast<std::uint64_t>(d[7]) << 32);
            const std::uint32_t qfmt = (d[14] & 3u) != 0 ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
            const auto* gsc = reinterpret_cast<const sycl::half*>(slot_base + psg) + r * ng_e;
            const auto* usc = reinterpret_cast<const sycl::half*>(slot_base + psu) + r * ng_e;
            float sg_sum = 0.0f, su_sum = 0.0f;
            if (qfmt == 1u) {
                const auto* gpack = reinterpret_cast<const std::uint32_t*>(slot_base + pg) + r * ng_e * 3;
                const auto* upack = reinterpret_cast<const std::uint32_t*>(slot_base + pu) + r * ng_e * 3;
                sg_sum = bmgq3_row_dot_dev(gpack, gsc, xh, embd, lane, SG);
                su_sum = bmgq3_row_dot_dev(upack, usc, xh, embd, lane, SG);
            } else if (qfmt == 2u) {
                const auto* gpack = reinterpret_cast<const std::uint32_t*>(slot_base + pg) + r * ng_e * 2;
                const auto* upack = reinterpret_cast<const std::uint32_t*>(slot_base + pu) + r * ng_e * 2;
                sg_sum = bmgq2_row_dot_dev(gpack, gsc, xh, embd, lane, SG);
                su_sum = bmgq2_row_dot_dev(upack, usc, xh, embd, lane, SG);
            } else {
                const auto* gpack = reinterpret_cast<const std::uint32_t*>(slot_base + pg) + r * ng_e * 4;
                const auto* upack = reinterpret_cast<const std::uint32_t*>(slot_base + pu) + r * ng_e * 4;
                #pragma unroll 2
                for (std::size_t g = lane; g < ng_e; g += SG) {
                    const float sc_g = static_cast<float>(gsc[g]);
                    const float sc_u = static_cast<float>(usc[g]);
                    const auto pwg = *reinterpret_cast<const sycl::uint4*>(gpack + g * 4);
                    const auto pwu = *reinterpret_cast<const sycl::uint4*>(upack + g * 4);
                    const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(xh + g * 32);
                    const std::uint32_t wg[4] = {pwg.x(), pwg.y(), pwg.z(), pwg.w()};
                    const std::uint32_t wu[4] = {pwu.x(), pwu.y(), pwu.z(), pwu.w()};
                    float dg = 0.0f, du = 0.0f, xsum = 0.0f;
                    #pragma unroll
                    for (int ww = 0; ww < 4; ++ww) {
                        const auto x0 = xv[ww * 2];
                        const auto x1 = xv[ww * 2 + 1];
                        const float xf0 = static_cast<float>(x0[0]), xf1 = static_cast<float>(x0[1]);
                        const float xf2 = static_cast<float>(x0[2]), xf3 = static_cast<float>(x0[3]);
                        const float xf4 = static_cast<float>(x1[0]), xf5 = static_cast<float>(x1[1]);
                        const float xf6 = static_cast<float>(x1[2]), xf7 = static_cast<float>(x1[3]);
                        xsum += xf0 + xf1 + xf2 + xf3 + xf4 + xf5 + xf6 + xf7;
                        const std::uint32_t a = wg[ww], b = wu[ww];
                        dg += static_cast<float>((a >> 0) & 0xFu) * xf0 +
                              static_cast<float>((a >> 4) & 0xFu) * xf1 +
                              static_cast<float>((a >> 8) & 0xFu) * xf2 +
                              static_cast<float>((a >> 12) & 0xFu) * xf3 +
                              static_cast<float>((a >> 16) & 0xFu) * xf4 +
                              static_cast<float>((a >> 20) & 0xFu) * xf5 +
                              static_cast<float>((a >> 24) & 0xFu) * xf6 +
                              static_cast<float>((a >> 28) & 0xFu) * xf7;
                        du += static_cast<float>((b >> 0) & 0xFu) * xf0 +
                              static_cast<float>((b >> 4) & 0xFu) * xf1 +
                              static_cast<float>((b >> 8) & 0xFu) * xf2 +
                              static_cast<float>((b >> 12) & 0xFu) * xf3 +
                              static_cast<float>((b >> 16) & 0xFu) * xf4 +
                              static_cast<float>((b >> 20) & 0xFu) * xf5 +
                              static_cast<float>((b >> 24) & 0xFu) * xf6 +
                              static_cast<float>((b >> 28) & 0xFu) * xf7;
                    }
                    const float z = 8.0f * xsum;
                    sg_sum += (dg - z) * sc_g;
                    su_sum += (du - z) * sc_u;
                }
            }
            sg_sum = sycl::reduce_over_group(sg, sg_sum, sycl::plus<float>());
            su_sum = sycl::reduce_over_group(sg, su_sum, sycl::plus<float>());
            if (lane == 0) act[ei * ffn + r] = static_cast<sycl::half>((sg_sum / (1.0f + sycl::exp(-sg_sum))) * su_sum);
        });
    }
    if (do_prof) {
        q.wait();
        tp1 = std::chrono::high_resolution_clock::now();
        *g_moe_p1_ms_sink += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    }
    // Phase 2: down projection per output row (ROWS_PER_SG=2), reading FP16 act, fused with HC combine.
    if ((embd % 2) == 0) {
        constexpr std::size_t SG = 16;
        constexpr std::size_t PAIRS_PER_WG = 8;
        const std::size_t half_embd = embd / 2;
        const std::size_t num_wg = ceil_div(half_embd, PAIRS_PER_WG);
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg * SG * PAIRS_PER_WG),
                                         sycl::range<1>(SG * PAIRS_PER_WG)),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t r0 = (item.get_group(0) * PAIRS_PER_WG + sg.get_group_id()[0]) * 2;
            if (r0 >= embd) return;
            const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            for (std::size_t ei = 0; ei < ne; ++ei) {
                const std::uint32_t* d = desc + ei * 16;
                const std::uint64_t pd = static_cast<std::uint64_t>(d[8]) | (static_cast<std::uint64_t>(d[9]) << 32);
                const std::uint64_t psd = static_cast<std::uint64_t>(d[10]) | (static_cast<std::uint64_t>(d[11]) << 32);
                const float w = sycl::bit_cast<float>(d[13]);
                const std::uint32_t qfmt = (d[14] & 3u) != 0 ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                const auto* ds0 = reinterpret_cast<const sycl::half*>(slot_base + psd) + r0 * ng_f;
                const auto* ds1 = ds0 + ng_f;
                const sycl::half* act_e = act + ei * ffn;
                float p0 = 0.0f, p1 = 0.0f;
                if (qfmt == 1u) {
                    const auto* dp0 = reinterpret_cast<const std::uint32_t*>(slot_base + pd) + r0 * ng_f * 3;
                    const auto* dp1 = dp0 + ng_f * 3;
                    for (std::size_t g = lane; g < ng_f; g += SG) {
                        const sycl::half* ag = act_e + g * 32;
                        p0 += bmgq3_group32_dot_f16(dp0 + g * 3, static_cast<float>(ds0[g]), ag);
                        p1 += bmgq3_group32_dot_f16(dp1 + g * 3, static_cast<float>(ds1[g]), ag);
                    }
                } else if (qfmt == 2u) {
                    const auto* dp0 = reinterpret_cast<const std::uint32_t*>(slot_base + pd) + r0 * ng_f * 2;
                    const auto* dp1 = dp0 + ng_f * 2;
                    for (std::size_t g = lane; g < ng_f; g += SG) {
                        const sycl::half* ag = act_e + g * 32;
                        p0 += bmgq2_group32_dot_f16(dp0 + g * 2, static_cast<float>(ds0[g]), ag);
                        p1 += bmgq2_group32_dot_f16(dp1 + g * 2, static_cast<float>(ds1[g]), ag);
                    }
                } else {
                    const auto* dp0 = reinterpret_cast<const std::uint32_t*>(slot_base + pd) + r0 * ng_f * 4;
                    const auto* dp1 = dp0 + ng_f * 4;
                    #pragma unroll 2
                    for (std::size_t g = lane; g < ng_f; g += SG) {
                        const float sc0 = static_cast<float>(ds0[g]);
                        const float sc1 = static_cast<float>(ds1[g]);
                        const auto pw0 = *reinterpret_cast<const sycl::uint4*>(dp0 + g * 4);
                        const auto pw1 = *reinterpret_cast<const sycl::uint4*>(dp1 + g * 4);
                        const auto* av = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(act_e + g * 32);
                        const std::uint32_t w0[4] = {pw0.x(), pw0.y(), pw0.z(), pw0.w()};
                        const std::uint32_t w1[4] = {pw1.x(), pw1.y(), pw1.z(), pw1.w()};
                        float d0 = 0.0f, d1 = 0.0f, xsum = 0.0f;
                        #pragma unroll
                        for (int ww = 0; ww < 4; ++ww) {
                            const auto av0 = av[ww * 2];
                            const auto av1 = av[ww * 2 + 1];
                            const float a0 = static_cast<float>(av0[0]), a1 = static_cast<float>(av0[1]);
                            const float a2 = static_cast<float>(av0[2]), a3 = static_cast<float>(av0[3]);
                            const float a4 = static_cast<float>(av1[0]), a5 = static_cast<float>(av1[1]);
                            const float a6 = static_cast<float>(av1[2]), a7 = static_cast<float>(av1[3]);
                            xsum += a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
                            const std::uint32_t q0 = w0[ww], q1 = w1[ww];
                            d0 += static_cast<float>((q0 >> 0) & 0xFu) * a0 +
                                  static_cast<float>((q0 >> 4) & 0xFu) * a1 +
                                  static_cast<float>((q0 >> 8) & 0xFu) * a2 +
                                  static_cast<float>((q0 >> 12) & 0xFu) * a3 +
                                  static_cast<float>((q0 >> 16) & 0xFu) * a4 +
                                  static_cast<float>((q0 >> 20) & 0xFu) * a5 +
                                  static_cast<float>((q0 >> 24) & 0xFu) * a6 +
                                  static_cast<float>((q0 >> 28) & 0xFu) * a7;
                            d1 += static_cast<float>((q1 >> 0) & 0xFu) * a0 +
                                  static_cast<float>((q1 >> 4) & 0xFu) * a1 +
                                  static_cast<float>((q1 >> 8) & 0xFu) * a2 +
                                  static_cast<float>((q1 >> 12) & 0xFu) * a3 +
                                  static_cast<float>((q1 >> 16) & 0xFu) * a4 +
                                  static_cast<float>((q1 >> 20) & 0xFu) * a5 +
                                  static_cast<float>((q1 >> 24) & 0xFu) * a6 +
                                  static_cast<float>((q1 >> 28) & 0xFu) * a7;
                        }
                        const float z = 8.0f * xsum;
                        p0 += (d0 - z) * sc0;
                        p1 += (d1 - z) * sc1;
                    }
                }
                acc0 += w * p0;
                acc1 += w * p1;
            }
            acc0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
            acc1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
            if (lane == 0) {
                for (int s = 0; s < hc; ++s) {
                    const float inj = inject[s];
                    res_hc[static_cast<std::size_t>(s) * embd + r0] += acc0 * inj;
                    res_hc[static_cast<std::size_t>(s) * embd + r0 + 1] += acc1 * inj;
                }
            }
        });
    } else {
        constexpr std::size_t SG = 16;
        const std::size_t num_wg = ceil_div(embd, 8);
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg * SG * 8), sycl::range<1>(SG * 8)),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t r = item.get_group(0) * 8 + sg.get_group_id()[0];
            if (r >= embd) return;
            const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
            float acc = 0.0f;
            for (std::size_t ei = 0; ei < ne; ++ei) {
                const std::uint32_t* d = desc + ei * 16;
                const std::uint64_t pd = static_cast<std::uint64_t>(d[8]) | (static_cast<std::uint64_t>(d[9]) << 32);
                const std::uint64_t psd = static_cast<std::uint64_t>(d[10]) | (static_cast<std::uint64_t>(d[11]) << 32);
                const float w = sycl::bit_cast<float>(d[13]);
                const std::uint32_t qfmt = (d[14] & 3u) != 0 ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                const auto* dsc = reinterpret_cast<const sycl::half*>(slot_base + psd) + r * ng_f;
                const sycl::half* act_e = act + ei * ffn;
                float part = 0.0f;
                if (qfmt == 1u) {
                    part = bmgq3_row_dot_dev(reinterpret_cast<const std::uint32_t*>(slot_base + pd) + r * ng_f * 3,
                                             dsc, act_e, ffn, lane, SG);
                } else if (qfmt == 2u) {
                    part = bmgq2_row_dot_dev(reinterpret_cast<const std::uint32_t*>(slot_base + pd) + r * ng_f * 2,
                                             dsc, act_e, ffn, lane, SG);
                } else {
                    part = bmgq4_row_dot_dev(reinterpret_cast<const std::uint32_t*>(slot_base + pd) + r * ng_f * 4,
                                             dsc, act_e, ffn, lane, SG);
                }
                acc += w * part;
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) {
                for (int s = 0; s < hc; ++s) {
                    res_hc[static_cast<std::size_t>(s) * embd + r] += acc * inject[s];
                }
            }
        });
    }
    if (do_prof) {
        q.wait();
        tp2 = std::chrono::high_resolution_clock::now();
        *g_moe_p2_ms_sink += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
    }
}

void kernel_unpack_bmg_q3_slots_to_q4(const std::uint8_t* arena_base,
                                      const std::uint64_t* src_q3_offs_dev,
                                      std::uint8_t* dst_q4_stage,
                                      std::size_t n_slots,
                                      std::size_t q3_g_off, std::size_t q3_g_pb, std::size_t q3_g_sb,
                                      std::size_t q3_u_off, std::size_t q3_u_pb, std::size_t q3_u_sb,
                                      std::size_t q3_d_off, std::size_t q3_d_pb, std::size_t q3_d_sb,
                                      std::size_t q4_slot_size,
                                      std::size_t q4_g_off, std::size_t q4_g_pb,
                                      std::size_t q4_u_off, std::size_t q4_u_pb,
                                      std::size_t q4_d_off, std::size_t q4_d_pb) {
    if (n_slots == 0 || !arena_base || !src_q3_offs_dev || !dst_q4_stage) return;
    const std::size_t ng_g = q3_g_sb / 2;
    const std::size_t ng_u = q3_u_sb / 2;
    const std::size_t ng_d = q3_d_sb / 2;
    const std::size_t max_ng = std::max({ng_g, ng_u, ng_d});
    if (max_ng == 0) return;
    auto& q = get_sycl_queue();
    const std::size_t total_work = n_slots * 3 * max_ng;
    constexpr std::size_t WG = 256;
    const std::size_t num_wg = ceil_div(total_work, WG);
    q.parallel_for(sycl::nd_range<1>(num_wg * WG, WG), [=](sycl::nd_item<1> item) {
        const std::size_t tid = item.get_global_id(0);
        if (tid >= total_work) return;
        const std::size_t g = tid % max_ng;
        const std::size_t rem = tid / max_ng;
        const std::size_t mat = rem % 3;
        const std::size_t si = rem / 3;
        std::size_t q3_off, q3_pb, q3_ng, q4_off, q4_pb;
        if (mat == 0) { q3_off = q3_g_off; q3_pb = q3_g_pb; q3_ng = ng_g; q4_off = q4_g_off; q4_pb = q4_g_pb; }
        else if (mat == 1) { q3_off = q3_u_off; q3_pb = q3_u_pb; q3_ng = ng_u; q4_off = q4_u_off; q4_pb = q4_u_pb; }
        else { q3_off = q3_d_off; q3_pb = q3_d_pb; q3_ng = ng_d; q4_off = q4_d_off; q4_pb = q4_d_pb; }
        if (g >= q3_ng) return;
        const std::uint8_t* src_base = arena_base + src_q3_offs_dev[si] + q3_off;
        std::uint8_t* dst_base = dst_q4_stage + si * q4_slot_size + q4_off;
        const auto* sp = reinterpret_cast<const std::uint32_t*>(src_base) + g * 3;
        const auto* ss = reinterpret_cast<const std::uint16_t*>(src_base + q3_pb);
        auto* dp = reinterpret_cast<std::uint32_t*>(dst_base) + g * 4;
        auto* ds = reinterpret_cast<std::uint16_t*>(dst_base + q4_pb);
        const std::uint32_t a0 = sp[0], a1 = sp[1], a2 = sp[2];
        std::uint32_t v[32];
        #pragma unroll
        for (int i = 0; i < 10; ++i) {
            v[i] = (a0 >> (i * 3)) & 7u;
            v[i + 10] = (a1 >> (i * 3)) & 7u;
            v[i + 20] = (a2 >> (i * 3)) & 7u;
        }
        v[30] = ((a0 >> 30) & 3u) | (((a1 >> 30) & 1u) << 2);
        v[31] = ((a1 >> 31) & 1u) | (((a2 >> 30) & 3u) << 1);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            std::uint32_t packed = 0u;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const std::uint32_t q4 = sycl::min(15u, v[w * 8 + k] + 4u);
                packed |= (q4 << (k * 4));
            }
            dp[w] = packed;
        }
        ds[g] = ss[g];
    });
}

void kernel_unpack_bmg_q2_slots_to_q4(const std::uint8_t* arena_base,
                                      const std::uint64_t* src_q2_offs_dev,
                                      std::uint8_t* dst_q4_stage,
                                      std::size_t n_slots,
                                      std::size_t q2_g_off, std::size_t q2_g_pb, std::size_t q2_g_sb,
                                      std::size_t q2_u_off, std::size_t q2_u_pb, std::size_t q2_u_sb,
                                      std::size_t q2_d_off, std::size_t q2_d_pb, std::size_t q2_d_sb,
                                      std::size_t q4_slot_size,
                                      std::size_t q4_g_off, std::size_t q4_g_pb,
                                      std::size_t q4_u_off, std::size_t q4_u_pb,
                                      std::size_t q4_d_off, std::size_t q4_d_pb) {
    if (n_slots == 0 || !arena_base || !src_q2_offs_dev || !dst_q4_stage) return;
    const std::size_t ng_g = q2_g_sb / 2;
    const std::size_t ng_u = q2_u_sb / 2;
    const std::size_t ng_d = q2_d_sb / 2;
    const std::size_t max_ng = std::max({ng_g, ng_u, ng_d});
    if (max_ng == 0) return;
    auto& q = get_sycl_queue();
    const std::size_t total_work = n_slots * 3 * max_ng;
    constexpr std::size_t WG = 256;
    const std::size_t num_wg = ceil_div(total_work, WG);
    q.parallel_for(sycl::nd_range<1>(num_wg * WG, WG), [=](sycl::nd_item<1> item) {
        const std::size_t tid = item.get_global_id(0);
        if (tid >= total_work) return;
        const std::size_t g = tid % max_ng;
        const std::size_t rem = tid / max_ng;
        const std::size_t mat = rem % 3;
        const std::size_t si = rem / 3;
        std::size_t q2_off, q2_pb, q2_ng, q4_off, q4_pb;
        if (mat == 0) { q2_off = q2_g_off; q2_pb = q2_g_pb; q2_ng = ng_g; q4_off = q4_g_off; q4_pb = q4_g_pb; }
        else if (mat == 1) { q2_off = q2_u_off; q2_pb = q2_u_pb; q2_ng = ng_u; q4_off = q4_u_off; q4_pb = q4_u_pb; }
        else { q2_off = q2_d_off; q2_pb = q2_d_pb; q2_ng = ng_d; q4_off = q4_d_off; q4_pb = q4_d_pb; }
        if (g >= q2_ng) return;
        const std::uint8_t* src_base = arena_base + src_q2_offs_dev[si] + q2_off;
        std::uint8_t* dst_base = dst_q4_stage + si * q4_slot_size + q4_off;
        const auto* sp = reinterpret_cast<const std::uint32_t*>(src_base) + g * 2;
        const auto* ss = reinterpret_cast<const std::uint16_t*>(src_base + q2_pb);
        auto* dp = reinterpret_cast<std::uint32_t*>(dst_base) + g * 4;
        auto* ds = reinterpret_cast<std::uint16_t*>(dst_base + q4_pb);
        const std::uint32_t a0 = sp[0], a1 = sp[1];
        std::uint32_t v[32];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] = (a0 >> (i * 2)) & 3u;
            v[16 + i] = (a1 >> (i * 2)) & 3u;
        }
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            std::uint32_t packed = 0u;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const std::uint32_t q4 = v[w * 8 + k] * 2u + 5u;
                packed |= (q4 << (k * 4));
            }
            dp[w] = packed;
        }
        // Exact half-integer recentering: (q2 - 1.5)*s == (2*q2 + 5 - 8) * (0.5*s).
        const sycl::half s_h = sycl::bit_cast<sycl::half>(ss[g]);
        ds[g] = sycl::bit_cast<std::uint16_t>(static_cast<sycl::half>(static_cast<float>(s_h) * 0.5f));
    });
}

// GPU PLE post-processing: keeps res_hc on GPU across the PLE layer (zero host round-trip).
void kernel_ple_post_f32(const float* key, const float* value,
                         float* ple_hist,
                         const float* norm_key, const float* norm_query,
                         const float* norm_conv, const float* conv_w,
                         float* res_hc, float* gated_scratch, float* normed_scratch,
                         int hc, int embd, float eps,
                         int ngram, int kern, int first_token,
                         const std::int32_t* first_tok_dev,
                         float* ple_hist_out) {
    if (hc <= 0 || embd <= 0) return;
    auto& q = get_sycl_queue();
    const float inv_sqrt_embd = 1.0f / sycl::sqrt(static_cast<float>(embd));
    const int hist_len = (kern - 1) * ngram;
    const int dil = ngram;
    const bool fk = first_token;
    const std::int32_t* fdev = first_tok_dev;
    float* ho = ple_hist_out ? ple_hist_out : ple_hist;
    // Stage 1: normalize key & res_hc per stream, compute gated[s,i] = value[i] * g(s).
    q.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(hc) * 256, 256),
                   [=](sycl::nd_item<1> item) {
        const int s = static_cast<int>(item.get_group(0));
        const std::size_t tid = item.get_local_id(0);
        const float* ks = key + static_cast<std::size_t>(s) * embd;
        const float* qs = res_hc + static_cast<std::size_t>(s) * embd;
        const float* nk = norm_key + static_cast<std::size_t>(s) * embd;
        const float* nq = norm_query + static_cast<std::size_t>(s) * embd;
        float sk = 0.0f, sq = 0.0f, dot = 0.0f;
        for (int i = static_cast<int>(tid); i < embd; i += 256) {
            sk += ks[i] * ks[i];
            sq += qs[i] * qs[i];
        }
        sk = sycl::reduce_over_group(item.get_group(), sk, sycl::plus<float>());
        sq = sycl::reduce_over_group(item.get_group(), sq, sycl::plus<float>());
        const float inv_k = 1.0f / sycl::sqrt(sk / static_cast<float>(embd) + eps);
        const float inv_q = 1.0f / sycl::sqrt(sq / static_cast<float>(embd) + eps);
        for (int i = static_cast<int>(tid); i < embd; i += 256) {
            const float kn = ks[i] * inv_k * nk[i];
            const float qn = qs[i] * inv_q * nq[i];
            dot += kn * qn;
        }
        dot = sycl::reduce_over_group(item.get_group(), dot, sycl::plus<float>());
        const float sv = dot * inv_sqrt_embd;
        const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(sv), 1e-6f));
        const float sgn = (sv > 0.0f) ? 1.0f : ((sv < 0.0f) ? -1.0f : 0.0f);
        const float g = 1.0f / (1.0f + sycl::exp(-(sgn * mag)));
        float* gs = gated_scratch + static_cast<std::size_t>(s) * embd;
        for (int i = static_cast<int>(tid); i < embd; i += 256) {
            gs[i] = value[i] * g;
        }
    });
    // Stage 2: grouped RMSNorm with norm_conv -> normed_scratch[hc * embd] per stream.
    q.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(hc) * 256, 256),
                   [=](sycl::nd_item<1> item) {
        const int s = static_cast<int>(item.get_group(0));
        const std::size_t tid = item.get_local_id(0);
        const float* gs = gated_scratch + static_cast<std::size_t>(s) * embd;
        const float* nc = norm_conv + static_cast<std::size_t>(s) * embd;
        float* ns = normed_scratch + static_cast<std::size_t>(s) * embd;
        float ss = 0.0f;
        for (int i = static_cast<int>(tid); i < embd; i += 256) ss += gs[i] * gs[i];
        ss = sycl::reduce_over_group(item.get_group(), ss, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(ss / static_cast<float>(embd) + eps);
        for (int i = static_cast<int>(tid); i < embd; i += 256) ns[i] = gs[i] * inv * nc[i];
    });
    // Stage 3: dilated depthwise causal conv + SiLU + residual add + hist shift (1 thread per channel).
    const std::size_t hc_dim = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
    q.parallel_for(sycl::range<1>(hc_dim), [=](sycl::id<1> idx) {
        const bool is_first = fk || (fdev && (*fdev != 0));
        const std::size_t c = idx[0];
        const float* wc = conv_w + c * static_cast<std::size_t>(kern);
        float acc = 0.0f;
        for (int k = 0; k < kern; ++k) {
            const int hidx = k * dil;
            float v = 0.0f;
            if (hidx == hist_len) v = normed_scratch[c];
            else if (!is_first && hidx < hist_len) v = ple_hist[static_cast<std::size_t>(hidx) * hc_dim + c];
            acc += wc[k] * v;
        }
        // Shift history (out-of-place when ple_hist_out != nullptr).
        if (hist_len > 0 && !is_first) {
            for (int k = 0; k < hist_len - 1; ++k) {
                ho[static_cast<std::size_t>(k) * hc_dim + c] =
                    ple_hist[static_cast<std::size_t>(k + 1) * hc_dim + c];
            }
            ho[static_cast<std::size_t>(hist_len - 1) * hc_dim + c] = normed_scratch[c];
        } else if (hist_len > 0 && is_first) {
            for (int k = 0; k < hist_len - 1; ++k) {
                ho[static_cast<std::size_t>(k) * hc_dim + c] = 0.0f;
            }
            ho[static_cast<std::size_t>(hist_len - 1) * hc_dim + c] = normed_scratch[c];
        }
        const float silu = acc / (1.0f + sycl::exp(-acc));
        res_hc[c] += gated_scratch[c] + silu;
    });
}

// GPU QSA prep: writes idx_kraw into idx_raw_cache[pos], pools + norms + ropes new block if
// (pos+1) % kpool == 0, normalizes + IMROPE idx_q -> idx_q_norm, splits/norms/ropes qgate ->
// (qnorm_q, gate_q) and kcur -> knorm_k. All device-resident, zero host sync.
// GPU QSA prep in 2 parallel kernel launches (graph-replayable via live *pos_dev):
//  1) Store idx_kraw into idx_raw_cache[pos]; if (pos+1)%kpool==0 pool+norm+rope new block.
//  2) One WG (128 threads) per head for q (n_heads), k (n_kv), and idx_q (idx_h):
//     RMSNorm (+ IMROPE on first rope_dim dims) in-place/out-of-place.
void kernel_qsa_prep_norm_f32(const float* idx_kraw, float* idx_raw_cache,
                              const float* idx_q_raw, float* idx_q_norm_out,
                              const float* qgate, float* qnorm_q, float* gate_q,
                              const float* kcur, float* knorm_k,
                              const float* idx_k_norm, const float* idx_q_norm_w,
                              const float* attn_q_norm, const float* attn_k_norm,
                              float* idx_pool_cache,
                              std::size_t pos, int n_heads, int n_kv, int hd,
                              int idx_h, int idx_dim, int kpool, int rope_dim,
                              float rope_theta, float rms_eps, const std::int64_t* pos_dev,
                              std::size_t idx_raw_ring_tok) {
    auto& q = get_sycl_queue();
    const std::size_t pos_static = pos;
    const std::int64_t* pdev = pos_dev;
    const int half_r = rope_dim / 2;

    // Fused Launch 1+2: store idx_kraw row at live pos, barrier, then pool+norm+rope if (tt % kp) == 0.
    if (idx_kraw && idx_raw_cache && idx_dim > 0) {
        const bool do_pool = (idx_pool_cache != nullptr && kpool > 0);
        const std::size_t kp = static_cast<std::size_t>(do_pool ? kpool : 1);
        const float inv_k = 1.0f / static_cast<float>(kp);
        const std::size_t wg = 128;
        q.parallel_for(sycl::nd_range<1>(wg, wg), [=](sycl::nd_item<1> item) {
            const std::size_t tid = item.get_local_id(0);
            const std::size_t pp = pdev ? static_cast<std::size_t>(*pdev) : pos_static;
            const std::size_t pp_row = (idx_raw_ring_tok > 0) ? (pp % idx_raw_ring_tok) : pp;
            for (int d = static_cast<int>(tid); d < idx_dim; d += 128) {
                idx_raw_cache[pp_row * static_cast<std::size_t>(idx_dim) + d] = idx_kraw[d];
            }
            if (!do_pool) return;
            const std::size_t tt = pp + 1;
            if ((tt % kp) != 0) return;
            sycl::group_barrier(item.get_group());
            const std::size_t blk = tt / kp - 1;
            const std::size_t tok0 = blk * kp;
            float* row = idx_pool_cache + blk * static_cast<std::size_t>(idx_dim);
            float ss = 0.0f;
            for (int d = static_cast<int>(tid); d < idx_dim; d += 128) {
                float s = 0.0f;
                for (std::size_t m = 0; m < kp; ++m) {
                    const std::size_t tm = tok0 + m;
                    const std::size_t r_idx = (idx_raw_ring_tok > 0) ? (tm % idx_raw_ring_tok) : tm;
                    s += idx_raw_cache[r_idx * static_cast<std::size_t>(idx_dim) + d];
                }
                const float pv = s * inv_k;
                row[d] = pv;
                ss += pv * pv;
            }
            ss = sycl::reduce_over_group(item.get_group(), ss, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(ss / static_cast<float>(idx_dim) + rms_eps);
            for (int d = static_cast<int>(tid); d < idx_dim; d += 128) {
                row[d] = row[d] * inv * idx_k_norm[d];
            }
            sycl::group_barrier(item.get_group());
            if (rope_dim > 0 && half_r > 0) {
                const float rpos = static_cast<float>(blk * kp);
                for (int i = static_cast<int>(tid); i < half_r; i += 128) {
                    const float freq = sycl::exp2(static_cast<float>(i) * (-2.0f * sycl::log2(rope_theta) / static_cast<float>(rope_dim)));
                    const float ci = sycl::cos(rpos * freq);
                    const float si = sycl::sin(rpos * freq);
                    const float x0 = row[i], x1 = row[i + half_r];
                    row[i] = x0 * ci - x1 * si;
                    row[i + half_r] = x0 * si + x1 * ci;
                }
            }
        });
    }

    // Launch 3: one WG (128 threads) per head across Q, K, and idx_q (if present).
    const int n_q = (qgate && qnorm_q && gate_q) ? n_heads : 0;
    const int n_k = (kcur && knorm_k) ? n_kv : 0;
    const int n_iq = (idx_q_raw && idx_q_norm_out) ? idx_h : 0;
    const int total_heads = n_q + n_k + n_iq;
    if (total_heads > 0) {
        const std::size_t wg = 128;
        q.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(total_heads) * wg, wg),
                       [=](sycl::nd_item<1> item) {
            const int idx = static_cast<int>(item.get_group(0));
            const std::size_t tid = item.get_local_id(0);
            const float rpos = static_cast<float>(pdev ? static_cast<std::size_t>(*pdev) : pos_static);
            const float* src = nullptr;
            const float* weight = nullptr;
            float* dst = nullptr;
            float* gate_dst = nullptr;
            int dim = 0;
            int rdim = 0;
            if (idx < n_q) {
                const int h = idx;
                const float* qraw = qgate + static_cast<std::size_t>(h) * 2 * hd;
                src = qraw;
                gate_dst = gate_q + static_cast<std::size_t>(h) * hd;
                const float* graw = qraw + hd;
                dst = qnorm_q + static_cast<std::size_t>(h) * hd;
                weight = attn_q_norm;
                dim = hd;
                rdim = rope_dim;
                if (gate_dst) {
                    for (int d = static_cast<int>(tid); d < hd; d += 128) gate_dst[d] = graw[d];
                }
            } else if (idx < n_q + n_k) {
                const int h = idx - n_q;
                src = kcur + static_cast<std::size_t>(h) * hd;
                dst = knorm_k + static_cast<std::size_t>(h) * hd;
                weight = attn_k_norm;
                dim = hd;
                rdim = rope_dim;
            } else {
                const int h = idx - n_q - n_k;
                src = idx_q_raw + static_cast<std::size_t>(h) * idx_dim;
                dst = idx_q_norm_out + static_cast<std::size_t>(h) * idx_dim;
                weight = idx_q_norm_w;
                dim = idx_dim;
                rdim = rope_dim < idx_dim ? rope_dim : idx_dim;
            }
            float ss = 0.0f;
            for (int d = static_cast<int>(tid); d < dim; d += 128) ss += src[d] * src[d];
            ss = sycl::reduce_over_group(item.get_group(), ss, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(ss / static_cast<float>(dim) + rms_eps);
            for (int d = static_cast<int>(tid); d < dim; d += 128) dst[d] = src[d] * inv * weight[d];
            sycl::group_barrier(item.get_group());
            const int hr = rdim / 2;
            if (hr > 0) {
                for (int i = static_cast<int>(tid); i < hr; i += 128) {
                    const float freq = sycl::exp2(static_cast<float>(i) * (-2.0f * sycl::log2(rope_theta) / static_cast<float>(rdim)));
                    const float ci = sycl::cos(rpos * freq);
                    const float si = sycl::sin(rpos * freq);
                    const float x0 = dst[i], x1 = dst[i + hr];
                    dst[i] = x0 * ci - x1 * si;
                    dst[i + hr] = x0 * si + x1 * ci;
                }
            }
        });
    }
}

// GPU QSA indexer + top-k block keep_mask (device pointer, zero host sync, graph-replayable).
// Always uses fixed grids over `cap_tok = max(total_tok, pos+1)` and branches on live pos inside
// kernels so the same command_graph works for every token position.
void kernel_qsa_index_topk_mask_f32(const float* idx_q_norm, const float* idx_pool_cache,
                                    std::uint8_t* keep_mask_out, float* scores_scratch,
                                    std::size_t pos, std::size_t total_tok,
                                    int idx_h, int idx_dim, int kpool, int top_k,
                                    const std::int64_t* pos_dev) {
    if (!keep_mask_out) return;
    auto& q = get_sycl_queue();
    const std::size_t pos_static = pos;
    const std::int64_t* pdev = pos_dev;
    const std::size_t tt_static = total_tok;
    const std::size_t cap_tok = pdev ? std::max<std::size_t>(tt_static, pos_static + 1) : tt_static;
    const float inv_sqrt_d = 1.0f / sycl::sqrt(static_cast<float>(idx_dim));
    const int kp = std::max(kpool, 1);
    // Fast single-WG fused mask + parallel top-k for cap_tok <= 1024.
    if (cap_tok <= 1024) {
        constexpr std::size_t WG = 256;
        q.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> item) {
            auto grp = item.get_group();
            const std::size_t tid = item.get_local_id(0);
            const std::size_t pp = pdev ? static_cast<std::size_t>(*pdev) : pos_static;
            const std::size_t tt = pp + 1;
            const std::size_t n_pool = tt / static_cast<std::size_t>(kp);
            const std::size_t complete_cells = n_pool * static_cast<std::size_t>(kp);
            const std::size_t n_top = std::min<std::size_t>(
                n_pool, static_cast<std::size_t>(top_k) / static_cast<std::size_t>(kp));
            const bool active_topk = (top_k < static_cast<int>(complete_cells)) &&
                                     (idx_h > 0) && (idx_dim > 0) && (kpool > 0) && (n_top > 0);
            for (std::size_t c = tid; c < cap_tok; c += WG) {
                if (c >= tt) break;
                if (!active_topk || c >= complete_cells || c == pp) {
                    keep_mask_out[c] = 1;
                } else {
                    keep_mask_out[c] = 0;
                }
                if (active_topk && c < n_pool) {
                    const float* kb = idx_pool_cache + c * static_cast<std::size_t>(idx_dim);
                    float score = 0.0f;
                    for (int h = 0; h < idx_h; ++h) {
                        const float* qh = idx_q_norm + static_cast<std::size_t>(h) * idx_dim;
                        float dot = 0.0f;
                        for (int d = 0; d < idx_dim; ++d) dot += qh[d] * kb[d];
                        if (dot > 0.0f) score += dot;
                    }
                    scores_scratch[c] = score * inv_sqrt_d;
                }
            }
            if (!active_topk) return;
            sycl::group_barrier(grp);
            for (std::size_t k = 0; k < n_top; ++k) {
                float bv = -1e30f;
                std::uint32_t bi = 0xFFFFFFFFu;
                for (std::size_t b = tid; b < n_pool; b += WG) {
                    const float v = scores_scratch[b];
                    if (v > bv) { bv = v; bi = static_cast<std::uint32_t>(b); }
                }
                const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(bv);
                const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                const std::uint64_t key = (static_cast<std::uint64_t>(ord) << 32) | (0xFFFFFFFFu - bi);
                const std::uint64_t gkey = sycl::reduce_over_group(grp, key, sycl::maximum<std::uint64_t>());
                const std::size_t best = static_cast<std::size_t>(0xFFFFFFFFu - static_cast<std::uint32_t>(gkey & 0xFFFFFFFFull));
                if (tid == 0) {
                    scores_scratch[best] = -1e30f;
                    for (int m = 0; m < kp; ++m) {
                        keep_mask_out[best * static_cast<std::size_t>(kp) + static_cast<std::size_t>(m)] = 1;
                    }
                }
                sycl::group_barrier(grp);
            }
        });
        return;
    }
    // General fallback for cap_tok > 1024.
    q.parallel_for(sycl::range<1>(cap_tok), [=](sycl::id<1> c_id) {
        const std::size_t c = c_id[0];
        const std::size_t pp = pdev ? static_cast<std::size_t>(*pdev) : pos_static;
        const std::size_t tt = pp + 1;
        if (c >= tt) return;
        const std::size_t n_pool = tt / static_cast<std::size_t>(kp);
        const std::size_t complete_cells = n_pool * static_cast<std::size_t>(kp);
        const std::size_t n_top = std::min<std::size_t>(
            n_pool, static_cast<std::size_t>(top_k) / static_cast<std::size_t>(kp));
        const bool active_topk = (top_k < static_cast<int>(complete_cells)) &&
                                 (idx_h > 0) && (idx_dim > 0) && (kpool > 0) && (n_top > 0);
        if (!active_topk) {
            keep_mask_out[c] = 1;
        } else if (c >= complete_cells || c == pp) {
            keep_mask_out[c] = 1;
        } else {
            keep_mask_out[c] = 0;
        }
        // Compute block score for block index b = c (if c < n_pool) when active.
        if (active_topk && c < n_pool) {
            const float* kb = idx_pool_cache + c * static_cast<std::size_t>(idx_dim);
            float score = 0.0f;
            for (int h = 0; h < idx_h; ++h) {
                const float* qh = idx_q_norm + static_cast<std::size_t>(h) * idx_dim;
                float dot = 0.0f;
                for (int d = 0; d < idx_dim; ++d) dot += qh[d] * kb[d];
                if (dot > 0.0f) score += dot;
            }
            scores_scratch[c] = score * inv_sqrt_d;
        }
    });
    // Parallel top-k selection on live n_pool (1 WG x 256 threads; graph-replayable).
    // Replaces the O(n_top * n_pool) single_task loop that stalled ~235 ms at 4K.
    q.submit([&](sycl::handler& ch) {
        sycl::local_accessor<std::uint64_t, 1> sm_key(1024, ch);
        sycl::local_accessor<std::uint32_t, 1> sm_hist(256, ch);
        sycl::local_accessor<std::uint32_t, 1> sm_ctrl(4, ch);
        ch.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> item) {
            auto grp = item.get_group();
            const std::size_t tid = item.get_local_id(0);
            const std::size_t pp = pdev ? static_cast<std::size_t>(*pdev) : pos_static;
            const std::size_t tt = pp + 1;
            const std::size_t n_pool = tt / static_cast<std::size_t>(kp);
            const std::size_t complete_cells = n_pool * static_cast<std::size_t>(kp);
            if (top_k >= static_cast<int>(complete_cells) || idx_h <= 0 || idx_dim <= 0 || kpool <= 0) return;
            const std::size_t n_top = std::min<std::size_t>(
                n_pool, static_cast<std::size_t>(top_k) / static_cast<std::size_t>(kp));
            if (n_top == 0) return;
            if (n_pool <= 1024) {
                std::size_t P = 1;
                while (P < n_pool) P <<= 1;
                for (std::size_t b = tid; b < P; b += 256) {
                    if (b < n_pool) {
                        const float v = scores_scratch[b];
                        const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(v);
                        const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                        sm_key[b] = (static_cast<std::uint64_t>(ord) << 32) | (0xFFFFFFFFu - static_cast<std::uint32_t>(b));
                    } else {
                        sm_key[b] = 0ull;
                    }
                }
                sycl::group_barrier(grp);
                for (std::size_t k_sz = 2; k_sz <= P; k_sz <<= 1) {
                    for (std::size_t j = k_sz >> 1; j > 0; j >>= 1) {
                        for (std::size_t idx = tid; idx < P; idx += 256) {
                            const std::size_t ixj = idx ^ j;
                            if (ixj > idx) {
                                const bool desc = ((idx & k_sz) == 0);
                                const std::uint64_t a = sm_key[idx];
                                const std::uint64_t b = sm_key[ixj];
                                if (desc ? (a < b) : (a > b)) {
                                    sm_key[idx] = b;
                                    sm_key[ixj] = a;
                                }
                            }
                        }
                        sycl::group_barrier(grp);
                    }
                }
                for (std::size_t k = tid; k < n_top; k += 256) {
                    const std::size_t best = static_cast<std::size_t>(
                        0xFFFFFFFFu - static_cast<std::uint32_t>(sm_key[k] & 0xFFFFFFFFull));
                    for (int m = 0; m < kp; ++m) {
                        keep_mask_out[best * static_cast<std::size_t>(kp) + static_cast<std::size_t>(m)] = 1;
                    }
                }
            } else {
                // Exact 4-pass MSB-first 8-bit radix selection with deterministic lowest-index tie-break.
                if (tid == 0) {
                    sm_ctrl[0] = 0u; // prefix
                    sm_ctrl[1] = 0u; // mask
                    sm_ctrl[2] = static_cast<std::uint32_t>(n_top); // rem
                }
                sycl::group_barrier(grp);
                for (int pass = 0; pass < 4; ++pass) {
                    const std::uint32_t shift = static_cast<std::uint32_t>(24 - pass * 8);
                    const std::uint32_t prefix = sm_ctrl[0];
                    const std::uint32_t mask = sm_ctrl[1];
                    sm_hist[tid] = 0u;
                    sycl::group_barrier(grp);
                    for (std::size_t b = tid; b < n_pool; b += 256) {
                        const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(scores_scratch[b]);
                        const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                        if ((ord & mask) == prefix) {
                            const std::uint32_t bin = (ord >> shift) & 0xFFu;
                            sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                             sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>(sm_hist[bin]).fetch_add(1u);
                        }
                    }
                    sycl::group_barrier(grp);
                    if (tid == 0) {
                        std::uint32_t rem = sm_ctrl[2];
                        std::uint32_t chosen = 0u;
                        for (int bin = 255; bin >= 0; --bin) {
                            const std::uint32_t cnt = sm_hist[bin];
                            if (rem <= cnt) {
                                chosen = static_cast<std::uint32_t>(bin);
                                break;
                            }
                            rem -= cnt;
                        }
                        sm_ctrl[0] = prefix | (chosen << shift);
                        sm_ctrl[1] = mask | (0xFFu << shift);
                        sm_ctrl[2] = rem;
                    }
                    sycl::group_barrier(grp);
                }
                const std::uint32_t thresh_ord = sm_ctrl[0];
                std::uint32_t tie_need = sm_ctrl[2];
                for (std::size_t b = tid; b < n_pool; b += 256) {
                    const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(scores_scratch[b]);
                    const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                    if (ord > thresh_ord) {
                        for (int m = 0; m < kp; ++m) {
                            keep_mask_out[b * static_cast<std::size_t>(kp) + static_cast<std::size_t>(m)] = 1;
                        }
                    }
                }
                sycl::group_barrier(grp);
                if (tid == 0 && tie_need > 0u) {
                    for (std::size_t b = 0; b < n_pool; ++b) {
                        const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(scores_scratch[b]);
                        const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                        if (ord == thresh_ord) {
                            for (int m = 0; m < kp; ++m) {
                                keep_mask_out[b * static_cast<std::size_t>(kp) + static_cast<std::size_t>(m)] = 1;
                            }
                            if (--tie_need == 0u) break;
                        }
                    }
                }
            }
        });
    });
}

// GPU greedy argmax: 2-stage parallel multi-WG reduction writing int32 token id to out_id_dev.
void kernel_argmax_f32_single(const float* logits, std::int32_t* out_id_dev, std::size_t vocab) {
    if (!logits || !out_id_dev || vocab == 0) return;
    auto& q = get_sycl_queue();
    constexpr std::size_t LOCAL_SIZE = 256;
    constexpr std::size_t SG = 16;
    constexpr std::size_t NUM_SG = LOCAL_SIZE / SG;
    const std::size_t num_wg = std::min<std::size_t>(64, ceil_div(vocab, LOCAL_SIZE));

    float* part_val = nullptr;
    std::int32_t* part_idx = nullptr;
    if (num_wg > 1) {
        std::uint8_t* scr = static_cast<std::uint8_t*>(get_sycl_scratch(num_wg * 8 + 64));
        part_val = reinterpret_cast<float*>(scr);
        const std::size_t idx_off = ((num_wg * sizeof(float)) + 63u) & ~std::size_t(63u);
        part_idx = reinterpret_cast<std::int32_t*>(scr + idx_off);
    }

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_val(NUM_SG, h);
        sycl::local_accessor<std::int32_t, 1> sm_idx(NUM_SG, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg * LOCAL_SIZE), sycl::range<1>(LOCAL_SIZE)),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t wg_id = item.get_group(0);
            const std::size_t tid = item.get_local_id(0);
            const std::size_t sg_id = sg.get_group_id()[0];
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t global_id = wg_id * LOCAL_SIZE + tid;
            const std::size_t stride = num_wg * LOCAL_SIZE;
            float best_v = -std::numeric_limits<float>::infinity();
            std::int32_t best_i = 0x7FFFFFFF;
            if ((vocab % 4) == 0) {
                const std::size_t v4_n = vocab / 4;
                const auto* p4 = reinterpret_cast<const sycl::vec<float, 4>*>(logits);
                for (std::size_t i = global_id; i < v4_n; i += stride) {
                    const auto v = p4[i];
                    const std::int32_t base = static_cast<std::int32_t>(i * 4);
                    if (v[0] > best_v || (v[0] == best_v && base < best_i)) { best_v = v[0]; best_i = base; }
                    if (v[1] > best_v || (v[1] == best_v && base + 1 < best_i)) { best_v = v[1]; best_i = base + 1; }
                    if (v[2] > best_v || (v[2] == best_v && base + 2 < best_i)) { best_v = v[2]; best_i = base + 2; }
                    if (v[3] > best_v || (v[3] == best_v && base + 3 < best_i)) { best_v = v[3]; best_i = base + 3; }
                }
            } else {
                for (std::size_t i = global_id; i < vocab; i += stride) {
                    const float v = logits[i];
                    const std::int32_t ii = static_cast<std::int32_t>(i);
                    if (v > best_v || (v == best_v && ii < best_i)) {
                        best_v = v;
                        best_i = ii;
                    }
                }
            }
            #pragma unroll
            for (std::uint32_t offset = 8; offset > 0; offset >>= 1) {
                const float ov = sycl::shift_group_left(sg, best_v, offset);
                const std::int32_t oi = sycl::shift_group_left(sg, best_i, offset);
                if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
            }
            if (lane == 0) { sm_val[sg_id] = best_v; sm_idx[sg_id] = best_i; }
            sycl::group_barrier(item.get_group());
            if (sg_id == 0) {
                float gv = sm_val[lane];
                std::int32_t gi = sm_idx[lane];
                #pragma unroll
                for (std::uint32_t offset = 8; offset > 0; offset >>= 1) {
                    const float ov = sycl::shift_group_left(sg, gv, offset);
                    const std::int32_t oi = sycl::shift_group_left(sg, gi, offset);
                    if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
                }
                if (lane == 0) {
                    if (num_wg == 1) {
                        *out_id_dev = (gi == 0x7FFFFFFF) ? 0 : gi;
                    } else {
                        part_val[wg_id] = gv;
                        part_idx[wg_id] = gi;
                    }
                }
            }
        });
    });

    if (num_wg > 1) {
        constexpr std::size_t WG2 = 64;
        constexpr std::size_t SG2 = WG2 / SG; // 4 subgroups
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_val(SG2, h);
            sycl::local_accessor<std::int32_t, 1> sm_idx(SG2, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>(WG2), sycl::range<1>(WG2)),
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                const std::size_t tid = item.get_local_id(0);
                const std::size_t sg_id = sg.get_group_id()[0];
                const std::size_t lane = sg.get_local_id()[0];
                float best_v = (tid < num_wg) ? part_val[tid] : -std::numeric_limits<float>::infinity();
                std::int32_t best_i = (tid < num_wg) ? part_idx[tid] : 0x7FFFFFFF;
                #pragma unroll
                for (std::uint32_t offset = 8; offset > 0; offset >>= 1) {
                    const float ov = sycl::shift_group_left(sg, best_v, offset);
                    const std::int32_t oi = sycl::shift_group_left(sg, best_i, offset);
                    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
                }
                if (lane == 0) { sm_val[sg_id] = best_v; sm_idx[sg_id] = best_i; }
                sycl::group_barrier(item.get_group());
                if (sg_id == 0) {
                    float gv = (lane < SG2) ? sm_val[lane] : -std::numeric_limits<float>::infinity();
                    std::int32_t gi = (lane < SG2) ? sm_idx[lane] : 0x7FFFFFFF;
                    #pragma unroll
                    for (std::uint32_t offset = 2; offset > 0; offset >>= 1) {
                        const float ov = sycl::shift_group_left(sg, gv, offset);
                        const std::int32_t oi = sycl::shift_group_left(sg, gi, offset);
                        if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
                    }
                    if (lane == 0) *out_id_dev = (gi == 0x7FFFFFFF) ? 0 : gi;
                }
            });
        });
    }
}

// =========================================================================
// v0.9.7 Stage 2: Chunked Prefill Batch Kernels
// =========================================================================

void kernel_cast_f32_to_f16(const float* src, std::uint16_t* dst, std::size_t n) {
    if (n == 0) return;
    auto& q = get_sycl_queue();
    auto* d = reinterpret_cast<sycl::half*>(dst);
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        d[i[0]] = static_cast<sycl::half>(src[i[0]]);
    });
}
void kernel_cast_f16_to_f32(const std::uint16_t* src, float* dst, std::size_t n) {
    if (n == 0) return;
    auto& q = get_sycl_queue();
    const auto* s = reinterpret_cast<const sycl::half*>(src);
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        dst[i[0]] = static_cast<float>(s[i[0]]);
    });
}

void kernel_hc_broadcast_batch_f32(const float* emb, float* res_hc, int M, int hc, int embd) {
    if (M <= 0 || hc <= 0 || embd <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t embd_z = static_cast<std::size_t>(embd);
    const std::size_t hc_z = static_cast<std::size_t>(hc);
    // Coalesced float4 path: one 256-thread WG per token; each thread streams float4s
    // across all hc streams with no modulo/division. (~0.3 ms for 4K×4×2048 vs ~145 ms naive.)
    if ((embd & 3) == 0) {
        const std::size_t embd4 = embd_z >> 2;
        constexpr std::size_t WG = 256;
        const auto* emb4 = reinterpret_cast<const sycl::float4*>(emb);
        auto* res4 = reinterpret_cast<sycl::float4*>(res_hc);
        q.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(M) * WG, WG),
                       [=](sycl::nd_item<1> item) {
            const std::size_t t = item.get_group(0);
            const std::size_t tid = item.get_local_id(0);
            const sycl::float4* src = emb4 + t * embd4;
            sycl::float4* dst = res4 + (t * hc_z) * embd4;
            for (std::size_t c = tid; c < embd4; c += WG) {
                const sycl::float4 v = src[c];
                for (std::size_t s = 0; s < hc_z; ++s) {
                    dst[s * embd4 + c] = v;
                }
            }
        });
        return;
    }
    const std::size_t total = static_cast<std::size_t>(M) * hc_z * embd_z;
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const std::size_t d = idx[0] % embd_z;
        const std::size_t t = idx[0] / (hc_z * embd_z);
        res_hc[idx[0]] = emb[t * embd_z + d];
    });
}

void kernel_hc_xn_batch_f32_f16(const float* res_hc, const float* w_norm,
                                float* xn_f32, std::uint16_t* xn_f16,
                                int M, int hc, int embd, float eps) {
    if (M <= 0 || hc <= 0 || embd <= 0) return;
    auto& q = get_sycl_queue();
    auto* xn16 = reinterpret_cast<sycl::half*>(xn_f16);
    const std::size_t wg = 256;
    const std::size_t total_rows = static_cast<std::size_t>(M) * static_cast<std::size_t>(hc);
    q.parallel_for(sycl::nd_range<1>(total_rows * wg, wg), [=](sycl::nd_item<1> item) {
        const std::size_t row = item.get_group(0);
        const std::size_t s = row % static_cast<std::size_t>(hc);
        const std::size_t tid = item.get_local_id(0);
        const float* xs = res_hc + row * static_cast<std::size_t>(embd);
        const float* ws = w_norm + s * static_cast<std::size_t>(embd);
        float* yf = xn_f32 + row * static_cast<std::size_t>(embd);
        sycl::half* yh = xn16 + row * static_cast<std::size_t>(embd);
        float ss = 0.0f;
        for (int i = static_cast<int>(tid); i < embd; i += 256) ss += xs[i] * xs[i];
        ss = sycl::reduce_over_group(item.get_group(), ss, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(ss / static_cast<float>(embd) + eps);
        for (int i = static_cast<int>(tid); i < embd; i += 256) {
            const float v = xs[i] * inv * ws[i];
            yf[i] = v;
            yh[i] = static_cast<sycl::half>(v);
        }
    });
}

void kernel_hc_down_post_batch_f32(const float* down_out, std::uint16_t* lo_f16,
                                   float* inject, int M, int hc, int hc_lr, bool has_inject) {
    if (M <= 0 || hc_lr <= 0) return;
    auto& q = get_sycl_queue();
    const int n_total = hc_lr + (has_inject ? hc : 0);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    auto* lo = reinterpret_cast<sycl::half*>(lo_f16);
    const std::size_t total = static_cast<std::size_t>(M) * static_cast<std::size_t>(n_total);
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const std::size_t t = idx[0] / static_cast<std::size_t>(n_total);
        const int r = static_cast<int>(idx[0] % static_cast<std::size_t>(n_total));
        const float v = down_out[idx[0]] * inv_hc;
        if (r < hc_lr) {
            lo[t * static_cast<std::size_t>(hc_lr) + static_cast<std::size_t>(r)] =
                static_cast<sycl::half>(v / (1.0f + sycl::exp(-v)));
        } else if (has_inject && inject) {
            inject[t * static_cast<std::size_t>(hc) + static_cast<std::size_t>(r - hc_lr)] =
                2.0f / (1.0f + sycl::exp(-v));
        }
    });
}

void kernel_hc_mix_final_batch_f32(const float* xn_f32, const float* gate,
                                   float* mixed, std::uint16_t* mixed_f16,
                                   int M, int hc, int embd) {
    if (M <= 0 || hc <= 0 || embd <= 0) return;
    auto& q = get_sycl_queue();
    const float inv_hc = 1.0f / static_cast<float>(hc);
    auto* out16 = reinterpret_cast<sycl::half*>(mixed_f16);
    const std::size_t total = static_cast<std::size_t>(M) * static_cast<std::size_t>(embd);
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const std::size_t t = idx[0] / static_cast<std::size_t>(embd);
        const std::size_t i = idx[0] % static_cast<std::size_t>(embd);
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) {
            const std::size_t off = (t * static_cast<std::size_t>(hc) + static_cast<std::size_t>(s)) *
                                    static_cast<std::size_t>(embd) + i;
            const float g = gate[off];
            const float sig = 1.0f / (1.0f + sycl::exp(-g));
            acc += xn_f32[off] * sig;
        }
        const float v = acc * inv_hc;
        if (mixed) mixed[idx[0]] = v;
        if (out16) out16[idx[0]] = static_cast<sycl::half>(v);
    });
}

void kernel_hc_combine_batch_f32(float* res_hc, const float* block_out,
                                 const float* inject, int M, int hc, int embd) {
    if (M <= 0 || hc <= 0 || embd <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t e = static_cast<std::size_t>(embd);
    const std::size_t total = static_cast<std::size_t>(M) * static_cast<std::size_t>(hc) * e;
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const std::size_t i = idx[0] % e;
        const std::size_t tmp = idx[0] / e;
        const std::size_t s = tmp % static_cast<std::size_t>(hc);
        const std::size_t t = tmp / static_cast<std::size_t>(hc);
        res_hc[idx[0]] += block_out[t * e + i] * inject[t * static_cast<std::size_t>(hc) + s];
    });
}

void kernel_gdn_prep_batch_f32(const float* qkvz, const float* ba, const float* conv_w,
                               const float* hist_in, float* hist_out,
                               const float* dt, const float* a,
                               float* qn, float* kn, float* v_conv,
                               float* beta, float* gate,
                               int M, int qkv_stride, int qkv_dim, int z_dim, int conv_channels,
                               int n_k, int n_v, int S, int d_conv, float eps,
                               bool reset_hist) {
    (void)z_dim; (void)qkv_dim;
    if (M <= 0 || S <= 0) return;
    auto& q = get_sycl_queue();
    const int hist_rows = d_conv - 1;
    const int key_dim = n_k * S;
    const int total_heads = 2 * n_k + n_v;
    const std::size_t total_threads = static_cast<std::size_t>(M) * static_cast<std::size_t>(total_heads) * static_cast<std::size_t>(S);
    const std::size_t wg_sz = static_cast<std::size_t>(S);
    q.parallel_for(sycl::nd_range<1>(total_threads, wg_sz), [=](sycl::nd_item<1> item) {
        const std::size_t gid = item.get_global_id(0);
        const int c = static_cast<int>(gid % wg_sz);
        const std::size_t th = gid / wg_sz;
        const int t = static_cast<int>(th / static_cast<std::size_t>(total_heads));
        const int hh = static_cast<int>(th % static_cast<std::size_t>(total_heads));
        const bool is_q = (hh < n_k);
        const bool is_k = (!is_q && hh < 2 * n_k);
        const int head = is_q ? hh : (is_k ? (hh - n_k) : (hh - 2 * n_k));
        const int ch = is_q ? (head * S + c)
                            : (is_k ? (key_dim + head * S + c) : (2 * key_dim + head * S + c));
        const float* wc = conv_w + static_cast<std::size_t>(ch) * d_conv;
        float acc = 0.0f;
        for (int k = 0; k < d_conv; ++k) {
            const int pos = t - (hist_rows - k);
            float v = 0.0f;
            if (pos >= 0) {
                v = qkvz[static_cast<std::size_t>(pos) * static_cast<std::size_t>(qkv_stride) + static_cast<std::size_t>(ch)];
            } else {
                v = reset_hist ? 0.0f : hist_in[static_cast<std::size_t>(pos + hist_rows) * static_cast<std::size_t>(conv_channels) + static_cast<std::size_t>(ch)];
            }
            acc += wc[k] * v;
        }
        const float silu = acc / (1.0f + sycl::exp(-acc));
        if (is_q || is_k) {
            float* out_head = (is_q ? qn : kn) + static_cast<std::size_t>(t) * static_cast<std::size_t>(key_dim) +
                              static_cast<std::size_t>(head * S);
            float ssq = silu * silu;
            ssq = sycl::reduce_over_group(item.get_group(), ssq, sycl::plus<float>());
            out_head[c] = silu / sycl::sqrt(ssq + eps);
        } else {
            v_conv[static_cast<std::size_t>(t) * static_cast<std::size_t>(n_v * S) +
                   static_cast<std::size_t>(head * S + c)] = silu;
        }
        if (hh == 0) {
            for (int hv = c; hv < n_v; hv += S) {
                const float bv = ba[static_cast<std::size_t>(t) * static_cast<std::size_t>(2 * n_v) + hv];
                beta[static_cast<std::size_t>(t) * static_cast<std::size_t>(n_v) + hv] = 1.0f / (1.0f + sycl::exp(-bv));
                const float al = ba[static_cast<std::size_t>(t) * static_cast<std::size_t>(2 * n_v) + n_v + hv] + dt[hv];
                float sp;
                if (al > 20.0f) sp = al;
                else if (al < -20.0f) sp = sycl::exp(al);
                else sp = sycl::log(1.0f + sycl::exp(al));
                gate[static_cast<std::size_t>(t) * static_cast<std::size_t>(n_v) + hv] = sp * a[hv];
            }
        }
        if (hist_out && t == M - 1) {
            for (int k = 0; k < hist_rows; ++k) {
                const int src_t = M - hist_rows + k;
                float hv = 0.0f;
                if (src_t >= 0) hv = qkvz[static_cast<std::size_t>(src_t) * static_cast<std::size_t>(qkv_stride) + static_cast<std::size_t>(ch)];
                else hv = reset_hist ? 0.0f : hist_in[static_cast<std::size_t>(src_t + hist_rows) * static_cast<std::size_t>(conv_channels) + static_cast<std::size_t>(ch)];
                hist_out[static_cast<std::size_t>(k) * static_cast<std::size_t>(conv_channels) + static_cast<std::size_t>(ch)] = hv;
            }
        }
    });
}

// =========================================================================
// v0.9.8 Step 3: XMX/DPAS GDN WY Chunkwise Pipeline (S == 128)
// Uses 3-term scaled hi+lo FP16 split on XMX (FP32 accumulation) for ~FP32
// precision, an exact FP32 SLM forward solve for U, and XMX output/state GEMMs.
// =========================================================================
namespace {

constexpr float GDN_HILO_SCALE = 1024.0f;
constexpr float GDN_HILO_INV_SCALE = 1.0f / 1024.0f;
constexpr int GDN_CS_STRIDE = 160;

inline void gdn_split_hilo_f16(float v, sycl::half& hi, sycl::half& lo) {
    hi = static_cast<sycl::half>(v);
    lo = static_cast<sycl::half>((v - static_cast<float>(hi)) * GDN_HILO_SCALE);
}

void gdn_wy_prep_kq_kernel(const float* kn, const float* qn,
                           int s0, int L, int n_k, int n_k_eff,
                           sycl::half* kq_hi, sycl::half* kq_lo) {
    if (L <= 0 || n_k_eff <= 0) return;
    auto& q = get_sycl_queue();
    constexpr int S = 128;
    q.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(n_k_eff) * 128, 128),
                   [=](sycl::nd_item<1> item) {
        const int kh = static_cast<int>(item.get_group(0));
        const std::size_t tid = item.get_local_id(0);
        sycl::half* dst_hi = kq_hi + static_cast<std::size_t>(kh) * 128 * S;
        sycl::half* dst_lo = kq_lo + static_cast<std::size_t>(kh) * 128 * S;
        for (std::size_t idx = tid; idx < 128u * S; idx += 128u) {
            const int row = static_cast<int>(idx >> 7);
            const int col = static_cast<int>(idx & 127u);
            float val = 0.0f;
            if (row < L) {
                val = kn[static_cast<std::size_t>(s0 + row) * static_cast<std::size_t>(n_k * S) +
                         static_cast<std::size_t>(kh * S + col)];
            } else if (row >= 64 && row < 64 + L) {
                val = qn[static_cast<std::size_t>(s0 + row - 64) * static_cast<std::size_t>(n_k * S) +
                         static_cast<std::size_t>(kh * S + col)];
            }
            sycl::half hi, lo;
            gdn_split_hilo_f16(val, hi, lo);
            dst_hi[idx] = hi;
            dst_lo[idx] = lo;
        }
    });
}

void gdn_wy_gram_xmx_kernel(const sycl::half* kq_hi, const sycl::half* kq_lo,
                            float* G_gram, int n_k_eff) {
    if (n_k_eff <= 0) return;
    auto& q = get_sycl_queue();
    constexpr int K = 128;
    constexpr int N = 64;
    // 2 WGs per key head: each WG computes 64x64 using 8 subgroups (8x64 each).
    const std::size_t total_wg = static_cast<std::size_t>(n_k_eff) * 2;
    q.submit([&](sycl::handler& h) {
        struct GdnGramXmxKernel {
            const sycl::half* kq_hi;
            const sycl::half* kq_lo;
            float* G_gram;
            int n_k_eff;

            [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
                auto sg = item.get_sub_group();
                const int wg_id = static_cast<int>(item.get_group(0));
                const int kh = wg_id >> 1;
                const int wg_m = wg_id & 1;
                if (kh >= n_k_eff) return;
                const int m0 = wg_m * 64 + static_cast<int>(sg.get_group_id()[0]) * 8;
                const sycl::half* A_hi = kq_hi + static_cast<std::size_t>(kh) * K * K;
                const sycl::half* A_lo = kq_lo + static_cast<std::size_t>(kh) * K * K;
                float* C_base = G_gram + static_cast<std::size_t>(kh) * K * N;

                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::a,
                                     8, 16, syclex::layout::row_major> tA_hi, tA_lo;
                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::b,
                                     16, 16, syclex::layout::col_major> tB_hi[4], tB_lo[4];
                syclex::joint_matrix<sycl::sub_group, float, syclex::use::accumulator,
                                     8, 16> tC_hi[4], tC_lo[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    syclex::joint_matrix_fill(sg, tC_hi[j], 0.0f);
                    syclex::joint_matrix_fill(sg, tC_lo[j], 0.0f);
                }
                for (int k0 = 0; k0 < K; k0 += 16) {
                    auto pA_hi = sycl::address_space_cast<
                        sycl::access::address_space::global_space,
                        sycl::access::decorated::no>(A_hi + m0 * K + k0);
                    auto pA_lo = sycl::address_space_cast<
                        sycl::access::address_space::global_space,
                        sycl::access::decorated::no>(A_lo + m0 * K + k0);
                    syclex::joint_matrix_load(sg, tA_hi, pA_hi, K);
                    syclex::joint_matrix_load(sg, tA_lo, pA_lo, K);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int n0 = j * 16;
                        auto pB_hi = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(A_hi + n0 * K + k0);
                        auto pB_lo = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(A_lo + n0 * K + k0);
                        syclex::joint_matrix_load(sg, tB_hi[j], pB_hi, K);
                        syclex::joint_matrix_load(sg, tB_lo[j], pB_lo, K);
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        syclex::joint_matrix_mad(sg, tC_hi[j], tA_hi, tB_hi[j], tC_hi[j]);
                        syclex::joint_matrix_mad(sg, tC_lo[j], tA_hi, tB_lo[j], tC_lo[j]);
                        syclex::joint_matrix_mad(sg, tC_lo[j], tA_lo, tB_hi[j], tC_lo[j]);
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    auto wd_hi = sycl::ext::oneapi::detail::get_wi_data(sg, tC_hi[j]);
                    auto wd_lo = sycl::ext::oneapi::detail::get_wi_data(sg, tC_lo[j]);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        wd_hi[e] = wd_hi[e] + wd_lo[e] * GDN_HILO_INV_SCALE;
                    }
                    auto pC = sycl::address_space_cast<
                        sycl::access::address_space::global_space,
                        sycl::access::decorated::no>(C_base + m0 * N + j * 16);
                    syclex::joint_matrix_store(sg, tC_hi[j], pC, N, syclex::layout::row_major);
                }
            }
        };
        h.parallel_for(sycl::nd_range<1>(total_wg * 128, 128), GdnGramXmxKernel{kq_hi, kq_lo, G_gram, n_k_eff});
    });
}

void gdn_wy_decay_kernel(const float* G_gram, const float* gate, const float* beta,
                         int s0, int L, int n_v, int n_k_eff,
                         float* A_tr, sycl::half* W_hi, sycl::half* W_lo, float* cs_info) {
    if (n_v <= 0) return;
    auto& q = get_sycl_queue();
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> cs_slm(64, h);
        sycl::local_accessor<float, 1> exp_cs_slm(64, h);
        sycl::local_accessor<float, 1> exp_end_slm(64, h);
        sycl::local_accessor<float, 1> e_end_slm(1, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(n_v) * 128, 128),
                       [=](sycl::nd_item<1> item) {
            const int hv = static_cast<int>(item.get_group(0));
            const int kh = hv % n_k_eff;
            const std::size_t tid = item.get_local_id(0);
            if (tid == 0) {
                float run = 0.0f;
                for (int t = 0; t < L; ++t) {
                    run += gate[static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_v) +
                                static_cast<std::size_t>(hv)];
                    cs_slm[t] = run;
                    exp_cs_slm[t] = sycl::exp(run);
                }
                const float cs_end = (L > 0) ? cs_slm[L - 1] : 0.0f;
                e_end_slm[0] = sycl::exp(cs_end);
                for (int t = 0; t < L; ++t) {
                    exp_end_slm[t] = sycl::exp(cs_end - cs_slm[t]);
                }
                for (int t = L; t < 64; ++t) {
                    exp_cs_slm[t] = 0.0f;
                    exp_end_slm[t] = 0.0f;
                }
                float* ci = cs_info + static_cast<std::size_t>(hv) * GDN_CS_STRIDE;
                ci[128] = e_end_slm[0];
            }
            sycl::group_barrier(item.get_group());
            float* ci = cs_info + static_cast<std::size_t>(hv) * GDN_CS_STRIDE;
            for (int t = static_cast<int>(tid); t < 64; t += 128) {
                ci[t] = exp_cs_slm[t];
                ci[64 + t] = exp_end_slm[t];
            }
            const float* G_kh = G_gram + static_cast<std::size_t>(kh) * 128 * 64;
            float* A_h = A_tr + static_cast<std::size_t>(hv) * 64 * 64;
            sycl::half* Wh = W_hi + static_cast<std::size_t>(hv) * 64 * 64;
            sycl::half* Wl = W_lo + static_cast<std::size_t>(hv) * 64 * 64;
            for (std::size_t idx = tid; idx < 64u * 64u; idx += 128u) {
                const int t = static_cast<int>(idx >> 6);
                const int r = static_cast<int>(idx & 63u);
                float a = 0.0f, w = 0.0f;
                if (t < L && r <= t) {
                    const float dec = sycl::exp(cs_slm[t] - cs_slm[r]);
                    w = dec * G_kh[static_cast<std::size_t>(64 + t) * 64 + static_cast<std::size_t>(r)];
                    if (r < t) {
                        const float bt = beta[static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_v) +
                                              static_cast<std::size_t>(hv)];
                        a = bt * dec * G_kh[static_cast<std::size_t>(t) * 64 + static_cast<std::size_t>(r)];
                    }
                }
                A_h[idx] = a;
                sycl::half wh, wl;
                gdn_split_hilo_f16(w, wh, wl);
                Wh[idx] = wh;
                Wl[idx] = wl;
            }
        });
    });
}

void gdn_wy_split_state_kernel(const float* state, sycl::half* M_hi, sycl::half* M_lo, int n_v) {
    if (n_v <= 0) return;
    auto& q = get_sycl_queue();
    q.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(n_v) * 128, 128),
                   [=](sycl::nd_item<1> item) {
        const int hv = static_cast<int>(item.get_group(0));
        const std::size_t tid = item.get_local_id(0);
        const std::size_t base = static_cast<std::size_t>(hv) * 128u * 128u;
        for (std::size_t idx = tid; idx < 128u * 128u; idx += 128u) {
            const float v = state[base + idx];
            sycl::half hi, lo;
            gdn_split_hilo_f16(v, hi, lo);
            M_hi[base + idx] = hi;
            M_lo[base + idx] = lo;
        }
    });
}

void gdn_wy_m0kq_xmx_kernel(const sycl::half* kq_hi, const sycl::half* kq_lo,
                            const sycl::half* M_hi, const sycl::half* M_lo,
                            float* M0KQ, int n_v, int n_k_eff) {
    if (n_v <= 0) return;
    auto& q = get_sycl_queue();
    constexpr int S = 128;
    // 4 WGs per value head: each WG handles 32 rows x 128 cols, 8 subgroups (16x32 each).
    const std::size_t total_wg = static_cast<std::size_t>(n_v) * 4;
    q.submit([&](sycl::handler& h) {
        struct GdnM0KQXmxKernel {
            const sycl::half* kq_hi;
            const sycl::half* kq_lo;
            const sycl::half* M_hi;
            const sycl::half* M_lo;
            float* M0KQ;
            int n_v, n_k_eff;

            auto get(syclexp::properties_tag) const {
                return syclexp::properties{sycl::ext::intel::experimental::grf_size<256>};
            }

            [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
                auto sg = item.get_sub_group();
                const int wg_id = static_cast<int>(item.get_group(0));
                const int hv = wg_id >> 2;
                const int wg_m = wg_id & 3;
                if (hv >= n_v) return;
                const int kh = hv % n_k_eff;
                const int sg_id = static_cast<int>(sg.get_group_id()[0]);
                const int sg_m = sg_id >> 2; // 0..1
                const int sg_n = sg_id & 3;  // 0..3
                const int m0 = wg_m * 32 + sg_m * 16;
                const int n0 = sg_n * 32;

                const sycl::half* A_hi = kq_hi + static_cast<std::size_t>(kh) * S * S;
                const sycl::half* A_lo = kq_lo + static_cast<std::size_t>(kh) * S * S;
                const sycl::half* B_hi = M_hi + static_cast<std::size_t>(hv) * S * S;
                const sycl::half* B_lo = M_lo + static_cast<std::size_t>(hv) * S * S;
                float* C_base = M0KQ + static_cast<std::size_t>(hv) * S * S;

                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::a,
                                     8, 16, syclex::layout::row_major> tA_hi[2], tA_lo[2];
                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::b,
                                     16, 16, syclex::layout::col_major> tB_hi[2], tB_lo[2];
                syclex::joint_matrix<sycl::sub_group, float, syclex::use::accumulator,
                                     8, 16> tC_hi[2][2], tC_lo[2][2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        syclex::joint_matrix_fill(sg, tC_hi[i][j], 0.0f);
                        syclex::joint_matrix_fill(sg, tC_lo[i][j], 0.0f);
                    }
                }
                for (int k0 = 0; k0 < S; k0 += 16) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        auto pA_hi = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(A_hi + (m0 + i * 8) * S + k0);
                        auto pA_lo = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(A_lo + (m0 + i * 8) * S + k0);
                        syclex::joint_matrix_load(sg, tA_hi[i], pA_hi, S);
                        syclex::joint_matrix_load(sg, tA_lo[i], pA_lo, S);
                    }
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        auto pB_hi = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(B_hi + (n0 + j * 16) * S + k0);
                        auto pB_lo = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(B_lo + (n0 + j * 16) * S + k0);
                        syclex::joint_matrix_load(sg, tB_hi[j], pB_hi, S);
                        syclex::joint_matrix_load(sg, tB_lo[j], pB_lo, S);
                    }
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            syclex::joint_matrix_mad(sg, tC_hi[i][j], tA_hi[i], tB_hi[j], tC_hi[i][j]);
                            syclex::joint_matrix_mad(sg, tC_lo[i][j], tA_hi[i], tB_lo[j], tC_lo[i][j]);
                            syclex::joint_matrix_mad(sg, tC_lo[i][j], tA_lo[i], tB_hi[j], tC_lo[i][j]);
                        }
                    }
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        auto wd_hi = sycl::ext::oneapi::detail::get_wi_data(sg, tC_hi[i][j]);
                        auto wd_lo = sycl::ext::oneapi::detail::get_wi_data(sg, tC_lo[i][j]);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            wd_hi[e] = wd_hi[e] + wd_lo[e] * GDN_HILO_INV_SCALE;
                        }
                        auto pC = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(C_base + (m0 + i * 8) * S + (n0 + j * 16));
                        syclex::joint_matrix_store(sg, tC_hi[i][j], pC, S, syclex::layout::row_major);
                    }
                }
            }
        };
        h.parallel_for(sycl::nd_range<1>(total_wg * 128, 128),
                       GdnM0KQXmxKernel{kq_hi, kq_lo, M_hi, M_lo, M0KQ, n_v, n_k_eff});
    });
}

void gdn_wy_forward_solve_kernel(const float* M0KQ, const float* A_tr, const float* cs_info,
                                 const float* v_conv, const float* beta,
                                 int s0, int L, int n_v, bool m0_zero,
                                 sycl::half* U_hi, sycl::half* U_lo,
                                 sycl::half* UexpT_hi, sycl::half* UexpT_lo) {
    if (n_v <= 0) return;
    auto& q = get_sycl_queue();
    constexpr int S = 128;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> A_slm(64 * 64, h);
        sycl::local_accessor<float, 1> U_slm(64 * 128, h);
        sycl::local_accessor<float, 1> exp_cs_slm(64, h);
        sycl::local_accessor<float, 1> exp_end_slm(64, h);
        sycl::local_accessor<float, 1> beta_slm(64, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(n_v) * 128, 128),
                       [=](sycl::nd_item<1> item) {
            const int hv = static_cast<int>(item.get_group(0));
            const std::size_t tid = item.get_local_id(0);
            const float* A_h = A_tr + static_cast<std::size_t>(hv) * 64 * 64;
            const float* ci = cs_info + static_cast<std::size_t>(hv) * GDN_CS_STRIDE;
            for (std::size_t idx = tid; idx < 64u * 64u; idx += 128u) {
                A_slm[idx] = A_h[idx];
            }
            if (tid < 64) {
                exp_cs_slm[tid] = ci[tid];
                exp_end_slm[tid] = ci[64 + tid];
                beta_slm[tid] = (static_cast<int>(tid) < L)
                    ? beta[static_cast<std::size_t>(s0 + static_cast<int>(tid)) * static_cast<std::size_t>(n_v) +
                           static_cast<std::size_t>(hv)]
                    : 0.0f;
            }
            sycl::group_barrier(item.get_group());
            const int i = static_cast<int>(tid); // 0..127
            const float* M0_h = M0KQ + static_cast<std::size_t>(hv) * S * S;
            sycl::half* Uh = U_hi + static_cast<std::size_t>(hv) * 64 * S;
            sycl::half* Ul = U_lo + static_cast<std::size_t>(hv) * 64 * S;
            sycl::half* UTh = UexpT_hi + static_cast<std::size_t>(hv) * S * 64;
            sycl::half* UTl = UexpT_lo + static_cast<std::size_t>(hv) * S * 64;
            for (int t = 0; t < L; ++t) {
                const float m0k = m0_zero ? 0.0f : M0_h[static_cast<std::size_t>(t) * S + static_cast<std::size_t>(i)];
                const float vt = v_conv[(static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_v) +
                                         static_cast<std::size_t>(hv)) * S + static_cast<std::size_t>(i)];
                float acc = beta_slm[t] * (vt - exp_cs_slm[t] * m0k);
                for (int r = 0; r < t; ++r) {
                    acc -= A_slm[static_cast<std::size_t>(t) * 64 + static_cast<std::size_t>(r)] *
                           U_slm[static_cast<std::size_t>(r) * S + static_cast<std::size_t>(i)];
                }
                U_slm[static_cast<std::size_t>(t) * S + static_cast<std::size_t>(i)] = acc;
                sycl::half hi, lo;
                gdn_split_hilo_f16(acc, hi, lo);
                Uh[static_cast<std::size_t>(t) * S + static_cast<std::size_t>(i)] = hi;
                Ul[static_cast<std::size_t>(t) * S + static_cast<std::size_t>(i)] = lo;
                const float ue = exp_end_slm[t] * acc;
                gdn_split_hilo_f16(ue, hi, lo);
                UTh[static_cast<std::size_t>(i) * 64 + static_cast<std::size_t>(t)] = hi;
                UTl[static_cast<std::size_t>(i) * 64 + static_cast<std::size_t>(t)] = lo;
            }
            for (int t = L; t < 64; ++t) {
                Uh[static_cast<std::size_t>(t) * S + static_cast<std::size_t>(i)] = static_cast<sycl::half>(0.0f);
                Ul[static_cast<std::size_t>(t) * S + static_cast<std::size_t>(i)] = static_cast<sycl::half>(0.0f);
                UTh[static_cast<std::size_t>(i) * 64 + static_cast<std::size_t>(t)] = static_cast<sycl::half>(0.0f);
                UTl[static_cast<std::size_t>(i) * 64 + static_cast<std::size_t>(t)] = static_cast<sycl::half>(0.0f);
            }
        });
    });
}

void gdn_wy_out_xmx_kernel(const sycl::half* W_hi, const sycl::half* W_lo,
                           const sycl::half* U_hi, const sycl::half* U_lo,
                           const float* M0KQ, const float* cs_info,
                           float* attn_out, int s0, int L, int n_v, bool m0_zero) {
    if (n_v <= 0 || L <= 0) return;
    auto& q = get_sycl_queue();
    constexpr int S = 128;
    const float q_scale = 1.0f / sycl::sqrt(static_cast<float>(S));
    // 2 WGs per value head: each WG handles 32 rows x 128 cols, 8 subgroups (16x32 each).
    const std::size_t total_wg = static_cast<std::size_t>(n_v) * 2;
    q.submit([&](sycl::handler& h) {
        struct GdnOutXmxKernel {
            const sycl::half* W_hi;
            const sycl::half* W_lo;
            const sycl::half* U_hi;
            const sycl::half* U_lo;
            const float* M0KQ;
            const float* cs_info;
            float* attn_out;
            int s0, L, n_v;
            bool m0_zero;
            float q_scale;

            [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
                auto sg = item.get_sub_group();
                const int wg_id = static_cast<int>(item.get_group(0));
                const int hv = wg_id >> 1;
                const int wg_m = wg_id & 1;
                if (hv >= n_v) return;
                const int sg_id = static_cast<int>(sg.get_group_id()[0]);
                const int sg_m = sg_id >> 2;
                const int sg_n = sg_id & 3;
                const int m0 = wg_m * 32 + sg_m * 16;
                const int n0 = sg_n * 32;

                const sycl::half* A_hi = W_hi + static_cast<std::size_t>(hv) * 64 * 64;
                const sycl::half* A_lo = W_lo + static_cast<std::size_t>(hv) * 64 * 64;
                const sycl::half* B_hi = U_hi + static_cast<std::size_t>(hv) * 64 * S;
                const sycl::half* B_lo = U_lo + static_cast<std::size_t>(hv) * 64 * S;
                const float* M0_base = M0KQ + static_cast<std::size_t>(hv) * S * S;
                const float* ci = cs_info + static_cast<std::size_t>(hv) * GDN_CS_STRIDE;

                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::a,
                                     8, 16, syclex::layout::row_major> tA_hi[2], tA_lo[2];
                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::b,
                                     16, 16, syclex::layout::row_major> tB_hi[2], tB_lo[2];
                syclex::joint_matrix<sycl::sub_group, float, syclex::use::accumulator,
                                     8, 16> tC_hi[2][2], tC_lo[2][2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        syclex::joint_matrix_fill(sg, tC_hi[i][j], 0.0f);
                        syclex::joint_matrix_fill(sg, tC_lo[i][j], 0.0f);
                    }
                }
                for (int k0 = 0; k0 < 64; k0 += 16) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        auto pA_hi = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(A_hi + (m0 + i * 8) * 64 + k0);
                        auto pA_lo = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(A_lo + (m0 + i * 8) * 64 + k0);
                        syclex::joint_matrix_load(sg, tA_hi[i], pA_hi, 64);
                        syclex::joint_matrix_load(sg, tA_lo[i], pA_lo, 64);
                    }
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        auto pB_hi = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(B_hi + k0 * S + (n0 + j * 16));
                        auto pB_lo = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(B_lo + k0 * S + (n0 + j * 16));
                        syclex::joint_matrix_load(sg, tB_hi[j], pB_hi, S);
                        syclex::joint_matrix_load(sg, tB_lo[j], pB_lo, S);
                    }
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            syclex::joint_matrix_mad(sg, tC_hi[i][j], tA_hi[i], tB_hi[j], tC_hi[i][j]);
                            syclex::joint_matrix_mad(sg, tC_lo[i][j], tA_hi[i], tB_lo[j], tC_lo[i][j]);
                            syclex::joint_matrix_mad(sg, tC_lo[i][j], tA_lo[i], tB_hi[j], tC_lo[i][j]);
                        }
                    }
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        auto wd_hi = sycl::ext::oneapi::detail::get_wi_data(sg, tC_hi[i][j]);
                        auto wd_lo = sycl::ext::oneapi::detail::get_wi_data(sg, tC_lo[i][j]);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            auto [rr, cc] = wd_hi[e].get_coord();
                            const int row = m0 + i * 8 + static_cast<int>(rr);
                            const int col = n0 + j * 16 + static_cast<int>(cc);
                            if (row < L) {
                                const float val = static_cast<float>(wd_hi[e]) +
                                                  static_cast<float>(wd_lo[e]) * GDN_HILO_INV_SCALE;
                                const float m0q = m0_zero ? 0.0f
                                    : M0_base[static_cast<std::size_t>(64 + row) * S + static_cast<std::size_t>(col)];
                                const float ecs = ci[row];
                                const std::size_t out_off =
                                    (static_cast<std::size_t>(s0 + row) * static_cast<std::size_t>(n_v) +
                                     static_cast<std::size_t>(hv)) * S + static_cast<std::size_t>(col);
                                attn_out[out_off] = q_scale * (ecs * m0q + val);
                            }
                        }
                    }
                }
            }
        };
        h.parallel_for(sycl::nd_range<1>(total_wg * 128, 128),
                       GdnOutXmxKernel{W_hi, W_lo, U_hi, U_lo, M0KQ, cs_info,
                                       attn_out, s0, L, n_v, m0_zero, q_scale});
    });
}

void gdn_wy_state_xmx_kernel(const sycl::half* UexpT_hi, const sycl::half* UexpT_lo,
                             const sycl::half* kq_hi, const sycl::half* kq_lo,
                             float* state, sycl::half* M_hi, sycl::half* M_lo,
                             const float* cs_info, int n_v, int n_k_eff, bool rst_first) {
    if (n_v <= 0) return;
    auto& q = get_sycl_queue();
    constexpr int S = 128;
    // 4 WGs per value head: each WG handles 32 rows x 128 cols, 8 subgroups (16x32 each).
    const std::size_t total_wg = static_cast<std::size_t>(n_v) * 4;
    q.submit([&](sycl::handler& h) {
        struct GdnStateXmxKernel {
            const sycl::half* UexpT_hi;
            const sycl::half* UexpT_lo;
            const sycl::half* kq_hi;
            const sycl::half* kq_lo;
            float* state;
            sycl::half* M_hi;
            sycl::half* M_lo;
            const float* cs_info;
            int n_v, n_k_eff;
            bool rst_first;

            [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
                auto sg = item.get_sub_group();
                const int wg_id = static_cast<int>(item.get_group(0));
                const int hv = wg_id >> 2;
                const int wg_m = wg_id & 3;
                if (hv >= n_v) return;
                const int kh = hv % n_k_eff;
                const int sg_id = static_cast<int>(sg.get_group_id()[0]);
                const int sg_m = sg_id >> 2;
                const int sg_n = sg_id & 3;
                const int m0 = wg_m * 32 + sg_m * 16;
                const int n0 = sg_n * 32;

                const sycl::half* A_hi = UexpT_hi + static_cast<std::size_t>(hv) * S * 64;
                const sycl::half* A_lo = UexpT_lo + static_cast<std::size_t>(hv) * S * 64;
                const sycl::half* B_hi = kq_hi + static_cast<std::size_t>(kh) * S * S;
                const sycl::half* B_lo = kq_lo + static_cast<std::size_t>(kh) * S * S;
                float* st_h = state + static_cast<std::size_t>(hv) * S * S;
                sycl::half* mh_h = M_hi + static_cast<std::size_t>(hv) * S * S;
                sycl::half* ml_h = M_lo + static_cast<std::size_t>(hv) * S * S;
                const float e_end = cs_info[static_cast<std::size_t>(hv) * GDN_CS_STRIDE + 128];

                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::a,
                                     8, 16, syclex::layout::row_major> tA_hi[2], tA_lo[2];
                syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::b,
                                     16, 16, syclex::layout::row_major> tB_hi[2], tB_lo[2];
                syclex::joint_matrix<sycl::sub_group, float, syclex::use::accumulator,
                                     8, 16> tC_hi[2][2], tC_lo[2][2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        syclex::joint_matrix_fill(sg, tC_hi[i][j], 0.0f);
                        syclex::joint_matrix_fill(sg, tC_lo[i][j], 0.0f);
                    }
                }
                for (int k0 = 0; k0 < 64; k0 += 16) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        auto pA_hi = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(A_hi + (m0 + i * 8) * 64 + k0);
                        auto pA_lo = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(A_lo + (m0 + i * 8) * 64 + k0);
                        syclex::joint_matrix_load(sg, tA_hi[i], pA_hi, 64);
                        syclex::joint_matrix_load(sg, tA_lo[i], pA_lo, 64);
                    }
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        auto pB_hi = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(B_hi + k0 * S + (n0 + j * 16));
                        auto pB_lo = sycl::address_space_cast<
                            sycl::access::address_space::global_space,
                            sycl::access::decorated::no>(B_lo + k0 * S + (n0 + j * 16));
                        syclex::joint_matrix_load(sg, tB_hi[j], pB_hi, S);
                        syclex::joint_matrix_load(sg, tB_lo[j], pB_lo, S);
                    }
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            syclex::joint_matrix_mad(sg, tC_hi[i][j], tA_hi[i], tB_hi[j], tC_hi[i][j]);
                            syclex::joint_matrix_mad(sg, tC_lo[i][j], tA_hi[i], tB_lo[j], tC_lo[i][j]);
                            syclex::joint_matrix_mad(sg, tC_lo[i][j], tA_lo[i], tB_hi[j], tC_lo[i][j]);
                        }
                    }
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        auto wd_hi = sycl::ext::oneapi::detail::get_wi_data(sg, tC_hi[i][j]);
                        auto wd_lo = sycl::ext::oneapi::detail::get_wi_data(sg, tC_lo[i][j]);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            auto [rr, cc] = wd_hi[e].get_coord();
                            const int row = m0 + i * 8 + static_cast<int>(rr);
                            const int col = n0 + j * 16 + static_cast<int>(cc);
                            const std::size_t idx = static_cast<std::size_t>(row) * S + static_cast<std::size_t>(col);
                            const float val = static_cast<float>(wd_hi[e]) +
                                              static_cast<float>(wd_lo[e]) * GDN_HILO_INV_SCALE;
                            const float old_m = rst_first ? 0.0f : st_h[idx];
                            const float nv = old_m * e_end + val;
                            st_h[idx] = nv;
                            sycl::half h16, l16;
                            gdn_split_hilo_f16(nv, h16, l16);
                            mh_h[idx] = h16;
                            ml_h[idx] = l16;
                        }
                    }
                }
            }
        };
        h.parallel_for(sycl::nd_range<1>(total_wg * 128, 128),
                       GdnStateXmxKernel{UexpT_hi, UexpT_lo, kq_hi, kq_lo,
                                         state, M_hi, M_lo, cs_info, n_v, n_k_eff, rst_first});
    });
}

void gdn_wy_state_update_xmx_impl(float* state, const float* qn, const float* kn,
                                  const float* v_conv, const float* gate, const float* beta,
                                  float* attn_out, int M, int n_v, int n_k, bool reset_state) {
    auto& q = get_sycl_queue();
    constexpr int S = 128;
    constexpr int CHUNK = 64;
    const int n_k_eff = std::max(1, std::min(n_k, n_v));
    const std::size_t nkz = static_cast<std::size_t>(n_k_eff);
    const std::size_t nvz = static_cast<std::size_t>(n_v);
    auto al = [](std::size_t b) { return (b + 255u) & ~std::size_t(255u); };
    const std::size_t sz_KQ_hi = al(nkz * 128u * S * sizeof(sycl::half));
    const std::size_t sz_KQ_lo = sz_KQ_hi;
    const std::size_t sz_G = al(nkz * 128u * 64u * sizeof(float));
    const std::size_t sz_A = al(nvz * 64u * 64u * sizeof(float));
    const std::size_t sz_Wh = al(nvz * 64u * 64u * sizeof(sycl::half));
    const std::size_t sz_Wl = sz_Wh;
    const std::size_t sz_cs = al(nvz * GDN_CS_STRIDE * sizeof(float));
    const std::size_t sz_Mh = al(nvz * S * S * sizeof(sycl::half));
    const std::size_t sz_Ml = sz_Mh;
    const std::size_t sz_M0 = al(nvz * S * S * sizeof(float));
    const std::size_t sz_Uh = al(nvz * 64u * S * sizeof(sycl::half));
    const std::size_t sz_Ul = sz_Uh;
    const std::size_t sz_UTh = al(nvz * S * 64u * sizeof(sycl::half));
    const std::size_t sz_UTl = sz_UTh;
    const std::size_t total = sz_KQ_hi + sz_KQ_lo + sz_G + sz_A + sz_Wh + sz_Wl + sz_cs +
                              sz_Mh + sz_Ml + sz_M0 + sz_Uh + sz_Ul + sz_UTh + sz_UTl;
    std::uint8_t* raw = static_cast<std::uint8_t*>(get_sycl_scratch(total));
    std::size_t off = 0;
    auto take = [&](std::size_t sz) -> void* {
        void* p = raw + off;
        off += sz;
        return p;
    };
    auto* KQ_hi = static_cast<sycl::half*>(take(sz_KQ_hi));
    auto* KQ_lo = static_cast<sycl::half*>(take(sz_KQ_lo));
    auto* G_gram = static_cast<float*>(take(sz_G));
    auto* A_tr = static_cast<float*>(take(sz_A));
    auto* W_hi = static_cast<sycl::half*>(take(sz_Wh));
    auto* W_lo = static_cast<sycl::half*>(take(sz_Wl));
    auto* cs_info = static_cast<float*>(take(sz_cs));
    auto* M_hi = static_cast<sycl::half*>(take(sz_Mh));
    auto* M_lo = static_cast<sycl::half*>(take(sz_Ml));
    auto* M0KQ = static_cast<float*>(take(sz_M0));
    auto* U_hi = static_cast<sycl::half*>(take(sz_Uh));
    auto* U_lo = static_cast<sycl::half*>(take(sz_Ul));
    auto* UexpT_hi = static_cast<sycl::half*>(take(sz_UTh));
    auto* UexpT_lo = static_cast<sycl::half*>(take(sz_UTl));

    for (int s0 = 0; s0 < M; s0 += CHUNK) {
        const int L = std::min(CHUNK, M - s0);
        const bool rst_first = (s0 == 0 && reset_state);
        gdn_wy_prep_kq_kernel(kn, qn, s0, L, n_k, n_k_eff, KQ_hi, KQ_lo);
        gdn_wy_gram_xmx_kernel(KQ_hi, KQ_lo, G_gram, n_k_eff);
        gdn_wy_decay_kernel(G_gram, gate, beta, s0, L, n_v, n_k_eff, A_tr, W_hi, W_lo, cs_info);
        if (!rst_first) {
            if (s0 == 0) {
                gdn_wy_split_state_kernel(state, M_hi, M_lo, n_v);
            }
            gdn_wy_m0kq_xmx_kernel(KQ_hi, KQ_lo, M_hi, M_lo, M0KQ, n_v, n_k_eff);
        }
        gdn_wy_forward_solve_kernel(M0KQ, A_tr, cs_info, v_conv, beta,
                                    s0, L, n_v, rst_first, U_hi, U_lo, UexpT_hi, UexpT_lo);
        gdn_wy_out_xmx_kernel(W_hi, W_lo, U_hi, U_lo, M0KQ, cs_info, attn_out, s0, L, n_v, rst_first);
        gdn_wy_state_xmx_kernel(UexpT_hi, UexpT_lo, KQ_hi, KQ_lo, state, M_hi, M_lo,
                                cs_info, n_v, n_k_eff, rst_first);
    }
    (void)q;
}

} // namespace

void kernel_gdn_wy_state_update_f32(float* state, const float* qn, const float* kn,
                                    const float* v_conv, const float* gate, const float* beta,
                                    float* attn_out, int M, int n_v, int n_k, int S,
                                    bool reset_state) {
    if (M <= 0 || n_v <= 0 || S <= 0) return;
    if (S == 128 && n_v > 0) {
        const char* env = bm_getenv_cstr("BATTLEMAGE_GDN_WY_SCALAR");
        if (!(env && env[0] == '1')) {
            gdn_wy_state_update_xmx_impl(state, qn, kn, v_conv, gate, beta, attn_out, M, n_v, n_k, reset_state);
            return;
        }
    }
    auto& q = get_sycl_queue();
    const float q_scale = 1.0f / sycl::sqrt(static_cast<float>(S));
    constexpr int CHUNK = 64;
    const int n_k_eff = std::max(1, std::min(n_k, n_v));
    const std::size_t raw_floats = static_cast<std::size_t>(n_k_eff) * CHUNK * CHUNK;
    const std::size_t per_head_floats = static_cast<std::size_t>(3 * CHUNK + 16 + 2 * CHUNK * CHUNK);
    float* scratch_all = static_cast<float*>(get_sycl_scratch(
        (2 * raw_floats + static_cast<std::size_t>(n_v) * per_head_floats) * sizeof(float)));
    float* KK_raw_base = scratch_all;
    float* QK_raw_base = scratch_all + raw_floats;
    float* head_scratch_base = scratch_all + 2 * raw_floats;

    if (S <= 128) {
        constexpr std::size_t ROWS_PER_WG = 16;
        constexpr std::size_t SG = 16;
        constexpr std::size_t WG = ROWS_PER_WG * SG; // 256 threads (16 subgroups)
        constexpr std::size_t KG_WG = 256;
        constexpr std::size_t KG_SGS = KG_WG / SG; // 16 subgroups per WG
        const int n_row_blk = (S + static_cast<int>(ROWS_PER_WG) - 1) / static_cast<int>(ROWS_PER_WG);
        const bool gdn_prof = (bm_getenv_cstr("BATTLEMAGE_GDN_PROF") != nullptr &&
                               bm_getenv_cstr("BATTLEMAGE_GDN_PROF")[0] == '1');
        double gdn_t1 = 0.0, gdn_t1b = 0.0, gdn_t2 = 0.0;
        const auto gdn_now = []() {
            return std::chrono::duration<double, std::milli>(
                std::chrono::high_resolution_clock::now().time_since_epoch()).count();
        };

        for (int s0 = 0; s0 < M; s0 += CHUNK) {
            const int L = std::min(CHUNK, M - s0);
            const std::size_t LL = static_cast<std::size_t>(L) * static_cast<std::size_t>(L);
            double tp0 = gdn_prof ? gdn_now() : 0.0;

            // Kernel 1: Coalesced raw Gram matrices KK[kh,t,r] and QK[kh,t,r], one subgroup per (kh,t,r).
            const std::size_t total_pairs = static_cast<std::size_t>(n_k_eff) * LL;
            const std::size_t num_kg_wg = (total_pairs + KG_SGS - 1) / KG_SGS;
            q.parallel_for(sycl::nd_range<1>(num_kg_wg * KG_WG, KG_WG),
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                const std::size_t sg_global = item.get_group(0) * KG_SGS + sg.get_group_id()[0];
                if (sg_global >= total_pairs) return;
                const std::size_t kh = sg_global / LL;
                const std::size_t rem = sg_global % LL;
                const int t = static_cast<int>(rem / static_cast<std::size_t>(L));
                const int r = static_cast<int>(rem % static_cast<std::size_t>(L));
                if (r > t) return;
                const int lane = static_cast<int>(sg.get_local_id()[0]);
                const float* kt = kn + static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_k * S) +
                                  kh * static_cast<std::size_t>(S);
                const float* qt = qn + static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_k * S) +
                                  kh * static_cast<std::size_t>(S);
                const float* kr = kn + static_cast<std::size_t>(s0 + r) * static_cast<std::size_t>(n_k * S) +
                                  kh * static_cast<std::size_t>(S);
                float dk = 0.0f, dq = 0.0f;
                for (int d = lane; d < S; d += 16) {
                    const float kv = kr[d];
                    dk += kt[d] * kv;
                    dq += qt[d] * kv;
                }
                dk = sycl::reduce_over_group(sg, dk, sycl::plus<float>());
                dq = sycl::reduce_over_group(sg, dq, sycl::plus<float>());
                if (lane == 0) {
                    const std::size_t off = (kh * CHUNK + static_cast<std::size_t>(t)) * CHUNK +
                                            static_cast<std::size_t>(r);
                    KK_raw_base[off] = dk;
                    QK_raw_base[off] = dq;
                }
            });

            if (gdn_prof) { q.wait(); const double tn = gdn_now(); gdn_t1 += tn - tp0; tp0 = tn; }

            // Kernel 1b: cumulative decay + scaled A_tr / W_tr per value head.
            q.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(n_v) * 128, 128),
                           [=](sycl::nd_item<1> item) {
                const int h = static_cast<int>(item.get_group(0));
                const int kh = h % n_k_eff;
                const std::size_t tid = item.get_local_id(0);
                float* sc = head_scratch_base + static_cast<std::size_t>(h) * per_head_floats;
                float* cs = sc;
                float* exp_cs = cs + CHUNK;
                float* exp_end = exp_cs + CHUNK;
                float* exp_end_scalar = exp_end + CHUNK;
                float* A_tr = exp_end_scalar + 16;
                float* W_tr = A_tr + CHUNK * CHUNK;

                if (tid == 0) {
                    float run = 0.0f;
                    for (int t = 0; t < L; ++t) {
                        run += gate[static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_v) +
                                    static_cast<std::size_t>(h)];
                        cs[t] = run;
                        exp_cs[t] = sycl::exp(run);
                    }
                    const float cs_end = cs[L - 1];
                    exp_end_scalar[0] = sycl::exp(cs_end);
                    for (int t = 0; t < L; ++t) {
                        exp_end[t] = sycl::exp(cs_end - cs[t]);
                    }
                }
                sycl::group_barrier(item.get_group());

                for (std::size_t idx = tid; idx < LL; idx += 128) {
                    const int t = static_cast<int>(idx / static_cast<std::size_t>(L));
                    const int r = static_cast<int>(idx % static_cast<std::size_t>(L));
                    const std::size_t dst_off = static_cast<std::size_t>(t) * CHUNK + static_cast<std::size_t>(r);
                    if (r <= t) {
                        const std::size_t raw_off = (static_cast<std::size_t>(kh) * CHUNK +
                                                     static_cast<std::size_t>(t)) * CHUNK +
                                                    static_cast<std::size_t>(r);
                        const float dec = sycl::exp(cs[t] - cs[r]);
                        W_tr[dst_off] = dec * QK_raw_base[raw_off];
                        if (r < t) {
                            const float bt = beta[static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_v) +
                                                  static_cast<std::size_t>(h)];
                            A_tr[dst_off] = bt * dec * KK_raw_base[raw_off];
                        } else {
                            A_tr[dst_off] = 0.0f;
                        }
                    } else {
                        A_tr[dst_off] = 0.0f;
                        W_tr[dst_off] = 0.0f;
                    }
                }
            });

            if (gdn_prof) { q.wait(); const double tn = gdn_now(); gdn_t1b += tn - tp0; tp0 = tn; }

            // Kernel 2: Register-state WY update & output (zero WG barriers inside forward solve).
            const std::size_t total_wg = static_cast<std::size_t>(n_v) * static_cast<std::size_t>(n_row_blk);
            q.submit([&](sycl::handler& ch) {
                sycl::local_accessor<float, 1> K_slm(static_cast<std::size_t>(CHUNK) * static_cast<std::size_t>(S), ch);
                sycl::local_accessor<float, 1> Q_slm(static_cast<std::size_t>(CHUNK) * static_cast<std::size_t>(S), ch);
                sycl::local_accessor<float, 1> U_slm(ROWS_PER_WG * CHUNK, ch);
                sycl::local_accessor<float, 1> m0k_slm(ROWS_PER_WG * CHUNK, ch);
                sycl::local_accessor<float, 1> m0q_slm(ROWS_PER_WG * CHUNK, ch);
                ch.parallel_for(sycl::nd_range<1>(total_wg * WG, WG),
                                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t wg_id = item.get_group(0);
                    const int h = static_cast<int>(wg_id / static_cast<std::size_t>(n_row_blk));
                    const int ib = static_cast<int>(wg_id % static_cast<std::size_t>(n_row_blk));
                    const int kh = h % n_k_eff;
                    const std::size_t tid = item.get_local_id(0);
                    auto sg = item.get_sub_group();
                    const int sg_id = static_cast<int>(sg.get_group_id()[0]);
                    const int lane = static_cast<int>(sg.get_local_id()[0]);

                    const std::size_t LS = static_cast<std::size_t>(L) * static_cast<std::size_t>(S);
                    for (std::size_t idx = tid; idx < LS; idx += WG) {
                        const int t = static_cast<int>(idx / static_cast<std::size_t>(S));
                        const int d = static_cast<int>(idx % static_cast<std::size_t>(S));
                        const std::size_t src_off = static_cast<std::size_t>(s0 + t) *
                                                    static_cast<std::size_t>(n_k * S) +
                                                    static_cast<std::size_t>(kh * S + d);
                        K_slm[idx] = kn[src_off];
                        Q_slm[idx] = qn[src_off];
                    }
                    sycl::group_barrier(item.get_group());

                    const int i = ib * static_cast<int>(ROWS_PER_WG) + sg_id;
                    if (i >= S) return;

                    float* sc = head_scratch_base + static_cast<std::size_t>(h) * per_head_floats;
                    const float* cs = sc;
                    const float* exp_cs = cs + CHUNK;
                    const float* exp_end = exp_cs + CHUNK;
                    const float* exp_end_scalar = exp_end + CHUNK;
                    const float* A_tr = exp_end_scalar + 16;
                    const float* W_tr = A_tr + CHUNK * CHUNK;
                    const float e_end = exp_end_scalar[0];

                    float* Mh = state + static_cast<std::size_t>(h) * static_cast<std::size_t>(S) *
                                         static_cast<std::size_t>(S);
                    float* row_ptr = Mh + static_cast<std::size_t>(i) * static_cast<std::size_t>(S);
                    const bool rst = (s0 == 0 && reset_state);
                    float m_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int d = lane + u * 16;
                        if (d < S) m_reg[u] = rst ? 0.0f : row_ptr[d];
                    }

                    float* u_row = &U_slm[static_cast<std::size_t>(sg_id) * CHUNK];
                    float* m0k_row = &m0k_slm[static_cast<std::size_t>(sg_id) * CHUNK];
                    float* m0q_row = &m0q_slm[static_cast<std::size_t>(sg_id) * CHUNK];

                    const int s_maxd = (S > 0) ? (S - 1) : 0;
                    for (int t = 0; t < L; ++t) {
                        float dk = 0.0f, dq = 0.0f;
                        const std::size_t base = static_cast<std::size_t>(t) * static_cast<std::size_t>(S);
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            const int d = sycl::min(lane + u * 16, s_maxd);
                            const float mv = m_reg[u];
                            dk += mv * K_slm[base + static_cast<std::size_t>(d)];
                            dq += mv * Q_slm[base + static_cast<std::size_t>(d)];
                        }
                        dk = sycl::reduce_over_group(sg, dk, sycl::plus<float>());
                        dq = sycl::reduce_over_group(sg, dq, sycl::plus<float>());
                        if (lane == 0) {
                            m0k_row[t] = dk;
                            m0q_row[t] = dq;
                        }
                    }
                    sycl::group_barrier(sg);

                    // Subgroup-only forward solve for U[0..L-1] (zero WG barriers).
                    for (int t = 0; t < L; ++t) {
                        float dot = 0.0f;
                        for (int r = lane; r < t; r += 16) {
                            dot += A_tr[static_cast<std::size_t>(t) * CHUNK + static_cast<std::size_t>(r)] * u_row[r];
                        }
                        dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                        if (lane == 0) {
                            const float vt = v_conv[(static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_v) +
                                                     static_cast<std::size_t>(h)) * static_cast<std::size_t>(S) +
                                                    static_cast<std::size_t>(i)];
                            const float bt = beta[static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_v) +
                                                  static_cast<std::size_t>(h)];
                            u_row[t] = bt * (vt - exp_cs[t] * m0k_row[t]) - dot;
                        }
                        sycl::group_barrier(sg);
                    }

                    // Output: O[t, i] = q_scale * (exp(cs[t]) * m0q[t] + sum_{r<=t} W_tr[t, r] * u[r]).
                    for (int t = lane; t < L; t += 16) {
                        float o = exp_cs[t] * m0q_row[t];
                        const std::size_t tC = static_cast<std::size_t>(t) * CHUNK;
                        for (int r = 0; r <= t; ++r) {
                            o += W_tr[tC + static_cast<std::size_t>(r)] * u_row[r];
                        }
                        attn_out[(static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_v) +
                                  static_cast<std::size_t>(h)) * static_cast<std::size_t>(S) +
                                 static_cast<std::size_t>(i)] = o * q_scale;
                    }

                    // State update entirely in registers, written back once.
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) m_reg[u] *= e_end;
                    for (int r = 0; r < L; ++r) {
                        const float wr = exp_end[r] * u_row[r];
                        const std::size_t base = static_cast<std::size_t>(r) * static_cast<std::size_t>(S);
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            const int d = sycl::min(lane + u * 16, s_maxd);
                            m_reg[u] += wr * K_slm[base + static_cast<std::size_t>(d)];
                        }
                    }
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int d0 = lane + u * 16;
                        if (d0 < S) row_ptr[d0] = m_reg[u];
                    }
                });
            });
            if (gdn_prof) { q.wait(); const double tn = gdn_now(); gdn_t2 += tn - tp0; }
        }
        if (gdn_prof) {
            std::printf("[GdnWyProf M=%d n_v=%d n_k=%d S=%d] k1_gram=%.2f k1b_decay=%.2f k2_wy=%.2f total=%.2f ms\n",
                        M, n_v, n_k, S, gdn_t1, gdn_t1b, gdn_t2, gdn_t1 + gdn_t1b + gdn_t2);
        }
        return;
    }

    // Defensive fallback for S > 128.
    for (int s0 = 0; s0 < M; s0 += CHUNK) {
        const int L = std::min(CHUNK, M - s0);
        q.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(n_v) * 128, 128),
                       [=](sycl::nd_item<1> item) {
            const int h = static_cast<int>(item.get_group(0));
            const int kh = h % n_k;
            const std::size_t tid = item.get_local_id(0);
            float* Mh = state + static_cast<std::size_t>(h) * static_cast<std::size_t>(S) * static_cast<std::size_t>(S);
            if (s0 == 0 && reset_state) {
                for (std::size_t idx = tid; idx < static_cast<std::size_t>(S) * static_cast<std::size_t>(S); idx += 128) Mh[idx] = 0.0f;
                sycl::group_barrier(item.get_group());
            }
            for (int t = 0; t < L; ++t) {
                const float g = sycl::exp(gate[static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_v) + static_cast<std::size_t>(h)]);
                const float bt = beta[static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_v) + static_cast<std::size_t>(h)];
                const float* kt = kn + static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_k * S) + static_cast<std::size_t>(kh * S);
                const float* qt = qn + static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_k * S) + static_cast<std::size_t>(kh * S);
                const float* vt = v_conv + (static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_v) + static_cast<std::size_t>(h)) * static_cast<std::size_t>(S);
                for (int i = static_cast<int>(tid); i < S; i += 128) {
                    float* row = Mh + static_cast<std::size_t>(i) * static_cast<std::size_t>(S);
                    float pk = 0.0f;
                    for (int d = 0; d < S; ++d) { row[d] *= g; pk += row[d] * kt[d]; }
                    const float delta = bt * (vt[i] - pk);
                    float oq = 0.0f;
                    for (int d = 0; d < S; ++d) { row[d] += delta * kt[d]; oq += row[d] * qt[d]; }
                    attn_out[(static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_v) + static_cast<std::size_t>(h)) * static_cast<std::size_t>(S) + static_cast<std::size_t>(i)] = oq * q_scale;
                }
            }
        });
    }
}

void kernel_gdn_wy_state_update_f16_state(std::uint16_t* state_f16, const float* qn, const float* kn,
                                          const float* v_conv, const float* gate, const float* beta,
                                          float* attn_out, int M, int n_v, int n_k, int S,
                                          bool reset_state) {
    if (M <= 0 || n_v <= 0 || S <= 0) return;
    auto& q = get_sycl_queue();
    const float q_scale = 1.0f / sycl::sqrt(static_cast<float>(S));
    const int chunk = 64;
    auto* state_h = reinterpret_cast<sycl::half*>(state_f16);
    for (int s0 = 0; s0 < M; s0 += chunk) {
        const int L = std::min(chunk, M - s0);
        const int heads_per_batch = 8;
        const std::size_t per_head_floats = static_cast<std::size_t>(4 * chunk * S + chunk + 16 + 2 * chunk * chunk);
        float* scratch_all = static_cast<float*>(get_sycl_scratch(
            static_cast<std::size_t>(std::min(n_v, heads_per_batch)) * per_head_floats * sizeof(float)));
        for (int hb = 0; hb < n_v; hb += heads_per_batch) {
            const int n_hb = std::min(heads_per_batch, n_v - hb);
            q.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(n_hb) * 128, 128),
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int h_loc = static_cast<int>(item.get_group(0));
                const int h = hb + h_loc;
                const std::size_t tid = item.get_local_id(0);
                const int kh = h % n_k;
                sycl::half* Mh = state_h + static_cast<std::size_t>(h) * static_cast<std::size_t>(S) * static_cast<std::size_t>(S);
                float* scratch = scratch_all + static_cast<std::size_t>(h_loc) * per_head_floats;
                const std::size_t cs_off = static_cast<std::size_t>(4 * chunk * S);
                float* cs = scratch + cs_off;
                float* M0K = scratch;
                float* M0Q = M0K + static_cast<std::size_t>(chunk * S);
                float* U = M0Q + static_cast<std::size_t>(chunk * S);
                float* O_inc = U + static_cast<std::size_t>(chunk * S);

                if (s0 == 0 && reset_state) {
                    for (std::size_t i = tid; i < static_cast<std::size_t>(S) * static_cast<std::size_t>(S); i += 128) {
                        Mh[i] = static_cast<sycl::half>(0.0f);
                    }
                    sycl::group_barrier(item.get_group());
                }
                if (tid == 0) {
                    float run = 0.0f;
                    for (int t = 0; t < L; ++t) {
                        run += gate[static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_v) + h];
                        cs[t] = run;
                    }
                }
                sycl::group_barrier(item.get_group());
                const float cs_end = (L > 0) ? cs[L - 1] : 0.0f;
                const float exp_cs_end = sycl::exp(cs_end);

                // 0) Precompute Gram matrices KK[t, r] and QK[t, r]
        const std::size_t ck_off = cs_off + static_cast<std::size_t>(chunk);
        float* KK = scratch + ck_off;
        float* QK = KK + static_cast<std::size_t>(chunk * chunk);
                for (std::size_t idx = tid; idx < static_cast<std::size_t>(L) * static_cast<std::size_t>(L); idx += 128) {
                    const int t = static_cast<int>(idx / static_cast<std::size_t>(L));
                    const int r = static_cast<int>(idx % static_cast<std::size_t>(L));
                    const float* kt = kn + static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_k * S) +
                                      static_cast<std::size_t>(kh * S);
                    const float* qt = qn + static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_k * S) +
                                      static_cast<std::size_t>(kh * S);
                    const float* kr = kn + static_cast<std::size_t>(s0 + r) * static_cast<std::size_t>(n_k * S) +
                                      static_cast<std::size_t>(kh * S);
                    float dk = 0.0f, dq = 0.0f;
                    for (int d = 0; d < S; ++d) {
                        const float kv = kr[d];
                        dk += kt[d] * kv;
                        dq += qt[d] * kv;
                    }
                    KK[idx] = dk;
                    QK[idx] = dq;
                }
                sycl::group_barrier(item.get_group());

                const std::size_t total_ti = static_cast<std::size_t>(L) * static_cast<std::size_t>(S);
                for (std::size_t idx = tid; idx < total_ti; idx += 128) {
                    const int t = static_cast<int>(idx / static_cast<std::size_t>(S));
                    const int i = static_cast<int>(idx % static_cast<std::size_t>(S));
                    const float* kt = kn + static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_k * S) +
                                      static_cast<std::size_t>(kh * S);
                    const float* qt = qn + static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_k * S) +
                                      static_cast<std::size_t>(kh * S);
                    const sycl::half* row = Mh + static_cast<std::size_t>(i) * static_cast<std::size_t>(S);
                    float dk = 0.0f, dq = 0.0f;
                    for (int d = 0; d < S; ++d) {
                        const float rv = static_cast<float>(row[d]);
                        dk += kt[d] * rv;
                        dq += qt[d] * rv;
                    }
                    M0K[idx] = dk;
                    M0Q[idx] = dq;
                }
                sycl::group_barrier(item.get_group());

                for (int t = 0; t < L; ++t) {
                    const float bt = beta[static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_v) + h];
                    const float* vt = v_conv + static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_v * S) +
                                      static_cast<std::size_t>(h * S);
                    const float exp_cs_t = sycl::exp(cs[t]);
                    for (int i = static_cast<int>(tid); i < S; i += 128) {
                        const std::size_t ti = static_cast<std::size_t>(t) * static_cast<std::size_t>(S) + static_cast<std::size_t>(i);
                        float val = bt * (vt[i] - exp_cs_t * M0K[ti]);
                        for (int r = 0; r < t; ++r) {
                            const float atr = bt * sycl::exp(cs[t] - cs[r]) * KK[static_cast<std::size_t>(t) * static_cast<std::size_t>(L) + static_cast<std::size_t>(r)];
                            val -= atr * U[static_cast<std::size_t>(r) * static_cast<std::size_t>(S) + static_cast<std::size_t>(i)];
                        }
                        U[ti] = val;
                    }
                    sycl::group_barrier(item.get_group());
                }

                for (std::size_t idx = tid; idx < total_ti; idx += 128) {
                    const int t = static_cast<int>(idx / static_cast<std::size_t>(S));
                    const int i = static_cast<int>(idx % static_cast<std::size_t>(S));
                    const float exp_cs_t = sycl::exp(cs[t]);
                    float o = exp_cs_t * M0Q[idx];
                    for (int r = 0; r <= t; ++r) {
                        const float w = sycl::exp(cs[t] - cs[r]) * QK[static_cast<std::size_t>(t) * static_cast<std::size_t>(L) + static_cast<std::size_t>(r)];
                        o += w * U[static_cast<std::size_t>(r) * static_cast<std::size_t>(S) + static_cast<std::size_t>(i)];
                    }
                    O_inc[idx] = o * q_scale;
                }
                sycl::group_barrier(item.get_group());
                for (std::size_t idx = tid; idx < total_ti; idx += 128) {
                    const int t = static_cast<int>(idx / static_cast<std::size_t>(S));
                    const int i = static_cast<int>(idx % static_cast<std::size_t>(S));
                    attn_out[(static_cast<std::size_t>(s0 + t) * static_cast<std::size_t>(n_v) + static_cast<std::size_t>(h)) *
                             static_cast<std::size_t>(S) + static_cast<std::size_t>(i)] = O_inc[idx];
                }

                for (int i = static_cast<int>(tid); i < S; i += 128) {
                    sycl::half* row = Mh + static_cast<std::size_t>(i) * static_cast<std::size_t>(S);
                    for (int d = 0; d < S; ++d) row[d] = static_cast<sycl::half>(static_cast<float>(row[d]) * exp_cs_end);
                    for (int r = 0; r < L; ++r) {
                        const float wr = sycl::exp(cs_end - cs[r]) * U[static_cast<std::size_t>(r) * static_cast<std::size_t>(S) + static_cast<std::size_t>(i)];
                        const float* kr = kn + static_cast<std::size_t>(s0 + r) * static_cast<std::size_t>(n_k * S) +
                                          static_cast<std::size_t>(kh * S);
                        for (int d = 0; d < S; ++d) {
                            row[d] = static_cast<sycl::half>(static_cast<float>(row[d]) + wr * kr[d]);
                        }
                    }
                }
                sycl::group_barrier(item.get_group());
            });
        }
    }
}

void kernel_gdn_norm_gate_batch_f16(const float* oh, const float* z_base, int z_stride,
                                    const float* norm, std::uint16_t* out_f16,
                                    int M, int n_v, int S, float eps) {
    if (M <= 0 || n_v <= 0 || S <= 0) return;
    auto& q = get_sycl_queue();
    auto* dst = reinterpret_cast<sycl::half*>(out_f16);
    const std::size_t wg = 128;
    const std::size_t total_heads = static_cast<std::size_t>(M) * static_cast<std::size_t>(n_v);
    q.parallel_for(sycl::nd_range<1>(total_heads * wg, wg), [=](sycl::nd_item<1> item) {
        const std::size_t row = item.get_group(0);
        const std::size_t t = row / static_cast<std::size_t>(n_v);
        const int h = static_cast<int>(row % static_cast<std::size_t>(n_v));
        const std::size_t tid = item.get_local_id(0);
        const float* ohp = oh + row * static_cast<std::size_t>(S);
        const float* zp = z_base + t * static_cast<std::size_t>(z_stride) + static_cast<std::size_t>(h * S);
        float ss = 0.0f;
        for (int i = static_cast<int>(tid); i < S; i += 128) ss += ohp[i] * ohp[i];
        ss = sycl::reduce_over_group(item.get_group(), ss, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(ss / static_cast<float>(S) + eps);
        sycl::half* outp = dst + row * static_cast<std::size_t>(S);
        for (int i = static_cast<int>(tid); i < S; i += 128) {
            const float g = 1.0f / (1.0f + sycl::exp(-zp[i]));
            outp[i] = static_cast<sycl::half>(ohp[i] * inv * norm[i] * g);
        }
    });
}

void kernel_qsa_copy_idx_raw(const float* idx_kraw, float* idx_raw_cache,
                             int M, std::size_t pos0, int idx_dim,
                             std::size_t idx_raw_ring_tok,
                             const std::int64_t* pos0_dev) {
    if (M <= 0 || idx_dim <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t total = static_cast<std::size_t>(M) * static_cast<std::size_t>(idx_dim);
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const std::size_t base_pos = pos0_dev ? static_cast<std::size_t>(*pos0_dev) : pos0;
        const std::size_t t = idx[0] / static_cast<std::size_t>(idx_dim);
        const std::size_t d = idx[0] % static_cast<std::size_t>(idx_dim);
        const std::size_t tok = base_pos + t;
        const std::size_t ridx = (idx_raw_ring_tok > 0) ? (tok % idx_raw_ring_tok) : tok;
        idx_raw_cache[ridx * static_cast<std::size_t>(idx_dim) + d] =
            idx_kraw[t * static_cast<std::size_t>(idx_dim) + d];
    });
}

void kernel_qsa_pool_batch_f32(const float* idx_raw_cache, float* idx_pool_cache,
                               const float* idx_k_norm,
                               std::size_t pos0, int M, int idx_dim, int kpool,
                               int rope_dim, float rope_theta, float rms_eps,
                               std::size_t idx_raw_ring_tok,
                               const std::int64_t* pos0_dev) {
    if (M <= 0 || idx_dim <= 0 || kpool <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t kp = static_cast<std::size_t>(kpool);
    std::size_t n_blk = 0;
    if (pos0_dev) {
        n_blk = (static_cast<std::size_t>(M) + kp - 1u) / kp + 1u;
    } else {
        const std::size_t tt_end = pos0 + static_cast<std::size_t>(M);
        const std::size_t blk_start = pos0 / kp;
        const std::size_t blk_end = tt_end / kp;
        if (blk_end <= blk_start) return;
        n_blk = blk_end - blk_start;
    }
    const std::size_t wg = 128;
    const int half_r = rope_dim / 2;
    const float inv_k = 1.0f / static_cast<float>(kpool);
    q.parallel_for(sycl::nd_range<1>(n_blk * wg, wg), [=](sycl::nd_item<1> item) {
        const std::size_t base_pos = pos0_dev ? static_cast<std::size_t>(*pos0_dev) : pos0;
        const std::size_t blk_start = base_pos / kp;
        const std::size_t blk_end = (base_pos + static_cast<std::size_t>(M)) / kp;
        const std::size_t blk = blk_start + item.get_group(0);
        if (blk >= blk_end) return;
        const std::size_t tid = item.get_local_id(0);
        const std::size_t tok0 = blk * kp;
        float* row = idx_pool_cache + blk * static_cast<std::size_t>(idx_dim);
        float ss = 0.0f;
        for (int d = static_cast<int>(tid); d < idx_dim; d += 128) {
            float s = 0.0f;
            for (std::size_t m = 0; m < kp; ++m) {
                const std::size_t tm = tok0 + m;
                const std::size_t ridx = (idx_raw_ring_tok > 0) ? (tm % idx_raw_ring_tok) : tm;
                s += idx_raw_cache[ridx * static_cast<std::size_t>(idx_dim) + static_cast<std::size_t>(d)];
            }
            const float pv = s * inv_k;
            row[d] = pv;
            ss += pv * pv;
        }
        ss = sycl::reduce_over_group(item.get_group(), ss, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(ss / static_cast<float>(idx_dim) + rms_eps);
        for (int d = static_cast<int>(tid); d < idx_dim; d += 128) {
            row[d] = row[d] * inv * idx_k_norm[d];
        }
        sycl::group_barrier(item.get_group());
        if (rope_dim > 0 && half_r > 0) {
            const float rpos = static_cast<float>(tok0);
            for (int i = static_cast<int>(tid); i < half_r; i += 128) {
                const float freq = sycl::exp2(static_cast<float>(i) * (-2.0f * sycl::log2(rope_theta) / static_cast<float>(rope_dim)));
                const float ci = sycl::cos(rpos * freq);
                const float si = sycl::sin(rpos * freq);
                const float x0 = row[i], x1 = row[i + half_r];
                row[i] = x0 * ci - x1 * si;
                row[i + half_r] = x0 * si + x1 * ci;
            }
        }
    });
}

void kernel_qsa_norm_rope_batch_f32(const float* idx_q_raw, float* idx_q_norm_out,
                                    const float* qgate, float* qnorm_q, float* gate_q,
                                    const float* kcur, float* knorm_k,
                                    const float* idx_q_norm_w,
                                    const float* attn_q_norm, const float* attn_k_norm,
                                    int M, std::size_t pos0,
                                    int n_heads, int n_kv, int hd,
                                    int idx_h, int idx_dim, int rope_dim,
                                    float rope_theta, float rms_eps,
                                    const std::int64_t* pos0_dev) {
    if (M <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t wg = 128;
    const int n_iq = idx_h;
    const int heads_per_tok = n_heads + n_kv + n_iq;
    q.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(M) * static_cast<std::size_t>(heads_per_tok) * wg, wg),
                   [=](sycl::nd_item<1> item) {
        const std::size_t base_pos = pos0_dev ? static_cast<std::size_t>(*pos0_dev) : pos0;
        const std::size_t gid = item.get_group(0);
        const std::size_t t = gid / static_cast<std::size_t>(heads_per_tok);
        const int idx = static_cast<int>(gid % static_cast<std::size_t>(heads_per_tok));
        const std::size_t tid = item.get_local_id(0);
        const float rpos = static_cast<float>(base_pos + t);
        const float* src = nullptr;
        const float* weight = nullptr;
        float* dst = nullptr;
        float* gate_dst = nullptr;
        int dim = 0, rdim = 0;
        if (idx < n_heads) {
            const int h = idx;
            const float* qraw = qgate + (t * static_cast<std::size_t>(n_heads) + static_cast<std::size_t>(h)) * static_cast<std::size_t>(2 * hd);
            src = qraw;
            gate_dst = gate_q + (t * static_cast<std::size_t>(n_heads) + static_cast<std::size_t>(h)) * static_cast<std::size_t>(hd);
            const float* graw = qraw + hd;
            dst = qnorm_q + (t * static_cast<std::size_t>(n_heads) + static_cast<std::size_t>(h)) * static_cast<std::size_t>(hd);
            weight = attn_q_norm;
            dim = hd;
            rdim = rope_dim;
            for (int d = static_cast<int>(tid); d < hd; d += 128) gate_dst[d] = graw[d];
        } else if (idx < n_heads + n_kv) {
            const int h = idx - n_heads;
            src = kcur + (t * static_cast<std::size_t>(n_kv) + static_cast<std::size_t>(h)) * static_cast<std::size_t>(hd);
            dst = knorm_k + (t * static_cast<std::size_t>(n_kv) + static_cast<std::size_t>(h)) * static_cast<std::size_t>(hd);
            weight = attn_k_norm;
            dim = hd;
            rdim = rope_dim;
        } else {
            const int h = idx - n_heads - n_kv;
            src = idx_q_raw + (t * static_cast<std::size_t>(n_iq) + static_cast<std::size_t>(h)) * static_cast<std::size_t>(idx_dim);
            dst = idx_q_norm_out + (t * static_cast<std::size_t>(n_iq) + static_cast<std::size_t>(h)) * static_cast<std::size_t>(idx_dim);
            weight = idx_q_norm_w;
            dim = idx_dim;
            rdim = std::min(rope_dim, idx_dim);
        }
        float ss = 0.0f;
        for (int d = static_cast<int>(tid); d < dim; d += 128) ss += src[d] * src[d];
        ss = sycl::reduce_over_group(item.get_group(), ss, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(ss / static_cast<float>(dim) + rms_eps);
        for (int d = static_cast<int>(tid); d < dim; d += 128) dst[d] = src[d] * inv * weight[d];
        sycl::group_barrier(item.get_group());
        const int hr = rdim / 2;
        if (hr > 0) {
            for (int i = static_cast<int>(tid); i < hr; i += 128) {
                const float freq = sycl::exp2(static_cast<float>(i) * (-2.0f * sycl::log2(rope_theta) / static_cast<float>(rdim)));
                const float ci = sycl::cos(rpos * freq);
                const float si = sycl::sin(rpos * freq);
                const float x0 = dst[i], x1 = dst[i + hr];
                dst[i] = x0 * ci - x1 * si;
                dst[i + hr] = x0 * si + x1 * ci;
            }
        }
    });
}

void kernel_qsa_index_topk_mask_batch_f32(const float* idx_q_norm, const float* idx_pool_cache,
                                          std::uint8_t* keep_mask_out, float* scores_scratch,
                                          int M, std::size_t pos0,
                                          std::size_t max_tok, std::size_t max_pool,
                                          int idx_h, int idx_dim, int kpool, int top_k,
                                          const std::int64_t* pos0_dev) {
    if (M <= 0 || !keep_mask_out) return;
    auto& q = get_sycl_queue();
    const float inv_sqrt_d = 1.0f / sycl::sqrt(static_cast<float>(idx_dim));
    const std::size_t kp = static_cast<std::size_t>(std::max(kpool, 1));
    const std::size_t scores_per_tok = max_pool + 64;
    q.submit([&](sycl::handler& ch) {
        sycl::local_accessor<std::uint64_t, 1> sm_key(1024, ch);
        sycl::local_accessor<std::uint32_t, 1> sm_hist(256, ch);
        sycl::local_accessor<std::uint32_t, 1> sm_ctrl(4, ch);
        ch.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(M) * 128, 128),
                        [=](sycl::nd_item<1> item) {
            const std::size_t base_pos = pos0_dev ? static_cast<std::size_t>(*pos0_dev) : pos0;
            const std::size_t t = item.get_group(0);
            const std::size_t tid = item.get_local_id(0);
            const std::size_t pp = base_pos + t;
            const std::size_t tt = pp + 1;
            const std::size_t n_pool = tt / kp;
            const std::size_t n_cells = n_pool * kp;
            const std::size_t n_top = std::min<std::size_t>(n_pool, static_cast<std::size_t>(top_k) / kp);
            const bool active = (top_k < static_cast<int>(n_cells)) && (idx_h > 0) && (idx_dim > 0) && (n_top > 0);
            for (std::size_t c = tid; c < max_tok; c += 128) {
                if (c >= tt) break;
                keep_mask_out[t * max_tok + c] = (!active || c >= n_cells || c == pp) ? 1 : 0;
            }
            if (!active) return;
            float* sc = scores_scratch + t * scores_per_tok;
            const float* qh0 = idx_q_norm + t * static_cast<std::size_t>(idx_h * idx_dim);
            for (std::size_t b = tid; b < n_pool; b += 128) {
                const float* kb = idx_pool_cache + b * static_cast<std::size_t>(idx_dim);
                float score = 0.0f;
                for (int h = 0; h < idx_h; ++h) {
                    const float* qh = qh0 + static_cast<std::size_t>(h * idx_dim);
                    float dot = 0.0f;
                    for (int d = 0; d < idx_dim; ++d) dot += qh[d] * kb[d];
                    if (dot > 0.0f) score += dot;
                }
                sc[b] = score * inv_sqrt_d;
            }
            sycl::group_barrier(item.get_group());
            if (n_pool <= 1024) {
                std::size_t P = 1;
                while (P < n_pool) P <<= 1;
                for (std::size_t b = tid; b < P; b += 128) {
                    if (b < n_pool) {
                        const float v = sc[b];
                        const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(v);
                        const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                        sm_key[b] = (static_cast<std::uint64_t>(ord) << 32) | (0xFFFFFFFFu - static_cast<std::uint32_t>(b));
                    } else {
                        sm_key[b] = 0ull;
                    }
                }
                sycl::group_barrier(item.get_group());
                for (std::size_t k_sz = 2; k_sz <= P; k_sz <<= 1) {
                    for (std::size_t j = k_sz >> 1; j > 0; j >>= 1) {
                        for (std::size_t idx = tid; idx < P; idx += 128) {
                            const std::size_t ixj = idx ^ j;
                            if (ixj > idx) {
                                const bool desc = ((idx & k_sz) == 0);
                                const std::uint64_t a = sm_key[idx];
                                const std::uint64_t b = sm_key[ixj];
                                if (desc ? (a < b) : (a > b)) {
                                    sm_key[idx] = b;
                                    sm_key[ixj] = a;
                                }
                            }
                        }
                        sycl::group_barrier(item.get_group());
                    }
                }
                for (std::size_t k = tid; k < n_top; k += 128) {
                    const std::size_t best = static_cast<std::size_t>(
                        0xFFFFFFFFu - static_cast<std::uint32_t>(sm_key[k] & 0xFFFFFFFFull));
                    for (std::size_t m = 0; m < kp; ++m) {
                        keep_mask_out[t * max_tok + best * kp + m] = 1;
                    }
                }
            } else {
                // Exact 4-pass MSB-first 8-bit radix selection with deterministic lowest-index tie-break.
                if (tid == 0) {
                    sm_ctrl[0] = 0u; // prefix
                    sm_ctrl[1] = 0u; // mask
                    sm_ctrl[2] = static_cast<std::uint32_t>(n_top); // rem
                }
                sycl::group_barrier(item.get_group());
                for (int pass = 0; pass < 4; ++pass) {
                    const std::uint32_t shift = static_cast<std::uint32_t>(24 - pass * 8);
                    const std::uint32_t prefix = sm_ctrl[0];
                    const std::uint32_t mask = sm_ctrl[1];
                    sm_hist[tid] = 0u;
                    sm_hist[tid + 128] = 0u;
                    sycl::group_barrier(item.get_group());
                    for (std::size_t b = tid; b < n_pool; b += 128) {
                        const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(sc[b]);
                        const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                        if ((ord & mask) == prefix) {
                            const std::uint32_t bin = (ord >> shift) & 0xFFu;
                            sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                             sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>(sm_hist[bin]).fetch_add(1u);
                        }
                    }
                    sycl::group_barrier(item.get_group());
                    if (tid == 0) {
                        std::uint32_t rem = sm_ctrl[2];
                        std::uint32_t chosen = 0u;
                        for (int bin = 255; bin >= 0; --bin) {
                            const std::uint32_t cnt = sm_hist[bin];
                            if (rem <= cnt) {
                                chosen = static_cast<std::uint32_t>(bin);
                                break;
                            }
                            rem -= cnt;
                        }
                        sm_ctrl[0] = prefix | (chosen << shift);
                        sm_ctrl[1] = mask | (0xFFu << shift);
                        sm_ctrl[2] = rem;
                    }
                    sycl::group_barrier(item.get_group());
                }
                const std::uint32_t thresh_ord = sm_ctrl[0];
                std::uint32_t tie_need = sm_ctrl[2];
                for (std::size_t b = tid; b < n_pool; b += 128) {
                    const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(sc[b]);
                    const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                    if (ord > thresh_ord) {
                        for (std::size_t m = 0; m < kp; ++m) {
                            keep_mask_out[t * max_tok + b * kp + m] = 1;
                        }
                    }
                }
                sycl::group_barrier(item.get_group());
                if (tid == 0 && tie_need > 0u) {
                    for (std::size_t b = 0; b < n_pool; ++b) {
                        const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(sc[b]);
                        const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                        if (ord == thresh_ord) {
                            for (std::size_t m = 0; m < kp; ++m) {
                                keep_mask_out[t * max_tok + b * kp + m] = 1;
                            }
                            if (--tie_need == 0u) break;
                        }
                    }
                }
            }
        });
    });
}

namespace {

// v0.9.8 Step 4: Direct-global XMX/DPAS FlashQSA (FP16 Q/K/V scratch + FP32 accum).
// Chunked tQ load + <=8 accumulator fragments per array keep register spill minimal.
template <int ND>
void launch_qsa_flash_xmx(sycl::queue& q,
                          const sycl::half* k_h, const sycl::half* v_h,
                          const sycl::half* q_h, const float* gate_q,
                          const std::uint8_t* keep_mask,
                          sycl::half* out16,
                          int M, std::size_t pos0, std::size_t max_tok,
                          int n_heads, int n_kv, int hd) {
    constexpr int HD = ND * 16;
    constexpr int Bq = 8;
    constexpr int Bk = 16;
    constexpr int SG_PER_WG = 4;
    constexpr int WG_BQ = SG_PER_WG * Bq;
    constexpr int LOCAL_SIZE = SG_PER_WG * 16;
    const float scale_log2 = (1.0f / std::sqrt(static_cast<float>(HD))) * LOG2E_F;

    const std::size_t kv_dim = static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(HD);
    const std::size_t q_stride = static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(HD);
    const int gqa = n_heads / n_kv;
    const int num_q_blocks = (M + WG_BQ - 1) / WG_BQ;

    sycl::nd_range<2> range(
        sycl::range<2>(static_cast<std::size_t>(num_q_blocks),
                       static_cast<std::size_t>(n_heads) * LOCAL_SIZE),
        sycl::range<2>(1, LOCAL_SIZE));

    struct QsaFlashXmxKernel {
        const sycl::half* k_h;
        const sycl::half* v_h;
        const sycl::half* q_h;
        const float* gate_q;
        const std::uint8_t* keep_mask;
        sycl::half* out16;
        int M;
        std::size_t pos0;
        std::size_t max_tok;
        int n_heads;
        int n_kv;
        int gqa;
        std::size_t kv_dim;
        std::size_t q_stride;
        float scale_log2;

        auto get(syclexp::properties_tag) const {
            return syclexp::properties{sycl::ext::intel::experimental::grf_size<256>};
        }

        [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> item) const {
            auto sg = item.get_sub_group();
            const std::size_t sg_id = sg.get_group_id()[0];
            const std::size_t head = item.get_group(1);
            const std::size_t kv_h = head / static_cast<std::size_t>(gqa);
            const int r0 = static_cast<int>(item.get_group(0)) * WG_BQ + static_cast<int>(sg_id) * Bq;
            if (r0 >= M) return;

            const std::size_t head_q_off = head * static_cast<std::size_t>(HD);
            const std::size_t head_kv_off = kv_h * static_cast<std::size_t>(HD);
            const sycl::half* q_base = q_h + static_cast<std::size_t>(r0) * q_stride + head_q_off;

            syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::a,
                                 Bq, 16, syclex::layout::row_major> tQ_chunk[4];
            syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::b,
                                 16, 16, syclex::layout::col_major> tK;
            syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::b,
                                 16, 16, syclex::layout::row_major> tV;
            syclex::joint_matrix<sycl::sub_group, float, syclex::use::accumulator,
                                 Bq, 16> tS;
            syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::a,
                                 Bq, 16, syclex::layout::row_major> tP;
            syclex::joint_matrix<sycl::sub_group, float, syclex::use::accumulator,
                                 Bq, 16> tO[ND];

            #pragma unroll
            for (int d = 0; d < ND; ++d) {
                syclex::joint_matrix_fill(sg, tO[d], 0.0f);
            }

            float m[Bq], l[Bq];
            #pragma unroll
            for (int r = 0; r < Bq; ++r) {
                m[r] = -1.0e30f;
                l[r] = 0.0f;
            }

            const int rows_valid = sycl::min(Bq, M - r0);
            const std::size_t max_pp = pos0 + static_cast<std::size_t>(r0 + rows_valid - 1);
            const std::size_t num_k_tiles = (max_pp + 1 + Bk - 1) / Bk;

            for (std::size_t kt = 0; kt < num_k_tiles; ++kt) {
                const std::size_t j0 = kt * Bk;
                const sycl::half* k_tile = k_h + j0 * kv_dim + head_kv_off;
                const sycl::half* v_tile = v_h + j0 * kv_dim + head_kv_off;

                syclex::joint_matrix_fill(sg, tS, 0.0f);
                for (int d0 = 0; d0 < ND; d0 += 4) {
                    const int dcnt = sycl::min(4, ND - d0);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        if (u < dcnt) {
                            auto pQ = sycl::address_space_cast<
                                sycl::access::address_space::global_space,
                                sycl::access::decorated::no>(q_base + (d0 + u) * 16);
                            syclex::joint_matrix_load(sg, tQ_chunk[u], pQ, q_stride);
                        }
                    }
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        if (u < dcnt) {
                            const int d = d0 + u;
                            auto pK = sycl::address_space_cast<
                                sycl::access::address_space::global_space,
                                sycl::access::decorated::no>(k_tile + d * 16);
                            syclex::joint_matrix_load(sg, tK, pK, kv_dim);
                            syclex::joint_matrix_mad(sg, tS, tQ_chunk[u], tK, tS);
                        }
                    }
                }

                auto wd_s = sycl::ext::oneapi::detail::get_wi_data(sg, tS);
                float s_row[Bq];
                int any_valid_local = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    auto [rr, cc] = wd_s[i].get_coord();
                    const std::size_t j = j0 + cc;
                    const int t = r0 + static_cast<int>(rr);
                    bool valid = (t < M) && (j < max_tok) &&
                                 (j <= pos0 + static_cast<std::size_t>(t));
                    if (valid && keep_mask) {
                        valid = (keep_mask[static_cast<std::size_t>(t) * max_tok + j] != 0);
                    }
                    if (valid) any_valid_local = 1;
                    s_row[rr] = valid ? (static_cast<float>(wd_s[i]) * scale_log2) : -1.0e30f;
                }
                if (sycl::reduce_over_group(sg, any_valid_local, sycl::plus<int>()) == 0) {
                    continue;
                }

                float alphas[Bq];
                float p_row[Bq];
                #pragma unroll
                for (int r = 0; r < Bq; ++r) {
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

                syclex::joint_matrix_copy(sg, tS, tP);

                #pragma unroll
                for (int d = 0; d < ND; ++d) {
                    auto pV = sycl::address_space_cast<
                        sycl::access::address_space::global_space,
                        sycl::access::decorated::no>(v_tile + d * 16);
                    syclex::joint_matrix_load(sg, tV, pV, kv_dim);
                    syclex::joint_matrix_mad(sg, tO[d], tP, tV, tO[d]);
                }
            }

            float inv_l[Bq];
            #pragma unroll
            for (int r = 0; r < Bq; ++r) {
                inv_l[r] = (l[r] > 0.0f) ? (1.0f / l[r]) : 0.0f;
            }
            #pragma unroll
            for (int d = 0; d < ND; ++d) {
                auto wd_o = sycl::ext::oneapi::detail::get_wi_data(sg, tO[d]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    auto [rr, cc] = wd_o[i].get_coord();
                    const int t = r0 + static_cast<int>(rr);
                    if (t < M) {
                        const std::size_t off =
                            static_cast<std::size_t>(t) * q_stride + head_q_off +
                            static_cast<std::size_t>(d * 16 + static_cast<int>(cc));
                        const float g = 1.0f / (1.0f + sycl::exp(-gate_q[off]));
                        out16[off] = static_cast<sycl::half>(static_cast<float>(wd_o[i]) * inv_l[rr] * g);
                    }
                }
            }
        }
    };

    q.parallel_for(range, QsaFlashXmxKernel{k_h, v_h, q_h, gate_q, keep_mask, out16,
                                            M, pos0, max_tok, n_heads, n_kv, gqa,
                                            kv_dim, q_stride, scale_log2});
}

} // namespace

void kernel_qsa_attention_batch_f32(float* kcache, float* vcache, std::size_t max_tok,
                                    const float* q_norm, const float* k_new, const float* v_new,
                                    const float* gate_q, const std::uint8_t* keep_mask,
                                    std::uint16_t* out_gated_f16,
                                    int M, std::size_t pos0,
                                    int n_heads, int n_kv, int hd,
                                    const std::int64_t* pos0_dev) {
    if (M <= 0 || n_heads <= 0 || n_kv <= 0 || hd <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t kv_dim = static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(hd);
    const std::size_t hd_z = static_cast<std::size_t>(hd);
    auto* out16 = reinterpret_cast<sycl::half*>(out_gated_f16);
    // 1) Append new K/V rows to cache.
    q.parallel_for(sycl::range<1>(static_cast<std::size_t>(M) * kv_dim), [=](sycl::id<1> idx) {
        const std::size_t base_pos = pos0_dev ? static_cast<std::size_t>(*pos0_dev) : pos0;
        const std::size_t t = idx[0] / kv_dim;
        const std::size_t d = idx[0] % kv_dim;
        const std::size_t off = (base_pos + t) * kv_dim + d;
        kcache[off] = k_new[idx[0]];
        vcache[off] = v_new[idx[0]];
    });
    // 2) Direct-global XMX/DPAS FlashQSA (bypassed for low-M verify and graph capture).
    const bool qsa_xmx = [&]() {
        if (pos0_dev != nullptr || M <= 8) return false;
        const char* env = bm_getenv_cstr("BATTLEMAGE_QSA_XMX");
        if (env && env[0] == '0') return false;
        if ((hd % 16) != 0 || hd > 256 || n_kv <= 0 || (n_heads % n_kv) != 0) return false;
        const std::size_t q_stride_b = static_cast<std::size_t>(n_heads) * hd_z * sizeof(sycl::half);
        const std::size_t kv_dim_b = kv_dim * sizeof(sycl::half);
        return (q_stride_b % 16 == 0) && (kv_dim_b % 16 == 0);
    }();
    if (qsa_xmx) {
        const std::size_t total_tok = pos0 + static_cast<std::size_t>(M);
        const std::size_t tok_pad = (total_tok + 15u) & ~std::size_t(15u);
        auto al = [](std::size_t b) { return (b + 255u) & ~std::size_t(255u); };
        const std::size_t k_bytes = al(tok_pad * kv_dim * sizeof(sycl::half));
        const std::size_t v_bytes = al(tok_pad * kv_dim * sizeof(sycl::half));
        const std::size_t q_bytes = al(static_cast<std::size_t>(M) *
                                       static_cast<std::size_t>(n_heads) * hd_z * sizeof(sycl::half));
        std::uint8_t* scratch = static_cast<std::uint8_t*>(get_sycl_scratch(k_bytes + v_bytes + q_bytes));
        auto* k_h = reinterpret_cast<sycl::half*>(scratch);
        auto* v_h = reinterpret_cast<sycl::half*>(scratch + k_bytes);
        auto* q_h = reinterpret_cast<sycl::half*>(scratch + k_bytes + v_bytes);
        const std::size_t total_kv = total_tok * kv_dim;
        const std::size_t pad_kv = (tok_pad - total_tok) * kv_dim;
        const std::size_t total_q = static_cast<std::size_t>(M) * static_cast<std::size_t>(n_heads) * hd_z;
        q.parallel_for(sycl::range<1>(total_kv), [=](sycl::id<1> idx) {
            k_h[idx[0]] = static_cast<sycl::half>(kcache[idx[0]]);
            v_h[idx[0]] = static_cast<sycl::half>(vcache[idx[0]]);
        });
        if (pad_kv > 0) {
            q.parallel_for(sycl::range<1>(pad_kv), [=](sycl::id<1> idx) {
                k_h[total_kv + idx[0]] = static_cast<sycl::half>(0.0f);
                v_h[total_kv + idx[0]] = static_cast<sycl::half>(0.0f);
            });
        }
        q.parallel_for(sycl::range<1>(total_q), [=](sycl::id<1> idx) {
            q_h[idx[0]] = static_cast<sycl::half>(q_norm[idx[0]]);
        });
        switch (hd / 16) {
            case 1: launch_qsa_flash_xmx<1>(q, k_h, v_h, q_h, gate_q, keep_mask, out16, M, pos0, max_tok, n_heads, n_kv, hd); break;
            case 2: launch_qsa_flash_xmx<2>(q, k_h, v_h, q_h, gate_q, keep_mask, out16, M, pos0, max_tok, n_heads, n_kv, hd); break;
            case 4: launch_qsa_flash_xmx<4>(q, k_h, v_h, q_h, gate_q, keep_mask, out16, M, pos0, max_tok, n_heads, n_kv, hd); break;
            case 8: launch_qsa_flash_xmx<8>(q, k_h, v_h, q_h, gate_q, keep_mask, out16, M, pos0, max_tok, n_heads, n_kv, hd); break;
            case 16: launch_qsa_flash_xmx<16>(q, k_h, v_h, q_h, gate_q, keep_mask, out16, M, pos0, max_tok, n_heads, n_kv, hd); break;
            default: break;
        }
        return;
    }
    // 3) Scalar fallback: Tiled GQA Online-Softmax FlashQSA.
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(hd));
    const int gqa = n_heads / n_kv;
    if (hd <= 256 && gqa > 0) {
        const int Bq = std::max(1, std::min(8, 64 / gqa));
        constexpr int Bk = 16;
        const int n_sg = Bq * gqa;
        const std::size_t WG = static_cast<std::size_t>(n_sg) * 16;
        const int n_tb = (M + Bq - 1) / Bq;
        const std::size_t total_wg = static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(n_tb);
        q.submit([&](sycl::handler& ch) {
            sycl::local_accessor<float, 1> K_slm(static_cast<std::size_t>(Bk) * hd_z, ch);
            sycl::local_accessor<float, 1> V_slm(static_cast<std::size_t>(Bk) * hd_z, ch);
            ch.parallel_for(sycl::nd_range<1>(total_wg * WG, WG),
                            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto grp = item.get_group();
                auto sg = item.get_sub_group();
                const std::size_t wg_id = item.get_group(0);
                const int kv_h = static_cast<int>(wg_id / static_cast<std::size_t>(n_tb));
                const int tb = static_cast<int>(wg_id % static_cast<std::size_t>(n_tb));
                const int t_base = tb * Bq;
                const std::size_t tid = item.get_local_id(0);
                const int sg_id = static_cast<int>(sg.get_group_id()[0]);
                const int lane = static_cast<int>(sg.get_local_id()[0]);
                const int local_t = sg_id / gqa;
                const int local_h = sg_id % gqa;
                const int t = t_base + local_t;
                const int h = kv_h * gqa + local_h;
                const bool active = (t < M);
                const std::size_t base_pos = pos0_dev ? static_cast<std::size_t>(*pos0_dev) : pos0;
                const std::size_t pp = base_pos + static_cast<std::size_t>(active ? t : 0);
                const std::size_t max_tt = base_pos + static_cast<std::size_t>(std::min(M, t_base + Bq));

                float q_reg[16];
                float o_reg[16];
                #pragma unroll
                for (int u = 0; u < 16; ++u) { q_reg[u] = 0.0f; o_reg[u] = 0.0f; }
                float m_i = -1e30f;
                float l_i = 0.0f;
                const int max_d = (hd > 0) ? (hd - 1) : 0;
                if (active) {
                    const float* qh = q_norm + (static_cast<std::size_t>(t) * static_cast<std::size_t>(n_heads) + static_cast<std::size_t>(h)) * hd_z;
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        const int d0 = lane + u * 16;
                        if (d0 < hd) q_reg[u] = qh[d0];
                    }
                }

                for (std::size_t j0 = 0; j0 < max_tt; j0 += static_cast<std::size_t>(Bk)) {
                    const int cur_bk = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(Bk), max_tt - j0));
                    if (keep_mask) {
                        bool any_keep = false;
                        const int cur_bq = std::min(Bq, M - t_base);
                        const std::size_t check_n = static_cast<std::size_t>(cur_bq) * static_cast<std::size_t>(cur_bk);
                        for (std::size_t idx = tid; idx < check_n; idx += WG) {
                            const int lt = static_cast<int>(idx / static_cast<std::size_t>(cur_bk));
                            const int lj = static_cast<int>(idx % static_cast<std::size_t>(cur_bk));
                            const std::size_t t_chk = static_cast<std::size_t>(t_base + lt);
                            const std::size_t j_chk = j0 + static_cast<std::size_t>(lj);
                            if (j_chk <= base_pos + t_chk && keep_mask[t_chk * max_tok + j_chk]) {
                                any_keep = true;
                                break;
                            }
                        }
                        if (!sycl::any_of_group(grp, any_keep)) continue;
                    }
                    const std::size_t load_n = static_cast<std::size_t>(cur_bk) * hd_z;
                    for (std::size_t idx = tid; idx < load_n; idx += WG) {
                        const std::size_t jj = idx / hd_z;
                        const std::size_t d = idx % hd_z;
                        const std::size_t kv_off = (j0 + jj) * kv_dim + static_cast<std::size_t>(kv_h) * hd_z + d;
                        K_slm[idx] = kcache[kv_off];
                        V_slm[idx] = vcache[kv_off];
                    }
                    sycl::group_barrier(grp);
                    if (active) {
                        for (int jj = 0; jj < cur_bk; ++jj) {
                            const std::size_t j = j0 + static_cast<std::size_t>(jj);
                            if (j > pp) break;
                            if (keep_mask && !keep_mask[static_cast<std::size_t>(t) * max_tok + j]) continue;
                            const std::size_t base = static_cast<std::size_t>(jj) * hd_z;
                            float dot = 0.0f;
                            #pragma unroll
                            for (int u = 0; u < 16; ++u) {
                                const int d = sycl::min(lane + u * 16, max_d);
                                dot += q_reg[u] * K_slm[base + static_cast<std::size_t>(d)];
                            }
                            dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                            const float m_new = sycl::fmax(m_i, dot);
                            const float alpha = (m_i <= -1e29f) ? 0.0f : sycl::native::exp2((m_i - m_new) * 1.4426950408889634f);
                            const float p = sycl::native::exp2((dot - m_new) * 1.4426950408889634f);
                            l_i = l_i * alpha + p;
                            m_i = m_new;
                            #pragma unroll
                            for (int u = 0; u < 16; ++u) {
                                const int d = sycl::min(lane + u * 16, max_d);
                                o_reg[u] = o_reg[u] * alpha + p * V_slm[base + static_cast<std::size_t>(d)];
                            }
                        }
                    }
                    sycl::group_barrier(grp);
                }

                if (active) {
                    const float inv_l = l_i > 0.0f ? (1.0f / l_i) : 0.0f;
                    const std::size_t ooff = (static_cast<std::size_t>(t) * static_cast<std::size_t>(n_heads) + static_cast<std::size_t>(h)) * hd_z;
                    const float* gate_h = gate_q + ooff;
                    sycl::half* out_h = out16 + ooff;
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        const int d0 = lane + u * 16;
                        if (d0 < hd) {
                            const float g = 1.0f / (1.0f + sycl::exp(-gate_h[d0]));
                            out_h[d0] = static_cast<sycl::half>(o_reg[u] * inv_l * g);
                        }
                    }
                }
            });
        });
        return;
    }

    // Fallback for hd > 256.
    const int B = 8;
    const std::size_t sc_floats = static_cast<std::size_t>(B) * static_cast<std::size_t>(n_heads) * max_tok;
    float* sc_scratch = static_cast<float*>(get_sycl_scratch(sc_floats * sizeof(float)));
    const std::size_t gqa_z = static_cast<std::size_t>(n_heads / n_kv);
    for (int t0 = 0; t0 < M; t0 += B) {
        const int cur_b = std::min(B, M - t0);
        q.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(cur_b) * static_cast<std::size_t>(n_heads) * 128, 128),
                       [=](sycl::nd_item<1> item) {
            const std::size_t gid = item.get_group(0);
            const int b = static_cast<int>(gid / static_cast<std::size_t>(n_heads));
            const int h = static_cast<int>(gid % static_cast<std::size_t>(n_heads));
            const int t = t0 + b;
            const std::size_t tid = item.get_local_id(0);
            const std::size_t base_pos = pos0_dev ? static_cast<std::size_t>(*pos0_dev) : pos0;
            const std::size_t pp = base_pos + static_cast<std::size_t>(t);
            const std::size_t tt = pp + 1;
            const std::size_t kv_h = static_cast<std::size_t>(h) / gqa_z;
            const float* qh = q_norm + (static_cast<std::size_t>(t) * static_cast<std::size_t>(n_heads) + static_cast<std::size_t>(h)) * hd_z;
            const float* gate_h = gate_q + (static_cast<std::size_t>(t) * static_cast<std::size_t>(n_heads) + static_cast<std::size_t>(h)) * hd_z;
            sycl::half* out_h = out16 + (static_cast<std::size_t>(t) * static_cast<std::size_t>(n_heads) + static_cast<std::size_t>(h)) * hd_z;
            float* sc = sc_scratch + (static_cast<std::size_t>(b) * static_cast<std::size_t>(n_heads) + static_cast<std::size_t>(h)) * max_tok;
            float mx = -1e30f;
            for (std::size_t j = tid; j < tt; j += 128) {
                if (keep_mask && !keep_mask[static_cast<std::size_t>(t) * max_tok + j]) {
                    sc[j] = -1e30f;
                    continue;
                }
                const float* kj = kcache + j * kv_dim + kv_h * hd_z;
                float dot = 0.0f;
                for (std::size_t d = 0; d < hd_z; ++d) dot += qh[d] * kj[d];
                const float s = dot * scale;
                sc[j] = s;
                mx = sycl::fmax(mx, s);
            }
            mx = sycl::reduce_over_group(item.get_group(), mx, sycl::maximum<float>());
            float sum = 0.0f;
            for (std::size_t j = tid; j < tt; j += 128) {
                if (sc[j] > -1e29f) {
                    const float e = sycl::exp(sc[j] - mx);
                    sc[j] = e;
                    sum += e;
                } else {
                    sc[j] = 0.0f;
                }
            }
            sum = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
            const float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
            for (std::size_t j = tid; j < tt; j += 128) sc[j] *= inv;
            sycl::group_barrier(item.get_group());
            for (std::size_t d = tid; d < hd_z; d += 128) {
                float a = 0.0f;
                for (std::size_t j = 0; j < tt; ++j) {
                    const float p = sc[j];
                    if (p != 0.0f) a += p * vcache[j * kv_dim + kv_h * hd_z + d];
                }
                const float g = 1.0f / (1.0f + sycl::exp(-gate_h[d]));
                out_h[d] = static_cast<sycl::half>(a * g);
            }
        });
    }
}

// =========================================================================
// Phase C (v1.0.0): Quantized QSA KV-Q8 append + attention.
// Per-64-element symmetric INT8 codes (int8_t) + FP16 group scale.
// QSA per-token KV memory halves vs FP32 (2x reduction at group-64).
// =========================================================================

namespace {

// Convert packed KV-Q8 rows [0..total_tok) into FP16 scratch [tok_pad, kv_dim] for
// direct-global XMX FlashAttention. k_scale/v_scale each have stride n_kv * ng.
inline void qsa_q8_dequant_to_f16(sycl::queue& q,
                                  const std::int8_t* k_code, const std::int8_t* v_code,
                                  const std::uint16_t* k_scale, const std::uint16_t* v_scale,
                                  sycl::half* k_h, sycl::half* v_h,
                                  std::size_t total_tok, std::size_t tok_pad,
                                  int n_kv, int hd) {
    const std::size_t kv_dim = static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(hd);
    const std::size_t ng = (static_cast<std::size_t>(hd) + 63) / 64;
    const std::size_t scale_tok = static_cast<std::size_t>(n_kv) * ng;
    const std::size_t total = total_tok * kv_dim;
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const std::size_t t = idx[0] / kv_dim;
        const std::size_t d = idx[0] % kv_dim;
        const std::size_t h = d / static_cast<std::size_t>(hd);
        const std::size_t dd = d % static_cast<std::size_t>(hd);
        const std::size_t g = dd / 64;
        const std::size_t s_idx = t * scale_tok + h * ng + g;
        const float sk = sycl::bit_cast<sycl::half>(k_scale[s_idx]);
        const float sv = sycl::bit_cast<sycl::half>(v_scale[s_idx]);
        k_h[idx[0]] = static_cast<sycl::half>(static_cast<float>(k_code[idx[0]]) * sk);
        v_h[idx[0]] = static_cast<sycl::half>(static_cast<float>(v_code[idx[0]]) * sv);
    });
    const std::size_t pad_kv = (tok_pad - total_tok) * kv_dim;
    if (pad_kv > 0) {
        q.parallel_for(sycl::range<1>(pad_kv), [=](sycl::id<1> idx) {
            k_h[total + idx[0]] = static_cast<sycl::half>(0.0f);
            v_h[total + idx[0]] = static_cast<sycl::half>(0.0f);
        });
    }
}

void launch_qsa_flash_decode_q8(sycl::queue& q,
                                const std::int8_t* k_code, const std::int8_t* v_code,
                                const std::uint16_t* k_scale, const std::uint16_t* v_scale,
                                std::size_t max_tok,
                                const float* q_norm, const float* gate_q,
                                const std::uint8_t* keep_mask,
                                float* out_f32, std::uint16_t* out_f16,
                                int M, std::size_t pos0,
                                int n_heads, int n_kv, int hd,
                                const std::int64_t* pos0_dev) {
    if (M < 1 || M > 8 || hd <= 0 || hd > 256 || n_kv <= 0 || (n_heads % n_kv) != 0) return;
    const int gqa = n_heads / n_kv;
    const std::size_t hd_z = static_cast<std::size_t>(hd);
    const std::size_t kv_dim = static_cast<std::size_t>(n_kv) * hd_z;
    const std::size_t ng = (hd_z + 63u) / 64u;
    const std::size_t scale_tok = static_cast<std::size_t>(n_kv) * ng;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    int nsplit = 32;
    if (pos0_dev != nullptr) {
        nsplit = (M == 1 && max_tok <= 512u) ? 16 : 32;
    } else {
        const std::size_t tt_e = pos0 + static_cast<std::size_t>(M);
        nsplit = (tt_e <= 32u) ? 4 : (tt_e <= 512u ? 16 : (tt_e >= 4096u ? 64 : 32));
    }
    if (const char* ns_env = bm_getenv_cstr("BATTLEMAGE_QSA_FD_NSPLIT")) {
        const int forced = std::atoi(ns_env);
        if (forced >= 1 && forced <= 64) nsplit = forced;
    }
    const int NSPLIT = nsplit;
    const std::size_t nsplit_z = static_cast<std::size_t>(NSPLIT);
    const std::size_t q_total = static_cast<std::size_t>(M) * static_cast<std::size_t>(n_heads);
    const std::size_t m_bytes = ((q_total * nsplit_z * sizeof(float)) + 255u) & ~std::size_t(255u);
    const std::size_t l_bytes = m_bytes;
    const std::size_t o_bytes = q_total * nsplit_z * hd_z * sizeof(float);
    auto* base_ptr = static_cast<std::uint8_t*>(get_sycl_scratch(m_bytes + l_bytes + o_bytes));
    auto* partial_m = reinterpret_cast<float*>(base_ptr);
    auto* partial_l = reinterpret_cast<float*>(base_ptr + m_bytes);
    auto* partial_o = reinterpret_cast<float*>(base_ptr + m_bytes + l_bytes);

    // Pass 1: Split-KV online softmax with GQA-shared K/V loads in SLM.
    const int Bq = std::min(M, std::max(1, 32 / gqa));
    const int n_tb = (M + Bq - 1) / Bq;
    const int n_sg = Bq * gqa;
    const std::size_t WG = static_cast<std::size_t>(n_sg) * 16u;
    constexpr int Bk = 8;
    const std::size_t total_wg = static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(n_tb) * nsplit_z;
    const bool use_char4 = ((hd % 4) == 0) && ((kv_dim % 4) == 0);

    q.submit([&](sycl::handler& ch) {
        sycl::local_accessor<float, 1> K_slm(static_cast<std::size_t>(Bk) * hd_z, ch);
        sycl::local_accessor<float, 1> V_slm(static_cast<std::size_t>(Bk) * hd_z, ch);
        ch.parallel_for(sycl::nd_range<1>(total_wg * WG, WG),
                        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto grp = item.get_group();
            auto sg = item.get_sub_group();
            const std::size_t wg_id = item.get_group(0);
            const std::size_t split_id = wg_id % nsplit_z;
            const std::size_t rem = wg_id / nsplit_z;
            const int tb = static_cast<int>(rem % static_cast<std::size_t>(n_tb));
            const int kv_h = static_cast<int>(rem / static_cast<std::size_t>(n_tb));
            const int t_base = tb * Bq;
            const std::size_t tid = item.get_local_id(0);
            const int sg_id = static_cast<int>(sg.get_group_id()[0]);
            const int lane = static_cast<int>(sg.get_local_id()[0]);
            const int local_t = sg_id / gqa;
            const int local_h = sg_id % gqa;
            const int t = t_base + local_t;
            const int h = kv_h * gqa + local_h;
            const bool active = (t < M);
            const std::size_t base_pos = pos0_dev ? static_cast<std::size_t>(*pos0_dev) : pos0;
            const std::size_t pp = base_pos + static_cast<std::size_t>(active ? t : 0);
            const std::size_t tt_max = base_pos + static_cast<std::size_t>(std::min(M, t_base + Bq));
            const std::size_t chunk = (tt_max + nsplit_z - 1u) / nsplit_z;
            const std::size_t j_begin = split_id * chunk;
            const std::size_t j_end = sycl::min(tt_max, j_begin + chunk);
            const std::size_t qidx = static_cast<std::size_t>(active ? t : 0) * static_cast<std::size_t>(n_heads) +
                                     static_cast<std::size_t>(h);

            if (j_begin >= j_end) {
                if (active && lane == 0) {
                    partial_m[qidx * nsplit_z + split_id] = -1e30f;
                    partial_l[qidx * nsplit_z + split_id] = 0.0f;
                }
                return;
            }

            float q_reg[16];
            float o_reg[16];
            #pragma unroll
            for (int u = 0; u < 16; ++u) { q_reg[u] = 0.0f; o_reg[u] = 0.0f; }
            float m_i = -1e30f;
            float l_i = 0.0f;
            if (active) {
                const float* qh = q_norm + qidx * hd_z;
                #pragma unroll
                for (int u = 0; u < 16; ++u) {
                    const int d = lane + u * 16;
                    if (d < hd) q_reg[u] = qh[d];
                }
            }

            const std::size_t hd4 = hd_z / 4u;
            const int cur_bq = std::min(Bq, M - t_base);
            for (std::size_t j0 = j_begin; j0 < j_end; j0 += static_cast<std::size_t>(Bk)) {
                const int cur_bk = static_cast<int>(sycl::min<std::size_t>(static_cast<std::size_t>(Bk), j_end - j0));
                if (keep_mask) {
                    bool any_keep = false;
                    const std::size_t check_n = static_cast<std::size_t>(cur_bq) * static_cast<std::size_t>(cur_bk);
                    for (std::size_t idx = tid; idx < check_n; idx += WG) {
                        const int lt = static_cast<int>(idx / static_cast<std::size_t>(cur_bk));
                        const int lj = static_cast<int>(idx % static_cast<std::size_t>(cur_bk));
                        const std::size_t t_chk = static_cast<std::size_t>(t_base + lt);
                        const std::size_t j_chk = j0 + static_cast<std::size_t>(lj);
                        if (j_chk <= base_pos + t_chk && keep_mask[t_chk * max_tok + j_chk]) {
                            any_keep = true;
                            break;
                        }
                    }
                    if (!sycl::any_of_group(grp, any_keep)) continue;
                }
                if (use_char4) {
                    const std::size_t load_n = static_cast<std::size_t>(cur_bk) * hd4;
                    for (std::size_t idx = tid; idx < load_n; idx += WG) {
                        const std::size_t jj = idx / hd4;
                        const std::size_t d4 = idx % hd4;
                        const std::size_t d = d4 * 4u;
                        const std::size_t j = j0 + jj;
                        const std::size_t kv_off = j * kv_dim + static_cast<std::size_t>(kv_h) * hd_z + d;
                        const std::size_t g = d >> 6;
                        const std::size_t s_idx = j * scale_tok + static_cast<std::size_t>(kv_h) * ng + g;
                        const float sk = static_cast<float>(sycl::bit_cast<sycl::half>(k_scale[s_idx]));
                        const float sv = static_cast<float>(sycl::bit_cast<sycl::half>(v_scale[s_idx]));
                        const sycl::char4 kc = *reinterpret_cast<const sycl::char4*>(k_code + kv_off);
                        const sycl::char4 vc = *reinterpret_cast<const sycl::char4*>(v_code + kv_off);
                        const std::size_t loc = jj * hd_z + d;
                        K_slm[loc + 0] = static_cast<float>(kc.x()) * sk;
                        K_slm[loc + 1] = static_cast<float>(kc.y()) * sk;
                        K_slm[loc + 2] = static_cast<float>(kc.z()) * sk;
                        K_slm[loc + 3] = static_cast<float>(kc.w()) * sk;
                        V_slm[loc + 0] = static_cast<float>(vc.x()) * sv;
                        V_slm[loc + 1] = static_cast<float>(vc.y()) * sv;
                        V_slm[loc + 2] = static_cast<float>(vc.z()) * sv;
                        V_slm[loc + 3] = static_cast<float>(vc.w()) * sv;
                    }
                } else {
                    const std::size_t load_n = static_cast<std::size_t>(cur_bk) * hd_z;
                    for (std::size_t idx = tid; idx < load_n; idx += WG) {
                        const std::size_t jj = idx / hd_z;
                        const std::size_t d = idx % hd_z;
                        const std::size_t j = j0 + jj;
                        const std::size_t kv_off = j * kv_dim + static_cast<std::size_t>(kv_h) * hd_z + d;
                        const std::size_t g = d / 64u;
                        const std::size_t s_idx = j * scale_tok + static_cast<std::size_t>(kv_h) * ng + g;
                        const float sk = static_cast<float>(sycl::bit_cast<sycl::half>(k_scale[s_idx]));
                        const float sv = static_cast<float>(sycl::bit_cast<sycl::half>(v_scale[s_idx]));
                        const std::size_t loc = jj * hd_z + d;
                        K_slm[loc] = static_cast<float>(k_code[kv_off]) * sk;
                        V_slm[loc] = static_cast<float>(v_code[kv_off]) * sv;
                    }
                }
                sycl::group_barrier(grp);
                if (active) {
                    for (int jj = 0; jj < cur_bk; ++jj) {
                        const std::size_t j = j0 + static_cast<std::size_t>(jj);
                        if (j > pp) break;
                        if (keep_mask && !keep_mask[static_cast<std::size_t>(t) * max_tok + j]) continue;
                        const std::size_t base = static_cast<std::size_t>(jj) * hd_z;
                        float dot = 0.0f;
                        #pragma unroll
                        for (int u = 0; u < 16; ++u) {
                            const int d = lane + u * 16;
                            if (d < hd) dot += q_reg[u] * K_slm[base + static_cast<std::size_t>(d)];
                        }
                        dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                        const float m_new = sycl::fmax(m_i, dot);
                        const float alpha = (m_i <= -1e29f) ? 0.0f : sycl::native::exp2((m_i - m_new) * 1.4426950408889634f);
                        const float p = sycl::native::exp2((dot - m_new) * 1.4426950408889634f);
                        l_i = l_i * alpha + p;
                        m_i = m_new;
                        #pragma unroll
                        for (int u = 0; u < 16; ++u) {
                            const int d = lane + u * 16;
                            if (d < hd) o_reg[u] = o_reg[u] * alpha + p * V_slm[base + static_cast<std::size_t>(d)];
                        }
                    }
                }
                sycl::group_barrier(grp);
            }

            if (active) {
                if (lane == 0) {
                    partial_m[qidx * nsplit_z + split_id] = m_i;
                    partial_l[qidx * nsplit_z + split_id] = l_i;
                }
                if (l_i > 0.0f) {
                    float* od = partial_o + (qidx * nsplit_z + split_id) * hd_z;
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        const int d = lane + u * 16;
                        if (d < hd) od[d] = o_reg[u];
                    }
                }
            }
        });
    });

    // Pass 2: Log-Sum-Exp merge across splits + sigmoid output gate.
    constexpr std::size_t WGR = 256;
    q.submit([&](sycl::handler& ch) {
        sycl::local_accessor<float, 1> slm_w(64, ch);
        ch.parallel_for(sycl::nd_range<1>(q_total * WGR, WGR),
                        [=](sycl::nd_item<1> item) {
            auto grp = item.get_group();
            const std::size_t qidx = item.get_group(0);
            const std::size_t tid = item.get_local_id(0);
            if (tid == 0) {
                float m_max = -1e30f;
                for (std::size_t s = 0; s < nsplit_z; ++s) {
                    if (partial_l[qidx * nsplit_z + s] > 0.0f) {
                        m_max = sycl::fmax(m_max, partial_m[qidx * nsplit_z + s]);
                    }
                }
                float l_tot = 0.0f;
                for (std::size_t s = 0; s < nsplit_z; ++s) {
                    const float ls = partial_l[qidx * nsplit_z + s];
                    const float ws = (ls > 0.0f) ? sycl::exp(partial_m[qidx * nsplit_z + s] - m_max) : 0.0f;
                    slm_w[s] = ws;
                    l_tot += ls * ws;
                }
                const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
                for (std::size_t s = 0; s < nsplit_z; ++s) {
                    slm_w[s] *= inv_l;
                }
            }
            sycl::group_barrier(grp);
            auto* out16 = out_f16 ? (reinterpret_cast<sycl::half*>(out_f16) + qidx * hd_z) : nullptr;
            float* out32 = out_f32 ? (out_f32 + qidx * hd_z) : nullptr;
            const float* gq = gate_q + qidx * hd_z;
            for (std::size_t d = tid; d < hd_z; d += WGR) {
                float acc = 0.0f;
                for (std::size_t s = 0; s < nsplit_z; ++s) {
                    const float w = slm_w[s];
                    if (w != 0.0f) {
                        acc += w * partial_o[(qidx * nsplit_z + s) * hd_z + d];
                    }
                }
                const float g = 1.0f / (1.0f + sycl::exp(-gq[d]));
                const float val = acc * g;
                if (out32) out32[d] = val;
                if (out16) out16[d] = static_cast<sycl::half>(val);
            }
        });
    });
}

} // namespace

void kernel_qsa_attention_batch_q8(std::int8_t* k_code, std::int8_t* v_code,
                                   std::uint16_t* k_scale, std::uint16_t* v_scale,
                                   std::size_t max_tok,
                                   const float* q_norm, const float* k_new, const float* v_new,
                                   const float* gate_q, const std::uint8_t* keep_mask,
                                   std::uint16_t* out_gated_f16,
                                   int M, std::size_t pos0,
                                   int n_heads, int n_kv, int hd,
                                   const std::int64_t* pos0_dev) {
    if (M <= 0 || n_heads <= 0 || n_kv <= 0 || hd <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t kv_dim = static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(hd);
    const std::size_t hd_z = static_cast<std::size_t>(hd);
    const std::size_t ng = (hd_z + 63) / 64;
    const std::size_t scale_tok = static_cast<std::size_t>(n_kv) * ng;
    auto* out16 = reinterpret_cast<sycl::half*>(out_gated_f16);

    // 1) Append & quantize new K/V rows into KV-Q8 (separate k/v code and scale arrays).
    {
        const std::size_t total_groups = static_cast<std::size_t>(M) * static_cast<std::size_t>(n_kv) * ng * 2;
        constexpr std::size_t SG = 16;
        q.parallel_for(sycl::nd_range<1>(total_groups * SG, SG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t gidx = item.get_group(0);
            const std::size_t is_v = gidx % 2;
            const std::size_t rest = gidx / 2;
            const std::size_t g = rest % ng;
            const std::size_t h = (rest / ng) % static_cast<std::size_t>(n_kv);
            const std::size_t r = rest / (ng * static_cast<std::size_t>(n_kv));
            const std::size_t base_pos = pos0_dev ? static_cast<std::size_t>(*pos0_dev) : pos0;
            const std::size_t tok = base_pos + r;
            const std::size_t d0 = g * 64;
            const std::size_t d1 = sycl::min(hd_z, d0 + 64);
            const std::size_t count = d1 - d0;
            const float* src_row = (is_v ? v_new : k_new) + r * kv_dim + h * hd_z;
            float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float local_amax = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t loc = static_cast<std::size_t>(lane) * 4 + static_cast<std::size_t>(k);
                if (loc < count) {
                    const float v = src_row[d0 + loc];
                    vals[k] = v;
                    const float av = sycl::fabs(v);
                    if (av > local_amax) local_amax = av;
                }
            }
            const float amax = sycl::reduce_over_group(sg, local_amax, sycl::maximum<float>());
            const float sc_raw = (amax > 1e-12f) ? sycl::fmin(amax / 127.0f, 65504.0f) : 0.0f;
            const sycl::half sh = static_cast<sycl::half>(sc_raw);
            const float sc_q = static_cast<float>(sh);
            const float inv = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
            const std::size_t sidx = tok * scale_tok + h * ng + g;
            if (lane == 0) {
                (is_v ? v_scale : k_scale)[sidx] = sycl::bit_cast<std::uint16_t>(sh);
            }
            std::int8_t* dst = (is_v ? v_code : k_code) + tok * kv_dim + h * hd_z + d0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t loc = static_cast<std::size_t>(lane) * 4 + static_cast<std::size_t>(k);
                if (loc < count) {
                    const float v = vals[k] * inv;
                    int qi = static_cast<int>(v + (v >= 0.0f ? 0.5f : -0.5f));
                    qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
                    dst[loc] = static_cast<std::int8_t>(qi);
                }
            }
        });
    }

    // 2) Direct-global XMX/DPAS FlashQSA over FP16 scratch mirror reconstructed from KV-Q8.
    // Guard total_tok <= 8192 to cap FP16 mirror scratch at <= 16 MiB and avoid O(N^2) dequant at 96K.
    const std::size_t total_tok_all = pos0 + static_cast<std::size_t>(M);
    const bool qsa_xmx = [&]() {
        if (pos0_dev != nullptr || M <= 8) return false;
        const char* env = bm_getenv_cstr("BATTLEMAGE_QSA_XMX");
        if (env && env[0] == '0') return false;
        if (total_tok_all > 8192u) return false;
        if ((hd % 16) != 0 || hd > 256 || n_kv <= 0 || (n_heads % n_kv) != 0) return false;
        const std::size_t q_stride_b = static_cast<std::size_t>(n_heads) * hd_z * sizeof(sycl::half);
        const std::size_t kv_dim_b = kv_dim * sizeof(sycl::half);
        return (q_stride_b % 16 == 0) && (kv_dim_b % 16 == 0);
    }();
    if (qsa_xmx) {
        const std::size_t total_tok = pos0 + static_cast<std::size_t>(M);
        const std::size_t tok_pad = (total_tok + 15u) & ~std::size_t(15u);
        auto al = [](std::size_t b) { return (b + 255u) & ~std::size_t(255u); };
        const std::size_t k_bytes = al(tok_pad * kv_dim * sizeof(sycl::half));
        const std::size_t v_bytes = al(tok_pad * kv_dim * sizeof(sycl::half));
        const std::size_t q_bytes = al(static_cast<std::size_t>(M) *
                                       static_cast<std::size_t>(n_heads) * hd_z * sizeof(sycl::half));
        std::uint8_t* scratch = static_cast<std::uint8_t*>(get_sycl_scratch(k_bytes + v_bytes + q_bytes));
        auto* k_h = reinterpret_cast<sycl::half*>(scratch);
        auto* v_h = reinterpret_cast<sycl::half*>(scratch + k_bytes);
        auto* q_h = reinterpret_cast<sycl::half*>(scratch + k_bytes + v_bytes);
        qsa_q8_dequant_to_f16(q, k_code, v_code, k_scale, v_scale, k_h, v_h,
                              total_tok, tok_pad, n_kv, hd);
        const std::size_t total_q = static_cast<std::size_t>(M) * static_cast<std::size_t>(n_heads) * hd_z;
        q.parallel_for(sycl::range<1>(total_q), [=](sycl::id<1> idx) {
            q_h[idx[0]] = static_cast<sycl::half>(q_norm[idx[0]]);
        });
        switch (hd / 16) {
            case 1: launch_qsa_flash_xmx<1>(q, k_h, v_h, q_h, gate_q, keep_mask, out16, M, pos0, max_tok, n_heads, n_kv, hd); break;
            case 2: launch_qsa_flash_xmx<2>(q, k_h, v_h, q_h, gate_q, keep_mask, out16, M, pos0, max_tok, n_heads, n_kv, hd); break;
            case 4: launch_qsa_flash_xmx<4>(q, k_h, v_h, q_h, gate_q, keep_mask, out16, M, pos0, max_tok, n_heads, n_kv, hd); break;
            case 8: launch_qsa_flash_xmx<8>(q, k_h, v_h, q_h, gate_q, keep_mask, out16, M, pos0, max_tok, n_heads, n_kv, hd); break;
            case 16: launch_qsa_flash_xmx<16>(q, k_h, v_h, q_h, gate_q, keep_mask, out16, M, pos0, max_tok, n_heads, n_kv, hd); break;
            default: break;
        }
        return;
    }

    // 3) Split-KV FlashDecoding Q8 for low-M verify / decode.
    const int gqa = n_heads / n_kv;
    static const bool use_flash_dec = []() {
        const char* e = bm_getenv_cstr("BATTLEMAGE_QSA_FLASH_DECODE");
        return !e || e[0] != '0';
    }();
    if (use_flash_dec && M <= 8 && hd <= 256 && gqa > 0 && (n_heads % n_kv) == 0) {
        launch_qsa_flash_decode_q8(q, k_code, v_code, k_scale, v_scale, max_tok,
                                   q_norm, gate_q, keep_mask, nullptr, out_gated_f16,
                                   M, pos0, n_heads, n_kv, hd, pos0_dev);
        return;
    }

    // 4) Scalar fallback for hd not multiple of 16 or QSA_XMX=0 / FLASH_DECODE=0.
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(hd));
    if (hd <= 256 && gqa > 0) {
        const int Bq = std::max(1, std::min(8, 64 / gqa));
        constexpr int Bk = 16;
        const int n_sg = Bq * gqa;
        const std::size_t WG = static_cast<std::size_t>(n_sg) * 16;
        const int n_tb = (M + Bq - 1) / Bq;
        const std::size_t total_wg = static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(n_tb);
        q.submit([&](sycl::handler& ch) {
            sycl::local_accessor<float, 1> K_slm(static_cast<std::size_t>(Bk) * hd_z, ch);
            sycl::local_accessor<float, 1> V_slm(static_cast<std::size_t>(Bk) * hd_z, ch);
            ch.parallel_for(sycl::nd_range<1>(total_wg * WG, WG),
                            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto grp = item.get_group();
                auto sg = item.get_sub_group();
                const std::size_t wg_id = item.get_group(0);
                const int kv_h = static_cast<int>(wg_id / static_cast<std::size_t>(n_tb));
                const int tb = static_cast<int>(wg_id % static_cast<std::size_t>(n_tb));
                const int t_base = tb * Bq;
                const std::size_t tid = item.get_local_id(0);
                const int sg_id = static_cast<int>(sg.get_group_id()[0]);
                const int lane = static_cast<int>(sg.get_local_id()[0]);
                const int local_t = sg_id / gqa;
                const int local_h = sg_id % gqa;
                const int t = t_base + local_t;
                const int h = kv_h * gqa + local_h;
                const bool active = (t < M);
                const std::size_t base_pos = pos0_dev ? static_cast<std::size_t>(*pos0_dev) : pos0;
                const std::size_t pp = base_pos + static_cast<std::size_t>(active ? t : 0);
                const std::size_t max_tt = base_pos + static_cast<std::size_t>(std::min(M, t_base + Bq));
                float q_reg[16];
                float o_reg[16];
                #pragma unroll
                for (int u = 0; u < 16; ++u) { q_reg[u] = 0.0f; o_reg[u] = 0.0f; }
                float m_i = -1e30f;
                float l_i = 0.0f;
                const int max_d = (hd > 0) ? (hd - 1) : 0;
                if (active) {
                    const float* qh = q_norm + (static_cast<std::size_t>(t) * static_cast<std::size_t>(n_heads) +
                                                static_cast<std::size_t>(h)) * hd_z;
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        const int d0 = lane + u * 16;
                        if (d0 < hd) q_reg[u] = qh[d0];
                    }
                }
                for (std::size_t j0 = 0; j0 < max_tt; j0 += static_cast<std::size_t>(Bk)) {
                    const int cur_bk = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(Bk), max_tt - j0));
                    if (keep_mask) {
                        bool any_keep = false;
                        const int cur_bq = std::min(Bq, M - t_base);
                        const std::size_t check_n = static_cast<std::size_t>(cur_bq) * static_cast<std::size_t>(cur_bk);
                        for (std::size_t idx = tid; idx < check_n; idx += WG) {
                            const int lt = static_cast<int>(idx / static_cast<std::size_t>(cur_bk));
                            const int lj = static_cast<int>(idx % static_cast<std::size_t>(cur_bk));
                            const std::size_t t_chk = static_cast<std::size_t>(t_base + lt);
                            const std::size_t j_chk = j0 + static_cast<std::size_t>(lj);
                            if (j_chk <= base_pos + t_chk && keep_mask[t_chk * max_tok + j_chk]) {
                                any_keep = true;
                                break;
                            }
                        }
                        if (!sycl::any_of_group(grp, any_keep)) continue;
                    }
                    const std::size_t load_n = static_cast<std::size_t>(cur_bk) * hd_z;
                    for (std::size_t idx = tid; idx < load_n; idx += WG) {
                        const std::size_t jj = idx / hd_z;
                        const std::size_t d = idx % hd_z;
                        const std::size_t j = j0 + jj;
                        const std::size_t kv_off = j * kv_dim + static_cast<std::size_t>(kv_h) * hd_z + d;
                        const std::size_t g = d / 64;
                        const std::size_t s_idx = j * scale_tok + static_cast<std::size_t>(kv_h) * ng + g;
                        const float sk = sycl::bit_cast<sycl::half>(k_scale[s_idx]);
                        const float sv = sycl::bit_cast<sycl::half>(v_scale[s_idx]);
                        const std::size_t loc = jj * hd_z + d;
                        K_slm[loc] = static_cast<float>(k_code[kv_off]) * sk;
                        V_slm[loc] = static_cast<float>(v_code[kv_off]) * sv;
                    }
                    sycl::group_barrier(grp);
                    if (active) {
                        for (int jj = 0; jj < cur_bk; ++jj) {
                            const std::size_t j = j0 + static_cast<std::size_t>(jj);
                            if (j > pp) break;
                            if (keep_mask && !keep_mask[static_cast<std::size_t>(t) * max_tok + j]) continue;
                            const std::size_t base = static_cast<std::size_t>(jj) * hd_z;
                            float dot = 0.0f;
                            #pragma unroll
                            for (int u = 0; u < 16; ++u) {
                                const int d = sycl::min(lane + u * 16, max_d);
                                dot += q_reg[u] * K_slm[base + static_cast<std::size_t>(d)];
                            }
                            dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                            const float m_new = sycl::fmax(m_i, dot);
                            const float alpha = (m_i <= -1e29f) ? 0.0f : sycl::native::exp2((m_i - m_new) * 1.4426950408889634f);
                            const float p = sycl::native::exp2((dot - m_new) * 1.4426950408889634f);
                            l_i = l_i * alpha + p;
                            m_i = m_new;
                            #pragma unroll
                            for (int u = 0; u < 16; ++u) {
                                const int d = sycl::min(lane + u * 16, max_d);
                                o_reg[u] = o_reg[u] * alpha + p * V_slm[base + static_cast<std::size_t>(d)];
                            }
                        }
                    }
                    sycl::group_barrier(grp);
                }
                if (active) {
                    const float inv_l = l_i > 0.0f ? (1.0f / l_i) : 0.0f;
                    const std::size_t ooff = (static_cast<std::size_t>(t) * static_cast<std::size_t>(n_heads) +
                                              static_cast<std::size_t>(h)) * hd_z;
                    const float* gate_h = gate_q + ooff;
                    sycl::half* out_h = out16 + ooff;
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        const int d0 = lane + u * 16;
                        if (d0 < hd) {
                            const float g = 1.0f / (1.0f + sycl::exp(-gate_h[d0]));
                            out_h[d0] = static_cast<sycl::half>(o_reg[u] * inv_l * g);
                        }
                    }
                }
            });
        });
        return;
    }
}

void kernel_qsa_attention_step_q8(std::int8_t* k_code, std::int8_t* v_code,
                                  std::uint16_t* k_scale, std::uint16_t* v_scale,
                                  std::size_t max_tok,
                                  const float* q_norm, const float* k_new, const float* v_new,
                                  const float* gate_q, const std::uint8_t* keep_mask,
                                  float* out_gated, std::size_t pos,
                                  std::size_t n_heads, std::size_t n_kv, std::size_t hd,
                                  std::uint16_t* out_gated_f16, const std::int64_t* pos_dev) {
    if (n_heads == 0 || n_kv == 0 || hd == 0) return;
    auto& q = get_sycl_queue();
    const std::size_t kv_dim = n_kv * hd;
    const std::size_t pos_static = pos;
    const std::int64_t* pdev = pos_dev;
    const std::size_t cap_tok = (max_tok > 0) ? max_tok : (pos_static + 1);
    const std::size_t ng = (hd + 63) / 64;
    const std::size_t scale_tok = n_kv * ng;

    // Append & quantize single new row into KV-Q8.
    {
        constexpr std::size_t SG = 16;
        const std::size_t total_groups = n_kv * ng * 2;
        q.parallel_for(sycl::nd_range<1>(total_groups * SG, SG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t p = pdev ? static_cast<std::size_t>(*pdev) : pos_static;
            const std::size_t gidx = item.get_group(0);
            const std::size_t is_v = gidx % 2;
            const std::size_t rest = gidx / 2;
            const std::size_t g = rest % ng;
            const std::size_t h = rest / ng;
            const std::size_t d0 = g * 64;
            const std::size_t d1 = sycl::min(hd, d0 + 64);
            const std::size_t count = d1 - d0;
            const float* src_row = (is_v ? v_new : k_new) + h * hd;
            float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float local_amax = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t loc = static_cast<std::size_t>(lane) * 4 + static_cast<std::size_t>(k);
                if (loc < count) {
                    const float v = src_row[d0 + loc];
                    vals[k] = v;
                    const float av = sycl::fabs(v);
                    if (av > local_amax) local_amax = av;
                }
            }
            const float amax = sycl::reduce_over_group(sg, local_amax, sycl::maximum<float>());
            const float sc_raw = (amax > 1e-12f) ? sycl::fmin(amax / 127.0f, 65504.0f) : 0.0f;
            const sycl::half sh = static_cast<sycl::half>(sc_raw);
            const float sc_q = static_cast<float>(sh);
            const float inv = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
            const std::size_t sidx = p * scale_tok + h * ng + g;
            if (lane == 0) {
                (is_v ? v_scale : k_scale)[sidx] = sycl::bit_cast<std::uint16_t>(sh);
            }
            std::int8_t* dst = (is_v ? v_code : k_code) + p * kv_dim + h * hd + d0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t loc = static_cast<std::size_t>(lane) * 4 + static_cast<std::size_t>(k);
                if (loc < count) {
                    const float v = vals[k] * inv;
                    int qi = static_cast<int>(v + (v >= 0.0f ? 0.5f : -0.5f));
                    qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
                    dst[loc] = static_cast<std::int8_t>(qi);
                }
            }
        });
    }

    static const bool use_flash_dec = []() {
        const char* e = bm_getenv_cstr("BATTLEMAGE_QSA_FLASH_DECODE");
        return !e || e[0] != '0';
    }();
    if (use_flash_dec && hd <= 256 && n_kv > 0 && (n_heads % n_kv) == 0) {
        launch_qsa_flash_decode_q8(q, k_code, v_code, k_scale, v_scale, cap_tok,
                                   q_norm, gate_q, keep_mask, out_gated, out_gated_f16,
                                   1, pos_static, static_cast<int>(n_heads),
                                   static_cast<int>(n_kv), static_cast<int>(hd), pdev);
        return;
    }

    const float scale = 1.0f / sycl::sqrt(static_cast<float>(hd));
    const std::size_t gqa = n_heads / n_kv;
    constexpr std::size_t SG = 16;
    const std::size_t grid_tok = pdev ? std::max<std::size_t>(cap_tok, pos_static + 1)
                                      : (pos_static + 1);
    float* scores_scratch = static_cast<float*>(get_sycl_scratch(
        n_heads * grid_tok * sizeof(float)));

    // Phase A: QK dot products over KV-Q8 K codes.
    {
        const std::size_t pairs_per_wg = 16;
        const std::size_t total_pairs = n_heads * grid_tok;
        q.parallel_for(sycl::nd_range<1>(ceil_div(total_pairs, pairs_per_wg) * pairs_per_wg * SG,
                                         pairs_per_wg * SG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t pair = item.get_group(0) * pairs_per_wg + sg.get_group_id()[0];
            const std::size_t tt = pdev ? (static_cast<std::size_t>(*pdev) + 1) : (pos_static + 1);
            if (pair >= n_heads * tt) return;
            const std::size_t h = pair / tt;
            const std::size_t t = pair % tt;
            if (keep_mask && t < tt && !keep_mask[t]) {
                if (lane == 0) scores_scratch[h * grid_tok + t] = -1e30f;
                return;
            }
            const std::size_t kv_h = h / gqa;
            const float* qh = q_norm + h * hd;
            const std::int8_t* kt = k_code + t * kv_dim + kv_h * hd;
            float part = 0.0f;
            const std::uint16_t* ks_row = k_scale + t * scale_tok + kv_h * ng;
            for (std::size_t g = 0; g < ng; ++g) {
                const float sk = static_cast<float>(sycl::bit_cast<sycl::half>(ks_row[g]));
                const std::size_t d0 = g * 64;
                const std::size_t d1 = sycl::min(hd, d0 + 64);
                float gdot = 0.0f;
                for (std::size_t d = d0 + lane; d < d1; d += SG) {
                    gdot += qh[d] * static_cast<float>(kt[d]);
                }
                part += gdot * sk;
            }
            part = sycl::reduce_over_group(sg, part, sycl::plus<float>());
            if (lane == 0) scores_scratch[h * grid_tok + t] = part * scale;
        });
    }

    // Phase B: softmax + weighted V sum from KV-Q8 + gate (with SLM-tiled zero-prob skip for tt > 256).
    constexpr std::size_t WGB = 256;
    q.submit([&](sycl::handler& ch) {
        sycl::local_accessor<float, 1> slm_p(WGB, ch);
        ch.parallel_for(sycl::nd_range<1>(n_heads * WGB, WGB),
                        [=](sycl::nd_item<1> item) {
            auto grp = item.get_group();
            const std::size_t h = item.get_group(0);
            const std::size_t tid = item.get_local_id(0);
            const std::size_t kv_h = h / gqa;
            const std::size_t tt = pdev ? (static_cast<std::size_t>(*pdev) + 1) : (pos_static + 1);
            float* sc = scores_scratch + h * grid_tok;
            float mx = -1e30f;
            for (std::size_t t = tid; t < tt; t += WGB) mx = sycl::fmax(mx, sc[t]);
            mx = sycl::reduce_over_group(grp, mx, sycl::maximum<float>());
            float sum = 0.0f;
            for (std::size_t t = tid; t < tt; t += WGB) sum += sycl::exp(sc[t] - mx);
            sum = sycl::reduce_over_group(grp, sum, sycl::plus<float>());
            const float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
            for (std::size_t t = tid; t < tt; t += WGB) {
                sc[t] = (keep_mask && t < tt && !keep_mask[t]) ? 0.0f : (sycl::exp(sc[t] - mx) * inv);
            }
            sycl::group_barrier(grp);
            float* oh = out_gated ? (out_gated + h * hd) : nullptr;
            sycl::half* oh16 = out_gated_f16 ? (reinterpret_cast<sycl::half*>(out_gated_f16) + h * hd) : nullptr;
            if (tt <= WGB) {
                for (std::size_t d = tid; d < hd; d += WGB) {
                    float acc = 0.0f;
                    const std::size_t g = d / 64;
                    const std::uint16_t* vs_col = v_scale + kv_h * ng + g;
                    const std::int8_t* vc_col = v_code + kv_h * hd + d;
                    for (std::size_t t = 0; t < tt; ++t) {
                        const float p = sc[t];
                        if (p != 0.0f) {
                            const float sv = static_cast<float>(sycl::bit_cast<sycl::half>(vs_col[t * scale_tok]));
                            acc += p * static_cast<float>(vc_col[t * kv_dim]) * sv;
                        }
                    }
                    const float g_val = gate_q[h * hd + d];
                    const float val = acc * (1.0f / (1.0f + sycl::exp(-g_val)));
                    if (oh) oh[d] = val;
                    if (oh16) oh16[d] = static_cast<sycl::half>(val);
                }
            } else {
                const bool d_active = (tid < hd);
                const std::size_t d2 = tid + WGB;
                const bool d2_active = (d2 < hd);
                float acc = 0.0f, acc2 = 0.0f;
                const std::size_t g1 = sycl::min(tid / 64, ng - 1);
                const std::size_t g2 = sycl::min(d2 / 64, ng - 1);
                const std::uint16_t* vs_col1 = v_scale + kv_h * ng + g1;
                const std::uint16_t* vs_col2 = v_scale + kv_h * ng + g2;
                const std::int8_t* vc_col1 = v_code + kv_h * hd + tid;
                const std::int8_t* vc_col2 = v_code + kv_h * hd + d2;
                for (std::size_t t0 = 0; t0 < tt; t0 += WGB) {
                    const std::size_t tile_n = sycl::min(WGB, tt - t0);
                    const float pv = (tid < tile_n) ? sc[t0 + tid] : 0.0f;
                    slm_p[tid] = pv;
                    if (!sycl::any_of_group(grp, pv != 0.0f)) continue;
                    sycl::group_barrier(grp);
                    if (d_active) {
                        for (std::size_t k = 0; k < tile_n; ++k) {
                            const float p = slm_p[k];
                            if (p != 0.0f) {
                                const std::size_t tk = t0 + k;
                                const float sv = static_cast<float>(sycl::bit_cast<sycl::half>(vs_col1[tk * scale_tok]));
                                acc += p * static_cast<float>(vc_col1[tk * kv_dim]) * sv;
                            }
                        }
                    }
                    if (d2_active) {
                        for (std::size_t k = 0; k < tile_n; ++k) {
                            const float p = slm_p[k];
                            if (p != 0.0f) {
                                const std::size_t tk = t0 + k;
                                const float sv = static_cast<float>(sycl::bit_cast<sycl::half>(vs_col2[tk * scale_tok]));
                                acc2 += p * static_cast<float>(vc_col2[tk * kv_dim]) * sv;
                            }
                        }
                    }
                    sycl::group_barrier(grp);
                }
                if (d_active) {
                    const float g_val = gate_q[h * hd + tid];
                    const float val = acc * (1.0f / (1.0f + sycl::exp(-g_val)));
                    if (oh) oh[tid] = val;
                    if (oh16) oh16[tid] = static_cast<sycl::half>(val);
                }
                if (d2_active) {
                    const float g_val = gate_q[h * hd + d2];
                    const float val = acc2 * (1.0f / (1.0f + sycl::exp(-g_val)));
                    if (oh) oh[d2] = val;
                    if (oh16) oh16[d2] = static_cast<sycl::half>(val);
                }
            }
        });
    });
}

void kernel_ple_post_batch_f32(const float* key, const float* value,
                               const float* hist_in, float* hist_out,
                               const float* norm_key, const float* norm_query,
                               const float* norm_conv, const float* conv_w,
                               float* res_hc, float* gated_scratch, float* normed_scratch,
                               int M, int hc, int embd, float eps,
                               int ngram, int kern, bool reset_hist) {
    if (M <= 0 || hc <= 0 || embd <= 0) return;
    auto& q = get_sycl_queue();
    const float inv_sqrt_embd = 1.0f / sycl::sqrt(static_cast<float>(embd));
    const int hist_len = (kern - 1) * ngram;
    const int dil = ngram;
    const std::size_t hc_dim = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
    // Stage 1+2: per (t, s) gated + normed.
    const std::size_t wg = 256;
    const std::size_t total_rows = static_cast<std::size_t>(M) * static_cast<std::size_t>(hc);
    q.parallel_for(sycl::nd_range<1>(total_rows * wg, wg), [=](sycl::nd_item<1> item) {
        const std::size_t row = item.get_group(0);
        const std::size_t t = row / static_cast<std::size_t>(hc);
        const std::size_t s = row % static_cast<std::size_t>(hc);
        const std::size_t tid = item.get_local_id(0);
        const float* ks = key + row * static_cast<std::size_t>(embd);
        const float* qs = res_hc + (t * static_cast<std::size_t>(hc_dim) + s * static_cast<std::size_t>(embd));
        const float* nk = norm_key + s * static_cast<std::size_t>(embd);
        const float* nq = norm_query + s * static_cast<std::size_t>(embd);
        const float* nc = norm_conv + s * static_cast<std::size_t>(embd);
        float sk = 0.0f, sq = 0.0f;
        for (int i = static_cast<int>(tid); i < embd; i += 256) {
            sk += ks[i] * ks[i];
            sq += qs[i] * qs[i];
        }
        sk = sycl::reduce_over_group(item.get_group(), sk, sycl::plus<float>());
        sq = sycl::reduce_over_group(item.get_group(), sq, sycl::plus<float>());
        const float inv_k = 1.0f / sycl::sqrt(sk / static_cast<float>(embd) + eps);
        const float inv_q = 1.0f / sycl::sqrt(sq / static_cast<float>(embd) + eps);
        float dot = 0.0f;
        for (int i = static_cast<int>(tid); i < embd; i += 256) {
            dot += (ks[i] * inv_k * nk[i]) * (qs[i] * inv_q * nq[i]);
        }
        dot = sycl::reduce_over_group(item.get_group(), dot, sycl::plus<float>());
        const float sv = dot * inv_sqrt_embd;
        const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(sv), 1e-6f));
        const float sgn = (sv > 0.0f) ? 1.0f : ((sv < 0.0f) ? -1.0f : 0.0f);
        const float g = 1.0f / (1.0f + sycl::exp(-(sgn * mag)));
        float* gs = gated_scratch + row * static_cast<std::size_t>(embd);
        float* ns = normed_scratch + row * static_cast<std::size_t>(embd);
        float ss = 0.0f;
        for (int i = static_cast<int>(tid); i < embd; i += 256) {
            gs[i] = value[t * static_cast<std::size_t>(embd) + static_cast<std::size_t>(i)] * g;
            ss += gs[i] * gs[i];
        }
        ss = sycl::reduce_over_group(item.get_group(), ss, sycl::plus<float>());
        const float inv_n = 1.0f / sycl::sqrt(ss / static_cast<float>(embd) + eps);
        for (int i = static_cast<int>(tid); i < embd; i += 256) {
            ns[i] = gs[i] * inv_n * nc[i];
        }
    });
    // Stage 3: dilated conv + residual add + hist.
    const std::size_t total_c = static_cast<std::size_t>(M) * hc_dim;
    q.parallel_for(sycl::range<1>(total_c), [=](sycl::id<1> idx) {
        const std::size_t t = idx[0] / hc_dim;
        const std::size_t c = idx[0] % hc_dim;
        const float* wc = conv_w + c * static_cast<std::size_t>(kern);
        float acc = 0.0f;
        for (int k = 0; k < kern; ++k) {
            const int hidx = k * dil;
            float v = 0.0f;
            if (hidx == hist_len) {
                v = normed_scratch[t * hc_dim + c];
            } else if (hidx < hist_len) {
                const int need_t = static_cast<int>(t) - (hist_len - hidx);
                if (need_t >= 0) {
                    v = normed_scratch[static_cast<std::size_t>(need_t) * hc_dim + c];
                } else {
                    const int h_off = need_t + hist_len;
                    if (!reset_hist && h_off >= 0 && h_off < hist_len) v = hist_in[static_cast<std::size_t>(h_off) * hc_dim + c];
                }
            }
            acc += wc[k] * v;
        }
        const float silu = acc / (1.0f + sycl::exp(-acc));
        res_hc[t * hc_dim + c] += gated_scratch[t * hc_dim + c] + silu;
        if (hist_out && t == static_cast<std::size_t>(M - 1)) {
            for (int k = 0; k < hist_len; ++k) {
                const int src_t = M - hist_len + k;
                float hv = 0.0f;
                if (src_t >= 0) hv = normed_scratch[static_cast<std::size_t>(src_t) * hc_dim + c];
                else {
                    const int h_off = src_t + hist_len;
                    if (!reset_hist && h_off >= 0 && h_off < hist_len) hv = hist_in[static_cast<std::size_t>(h_off) * hc_dim + c];
                }
                hist_out[static_cast<std::size_t>(k) * hc_dim + c] = hv;
            }
        }
    });
}

void kernel_swiglu_f32_to_f16(const float* gate, const float* up, std::uint16_t* out_f16, std::size_t n) {
    if (n == 0) return;
    auto& q = get_sycl_queue();
    auto* out = reinterpret_cast<sycl::half*>(out_f16);
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
        const float g = gate[idx[0]];
        const float u = up[idx[0]];
        float v = (g / (1.0f + sycl::exp(-g))) * u;
        if (!sycl::isfinite(v)) v = 0.0f;
        v = sycl::fmin(sycl::fmax(v, -65504.0f), 65504.0f);
        out[idx[0]] = static_cast<sycl::half>(v);
    });
}

void kernel_moe_shexp_share_batch_f32(const float* x_f32, const float* gate_inp,
                                      float* share, int M, int embd) {
    if (M <= 0 || embd <= 0) return;
    auto& q = get_sycl_queue();
    q.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(M) * 128, 128), [=](sycl::nd_item<1> item) {
        const std::size_t t = item.get_group(0);
        const std::size_t tid = item.get_local_id(0);
        const float* xt = x_f32 + t * static_cast<std::size_t>(embd);
        float d = 0.0f;
        for (int k = static_cast<int>(tid); k < embd; k += 128) d += xt[k] * gate_inp[k];
        d = sycl::reduce_over_group(item.get_group(), d, sycl::plus<float>());
        if (tid == 0) share[t] = 1.0f / (1.0f + sycl::exp(-d));
    });
}

void kernel_moe_router_batch_f32(const float* logits, const std::uint32_t* slot_table,
                                 float lam, int prot,
                                 std::uint32_t* out_ids, float* out_w,
                                 int M, int n_exp, int n_used) {
    if (M <= 0 || n_exp <= 0 || n_used <= 0) return;
    auto& q = get_sycl_queue();
    const int nf_cap = std::min(n_used, 16);
    q.submit([&](sycl::handler& ch) {
        sycl::local_accessor<std::uint32_t, 1> sm_sel(16, ch);
        sycl::local_accessor<float, 1> sm_w(16, ch);
        ch.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(M) * 256, 256),
                        [=](sycl::nd_item<1> item) {
            auto grp = item.get_group();
            const std::size_t t = grp.get_group_id()[0];
            const std::size_t tid = item.get_local_id(0);
            const float* row = logits + t * static_cast<std::size_t>(n_exp);
            const float mx_v = -1e30f;
            float lv = (tid < static_cast<std::size_t>(n_exp)) ? row[tid] : mx_v;
            float mx = sycl::reduce_over_group(grp, lv, sycl::maximum<float>());
            float pv = (tid < static_cast<std::size_t>(n_exp)) ? sycl::exp(lv - mx) : 0.0f;
            float lo = sycl::reduce_over_group(grp, (tid < static_cast<std::size_t>(n_exp)) ? pv : 1e30f, sycl::minimum<float>());
            float hi = sycl::reduce_over_group(grp, (tid < static_cast<std::size_t>(n_exp)) ? pv : -1e30f, sycl::maximum<float>());
            const int keep = (lam > 0.0f && n_used > 1 && prot < n_used && hi > lo) ? prot : n_used;
            const float bias = (lam > 0.0f && keep < n_used && hi > lo) ? (lam * (hi - lo)) : 0.0f;
            const std::uint32_t e = static_cast<std::uint32_t>(tid);
            const bool valid = tid < static_cast<std::size_t>(n_exp);
            auto score_at = [&](int k) {
                if (!valid) return -1e30f;
                float sc = pv;
                if (slot_table && lam > 0.0f && k >= keep) {
                    const std::uint32_t sl = slot_table[e];
                    if (sl == 0xFFFFFFFFu) sc += 0.0f;
                    else if (sl & 0x80000000u) sc += 0.35f * bias;
                    else sc += bias;
                }
                return sc;
            };
            bool used = false;
            for (int k = 0; k < nf_cap; ++k) {
                float sc = used ? -1e30f : score_at(k);
                const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(sc);
                const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                const std::uint64_t key = (static_cast<std::uint64_t>(ord) << 32) | (0xFFFFFFFFu - e);
                const std::uint64_t gkey = sycl::reduce_over_group(grp, key, sycl::maximum<std::uint64_t>());
                const int best = static_cast<int>(0xFFFFFFFFu - static_cast<std::uint32_t>(gkey & 0xFFFFFFFFull));
                if (static_cast<int>(e) == best) used = true;
                const float best_pv = sycl::reduce_over_group(grp, (static_cast<int>(e) == best) ? pv : 0.0f, sycl::plus<float>());
                if (tid == 0) {
                    sm_sel[k] = static_cast<std::uint32_t>(best);
                    sm_w[k] = best_pv;
                }
            }
            sycl::group_barrier(grp);
            if (tid == 0) {
                float wsum = 0.0f;
                for (int k = 0; k < nf_cap; ++k) wsum += sm_w[k];
                const float inv_w = wsum > 0.0f ? (1.0f / wsum) : 1.0f;
                for (int k = 0; k < nf_cap; ++k) {
                    out_ids[t * static_cast<std::size_t>(n_used) + static_cast<std::size_t>(k)] = sm_sel[k];
                    out_w[t * static_cast<std::size_t>(n_used) + static_cast<std::size_t>(k)] = sm_w[k] * inv_w;
                }
            }
        });
    });
}

void kernel_moe_gather_pad_f16(const std::uint16_t* x_f16, const std::int32_t* grp_tok_ids,
                               std::uint16_t* dst_f16, int n_pad_rows, int embd) {
    if (n_pad_rows <= 0 || embd <= 0) return;
    auto& q = get_sycl_queue();
    q.parallel_for(sycl::range<1>(static_cast<std::size_t>(n_pad_rows) * static_cast<std::size_t>(embd)),
                   [=](sycl::id<1> idx) {
        const std::size_t r = idx[0] / static_cast<std::size_t>(embd);
        const std::size_t d = idx[0] % static_cast<std::size_t>(embd);
        const std::int32_t src_t = grp_tok_ids[r];
        dst_f16[idx[0]] = (src_t >= 0)
            ? x_f16[static_cast<std::size_t>(src_t) * static_cast<std::size_t>(embd) + d]
            : static_cast<std::uint16_t>(0);
    });
}

namespace {
// Flat-tiled ESIMD W4A8 grouped gate+up+SwiGLU over multiple experts.
// tile_to_grp[ti] maps each 8-row tile ti in [0, total_tiles) to its expert group idx.
// Callers pad each expert bucket to a multiple of 16 rows (2 tiles), so every pair
// (2*p, 2*p+1) belongs to the same expert and shares a single weight load (halving
// weight bandwidth on Layer-Major prefill).
struct GroupedGateUpKernel {
    const std::int32_t* A;         // [total_tiles][ng][64 int32]
    const float* x_scales;         // [total_tiles][ng][8 fp32]
    const std::uint32_t* grp_desc; // [n_grp][16 u32]
    const std::int32_t* grp_tok_ids; // [total_tiles * 8]
    const std::uint32_t* tile_to_grp; // [total_tiles]
    std::uint16_t* act_f16;        // [total_tiles * 8][ffn]
    int total_tiles, total_work, embd, ffn, ng, tiles_n, nt;

    auto get(syclexp::properties_tag) const {
        return syclexp::properties{sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = static_cast<int>(it.get_global_id(0));
        if (gid >= total_work) return;
        const int ty = gid % tiles_n;
        const int pair_idx = gid / tiles_n;
        const int ti0 = pair_idx * 2;
        if (ti0 >= total_tiles) return;
        const int grp0 = static_cast<int>(tile_to_grp[ti0]);
        const bool pair_ok = (ti0 + 1 < total_tiles) &&
                             (static_cast<int>(tile_to_grp[ti0 + 1]) == grp0);
        const std::uint32_t* desc = grp_desc + static_cast<std::size_t>(grp0) * 16;
        const auto* Wg = reinterpret_cast<const std::uint32_t*>(
            static_cast<std::uint64_t>(desc[0]) | (static_cast<std::uint64_t>(desc[1]) << 32));
        const auto* Sg = reinterpret_cast<const std::uint16_t*>(
            static_cast<std::uint64_t>(desc[2]) | (static_cast<std::uint64_t>(desc[3]) << 32));
        const auto* Wu = reinterpret_cast<const std::uint32_t*>(
            static_cast<std::uint64_t>(desc[4]) | (static_cast<std::uint64_t>(desc[5]) << 32));
        const auto* Su = reinterpret_cast<const std::uint16_t*>(
            static_cast<std::uint64_t>(desc[6]) | (static_cast<std::uint64_t>(desc[7]) << 32));
        // Each work-item covers 1 column tile (16 cols) and processes up to 2 row tiles
        // (16 rows) sharing the same weight loads (halving weight traffic on paired tiles).
        const int n0 = ty * 16;
        if (n0 >= ffn) return;
        const unsigned w_pitch = static_cast<unsigned>(ng * 16 - 1);
        const std::uint32_t ng_u = static_cast<std::uint32_t>(ng);
        const std::uint32_t ffn_max = static_cast<std::uint32_t>(ffn - 1);
        const esimd_ns::simd<std::uint32_t, 16> lane16(0, 1);

        esimd_ns::simd<float, 128> acc_g0 = 0.0f;
        esimd_ns::simd<float, 128> acc_u0 = 0.0f;
        esimd_ns::simd<float, 128> acc_g1 = 0.0f;
        esimd_ns::simd<float, 128> acc_u1 = 0.0f;
        #pragma unroll 1
        for (int g = 0; g < ng; ++g) {
            esimd_ns::simd<int, 64> a0 =
                esimd_ns::block_load<int, 64>(A + (static_cast<std::size_t>(ti0) * ng + g) * 64);
            esimd_ns::simd<int, 64> a1 = pair_ok
                ? esimd_ns::block_load<int, 64>(A + (static_cast<std::size_t>(ti0 + 1) * ng + g) * 64)
                : esimd_ns::simd<int, 64>(0);

            esimd_ns::simd<int, 64> bg, bu;
            esimd_ns::simd<float, 16> sg, su;
            {
                auto tmp_g = esimd_ns::load_2d<std::uint32_t, 4, 16, 1, true, false>(
                    Wg + static_cast<std::size_t>(g) * 4, 15u, ffn_max, w_pitch, 0, n0);
                auto tmp_u = esimd_ns::load_2d<std::uint32_t, 4, 16, 1, true, false>(
                    Wu + static_cast<std::size_t>(g) * 4, 15u, ffn_max, w_pitch, 0, n0);
                bg = tmp_g.template bit_cast_view<int>() ^ static_cast<int>(0x88888888u);
                bu = tmp_u.template bit_cast_view<int>() ^ static_cast<int>(0x88888888u);
                const esimd_ns::simd<std::uint32_t, 16> cb = esimd_ns::min(
                    static_cast<std::uint32_t>(n0) + lane16, ffn_max);
                const auto soff = (cb * ng_u + static_cast<std::uint32_t>(g)) * 2u;
                auto s16g = esimd_ns::gather<std::uint16_t, 16>(Sg, soff);
                auto s16u = esimd_ns::gather<std::uint16_t, 16>(Su, soff);
                sg = s16g.template bit_cast_view<sycl::half>();
                su = s16u.template bit_cast_view<sycl::half>();
            }
            {
                const float* xsp = x_scales + (static_cast<std::size_t>(ti0) * ng + g) * 8;
                esimd_ns::simd<int, 128> dg = esimd_xmx::dpas<8, 8, int, int, int, int,
                    esimd_xmx::dpas_argument_type::s4, esimd_xmx::dpas_argument_type::s8>(
                    esimd_ns::simd<int, 128>(0), bg, a0);
                esimd_ns::simd<int, 128> du = esimd_xmx::dpas<8, 8, int, int, int, int,
                    esimd_xmx::dpas_argument_type::s4, esimd_xmx::dpas_argument_type::s8>(
                    esimd_ns::simd<int, 128>(0), bu, a0);
                esimd_ns::simd<float, 128> fg = static_cast<esimd_ns::simd<float, 128>>(dg);
                esimd_ns::simd<float, 128> fu = static_cast<esimd_ns::simd<float, 128>>(du);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float xs = xsp[r];
                    acc_g0.template select<16, 1>(r * 16) +=
                        fg.template select<16, 1>(r * 16) * (sg * xs);
                    acc_u0.template select<16, 1>(r * 16) +=
                        fu.template select<16, 1>(r * 16) * (su * xs);
                }
            }
            if (pair_ok) {
                const float* xsp = x_scales + (static_cast<std::size_t>(ti0 + 1) * ng + g) * 8;
                esimd_ns::simd<int, 128> dg = esimd_xmx::dpas<8, 8, int, int, int, int,
                    esimd_xmx::dpas_argument_type::s4, esimd_xmx::dpas_argument_type::s8>(
                    esimd_ns::simd<int, 128>(0), bg, a1);
                esimd_ns::simd<int, 128> du = esimd_xmx::dpas<8, 8, int, int, int, int,
                    esimd_xmx::dpas_argument_type::s4, esimd_xmx::dpas_argument_type::s8>(
                    esimd_ns::simd<int, 128>(0), bu, a1);
                esimd_ns::simd<float, 128> fg = static_cast<esimd_ns::simd<float, 128>>(dg);
                esimd_ns::simd<float, 128> fu = static_cast<esimd_ns::simd<float, 128>>(du);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float xs = xsp[r];
                    acc_g1.template select<16, 1>(r * 16) +=
                        fg.template select<16, 1>(r * 16) * (sg * xs);
                    acc_u1.template select<16, 1>(r * 16) +=
                        fu.template select<16, 1>(r * 16) * (su * xs);
                }
            }
        }
        auto* out_h = reinterpret_cast<sycl::half*>(act_f16);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int gm0 = ti0 * 8 + r;
            if (grp_tok_ids[gm0] >= 0) {
                const esimd_ns::simd<float, 16> vg = acc_g0.template select<16, 1>(r * 16);
                const esimd_ns::simd<float, 16> vu = acc_u0.template select<16, 1>(r * 16);
                const esimd_ns::simd<float, 16> silu = vg / (1.0f + esimd_ns::exp(-vg));
                auto outv = static_cast<esimd_ns::simd<sycl::half, 16>>(silu * vu);
                sycl::half* dst = out_h + static_cast<std::size_t>(gm0) * static_cast<std::size_t>(ffn) +
                                  static_cast<std::size_t>(n0);
                if (n0 + 16 <= ffn) esimd_ns::block_store(dst, outv);
                else for (int k = 0; k < ffn - n0; ++k) dst[k] = outv[k];
            }
            if (pair_ok) {
                const int gm1 = (ti0 + 1) * 8 + r;
                if (grp_tok_ids[gm1] >= 0) {
                    const esimd_ns::simd<float, 16> vg = acc_g1.template select<16, 1>(r * 16);
                    const esimd_ns::simd<float, 16> vu = acc_u1.template select<16, 1>(r * 16);
                    const esimd_ns::simd<float, 16> silu = vg / (1.0f + esimd_ns::exp(-vg));
                    auto outv = static_cast<esimd_ns::simd<sycl::half, 16>>(silu * vu);
                    sycl::half* dst = out_h + static_cast<std::size_t>(gm1) * static_cast<std::size_t>(ffn) +
                                      static_cast<std::size_t>(n0);
                    if (n0 + 16 <= ffn) esimd_ns::block_store(dst, outv);
                    else for (int k = 0; k < ffn - n0; ++k) dst[k] = outv[k];
                }
            }
        }
    }
};

struct GroupedDownKernel {
    const std::int32_t* A;          // [total_tiles][ng][64 int32]
    const float* x_scales;          // [total_tiles][ng][8 fp32]
    const std::uint32_t* grp_desc;  // [n_grp][16 u32]
    const std::int32_t* grp_tok_ids; // [total_tiles * 8]
    const std::uint32_t* tile_to_grp; // [total_tiles]
    float* down_rows;               // [total_tiles * 8][embd]
    int total_tiles, total_work, embd, ffn, ng, tiles_n, nt;

    auto get(syclexp::properties_tag) const {
        return syclexp::properties{sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = static_cast<int>(it.get_global_id(0));
        if (gid >= total_work) return;
        const int ty = gid % tiles_n;
        const int pair_idx = gid / tiles_n;
        const int ti0 = pair_idx * 2;
        if (ti0 >= total_tiles) return;
        const int grp0 = static_cast<int>(tile_to_grp[ti0]);
        const bool pair_ok = (ti0 + 1 < total_tiles) &&
                             (static_cast<int>(tile_to_grp[ti0 + 1]) == grp0);
        const std::uint32_t* desc = grp_desc + static_cast<std::size_t>(grp0) * 16;
        const auto* Wd = reinterpret_cast<const std::uint32_t*>(
            static_cast<std::uint64_t>(desc[8]) | (static_cast<std::uint64_t>(desc[9]) << 32));
        const auto* Sd = reinterpret_cast<const std::uint16_t*>(
            static_cast<std::uint64_t>(desc[10]) | (static_cast<std::uint64_t>(desc[11]) << 32));
        const int n0 = ty * 16;
        if (n0 >= embd) return;
        const unsigned w_pitch = static_cast<unsigned>(ng * 16 - 1);
        const std::uint32_t ng_u = static_cast<std::uint32_t>(ng);
        const std::uint32_t embd_max = static_cast<std::uint32_t>(embd - 1);
        const esimd_ns::simd<std::uint32_t, 16> lane16(0, 1);

        esimd_ns::simd<float, 128> acc0 = 0.0f;
        esimd_ns::simd<float, 128> acc1 = 0.0f;
        #pragma unroll 1
        for (int g = 0; g < ng; ++g) {
            esimd_ns::simd<int, 64> a0 =
                esimd_ns::block_load<int, 64>(A + (static_cast<std::size_t>(ti0) * ng + g) * 64);
            esimd_ns::simd<int, 64> a1 = pair_ok
                ? esimd_ns::block_load<int, 64>(A + (static_cast<std::size_t>(ti0 + 1) * ng + g) * 64)
                : esimd_ns::simd<int, 64>(0);

            esimd_ns::simd<int, 64> bd;
            esimd_ns::simd<float, 16> sd;
            {
                auto tmp = esimd_ns::load_2d<std::uint32_t, 4, 16, 1, true, false>(
                    Wd + static_cast<std::size_t>(g) * 4, 15u, embd_max, w_pitch, 0, n0);
                bd = tmp.template bit_cast_view<int>() ^ static_cast<int>(0x88888888u);
                const esimd_ns::simd<std::uint32_t, 16> cb = esimd_ns::min(
                    static_cast<std::uint32_t>(n0) + lane16, embd_max);
                const auto soff = (cb * ng_u + static_cast<std::uint32_t>(g)) * 2u;
                auto s16 = esimd_ns::gather<std::uint16_t, 16>(Sd, soff);
                sd = s16.template bit_cast_view<sycl::half>();
            }
            {
                const float* xsp = x_scales + (static_cast<std::size_t>(ti0) * ng + g) * 8;
                esimd_ns::simd<int, 128> dd = esimd_xmx::dpas<8, 8, int, int, int, int,
                    esimd_xmx::dpas_argument_type::s4, esimd_xmx::dpas_argument_type::s8>(
                    esimd_ns::simd<int, 128>(0), bd, a0);
                esimd_ns::simd<float, 128> fd = static_cast<esimd_ns::simd<float, 128>>(dd);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    acc0.template select<16, 1>(r * 16) +=
                        fd.template select<16, 1>(r * 16) * (sd * xsp[r]);
                }
            }
            if (pair_ok) {
                const float* xsp = x_scales + (static_cast<std::size_t>(ti0 + 1) * ng + g) * 8;
                esimd_ns::simd<int, 128> dd = esimd_xmx::dpas<8, 8, int, int, int, int,
                    esimd_xmx::dpas_argument_type::s4, esimd_xmx::dpas_argument_type::s8>(
                    esimd_ns::simd<int, 128>(0), bd, a1);
                esimd_ns::simd<float, 128> fd = static_cast<esimd_ns::simd<float, 128>>(dd);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    acc1.template select<16, 1>(r * 16) +=
                        fd.template select<16, 1>(r * 16) * (sd * xsp[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int gm0 = ti0 * 8 + r;
            if (grp_tok_ids[gm0] >= 0) {
                const auto v = acc0.template select<16, 1>(r * 16);
                float* dst = down_rows + static_cast<std::size_t>(gm0) * static_cast<std::size_t>(embd) +
                             static_cast<std::size_t>(n0);
                if (n0 + 16 <= embd) esimd_ns::block_store(dst, v);
                else for (int k = 0; k < embd - n0; ++k) dst[k] = v[k];
            }
            if (pair_ok) {
                const int gm1 = (ti0 + 1) * 8 + r;
                if (grp_tok_ids[gm1] >= 0) {
                    const auto v = acc1.template select<16, 1>(r * 16);
                    float* dst = down_rows + static_cast<std::size_t>(gm1) * static_cast<std::size_t>(embd) +
                                 static_cast<std::size_t>(n0);
                    if (n0 + 16 <= embd) esimd_ns::block_store(dst, v);
                    else for (int k = 0; k < embd - n0; ++k) dst[k] = v[k];
                }
            }
        }
    }
};
} // namespace

void kernel_moe_down_reduce_f32(const float* down_rows, const std::int32_t* tok_slot_rows,
                                const float* sel_w, float* moe_out,
                                int M, int n_used, int embd) {
    if (M <= 0 || embd <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t e = static_cast<std::size_t>(embd);
    const std::size_t total = static_cast<std::size_t>(M) * e;
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const std::size_t t = idx[0] / e;
        const std::size_t d = idx[0] % e;
        float acc = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            const std::int32_t row = tok_slot_rows[t * static_cast<std::size_t>(n_used) + static_cast<std::size_t>(k)];
            if (row >= 0) {
                acc += sel_w[t * static_cast<std::size_t>(n_used) + static_cast<std::size_t>(k)] *
                       down_rows[static_cast<std::size_t>(row) * e + d];
            }
        }
        moe_out[idx[0]] = acc;
    });
}

void kernel_moe_scatter_weighted_f32(const float* down_f32, const std::int32_t* tok_ids,
                                     const float* tok_w, float* moe_out,
                                     int n_rows, int embd) {
    if (n_rows <= 0 || embd <= 0) return;
    auto& q = get_sycl_queue();
    q.parallel_for(sycl::range<1>(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(embd)),
                   [=](sycl::id<1> idx) {
        const std::size_t r = idx[0] / static_cast<std::size_t>(embd);
        const std::size_t d = idx[0] % static_cast<std::size_t>(embd);
        const std::int32_t dst_t = tok_ids[r];
        if (dst_t >= 0) {
            float* dst = moe_out + static_cast<std::size_t>(dst_t) * static_cast<std::size_t>(embd) + d;
            sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space> ref(*dst);
            ref.fetch_add(tok_w[r] * down_f32[idx[0]]);
        }
    });
}

void kernel_moe_grouped_gate_up_swiglu_f16(const std::int32_t* x_q8_tile,
                                           const float* x_q8_scales,
                                           const std::uint32_t* grp_desc,
                                           const std::int32_t* grp_tok_ids,
                                           const std::uint32_t* tile_to_grp,
                                           std::uint16_t* act_f16,
                                           int total_tiles, int embd, int ffn) {
    if (total_tiles <= 0 || embd <= 0 || ffn <= 0) return;
    auto& q = get_sycl_queue();
    const int ng = embd / 32;
    const int nt = 1; // 16 cols per work-item (1 col tile x up to 2 row tiles)
    const int tiles_n = (ffn + 15) / 16;
    const int total_pairs = (total_tiles + 1) / 2;
    const int total_work = total_pairs * tiles_n;
    const std::size_t wg = 16;
    const std::size_t nwg = (static_cast<std::size_t>(total_work) + wg - 1) / wg;
    q.parallel_for(sycl::nd_range<1>(nwg * wg, wg),
                   GroupedGateUpKernel{x_q8_tile, x_q8_scales, grp_desc, grp_tok_ids, tile_to_grp,
                                       act_f16, total_tiles, total_work, embd, ffn, ng, tiles_n, nt});
}

void kernel_moe_grouped_down_f32(const std::int32_t* act_q8_tile,
                                 const float* act_q8_scales,
                                 const std::uint32_t* grp_desc,
                                 const std::int32_t* grp_tok_ids,
                                 const std::uint32_t* tile_to_grp,
                                 float* down_rows,
                                 int total_tiles, int embd, int ffn) {
    if (total_tiles <= 0 || embd <= 0 || ffn <= 0) return;
    auto& q = get_sycl_queue();
    const int ng = ffn / 32;
    const int nt = 1; // 16 cols per work-item (1 col tile x up to 2 row tiles)
    const int tiles_n = (embd + 15) / 16;
    const int total_pairs = (total_tiles + 1) / 2;
    const int total_work = total_pairs * tiles_n;
    const std::size_t wg = 16;
    const std::size_t nwg = (static_cast<std::size_t>(total_work) + wg - 1) / wg;
    q.parallel_for(sycl::nd_range<1>(nwg * wg, wg),
                   GroupedDownKernel{act_q8_tile, act_q8_scales, grp_desc, grp_tok_ids, tile_to_grp,
                                     down_rows, total_tiles, total_work, embd, ffn, ng, tiles_n, nt});
}

void kernel_moe_grouped_tail_gemv_f16(const std::uint16_t* x_f16,
                                      const std::uint32_t* grp_desc,
                                      const std::uint32_t* tail_meta,
                                      std::uint16_t* act_f16,
                                      float* down_rows,
                                      int n_items, int embd, int ffn) {
    if (n_items <= 0 || embd <= 0 || ffn <= 0) return;
    auto& q = get_sycl_queue();
    const auto* xh = reinterpret_cast<const sycl::half*>(x_f16);
    auto* act_h = reinterpret_cast<sycl::half*>(act_f16);
    const std::size_t ng_e = static_cast<std::size_t>(embd) / 32;
    const std::size_t ng_f = static_cast<std::size_t>(ffn) / 32;
    const std::size_t embd_z = static_cast<std::size_t>(embd);
    const std::size_t ffn_z = static_cast<std::size_t>(ffn);
    constexpr std::size_t SG = 16;
    constexpr std::size_t SGS_PER_WG = 8;

    // Phase 1: gate + up + SwiGLU -> act_f16[out_row * ffn + r]
    {
        const std::size_t total_rows = static_cast<std::size_t>(n_items) * ffn_z;
        const std::size_t num_wg = ceil_div(total_rows, SGS_PER_WG);
        q.parallel_for(sycl::nd_range<1>(num_wg * SG * SGS_PER_WG, SG * SGS_PER_WG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t row = item.get_group(0) * SGS_PER_WG + sg.get_group_id()[0];
            if (row >= total_rows) return;
            const std::size_t it_idx = row / ffn_z;
            const std::size_t r = row % ffn_z;
            const std::uint32_t tok = tail_meta[it_idx * 4 + 0];
            const std::uint32_t out_row = tail_meta[it_idx * 4 + 1];
            const std::uint32_t di = tail_meta[it_idx * 4 + 2];
            const std::uint32_t* d = grp_desc + static_cast<std::size_t>(di) * 16;
            const std::uint32_t qfmt = (d[14] & 3u) != 0 ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
            const std::uint32_t* gbase = reinterpret_cast<const std::uint32_t*>(
                static_cast<std::uint64_t>(d[0]) | (static_cast<std::uint64_t>(d[1]) << 32));
            const std::uint32_t* ubase = reinterpret_cast<const std::uint32_t*>(
                static_cast<std::uint64_t>(d[4]) | (static_cast<std::uint64_t>(d[5]) << 32));
            const auto* gsc = reinterpret_cast<const sycl::half*>(
                static_cast<std::uint64_t>(d[2]) | (static_cast<std::uint64_t>(d[3]) << 32)) + r * ng_e;
            const auto* usc = reinterpret_cast<const sycl::half*>(
                static_cast<std::uint64_t>(d[6]) | (static_cast<std::uint64_t>(d[7]) << 32)) + r * ng_e;
            const sycl::half* xt = xh + static_cast<std::size_t>(tok) * embd_z;
            float sg_sum = 0.0f, su_sum = 0.0f;
            if (qfmt == 1u) {
                sg_sum = bmgq3_row_dot_dev(gbase + r * ng_e * 3, gsc, xt, embd_z, lane, SG);
                su_sum = bmgq3_row_dot_dev(ubase + r * ng_e * 3, usc, xt, embd_z, lane, SG);
            } else if (qfmt == 2u) {
                sg_sum = bmgq2_row_dot_dev(gbase + r * ng_e * 2, gsc, xt, embd_z, lane, SG);
                su_sum = bmgq2_row_dot_dev(ubase + r * ng_e * 2, usc, xt, embd_z, lane, SG);
            } else {
                const auto* gpack = gbase + r * ng_e * 4;
                const auto* upack = ubase + r * ng_e * 4;
                #pragma unroll 2
                for (std::size_t g = lane; g < ng_e; g += SG) {
                    const float sc_g = static_cast<float>(gsc[g]);
                    const float sc_u = static_cast<float>(usc[g]);
                    const auto pwg = *reinterpret_cast<const sycl::uint4*>(gpack + g * 4);
                    const auto pwu = *reinterpret_cast<const sycl::uint4*>(upack + g * 4);
                    const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(xt + g * 32);
                    const std::uint32_t wg[4] = {pwg.x(), pwg.y(), pwg.z(), pwg.w()};
                    const std::uint32_t wu[4] = {pwu.x(), pwu.y(), pwu.z(), pwu.w()};
                    float dg = 0.0f, du = 0.0f, xsum = 0.0f;
                    #pragma unroll
                    for (int ww = 0; ww < 4; ++ww) {
                        const auto x0 = xv[ww * 2];
                        const auto x1 = xv[ww * 2 + 1];
                        const float xf0 = static_cast<float>(x0[0]), xf1 = static_cast<float>(x0[1]);
                        const float xf2 = static_cast<float>(x0[2]), xf3 = static_cast<float>(x0[3]);
                        const float xf4 = static_cast<float>(x1[0]), xf5 = static_cast<float>(x1[1]);
                        const float xf6 = static_cast<float>(x1[2]), xf7 = static_cast<float>(x1[3]);
                        xsum += xf0 + xf1 + xf2 + xf3 + xf4 + xf5 + xf6 + xf7;
                        const std::uint32_t a = wg[ww], b = wu[ww];
                        dg += static_cast<float>((a >> 0) & 0xFu) * xf0 +
                              static_cast<float>((a >> 4) & 0xFu) * xf1 +
                              static_cast<float>((a >> 8) & 0xFu) * xf2 +
                              static_cast<float>((a >> 12) & 0xFu) * xf3 +
                              static_cast<float>((a >> 16) & 0xFu) * xf4 +
                              static_cast<float>((a >> 20) & 0xFu) * xf5 +
                              static_cast<float>((a >> 24) & 0xFu) * xf6 +
                              static_cast<float>((a >> 28) & 0xFu) * xf7;
                        du += static_cast<float>((b >> 0) & 0xFu) * xf0 +
                              static_cast<float>((b >> 4) & 0xFu) * xf1 +
                              static_cast<float>((b >> 8) & 0xFu) * xf2 +
                              static_cast<float>((b >> 12) & 0xFu) * xf3 +
                              static_cast<float>((b >> 16) & 0xFu) * xf4 +
                              static_cast<float>((b >> 20) & 0xFu) * xf5 +
                              static_cast<float>((b >> 24) & 0xFu) * xf6 +
                              static_cast<float>((b >> 28) & 0xFu) * xf7;
                    }
                    const float z = 8.0f * xsum;
                    sg_sum += (dg - z) * sc_g;
                    su_sum += (du - z) * sc_u;
                }
            }
            sg_sum = sycl::reduce_over_group(sg, sg_sum, sycl::plus<float>());
            su_sum = sycl::reduce_over_group(sg, su_sum, sycl::plus<float>());
            if (lane == 0) {
                act_h[static_cast<std::size_t>(out_row) * ffn_z + r] =
                    static_cast<sycl::half>((sg_sum / (1.0f + sycl::exp(-sg_sum))) * su_sum);
            }
        });
    }

    // Phase 2: down -> down_rows[out_row * embd + r] (ROWS_PER_SG=2 when even)
    if ((embd % 2) == 0) {
        const std::size_t half_embd = embd_z / 2;
        const std::size_t total_pairs = static_cast<std::size_t>(n_items) * half_embd;
        const std::size_t num_wg = ceil_div(total_pairs, SGS_PER_WG);
        q.parallel_for(sycl::nd_range<1>(num_wg * SG * SGS_PER_WG, SG * SGS_PER_WG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t pidx = item.get_group(0) * SGS_PER_WG + sg.get_group_id()[0];
            if (pidx >= total_pairs) return;
            const std::size_t it_idx = pidx / half_embd;
            const std::size_t r0 = (pidx % half_embd) * 2;
            const std::uint32_t out_row = tail_meta[it_idx * 4 + 1];
            const std::uint32_t di = tail_meta[it_idx * 4 + 2];
            const std::uint32_t* d = grp_desc + static_cast<std::size_t>(di) * 16;
            const std::uint32_t qfmt = (d[14] & 3u) != 0 ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
            const std::uint32_t* dbase = reinterpret_cast<const std::uint32_t*>(
                static_cast<std::uint64_t>(d[8]) | (static_cast<std::uint64_t>(d[9]) << 32));
            const auto* ds0 = reinterpret_cast<const sycl::half*>(
                static_cast<std::uint64_t>(d[10]) | (static_cast<std::uint64_t>(d[11]) << 32)) + r0 * ng_f;
            const auto* ds1 = ds0 + ng_f;
            const sycl::half* ae = act_h + static_cast<std::size_t>(out_row) * ffn_z;
            float p0 = 0.0f, p1 = 0.0f;
            if (qfmt == 1u) {
                p0 = bmgq3_row_dot_dev(dbase + r0 * ng_f * 3, ds0, ae, ffn_z, lane, SG);
                p1 = bmgq3_row_dot_dev(dbase + (r0 + 1) * ng_f * 3, ds1, ae, ffn_z, lane, SG);
            } else if (qfmt == 2u) {
                p0 = bmgq2_row_dot_dev(dbase + r0 * ng_f * 2, ds0, ae, ffn_z, lane, SG);
                p1 = bmgq2_row_dot_dev(dbase + (r0 + 1) * ng_f * 2, ds1, ae, ffn_z, lane, SG);
            } else {
                const auto* dp0 = dbase + r0 * ng_f * 4;
                const auto* dp1 = dp0 + ng_f * 4;
                #pragma unroll 2
                for (std::size_t g = lane; g < ng_f; g += SG) {
                    const float sc0 = static_cast<float>(ds0[g]);
                    const float sc1 = static_cast<float>(ds1[g]);
                    const auto pw0 = *reinterpret_cast<const sycl::uint4*>(dp0 + g * 4);
                    const auto pw1 = *reinterpret_cast<const sycl::uint4*>(dp1 + g * 4);
                    const auto* av = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(ae + g * 32);
                    const std::uint32_t w0[4] = {pw0.x(), pw0.y(), pw0.z(), pw0.w()};
                    const std::uint32_t w1[4] = {pw1.x(), pw1.y(), pw1.z(), pw1.w()};
                    float d0 = 0.0f, d1 = 0.0f, xsum = 0.0f;
                    #pragma unroll
                    for (int ww = 0; ww < 4; ++ww) {
                        const auto av0 = av[ww * 2];
                        const auto av1 = av[ww * 2 + 1];
                        const float a0 = static_cast<float>(av0[0]), a1 = static_cast<float>(av0[1]);
                        const float a2 = static_cast<float>(av0[2]), a3 = static_cast<float>(av0[3]);
                        const float a4 = static_cast<float>(av1[0]), a5 = static_cast<float>(av1[1]);
                        const float a6 = static_cast<float>(av1[2]), a7 = static_cast<float>(av1[3]);
                        xsum += a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
                        const std::uint32_t q0 = w0[ww], q1 = w1[ww];
                        d0 += static_cast<float>((q0 >> 0) & 0xFu) * a0 +
                              static_cast<float>((q0 >> 4) & 0xFu) * a1 +
                              static_cast<float>((q0 >> 8) & 0xFu) * a2 +
                              static_cast<float>((q0 >> 12) & 0xFu) * a3 +
                              static_cast<float>((q0 >> 16) & 0xFu) * a4 +
                              static_cast<float>((q0 >> 20) & 0xFu) * a5 +
                              static_cast<float>((q0 >> 24) & 0xFu) * a6 +
                              static_cast<float>((q0 >> 28) & 0xFu) * a7;
                        d1 += static_cast<float>((q1 >> 0) & 0xFu) * a0 +
                              static_cast<float>((q1 >> 4) & 0xFu) * a1 +
                              static_cast<float>((q1 >> 8) & 0xFu) * a2 +
                              static_cast<float>((q1 >> 12) & 0xFu) * a3 +
                              static_cast<float>((q1 >> 16) & 0xFu) * a4 +
                              static_cast<float>((q1 >> 20) & 0xFu) * a5 +
                              static_cast<float>((q1 >> 24) & 0xFu) * a6 +
                              static_cast<float>((q1 >> 28) & 0xFu) * a7;
                    }
                    const float z = 8.0f * xsum;
                    p0 += (d0 - z) * sc0;
                    p1 += (d1 - z) * sc1;
                }
            }
            p0 = sycl::reduce_over_group(sg, p0, sycl::plus<float>());
            p1 = sycl::reduce_over_group(sg, p1, sycl::plus<float>());
            if (lane == 0) {
                down_rows[static_cast<std::size_t>(out_row) * embd_z + r0] = p0;
                down_rows[static_cast<std::size_t>(out_row) * embd_z + r0 + 1] = p1;
            }
        });
    } else {
        const std::size_t total_rows = static_cast<std::size_t>(n_items) * embd_z;
        const std::size_t num_wg = ceil_div(total_rows, SGS_PER_WG);
        q.parallel_for(sycl::nd_range<1>(num_wg * SG * SGS_PER_WG, SG * SGS_PER_WG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t row = item.get_group(0) * SGS_PER_WG + sg.get_group_id()[0];
            if (row >= total_rows) return;
            const std::size_t it_idx = row / embd_z;
            const std::size_t r = row % embd_z;
            const std::uint32_t out_row = tail_meta[it_idx * 4 + 1];
            const std::uint32_t di = tail_meta[it_idx * 4 + 2];
            const std::uint32_t* d = grp_desc + static_cast<std::size_t>(di) * 16;
            const std::uint32_t qfmt = (d[14] & 3u) != 0 ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
            const std::uint32_t* dbase = reinterpret_cast<const std::uint32_t*>(
                static_cast<std::uint64_t>(d[8]) | (static_cast<std::uint64_t>(d[9]) << 32));
            const auto* ds = reinterpret_cast<const sycl::half*>(
                static_cast<std::uint64_t>(d[10]) | (static_cast<std::uint64_t>(d[11]) << 32)) + r * ng_f;
            const sycl::half* ae = act_h + static_cast<std::size_t>(out_row) * ffn_z;
            float p = 0.0f;
            if (qfmt == 1u) {
                p = bmgq3_row_dot_dev(dbase + r * ng_f * 3, ds, ae, ffn_z, lane, SG);
            } else if (qfmt == 2u) {
                p = bmgq2_row_dot_dev(dbase + r * ng_f * 2, ds, ae, ffn_z, lane, SG);
            } else {
                p = bmgq4_row_dot_dev(dbase + r * ng_f * 4, ds, ae, ffn_z, lane, SG);
            }
            p = sycl::reduce_over_group(sg, p, sycl::plus<float>());
            if (lane == 0) down_rows[static_cast<std::size_t>(out_row) * embd_z + r] = p;
        });
    }
}

void kernel_moe_chunk_combine_hc_f32(const float* moe_out, const float* sh_down,
                                     const float* share, const float* inject,
                                     float* res_hc, int M, int hc, int embd) {
    if (M <= 0 || hc <= 0 || embd <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t e = static_cast<std::size_t>(embd);
    const std::size_t total = static_cast<std::size_t>(M) * static_cast<std::size_t>(hc) * e;
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const std::size_t i = idx[0] % e;
        const std::size_t tmp = idx[0] / e;
        const std::size_t s = tmp % static_cast<std::size_t>(hc);
        const std::size_t t = tmp / static_cast<std::size_t>(hc);
        const float v = moe_out[t * e + i] + (sh_down ? share[t] * sh_down[t * e + i] : 0.0f);
        res_hc[idx[0]] += v * inject[t * static_cast<std::size_t>(hc) + s];
    });
}

void kernel_moe_shexp_init_out_f32(const float* share, const float* sh_down,
                                   float* moe_out, int M, int embd) {
    if (M <= 0 || embd <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t e = static_cast<std::size_t>(embd);
    const std::size_t total = static_cast<std::size_t>(M) * e;
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const std::size_t t = idx[0] / e;
        const float sh = share ? share[t] : 1.0f;
        moe_out[idx[0]] = sh * sh_down[idx[0]];
    });
}

void kernel_moe_accum_batch_f32(const float* down_rows,
                                const std::int32_t* tok_local_row_map,
                                const float* sel_w,
                                const std::int32_t* touched_toks,
                                float* moe_out,
                                int n_touched, int n_used, int embd) {
    if (n_touched <= 0 || n_used <= 0 || embd <= 0) return;
    auto& q = get_sycl_queue();
    const int nu_cap = sycl::min(n_used, 16);
    const std::size_t e = static_cast<std::size_t>(embd);
    q.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(n_touched) * 128, 128),
                   [=](sycl::nd_item<1> item) {
        const std::size_t ti = item.get_group(0);
        const std::size_t tid = item.get_local_id(0);
        const std::size_t t = static_cast<std::size_t>(touched_toks[ti]);
        std::int32_t rows[16];
        float ws[16];
        const std::size_t map_base = ti * static_cast<std::size_t>(n_used);
        const std::size_t w_base = t * static_cast<std::size_t>(n_used);
        for (int k = 0; k < nu_cap; ++k) {
            rows[k] = tok_local_row_map[map_base + static_cast<std::size_t>(k)];
            ws[k] = sel_w[w_base + static_cast<std::size_t>(k)];
        }
        float* out_row = moe_out + t * e;
        for (std::size_t d = tid; d < e; d += 128) {
            float acc = out_row[d];
            for (int k = 0; k < nu_cap; ++k) {
                const std::int32_t r = rows[k];
                if (r >= 0) {
                    acc += ws[k] * down_rows[static_cast<std::size_t>(r) * e + d];
                }
            }
            out_row[d] = acc;
        }
        for (int k = nu_cap; k < n_used; ++k) {
            const std::int32_t r = tok_local_row_map[map_base + static_cast<std::size_t>(k)];
            if (r < 0) continue;
            const float w = sel_w[w_base + static_cast<std::size_t>(k)];
            for (std::size_t d = tid; d < e; d += 128) {
                moe_out[t * e + d] += w * down_rows[static_cast<std::size_t>(r) * e + d];
            }
        }
    });
}

// ----- Phase D (v1.0.5): Native blk.40 MTP & low-M speculative verify kernels -----

void kernel_mtp_eh_input_f32_f16(const float* tok_embd,
                                 const float* h_in,
                                 const float* w_enorm,
                                 const float* w_hnorm,
                                 std::uint16_t* eh_out_f16,
                                 int M, int hc, int embd, float eps) {
    if (M <= 0 || hc <= 0 || embd <= 0) return;
    auto& q = get_sycl_queue();
    constexpr std::size_t WG = 256;
    const std::size_t e = static_cast<std::size_t>(embd);
    const std::size_t hc_z = static_cast<std::size_t>(hc);
    const std::size_t hc_dim = hc_z * e;
    const std::size_t two_e = 2 * e;
    auto* out_h = reinterpret_cast<sycl::half*>(eh_out_f16);
    q.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(M) * WG, WG),
                   [=](sycl::nd_item<1> item) {
        auto grp = item.get_group();
        const std::size_t t = item.get_group(0);
        const std::size_t tid = item.get_local_id(0);
        const float* erow = tok_embd + t * e;
        const float* hrow = h_in + t * hc_dim;
        float se = 0.0f;
        for (std::size_t i = tid; i < e; i += WG) {
            const float v = erow[i];
            se += v * v;
        }
        se = sycl::reduce_over_group(grp, se, sycl::plus<float>());
        const float inv_e = sycl::rsqrt(se / static_cast<float>(e) + eps);
        float sh = 0.0f;
        for (std::size_t i = tid; i < hc_dim; i += WG) {
            const float v = hrow[i];
            sh += v * v;
        }
        sh = sycl::reduce_over_group(grp, sh, sycl::plus<float>());
        const float inv_h = sycl::rsqrt(sh / static_cast<float>(hc_dim) + eps);
        for (std::size_t i = tid; i < e; i += WG) {
            const sycl::half ev = static_cast<sycl::half>(erow[i] * inv_e * w_enorm[i]);
            for (std::size_t s = 0; s < hc_z; ++s) {
                sycl::half* dst = out_h + (t * hc_z + s) * two_e;
                dst[i] = ev;
                const std::size_t hi = s * e + i;
                dst[e + i] = static_cast<sycl::half>(hrow[hi] * inv_h * w_hnorm[hi]);
            }
        }
    });
}

void kernel_argmax_f32_batch(const float* logits, std::int32_t* out_ids_dev,
                             int M, std::size_t vocab) {
    if (M <= 0 || vocab == 0) return;
    auto& q = get_sycl_queue();
    constexpr std::size_t WG = 256;
    q.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(M) * WG, WG),
                   [=](sycl::nd_item<1> item) {
        auto grp = item.get_group();
        const std::size_t t = item.get_group(0);
        const std::size_t tid = item.get_local_id(0);
        const float* row = logits + t * vocab;
        std::uint64_t best_key = 0;
        for (std::size_t i = tid; i < vocab; i += WG) {
            const float v = row[i];
            const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(v);
            const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
            const std::uint64_t key = (static_cast<std::uint64_t>(ord) << 32) |
                                      (0xFFFFFFFFu - static_cast<std::uint32_t>(i));
            if (key > best_key) best_key = key;
        }
        const std::uint64_t gkey = sycl::reduce_over_group(grp, best_key, sycl::maximum<std::uint64_t>());
        if (tid == 0) {
            out_ids_dev[t] = static_cast<std::int32_t>(0xFFFFFFFFu - static_cast<std::uint32_t>(gkey & 0xFFFFFFFFull));
        }
    });
}

void kernel_moe_router_topk_verify_desc(const float* logits,
                                        const std::uint32_t* slot_table,
                                        const float* x_f32,
                                        const float* gate_inp,
                                        std::uint32_t* desc_out,
                                        std::uint32_t* exp_tok_mask,
                                        float* exp_tok_w,
                                        std::uint32_t* out_meta_dev,
                                        std::uint32_t* out_sel_ids,
                                        std::uint32_t* out_miss_tok,
                                        std::uint32_t* out_miss_ids,
                                        float* out_miss_w,
                                        std::uint64_t vram_arena_base,
                                        std::uint64_t spill_base,
                                        std::uint64_t layer_base_off,
                                        std::uint64_t slot_size,
                                        std::uint64_t spill_slot_size,
                                        std::uint64_t g_off, std::uint64_t g_pb,
                                        std::uint64_t u_off, std::uint64_t u_pb,
                                        std::uint64_t d_off, std::uint64_t d_pb,
                                        std::uint64_t sh_gp, std::uint64_t sh_gs,
                                        std::uint64_t sh_up, std::uint64_t sh_us,
                                        std::uint64_t sh_dp, std::uint64_t sh_ds,
                                        float lam, int prot,
                                        int M, std::uint32_t n_exp, std::uint32_t n_used, int embd,
                                        std::uint32_t* miss_flag_host,
                                        std::uint32_t* meta_host_out,
                                        std::uint64_t q3_layer_base_off,
                                        std::uint64_t q3_slot_size,
                                        std::uint64_t q3_g_off, std::uint64_t q3_g_pb,
                                        std::uint64_t q3_u_off, std::uint64_t q3_u_pb,
                                        std::uint64_t q3_d_off, std::uint64_t q3_d_pb,
                                        std::uint64_t q2_layer_base_off, std::uint64_t q2_slot_size,
                                        std::uint64_t q2_g_off, std::uint64_t q2_g_pb,
                                        std::uint64_t q2_u_off, std::uint64_t q2_u_pb,
                                        std::uint64_t q2_d_off, std::uint64_t q2_d_pb) {
    if (M <= 0 || M > 8 || n_exp == 0 || n_used == 0) return;
    auto& q = get_sycl_queue();
    constexpr std::size_t WG = 256;
    const std::uint32_t nf_cap = n_used <= 16 ? n_used : 16;
    const int M_i = M;
    const std::size_t e_z = static_cast<std::size_t>(embd);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_p(static_cast<std::size_t>(8) * WG, h);
        sycl::local_accessor<std::uint8_t, 1> sm_res(WG, h);
        sycl::local_accessor<std::uint32_t, 1> sm_sel(static_cast<std::size_t>(8) * 16, h);
        sycl::local_accessor<float, 1> sm_wts(static_cast<std::size_t>(8) * 16, h);
        sycl::local_accessor<float, 1> sm_share(8, h);
        h.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> item) {
            auto grp = item.get_group();
            const std::size_t tid = item.get_local_id(0);
            const std::uint32_t e0 = static_cast<std::uint32_t>(tid);
            const bool valid = e0 < n_exp;
            const std::uint32_t sl0 = valid ? slot_table[e0] : 0xFFFFFFFFu;
            const std::uint8_t rk = valid
                ? ((sl0 == 0xFFFFFFFFu) ? 0u : ((sl0 & 0x80000000u) ? 1u : 2u))
                : 0u;
            if (tid < WG) sm_res[tid] = rk;

            for (int t = 0; t < M_i; ++t) {
                const float* row = logits + static_cast<std::size_t>(t) * static_cast<std::size_t>(n_exp);
                const float lv = valid ? row[e0] : -1e30f;
                const float mx = sycl::reduce_over_group(grp, lv, sycl::maximum<float>());
                const float pv = valid ? sycl::exp(lv - mx) : 0.0f;
                sm_p[static_cast<std::size_t>(t) * WG + tid] = pv;
                const float total_se = sycl::reduce_over_group(grp, pv, sycl::plus<float>());
                const float total_lo = sycl::reduce_over_group(grp, valid ? pv : 1e30f, sycl::minimum<float>());
                const float total_hi = sycl::reduce_over_group(grp, valid ? pv : -1e30f, sycl::maximum<float>());

                float sg_dot = 0.0f;
                if (gate_inp && x_f32) {
                    const float* xt = x_f32 + static_cast<std::size_t>(t) * e_z;
                    for (int k = static_cast<int>(tid); k < embd; k += static_cast<int>(WG)) {
                        sg_dot += xt[k] * gate_inp[k];
                    }
                    sg_dot = sycl::reduce_over_group(grp, sg_dot, sycl::plus<float>());
                }
                if (tid == 0) {
                    sm_share[t] = (gate_inp && x_f32) ? (1.0f / (1.0f + sycl::exp(-sg_dot))) : 1.0f;
                }

                const float inv_se = total_se > 0.0f ? (1.0f / total_se) : 0.0f;
                const std::uint32_t keep = (lam > 0.0f && n_used > 1 &&
                                            static_cast<std::uint32_t>(prot) < n_used &&
                                            total_hi > total_lo)
                    ? static_cast<std::uint32_t>(prot) : n_used;
                const float bias = (lam > 0.0f && keep < n_used && total_hi > total_lo)
                    ? (lam * (total_hi - total_lo)) : 0.0f;

                bool used = false;
                for (std::uint32_t k = 0; k < nf_cap; ++k) {
                    float sc = -1e30f;
                    if (valid && !used) {
                        sc = pv;
                        if (k >= keep) {
                            sc += (rk == 2u) ? bias : ((rk == 1u) ? (0.35f * bias) : 0.0f);
                        }
                    }
                    const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(sc);
                    const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                    const std::uint64_t key = (static_cast<std::uint64_t>(ord) << 32) | (0xFFFFFFFFu - e0);
                    const std::uint64_t gkey = sycl::reduce_over_group(grp, key, sycl::maximum<std::uint64_t>());
                    const int best = static_cast<int>(0xFFFFFFFFu - static_cast<std::uint32_t>(gkey & 0xFFFFFFFFull));
                    if (tid == 0) sm_sel[t * 16 + k] = static_cast<std::uint32_t>(best);
                    if (static_cast<int>(e0) == best) used = true;
                }
                sycl::group_barrier(grp);
                if (tid == 0) {
                    float wsum = 0.0f;
                    for (std::uint32_t k = 0; k < nf_cap; ++k) {
                        wsum += sm_p[static_cast<std::size_t>(t) * WG + sm_sel[t * 16 + k]] * inv_se;
                    }
                    const float inv_w = wsum > 0.0f ? (1.0f / wsum) : 1.0f;
                    for (std::uint32_t k = 0; k < nf_cap; ++k) {
                        const std::uint32_t e = sm_sel[t * 16 + k];
                        sm_wts[t * 16 + k] = sm_p[static_cast<std::size_t>(t) * WG + e] * inv_se * inv_w;
                    }
                }
                sycl::group_barrier(grp);
            }

            if (tid == 0) {
                std::uint32_t n_gpu = 0;
                std::uint32_t n_miss = 0;
                auto put64 = [&](std::uint32_t* d, int at, std::uint64_t v) {
                    d[at] = static_cast<std::uint32_t>(v & 0xFFFFFFFFu);
                    d[at + 1] = static_cast<std::uint32_t>(v >> 32);
                };
                for (int t = 0; t < M_i; ++t) {
                    for (std::uint32_t k = 0; k < nf_cap; ++k) {
                        const std::uint32_t e = sm_sel[t * 16 + k];
                        const float w = sm_wts[t * 16 + k];
                        if (out_sel_ids) {
                            out_sel_ids[static_cast<std::size_t>(t) * static_cast<std::size_t>(n_used) + k] = e;
                        }
                        const std::uint32_t sl = slot_table[e];
                        if (sl != 0xFFFFFFFFu) {
                            // Linear dedup over unique resident experts emitted so far.
                            std::uint32_t found = n_gpu;
                            for (std::uint32_t u = 0; u < n_gpu; ++u) {
                                if (desc_out[u * 16 + 12] == e) { found = u; break; }
                            }
                            if (found == n_gpu) {
                                std::uint32_t* d = desc_out + n_gpu * 16;
                                const bool is_spill = (sl & 0x80000000u) != 0;
                                const bool is_q3 = !is_spill && ((sl & 0x40000000u) != 0);
                                const bool is_q2 = !is_q3 && ((sl & 0x20000000u) != 0);
                                if (is_q3) {
                                    const std::uint64_t sbase = vram_arena_base + q3_layer_base_off +
                                        static_cast<std::uint64_t>(sl & 0x3FFFFFFFu) * q3_slot_size;
                                    put64(d, 0, sbase + q3_g_off); put64(d, 2, sbase + q3_g_off + q3_g_pb);
                                    put64(d, 4, sbase + q3_u_off); put64(d, 6, sbase + q3_u_off + q3_u_pb);
                                    put64(d, 8, sbase + q3_d_off); put64(d, 10, sbase + q3_d_off + q3_d_pb);
                                    d[12] = e; d[13] = 0u; d[14] = 1u; d[15] = 0u;
                                } else if (is_q2) {
                                    const std::uint64_t sbase = is_spill
                                        ? (spill_base + static_cast<std::uint64_t>(sl & 0x1FFFFFFFu) * spill_slot_size)
                                        : (vram_arena_base + q2_layer_base_off +
                                           static_cast<std::uint64_t>(sl & 0x1FFFFFFFu) * q2_slot_size);
                                    put64(d, 0, sbase + q2_g_off); put64(d, 2, sbase + q2_g_off + q2_g_pb);
                                    put64(d, 4, sbase + q2_u_off); put64(d, 6, sbase + q2_u_off + q2_u_pb);
                                    put64(d, 8, sbase + q2_d_off); put64(d, 10, sbase + q2_d_off + q2_d_pb);
                                    d[12] = e; d[13] = 0u; d[14] = 2u; d[15] = 0u;
                                } else {
                                    const std::uint64_t sbase = is_spill
                                        ? (spill_base + static_cast<std::uint64_t>(sl & 0x7FFFFFFFu) * spill_slot_size)
                                        : (vram_arena_base + layer_base_off + static_cast<std::uint64_t>(sl) * slot_size);
                                    put64(d, 0, sbase + g_off); put64(d, 2, sbase + g_off + g_pb);
                                    put64(d, 4, sbase + u_off); put64(d, 6, sbase + u_off + u_pb);
                                    put64(d, 8, sbase + d_off); put64(d, 10, sbase + d_off + d_pb);
                                    d[12] = e; d[13] = 0u; d[14] = 0u; d[15] = 0u;
                                }
                                exp_tok_mask[n_gpu] = 0u;
                                for (int tt = 0; tt < 8; ++tt) exp_tok_w[n_gpu * 8 + tt] = 0.0f;
                                ++n_gpu;
                            }
                            exp_tok_mask[found] |= (1u << static_cast<std::uint32_t>(t));
                            exp_tok_w[found * 8 + t] += w;
                        } else {
                            if (out_miss_tok) out_miss_tok[n_miss] = static_cast<std::uint32_t>(t);
                            if (out_miss_ids) out_miss_ids[n_miss] = e;
                            if (out_miss_w) out_miss_w[n_miss] = w;
                            ++n_miss;
                        }
                    }
                }
                // Append shared expert at index n_gpu active for all M tokens.
                {
                    std::uint32_t* d = desc_out + n_gpu * 16;
                    put64(d, 0, sh_gp); put64(d, 2, sh_gs);
                    put64(d, 4, sh_up); put64(d, 6, sh_us);
                    put64(d, 8, sh_dp); put64(d, 10, sh_ds);
                    d[12] = 0xFFFFFFFEu; d[13] = 0u; d[14] = 0u; d[15] = 0u;
                    exp_tok_mask[n_gpu] = (1u << static_cast<std::uint32_t>(M_i)) - 1u;
                    for (int tt = 0; tt < 8; ++tt) {
                        exp_tok_w[n_gpu * 8 + tt] = (tt < M_i) ? sm_share[tt] : 0.0f;
                    }
                }
                out_meta_dev[0] = n_gpu + 1;
                out_meta_dev[1] = n_miss;
                out_meta_dev[2] = n_gpu;
                out_meta_dev[3] = static_cast<std::uint32_t>(M_i);
                if (miss_flag_host && n_miss > 0) *miss_flag_host = 1u;
                if (meta_host_out) {
                    meta_host_out[0] = n_gpu + 1;
                    meta_host_out[1] = n_miss;
                    meta_host_out[2] = n_gpu;
                    meta_host_out[3] = static_cast<std::uint32_t>(M_i);
                }
            }
        });
    });
}

namespace {
template <int MAX_M>
void launch_moe_verify_batch_hc_f16_impl(const std::uint16_t* x_f16,
                                         const std::uint32_t* desc,
                                         const std::uint32_t* exp_tok_mask,
                                         const float* exp_tok_w,
                                         const std::uint32_t* n_exp_dev,
                                         float* res_hc,
                                         const float* inject,
                                         int M, std::size_t max_exp,
                                         std::size_t embd, std::size_t ffn, int hc) {
    auto& q = get_sycl_queue();
    const auto* xh = reinterpret_cast<const sycl::half*>(x_f16);
    const std::size_t ng_e = embd / 32;
    const std::size_t ng_f = ffn / 32;
    const std::size_t M_z = static_cast<std::size_t>(M);
    const std::size_t ne_cap = max_exp;
    auto* act = static_cast<sycl::half*>(get_sycl_scratch(ne_cap * M_z * ffn * sizeof(sycl::half)));
    constexpr std::size_t SG = 16;
    constexpr std::size_t PAIRS_PER_WG = 8;

    // Phase 1: gate + up + SwiGLU for each unique expert pair (r0, r0+1); load weights ONCE per group.
    if ((ffn % 2) == 0) {
        const std::size_t half_ffn = ffn / 2;
        const std::size_t total_pairs = ne_cap * half_ffn;
        const std::size_t num_wg = ceil_div(total_pairs, PAIRS_PER_WG);
        q.parallel_for(sycl::nd_range<1>(num_wg * SG * PAIRS_PER_WG, SG * PAIRS_PER_WG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t pair = item.get_group(0) * PAIRS_PER_WG + sg.get_group_id()[0];
            const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
            if (pair >= ne * half_ffn) return;
            const std::size_t ei = pair / half_ffn;
            const std::uint32_t mask = exp_tok_mask[ei];
            if (mask == 0u) return;
            const std::size_t r0 = (pair % half_ffn) * 2;
            const std::uint32_t* d = desc + ei * 16;
            const std::uint64_t pg = static_cast<std::uint64_t>(d[0]) | (static_cast<std::uint64_t>(d[1]) << 32);
            const std::uint64_t psg = static_cast<std::uint64_t>(d[2]) | (static_cast<std::uint64_t>(d[3]) << 32);
            const std::uint64_t pu = static_cast<std::uint64_t>(d[4]) | (static_cast<std::uint64_t>(d[5]) << 32);
            const std::uint64_t psu = static_cast<std::uint64_t>(d[6]) | (static_cast<std::uint64_t>(d[7]) << 32);
            const std::uint32_t qfmt = (d[14] & 3u) != 0 ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
            const auto* gsc0 = reinterpret_cast<const sycl::half*>(psg) + r0 * ng_e;
            const auto* gsc1 = gsc0 + ng_e;
            const auto* usc0 = reinterpret_cast<const sycl::half*>(psu) + r0 * ng_e;
            const auto* usc1 = usc0 + ng_e;
            float sg0[MAX_M], sg1[MAX_M], su0[MAX_M], su1[MAX_M];
            #pragma unroll
            for (int t = 0; t < MAX_M; ++t) { sg0[t] = 0.0f; sg1[t] = 0.0f; su0[t] = 0.0f; su1[t] = 0.0f; }

            if (qfmt == 1u) {
                const auto* gpack0 = reinterpret_cast<const std::uint32_t*>(pg) + r0 * ng_e * 3;
                const auto* gpack1 = gpack0 + ng_e * 3;
                const auto* upack0 = reinterpret_cast<const std::uint32_t*>(pu) + r0 * ng_e * 3;
                const auto* upack1 = upack0 + ng_e * 3;
                for (std::size_t g = lane; g < ng_e; g += SG) {
                    const float sc_g0 = static_cast<float>(gsc0[g]);
                    const float sc_g1 = static_cast<float>(gsc1[g]);
                    const float sc_u0 = static_cast<float>(usc0[g]);
                    const float sc_u1 = static_cast<float>(usc1[g]);
                    const std::uint32_t* gp0 = gpack0 + g * 3;
                    const std::uint32_t* gp1 = gpack1 + g * 3;
                    const std::uint32_t* up0 = upack0 + g * 3;
                    const std::uint32_t* up1 = upack1 + g * 3;
                    #pragma unroll
                    for (int t = 0; t < MAX_M; ++t) {
                        if (t < M && ((mask >> static_cast<std::uint32_t>(t)) & 1u)) {
                            const sycl::half* xg = xh + static_cast<std::size_t>(t) * embd + g * 32;
                            sg0[t] += bmgq3_group32_dot_f16(gp0, sc_g0, xg);
                            sg1[t] += bmgq3_group32_dot_f16(gp1, sc_g1, xg);
                            su0[t] += bmgq3_group32_dot_f16(up0, sc_u0, xg);
                            su1[t] += bmgq3_group32_dot_f16(up1, sc_u1, xg);
                        }
                    }
                }
            } else if (qfmt == 2u) {
                const auto* gpack0 = reinterpret_cast<const std::uint32_t*>(pg) + r0 * ng_e * 2;
                const auto* gpack1 = gpack0 + ng_e * 2;
                const auto* upack0 = reinterpret_cast<const std::uint32_t*>(pu) + r0 * ng_e * 2;
                const auto* upack1 = upack0 + ng_e * 2;
                for (std::size_t g = lane; g < ng_e; g += SG) {
                    const float sc_g0 = static_cast<float>(gsc0[g]);
                    const float sc_g1 = static_cast<float>(gsc1[g]);
                    const float sc_u0 = static_cast<float>(usc0[g]);
                    const float sc_u1 = static_cast<float>(usc1[g]);
                    const std::uint32_t* gp0 = gpack0 + g * 2;
                    const std::uint32_t* gp1 = gpack1 + g * 2;
                    const std::uint32_t* up0 = upack0 + g * 2;
                    const std::uint32_t* up1 = upack1 + g * 2;
                    #pragma unroll
                    for (int t = 0; t < MAX_M; ++t) {
                        if (t < M && ((mask >> static_cast<std::uint32_t>(t)) & 1u)) {
                            const sycl::half* xg = xh + static_cast<std::size_t>(t) * embd + g * 32;
                            sg0[t] += bmgq2_group32_dot_f16(gp0, sc_g0, xg);
                            sg1[t] += bmgq2_group32_dot_f16(gp1, sc_g1, xg);
                            su0[t] += bmgq2_group32_dot_f16(up0, sc_u0, xg);
                            su1[t] += bmgq2_group32_dot_f16(up1, sc_u1, xg);
                        }
                    }
                }
            } else {
                const auto* gpack0 = reinterpret_cast<const std::uint32_t*>(pg) + r0 * ng_e * 4;
                const auto* gpack1 = gpack0 + ng_e * 4;
                const auto* upack0 = reinterpret_cast<const std::uint32_t*>(pu) + r0 * ng_e * 4;
                const auto* upack1 = upack0 + ng_e * 4;
                for (std::size_t g = lane; g < ng_e; g += SG) {
                    const float sc_g0 = static_cast<float>(gsc0[g]);
                    const float sc_g1 = static_cast<float>(gsc1[g]);
                    const float sc_u0 = static_cast<float>(usc0[g]);
                    const float sc_u1 = static_cast<float>(usc1[g]);
                    const auto pwg0 = *reinterpret_cast<const sycl::uint4*>(gpack0 + g * 4);
                    const auto pwg1 = *reinterpret_cast<const sycl::uint4*>(gpack1 + g * 4);
                    const auto pwu0 = *reinterpret_cast<const sycl::uint4*>(upack0 + g * 4);
                    const auto pwu1 = *reinterpret_cast<const sycl::uint4*>(upack1 + g * 4);
                    const std::uint32_t wg0[4] = {pwg0.x(), pwg0.y(), pwg0.z(), pwg0.w()};
                    const std::uint32_t wg1[4] = {pwg1.x(), pwg1.y(), pwg1.z(), pwg1.w()};
                    const std::uint32_t wu0[4] = {pwu0.x(), pwu0.y(), pwu0.z(), pwu0.w()};
                    const std::uint32_t wu1[4] = {pwu1.x(), pwu1.y(), pwu1.z(), pwu1.w()};
                    #pragma unroll
                    for (int t = 0; t < MAX_M; ++t) {
                        if (t < M && ((mask >> static_cast<std::uint32_t>(t)) & 1u)) {
                            const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(
                                xh + static_cast<std::size_t>(t) * embd + g * 32);
                            float dg0 = 0.0f, dg1 = 0.0f, du0 = 0.0f, du1 = 0.0f, xsum = 0.0f;
                            #pragma unroll
                            for (int ww = 0; ww < 4; ++ww) {
                                const auto x0 = xv[ww * 2];
                                const auto x1 = xv[ww * 2 + 1];
                                const float xf0 = static_cast<float>(x0[0]), xf1 = static_cast<float>(x0[1]);
                                const float xf2 = static_cast<float>(x0[2]), xf3 = static_cast<float>(x0[3]);
                                const float xf4 = static_cast<float>(x1[0]), xf5 = static_cast<float>(x1[1]);
                                const float xf6 = static_cast<float>(x1[2]), xf7 = static_cast<float>(x1[3]);
                                xsum += xf0 + xf1 + xf2 + xf3 + xf4 + xf5 + xf6 + xf7;
                                const std::uint32_t a0 = wg0[ww], a1 = wg1[ww], b0 = wu0[ww], b1 = wu1[ww];
                                dg0 += static_cast<float>((a0 >> 0) & 0xFu) * xf0 + static_cast<float>((a0 >> 4) & 0xFu) * xf1 +
                                       static_cast<float>((a0 >> 8) & 0xFu) * xf2 + static_cast<float>((a0 >> 12) & 0xFu) * xf3 +
                                       static_cast<float>((a0 >> 16) & 0xFu) * xf4 + static_cast<float>((a0 >> 20) & 0xFu) * xf5 +
                                       static_cast<float>((a0 >> 24) & 0xFu) * xf6 + static_cast<float>((a0 >> 28) & 0xFu) * xf7;
                                dg1 += static_cast<float>((a1 >> 0) & 0xFu) * xf0 + static_cast<float>((a1 >> 4) & 0xFu) * xf1 +
                                       static_cast<float>((a1 >> 8) & 0xFu) * xf2 + static_cast<float>((a1 >> 12) & 0xFu) * xf3 +
                                       static_cast<float>((a1 >> 16) & 0xFu) * xf4 + static_cast<float>((a1 >> 20) & 0xFu) * xf5 +
                                       static_cast<float>((a1 >> 24) & 0xFu) * xf6 + static_cast<float>((a1 >> 28) & 0xFu) * xf7;
                                du0 += static_cast<float>((b0 >> 0) & 0xFu) * xf0 + static_cast<float>((b0 >> 4) & 0xFu) * xf1 +
                                       static_cast<float>((b0 >> 8) & 0xFu) * xf2 + static_cast<float>((b0 >> 12) & 0xFu) * xf3 +
                                       static_cast<float>((b0 >> 16) & 0xFu) * xf4 + static_cast<float>((b0 >> 20) & 0xFu) * xf5 +
                                       static_cast<float>((b0 >> 24) & 0xFu) * xf6 + static_cast<float>((b0 >> 28) & 0xFu) * xf7;
                                du1 += static_cast<float>((b1 >> 0) & 0xFu) * xf0 + static_cast<float>((b1 >> 4) & 0xFu) * xf1 +
                                       static_cast<float>((b1 >> 8) & 0xFu) * xf2 + static_cast<float>((b1 >> 12) & 0xFu) * xf3 +
                                       static_cast<float>((b1 >> 16) & 0xFu) * xf4 + static_cast<float>((b1 >> 20) & 0xFu) * xf5 +
                                       static_cast<float>((b1 >> 24) & 0xFu) * xf6 + static_cast<float>((b1 >> 28) & 0xFu) * xf7;
                            }
                            const float z = 8.0f * xsum;
                            sg0[t] += (dg0 - z) * sc_g0;
                            sg1[t] += (dg1 - z) * sc_g1;
                            su0[t] += (du0 - z) * sc_u0;
                            su1[t] += (du1 - z) * sc_u1;
                        }
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < MAX_M; ++t) {
                if (t < M && ((mask >> static_cast<std::uint32_t>(t)) & 1u)) {
                    const float g0 = sycl::reduce_over_group(sg, sg0[t], sycl::plus<float>());
                    const float g1 = sycl::reduce_over_group(sg, sg1[t], sycl::plus<float>());
                    const float u0 = sycl::reduce_over_group(sg, su0[t], sycl::plus<float>());
                    const float u1 = sycl::reduce_over_group(sg, su1[t], sycl::plus<float>());
                    if (lane == 0) {
                        const std::size_t abase = (ei * M_z + static_cast<std::size_t>(t)) * ffn;
                        act[abase + r0] = static_cast<sycl::half>((g0 / (1.0f + sycl::exp(-g0))) * u0);
                        act[abase + r0 + 1] = static_cast<sycl::half>((g1 / (1.0f + sycl::exp(-g1))) * u1);
                    }
                }
            }
        });
    } else {
        const std::size_t total_rows = ne_cap * ffn;
        const std::size_t num_wg = ceil_div(total_rows, PAIRS_PER_WG);
        q.parallel_for(sycl::nd_range<1>(num_wg * SG * PAIRS_PER_WG, SG * PAIRS_PER_WG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t row = item.get_group(0) * PAIRS_PER_WG + sg.get_group_id()[0];
            const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
            if (row >= ne * ffn) return;
            const std::size_t ei = row / ffn;
            const std::uint32_t mask = exp_tok_mask[ei];
            if (mask == 0u) return;
            const std::size_t r = row % ffn;
            const std::uint32_t* d = desc + ei * 16;
            const std::uint64_t pg = static_cast<std::uint64_t>(d[0]) | (static_cast<std::uint64_t>(d[1]) << 32);
            const std::uint64_t psg = static_cast<std::uint64_t>(d[2]) | (static_cast<std::uint64_t>(d[3]) << 32);
            const std::uint64_t pu = static_cast<std::uint64_t>(d[4]) | (static_cast<std::uint64_t>(d[5]) << 32);
            const std::uint64_t psu = static_cast<std::uint64_t>(d[6]) | (static_cast<std::uint64_t>(d[7]) << 32);
            const std::uint32_t qfmt = (d[14] & 3u) != 0 ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
            const auto* gsc = reinterpret_cast<const sycl::half*>(psg) + r * ng_e;
            const auto* usc = reinterpret_cast<const sycl::half*>(psu) + r * ng_e;
            for (int t = 0; t < M; ++t) {
                if (!((mask >> static_cast<std::uint32_t>(t)) & 1u)) continue;
                const sycl::half* xt = xh + static_cast<std::size_t>(t) * embd;
                float gsum = 0.0f, usum = 0.0f;
                if (qfmt == 1u) {
                    gsum = bmgq3_row_dot_dev(reinterpret_cast<const std::uint32_t*>(pg) + r * ng_e * 3, gsc, xt, embd, lane, SG);
                    usum = bmgq3_row_dot_dev(reinterpret_cast<const std::uint32_t*>(pu) + r * ng_e * 3, usc, xt, embd, lane, SG);
                } else if (qfmt == 2u) {
                    gsum = bmgq2_row_dot_dev(reinterpret_cast<const std::uint32_t*>(pg) + r * ng_e * 2, gsc, xt, embd, lane, SG);
                    usum = bmgq2_row_dot_dev(reinterpret_cast<const std::uint32_t*>(pu) + r * ng_e * 2, usc, xt, embd, lane, SG);
                } else {
                    gsum = bmgq4_row_dot_dev(reinterpret_cast<const std::uint32_t*>(pg) + r * ng_e * 4, gsc, xt, embd, lane, SG);
                    usum = bmgq4_row_dot_dev(reinterpret_cast<const std::uint32_t*>(pu) + r * ng_e * 4, usc, xt, embd, lane, SG);
                }
                gsum = sycl::reduce_over_group(sg, gsum, sycl::plus<float>());
                usum = sycl::reduce_over_group(sg, usum, sycl::plus<float>());
                if (lane == 0) {
                    act[(ei * M_z + static_cast<std::size_t>(t)) * ffn + r] =
                        static_cast<sycl::half>((gsum / (1.0f + sycl::exp(-gsum))) * usum);
                }
            }
        });
    }

    // Phase 2: down projection across unique experts; load each down weight ONCE per group across all active tokens.
    if ((embd % 2) == 0) {
        const std::size_t half_embd = embd / 2;
        const std::size_t num_wg = ceil_div(half_embd, PAIRS_PER_WG);
        q.parallel_for(sycl::nd_range<1>(num_wg * SG * PAIRS_PER_WG, SG * PAIRS_PER_WG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t r0 = (item.get_group(0) * PAIRS_PER_WG + sg.get_group_id()[0]) * 2;
            if (r0 >= embd) return;
            const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
            float acc0[MAX_M], acc1[MAX_M];
            #pragma unroll
            for (int t = 0; t < MAX_M; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

            for (std::size_t ei = 0; ei < ne; ++ei) {
                const std::uint32_t mask = exp_tok_mask[ei];
                if (mask == 0u) continue;
                const std::uint32_t* d = desc + ei * 16;
                const std::uint64_t pd = static_cast<std::uint64_t>(d[8]) | (static_cast<std::uint64_t>(d[9]) << 32);
                const std::uint64_t psd = static_cast<std::uint64_t>(d[10]) | (static_cast<std::uint64_t>(d[11]) << 32);
                const std::uint32_t qfmt = (d[14] & 3u) != 0 ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                const auto* ds0 = reinterpret_cast<const sycl::half*>(psd) + r0 * ng_f;
                const auto* ds1 = ds0 + ng_f;
                float p0[MAX_M], p1[MAX_M];
                #pragma unroll
                for (int t = 0; t < MAX_M; ++t) { p0[t] = 0.0f; p1[t] = 0.0f; }

                if (qfmt == 1u) {
                    const auto* dp0 = reinterpret_cast<const std::uint32_t*>(pd) + r0 * ng_f * 3;
                    const auto* dp1 = dp0 + ng_f * 3;
                    for (std::size_t g = lane; g < ng_f; g += SG) {
                        const float sc0 = static_cast<float>(ds0[g]);
                        const float sc1 = static_cast<float>(ds1[g]);
                        const std::uint32_t* gp0 = dp0 + g * 3;
                        const std::uint32_t* gp1 = dp1 + g * 3;
                        #pragma unroll
                        for (int t = 0; t < MAX_M; ++t) {
                            if (t < M && ((mask >> static_cast<std::uint32_t>(t)) & 1u)) {
                                const sycl::half* ag = act + (ei * M_z + static_cast<std::size_t>(t)) * ffn + g * 32;
                                p0[t] += bmgq3_group32_dot_f16(gp0, sc0, ag);
                                p1[t] += bmgq3_group32_dot_f16(gp1, sc1, ag);
                            }
                        }
                    }
                } else if (qfmt == 2u) {
                    const auto* dp0 = reinterpret_cast<const std::uint32_t*>(pd) + r0 * ng_f * 2;
                    const auto* dp1 = dp0 + ng_f * 2;
                    for (std::size_t g = lane; g < ng_f; g += SG) {
                        const float sc0 = static_cast<float>(ds0[g]);
                        const float sc1 = static_cast<float>(ds1[g]);
                        const std::uint32_t* gp0 = dp0 + g * 2;
                        const std::uint32_t* gp1 = dp1 + g * 2;
                        #pragma unroll
                        for (int t = 0; t < MAX_M; ++t) {
                            if (t < M && ((mask >> static_cast<std::uint32_t>(t)) & 1u)) {
                                const sycl::half* ag = act + (ei * M_z + static_cast<std::size_t>(t)) * ffn + g * 32;
                                p0[t] += bmgq2_group32_dot_f16(gp0, sc0, ag);
                                p1[t] += bmgq2_group32_dot_f16(gp1, sc1, ag);
                            }
                        }
                    }
                } else {
                    const auto* dp0 = reinterpret_cast<const std::uint32_t*>(pd) + r0 * ng_f * 4;
                    const auto* dp1 = dp0 + ng_f * 4;
                    for (std::size_t g = lane; g < ng_f; g += SG) {
                        const float sc0 = static_cast<float>(ds0[g]);
                        const float sc1 = static_cast<float>(ds1[g]);
                        const auto pw0 = *reinterpret_cast<const sycl::uint4*>(dp0 + g * 4);
                        const auto pw1 = *reinterpret_cast<const sycl::uint4*>(dp1 + g * 4);
                        const std::uint32_t w0[4] = {pw0.x(), pw0.y(), pw0.z(), pw0.w()};
                        const std::uint32_t w1[4] = {pw1.x(), pw1.y(), pw1.z(), pw1.w()};
                        #pragma unroll
                        for (int t = 0; t < MAX_M; ++t) {
                            if (t < M && ((mask >> static_cast<std::uint32_t>(t)) & 1u)) {
                                const auto* av = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(
                                    act + (ei * M_z + static_cast<std::size_t>(t)) * ffn + g * 32);
                                float d0 = 0.0f, d1 = 0.0f, xsum = 0.0f;
                                #pragma unroll
                                for (int ww = 0; ww < 4; ++ww) {
                                    const auto av0 = av[ww * 2];
                                    const auto av1 = av[ww * 2 + 1];
                                    const float a0 = static_cast<float>(av0[0]), a1 = static_cast<float>(av0[1]);
                                    const float a2 = static_cast<float>(av0[2]), a3 = static_cast<float>(av0[3]);
                                    const float a4 = static_cast<float>(av1[0]), a5 = static_cast<float>(av1[1]);
                                    const float a6 = static_cast<float>(av1[2]), a7 = static_cast<float>(av1[3]);
                                    xsum += a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
                                    const std::uint32_t q0 = w0[ww], q1 = w1[ww];
                                    d0 += static_cast<float>((q0 >> 0) & 0xFu) * a0 + static_cast<float>((q0 >> 4) & 0xFu) * a1 +
                                          static_cast<float>((q0 >> 8) & 0xFu) * a2 + static_cast<float>((q0 >> 12) & 0xFu) * a3 +
                                          static_cast<float>((q0 >> 16) & 0xFu) * a4 + static_cast<float>((q0 >> 20) & 0xFu) * a5 +
                                          static_cast<float>((q0 >> 24) & 0xFu) * a6 + static_cast<float>((q0 >> 28) & 0xFu) * a7;
                                    d1 += static_cast<float>((q1 >> 0) & 0xFu) * a0 + static_cast<float>((q1 >> 4) & 0xFu) * a1 +
                                          static_cast<float>((q1 >> 8) & 0xFu) * a2 + static_cast<float>((q1 >> 12) & 0xFu) * a3 +
                                          static_cast<float>((q1 >> 16) & 0xFu) * a4 + static_cast<float>((q1 >> 20) & 0xFu) * a5 +
                                          static_cast<float>((q1 >> 24) & 0xFu) * a6 + static_cast<float>((q1 >> 28) & 0xFu) * a7;
                                }
                                const float z = 8.0f * xsum;
                                p0[t] += (d0 - z) * sc0;
                                p1[t] += (d1 - z) * sc1;
                            }
                        }
                    }
                }
                #pragma unroll
                for (int t = 0; t < MAX_M; ++t) {
                    if (t < M && ((mask >> static_cast<std::uint32_t>(t)) & 1u)) {
                        const float wt = exp_tok_w[ei * 8 + t];
                        acc0[t] += wt * p0[t];
                        acc1[t] += wt * p1[t];
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < MAX_M; ++t) {
                if (t < M) {
                    const float v0 = sycl::reduce_over_group(sg, acc0[t], sycl::plus<float>());
                    const float v1 = sycl::reduce_over_group(sg, acc1[t], sycl::plus<float>());
                    if (lane == 0) {
                        for (int s = 0; s < hc; ++s) {
                            const float inj = inject[t * hc + s];
                            const std::size_t off = (static_cast<std::size_t>(t) * static_cast<std::size_t>(hc) +
                                                     static_cast<std::size_t>(s)) * embd + r0;
                            res_hc[off] += v0 * inj;
                            res_hc[off + 1] += v1 * inj;
                        }
                    }
                }
            }
        });
    } else {
        const std::size_t num_wg = ceil_div(embd, PAIRS_PER_WG);
        q.parallel_for(sycl::nd_range<1>(num_wg * SG * PAIRS_PER_WG, SG * PAIRS_PER_WG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t r = item.get_group(0) * PAIRS_PER_WG + sg.get_group_id()[0];
            if (r >= embd) return;
            const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
            for (int t = 0; t < M; ++t) {
                float acc = 0.0f;
                for (std::size_t ei = 0; ei < ne; ++ei) {
                    if (!((exp_tok_mask[ei] >> static_cast<std::uint32_t>(t)) & 1u)) continue;
                    const std::uint32_t* d = desc + ei * 16;
                    const std::uint64_t pd = static_cast<std::uint64_t>(d[8]) | (static_cast<std::uint64_t>(d[9]) << 32);
                    const std::uint64_t psd = static_cast<std::uint64_t>(d[10]) | (static_cast<std::uint64_t>(d[11]) << 32);
                    const std::uint32_t qfmt = (d[14] & 3u) != 0 ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                    const auto* dsc = reinterpret_cast<const sycl::half*>(psd) + r * ng_f;
                    const sycl::half* ae = act + (ei * M_z + static_cast<std::size_t>(t)) * ffn;
                    float p = 0.0f;
                    if (qfmt == 1u) {
                        p = bmgq3_row_dot_dev(reinterpret_cast<const std::uint32_t*>(pd) + r * ng_f * 3, dsc, ae, ffn, lane, SG);
                    } else if (qfmt == 2u) {
                        p = bmgq2_row_dot_dev(reinterpret_cast<const std::uint32_t*>(pd) + r * ng_f * 2, dsc, ae, ffn, lane, SG);
                    } else {
                        p = bmgq4_row_dot_dev(reinterpret_cast<const std::uint32_t*>(pd) + r * ng_f * 4, dsc, ae, ffn, lane, SG);
                    }
                    acc += exp_tok_w[ei * 8 + t] * p;
                }
                acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lane == 0) {
                    for (int s = 0; s < hc; ++s) {
                        const std::size_t off = (static_cast<std::size_t>(t) * static_cast<std::size_t>(hc) +
                                                 static_cast<std::size_t>(s)) * embd + r;
                        res_hc[off] += acc * inject[t * hc + s];
                    }
                }
            }
        });
    }
}
} // namespace

void kernel_logit_bitmask_f32(float* logits, const std::uint32_t* bitmask_words,
                              std::size_t bitmask_words_n, std::size_t vocab, std::int32_t veto_id) {
    if (!logits || vocab == 0) return;
    auto& q = get_sycl_queue();
    const std::size_t n = ceil_div(vocab, 128u);
    q.parallel_for(sycl::range<1>(n * 128u), [=](sycl::id<1> idx) {
        const std::size_t tok = idx[0];
        if (tok >= vocab) return;
        if (static_cast<std::int32_t>(tok) == veto_id) {
            logits[tok] = -std::numeric_limits<float>::infinity();
            return;
        }
        if (bitmask_words) {
            const std::size_t w = tok >> 5;
            if (w < bitmask_words_n) {
                if ((bitmask_words[w] & (1u << (tok & 31u))) == 0u) {
                    logits[tok] = -std::numeric_limits<float>::infinity();
                }
            }
        }
    });
}

void kernel_sample_top64_f32(const float* logits, const std::uint32_t* bitmask_words,
                             std::size_t bitmask_words_n, float* out_val64,
                             std::int32_t* out_idx64, std::size_t vocab) {
    if (!logits || !out_val64 || !out_idx64 || vocab == 0) return;
    auto& q = get_sycl_queue();
    constexpr std::size_t WG = 128;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_v(WG * 2, h);
        sycl::local_accessor<std::int32_t, 1> sm_i(WG * 2, h);
        sycl::local_accessor<std::uint64_t, 1> sm_key(1, h);
        sycl::local_accessor<float, 1> sm_v_best(1, h);
        h.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t tid = item.get_local_id(0);
            const std::size_t lane = tid & 15u;
            auto sg = item.get_sub_group();
            float v0 = -std::numeric_limits<float>::infinity();
            float v1 = -std::numeric_limits<float>::infinity();
            std::int32_t i0 = -1, i1 = -1;
            for (std::size_t t = tid; t < vocab; t += WG) {
                bool ok = true;
                if (bitmask_words) {
                    const std::size_t w = t >> 5;
                    if (w < bitmask_words_n) {
                        if ((bitmask_words[w] & (1u << (t & 31u))) == 0u) ok = false;
                    }
                }
                if (!ok) continue;
                const float v = logits[t];
                const std::int32_t ti = static_cast<std::int32_t>(t);
                if (v > v0 || (v == v0 && (i0 < 0 || ti < i0))) {
                    v1 = v0; i1 = i0;
                    v0 = v; i0 = ti;
                } else if (v > v1 || (v == v1 && (i1 < 0 || ti < i1))) {
                    v1 = v; i1 = ti;
                }
            }
            sm_v[tid * 2] = v0; sm_i[tid * 2] = i0;
            sm_v[tid * 2 + 1] = v1; sm_i[tid * 2 + 1] = i1;
            sycl::group_barrier(item.get_group());

            for (int k = 0; k < 64; ++k) {
                if (tid == 0) {
                    sm_key[0] = 0ull;
                    sm_v_best[0] = -std::numeric_limits<float>::infinity();
                }
                sycl::group_barrier(item.get_group());
                std::uint64_t local_key = 0ull;
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const std::size_t ci = tid * 2 + c;
                    const std::int32_t id = sm_i[ci];
                    if (id >= 0 && static_cast<std::size_t>(id) < vocab) {
                        const float v = sm_v[ci];
                        const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(v);
                        const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                        const std::uint64_t key = (static_cast<std::uint64_t>(ord) << 32) |
                                                  (0xFFFFFFFFu - static_cast<std::uint32_t>(id));
                        if (key > local_key) { local_key = key; }
                    }
                }
                // Reduce local_key within subgroup
                for (std::uint32_t off = 8; off > 0; off >>= 1) {
                    const std::uint64_t ov = sycl::shift_group_left(sg, local_key, off);
                    if (ov > local_key) local_key = ov;
                }
                if (lane == 0 && local_key != 0ull) {
                    sycl::atomic_ref<std::uint64_t, sycl::memory_order::relaxed,
                                     sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(sm_key[0])
                        .fetch_max(local_key);
                }
                sycl::group_barrier(item.get_group());
                const std::uint64_t best = sm_key[0];
                const std::int32_t best_id = static_cast<std::int32_t>(0xFFFFFFFFu - static_cast<std::uint32_t>(best & 0xFFFFFFFFull));
                // Clear the winning entry from sm_v/sm_i by thread owning it.
                if (tid < WG) {
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        if (sm_i[tid * 2 + c] == best_id) {
                            sm_i[tid * 2 + c] = -1;
                            sm_v[tid * 2 + c] = -std::numeric_limits<float>::infinity();
                        }
                    }
                }
                // Reconstruct value from top-32 bits of key (ord order)
                if (tid == 0) {
                    const std::uint32_t ord = static_cast<std::uint32_t>(best >> 32);
                    const std::uint32_t bits = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
                    out_idx64[k] = best_id;
                    out_val64[k] = (best != 0ull) ? sycl::bit_cast<float>(bits)
                                                  : -std::numeric_limits<float>::infinity();
                }
                sycl::group_barrier(item.get_group());
            }
        });
    });
}

namespace {

// Unpack 32 packed BMG-Q4/Q3/Q2 weights for one row & group-32 into 16 half2 registers ONCE per group.
// Note FP16 precision: Q2 shifts q<<1 into {0,2,4,6}, adds exact -1027.0h, multiplies by 0.5h*sc
// (avoids the -1025.5h rounding error at exponent 2^10 where FP16 ULP is 1.0).
// Q4 lane layout: w[ww*4 + k] = (elem ww*8 + k, elem ww*8 + k + 4).
inline void bmgq4_unpack32_h2(const std::uint32_t* gp, sycl::half sc_h, sycl::half2 w[16]) {
    const sycl::half2 h_bias(static_cast<sycl::half>(-1032.0f), static_cast<sycl::half>(-1032.0f));
    const sycl::half2 h_sc2(sc_h, sc_h);
    const auto pw = *reinterpret_cast<const sycl::vec<std::uint32_t, 4>*>(gp);
    const std::uint32_t p[4] = {pw.x(), pw.y(), pw.z(), pw.w()};
    #pragma unroll
    for (int ww = 0; ww < 4; ++ww) {
        const std::uint32_t a = p[ww];
        w[ww * 4 + 0] = (sycl::bit_cast<sycl::half2>((a & 0x000F000Fu) | 0x64006400u) + h_bias) * h_sc2;
        w[ww * 4 + 1] = (sycl::bit_cast<sycl::half2>(((a >> 4) & 0x000F000Fu) | 0x64006400u) + h_bias) * h_sc2;
        w[ww * 4 + 2] = (sycl::bit_cast<sycl::half2>(((a >> 8) & 0x000F000Fu) | 0x64006400u) + h_bias) * h_sc2;
        w[ww * 4 + 3] = (sycl::bit_cast<sycl::half2>(((a >> 12) & 0x000F000Fu) | 0x64006400u) + h_bias) * h_sc2;
    }
}

// Q3 lane layout: w[i] = (elem 2*i, elem 2*i + 1) (matches contiguous half2 load of x).
inline void bmgq3_unpack32_h2(const std::uint32_t* gp, sycl::half sc_h, sycl::half2 w[16]) {
    const sycl::half2 h_bias(static_cast<sycl::half>(-1028.0f), static_cast<sycl::half>(-1028.0f));
    const sycl::half2 h_sc2(sc_h, sc_h);
    const std::uint32_t a0 = gp[0], a1 = gp[1], a2 = gp[2];
    auto u2 = [&](std::uint32_t q0, std::uint32_t q1) -> sycl::half2 {
        return (sycl::bit_cast<sycl::half2>((q0 | (q1 << 16)) | 0x64006400u) + h_bias) * h_sc2;
    };
    w[0]  = u2((a0 >> 0) & 7u,  (a0 >> 3) & 7u);
    w[1]  = u2((a0 >> 6) & 7u,  (a0 >> 9) & 7u);
    w[2]  = u2((a0 >> 12) & 7u, (a0 >> 15) & 7u);
    w[3]  = u2((a0 >> 18) & 7u, (a0 >> 21) & 7u);
    w[4]  = u2((a0 >> 24) & 7u, (a0 >> 27) & 7u);
    w[5]  = u2((a1 >> 0) & 7u,  (a1 >> 3) & 7u);
    w[6]  = u2((a1 >> 6) & 7u,  (a1 >> 9) & 7u);
    w[7]  = u2((a1 >> 12) & 7u, (a1 >> 15) & 7u);
    w[8]  = u2((a1 >> 18) & 7u, (a1 >> 21) & 7u);
    w[9]  = u2((a1 >> 24) & 7u, (a1 >> 27) & 7u);
    w[10] = u2((a2 >> 0) & 7u,  (a2 >> 3) & 7u);
    w[11] = u2((a2 >> 6) & 7u,  (a2 >> 9) & 7u);
    w[12] = u2((a2 >> 12) & 7u, (a2 >> 15) & 7u);
    w[13] = u2((a2 >> 18) & 7u, (a2 >> 21) & 7u);
    w[14] = u2((a2 >> 24) & 7u, (a2 >> 27) & 7u);
    w[15] = u2(((a0 >> 30) & 3u) | (((a1 >> 30) & 1u) << 2),
               ((a1 >> 31) & 1u) | (((a2 >> 30) & 3u) << 1));
}

// Q2 lane layout: w[s] = (elem s, elem s+8), w[8+s] = (elem 16+s, elem 24+s).
inline void bmgq2_unpack32_h2(const std::uint32_t* gp, sycl::half sc_h, sycl::half2 w[16]) {
    const sycl::half2 h_bias(static_cast<sycl::half>(-1027.0f), static_cast<sycl::half>(-1027.0f));
    const sycl::half h_half_sc = static_cast<sycl::half>(static_cast<float>(sc_h) * 0.5f);
    const sycl::half2 h_sc2(h_half_sc, h_half_sc);
    const std::uint32_t a0 = gp[0], a1 = gp[1];
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const std::uint32_t p0 = (((a0 >> (s * 2)) & 0x00030003u) << 1) | 0x64006400u;
        const std::uint32_t p1 = (((a1 >> (s * 2)) & 0x00030003u) << 1) | 0x64006400u;
        w[s]     = (sycl::bit_cast<sycl::half2>(p0) + h_bias) * h_sc2;
        w[s + 8] = (sycl::bit_cast<sycl::half2>(p1) + h_bias) * h_sc2;
    }
}

inline float dot32_q4_h2(const sycl::half2 w[16], const sycl::half* xg) {
    const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(xg);
    sycl::half2 acc(sycl::half(0.0f), sycl::half(0.0f));
    #pragma unroll
    for (int ww = 0; ww < 4; ++ww) {
        const auto x0 = xv[ww * 2];
        const auto x1 = xv[ww * 2 + 1];
        acc = sycl::fma(w[ww * 4 + 0], sycl::half2(x0[0], x1[0]), acc);
        acc = sycl::fma(w[ww * 4 + 1], sycl::half2(x0[1], x1[1]), acc);
        acc = sycl::fma(w[ww * 4 + 2], sycl::half2(x0[2], x1[2]), acc);
        acc = sycl::fma(w[ww * 4 + 3], sycl::half2(x0[3], x1[3]), acc);
    }
    return static_cast<float>(acc[0]) + static_cast<float>(acc[1]);
}

inline float dot32_q3_h2(const sycl::half2 w[16], const sycl::half* xg) {
    const auto* xv2 = reinterpret_cast<const sycl::half2*>(xg);
    sycl::half2 acc(sycl::half(0.0f), sycl::half(0.0f));
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc = sycl::fma(w[i], xv2[i], acc);
    }
    return static_cast<float>(acc[0]) + static_cast<float>(acc[1]);
}

inline float dot32_q2_h2(const sycl::half2 w[16], const sycl::half* xg) {
    const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(xg);
    const auto v0 = xv[0], v1 = xv[1], v2 = xv[2], v3 = xv[3];
    const auto v4 = xv[4], v5 = xv[5], v6 = xv[6], v7 = xv[7];
    sycl::half2 acc(sycl::half(0.0f), sycl::half(0.0f));
    acc = sycl::fma(w[0],  sycl::half2(v0[0], v2[0]), acc);
    acc = sycl::fma(w[1],  sycl::half2(v0[1], v2[1]), acc);
    acc = sycl::fma(w[2],  sycl::half2(v0[2], v2[2]), acc);
    acc = sycl::fma(w[3],  sycl::half2(v0[3], v2[3]), acc);
    acc = sycl::fma(w[4],  sycl::half2(v1[0], v3[0]), acc);
    acc = sycl::fma(w[5],  sycl::half2(v1[1], v3[1]), acc);
    acc = sycl::fma(w[6],  sycl::half2(v1[2], v3[2]), acc);
    acc = sycl::fma(w[7],  sycl::half2(v1[3], v3[3]), acc);
    acc = sycl::fma(w[8],  sycl::half2(v4[0], v6[0]), acc);
    acc = sycl::fma(w[9],  sycl::half2(v4[1], v6[1]), acc);
    acc = sycl::fma(w[10], sycl::half2(v4[2], v6[2]), acc);
    acc = sycl::fma(w[11], sycl::half2(v4[3], v6[3]), acc);
    acc = sycl::fma(w[12], sycl::half2(v5[0], v7[0]), acc);
    acc = sycl::fma(w[13], sycl::half2(v5[1], v7[1]), acc);
    acc = sycl::fma(w[14], sycl::half2(v5[2], v7[2]), acc);
    acc = sycl::fma(w[15], sycl::half2(v5[3], v7[3]), acc);
    return static_cast<float>(acc[0]) + static_cast<float>(acc[1]);
}

void launch_moe_verify_batch_fast_hc_f16(const std::uint16_t* x_f16,
                                         const std::uint32_t* desc,
                                         const std::uint32_t* exp_tok_mask,
                                         const float* exp_tok_w,
                                         const std::uint32_t* n_exp_dev,
                                         float* res_hc,
                                         const float* inject,
                                         int M, std::size_t max_exp,
                                         std::size_t embd, std::size_t ffn, int hc) {
    auto& q = get_sycl_queue();
    const auto* xh = reinterpret_cast<const sycl::half*>(x_f16);
    const std::size_t ng_e = embd / 32;
    const std::size_t ng_f = ffn / 32;
    const std::size_t M_z = static_cast<std::size_t>(M);
    const std::size_t ne_cap = max_exp;
    auto* act = static_cast<sycl::half*>(get_sycl_scratch(ne_cap * M_z * ffn * sizeof(sycl::half)));
    constexpr std::size_t SG = 16;
    constexpr std::size_t ROWS_PER_WG = 8;

    // Phase 1: coalesced 1-row/SG gate + up + SwiGLU; unpack weights ONCE per (row, g), loop only active tokens via ctz.
    {
        const std::size_t total_rows = ne_cap * ffn;
        const std::size_t num_wg = ceil_div(total_rows, ROWS_PER_WG);
        q.parallel_for(sycl::nd_range<1>(num_wg * SG * ROWS_PER_WG, SG * ROWS_PER_WG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t row_id = item.get_group(0) * ROWS_PER_WG + sg.get_group_id()[0];
            const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
            if (row_id >= ne * ffn) return;
            const std::size_t ei = row_id / ffn;
            const std::uint32_t m_bits = (M >= 32) ? 0xFFFFFFFFu : ((1u << M) - 1u);
            const std::uint32_t mask = exp_tok_mask[ei] & m_bits;
            if (mask == 0u) return;
            const std::size_t r = row_id % ffn;
            const std::uint32_t* d = desc + ei * 16;
            const std::uint64_t pg = static_cast<std::uint64_t>(d[0]) | (static_cast<std::uint64_t>(d[1]) << 32);
            const std::uint64_t psg = static_cast<std::uint64_t>(d[2]) | (static_cast<std::uint64_t>(d[3]) << 32);
            const std::uint64_t pu = static_cast<std::uint64_t>(d[4]) | (static_cast<std::uint64_t>(d[5]) << 32);
            const std::uint64_t psu = static_cast<std::uint64_t>(d[6]) | (static_cast<std::uint64_t>(d[7]) << 32);
            const std::uint32_t qfmt = (d[14] & 3u) != 0 ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
            const auto* gsc = reinterpret_cast<const sycl::half*>(psg) + r * ng_e;
            const auto* usc = reinterpret_cast<const sycl::half*>(psu) + r * ng_e;

            float sg_acc[8] = {};
            float su_acc[8] = {};
            sycl::half2 wg[16];
            sycl::half2 wu[16];
            if (qfmt == 2u) {
                const auto* gpack = reinterpret_cast<const std::uint32_t*>(pg) + r * ng_e * 2;
                const auto* upack = reinterpret_cast<const std::uint32_t*>(pu) + r * ng_e * 2;
                for (std::size_t g = lane; g < ng_e; g += SG) {
                    bmgq2_unpack32_h2(gpack + g * 2, gsc[g], wg);
                    bmgq2_unpack32_h2(upack + g * 2, usc[g], wu);
                    std::uint32_t rem = mask;
                    while (rem) {
                        const int t = sycl::ctz(rem);
                        rem &= rem - 1u;
                        const sycl::half* xg = xh + static_cast<std::size_t>(t) * embd + g * 32;
                        sg_acc[t] += dot32_q2_h2(wg, xg);
                        su_acc[t] += dot32_q2_h2(wu, xg);
                    }
                }
            } else if (qfmt == 1u) {
                const auto* gpack = reinterpret_cast<const std::uint32_t*>(pg) + r * ng_e * 3;
                const auto* upack = reinterpret_cast<const std::uint32_t*>(pu) + r * ng_e * 3;
                for (std::size_t g = lane; g < ng_e; g += SG) {
                    bmgq3_unpack32_h2(gpack + g * 3, gsc[g], wg);
                    bmgq3_unpack32_h2(upack + g * 3, usc[g], wu);
                    std::uint32_t rem = mask;
                    while (rem) {
                        const int t = sycl::ctz(rem);
                        rem &= rem - 1u;
                        const sycl::half* xg = xh + static_cast<std::size_t>(t) * embd + g * 32;
                        sg_acc[t] += dot32_q3_h2(wg, xg);
                        su_acc[t] += dot32_q3_h2(wu, xg);
                    }
                }
            } else {
                const auto* gpack = reinterpret_cast<const std::uint32_t*>(pg) + r * ng_e * 4;
                const auto* upack = reinterpret_cast<const std::uint32_t*>(pu) + r * ng_e * 4;
                for (std::size_t g = lane; g < ng_e; g += SG) {
                    bmgq4_unpack32_h2(gpack + g * 4, gsc[g], wg);
                    bmgq4_unpack32_h2(upack + g * 4, usc[g], wu);
                    std::uint32_t rem = mask;
                    while (rem) {
                        const int t = sycl::ctz(rem);
                        rem &= rem - 1u;
                        const sycl::half* xg = xh + static_cast<std::size_t>(t) * embd + g * 32;
                        sg_acc[t] += dot32_q4_h2(wg, xg);
                        su_acc[t] += dot32_q4_h2(wu, xg);
                    }
                }
            }
            std::uint32_t rem = mask;
            while (rem) {
                const int t = sycl::ctz(rem);
                rem &= rem - 1u;
                const float gsum = sycl::reduce_over_group(sg, sg_acc[t], sycl::plus<float>());
                const float usum = sycl::reduce_over_group(sg, su_acc[t], sycl::plus<float>());
                if (lane == 0) {
                    act[(ei * M_z + static_cast<std::size_t>(t)) * ffn + r] =
                        static_cast<sycl::half>((gsum / (1.0f + sycl::exp(-gsum))) * usum);
                }
            }
        });
    }

    // Phase 2: coalesced 1-row/SG down projection across active experts, looping only active tokens via ctz.
    {
        const std::size_t num_wg = ceil_div(embd, ROWS_PER_WG);
        q.parallel_for(sycl::nd_range<1>(num_wg * SG * ROWS_PER_WG, SG * ROWS_PER_WG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t r = item.get_group(0) * ROWS_PER_WG + sg.get_group_id()[0];
            if (r >= embd) return;
            const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
            const std::uint32_t m_bits = (M >= 32) ? 0xFFFFFFFFu : ((1u << M) - 1u);
            float acc[8] = {};
            sycl::half2 wd[16];
            for (std::size_t ei = 0; ei < ne; ++ei) {
                const std::uint32_t mask = exp_tok_mask[ei] & m_bits;
                if (mask == 0u) continue;
                const std::uint32_t* d = desc + ei * 16;
                const std::uint64_t pd = static_cast<std::uint64_t>(d[8]) | (static_cast<std::uint64_t>(d[9]) << 32);
                const std::uint64_t psd = static_cast<std::uint64_t>(d[10]) | (static_cast<std::uint64_t>(d[11]) << 32);
                const std::uint32_t qfmt = (d[14] & 3u) != 0 ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                const auto* dsc = reinterpret_cast<const sycl::half*>(psd) + r * ng_f;
                float p[8] = {};
                if (qfmt == 2u) {
                    const auto* dp = reinterpret_cast<const std::uint32_t*>(pd) + r * ng_f * 2;
                    for (std::size_t g = lane; g < ng_f; g += SG) {
                        bmgq2_unpack32_h2(dp + g * 2, dsc[g], wd);
                        std::uint32_t rem = mask;
                        while (rem) {
                            const int t = sycl::ctz(rem);
                            rem &= rem - 1u;
                            p[t] += dot32_q2_h2(wd, act + (ei * M_z + static_cast<std::size_t>(t)) * ffn + g * 32);
                        }
                    }
                } else if (qfmt == 1u) {
                    const auto* dp = reinterpret_cast<const std::uint32_t*>(pd) + r * ng_f * 3;
                    for (std::size_t g = lane; g < ng_f; g += SG) {
                        bmgq3_unpack32_h2(dp + g * 3, dsc[g], wd);
                        std::uint32_t rem = mask;
                        while (rem) {
                            const int t = sycl::ctz(rem);
                            rem &= rem - 1u;
                            p[t] += dot32_q3_h2(wd, act + (ei * M_z + static_cast<std::size_t>(t)) * ffn + g * 32);
                        }
                    }
                } else {
                    const auto* dp = reinterpret_cast<const std::uint32_t*>(pd) + r * ng_f * 4;
                    for (std::size_t g = lane; g < ng_f; g += SG) {
                        bmgq4_unpack32_h2(dp + g * 4, dsc[g], wd);
                        std::uint32_t rem = mask;
                        while (rem) {
                            const int t = sycl::ctz(rem);
                            rem &= rem - 1u;
                            p[t] += dot32_q4_h2(wd, act + (ei * M_z + static_cast<std::size_t>(t)) * ffn + g * 32);
                        }
                    }
                }
                std::uint32_t rem = mask;
                while (rem) {
                    const int t = sycl::ctz(rem);
                    rem &= rem - 1u;
                    acc[t] += exp_tok_w[ei * 8 + t] * p[t];
                }
            }
            for (int t = 0; t < M; ++t) {
                const float v = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
                if (lane == 0) {
                    for (int s = 0; s < hc; ++s) {
                        const std::size_t off = (static_cast<std::size_t>(t) * static_cast<std::size_t>(hc) +
                                                 static_cast<std::size_t>(s)) * embd + r;
                        res_hc[off] += v * inject[t * hc + s];
                    }
                }
            }
        });
    }
}

} // namespace

void kernel_moe_verify_batch_hc_f16(const std::uint16_t* x_f16,
                                    const std::uint32_t* desc,
                                    const std::uint32_t* exp_tok_mask,
                                    const float* exp_tok_w,
                                    const std::uint32_t* n_exp_dev,
                                    float* res_hc,
                                    const float* inject,
                                    int M, std::size_t max_exp,
                                    std::size_t embd, std::size_t ffn, int hc) {
    if (M <= 0 || M > 8 || max_exp == 0 || embd == 0 || ffn == 0 || hc <= 0) return;
    static const bool use_fast = []() {
        const char* e = bm_getenv_cstr("BATTLEMAGE_MOE_VERIFY_FAST");
        return (e && e[0] == '1');
    }();
    if (use_fast && M >= 2 && (embd % 32) == 0 && (ffn % 32) == 0) {
        launch_moe_verify_batch_fast_hc_f16(x_f16, desc, exp_tok_mask, exp_tok_w, n_exp_dev,
                                            res_hc, inject, M, max_exp, embd, ffn, hc);
        return;
    }
    if (M <= 4) {
        launch_moe_verify_batch_hc_f16_impl<4>(x_f16, desc, exp_tok_mask, exp_tok_w, n_exp_dev,
                                               res_hc, inject, M, max_exp, embd, ffn, hc);
    } else if (M == 5) {
        launch_moe_verify_batch_hc_f16_impl<5>(x_f16, desc, exp_tok_mask, exp_tok_w, n_exp_dev,
                                               res_hc, inject, M, max_exp, embd, ffn, hc);
    } else {
        launch_moe_verify_batch_hc_f16_impl<8>(x_f16, desc, exp_tok_mask, exp_tok_w, n_exp_dev,
                                               res_hc, inject, M, max_exp, embd, ffn, hc);
    }
}

// ===== Track C: DFlash-2 (Sagittarius-A) drafter kernels =====
void kernel_zero_f32(float* dst, std::size_t n) {
    if (!dst || n == 0) return;
    auto& q = get_sycl_queue();
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) { dst[idx[0]] = 0.0f; });
}

void kernel_hc_stream_mean_f32(const float* res_hc, float* out, int M, int hc, int embd) {
    if (!res_hc || !out || M <= 0 || hc <= 0 || embd <= 0) return;
    auto& q = get_sycl_queue();
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const std::size_t total = static_cast<std::size_t>(M) * static_cast<std::size_t>(embd);
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const std::size_t m = idx[0] / static_cast<std::size_t>(embd);
        const std::size_t d = idx[0] % static_cast<std::size_t>(embd);
        const float* base = res_hc + m * static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd) + d;
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) {
            acc += base[static_cast<std::size_t>(s) * static_cast<std::size_t>(embd)];
        }
        out[idx[0]] = acc * inv_hc;
    });
}

void kernel_hc_stream_mean_ring_f32(const float* res_hc, float* dst_ring, int pos0,
                                    const std::int64_t* pos_dev, int M, int hc, int embd,
                                    int ring_cap) {
    if (!res_hc || !dst_ring || M <= 0 || hc <= 0 || embd <= 0 || ring_cap <= 0) return;
    auto& q = get_sycl_queue();
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const std::size_t total = static_cast<std::size_t>(M) * static_cast<std::size_t>(embd);
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const int base_pos = pos_dev ? static_cast<int>(*pos_dev) : pos0;
        const std::size_t m = idx[0] / static_cast<std::size_t>(embd);
        const std::size_t d = idx[0] % static_cast<std::size_t>(embd);
        const float* base = res_hc + m * static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd) + d;
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) {
            acc += base[static_cast<std::size_t>(s) * static_cast<std::size_t>(embd)];
        }
        const int slot = (base_pos + static_cast<int>(m)) % ring_cap;
        dst_ring[static_cast<std::size_t>(slot) * static_cast<std::size_t>(embd) + d] = acc * inv_hc;
    });
}

void kernel_dflash_gather_taps_f32(const float* tap_src, float* dst, int start_pos, int m,
                                   int n_taps, int H, int ring_cap, int max_rows,
                                   int ring_mode) {
    if (!tap_src || !dst || m <= 0 || n_taps <= 0 || H <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t hz = static_cast<std::size_t>(H);
    const std::size_t ntz = static_cast<std::size_t>(n_taps);
    const std::size_t cap = ring_mode ? static_cast<std::size_t>(ring_cap)
                                      : static_cast<std::size_t>(max_rows);
    const std::size_t total = static_cast<std::size_t>(m) * ntz * hz;
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const std::size_t d = idx[0] % hz;
        const std::size_t t = (idx[0] / hz) % ntz;
        const std::size_t r = idx[0] / (hz * ntz);
        const int pos = start_pos + static_cast<int>(r);
        std::size_t src_row;
        if (ring_mode) {
            src_row = static_cast<std::size_t>(pos % ring_cap);
        } else {
            src_row = (pos >= 0 && static_cast<std::size_t>(pos) < cap) ? static_cast<std::size_t>(pos) : 0u;
        }
        dst[idx[0]] = tap_src[(t * cap + src_row) * hz + d];
    });
}

void kernel_dflash_gconv_f32(const float* x, const float* dyn_coeff, const float* base,
                             const float* add_residual, const float* norm_w, float* norm_out,
                             float* y_out, int B, int H, int group_size, int side, float eps,
                             const float* inj_src, const float* inj_gate) {
    if (!x || !dyn_coeff || !base || !y_out || B <= 0 || H <= 0 || group_size <= 0) return;
    auto& q = get_sycl_queue();
    const int G = H / group_size;
    const std::size_t hz = static_cast<std::size_t>(H);
    const std::size_t bz = static_cast<std::size_t>(B);

    q.parallel_for(sycl::range<1>(bz * hz), [=](sycl::id<1> idx) {
        const int p = static_cast<int>(idx[0] / hz);
        const int c = static_cast<int>(idx[0] % hz);
        const int g = c / group_size;
        const float* xp = x + static_cast<std::size_t>(p) * hz;
        const float* dp0 = dyn_coeff + (static_cast<std::size_t>(p) * 4u + static_cast<std::size_t>(side * 2)) * static_cast<std::size_t>(G);
        const float* dp1 = dp0 + static_cast<std::size_t>(G);
        const float* b0 = base + static_cast<std::size_t>(side) * 2u * hz;
        const float* b1 = b0 + hz;
        float acc = (b0[c] + dp0[g]) * xp[c];
        if (p >= 1) {
            acc += (b1[c] + dp1[g]) * xp[static_cast<std::size_t>(c) - hz];
        }
        if (add_residual) {
            acc += add_residual[idx[0]];
        }
        if (side == 1 && inj_src && inj_gate && p >= 1) {
            acc += inj_gate[c] * inj_src[static_cast<std::size_t>(p - 1) * hz + static_cast<std::size_t>(c)];
        }
        y_out[idx[0]] = sycl::isfinite(acc) ? acc : 0.0f;
    });

    if (norm_w && norm_out) {
        constexpr std::size_t WG = 256;
        q.parallel_for(sycl::nd_range<1>(bz * WG, WG), [=](sycl::nd_item<1> item) {
            const int p = static_cast<int>(item.get_group(0));
            const std::size_t tid = item.get_local_id(0);
            const float* yr = y_out + static_cast<std::size_t>(p) * hz;
            float ss = 0.0f;
            for (int i = static_cast<int>(tid); i < H; i += static_cast<int>(WG)) {
                const float v = yr[i];
                ss += v * v;
            }
            ss = sycl::reduce_over_group(item.get_group(), ss, sycl::plus<float>());
            const bool ss_ok = (ss >= 0.0f && sycl::isfinite(ss));
            const float inv_r = ss_ok ? sycl::rsqrt(ss / static_cast<float>(H) + eps) : 0.0f;
            float* dst = norm_out + static_cast<std::size_t>(p) * hz;
            for (int i = static_cast<int>(tid); i < H; i += static_cast<int>(WG)) {
                const float out_v = ss_ok ? (yr[i] * inv_r * norm_w[i]) : 0.0f;
                dst[i] = sycl::isfinite(out_v) ? out_v : 0.0f;
            }
        });
    }
}

void kernel_dflash_qkv_norm_rope_f32(const float* q_in, const float* k_in, const float* v_in,
                                     const float* q_norm_w, const float* k_norm_w,
                                     const float* inv_freq, float* q_out, float* kb_out,
                                     float* vb_out, int anchor_pos, int B, int Hq, int Hkv,
                                     float eps, const std::int64_t* anchor_pos_dev) {
    if (!q_in || !k_in || !v_in || !q_norm_w || !k_norm_w || !inv_freq ||
        !q_out || !kb_out || !vb_out || B <= 0 || Hq <= 0 || Hkv <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t per_row = static_cast<std::size_t>(Hq + Hkv);
    const std::size_t total_heads = static_cast<std::size_t>(B) * per_row;
    q.parallel_for(sycl::nd_range<1>(total_heads * 16u, 16u),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        const std::size_t hid = item.get_group(0);
        const std::size_t lane = item.get_local_id(0);
        const int b = static_cast<int>(hid / per_row);
        const int h = static_cast<int>(hid % per_row);
        const bool is_q = (h < Hq);
        const int hk = h - Hq;
        const float* src = is_q
            ? (q_in + (static_cast<std::size_t>(b) * static_cast<std::size_t>(Hq) + static_cast<std::size_t>(h)) * 128u)
            : (k_in + (static_cast<std::size_t>(b) * static_cast<std::size_t>(Hkv) + static_cast<std::size_t>(hk)) * 128u);
        const float* nw = is_q ? q_norm_w : k_norm_w;

        float ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::size_t i = lane * 4u + static_cast<std::size_t>(k);
            const float a = src[i];
            const float b2 = src[i + 64u];
            ss += a * a + b2 * b2;
        }
        ss = sycl::reduce_over_group(item.get_sub_group(), ss, sycl::plus<float>());
        const bool ss_ok = (ss >= 0.0f && sycl::isfinite(ss));
        const float inv_r = ss_ok ? sycl::rsqrt(ss / 128.0f + eps) : 0.0f;
        const int apos = anchor_pos_dev ? static_cast<int>(*anchor_pos_dev) : anchor_pos;
        const float pos = static_cast<float>(apos + b);

        float* dst = nullptr;
        if (is_q) {
            dst = q_out + (static_cast<std::size_t>(b) * static_cast<std::size_t>(Hq) +
                           static_cast<std::size_t>(h)) * 128u;
        } else {
            dst = kb_out + (static_cast<std::size_t>(b) * static_cast<std::size_t>(Hkv) +
                            static_cast<std::size_t>(hk)) * 128u;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::size_t i = lane * 4u + static_cast<std::size_t>(k);
            const float x0 = ss_ok ? (src[i] * inv_r * nw[i]) : 0.0f;
            const float x1 = ss_ok ? (src[i + 64u] * inv_r * nw[i + 64u]) : 0.0f;
            const float angle = pos * inv_freq[i];
            const float cs = sycl::cos(angle);
            const float sn = sycl::sin(angle);
            const float r0 = x0 * cs - x1 * sn;
            const float r1 = x0 * sn + x1 * cs;
            dst[i] = sycl::isfinite(r0) ? r0 : 0.0f;
            dst[i + 64u] = sycl::isfinite(r1) ? r1 : 0.0f;
            if (!is_q) {
                const float* vs = v_in + (static_cast<std::size_t>(b) * static_cast<std::size_t>(Hkv) +
                                          static_cast<std::size_t>(hk)) * 128u;
                float* vd = vb_out + (static_cast<std::size_t>(b) * static_cast<std::size_t>(Hkv) +
                                      static_cast<std::size_t>(hk)) * 128u;
                vd[i] = sycl::isfinite(vs[i]) ? vs[i] : 0.0f;
                vd[i + 64u] = sycl::isfinite(vs[i + 64u]) ? vs[i + 64u] : 0.0f;
            }
        }
    });
}

void kernel_dflash_top16_f32(const float* logits, float* out_vals, std::int32_t* out_ids,
                             int rows, std::size_t vocab) {
    if (!logits || !out_vals || !out_ids || rows <= 0) return;
    auto& q = get_sycl_queue();
    if (vocab == 0) {
        q.parallel_for(sycl::range<1>(static_cast<std::size_t>(rows) * 16u), [=](sycl::id<1> idx) {
            out_vals[idx[0]] = -std::numeric_limits<float>::infinity();
            out_ids[idx[0]] = -1;
        });
        return;
    }
    constexpr std::size_t CHUNKS = 64u;
    constexpr std::size_t KTOP = 16u;
    constexpr std::size_t WG = 128u;
    const std::size_t chunk_sz = ceil_div(vocab, CHUNKS);
    const std::size_t s1_elems = static_cast<std::size_t>(rows) * CHUNKS * KTOP;
    const std::size_t v_bytes = ((s1_elems * sizeof(float)) + 255u) & ~std::size_t(255u);
    const std::size_t i_bytes = ((s1_elems * sizeof(std::int32_t)) + 255u) & ~std::size_t(255u);
    auto* scratch = static_cast<std::uint8_t*>(get_sycl_scratch(v_bytes + i_bytes));
    auto* s1_vals = reinterpret_cast<float*>(scratch);
    auto* s1_ids = reinterpret_cast<std::int32_t*>(scratch + v_bytes);

    // Stage 1: Exact top-16 per chunk across 64 chunks per row (reads logits once from global/L2).
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<std::int32_t, 1> sm_picked(KTOP, h);
        sycl::local_accessor<std::uint64_t, 1> sm_key(1, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(rows) * CHUNKS * WG, WG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t g = item.get_group(0);
            const std::size_t row = g / CHUNKS;
            const std::size_t c = g % CHUNKS;
            const std::size_t tid = item.get_local_id(0);
            const std::size_t lane = tid & 15u;
            auto sg = item.get_sub_group();
            const std::size_t c_begin = c * chunk_sz;
            const std::size_t c_end = sycl::min(vocab, c_begin + chunk_sz);
            const float* lr = logits + row * vocab;
            float* dst_v = s1_vals + (row * CHUNKS + c) * KTOP;
            std::int32_t* dst_i = s1_ids + (row * CHUNKS + c) * KTOP;

            if (c_begin >= c_end) {
                if (tid < KTOP) {
                    dst_v[tid] = -std::numeric_limits<float>::infinity();
                    dst_i[tid] = -1;
                }
                return;
            }
            if (tid < KTOP) sm_picked[tid] = -1;
            sycl::group_barrier(item.get_group());

            for (std::size_t k = 0; k < KTOP; ++k) {
                if (tid == 0) sm_key[0] = 0ull;
                sycl::group_barrier(item.get_group());
                std::uint64_t local_key = 0ull;
                for (std::size_t t = c_begin + tid; t < c_end; t += WG) {
                    const std::int32_t ti = static_cast<std::int32_t>(t);
                    bool excl = false;
                    for (std::size_t p = 0; p < k; ++p) {
                        if (sm_picked[p] == ti) { excl = true; break; }
                    }
                    if (excl) continue;
                    const float v = lr[t];
                    if (!sycl::isfinite(v)) continue;
                    std::uint32_t bits = sycl::bit_cast<std::uint32_t>(v);
                    if (bits == 0x80000000u) bits = 0u;
                    const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                    const std::uint64_t key = (static_cast<std::uint64_t>(ord) << 32) |
                                              (0xFFFFFFFFu - static_cast<std::uint32_t>(ti));
                    if (key > local_key) local_key = key;
                }
                for (std::uint32_t off = 8; off > 0; off >>= 1) {
                    const std::uint64_t ov = sycl::shift_group_left(sg, local_key, off);
                    if (ov > local_key) local_key = ov;
                }
                if (lane == 0 && local_key != 0ull) {
                    sycl::atomic_ref<std::uint64_t, sycl::memory_order::relaxed,
                                     sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(sm_key[0])
                        .fetch_max(local_key);
                }
                sycl::group_barrier(item.get_group());
                if (tid == 0) {
                    const std::uint64_t best = sm_key[0];
                    if (best != 0ull) {
                        const std::int32_t best_id = static_cast<std::int32_t>(
                            0xFFFFFFFFu - static_cast<std::uint32_t>(best & 0xFFFFFFFFull));
                        const std::uint32_t ord = static_cast<std::uint32_t>(best >> 32);
                        const std::uint32_t bits = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
                        sm_picked[k] = best_id;
                        dst_i[k] = best_id;
                        dst_v[k] = sycl::bit_cast<float>(bits);
                    } else {
                        sm_picked[k] = -1;
                        dst_i[k] = -1;
                        dst_v[k] = -std::numeric_limits<float>::infinity();
                    }
                }
                sycl::group_barrier(item.get_group());
            }
        });
    });

    // Stage 2: Exact SLM merge of 64 * 16 = 1024 candidates per row -> top-16.
    constexpr std::size_t CAND = CHUNKS * KTOP; // 1024
    constexpr std::size_t PER_THR = CAND / WG;  // 8
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_v(CAND, h);
        sycl::local_accessor<std::int32_t, 1> sm_i(CAND, h);
        sycl::local_accessor<std::uint64_t, 1> sm_key(1, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(rows) * WG, WG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t row = item.get_group(0);
            const std::size_t tid = item.get_local_id(0);
            const std::size_t lane = tid & 15u;
            auto sg = item.get_sub_group();
            const float* src_v = s1_vals + row * CAND;
            const std::int32_t* src_i = s1_ids + row * CAND;
            #pragma unroll
            for (std::size_t c = 0; c < PER_THR; ++c) {
                const std::size_t ci = tid * PER_THR + c;
                sm_v[ci] = src_v[ci];
                sm_i[ci] = src_i[ci];
            }
            sycl::group_barrier(item.get_group());

            for (std::size_t k = 0; k < KTOP; ++k) {
                if (tid == 0) sm_key[0] = 0ull;
                sycl::group_barrier(item.get_group());
                std::uint64_t local_key = 0ull;
                #pragma unroll
                for (std::size_t c = 0; c < PER_THR; ++c) {
                    const std::size_t ci = tid * PER_THR + c;
                    const std::int32_t id = sm_i[ci];
                    if (id >= 0) {
                        const float v = sm_v[ci];
                        if (sycl::isfinite(v)) {
                            std::uint32_t bits = sycl::bit_cast<std::uint32_t>(v);
                            if (bits == 0x80000000u) bits = 0u;
                            const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                            const std::uint64_t key = (static_cast<std::uint64_t>(ord) << 32) |
                                                      (0xFFFFFFFFu - static_cast<std::uint32_t>(id));
                            if (key > local_key) local_key = key;
                        }
                    }
                }
                for (std::uint32_t off = 8; off > 0; off >>= 1) {
                    const std::uint64_t ov = sycl::shift_group_left(sg, local_key, off);
                    if (ov > local_key) local_key = ov;
                }
                if (lane == 0 && local_key != 0ull) {
                    sycl::atomic_ref<std::uint64_t, sycl::memory_order::relaxed,
                                     sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(sm_key[0])
                        .fetch_max(local_key);
                }
                sycl::group_barrier(item.get_group());
                const std::uint64_t best = sm_key[0];
                const std::int32_t best_id = (best != 0ull)
                    ? static_cast<std::int32_t>(0xFFFFFFFFu - static_cast<std::uint32_t>(best & 0xFFFFFFFFull))
                    : -1;
                if (best_id >= 0) {
                    #pragma unroll
                    for (std::size_t c = 0; c < PER_THR; ++c) {
                        const std::size_t ci = tid * PER_THR + c;
                        if (sm_i[ci] == best_id) {
                            sm_i[ci] = -1;
                            sm_v[ci] = -std::numeric_limits<float>::infinity();
                        }
                    }
                }
                if (tid == 0) {
                    if (best != 0ull) {
                        const std::uint32_t ord = static_cast<std::uint32_t>(best >> 32);
                        const std::uint32_t bits = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
                        out_ids[row * KTOP + k] = best_id;
                        out_vals[row * KTOP + k] = sycl::bit_cast<float>(bits);
                    } else {
                        out_ids[row * KTOP + k] = -1;
                        out_vals[row * KTOP + k] = -std::numeric_limits<float>::infinity();
                    }
                }
                sycl::group_barrier(item.get_group());
            }
        });
    });
}

void kernel_dflash_top64_f32(const float* logits, float* out_vals, std::int32_t* out_ids,
                             int rows, std::size_t vocab) {
    if (!logits || !out_vals || !out_ids || rows <= 0) return;
    auto& q = get_sycl_queue();
    constexpr std::size_t CHUNKS = 32u;
    constexpr std::size_t KTOP = 64u;
    constexpr std::size_t WG = 128u;
    if (vocab == 0) {
        q.parallel_for(sycl::range<1>(static_cast<std::size_t>(rows) * KTOP), [=](sycl::id<1> idx) {
            out_vals[idx[0]] = -std::numeric_limits<float>::infinity();
            out_ids[idx[0]] = -1;
        });
        return;
    }
    const std::size_t chunk_sz = ceil_div(vocab, CHUNKS);
    const std::size_t s1_elems = static_cast<std::size_t>(rows) * CHUNKS * KTOP;
    const std::size_t v_bytes = ((s1_elems * sizeof(float)) + 255u) & ~std::size_t(255u);
    const std::size_t i_bytes = ((s1_elems * sizeof(std::int32_t)) + 255u) & ~std::size_t(255u);
    auto* scratch = static_cast<std::uint8_t*>(get_sycl_scratch(v_bytes + i_bytes));
    auto* s1_vals = reinterpret_cast<float*>(scratch);
    auto* s1_ids = reinterpret_cast<std::int32_t*>(scratch + v_bytes);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<std::int32_t, 1> sm_picked(KTOP, h);
        sycl::local_accessor<std::uint64_t, 1> sm_key(1, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(rows) * CHUNKS * WG, WG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t g = item.get_group(0);
            const std::size_t row = g / CHUNKS;
            const std::size_t c = g % CHUNKS;
            const std::size_t tid = item.get_local_id(0);
            const std::size_t lane = tid & 15u;
            auto sg = item.get_sub_group();
            const std::size_t c_begin = c * chunk_sz;
            const std::size_t c_end = sycl::min(vocab, c_begin + chunk_sz);
            const float* lr = logits + row * vocab;
            float* dst_v = s1_vals + (row * CHUNKS + c) * KTOP;
            std::int32_t* dst_i = s1_ids + (row * CHUNKS + c) * KTOP;

            if (c_begin >= c_end) {
                if (tid < KTOP) {
                    dst_v[tid] = -std::numeric_limits<float>::infinity();
                    dst_i[tid] = -1;
                }
                return;
            }
            if (chunk_sz <= 16u * WG) {
                std::uint64_t rkey[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const std::size_t t = c_begin + tid + static_cast<std::size_t>(j) * WG;
                    if (t < c_end) {
                        const float v = lr[t];
                        if (sycl::isfinite(v)) {
                            std::uint32_t bits = sycl::bit_cast<std::uint32_t>(v);
                            if (bits == 0x80000000u) bits = 0u;
                            const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                            rkey[j] = (static_cast<std::uint64_t>(ord) << 32) |
                                      (0xFFFFFFFFu - static_cast<std::uint32_t>(t));
                        } else {
                            rkey[j] = 0ull;
                        }
                    } else {
                        rkey[j] = 0ull;
                    }
                }
                for (std::size_t k = 0; k < KTOP; ++k) {
                    if (tid == 0) sm_key[0] = 0ull;
                    sycl::group_barrier(item.get_group());
                    std::uint64_t local_key = 0ull;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        if (rkey[j] > local_key) local_key = rkey[j];
                    }
                    for (std::uint32_t off = 8; off > 0; off >>= 1) {
                        const std::uint64_t ov = sycl::shift_group_left(sg, local_key, off);
                        if (ov > local_key) local_key = ov;
                    }
                    if (lane == 0 && local_key != 0ull) {
                        sycl::atomic_ref<std::uint64_t, sycl::memory_order::relaxed,
                                         sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(sm_key[0])
                            .fetch_max(local_key);
                    }
                    sycl::group_barrier(item.get_group());
                    const std::uint64_t best = sm_key[0];
                    if (best != 0ull) {
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            if (rkey[j] == best) rkey[j] = 0ull;
                        }
                    }
                    if (tid == 0) {
                        if (best != 0ull) {
                            const std::int32_t best_id = static_cast<std::int32_t>(
                                0xFFFFFFFFu - static_cast<std::uint32_t>(best & 0xFFFFFFFFull));
                            const std::uint32_t ord = static_cast<std::uint32_t>(best >> 32);
                            const std::uint32_t bits = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
                            dst_i[k] = best_id;
                            dst_v[k] = sycl::bit_cast<float>(bits);
                        } else {
                            dst_i[k] = -1;
                            dst_v[k] = -std::numeric_limits<float>::infinity();
                        }
                    }
                }
                return;
            }
            if (tid < KTOP) sm_picked[tid] = -1;
            sycl::group_barrier(item.get_group());

            for (std::size_t k = 0; k < KTOP; ++k) {
                if (tid == 0) sm_key[0] = 0ull;
                sycl::group_barrier(item.get_group());
                std::uint64_t local_key = 0ull;
                for (std::size_t t = c_begin + tid; t < c_end; t += WG) {
                    const std::int32_t ti = static_cast<std::int32_t>(t);
                    bool excl = false;
                    for (std::size_t p = 0; p < k; ++p) {
                        if (sm_picked[p] == ti) { excl = true; break; }
                    }
                    if (excl) continue;
                    const float v = lr[t];
                    if (!sycl::isfinite(v)) continue;
                    std::uint32_t bits = sycl::bit_cast<std::uint32_t>(v);
                    if (bits == 0x80000000u) bits = 0u;
                    const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                    const std::uint64_t key = (static_cast<std::uint64_t>(ord) << 32) |
                                              (0xFFFFFFFFu - static_cast<std::uint32_t>(ti));
                    if (key > local_key) local_key = key;
                }
                for (std::uint32_t off = 8; off > 0; off >>= 1) {
                    const std::uint64_t ov = sycl::shift_group_left(sg, local_key, off);
                    if (ov > local_key) local_key = ov;
                }
                if (lane == 0 && local_key != 0ull) {
                    sycl::atomic_ref<std::uint64_t, sycl::memory_order::relaxed,
                                     sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(sm_key[0])
                        .fetch_max(local_key);
                }
                sycl::group_barrier(item.get_group());
                if (tid == 0) {
                    const std::uint64_t best = sm_key[0];
                    if (best != 0ull) {
                        const std::int32_t best_id = static_cast<std::int32_t>(
                            0xFFFFFFFFu - static_cast<std::uint32_t>(best & 0xFFFFFFFFull));
                        const std::uint32_t ord = static_cast<std::uint32_t>(best >> 32);
                        const std::uint32_t bits = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
                        sm_picked[k] = best_id;
                        dst_i[k] = best_id;
                        dst_v[k] = sycl::bit_cast<float>(bits);
                    } else {
                        sm_picked[k] = -1;
                        dst_i[k] = -1;
                        dst_v[k] = -std::numeric_limits<float>::infinity();
                    }
                }
                sycl::group_barrier(item.get_group());
            }
        });
    });

    constexpr std::size_t CAND = CHUNKS * KTOP; // 2048
    constexpr std::size_t PER_THR = CAND / WG;  // 16
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<std::uint64_t, 1> sm_key(1, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(rows) * WG, WG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t row = item.get_group(0);
            const std::size_t tid = item.get_local_id(0);
            const std::size_t lane = tid & 15u;
            auto sg = item.get_sub_group();
            const float* src_v = s1_vals + row * CAND;
            const std::int32_t* src_i = s1_ids + row * CAND;
            std::uint64_t rkey[PER_THR];
            #pragma unroll
            for (std::size_t c = 0; c < PER_THR; ++c) {
                const std::size_t ci = tid * PER_THR + c;
                const std::int32_t id = src_i[ci];
                if (id >= 0) {
                    const float v = src_v[ci];
                    if (sycl::isfinite(v)) {
                        std::uint32_t bits = sycl::bit_cast<std::uint32_t>(v);
                        if (bits == 0x80000000u) bits = 0u;
                        const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                        rkey[c] = (static_cast<std::uint64_t>(ord) << 32) |
                                  (0xFFFFFFFFu - static_cast<std::uint32_t>(id));
                    } else {
                        rkey[c] = 0ull;
                    }
                } else {
                    rkey[c] = 0ull;
                }
            }

            for (std::size_t k = 0; k < KTOP; ++k) {
                if (tid == 0) sm_key[0] = 0ull;
                sycl::group_barrier(item.get_group());
                std::uint64_t local_key = 0ull;
                #pragma unroll
                for (std::size_t c = 0; c < PER_THR; ++c) {
                    if (rkey[c] > local_key) local_key = rkey[c];
                }
                for (std::uint32_t off = 8; off > 0; off >>= 1) {
                    const std::uint64_t ov = sycl::shift_group_left(sg, local_key, off);
                    if (ov > local_key) local_key = ov;
                }
                if (lane == 0 && local_key != 0ull) {
                    sycl::atomic_ref<std::uint64_t, sycl::memory_order::relaxed,
                                     sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(sm_key[0])
                        .fetch_max(local_key);
                }
                sycl::group_barrier(item.get_group());
                const std::uint64_t best = sm_key[0];
                if (best != 0ull) {
                    #pragma unroll
                    for (std::size_t c = 0; c < PER_THR; ++c) {
                        if (rkey[c] == best) rkey[c] = 0ull;
                    }
                }
                if (tid == 0) {
                    if (best != 0ull) {
                        const std::int32_t best_id = static_cast<std::int32_t>(
                            0xFFFFFFFFu - static_cast<std::uint32_t>(best & 0xFFFFFFFFull));
                        const std::uint32_t ord = static_cast<std::uint32_t>(best >> 32);
                        const std::uint32_t bits = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
                        out_ids[row * KTOP + k] = best_id;
                        out_vals[row * KTOP + k] = sycl::bit_cast<float>(bits);
                    } else {
                        out_ids[row * KTOP + k] = -1;
                        out_vals[row * KTOP + k] = -std::numeric_limits<float>::infinity();
                    }
                }
            }
        });
    });
}

void kernel_dflash_ctx_kv_store_f32(const float* k_in, const float* v_in,
                                    const float* k_norm_w, const float* inv_freq,
                                    float* k_ring, float* v_ring,
                                    int pos0, int M, int Hkv, int ring_cap, float eps,
                                    const std::int64_t* pos_dev) {
    if (!k_in || !v_in || !k_norm_w || !inv_freq || !k_ring || !v_ring ||
        M <= 0 || Hkv <= 0 || ring_cap <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t kv_dim = static_cast<std::size_t>(Hkv) * 128u;
    const std::size_t total = static_cast<std::size_t>(M) * static_cast<std::size_t>(Hkv);
    q.parallel_for(sycl::nd_range<1>(total * 16u, 16u),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        const std::size_t hid = item.get_group(0);
        const std::size_t lane = item.get_local_id(0);
        const int m = static_cast<int>(hid / static_cast<std::size_t>(Hkv));
        const int h = static_cast<int>(hid % static_cast<std::size_t>(Hkv));
        const int base_pos = pos_dev ? static_cast<int>(*pos_dev) : pos0;
        const int keep_from = base_pos + M - ring_cap;
        if (base_pos + m < keep_from) return;
        const float* src = k_in + static_cast<std::size_t>(m) * kv_dim + static_cast<std::size_t>(h) * 128u;
        const float* vsrc = v_in + static_cast<std::size_t>(m) * kv_dim + static_cast<std::size_t>(h) * 128u;
        float ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::size_t i = lane * 4u + static_cast<std::size_t>(k);
            ss += src[i] * src[i] + src[i + 64u] * src[i + 64u];
        }
        ss = sycl::reduce_over_group(item.get_sub_group(), ss, sycl::plus<float>());
        const bool ss_ok = (ss >= 0.0f && sycl::isfinite(ss));
        const float inv_r = ss_ok ? sycl::rsqrt(ss / 128.0f + eps) : 0.0f;
        const int slot = (base_pos + m) % ring_cap;
        const std::size_t off = (static_cast<std::size_t>(slot) * static_cast<std::size_t>(Hkv) +
                                 static_cast<std::size_t>(h)) * 128u;
        const float posf = static_cast<float>(base_pos + m);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::size_t i = lane * 4u + static_cast<std::size_t>(k);
            const float x0 = ss_ok ? (src[i] * inv_r * k_norm_w[i]) : 0.0f;
            const float x1 = ss_ok ? (src[i + 64u] * inv_r * k_norm_w[i + 64u]) : 0.0f;
            const float angle = posf * inv_freq[i];
            const float cs = sycl::cos(angle);
            const float sn = sycl::sin(angle);
            const float r0 = x0 * cs - x1 * sn;
            const float r1 = x0 * sn + x1 * cs;
            k_ring[off + i] = sycl::isfinite(r0) ? r0 : 0.0f;
            k_ring[off + i + 64u] = sycl::isfinite(r1) ? r1 : 0.0f;
            v_ring[off + i] = sycl::isfinite(vsrc[i]) ? vsrc[i] : 0.0f;
            v_ring[off + i + 64u] = sycl::isfinite(vsrc[i + 64u]) ? vsrc[i + 64u] : 0.0f;
        }
    });
}

void kernel_dflash_attn_f32(const float* q_in, const float* k_ring, const float* v_ring,
                            const float* k_blk, const float* v_blk, float* out,
                            int anchor_pos, int B, int Hq, int Hkv,
                            int window, int ring_cap, float scale,
                            const std::int64_t* anchor_pos_dev,
                            bool glimpse_window) {
    if (!q_in || !k_ring || !v_ring || !k_blk || !v_blk || !out ||
        B <= 0 || Hq <= 0 || Hkv <= 0 || ring_cap <= 0) return;
    auto& q = get_sycl_queue();
    const int G = Hq / Hkv;
    const std::size_t total_heads = static_cast<std::size_t>(B) * static_cast<std::size_t>(Hq);
    const std::size_t kv_dim = static_cast<std::size_t>(Hkv) * 128u;
    q.parallel_for(sycl::nd_range<1>(total_heads * 16u, 16u),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        const std::size_t bh = item.get_group(0);
        const std::size_t lane = item.get_local_id(0);
        auto sg = item.get_sub_group();
        const int b = static_cast<int>(bh / static_cast<std::size_t>(Hq));
        const int hq = static_cast<int>(bh % static_cast<std::size_t>(Hq));
        const int hkv = hq / G;
        const int apos = anchor_pos_dev ? static_cast<int>(*anchor_pos_dev) : anchor_pos;
        const float* qr = q_in + (static_cast<std::size_t>(b) * static_cast<std::size_t>(Hq) +
                                  static_cast<std::size_t>(hq)) * 128u;
        float qv[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::size_t i = lane * 4u + static_cast<std::size_t>(k);
            qv[k] = qr[i];
            qv[k + 4] = qr[i + 64u];
        }

        float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float m = -1e30f;
        float l = 0.0f;

        auto attend_one = [&](const float* kr, const float* vr) {
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t i = lane * 4u + static_cast<std::size_t>(k);
                dot += qv[k] * kr[i] + qv[k + 4] * kr[i + 64u];
            }
            dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
            if (!sycl::isfinite(dot)) return;
            const float m_new = sycl::fmax(m, dot);
            const float corr = (m > -1e29f) ? sycl::exp(m - m_new) : 0.0f;
            const float w = sycl::exp(dot - m_new);
            l = l * corr + w;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t i = lane * 4u + static_cast<std::size_t>(k);
                o[k] = o[k] * corr + w * vr[i];
                o[k + 4] = o[k + 4] * corr + w * vr[i + 64u];
            }
            m = m_new;
        };

        const int p = apos + b;
        const int c_lo = (window > 0)
            ? sycl::max(0, glimpse_window ? (apos - window) : (p - (window - 1)))
            : 0;
        const int c_hi = apos;
        for (int pos_q = c_lo; pos_q < c_hi; ++pos_q) {
            const int slot = pos_q % ring_cap;
            const std::size_t off = static_cast<std::size_t>(slot) * kv_dim +
                                    static_cast<std::size_t>(hkv) * 128u;
            attend_one(k_ring + off, v_ring + off);
        }
        for (int j = 0; j <= b; ++j) {
            const std::size_t off = (static_cast<std::size_t>(j) * static_cast<std::size_t>(Hkv) +
                                     static_cast<std::size_t>(hkv)) * 128u;
            attend_one(k_blk + off, v_blk + off);
        }
        const float inv_l = (l > 0.0f && sycl::isfinite(l)) ? (1.0f / l) : 0.0f;
        float* dst = out + (static_cast<std::size_t>(b) * static_cast<std::size_t>(Hq) +
                            static_cast<std::size_t>(hq)) * 128u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::size_t i = lane * 4u + static_cast<std::size_t>(k);
            const float ov0 = o[k] * inv_l;
            const float ov1 = o[k + 4] * inv_l;
            dst[i] = sycl::isfinite(ov0) ? ov0 : 0.0f;
            dst[i + 64u] = sycl::isfinite(ov1) ? ov1 : 0.0f;
        }
    });
}

// ===== Phase E Milestone 2: Native EXL3 (mul1, bits=2) 100%-VRAM-resident MoE kernels =====
namespace {

constexpr float kExl3InvSqrt128 = 0.08838834764831845f;

inline sycl::half exl3_mul1_decode_h(std::uint32_t w16) {
    const std::uint32_t x = (w16 & 0xFFFFu) * 0x83DCD12Du;
    const std::uint32_t bsum = (x & 0xFFu) + ((x >> 8) & 0xFFu) +
                               ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    const sycl::half h = sycl::bit_cast<sycl::half>(static_cast<std::uint16_t>(0x6400u + bsum));
    return sycl::fma(h,
                     sycl::bit_cast<sycl::half>(static_cast<std::uint16_t>(0x1EEEu)),
                     sycl::bit_cast<sycl::half>(static_cast<std::uint16_t>(0xC931u)));
}

inline void had_r_128_sg16(sycl::sub_group sg, std::size_t lane, float v[8]) {
    // Local 8-point FWHT (strides 1, 2, 4).
    float a0, a1;
    a0 = v[0]; a1 = v[1]; v[0] = a0 + a1; v[1] = a0 - a1;
    a0 = v[2]; a1 = v[3]; v[2] = a0 + a1; v[3] = a0 - a1;
    a0 = v[4]; a1 = v[5]; v[4] = a0 + a1; v[5] = a0 - a1;
    a0 = v[6]; a1 = v[7]; v[6] = a0 + a1; v[7] = a0 - a1;

    a0 = v[0]; a1 = v[2]; v[0] = a0 + a1; v[2] = a0 - a1;
    a0 = v[1]; a1 = v[3]; v[1] = a0 + a1; v[3] = a0 - a1;
    a0 = v[4]; a1 = v[6]; v[4] = a0 + a1; v[6] = a0 - a1;
    a0 = v[5]; a1 = v[7]; v[5] = a0 + a1; v[7] = a0 - a1;

    a0 = v[0]; a1 = v[4]; v[0] = a0 + a1; v[4] = a0 - a1;
    a0 = v[1]; a1 = v[5]; v[1] = a0 + a1; v[5] = a0 - a1;
    a0 = v[2]; a1 = v[6]; v[2] = a0 + a1; v[6] = a0 - a1;
    a0 = v[3]; a1 = v[7]; v[3] = a0 + a1; v[7] = a0 - a1;

    // Cross-lane 16-point FWHT (xor 1, 2, 4, 8).
    #pragma unroll
    for (std::uint32_t bit = 1u; bit < 16u; bit <<= 1u) {
        const float sgn = (static_cast<std::uint32_t>(lane) & bit) ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p = sycl::permute_group_by_xor(sg, v[i], bit);
            v[i] = p + sgn * v[i];
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= kExl3InvSqrt128;
}

// Coalesced 64B load of one 16x16 EXL3 2-bit tile (16 uint32_t), returning column c=lane in col[0..15].
inline void exl3_tile16x16_unpack_col(sycl::sub_group sg, std::size_t lane,
                                      const std::uint32_t* tile_u32, sycl::half col[16]) {
    const std::uint32_t w_me = tile_u32[lane];
    const std::uint32_t c = static_cast<std::uint32_t>(lane);
    const std::uint32_t i_b = (c & 7u) << 1;
    const std::uint32_t wa = sycl::select_from_group(sg, w_me, (i_b + 15u) & 15u);
    const std::uint32_t wb = sycl::select_from_group(sg, w_me, i_b);
    const std::uint32_t wd = sycl::select_from_group(sg, w_me, (i_b + 1u) & 15u);
    const std::uint64_t m0 = (static_cast<std::uint64_t>(wa) << 32) | static_cast<std::uint64_t>(wb);
    const std::uint64_t m1 = (static_cast<std::uint64_t>(wb) << 32) | static_cast<std::uint64_t>(wd);
    const std::uint32_t j_c = (c & 8u) >> 1;
    #pragma unroll
    for (std::uint32_t r = 0; r < 16u; ++r) {
        const std::uint32_t j = j_c | ((r & 8u) >> 2) | (r & 1u);
        const std::uint32_t sh = ((r & 2u) ? 0u : 16u) + 14u - 2u * j;
        const std::uint64_t m = (r & 4u) ? m1 : m0;
        col[r] = exl3_mul1_decode_h(static_cast<std::uint32_t>(m >> sh));
    }
}

} // namespace

void kernel_had_r_128_f16(const std::uint16_t* x_f16, const std::uint16_t* pre_scale_f16,
                          const std::uint16_t* post_scale_f16, std::uint16_t* out_f16,
                          std::size_t rows, std::size_t dim) {
    if (!x_f16 || !out_f16 || rows == 0 || dim == 0 || (dim % 128) != 0) return;
    auto& q = get_sycl_queue();
    const std::size_t n_blk = dim / 128;
    const std::size_t total_sg = rows * n_blk;
    const auto* xh = reinterpret_cast<const sycl::half*>(x_f16);
    const auto* pre = reinterpret_cast<const sycl::half*>(pre_scale_f16);
    const auto* post = reinterpret_cast<const sycl::half*>(post_scale_f16);
    auto* oh = reinterpret_cast<sycl::half*>(out_f16);
    q.parallel_for(sycl::nd_range<1>(total_sg * 16u, 16u),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t gid = item.get_group(0);
        const std::size_t row = gid / n_blk;
        const std::size_t blk = gid % n_blk;
        const std::size_t base = row * dim + blk * 128u + lane * 8u;
        const std::size_t sbase = blk * 128u + lane * 8u;
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float val = static_cast<float>(xh[base + static_cast<std::size_t>(i)]);
            if (pre) val *= static_cast<float>(pre[sbase + static_cast<std::size_t>(i)]);
            v[i] = val;
        }
        had_r_128_sg16(sg, lane, v);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float val = v[i];
            if (post) val *= static_cast<float>(post[sbase + static_cast<std::size_t>(i)]);
            oh[base + static_cast<std::size_t>(i)] = static_cast<sycl::half>(val);
        }
    });
}

void kernel_exl3_reconstruct_f16(const std::uint32_t* trellis, std::uint16_t* out_w_f16,
                                 std::size_t K, std::size_t N) {
    if (!trellis || !out_w_f16 || (K % 16) != 0 || (N % 16) != 0) return;
    auto& q = get_sycl_queue();
    const std::size_t KT = K / 16u;
    const std::size_t NT = N / 16u;
    const std::size_t total_tiles = KT * NT;
    auto* oh = reinterpret_cast<sycl::half*>(out_w_f16);
    q.parallel_for(sycl::nd_range<1>(total_tiles * 16u, 16u),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t tid = item.get_group(0);
        const std::size_t kt = tid / NT;
        const std::size_t nt = tid % NT;
        sycl::half col[16];
        exl3_tile16x16_unpack_col(sg, lane, trellis + tid * 16u, col);
        const std::size_t k0 = kt * 16u;
        const std::size_t c = nt * 16u + lane;
        #pragma unroll
        for (std::size_t r = 0; r < 16u; ++r) {
            oh[(k0 + r) * N + c] = col[r];
        }
    });
}

void kernel_moe_exl3_batch_hc_f16(const std::uint16_t* x_f16,
                                  const std::uint32_t* desc,
                                  const std::uint32_t* exp_tok_mask,
                                  const float* exp_tok_w,
                                  const std::uint32_t* n_exp_dev,
                                  float* res_hc,
                                  const float* inject,
                                  int M, std::size_t max_exp,
                                  std::size_t embd, std::size_t ffn, int hc) {
    namespace syclex = sycl::ext::oneapi::experimental::matrix;
    namespace syclexp = sycl::ext::oneapi::experimental;
    if (M <= 0 || M > 8 || max_exp == 0 || (embd % 128) != 0 || (ffn % 128) != 0 || hc <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t M_z = static_cast<std::size_t>(M);
    const std::size_t ne_cap = max_exp;
    auto aln = [](std::size_t n) { return (n + 63u) & ~std::size_t{63}; };
    const std::size_t e_bytes = aln(ne_cap * M_z * embd * sizeof(sycl::half));
    const std::size_t f_bytes = aln(ne_cap * M_z * ffn * sizeof(sycl::half));
    auto* sc_base = static_cast<std::uint8_t*>(get_sycl_scratch(2u * e_bytes + 3u * f_bytes));
    auto* x_rot_g = reinterpret_cast<sycl::half*>(sc_base);
    auto* x_rot_u = reinterpret_cast<sycl::half*>(sc_base + e_bytes);
    auto* buf_fg = reinterpret_cast<sycl::half*>(sc_base + 2u * e_bytes);
    auto* buf_fu = reinterpret_cast<sycl::half*>(sc_base + 2u * e_bytes + f_bytes);
    auto* buf_act = reinterpret_cast<sycl::half*>(sc_base + 2u * e_bytes + 2u * f_bytes);
    auto* d_rot = x_rot_g; // safe reuse after Phase 1b finishes!
    const auto* xh = reinterpret_cast<const sycl::half*>(x_f16);
    const std::uint32_t m_bits = (M >= 32) ? 0xFFFFFFFFu : ((1u << M) - 1u);

    // Phase 1a: Pre-transform active tokens x * suh_gate/up -> WHT128 into x_rot_g, x_rot_u.
    {
        const std::size_t n_blk_e = embd / 128u;
        const std::size_t total_sg = ne_cap * M_z * n_blk_e;
        q.parallel_for(sycl::nd_range<1>(total_sg * 16u, 16u),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t gid = item.get_group(0);
            const std::size_t blk = gid % n_blk_e;
            const std::size_t rem = gid / n_blk_e;
            const std::size_t t = rem % M_z;
            const std::size_t ei = rem / M_z;
            const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
            if (ei >= ne) return;
            const std::uint32_t mask = exp_tok_mask[ei] & m_bits;
            if (!((mask >> static_cast<std::uint32_t>(t)) & 1u)) return;
            const std::uint32_t* d = desc + ei * 16;
            const std::uint32_t qfmt = (d[14] & 3u) != 0 ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
            if (qfmt != 3u) return;
            const auto* suh_g = reinterpret_cast<const sycl::half*>(
                static_cast<std::uint64_t>(d[2]) | (static_cast<std::uint64_t>(d[3]) << 32));
            const auto* suh_u = reinterpret_cast<const sycl::half*>(
                static_cast<std::uint64_t>(d[6]) | (static_cast<std::uint64_t>(d[7]) << 32));
            const std::size_t sbase = blk * 128u + lane * 8u;
            const std::size_t xbase = t * embd + sbase;
            const std::size_t obase = (ei * M_z + t) * embd + sbase;
            float vg[8], vu[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float xv = static_cast<float>(xh[xbase + static_cast<std::size_t>(i)]);
                vg[i] = xv * static_cast<float>(suh_g[sbase + static_cast<std::size_t>(i)]);
                vu[i] = xv * static_cast<float>(suh_u[sbase + static_cast<std::size_t>(i)]);
            }
            had_r_128_sg16(sg, lane, vg);
            had_r_128_sg16(sg, lane, vu);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                x_rot_g[obase + static_cast<std::size_t>(i)] = static_cast<sycl::half>(vg[i]);
                x_rot_u[obase + static_cast<std::size_t>(i)] = static_cast<sycl::half>(vu[i]);
            }
        });
    }

    // Helper lambda: XMX [M<=8, K] x EXL3_2bit[K, N] -> out[M, N] FP16 per (ei, n_tile).
    auto launch_exl3_xmx_gemm = [&](const sycl::half* A_exp, sycl::half* C_exp,
                                    std::size_t K, std::size_t N, int ptr_word_off) {
        const std::size_t KT = K / 16u;
        const std::size_t NT = N / 16u;
        constexpr std::size_t SG_PER_WG = 4;
        constexpr std::size_t WG_SIZE = 16u * SG_PER_WG;
        const std::size_t n_wgs = ceil_div(ne_cap * NT, SG_PER_WG);
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::half, 1> sm_a(SG_PER_WG * 8u * 16u, h);
            sycl::local_accessor<sycl::half, 1> sm_c(SG_PER_WG * 8u * 16u, h);
            struct Exl3XmxKernel {
                const sycl::half* A_exp;
                sycl::half* C_exp;
                const std::uint32_t* desc;
                const std::uint32_t* exp_tok_mask;
                const std::uint32_t* n_exp_dev;
                std::size_t M_z, ne_cap, K, N, KT, NT;
                std::uint32_t m_bits;
                int M, ptr_word_off;
                sycl::local_accessor<sycl::half, 1> sm_a;
                sycl::local_accessor<sycl::half, 1> sm_c;

                auto get(syclexp::properties_tag) const {
                    return syclexp::properties{sycl::ext::intel::experimental::grf_size<256>};
                }

                [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
                    auto sg = item.get_sub_group();
                    const std::size_t sg_id = sg.get_group_id()[0];
                    const std::size_t lane = sg.get_local_id()[0];
                    const std::size_t gid = item.get_group(0) * SG_PER_WG + sg_id;
                    const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
                    if (gid >= ne * NT) return;
                    const std::size_t ei = gid / NT;
                    const std::uint32_t mask = exp_tok_mask[ei] & m_bits;
                    if (mask == 0u) return;
                    const std::uint32_t* d = desc + ei * 16;
                    const std::uint32_t qfmt = (d[14] & 3u) != 0 ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                    if (qfmt != 3u) return;
                    const std::uint64_t pt = static_cast<std::uint64_t>(d[ptr_word_off]) |
                                             (static_cast<std::uint64_t>(d[ptr_word_off + 1]) << 32);
                    const auto* tr = reinterpret_cast<const std::uint32_t*>(pt);
                    const std::size_t nt = gid % NT;
                    sycl::half* my_a = sm_a.get_multi_ptr<sycl::access::decorated::no>().get() + sg_id * 8u * 16u;
                    sycl::half* my_c = sm_c.get_multi_ptr<sycl::access::decorated::no>().get() + sg_id * 8u * 16u;
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if (t >= M || !((mask >> static_cast<std::uint32_t>(t)) & 1u)) {
                            my_a[static_cast<std::size_t>(t) * 16u + lane] = sycl::half(0.0f);
                        }
                    }

                    syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::a, 8, 16, syclex::layout::row_major> tA;
                    syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::b, 16, 16, syclex::layout::row_major> tB;
                    syclex::joint_matrix<sycl::sub_group, float, syclex::use::accumulator, 8, 16> tC;
                    syclex::joint_matrix_fill(sg, tC, 0.0f);
                    syclex::joint_matrix_fill(sg, tB, sycl::half(0.0f));
                    const sycl::half* a_base = A_exp + ei * M_z * K;

                    for (std::size_t kt = 0; kt < KT; ++kt) {
                        const std::size_t k0 = kt * 16u;
                        std::uint32_t rem = mask;
                        while (rem) {
                            const int t = sycl::ctz(rem);
                            rem &= rem - 1u;
                            my_a[static_cast<std::size_t>(t) * 16u + lane] = a_base[static_cast<std::size_t>(t) * K + k0 + lane];
                        }
                        sycl::group_barrier(sg);
                        auto pA = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(my_a);
                        syclex::joint_matrix_load(sg, tA, pA, 16);
                        sycl::half col[16];
                        exl3_tile16x16_unpack_col(sg, lane, tr + (kt * NT + nt) * 16u, col);
                        auto wdb = sycl::ext::oneapi::detail::get_wi_data(sg, tB);
                        #pragma unroll
                        for (int r = 0; r < 16; ++r) wdb[r] = col[r];
                        syclex::joint_matrix_mad(sg, tC, tA, tB, tC);
                        sycl::group_barrier(sg);
                    }
                    syclex::joint_matrix<sycl::sub_group, sycl::half, syclex::use::accumulator, 8, 16> tOut;
                    syclex::joint_matrix_copy(sg, tC, tOut);
                    auto pC = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(my_c);
                    syclex::joint_matrix_store(sg, tOut, pC, 16, syclex::layout::row_major);
                    sycl::group_barrier(sg);
                    const std::size_t c_col = nt * 16u + lane;
                    std::uint32_t rem = mask;
                    while (rem) {
                        const int t = sycl::ctz(rem);
                        rem &= rem - 1u;
                        C_exp[(ei * M_z + static_cast<std::size_t>(t)) * N + c_col] =
                            my_c[static_cast<std::size_t>(t) * 16u + lane];
                    }
                }
            };
            h.parallel_for(sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
                           Exl3XmxKernel{A_exp, C_exp, desc, exp_tok_mask, n_exp_dev,
                                         M_z, ne_cap, K, N, KT, NT, m_bits, M, ptr_word_off, sm_a, sm_c});
        });
    };

    // Phase 1b: gate & up XMX trellis projections.
    launch_exl3_xmx_gemm(x_rot_g, buf_fg, embd, ffn, 0);
    launch_exl3_xmx_gemm(x_rot_u, buf_fu, embd, ffn, 4);

    // Phase 1c + 2a fused: WHT128+svh(gate), WHT128+svh(up), SwiGLU -> act, then suh_down + WHT128 -> a_rot_d (in buf_fg).
    {
        const std::size_t n_blk_f = ffn / 128u;
        const std::size_t total_sg = ne_cap * M_z * n_blk_f;
        q.parallel_for(sycl::nd_range<1>(total_sg * 16u, 16u),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t gid = item.get_group(0);
            const std::size_t blk = gid % n_blk_f;
            const std::size_t rem = gid / n_blk_f;
            const std::size_t t = rem % M_z;
            const std::size_t ei = rem / M_z;
            const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
            if (ei >= ne) return;
            const std::uint32_t mask = exp_tok_mask[ei] & m_bits;
            if (!((mask >> static_cast<std::uint32_t>(t)) & 1u)) return;
            const std::uint32_t* d = desc + ei * 16;
            const std::uint32_t qfmt = (d[14] & 3u) != 0 ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
            if (qfmt != 3u) return;
            const auto* svh_g = reinterpret_cast<const sycl::half*>(
                static_cast<std::uint64_t>(d[2]) | (static_cast<std::uint64_t>(d[3]) << 32)) + embd;
            const auto* svh_u = reinterpret_cast<const sycl::half*>(
                static_cast<std::uint64_t>(d[6]) | (static_cast<std::uint64_t>(d[7]) << 32)) + embd;
            const auto* suh_d = reinterpret_cast<const sycl::half*>(
                static_cast<std::uint64_t>(d[10]) | (static_cast<std::uint64_t>(d[11]) << 32));
            const std::size_t sbase = blk * 128u + lane * 8u;
            const std::size_t fbase = (ei * M_z + t) * ffn + sbase;
            float vg[8], vu[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                vg[i] = static_cast<float>(buf_fg[fbase + static_cast<std::size_t>(i)]);
                vu[i] = static_cast<float>(buf_fu[fbase + static_cast<std::size_t>(i)]);
            }
            had_r_128_sg16(sg, lane, vg);
            had_r_128_sg16(sg, lane, vu);
            float va[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float g = vg[i] * static_cast<float>(svh_g[sbase + static_cast<std::size_t>(i)]);
                const float u = vu[i] * static_cast<float>(svh_u[sbase + static_cast<std::size_t>(i)]);
                const float act_v = (g / (1.0f + sycl::exp(-g))) * u;
                buf_act[fbase + static_cast<std::size_t>(i)] = static_cast<sycl::half>(act_v);
                va[i] = act_v * static_cast<float>(suh_d[sbase + static_cast<std::size_t>(i)]);
            }
            had_r_128_sg16(sg, lane, va);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                buf_fg[fbase + static_cast<std::size_t>(i)] = static_cast<sycl::half>(va[i]);
            }
        });
    }

    // Phase 2b: down XMX trellis projection (buf_fg -> d_rot).
    launch_exl3_xmx_gemm(buf_fg, d_rot, ffn, embd, 8);

    // Phase 2c: WHT128+svh(down) + exp_tok_w + deterministic reduce across experts + HC inject add.
    {
        const std::size_t n_blk_e = embd / 128u;
        const std::size_t total_sg = M_z * n_blk_e;
        q.parallel_for(sycl::nd_range<1>(total_sg * 16u, 16u),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t gid = item.get_group(0);
            const std::size_t blk = gid % n_blk_e;
            const std::size_t t = gid / n_blk_e;
            const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
            const std::uint32_t tbit = 1u << static_cast<std::uint32_t>(t);
            const std::size_t sbase = blk * 128u + lane * 8u;
            float acc[8] = {};
            for (std::size_t ei = 0; ei < ne; ++ei) {
                if (!(exp_tok_mask[ei] & tbit)) continue;
                const std::uint32_t* d = desc + ei * 16;
                const std::uint32_t qfmt = (d[14] & 3u) != 0 ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                if (qfmt != 3u) continue;
                const auto* svh_d = reinterpret_cast<const sycl::half*>(
                    static_cast<std::uint64_t>(d[10]) | (static_cast<std::uint64_t>(d[11]) << 32)) + ffn;
                const std::size_t ebase = (ei * M_z + t) * embd + sbase;
                float vd[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) vd[i] = static_cast<float>(d_rot[ebase + static_cast<std::size_t>(i)]);
                had_r_128_sg16(sg, lane, vd);
                const float wt = exp_tok_w[ei * 8 + t];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] += wt * vd[i] * static_cast<float>(svh_d[sbase + static_cast<std::size_t>(i)]);
                }
            }
            for (int s = 0; s < hc; ++s) {
                const float inj = inject[t * static_cast<std::size_t>(hc) + static_cast<std::size_t>(s)];
                const std::size_t off = (t * static_cast<std::size_t>(hc) + static_cast<std::size_t>(s)) * embd + sbase;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    res_hc[off + static_cast<std::size_t>(i)] += acc[i] * inj;
                }
            }
        });
    }
}

void kernel_moe_router_topk_exl3_desc(const float* router_logits,
                                      std::uint32_t* out_desc_dev,
                                      std::uint32_t* out_tok_mask_dev,
                                      float* out_tok_w_dev,
                                      std::uint32_t* out_meta_dev,
                                      std::uint64_t exl3_layer_base,
                                      std::uint64_t exl3_slot_bytes,
                                      std::uint64_t gu_proj_bytes,
                                      std::uint64_t gu_tr_bytes,
                                      std::uint64_t d_tr_bytes,
                                      int M, std::uint32_t n_experts, std::uint32_t n_used) {
    if (!router_logits || !out_desc_dev || !out_tok_mask_dev || !out_tok_w_dev || !out_meta_dev ||
        M <= 0 || M > 8 || n_experts == 0 || n_used == 0 || n_used > 16) return;
    auto& q = get_sycl_queue();
    q.single_task([=]() {
        std::uint32_t uniq_ex[64];
        std::uint32_t uniq_mask[64];
        float uniq_w[64][8];
        std::uint32_t n_uniq = 0;
        for (int t = 0; t < M; ++t) {
            const float* row = router_logits + static_cast<std::size_t>(t) * static_cast<std::size_t>(n_experts);
            float max_l = -1e30f;
            for (std::uint32_t e = 0; e < n_experts; ++e) {
                const float v = row[e];
                if (v > max_l) max_l = v;
            }
            float sum_exp = 0.0f;
            for (std::uint32_t e = 0; e < n_experts; ++e) sum_exp += sycl::exp(row[e] - max_l);
            const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            std::uint32_t top_id[16];
            float top_v[16];
            for (std::uint32_t k = 0; k < n_used; ++k) { top_id[k] = 0u; top_v[k] = -1e30f; }
            for (std::uint32_t e = 0; e < n_experts; ++e) {
                const float v = row[e];
                if (v > top_v[n_used - 1]) {
                    std::uint32_t pos = n_used - 1;
                    while (pos > 0 && v > top_v[pos - 1]) {
                        top_v[pos] = top_v[pos - 1];
                        top_id[pos] = top_id[pos - 1];
                        --pos;
                    }
                    top_v[pos] = v;
                    top_id[pos] = e;
                }
            }
            float w_sum = 0.0f;
            float w_raw[16];
            for (std::uint32_t k = 0; k < n_used; ++k) {
                w_raw[k] = sycl::exp(top_v[k] - max_l) * inv_sum;
                w_sum += w_raw[k];
            }
            const float w_norm = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
            const std::uint32_t tbit = 1u << static_cast<std::uint32_t>(t);
            for (std::uint32_t k = 0; k < n_used; ++k) {
                const std::uint32_t ex = top_id[k];
                const float wt = w_raw[k] * w_norm;
                std::uint32_t found = n_uniq;
                for (std::uint32_t u = 0; u < n_uniq; ++u) {
                    if (uniq_ex[u] == ex) { found = u; break; }
                }
                if (found == n_uniq && n_uniq < 64u) {
                    uniq_ex[n_uniq] = ex;
                    uniq_mask[n_uniq] = 0u;
                    for (int m = 0; m < 8; ++m) uniq_w[n_uniq][m] = 0.0f;
                    ++n_uniq;
                }
                if (found < 64u) {
                    uniq_mask[found] |= tbit;
                    uniq_w[found][t] = wt;
                }
            }
        }
        for (std::uint32_t u = 0; u < n_uniq; ++u) {
            const std::uint64_t sb = exl3_layer_base + static_cast<std::uint64_t>(uniq_ex[u]) * exl3_slot_bytes;
            const std::uint64_t pg = sb;
            const std::uint64_t psg = pg + gu_tr_bytes;
            const std::uint64_t pu = sb + gu_proj_bytes;
            const std::uint64_t psu = pu + gu_tr_bytes;
            const std::uint64_t pd = sb + 2ull * gu_proj_bytes;
            const std::uint64_t psd = pd + d_tr_bytes;
            std::uint32_t* d = out_desc_dev + u * 16u;
            d[0] = static_cast<std::uint32_t>(pg);   d[1] = static_cast<std::uint32_t>(pg >> 32);
            d[2] = static_cast<std::uint32_t>(psg);  d[3] = static_cast<std::uint32_t>(psg >> 32);
            d[4] = static_cast<std::uint32_t>(pu);   d[5] = static_cast<std::uint32_t>(pu >> 32);
            d[6] = static_cast<std::uint32_t>(psu);  d[7] = static_cast<std::uint32_t>(psu >> 32);
            d[8] = static_cast<std::uint32_t>(pd);   d[9] = static_cast<std::uint32_t>(pd >> 32);
            d[10] = static_cast<std::uint32_t>(psd); d[11] = static_cast<std::uint32_t>(psd >> 32);
            d[12] = uniq_ex[u];
            d[13] = 0u;
            d[14] = 3u;
            d[15] = 0u;
            out_tok_mask_dev[u] = uniq_mask[u];
            for (int m = 0; m < 8; ++m) out_tok_w_dev[u * 8u + static_cast<std::size_t>(m)] = uniq_w[u][m];
        }
        out_meta_dev[0] = n_uniq;
        out_meta_dev[1] = 0u;
        out_meta_dev[2] = n_uniq;
        out_meta_dev[3] = static_cast<std::uint32_t>(M);
    });
}

void kernel_moe_exl3_add_shared_q4_hc_f16(const std::uint16_t* x_f16,
                                          const std::uint32_t* sh_gp, const std::uint16_t* sh_gs,
                                          const std::uint32_t* sh_up, const std::uint16_t* sh_us,
                                          const std::uint32_t* sh_dp, const std::uint16_t* sh_ds,
                                          const float* sh_gate_inp,
                                          float* res_hc, const float* inject,
                                          int M, std::size_t embd, std::size_t ffn, int hc) {
    if (M <= 0 || M > 8 || embd == 0 || ffn == 0 || hc <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t M_z = static_cast<std::size_t>(M);
    const std::size_t ng_e = embd / 32u;
    const std::size_t ng_f = ffn / 32u;
    const std::size_t act_bytes = (M_z * ffn * sizeof(sycl::half) + 63u) & ~std::size_t{63};
    auto* sc = static_cast<std::uint8_t*>(get_sycl_scratch(act_bytes + M_z * sizeof(float)));
    auto* act = reinterpret_cast<sycl::half*>(sc);
    auto* sw = reinterpret_cast<float*>(sc + act_bytes);
    const auto* xh = reinterpret_cast<const sycl::half*>(x_f16);
    const auto* gsh = reinterpret_cast<const sycl::half*>(sh_gs);
    const auto* ush = reinterpret_cast<const sycl::half*>(sh_us);
    const auto* dsh = reinterpret_cast<const sycl::half*>(sh_ds);

    if (sh_gate_inp) {
        q.parallel_for(sycl::nd_range<1>(M_z * 16u, 16u),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t t = item.get_group(0);
            const std::size_t lane = sg.get_local_id()[0];
            float s = 0.0f;
            for (std::size_t i = lane; i < embd; i += 16u) {
                s += static_cast<float>(xh[t * embd + i]) * sh_gate_inp[i];
            }
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            if (lane == 0) sw[t] = 1.0f / (1.0f + sycl::exp(-s));
        });
    }
    constexpr std::size_t SG = 16, ROWS_PER_WG = 8;
    q.parallel_for(sycl::nd_range<1>(ceil_div(ffn, ROWS_PER_WG) * SG * ROWS_PER_WG, SG * ROWS_PER_WG),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t r = item.get_group(0) * ROWS_PER_WG + sg.get_group_id()[0];
        if (r >= ffn) return;
        const std::uint32_t* gp = sh_gp + r * ng_e * 4u;
        const std::uint32_t* up = sh_up + r * ng_e * 4u;
        const sycl::half* gs = gsh + r * ng_e;
        const sycl::half* us = ush + r * ng_e;
        float ga[8] = {}, ua[8] = {};
        sycl::half2 wg[16], wu[16];
        for (std::size_t g = lane; g < ng_e; g += SG) {
            bmgq4_unpack32_h2(gp + g * 4u, gs[g], wg);
            bmgq4_unpack32_h2(up + g * 4u, us[g], wu);
            for (int t = 0; t < M; ++t) {
                const sycl::half* xg = xh + static_cast<std::size_t>(t) * embd + g * 32u;
                ga[t] += dot32_q4_h2(wg, xg);
                ua[t] += dot32_q4_h2(wu, xg);
            }
        }
        for (int t = 0; t < M; ++t) {
            const float gv = sycl::reduce_over_group(sg, ga[t], sycl::plus<float>());
            const float uv = sycl::reduce_over_group(sg, ua[t], sycl::plus<float>());
            if (lane == 0) act[static_cast<std::size_t>(t) * ffn + r] =
                static_cast<sycl::half>((gv / (1.0f + sycl::exp(-gv))) * uv);
        }
    });
    q.parallel_for(sycl::nd_range<1>(ceil_div(embd, ROWS_PER_WG) * SG * ROWS_PER_WG, SG * ROWS_PER_WG),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t r = item.get_group(0) * ROWS_PER_WG + sg.get_group_id()[0];
        if (r >= embd) return;
        const std::uint32_t* dp = sh_dp + r * ng_f * 4u;
        const sycl::half* ds = dsh + r * ng_f;
        float da[8] = {};
        sycl::half2 wd[16];
        for (std::size_t g = lane; g < ng_f; g += SG) {
            bmgq4_unpack32_h2(dp + g * 4u, ds[g], wd);
            for (int t = 0; t < M; ++t) {
                da[t] += dot32_q4_h2(wd, act + static_cast<std::size_t>(t) * ffn + g * 32u);
            }
        }
        for (int t = 0; t < M; ++t) {
            const float dv = sycl::reduce_over_group(sg, da[t], sycl::plus<float>());
            if (lane == 0) {
                const float wt = sh_gate_inp ? sw[t] : 1.0f;
                const float val = dv * wt;
                for (int s = 0; s < hc; ++s) {
                    const std::size_t off = (static_cast<std::size_t>(t) * static_cast<std::size_t>(hc) +
                                             static_cast<std::size_t>(s)) * embd + r;
                    res_hc[off] += val * inject[t * hc + s];
                }
            }
        }
    });
}

// ===== Phase E Step A: Raw-layout EXL3 streaming v2 (direct FMA, no SLM) =====
namespace {

inline float exl3_mul1_decode_f32(std::uint32_t w16) {
    const std::uint32_t x = (w16 & 0xFFFFu) * 0x83DCD12Du;
    const std::uint32_t s = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
    const std::uint32_t bsum = (s + (s >> 16)) & 0x3FFu;
    return static_cast<float>(bsum) * 0.00676727294921875f - 3.453125f;
}

inline std::uint32_t exl3_funnel32(std::uint32_t lo, std::uint32_t hi, int sh) {
    return (lo >> sh) | (hi << (32 - sh));
}

inline void exl3_raw_tile_unpack(sycl::sub_group sg, std::size_t lane,
                                 const std::uint32_t* tile,
                                 std::uint32_t& lo0, std::uint32_t& hi0,
                                 std::uint32_t& lo1, std::uint32_t& hi1) {
    const std::uint32_t w_me = tile[lane];
    const std::uint32_t c = static_cast<std::uint32_t>(lane);
    const std::uint32_t i_b = (c & 7u) << 1;
    const std::uint32_t wa = sycl::select_from_group(sg, w_me, (i_b + 15u) & 15u);
    const std::uint32_t wb = sycl::select_from_group(sg, w_me, i_b);
    const std::uint32_t wd = sycl::select_from_group(sg, w_me, (i_b + 1u) & 15u);
    if ((c & 8u) != 0u) {
        lo0 = wb; hi0 = wa; lo1 = wd; hi1 = wb;
    } else {
        lo0 = (wb >> 8) | (wa << 24);
        hi0 = wa >> 8;
        lo1 = (wd >> 8) | (wb << 24);
        hi1 = wb >> 8;
    }
}

inline void exl3_decode_col_f32(std::uint32_t lo0, std::uint32_t hi0,
                                std::uint32_t lo1, std::uint32_t hi1,
                                float w[16]) {
    w[0]  = exl3_mul1_decode_f32(exl3_funnel32(lo0, hi0, 22));
    w[1]  = exl3_mul1_decode_f32(exl3_funnel32(lo0, hi0, 20));
    w[2]  = exl3_mul1_decode_f32(lo0 >> 6);
    w[3]  = exl3_mul1_decode_f32(lo0 >> 4);
    w[4]  = exl3_mul1_decode_f32(exl3_funnel32(lo1, hi1, 22));
    w[5]  = exl3_mul1_decode_f32(exl3_funnel32(lo1, hi1, 20));
    w[6]  = exl3_mul1_decode_f32(lo1 >> 6);
    w[7]  = exl3_mul1_decode_f32(lo1 >> 4);
    w[8]  = exl3_mul1_decode_f32(exl3_funnel32(lo0, hi0, 18));
    w[9]  = exl3_mul1_decode_f32(lo0 >> 16);
    w[10] = exl3_mul1_decode_f32(lo0 >> 2);
    w[11] = exl3_mul1_decode_f32(lo0);
    w[12] = exl3_mul1_decode_f32(exl3_funnel32(lo1, hi1, 18));
    w[13] = exl3_mul1_decode_f32(lo1 >> 16);
    w[14] = exl3_mul1_decode_f32(lo1 >> 2);
    w[15] = exl3_mul1_decode_f32(lo1);
}

inline int exl3_compact_mask(std::uint32_t mask, int tok[8]) {
    int n = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (mask != 0u) {
            tok[i] = sycl::ctz(mask);
            mask &= (mask - 1u);
            ++n;
        } else {
            tok[i] = 0;
        }
    }
    return n;
}

template <int CNT_FIXED>
inline void exl3_gateup_work(sycl::sub_group sg, std::size_t lane,
                             const std::uint32_t* g_tr, const std::uint32_t* u_tr,
                             const sycl::half* x_rot_g, const sycl::half* x_rot_u,
                             const int* tok, int ntoks,
                             std::size_t ei, std::size_t nt,
                             std::size_t K, std::size_t N,
                             std::size_t KT, std::size_t NT,
                             std::size_t kt0, std::size_t kt1,
                             std::size_t M_z, std::size_t ne_cap,
                             int ks, int ksplit,
                             float* yg, float* yu) {
    constexpr int CAP = (CNT_FIXED > 0) ? CNT_FIXED : 8;
    constexpr int KACC = (CNT_FIXED > 0) ? 4 : 2;
    const int n_use = (CNT_FIXED > 0) ? CNT_FIXED : ntoks;
    float accg[CAP][KACC];
    float accu[CAP][KACC];
    #pragma unroll
    for (int i = 0; i < CAP; ++i) {
        #pragma unroll
        for (int a = 0; a < KACC; ++a) { accg[i][a] = 0.0f; accu[i][a] = 0.0f; }
    }
    const std::uint32_t* g_tile = g_tr + nt * 16u;
    const std::uint32_t* u_tile = u_tr + nt * 16u;
    const std::size_t tile_step = NT * 16u;
    for (std::size_t kt = kt0; kt < kt1; ++kt) {
        const std::size_t k0 = kt * 16u;
        {
            std::uint32_t l0, h0, l1, h1;
            exl3_raw_tile_unpack(sg, lane, g_tile + kt * tile_step, l0, h0, l1, h1);
            float w[16];
            exl3_decode_col_f32(l0, h0, l1, h1, w);
            #pragma unroll
            for (int i = 0; i < CAP; ++i) {
                if (CNT_FIXED == 0 && i >= n_use) continue;
                const sycl::half* xp = x_rot_g + (ei * M_z + static_cast<std::size_t>(tok[i])) * K + k0;
                float xv[16];
                #pragma unroll
                for (int r = 0; r < 16; ++r) xv[r] = static_cast<float>(xp[r]);
                #pragma unroll
                for (int r = 0; r < 16; ++r) accg[i][r & (KACC - 1)] += xv[r] * w[r];
            }
        }
        {
            std::uint32_t l0, h0, l1, h1;
            exl3_raw_tile_unpack(sg, lane, u_tile + kt * tile_step, l0, h0, l1, h1);
            float w[16];
            exl3_decode_col_f32(l0, h0, l1, h1, w);
            #pragma unroll
            for (int i = 0; i < CAP; ++i) {
                if (CNT_FIXED == 0 && i >= n_use) continue;
                const sycl::half* xp = x_rot_u + (ei * M_z + static_cast<std::size_t>(tok[i])) * K + k0;
                float xv[16];
                #pragma unroll
                for (int r = 0; r < 16; ++r) xv[r] = static_cast<float>(xp[r]);
                #pragma unroll
                for (int r = 0; r < 16; ++r) accu[i][r & (KACC - 1)] += xv[r] * w[r];
            }
        }
    }
    const std::size_t c = nt * 16u + lane;
    const std::size_t part = (ksplit > 1) ? (static_cast<std::size_t>(ks) * ne_cap * M_z * N) : 0u;
    #pragma unroll
    for (int i = 0; i < CAP; ++i) {
        if (CNT_FIXED == 0 && i >= n_use) continue;
        float sgv = 0.0f, suv = 0.0f;
        #pragma unroll
        for (int a = 0; a < KACC; ++a) { sgv += accg[i][a]; suv += accu[i][a]; }
        const std::size_t o = (ei * M_z + static_cast<std::size_t>(tok[i])) * N + c;
        yg[part + o] = sgv;
        yu[part + o] = suv;
    }
}

template <int CNT_FIXED>
inline void exl3_down_work(sycl::sub_group sg, std::size_t lane,
                           const std::uint32_t* d_tr, const sycl::half* a_rot,
                           const int* tok, int ntoks,
                           std::size_t ei, std::size_t nt,
                           std::size_t K, std::size_t N,
                           std::size_t KT, std::size_t NT,
                           std::size_t M_z, float* out) {
    constexpr int CAP = (CNT_FIXED > 0) ? CNT_FIXED : 8;
    constexpr int KACC = (CNT_FIXED > 0) ? 4 : 2;
    const int n_use = (CNT_FIXED > 0) ? CNT_FIXED : ntoks;
    float acc[CAP][KACC];
    #pragma unroll
    for (int i = 0; i < CAP; ++i) {
        #pragma unroll
        for (int a = 0; a < KACC; ++a) acc[i][a] = 0.0f;
    }
    const std::size_t tile_step = NT * 16u;
    const std::uint32_t* tp = d_tr + nt * 16u;
    for (std::size_t kt = 0; kt < KT; ++kt, tp += tile_step) {
        std::uint32_t l0, h0, l1, h1;
        exl3_raw_tile_unpack(sg, lane, tp, l0, h0, l1, h1);
        float w[16];
        exl3_decode_col_f32(l0, h0, l1, h1, w);
        const std::size_t k0 = kt * 16u;
        #pragma unroll
        for (int i = 0; i < CAP; ++i) {
            if (CNT_FIXED == 0 && i >= n_use) continue;
            const sycl::half* xp = a_rot + (ei * M_z + static_cast<std::size_t>(tok[i])) * K + k0;
            float xv[16];
            #pragma unroll
            for (int r = 0; r < 16; ++r) xv[r] = static_cast<float>(xp[r]);
            #pragma unroll
            for (int r = 0; r < 16; ++r) acc[i][r & (KACC - 1)] += xv[r] * w[r];
        }
    }
    const std::size_t c = nt * 16u + lane;
    #pragma unroll
    for (int i = 0; i < CAP; ++i) {
        if (CNT_FIXED == 0 && i >= n_use) continue;
        float sacc = 0.0f;
        #pragma unroll
        for (int a = 0; a < KACC; ++a) sacc += acc[i][a];
        out[(ei * M_z + static_cast<std::size_t>(tok[i])) * N + c] = sacc;
    }
}

template <int CNT_FIXED>
inline void exl3_pref_gateup_block(sycl::sub_group sg, std::size_t lane,
                                   const std::uint32_t* g_tr, const std::uint32_t* u_tr,
                                   const sycl::half* x_rot_g, const sycl::half* x_rot_u,
                                   std::size_t row0, int cnt,
                                   std::size_t nt, std::size_t K, std::size_t N,
                                   std::size_t KT, std::size_t NT,
                                   float* yg, float* yu) {
    constexpr int CAP = (CNT_FIXED > 0) ? CNT_FIXED : 8;
    constexpr int KACC = (CNT_FIXED > 0) ? 4 : 2;
    const int n_use = (CNT_FIXED > 0) ? CNT_FIXED : cnt;
    float accg[CAP][KACC];
    float accu[CAP][KACC];
    #pragma unroll
    for (int i = 0; i < CAP; ++i) {
        #pragma unroll
        for (int a = 0; a < KACC; ++a) { accg[i][a] = 0.0f; accu[i][a] = 0.0f; }
    }
    const std::size_t tile_step = NT * 16u;
    const std::uint32_t* g_tile = g_tr + nt * 16u;
    const std::uint32_t* u_tile = u_tr + nt * 16u;
    for (std::size_t kt = 0; kt < KT; ++kt) {
        const std::size_t k0 = kt * 16u;
        {
            std::uint32_t l0, h0, l1, h1;
            exl3_raw_tile_unpack(sg, lane, g_tile + kt * tile_step, l0, h0, l1, h1);
            float w[16];
            exl3_decode_col_f32(l0, h0, l1, h1, w);
            #pragma unroll
            for (int i = 0; i < CAP; ++i) {
                if (CNT_FIXED == 0 && i >= n_use) continue;
                const sycl::half* xp = x_rot_g + (row0 + static_cast<std::size_t>(i)) * K + k0;
                float xv[16];
                #pragma unroll
                for (int r = 0; r < 16; ++r) xv[r] = static_cast<float>(xp[r]);
                #pragma unroll
                for (int r = 0; r < 16; ++r) accg[i][r & (KACC - 1)] += xv[r] * w[r];
            }
        }
        {
            std::uint32_t l0, h0, l1, h1;
            exl3_raw_tile_unpack(sg, lane, u_tile + kt * tile_step, l0, h0, l1, h1);
            float w[16];
            exl3_decode_col_f32(l0, h0, l1, h1, w);
            #pragma unroll
            for (int i = 0; i < CAP; ++i) {
                if (CNT_FIXED == 0 && i >= n_use) continue;
                const sycl::half* xp = x_rot_u + (row0 + static_cast<std::size_t>(i)) * K + k0;
                float xv[16];
                #pragma unroll
                for (int r = 0; r < 16; ++r) xv[r] = static_cast<float>(xp[r]);
                #pragma unroll
                for (int r = 0; r < 16; ++r) accu[i][r & (KACC - 1)] += xv[r] * w[r];
            }
        }
    }
    const std::size_t c = nt * 16u + lane;
    #pragma unroll
    for (int i = 0; i < CAP; ++i) {
        if (CNT_FIXED == 0 && i >= n_use) continue;
        float sgv = 0.0f, suv = 0.0f;
        #pragma unroll
        for (int a = 0; a < KACC; ++a) { sgv += accg[i][a]; suv += accu[i][a]; }
        const std::size_t o = (row0 + static_cast<std::size_t>(i)) * N + c;
        yg[o] = sgv;
        yu[o] = suv;
    }
}

template <int CNT_FIXED>
inline void exl3_pref_down_block(sycl::sub_group sg, std::size_t lane,
                                 const std::uint32_t* d_tr, const sycl::half* a_rot,
                                 std::size_t row0, int cnt, std::size_t nt,
                                 std::size_t K, std::size_t N,
                                 std::size_t KT, std::size_t NT, float* out) {
    constexpr int CAP = (CNT_FIXED > 0) ? CNT_FIXED : 8;
    constexpr int KACC = (CNT_FIXED > 0) ? 4 : 2;
    const int n_use = (CNT_FIXED > 0) ? CNT_FIXED : cnt;
    float acc[CAP][KACC];
    #pragma unroll
    for (int i = 0; i < CAP; ++i) {
        #pragma unroll
        for (int a = 0; a < KACC; ++a) acc[i][a] = 0.0f;
    }
    const std::size_t tile_step = NT * 16u;
    const std::uint32_t* tp = d_tr + nt * 16u;
    for (std::size_t kt = 0; kt < KT; ++kt, tp += tile_step) {
        std::uint32_t l0, h0, l1, h1;
        exl3_raw_tile_unpack(sg, lane, tp, l0, h0, l1, h1);
        float w[16];
        exl3_decode_col_f32(l0, h0, l1, h1, w);
        const std::size_t k0 = kt * 16u;
        #pragma unroll
        for (int i = 0; i < CAP; ++i) {
            if (CNT_FIXED == 0 && i >= n_use) continue;
            const sycl::half* xp = a_rot + (row0 + static_cast<std::size_t>(i)) * K + k0;
            float xv[16];
            #pragma unroll
            for (int r = 0; r < 16; ++r) xv[r] = static_cast<float>(xp[r]);
            #pragma unroll
            for (int r = 0; r < 16; ++r) acc[i][r & (KACC - 1)] += xv[r] * w[r];
        }
    }
    const std::size_t c = nt * 16u + lane;
    #pragma unroll
    for (int i = 0; i < CAP; ++i) {
        if (CNT_FIXED == 0 && i >= n_use) continue;
        float sacc = 0.0f;
        #pragma unroll
        for (int a = 0; a < KACC; ++a) sacc += acc[i][a];
        out[(row0 + static_cast<std::size_t>(i)) * N + c] = sacc;
    }
}

} // namespace

void kernel_moe_exl3_stream_hc_f16(const std::uint16_t* x_f16,
                                   const std::uint32_t* desc,
                                   const std::uint32_t* exp_tok_mask,
                                   const float* exp_tok_w,
                                   const std::uint32_t* n_exp_dev,
                                   float* res_hc,
                                   const float* inject,
                                   int M, std::size_t max_exp,
                                   std::size_t embd, std::size_t ffn, int hc) {
    if (M <= 0 || M > 8 || max_exp == 0 || (embd % 128) != 0 || (ffn % 128) != 0 || hc <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t M_z = static_cast<std::size_t>(M);
    const std::size_t ne_cap = max_exp;
    auto aln = [](std::size_t n) { return (n + 63u) & ~std::size_t{63}; };
    const std::size_t e_bytes = aln(ne_cap * M_z * embd * sizeof(sycl::half));
    const std::size_t f_bytes = aln(ne_cap * M_z * ffn * sizeof(sycl::half));
    const int ksplit = (M <= 2) ? 4 : 1;
    const std::size_t y_bytes = static_cast<std::size_t>(ksplit) * 2u * f_bytes;
    const std::size_t total_sc = 2u * e_bytes + 2u * y_bytes + f_bytes + 2u * e_bytes;
    auto* sc_base = static_cast<std::uint8_t*>(get_sycl_scratch(total_sc));
    auto* x_rot_g = reinterpret_cast<sycl::half*>(sc_base);
    auto* x_rot_u = reinterpret_cast<sycl::half*>(sc_base + e_bytes);
    auto* yg_f32 = reinterpret_cast<float*>(sc_base + 2u * e_bytes);
    auto* yu_f32 = reinterpret_cast<float*>(sc_base + 2u * e_bytes + y_bytes);
    auto* a_rot_d = reinterpret_cast<sycl::half*>(sc_base + 2u * e_bytes + 2u * y_bytes);
    auto* d_f32 = reinterpret_cast<float*>(sc_base + 2u * e_bytes + 2u * y_bytes + f_bytes);
    const auto* xh = reinterpret_cast<const sycl::half*>(x_f16);
    const std::uint32_t m_bits = (M >= 32) ? 0xFFFFFFFFu : ((1u << M) - 1u);

    // Phase 1a: Pre-transform active tokens x * suh_gate/up -> WHT128 into x_rot_g, x_rot_u.
    {
        const std::size_t n_blk_e = embd / 128u;
        const std::size_t total_sg = ne_cap * M_z * n_blk_e;
        if (total_sg > 0) {
            q.parallel_for(sycl::nd_range<1>(ceil_div(total_sg, 8u) * 128u, 128u),
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                const std::size_t gid = item.get_group(0) * 8u + sg.get_group_id()[0];
                if (gid >= total_sg) return;
                const std::size_t lane = sg.get_local_id()[0];
                const std::size_t blk = gid % n_blk_e;
                const std::size_t rem = gid / n_blk_e;
                const std::size_t t = rem % M_z;
                const std::size_t ei = rem / M_z;
                const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
                if (ei >= ne) return;
                const std::uint32_t mask = exp_tok_mask[ei] & m_bits;
                if (!((mask >> static_cast<std::uint32_t>(t)) & 1u)) return;
                const std::uint32_t* d = desc + ei * 16u;
                const std::uint32_t qfmt = (d[14] & 3u) != 0u ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                if (qfmt != 3u) return;
                const auto* suh_g = reinterpret_cast<const sycl::half*>(
                    static_cast<std::uint64_t>(d[2]) | (static_cast<std::uint64_t>(d[3]) << 32));
                const auto* suh_u = reinterpret_cast<const sycl::half*>(
                    static_cast<std::uint64_t>(d[6]) | (static_cast<std::uint64_t>(d[7]) << 32));
                const std::size_t sbase = blk * 128u + lane * 8u;
                const std::size_t xbase = t * embd + sbase;
                const std::size_t obase = (ei * M_z + t) * embd + sbase;
                float vg[8], vu[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float xv = static_cast<float>(xh[xbase + static_cast<std::size_t>(i)]);
                    vg[i] = xv * static_cast<float>(suh_g[sbase + static_cast<std::size_t>(i)]);
                    vu[i] = xv * static_cast<float>(suh_u[sbase + static_cast<std::size_t>(i)]);
                }
                had_r_128_sg16(sg, lane, vg);
                had_r_128_sg16(sg, lane, vu);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    x_rot_g[obase + static_cast<std::size_t>(i)] = static_cast<sycl::half>(vg[i]);
                    x_rot_u[obase + static_cast<std::size_t>(i)] = static_cast<sycl::half>(vu[i]);
                }
            });
        }
    }

    // Phase 1b: fused gate+up raw-layout streaming direct-FMA projection.
    {
        const std::size_t NT = ffn / 16u;
        const std::size_t KT = embd / 16u;
        const std::size_t total_sg = ne_cap * NT * static_cast<std::size_t>(ksplit);
        if (total_sg > 0) {
            q.parallel_for(sycl::nd_range<1>(ceil_div(total_sg, 8u) * 128u, 128u),
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                const std::size_t lane = sg.get_local_id()[0];
                const std::size_t gid = item.get_group(0) * 8u + sg.get_group_id()[0];
                if (gid >= total_sg) return;
                const std::size_t ks = gid % static_cast<std::size_t>(ksplit);
                const std::size_t itemidx = gid / static_cast<std::size_t>(ksplit);
                const std::size_t ei = itemidx / NT;
                const std::size_t nt = itemidx % NT;
                const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
                if (ei >= ne) return;
                const std::uint32_t mask = exp_tok_mask[ei] & m_bits;
                if (mask == 0u) return;
                const std::uint32_t* d = desc + ei * 16u;
                const std::uint32_t qfmt = (d[14] & 3u) != 0u ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                if (qfmt != 3u) return;
                const std::uint64_t pg = static_cast<std::uint64_t>(d[0]) |
                                         (static_cast<std::uint64_t>(d[1]) << 32);
                const std::uint64_t pu = static_cast<std::uint64_t>(d[4]) |
                                         (static_cast<std::uint64_t>(d[5]) << 32);
                const auto* g_tr = reinterpret_cast<const std::uint32_t*>(pg);
                const auto* u_tr = reinterpret_cast<const std::uint32_t*>(pu);
                int tok[8];
                const int ntoks = exl3_compact_mask(mask, tok);
                const std::size_t kt0 = (KT * ks) / static_cast<std::size_t>(ksplit);
                const std::size_t kt1 = (KT * (ks + 1u)) / static_cast<std::size_t>(ksplit);
                if (ntoks == 1) {
                    exl3_gateup_work<1>(sg, lane, g_tr, u_tr, x_rot_g, x_rot_u, tok, ntoks,
                                        ei, nt, embd, ffn, KT, NT, kt0, kt1, M_z, ne_cap,
                                        static_cast<int>(ks), ksplit, yg_f32, yu_f32);
                } else if (ntoks == 2) {
                    exl3_gateup_work<2>(sg, lane, g_tr, u_tr, x_rot_g, x_rot_u, tok, ntoks,
                                        ei, nt, embd, ffn, KT, NT, kt0, kt1, M_z, ne_cap,
                                        static_cast<int>(ks), ksplit, yg_f32, yu_f32);
                } else {
                    exl3_gateup_work<0>(sg, lane, g_tr, u_tr, x_rot_g, x_rot_u, tok, ntoks,
                                        ei, nt, embd, ffn, KT, NT, kt0, kt1, M_z, ne_cap,
                                        static_cast<int>(ks), ksplit, yg_f32, yu_f32);
                }
            });
        }
    }

    // Phase 1c + 2a fused: WHT128+svh(gate), WHT128+svh(up), SwiGLU -> suh_down + WHT128 -> a_rot_d.
    {
        const std::size_t n_blk_f = ffn / 128u;
        const std::size_t total_sg = ne_cap * M_z * n_blk_f;
        const std::size_t y_part = (ksplit > 1) ? (ne_cap * M_z * ffn) : 0u;
        if (total_sg > 0) {
            q.parallel_for(sycl::nd_range<1>(ceil_div(total_sg, 8u) * 128u, 128u),
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                const std::size_t lane = sg.get_local_id()[0];
                const std::size_t gid = item.get_group(0) * 8u + sg.get_group_id()[0];
                if (gid >= total_sg) return;
                const std::size_t blk = gid % n_blk_f;
                const std::size_t rem = gid / n_blk_f;
                const std::size_t t = rem % M_z;
                const std::size_t ei = rem / M_z;
                const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
                if (ei >= ne) return;
                const std::uint32_t mask = exp_tok_mask[ei] & m_bits;
                if (!((mask >> static_cast<std::uint32_t>(t)) & 1u)) return;
                const std::uint32_t* d = desc + ei * 16u;
                const std::uint32_t qfmt = (d[14] & 3u) != 0u ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                if (qfmt != 3u) return;
                const auto* svh_g = reinterpret_cast<const sycl::half*>(
                    static_cast<std::uint64_t>(d[2]) | (static_cast<std::uint64_t>(d[3]) << 32)) + embd;
                const auto* svh_u = reinterpret_cast<const sycl::half*>(
                    static_cast<std::uint64_t>(d[6]) | (static_cast<std::uint64_t>(d[7]) << 32)) + embd;
                const auto* suh_d = reinterpret_cast<const sycl::half*>(
                    static_cast<std::uint64_t>(d[10]) | (static_cast<std::uint64_t>(d[11]) << 32));
                const std::size_t sbase = blk * 128u + lane * 8u;
                const std::size_t fbase = (ei * M_z + t) * ffn + sbase;
                float vg[8], vu[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float gv = yg_f32[fbase + static_cast<std::size_t>(i)];
                    float uv = yu_f32[fbase + static_cast<std::size_t>(i)];
                    for (int ksx = 1; ksx < ksplit; ++ksx) {
                        const std::size_t yoff = static_cast<std::size_t>(ksx) * y_part + fbase + static_cast<std::size_t>(i);
                        gv += yg_f32[yoff];
                        uv += yu_f32[yoff];
                    }
                    vg[i] = gv;
                    vu[i] = uv;
                }
                had_r_128_sg16(sg, lane, vg);
                had_r_128_sg16(sg, lane, vu);
                float va[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float g = vg[i] * static_cast<float>(svh_g[sbase + static_cast<std::size_t>(i)]);
                    const float u = vu[i] * static_cast<float>(svh_u[sbase + static_cast<std::size_t>(i)]);
                    const float act_v = (g / (1.0f + sycl::exp(-g))) * u;
                    va[i] = act_v * static_cast<float>(suh_d[sbase + static_cast<std::size_t>(i)]);
                }
                had_r_128_sg16(sg, lane, va);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    a_rot_d[fbase + static_cast<std::size_t>(i)] = static_cast<sycl::half>(va[i]);
                }
            });
        }
    }

    // Phase 2b: down raw-layout streaming direct-FMA projection (a_rot_d -> d_f32).
    {
        const std::size_t NT = embd / 16u;
        const std::size_t KT = ffn / 16u;
        const std::size_t total_sg = ne_cap * NT;
        if (total_sg > 0) {
            q.parallel_for(sycl::nd_range<1>(ceil_div(total_sg, 8u) * 128u, 128u),
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                const std::size_t lane = sg.get_local_id()[0];
                const std::size_t gid = item.get_group(0) * 8u + sg.get_group_id()[0];
                if (gid >= total_sg) return;
                const std::size_t ei = gid / NT;
                const std::size_t nt = gid % NT;
                const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
                if (ei >= ne) return;
                const std::uint32_t mask = exp_tok_mask[ei] & m_bits;
                if (mask == 0u) return;
                const std::uint32_t* d = desc + ei * 16u;
                const std::uint32_t qfmt = (d[14] & 3u) != 0u ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                if (qfmt != 3u) return;
                const std::uint64_t pd = static_cast<std::uint64_t>(d[8]) |
                                         (static_cast<std::uint64_t>(d[9]) << 32);
                const auto* d_tr = reinterpret_cast<const std::uint32_t*>(pd);
                int tok[8];
                const int ntoks = exl3_compact_mask(mask, tok);
                if (ntoks == 1) {
                    exl3_down_work<1>(sg, lane, d_tr, a_rot_d, tok, ntoks, ei, nt, ffn, embd,
                                      KT, NT, M_z, d_f32);
                } else if (ntoks == 2) {
                    exl3_down_work<2>(sg, lane, d_tr, a_rot_d, tok, ntoks, ei, nt, ffn, embd,
                                      KT, NT, M_z, d_f32);
                } else {
                    exl3_down_work<0>(sg, lane, d_tr, a_rot_d, tok, ntoks, ei, nt, ffn, embd,
                                      KT, NT, M_z, d_f32);
                }
            });
        }
    }

    // Phase 2c: WHT128+svh(down) + exp_tok_w + deterministic reduce across experts + HC inject add.
    {
        const std::size_t n_blk_e = embd / 128u;
        const std::size_t total_sg = M_z * n_blk_e;
        if (total_sg > 0) {
            q.parallel_for(sycl::nd_range<1>(ceil_div(total_sg, 8u) * 128u, 128u),
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                const std::size_t lane = sg.get_local_id()[0];
                const std::size_t gid = item.get_group(0) * 8u + sg.get_group_id()[0];
                if (gid >= total_sg) return;
                const std::size_t blk = gid % n_blk_e;
                const std::size_t t = gid / n_blk_e;
                const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
                const std::uint32_t tbit = 1u << static_cast<std::uint32_t>(t);
                const std::size_t sbase = blk * 128u + lane * 8u;
                float acc[8] = {};
                for (std::size_t ei = 0; ei < ne; ++ei) {
                    if (!(exp_tok_mask[ei] & tbit)) continue;
                    const std::uint32_t* d = desc + ei * 16u;
                    const std::uint32_t qfmt = (d[14] & 3u) != 0u ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                    if (qfmt != 3u) continue;
                    const auto* svh_d = reinterpret_cast<const sycl::half*>(
                        static_cast<std::uint64_t>(d[10]) | (static_cast<std::uint64_t>(d[11]) << 32)) + ffn;
                    const std::size_t ebase = (ei * M_z + t) * embd + sbase;
                    float vd[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) vd[i] = d_f32[ebase + static_cast<std::size_t>(i)];
                    had_r_128_sg16(sg, lane, vd);
                    const float wt = exp_tok_w[ei * 8u + t];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[i] += wt * vd[i] * static_cast<float>(svh_d[sbase + static_cast<std::size_t>(i)]);
                    }
                }
                for (int s = 0; s < hc; ++s) {
                    const float inj = inject[t * static_cast<std::size_t>(hc) + static_cast<std::size_t>(s)];
                    const std::size_t off = (t * static_cast<std::size_t>(hc) + static_cast<std::size_t>(s)) * embd + sbase;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        res_hc[off + static_cast<std::size_t>(i)] += acc[i] * inj;
                    }
                }
            });
        }
    }
}

namespace {

template <int NUSE>
inline void exl3_router_topk_token(const float* vals, std::uint32_t n_experts, float lmax, float inv_sum,
                                   std::uint32_t* out_ids, float* out_wt) {
    float tv[NUSE];
    std::uint32_t ti[NUSE];
    #pragma unroll
    for (int k = 0; k < NUSE; ++k) { tv[k] = -1e30f; ti[k] = 0u; }
    for (std::uint32_t e = 0; e < n_experts; ++e) {
        const float v = vals[e];
        if (v > tv[NUSE - 1]) {
            int pos = NUSE - 1;
            while (pos > 0 && v > tv[pos - 1]) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = v;
            ti[pos] = e;
        }
    }
    float wr[NUSE];
    float w_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < NUSE; ++k) {
        wr[k] = sycl::exp(tv[k] - lmax) * inv_sum;
        w_sum += wr[k];
    }
    const float w_norm = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
    #pragma unroll
    for (int k = 0; k < NUSE; ++k) {
        out_ids[k] = ti[k];
        out_wt[k] = wr[k] * w_norm;
    }
}

inline void exl3_router_topk_token_generic(const float* vals, std::uint32_t n_experts, std::uint32_t n_used,
                                           float lmax, float inv_sum,
                                           std::uint32_t* out_ids, float* out_wt) {
    for (std::uint32_t k = 0; k < n_used; ++k) { out_ids[k] = 0u; out_wt[k] = -1e30f; }
    for (std::uint32_t e = 0; e < n_experts; ++e) {
        const float v = vals[e];
        if (v > out_wt[n_used - 1]) {
            std::uint32_t pos = n_used - 1;
            while (pos > 0 && v > out_wt[pos - 1]) {
                out_wt[pos] = out_wt[pos - 1];
                out_ids[pos] = out_ids[pos - 1];
                --pos;
            }
            out_wt[pos] = v;
            out_ids[pos] = e;
        }
    }
    float w_sum = 0.0f;
    for (std::uint32_t k = 0; k < n_used; ++k) {
        out_wt[k] = sycl::exp(out_wt[k] - lmax) * inv_sum;
        w_sum += out_wt[k];
    }
    const float w_norm = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
    for (std::uint32_t k = 0; k < n_used; ++k) out_wt[k] *= w_norm;
}

} // namespace

void kernel_moe_router_topk_exl3_desc_par(const float* router_logits,
                                          std::uint32_t* out_desc_dev,
                                          std::uint32_t* out_tok_mask_dev,
                                          float* out_tok_w_dev,
                                          std::uint32_t* out_meta_dev,
                                          std::uint64_t exl3_layer_base,
                                          std::uint64_t exl3_slot_bytes,
                                          std::uint64_t gu_proj_bytes,
                                          std::uint64_t gu_tr_bytes,
                                          std::uint64_t d_tr_bytes,
                                          int M, std::uint32_t n_experts, std::uint32_t n_used) {
    if (!router_logits || !out_desc_dev || !out_tok_mask_dev || !out_tok_w_dev || !out_meta_dev ||
        M <= 0 || M > 8 || n_experts == 0 || n_experts > 256u || n_used == 0 || n_used > 16u) return;
    auto& q = get_sycl_queue();
    const int M_z = M;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_vals(8u * 256u, h);
        sycl::local_accessor<float, 1> sm_exp(8u * 256u, h);
        sycl::local_accessor<std::uint32_t, 1> sm_ids(8u * 16u, h);
        sycl::local_accessor<float, 1> sm_wts(8u * 16u, h);
        sycl::local_accessor<std::uint32_t, 1> sm_uniq_ex(64u, h);
        sycl::local_accessor<std::uint32_t, 1> sm_uniq_mask(64u, h);
        sycl::local_accessor<float, 1> sm_uniq_w(64u * 8u, h);
        sycl::local_accessor<std::uint32_t, 1> sm_nuniq(1u, h);
        h.parallel_for(sycl::nd_range<1>(128u, 128u),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t tid = item.get_local_id(0);
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t t = sg.get_group_id()[0];
            const float* vals_base = sm_vals.get_multi_ptr<sycl::access::decorated::no>().get();
            const float* exp_base = sm_exp.get_multi_ptr<sycl::access::decorated::no>().get();
            std::uint32_t* ids_base = sm_ids.get_multi_ptr<sycl::access::decorated::no>().get();
            float* wts_base = sm_wts.get_multi_ptr<sycl::access::decorated::no>().get();
            float lmax = -1e30f;
            if (static_cast<int>(t) < M_z) {
                const float* row = router_logits + t * static_cast<std::size_t>(n_experts);
                float lv = -1e30f;
                for (std::uint32_t e = static_cast<std::uint32_t>(lane); e < n_experts; e += 16u) {
                    const float v = row[e];
                    sm_vals[t * 256u + static_cast<std::size_t>(e)] = v;
                    if (v > lv) lv = v;
                }
                lv = sycl::reduce_over_group(sg, lv, sycl::maximum<float>());
                lmax = lv;
                for (std::uint32_t e = static_cast<std::uint32_t>(lane); e < n_experts; e += 16u) {
                    const float v = sm_vals[t * 256u + static_cast<std::size_t>(e)];
                    sm_exp[t * 256u + static_cast<std::size_t>(e)] = sycl::exp(v - lv);
                }
            }
            item.barrier(sycl::access::fence_space::local_space);
            if (static_cast<int>(t) < M_z && lane == 0) {
                float sum_exp = 0.0f;
                for (std::uint32_t e = 0; e < n_experts; ++e) {
                    sum_exp += sm_exp[t * 256u + static_cast<std::size_t>(e)];
                }
                const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
                const float* vals_t = vals_base + t * 256u;
                std::uint32_t* ids_t = ids_base + t * 16u;
                float* wts_t = wts_base + t * 16u;
                if (n_used == 8u) {
                    exl3_router_topk_token<8>(vals_t, n_experts, lmax, inv_sum, ids_t, wts_t);
                } else {
                    exl3_router_topk_token_generic(vals_t, n_experts, n_used, lmax, inv_sum, ids_t, wts_t);
                }
            }
            item.barrier(sycl::access::fence_space::local_space);
            if (tid == 0) {
                std::uint32_t n_uniq = 0u;
                for (int tt = 0; tt < M_z; ++tt) {
                    const std::uint32_t tbit = 1u << static_cast<std::uint32_t>(tt);
                    for (std::uint32_t k = 0; k < n_used; ++k) {
                        const std::uint32_t ex = sm_ids[static_cast<std::size_t>(tt) * 16u + static_cast<std::size_t>(k)];
                        const float wt = sm_wts[static_cast<std::size_t>(tt) * 16u + static_cast<std::size_t>(k)];
                        std::uint32_t found = n_uniq;
                        for (std::uint32_t u = 0; u < n_uniq; ++u) {
                            if (sm_uniq_ex[static_cast<std::size_t>(u)] == ex) { found = u; break; }
                        }
                        if (found == n_uniq && n_uniq < 64u) {
                            sm_uniq_ex[static_cast<std::size_t>(n_uniq)] = ex;
                            sm_uniq_mask[static_cast<std::size_t>(n_uniq)] = 0u;
                            for (int m = 0; m < 8; ++m) {
                                sm_uniq_w[static_cast<std::size_t>(n_uniq) * 8u + static_cast<std::size_t>(m)] = 0.0f;
                            }
                            ++n_uniq;
                        }
                        if (found < 64u) {
                            sm_uniq_mask[static_cast<std::size_t>(found)] |= tbit;
                            sm_uniq_w[static_cast<std::size_t>(found) * 8u + static_cast<std::size_t>(tt)] = wt;
                        }
                    }
                }
                sm_nuniq[0] = n_uniq;
            }
            item.barrier(sycl::access::fence_space::local_space);
            if (tid < 64u && tid < static_cast<std::size_t>(sm_nuniq[0])) {
                const std::size_t u = tid;
                const std::uint32_t ex = sm_uniq_ex[u];
                const std::uint64_t sb = exl3_layer_base + static_cast<std::uint64_t>(ex) * exl3_slot_bytes;
                const std::uint64_t pg = sb;
                const std::uint64_t psg = pg + gu_tr_bytes;
                const std::uint64_t pu = sb + gu_proj_bytes;
                const std::uint64_t psu = pu + gu_tr_bytes;
                const std::uint64_t pd = sb + 2ull * gu_proj_bytes;
                const std::uint64_t psd = pd + d_tr_bytes;
                std::uint32_t* d = out_desc_dev + u * 16u;
                d[0] = static_cast<std::uint32_t>(pg);   d[1] = static_cast<std::uint32_t>(pg >> 32);
                d[2] = static_cast<std::uint32_t>(psg);  d[3] = static_cast<std::uint32_t>(psg >> 32);
                d[4] = static_cast<std::uint32_t>(pu);   d[5] = static_cast<std::uint32_t>(pu >> 32);
                d[6] = static_cast<std::uint32_t>(psu);  d[7] = static_cast<std::uint32_t>(psu >> 32);
                d[8] = static_cast<std::uint32_t>(pd);   d[9] = static_cast<std::uint32_t>(pd >> 32);
                d[10] = static_cast<std::uint32_t>(psd); d[11] = static_cast<std::uint32_t>(psd >> 32);
                d[12] = ex;
                d[13] = 0u;
                d[14] = 3u;
                d[15] = 0u;
                out_tok_mask_dev[u] = sm_uniq_mask[u];
                for (int m = 0; m < 8; ++m) {
                    out_tok_w_dev[u * 8u + static_cast<std::size_t>(m)] =
                        sm_uniq_w[u * 8u + static_cast<std::size_t>(m)];
                }
            }
            if (tid == 0) {
                const std::uint32_t nu = sm_nuniq[0];
                out_meta_dev[0] = nu;
                out_meta_dev[1] = 0u;
                out_meta_dev[2] = nu;
                out_meta_dev[3] = static_cast<std::uint32_t>(M_z);
            }
        });
    });
}

// ===== Prefill batched EXL3 streaming kernels (5 launches per layer) =====
void kernel_exl3_pref_xrot_f16(const std::uint16_t* x_f16,
                               const std::int32_t* row_tok, const std::int32_t* row_ex,
                               std::uint64_t layer_base, std::uint64_t slot_bytes,
                               std::uint64_t gu_proj_bytes, std::uint64_t gu_tr_bytes,
                               std::uint16_t* x_rot_g, std::uint16_t* x_rot_u,
                               std::size_t n_rows, std::size_t embd) {
    if (!x_f16 || !row_tok || !row_ex || !x_rot_g || !x_rot_u || n_rows == 0 || (embd % 128) != 0) return;
    auto& q = get_sycl_queue();
    const std::size_t n_blk = embd / 128u;
    const std::size_t total_sg = n_rows * n_blk;
    const auto* xh = reinterpret_cast<const sycl::half*>(x_f16);
    auto* og = reinterpret_cast<sycl::half*>(x_rot_g);
    auto* ou = reinterpret_cast<sycl::half*>(x_rot_u);
    q.parallel_for(sycl::nd_range<1>(ceil_div(total_sg, 8u) * 128u, 128u),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t gid = item.get_group(0) * 8u + sg.get_group_id()[0];
        if (gid >= total_sg) return;
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t blk = gid % n_blk;
        const std::size_t row = gid / n_blk;
        const std::int32_t tok = row_tok[row];
        const std::int32_t ex = row_ex[row];
        const std::uint8_t* slot = reinterpret_cast<const std::uint8_t*>(
            layer_base + static_cast<std::uint64_t>(ex) * slot_bytes);
        const auto* suh_g = reinterpret_cast<const sycl::half*>(slot + gu_tr_bytes);
        const auto* suh_u = reinterpret_cast<const sycl::half*>(slot + gu_proj_bytes + gu_tr_bytes);
        const std::size_t sbase = blk * 128u + lane * 8u;
        const std::size_t xbase = static_cast<std::size_t>(tok) * embd + sbase;
        float vg[8], vu[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float xv = static_cast<float>(xh[xbase + static_cast<std::size_t>(i)]);
            vg[i] = xv * static_cast<float>(suh_g[sbase + static_cast<std::size_t>(i)]);
            vu[i] = xv * static_cast<float>(suh_u[sbase + static_cast<std::size_t>(i)]);
        }
        had_r_128_sg16(sg, lane, vg);
        had_r_128_sg16(sg, lane, vu);
        const std::size_t obase = row * embd + sbase;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            og[obase + static_cast<std::size_t>(i)] = static_cast<sycl::half>(vg[i]);
            ou[obase + static_cast<std::size_t>(i)] = static_cast<sycl::half>(vu[i]);
        }
    });
}

void kernel_exl3_pref_gateup_stream_f32(const std::uint32_t* blocks,
                                        const std::uint16_t* x_rot_g, const std::uint16_t* x_rot_u,
                                        std::uint64_t layer_base, std::uint64_t slot_bytes,
                                        std::uint64_t gu_proj_bytes,
                                        float* yg, float* yu,
                                        std::size_t n_blocks, std::size_t embd, std::size_t ffn) {
    if (!blocks || !x_rot_g || !x_rot_u || !yg || !yu || n_blocks == 0 ||
        (embd % 16) != 0 || (ffn % 16) != 0) return;
    auto& q = get_sycl_queue();
    const std::size_t NT = ffn / 16u;
    const std::size_t KT = embd / 16u;
    const std::size_t total_sg = n_blocks * NT;
    const auto* xg = reinterpret_cast<const sycl::half*>(x_rot_g);
    const auto* xu = reinterpret_cast<const sycl::half*>(x_rot_u);
    q.parallel_for(sycl::nd_range<1>(ceil_div(total_sg, 8u) * 128u, 128u),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t gid = item.get_group(0) * 8u + sg.get_group_id()[0];
        if (gid >= total_sg) return;
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t bi = gid / NT;
        const std::size_t nt = gid % NT;
        const std::uint32_t ex = blocks[bi * 4u + 0u];
        const std::size_t row0 = blocks[bi * 4u + 1u];
        const int cnt = static_cast<int>(blocks[bi * 4u + 2u]);
        const std::uint8_t* slot = reinterpret_cast<const std::uint8_t*>(
            layer_base + static_cast<std::uint64_t>(ex) * slot_bytes);
        const auto* g_tr = reinterpret_cast<const std::uint32_t*>(slot);
        const auto* u_tr = reinterpret_cast<const std::uint32_t*>(slot + gu_proj_bytes);
        switch (cnt) {
            case 1: exl3_pref_gateup_block<1>(sg, lane, g_tr, u_tr, xg, xu, row0, cnt, nt, embd, ffn, KT, NT, yg, yu); break;
            case 2: exl3_pref_gateup_block<2>(sg, lane, g_tr, u_tr, xg, xu, row0, cnt, nt, embd, ffn, KT, NT, yg, yu); break;
            case 3: exl3_pref_gateup_block<3>(sg, lane, g_tr, u_tr, xg, xu, row0, cnt, nt, embd, ffn, KT, NT, yg, yu); break;
            case 4: exl3_pref_gateup_block<4>(sg, lane, g_tr, u_tr, xg, xu, row0, cnt, nt, embd, ffn, KT, NT, yg, yu); break;
            case 5: exl3_pref_gateup_block<5>(sg, lane, g_tr, u_tr, xg, xu, row0, cnt, nt, embd, ffn, KT, NT, yg, yu); break;
            case 6: exl3_pref_gateup_block<6>(sg, lane, g_tr, u_tr, xg, xu, row0, cnt, nt, embd, ffn, KT, NT, yg, yu); break;
            case 7: exl3_pref_gateup_block<7>(sg, lane, g_tr, u_tr, xg, xu, row0, cnt, nt, embd, ffn, KT, NT, yg, yu); break;
            case 8: exl3_pref_gateup_block<8>(sg, lane, g_tr, u_tr, xg, xu, row0, cnt, nt, embd, ffn, KT, NT, yg, yu); break;
            default: exl3_pref_gateup_block<0>(sg, lane, g_tr, u_tr, xg, xu, row0, cnt, nt, embd, ffn, KT, NT, yg, yu); break;
        }
    });
}

void kernel_exl3_pref_swiglu_dprep_f16(const float* yg, const float* yu,
                                       const std::int32_t* row_ex,
                                       std::uint64_t layer_base, std::uint64_t slot_bytes,
                                       std::uint64_t gu_proj_bytes, std::uint64_t gu_tr_bytes,
                                       std::uint64_t d_tr_bytes,
                                       std::uint16_t* a_rot_d,
                                       std::size_t n_rows, std::size_t embd, std::size_t ffn) {
    if (!yg || !yu || !row_ex || !a_rot_d || n_rows == 0 || (ffn % 128) != 0 || (embd % 16) != 0) return;
    auto& q = get_sycl_queue();
    const std::size_t n_blk = ffn / 128u;
    const std::size_t total_sg = n_rows * n_blk;
    auto* out = reinterpret_cast<sycl::half*>(a_rot_d);
    q.parallel_for(sycl::nd_range<1>(ceil_div(total_sg, 8u) * 128u, 128u),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t gid = item.get_group(0) * 8u + sg.get_group_id()[0];
        if (gid >= total_sg) return;
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t blk = gid % n_blk;
        const std::size_t row = gid / n_blk;
        const std::int32_t ex = row_ex[row];
        const std::uint8_t* slot = reinterpret_cast<const std::uint8_t*>(
            layer_base + static_cast<std::uint64_t>(ex) * slot_bytes);
        const auto* svh_g = reinterpret_cast<const sycl::half*>(slot + gu_tr_bytes) + embd;
        const auto* svh_u = reinterpret_cast<const sycl::half*>(slot + gu_proj_bytes + gu_tr_bytes) + embd;
        const auto* suh_d = reinterpret_cast<const sycl::half*>(slot + 2ull * gu_proj_bytes + d_tr_bytes);
        const std::size_t sbase = blk * 128u + lane * 8u;
        const std::size_t fbase = row * ffn + sbase;
        float vg[8], vu[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            vg[i] = yg[fbase + static_cast<std::size_t>(i)];
            vu[i] = yu[fbase + static_cast<std::size_t>(i)];
        }
        had_r_128_sg16(sg, lane, vg);
        had_r_128_sg16(sg, lane, vu);
        float va[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float g = vg[i] * static_cast<float>(svh_g[sbase + static_cast<std::size_t>(i)]);
            const float u = vu[i] * static_cast<float>(svh_u[sbase + static_cast<std::size_t>(i)]);
            const float act_v = (g / (1.0f + sycl::exp(-g))) * u;
            va[i] = act_v * static_cast<float>(suh_d[sbase + static_cast<std::size_t>(i)]);
        }
        had_r_128_sg16(sg, lane, va);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[fbase + static_cast<std::size_t>(i)] = static_cast<sycl::half>(va[i]);
        }
    });
}

void kernel_exl3_pref_down_stream_f32(const std::uint32_t* blocks,
                                      const std::uint16_t* a_rot_d,
                                      std::uint64_t layer_base, std::uint64_t slot_bytes,
                                      std::uint64_t gu_proj_bytes,
                                      float* d_rows,
                                      std::size_t n_blocks, std::size_t ffn, std::size_t embd) {
    if (!blocks || !a_rot_d || !d_rows || n_blocks == 0 ||
        (ffn % 16) != 0 || (embd % 16) != 0) return;
    auto& q = get_sycl_queue();
    const std::size_t NT = embd / 16u;
    const std::size_t KT = ffn / 16u;
    const std::size_t total_sg = n_blocks * NT;
    const auto* ar = reinterpret_cast<const sycl::half*>(a_rot_d);
    q.parallel_for(sycl::nd_range<1>(ceil_div(total_sg, 8u) * 128u, 128u),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t gid = item.get_group(0) * 8u + sg.get_group_id()[0];
        if (gid >= total_sg) return;
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t bi = gid / NT;
        const std::size_t nt = gid % NT;
        const std::uint32_t ex = blocks[bi * 4u + 0u];
        const std::size_t row0 = blocks[bi * 4u + 1u];
        const int cnt = static_cast<int>(blocks[bi * 4u + 2u]);
        const std::uint8_t* slot = reinterpret_cast<const std::uint8_t*>(
            layer_base + static_cast<std::uint64_t>(ex) * slot_bytes);
        const auto* d_tr = reinterpret_cast<const std::uint32_t*>(slot + 2ull * gu_proj_bytes);
        switch (cnt) {
            case 1: exl3_pref_down_block<1>(sg, lane, d_tr, ar, row0, cnt, nt, ffn, embd, KT, NT, d_rows); break;
            case 2: exl3_pref_down_block<2>(sg, lane, d_tr, ar, row0, cnt, nt, ffn, embd, KT, NT, d_rows); break;
            case 3: exl3_pref_down_block<3>(sg, lane, d_tr, ar, row0, cnt, nt, ffn, embd, KT, NT, d_rows); break;
            case 4: exl3_pref_down_block<4>(sg, lane, d_tr, ar, row0, cnt, nt, ffn, embd, KT, NT, d_rows); break;
            case 5: exl3_pref_down_block<5>(sg, lane, d_tr, ar, row0, cnt, nt, ffn, embd, KT, NT, d_rows); break;
            case 6: exl3_pref_down_block<6>(sg, lane, d_tr, ar, row0, cnt, nt, ffn, embd, KT, NT, d_rows); break;
            case 7: exl3_pref_down_block<7>(sg, lane, d_tr, ar, row0, cnt, nt, ffn, embd, KT, NT, d_rows); break;
            case 8: exl3_pref_down_block<8>(sg, lane, d_tr, ar, row0, cnt, nt, ffn, embd, KT, NT, d_rows); break;
            default: exl3_pref_down_block<0>(sg, lane, d_tr, ar, row0, cnt, nt, ffn, embd, KT, NT, d_rows); break;
        }
    });
}

void kernel_exl3_pref_final_hc_f32(const float* d_rows,
                                   const std::uint32_t* sel_ids, const float* sel_w,
                                   const std::int32_t* tok_slot_rows,
                                   std::uint64_t layer_base, std::uint64_t slot_bytes,
                                   std::uint64_t gu_proj_bytes, std::uint64_t d_tr_bytes,
                                   const float* sh_down, const float* share, const float* inject,
                                   float* res_hc, int M, int n_used,
                                   std::size_t embd, std::size_t ffn, int hc) {
    if (!d_rows || !sel_ids || !sel_w || !tok_slot_rows || !res_hc || !inject ||
        M <= 0 || n_used <= 0 || hc <= 0 || (embd % 128) != 0) return;
    auto& q = get_sycl_queue();
    const std::size_t n_blk = embd / 128u;
    const std::size_t total_sg = static_cast<std::size_t>(M) * n_blk;
    q.parallel_for(sycl::nd_range<1>(ceil_div(total_sg, 8u) * 128u, 128u),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t gid = item.get_group(0) * 8u + sg.get_group_id()[0];
        if (gid >= total_sg) return;
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t blk = gid % n_blk;
        const std::size_t t = gid / n_blk;
        const std::size_t sbase = blk * 128u + lane * 8u;
        float acc[8] = {};
        for (int k = 0; k < n_used; ++k) {
            const std::size_t tk = t * static_cast<std::size_t>(n_used) + static_cast<std::size_t>(k);
            const std::int32_t row = tok_slot_rows[tk];
            if (row < 0) continue;
            const std::uint32_t ex = sel_ids[tk];
            const std::uint64_t sl = layer_base + static_cast<std::uint64_t>(ex) * slot_bytes;
            const auto* svh_d = reinterpret_cast<const sycl::half*>(sl + 2ull * gu_proj_bytes + d_tr_bytes) + ffn;
            float vd[8];
            const float* src = d_rows + static_cast<std::size_t>(row) * embd + sbase;
            #pragma unroll
            for (int i = 0; i < 8; ++i) vd[i] = src[i];
            had_r_128_sg16(sg, lane, vd);
            const float wt = sel_w[tk];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] += wt * vd[i] * static_cast<float>(svh_d[sbase + static_cast<std::size_t>(i)]);
            }
        }
        const float share_t = share ? share[t] : 1.0f;
        for (int s = 0; s < hc; ++s) {
            const float inj = inject[t * static_cast<std::size_t>(hc) + static_cast<std::size_t>(s)];
            const std::size_t off = (t * static_cast<std::size_t>(hc) + static_cast<std::size_t>(s)) * embd + sbase;
            const float* sd = sh_down ? (sh_down + t * embd + sbase) : nullptr;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = acc[i] + (sd ? share_t * sd[i] : 0.0f);
                res_hc[off + static_cast<std::size_t>(i)] += v * inj;
            }
        }
    });
}

// ===== Phase E Step A2: W_pack ESIMD dp4a + 0x6400|bsum + XMX DPAS EXL3 kernels (kernels_exl3_wpack.cpp) =====
void launch_exl3_wpack_gu_esimd(const std::uint16_t* x_rot_g_u16,
                                const std::uint16_t* x_rot_u_u16,
                                const std::uint32_t* desc,
                                const std::uint32_t* exp_tok_mask,
                                const std::uint32_t* n_exp_dev,
                                const float* asum_g, const float* asum_u,
                                float* yg_f32, float* yu_f32,
                                std::size_t ne_cap, std::size_t M_z,
                                std::size_t embd, std::size_t ffn,
                                int ksplit_gu, std::uint32_t m_bits);

void launch_exl3_wpack_down_esimd(const std::uint16_t* a_rot_d_u16,
                                  const std::uint32_t* desc,
                                  const std::uint32_t* exp_tok_mask,
                                  const std::uint32_t* n_exp_dev,
                                  const float* asum_d,
                                  float* d_f32,
                                  std::size_t ne_cap, std::size_t M_z,
                                  std::size_t embd, std::size_t ffn,
                                  int ksplit_d, std::uint32_t m_bits);

void kernel_moe_exl3_wpack_hc_f16(const std::uint16_t* x_f16,
                                  const std::uint32_t* desc,
                                  const std::uint32_t* exp_tok_mask,
                                  const float* exp_tok_w,
                                  const std::uint32_t* n_exp_dev,
                                  float* res_hc,
                                  const float* inject,
                                  int M, std::size_t max_exp,
                                  std::size_t embd, std::size_t ffn, int hc) {
    if (M <= 0 || M > 8 || max_exp == 0 || (embd % 128) != 0 || (ffn % 128) != 0 || hc <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t M_z = static_cast<std::size_t>(M);
    const std::size_t ne_cap = max_exp;
    auto aln = [](std::size_t n) { return (n + 63u) & ~std::size_t{63}; };
    const std::size_t e_bytes = aln(ne_cap * M_z * embd * sizeof(sycl::half));
    const std::size_t f_bytes = aln(ne_cap * M_z * ffn * sizeof(sycl::half));
    const std::size_t f_f32_bytes = aln(ne_cap * M_z * ffn * sizeof(float));
    const std::size_t e_f32_bytes = aln(ne_cap * M_z * embd * sizeof(float));
    const std::size_t asum_bytes = aln(ne_cap * M_z * sizeof(float));
    static const int forced_ks_gu = []() {
        const char* e = bm_getenv_cstr("BATTLEMAGE_EXL3_KSPLIT_GU");
        return (e && *e) ? std::clamp(std::atoi(e), 1, 4) : 0;
    }();
    static const int forced_ks_d = []() {
        const char* e = bm_getenv_cstr("BATTLEMAGE_EXL3_KSPLIT_D");
        return (e && *e) ? std::clamp(std::atoi(e), 1, 4) : 0;
    }();
    const int ksplit_gu = (forced_ks_gu > 0 && M <= 2) ? forced_ks_gu : ((M <= 2) ? 2 : 1);
    const int ksplit_d = (forced_ks_d > 0 && M <= 2) ? forced_ks_d : 1;
    const std::size_t y_bytes = static_cast<std::size_t>(ksplit_gu) * f_f32_bytes;
    const std::size_t d_bytes = static_cast<std::size_t>(ksplit_d) * e_f32_bytes;
    const std::size_t total_sc = 2u * e_bytes + 2u * y_bytes + f_bytes + d_bytes + 3u * asum_bytes;
    auto* sc_base = static_cast<std::uint8_t*>(get_sycl_scratch(total_sc));
    auto* x_rot_g = reinterpret_cast<sycl::half*>(sc_base);
    auto* x_rot_u = reinterpret_cast<sycl::half*>(sc_base + e_bytes);
    auto* yg_f32 = reinterpret_cast<float*>(sc_base + 2u * e_bytes);
    auto* yu_f32 = reinterpret_cast<float*>(sc_base + 2u * e_bytes + y_bytes);
    auto* a_rot_d = reinterpret_cast<sycl::half*>(sc_base + 2u * e_bytes + 2u * y_bytes);
    auto* d_f32 = reinterpret_cast<float*>(sc_base + 2u * e_bytes + 2u * y_bytes + f_bytes);
    auto* asum_g = reinterpret_cast<float*>(sc_base + 2u * e_bytes + 2u * y_bytes + f_bytes + d_bytes);
    auto* asum_u = reinterpret_cast<float*>(sc_base + 2u * e_bytes + 2u * y_bytes + f_bytes + d_bytes + asum_bytes);
    auto* asum_d = reinterpret_cast<float*>(sc_base + 2u * e_bytes + 2u * y_bytes + f_bytes + d_bytes + 2u * asum_bytes);
    const auto* xh = reinterpret_cast<const sycl::half*>(x_f16);
    const std::uint32_t m_bits = (M >= 32) ? 0xFFFFFFFFu : ((1u << M) - 1u);

    // Phase 1a (v1.1 3c): 1 WG (256 threads = 16 SGs) per (ei, t) — ZERO memset, ZERO global atomics.
    {
        const std::size_t n_blk_e = embd / 128u;
        const std::size_t n_pairs = ne_cap * M_z;
        if (n_pairs > 0) {
            q.submit([&](sycl::handler& ch) {
                sycl::local_accessor<float, 1> sm_g(16, ch);
                sycl::local_accessor<float, 1> sm_u(16, ch);
                ch.parallel_for(sycl::nd_range<1>(n_pairs * 256u, 256u),
                                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = item.get_sub_group();
                    const std::size_t pair = item.get_group(0);
                    const std::size_t t = pair % M_z;
                    const std::size_t ei = pair / M_z;
                    const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
                    if (ei >= ne) return;
                    const std::uint32_t mask = exp_tok_mask[ei] & m_bits;
                    if (!((mask >> static_cast<std::uint32_t>(t)) & 1u)) return;
                    const std::uint32_t* d = desc + ei * 16u;
                    const std::uint32_t qfmt = (d[14] & 3u) != 0u ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                    if (qfmt != 3u) return;
                    const std::size_t sg_id = sg.get_group_id()[0];
                    const std::size_t lane = sg.get_local_id()[0];
                    const auto* suh_g = reinterpret_cast<const sycl::half*>(
                        static_cast<std::uint64_t>(d[2]) | (static_cast<std::uint64_t>(d[3]) << 32));
                    const auto* suh_u = reinterpret_cast<const sycl::half*>(
                        static_cast<std::uint64_t>(d[6]) | (static_cast<std::uint64_t>(d[7]) << 32));
                    float psum_g = 0.0f, psum_u = 0.0f;
                    for (std::size_t blk = sg_id; blk < n_blk_e; blk += 16u) {
                        const std::size_t sbase = blk * 128u + lane * 8u;
                        const auto xv = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(xh + t * embd + sbase);
                        const auto sgv = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(suh_g + sbase);
                        const auto suv = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(suh_u + sbase);
                        float vg[8], vu[8];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float xf = static_cast<float>(xv[i]);
                            vg[i] = xf * static_cast<float>(sgv[i]);
                            vu[i] = xf * static_cast<float>(suv[i]);
                        }
                        had_r_128_sg16(sg, lane, vg);
                        had_r_128_sg16(sg, lane, vu);
                        sycl::vec<sycl::half, 8> hg, hu;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            hg[i] = static_cast<sycl::half>(vg[i]);
                            hu[i] = static_cast<sycl::half>(vu[i]);
                            psum_g += static_cast<float>(hg[i]);
                            psum_u += static_cast<float>(hu[i]);
                        }
                        const std::size_t obase = pair * embd + sbase;
                        *reinterpret_cast<sycl::vec<sycl::half, 8>*>(x_rot_g + obase) = hg;
                        *reinterpret_cast<sycl::vec<sycl::half, 8>*>(x_rot_u + obase) = hu;
                    }
                    const float rg = sycl::reduce_over_group(sg, psum_g, sycl::plus<float>());
                    const float ru = sycl::reduce_over_group(sg, psum_u, sycl::plus<float>());
                    if (lane == 0) {
                        sm_g[sg_id] = rg;
                        sm_u[sg_id] = ru;
                    }
                    sycl::group_barrier(item.get_group());
                    if (sg_id == 0) {
                        const float tg = sycl::reduce_over_group(sg, sm_g[lane], sycl::plus<float>());
                        const float tu = sycl::reduce_over_group(sg, sm_u[lane], sycl::plus<float>());
                        if (lane == 0) {
                            asum_g[pair] = tg;
                            asum_u[pair] = tu;
                        }
                    }
                });
            });
        }
    }

    // Phase 1b: W_pack ESIMD dp4a + XMX DPAS fused gate+up across grid (proj in {0,1}).
    launch_exl3_wpack_gu_esimd(reinterpret_cast<const std::uint16_t*>(x_rot_g),
                               reinterpret_cast<const std::uint16_t*>(x_rot_u),
                               desc, exp_tok_mask, n_exp_dev, asum_g, asum_u, yg_f32, yu_f32,
                               ne_cap, M_z, embd, ffn, ksplit_gu, m_bits);

    // Phase 1c + 2a fused (v1.1 3c): 1 WG (64 threads = 4 SGs) per (ei, t) — ZERO global atomics.
    {
        const std::size_t n_blk_f = ffn / 128u;
        const std::size_t n_pairs = ne_cap * M_z;
        const std::size_t y_part = (ksplit_gu > 1) ? (ne_cap * M_z * ffn) : 0u;
        if (n_pairs > 0) {
            q.submit([&](sycl::handler& ch) {
                sycl::local_accessor<float, 1> sm_d(4, ch);
                ch.parallel_for(sycl::nd_range<1>(n_pairs * 64u, 64u),
                                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = item.get_sub_group();
                    const std::size_t pair = item.get_group(0);
                    const std::size_t t = pair % M_z;
                    const std::size_t ei = pair / M_z;
                    const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
                    if (ei >= ne) return;
                    const std::uint32_t mask = exp_tok_mask[ei] & m_bits;
                    if (!((mask >> static_cast<std::uint32_t>(t)) & 1u)) return;
                    const std::uint32_t* d = desc + ei * 16u;
                    const std::uint32_t qfmt = (d[14] & 3u) != 0u ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                    if (qfmt != 3u) return;
                    const std::size_t sg_id = sg.get_group_id()[0];
                    const std::size_t lane = sg.get_local_id()[0];
                    const auto* svh_g = reinterpret_cast<const sycl::half*>(
                        static_cast<std::uint64_t>(d[2]) | (static_cast<std::uint64_t>(d[3]) << 32)) + embd;
                    const auto* svh_u = reinterpret_cast<const sycl::half*>(
                        static_cast<std::uint64_t>(d[6]) | (static_cast<std::uint64_t>(d[7]) << 32)) + embd;
                    const auto* suh_d = reinterpret_cast<const sycl::half*>(
                        static_cast<std::uint64_t>(d[10]) | (static_cast<std::uint64_t>(d[11]) << 32));
                    float psum_d = 0.0f;
                    for (std::size_t blk = sg_id; blk < n_blk_f; blk += 4u) {
                        const std::size_t sbase = blk * 128u + lane * 8u;
                        const std::size_t fbase = pair * ffn + sbase;
                        auto g0 = *reinterpret_cast<const sycl::float4*>(yg_f32 + fbase);
                        auto g1 = *reinterpret_cast<const sycl::float4*>(yg_f32 + fbase + 4u);
                        auto u0 = *reinterpret_cast<const sycl::float4*>(yu_f32 + fbase);
                        auto u1 = *reinterpret_cast<const sycl::float4*>(yu_f32 + fbase + 4u);
                        for (int ksx = 1; ksx < ksplit_gu; ++ksx) {
                            const std::size_t yoff = static_cast<std::size_t>(ksx) * y_part + fbase;
                            g0 += *reinterpret_cast<const sycl::float4*>(yg_f32 + yoff);
                            g1 += *reinterpret_cast<const sycl::float4*>(yg_f32 + yoff + 4u);
                            u0 += *reinterpret_cast<const sycl::float4*>(yu_f32 + yoff);
                            u1 += *reinterpret_cast<const sycl::float4*>(yu_f32 + yoff + 4u);
                        }
                        float vg[8] = {g0.x(), g0.y(), g0.z(), g0.w(), g1.x(), g1.y(), g1.z(), g1.w()};
                        float vu[8] = {u0.x(), u0.y(), u0.z(), u0.w(), u1.x(), u1.y(), u1.z(), u1.w()};
                        had_r_128_sg16(sg, lane, vg);
                        had_r_128_sg16(sg, lane, vu);
                        const auto svg = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(svh_g + sbase);
                        const auto svu = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(svh_u + sbase);
                        const auto sud = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(suh_d + sbase);
                        float va[8];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float g = vg[i] * static_cast<float>(svg[i]);
                            const float u = vu[i] * static_cast<float>(svu[i]);
                            const float act_v = (g / (1.0f + sycl::exp(-g))) * u;
                            va[i] = act_v * static_cast<float>(sud[i]);
                        }
                        had_r_128_sg16(sg, lane, va);
                        sycl::vec<sycl::half, 8> ha;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            ha[i] = static_cast<sycl::half>(va[i]);
                            psum_d += static_cast<float>(ha[i]);
                        }
                        *reinterpret_cast<sycl::vec<sycl::half, 8>*>(a_rot_d + fbase) = ha;
                    }
                    const float rd = sycl::reduce_over_group(sg, psum_d, sycl::plus<float>());
                    if (lane == 0) sm_d[sg_id] = rd;
                    sycl::group_barrier(item.get_group());
                    if (sg_id == 0) {
                        const float td = sycl::reduce_over_group(sg, lane < 4u ? sm_d[lane] : 0.0f, sycl::plus<float>());
                        if (lane == 0) asum_d[pair] = td;
                    }
                });
            });
        }
    }

    // Phase 2b: W_pack ESIMD dp4a + XMX DPAS down projection (contiguous 2 KiB per nt!).
    launch_exl3_wpack_down_esimd(reinterpret_cast<const std::uint16_t*>(a_rot_d),
                                 desc, exp_tok_mask, n_exp_dev, asum_d, d_f32,
                                 ne_cap, M_z, embd, ffn, ksplit_d, m_bits);

    // Phase 2c: reduce ksplit_d, WHT128+svh(down) + exp_tok_w + deterministic reduce + HC inject add.
    {
        const std::size_t n_blk_e = embd / 128u;
        const std::size_t total_sg = M_z * n_blk_e;
        const std::size_t d_part = (ksplit_d > 1) ? (ne_cap * M_z * embd) : 0u;
        if (total_sg > 0) {
            q.parallel_for(sycl::nd_range<1>(ceil_div(total_sg, 8u) * 128u, 128u),
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                const std::size_t lane = sg.get_local_id()[0];
                const std::size_t gid = item.get_group(0) * 8u + sg.get_group_id()[0];
                if (gid >= total_sg) return;
                const std::size_t blk = gid % n_blk_e;
                const std::size_t t = gid / n_blk_e;
                const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
                const std::uint32_t tbit = 1u << static_cast<std::uint32_t>(t);
                const std::size_t sbase = blk * 128u + lane * 8u;
                float acc[8] = {};
                for (std::size_t ei = 0; ei < ne; ++ei) {
                    if (!(exp_tok_mask[ei] & tbit)) continue;
                    const std::uint32_t* d = desc + ei * 16u;
                    const std::uint32_t qfmt = (d[14] & 3u) != 0u ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                    if (qfmt != 3u) continue;
                    const auto* svh_d = reinterpret_cast<const sycl::half*>(
                        static_cast<std::uint64_t>(d[10]) | (static_cast<std::uint64_t>(d[11]) << 32)) + ffn;
                    const std::size_t ebase = (ei * M_z + t) * embd + sbase;
                    float vd[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dv = d_f32[ebase + static_cast<std::size_t>(i)];
                        for (int ksx = 1; ksx < ksplit_d; ++ksx) {
                            dv += d_f32[static_cast<std::size_t>(ksx) * d_part + ebase + static_cast<std::size_t>(i)];
                        }
                        vd[i] = dv;
                    }
                    had_r_128_sg16(sg, lane, vd);
                    const float wt = exp_tok_w[ei * 8u + t];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[i] += wt * vd[i] * static_cast<float>(svh_d[sbase + static_cast<std::size_t>(i)]);
                    }
                }
                for (int s = 0; s < hc; ++s) {
                    const float inj = inject[t * static_cast<std::size_t>(hc) + static_cast<std::size_t>(s)];
                    const std::size_t off = (t * static_cast<std::size_t>(hc) + static_cast<std::size_t>(s)) * embd + sbase;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        res_hc[off + static_cast<std::size_t>(i)] += acc[i] * inj;
                    }
                }
            });
        }
    }
}

// =========================================================================
// Stage 4.2: Batched fused Hyper-Connections (M = 1..8)
// Adapted in concept from SergiioB/xe-serve kernels/qwen4_ops.cl (Apache-2.0)
// =========================================================================
namespace {

template <int MAX_M>
void launch_hc_wd_post_batch_q4_f16(const std::uint16_t* xn_f16,
                                    const std::uint32_t* wd_packed,
                                    const std::uint16_t* wd_scales,
                                    std::uint16_t* lo_f16,
                                    float* inject,
                                    int M, int hc, int embd, int hc_lr, bool has_inject) {
    auto& q = get_sycl_queue();
    const std::size_t n_rows = static_cast<std::size_t>(hc_lr + (has_inject ? hc : 0));
    const std::size_t in_features = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
    const std::size_t num_groups = in_features / 32;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const auto* xh = reinterpret_cast<const sycl::half*>(xn_f16);
    const auto* scales_h = reinterpret_cast<const sycl::half*>(wd_scales);
    auto* lo = reinterpret_cast<sycl::half*>(lo_f16);
    constexpr std::size_t SG = 16;
    constexpr std::size_t K_SPLITS = 8;
    constexpr std::size_t WG_SZ = SG * K_SPLITS;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm(MAX_M * K_SPLITS, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_rows * WG_SZ), sycl::range<1>(WG_SZ)),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t sg_id = sg.get_group_id()[0];
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t tid = sg_id * SG + lane;
            const std::size_t row = item.get_group(0);
            const std::uint32_t* p0 = wd_packed + row * num_groups * 4;
            const sycl::half* s0 = scales_h + row * num_groups;

            float sum[MAX_M];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) sum[m] = 0.0f;

            for (std::size_t g = tid; g < num_groups; g += WG_SZ) {
                const float sc = static_cast<float>(s0[g]);
                const auto pw = *reinterpret_cast<const sycl::uint4*>(p0 + g * 4);
                const std::uint32_t wa[4] = {pw.x(), pw.y(), pw.z(), pw.w()};
                float wv[32];
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const std::uint32_t a = wa[w];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        wv[w * 8 + k] = (static_cast<float>((a >> (k * 4)) & 0xFu) - 8.0f) * sc;
                    }
                }
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const auto* xv = reinterpret_cast<const sycl::vec<sycl::half, 4>*>(
                            xh + static_cast<std::size_t>(m) * in_features + g * 32);
                        float d = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const auto x0 = xv[w * 2];
                            const auto x1 = xv[w * 2 + 1];
                            d += static_cast<float>(x0[0]) * wv[w * 8 + 0] +
                                 static_cast<float>(x0[1]) * wv[w * 8 + 1] +
                                 static_cast<float>(x0[2]) * wv[w * 8 + 2] +
                                 static_cast<float>(x0[3]) * wv[w * 8 + 3] +
                                 static_cast<float>(x1[0]) * wv[w * 8 + 4] +
                                 static_cast<float>(x1[1]) * wv[w * 8 + 5] +
                                 static_cast<float>(x1[2]) * wv[w * 8 + 6] +
                                 static_cast<float>(x1[3]) * wv[w * 8 + 7];
                        }
                        sum[m] += d;
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                const float r = sycl::reduce_over_group(sg, sum[m], sycl::plus<float>());
                if (lane == 0) sm[m * K_SPLITS + sg_id] = r;
            }
            sycl::group_barrier(item.get_group());
            if (tid < static_cast<std::size_t>(M)) {
                float t = 0.0f;
                #pragma unroll
                for (std::size_t s = 0; s < K_SPLITS; ++s) t += sm[tid * K_SPLITS + s];
                const float v = t * inv_hc;
                if (static_cast<int>(row) < hc_lr) {
                    lo[tid * static_cast<std::size_t>(hc_lr) + row] =
                        static_cast<sycl::half>(v / (1.0f + sycl::exp(-v)));
                } else if (has_inject && inject) {
                    inject[tid * static_cast<std::size_t>(hc) + (row - static_cast<std::size_t>(hc_lr))] =
                        2.0f / (1.0f + sycl::exp(-v));
                }
            }
        });
    });
}

template <int MAX_M>
void launch_hc_wu_mix_batch_q4_f16(const std::uint16_t* lo_f16,
                                   const float* xn_f32,
                                   const std::uint32_t* wu_packed,
                                   const std::uint16_t* wu_scales,
                                   float* mixed,
                                   std::uint16_t* mixed_f16,
                                   int M, int hc, int embd, int hc_lr) {
    auto& q = get_sycl_queue();
    constexpr std::size_t SG = 16;
    constexpr std::size_t SGS_PER_WG = 8;
    const std::size_t wg_size = SG * SGS_PER_WG;
    const std::size_t num_groups = static_cast<std::size_t>(hc_lr) / 32;
    const std::size_t hc_dim = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
    const std::size_t num_wg = ceil_div(static_cast<std::size_t>(embd), SGS_PER_WG);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const auto* lo_h = reinterpret_cast<const sycl::half*>(lo_f16);
    const auto* scales_h = reinterpret_cast<const sycl::half*>(wu_scales);
    auto* out16 = reinterpret_cast<sycl::half*>(mixed_f16);

    if (num_groups == 8) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::half, 1> sm_lo(MAX_M * 256, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg * wg_size), sycl::range<1>(wg_size)),
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                const std::size_t tid = item.get_local_id(0);
                const std::size_t total_lo = static_cast<std::size_t>(M) * 256u;
                for (std::size_t idx = tid; idx < total_lo; idx += wg_size) {
                    sm_lo[idx] = lo_h[idx];
                }
                sycl::group_barrier(item.get_group());
                const std::size_t d = item.get_group(0) * SGS_PER_WG + sg.get_group_id()[0];
                if (d >= static_cast<std::size_t>(embd)) return;
                const std::size_t lane = sg.get_local_id()[0];
                const std::size_t gidx = lane >> 1;
                const std::size_t half = lane & 1u;

                float acc[MAX_M];
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

                for (int s = 0; s < hc; ++s) {
                    const std::size_t row = static_cast<std::size_t>(s) * static_cast<std::size_t>(embd) + d;
                    const auto pw = *reinterpret_cast<const sycl::uint2*>(wu_packed + (row * 8 + gidx) * 4 + half * 2);
                    const float sc = static_cast<float>(scales_h[row * 8 + gidx]);
                    const std::uint32_t p0 = pw.x(), p1 = pw.y();
                    float wv[16];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        wv[k]     = (static_cast<float>((p0 >> (k * 4)) & 0xFu) - 8.0f) * sc;
                        wv[8 + k] = (static_cast<float>((p1 >> (k * 4)) & 0xFu) - 8.0f) * sc;
                    }
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            const std::size_t lbase = static_cast<std::size_t>(m) * 256u + gidx * 32u + half * 16u;
                            float gdot = 0.0f;
                            #pragma unroll
                            for (int k = 0; k < 16; ++k) {
                                gdot += static_cast<float>(sm_lo[lbase + static_cast<std::size_t>(k)]) * wv[k];
                            }
                            const float gate = sycl::reduce_over_group(sg, gdot, sycl::plus<float>());
                            if (lane == 0) {
                                const float sig = 1.0f / (1.0f + sycl::exp(-gate));
                                acc[m] += xn_f32[static_cast<std::size_t>(m) * hc_dim + row] * sig;
                            }
                        }
                    }
                }
                if (lane == 0) {
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            const float v = acc[m] * inv_hc;
                            const std::size_t ooff = static_cast<std::size_t>(m) * static_cast<std::size_t>(embd) + d;
                            if (mixed) mixed[ooff] = v;
                            if (out16) out16[ooff] = static_cast<sycl::half>(v);
                        }
                    }
                }
            });
        });
    } else {
        const std::size_t cols = static_cast<std::size_t>(hc_lr);
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wg * wg_size), sycl::range<1>(wg_size)),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t d = item.get_group(0) * SGS_PER_WG + sg.get_group_id()[0];
            if (d >= static_cast<std::size_t>(embd)) return;
            const std::size_t lane = sg.get_local_id()[0];
            for (int m = 0; m < M; ++m) {
                float acc = 0.0f;
                for (int s = 0; s < hc; ++s) {
                    const std::size_t row = static_cast<std::size_t>(s) * static_cast<std::size_t>(embd) + d;
                    float gate = bmgq4_row_dot_dev(wu_packed + row * num_groups * 4,
                                                   scales_h + row * num_groups,
                                                   lo_h + static_cast<std::size_t>(m) * cols, cols, lane, SG);
                    gate = sycl::reduce_over_group(sg, gate, sycl::plus<float>());
                    if (lane == 0) {
                        const float sig = 1.0f / (1.0f + sycl::exp(-gate));
                        acc += xn_f32[static_cast<std::size_t>(m) * hc_dim + row] * sig;
                    }
                }
                if (lane == 0) {
                    const float v = acc * inv_hc;
                    const std::size_t ooff = static_cast<std::size_t>(m) * static_cast<std::size_t>(embd) + d;
                    if (mixed) mixed[ooff] = v;
                    if (out16) out16[ooff] = static_cast<sycl::half>(v);
                }
            }
        });
    }
}

// =========================================================================
// Stage 4.3: Fused W4A8 greedy LM head + per-tile argmax (M = 1..8)
// Adapted in concept from SergiioB/xe-serve kernels/qwen4_ops.cl:6114 (Apache-2.0)
// =========================================================================
template <int NT_CHUNK, bool CHECK_BOUNDS>
struct W4A8Argmax1x1Kernel {
    const std::int32_t* A;         // [1][ng][64 int32]
    const std::uint32_t* W;        // [N][ng][4] uint32 (BMG-Q4 excess-8)
    const float* x_scales;         // [1][ng][8 fp32]
    const std::uint16_t* w_scales; // [N][ng] fp16
    float* part_val;               // [M][n_chunks]
    std::int32_t* part_idx;        // [M][n_chunks]
    int M, N, K;
    int n_chunks;

    auto get(syclexp::properties_tag) const {
        return syclexp::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int cid = static_cast<int>(it.get_global_id(0));
        if (cid >= n_chunks) return;
        const int ng = K >> 5;
        const unsigned w_pitch = static_cast<unsigned>(ng * 16 - 1);
        const unsigned w_width = 15u;
        const unsigned w_height = static_cast<unsigned>(N - 1);
        const esimd_ns::simd<std::uint32_t, 16> lane16(0, 1);
        const std::uint32_t ng_u = static_cast<std::uint32_t>(ng);

        float best_v[8];
        std::int32_t best_i[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            best_v[r] = -1e38f;
            best_i[r] = 0x7FFFFFFF;
        }

        const int tn_base = cid * NT_CHUNK;
        for (int tc = 0; tc < NT_CHUNK; ++tc) {
            const int tn = tn_base + tc;
            const int n_base = tn * 16;
            if constexpr (CHECK_BOUNDS) {
                if (n_base >= N) break;
            }
            esimd_ns::simd<float, 128> facc(0.0f);
            const esimd_ns::simd<std::uint32_t, 16> col_base =
                CHECK_BOUNDS ? esimd_ns::min(static_cast<std::uint32_t>(n_base) + lane16,
                                             static_cast<std::uint32_t>(N - 1))
                             : (static_cast<std::uint32_t>(n_base) + lane16);
            #pragma unroll 1
            for (int g = 0; g < ng; ++g) {
                const esimd_ns::simd<int, 64> a = esimd_ns::block_load<int, 64>(A + g * 64);
                esimd_ns::simd<std::uint32_t, 64> bw = esimd_ns::load_2d<std::uint32_t, 4, 16, 1, true, false>(
                    W + static_cast<std::size_t>(g) * 4, w_width, w_height, w_pitch, 0, n_base);
                esimd_ns::simd<int, 64> b = bw.template bit_cast_view<int>();
                b ^= static_cast<int>(0x88888888u);

                const esimd_ns::simd<std::uint32_t, 16> soffs =
                    (col_base * ng_u + static_cast<std::uint32_t>(g)) * 2u;
                esimd_ns::simd<std::uint16_t, 16> s16 = esimd_ns::gather<std::uint16_t, 16>(w_scales, soffs);
                esimd_ns::simd<float, 16> ws = s16.template bit_cast_view<sycl::half>();
                const float* xsp = x_scales + g * 8;
                esimd_ns::simd<int, 128> d = esimd_xmx::dpas<8, 8, int, int, int, int,
                                                             esimd_xmx::dpas_argument_type::s4,
                                                             esimd_xmx::dpas_argument_type::s8>(
                    esimd_ns::simd<int, 128>(0), b, a);
                esimd_ns::simd<float, 128> df = static_cast<esimd_ns::simd<float, 128>>(d);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    facc.template select<16, 1>(r * 16) += df.template select<16, 1>(r * 16) * (ws * xsp[r]);
                }
            }
            const int lim = CHECK_BOUNDS ? ((n_base + 16 <= N) ? 16 : (N - n_base)) : 16;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) {
                    auto rv = facc.template select<16, 1>(r * 16);
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        if (CHECK_BOUNDS && k >= lim) break;
                        const float v = rv[k];
                        const std::int32_t idx = n_base + k;
                        if (v > best_v[r] || (v == best_v[r] && idx < best_i[r])) {
                            best_v[r] = v;
                            best_i[r] = idx;
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < M) {
                part_val[static_cast<std::size_t>(r) * static_cast<std::size_t>(n_chunks) + static_cast<std::size_t>(cid)] = best_v[r];
                part_idx[static_cast<std::size_t>(r) * static_cast<std::size_t>(n_chunks) + static_cast<std::size_t>(cid)] = best_i[r];
            }
        }
    }
};

} // namespace

void kernel_hc_wd_post_batch_q4_f16(const std::uint16_t* xn_f16,
                                    const std::uint32_t* wd_packed,
                                    const std::uint16_t* wd_scales,
                                    std::uint16_t* lo_f16,
                                    float* inject,
                                    int M, int hc, int embd, int hc_lr, bool has_inject) {
    if (M <= 0 || hc <= 0 || embd <= 0 || hc_lr <= 0) return;
    if (M == 1) {
        kernel_hc_wd_post_q4_f16(xn_f16, wd_packed, wd_scales, lo_f16, inject, hc, embd, hc_lr, has_inject);
        return;
    }
    if (M <= 4) {
        launch_hc_wd_post_batch_q4_f16<4>(xn_f16, wd_packed, wd_scales, lo_f16, inject, M, hc, embd, hc_lr, has_inject);
    } else if (M <= 8) {
        launch_hc_wd_post_batch_q4_f16<8>(xn_f16, wd_packed, wd_scales, lo_f16, inject, M, hc, embd, hc_lr, has_inject);
    }
}

void kernel_hc_wu_mix_batch_q4_f16(const std::uint16_t* lo_f16,
                                   const float* xn_f32,
                                   const std::uint32_t* wu_packed,
                                   const std::uint16_t* wu_scales,
                                   float* mixed,
                                   std::uint16_t* mixed_f16,
                                   int M, int hc, int embd, int hc_lr) {
    if (M <= 0 || hc <= 0 || embd <= 0 || hc_lr <= 0) return;
    static const bool hc_fused_m1 = []() {
        const char* e = bm_getenv_cstr("BATTLEMAGE_HC_FUSED_M1");
        return e && e[0] == '1';
    }();
    if (M == 1) {
        if (hc_fused_m1) {
            launch_hc_wu_mix_batch_q4_f16<1>(lo_f16, xn_f32, wu_packed, wu_scales, mixed, mixed_f16, 1, hc, embd, hc_lr);
        } else {
            kernel_hc_wu_mix_q4_f16(lo_f16, xn_f32, wu_packed, wu_scales, mixed, mixed_f16, hc, embd, hc_lr);
        }
        return;
    }
    if (M <= 4) {
        launch_hc_wu_mix_batch_q4_f16<4>(lo_f16, xn_f32, wu_packed, wu_scales, mixed, mixed_f16, M, hc, embd, hc_lr);
    } else if (M <= 8) {
        launch_hc_wu_mix_batch_q4_f16<8>(lo_f16, xn_f32, wu_packed, wu_scales, mixed, mixed_f16, M, hc, embd, hc_lr);
    }
}

void kernel_linear_q4_w4a8_argmax_f16(const std::uint16_t* x_f16,
                                      const std::uint32_t* w_packed,
                                      const std::uint16_t* w_scales,
                                      std::int32_t* out_ids,
                                      std::size_t M, std::size_t K, std::size_t N) {
    if (M == 0 || M > 8 || K == 0 || N == 0 || !out_ids) return;
    if ((K % 32) != 0 || K < 128) {
        const std::size_t y_bytes = M * N * sizeof(float);
        auto* y = static_cast<float*>(get_sycl_scratch(y_bytes));
        kernel_linear_q4_f16_f32(x_f16, w_packed, w_scales, nullptr, y, M, K, N);
        kernel_argmax_f32_batch(y, out_ids, static_cast<int>(M), N);
        return;
    }
    constexpr int NT_CHUNK = 8;
    const std::size_t tn = (N + 15u) / 16u;
    const std::size_t n_chunks = (tn + NT_CHUNK - 1u) / NT_CHUNK;
    const std::size_t ng = K / 32u;
    const std::size_t tile_bytes = ng * 64u * sizeof(std::int32_t);
    const std::size_t scale_off = (tile_bytes + 63u) & ~std::size_t(63u);
    const std::size_t pval_off = (scale_off + ng * 8u * sizeof(float) + 63u) & ~std::size_t(63u);
    const std::size_t pidx_off = (pval_off + M * n_chunks * sizeof(float) + 63u) & ~std::size_t(63u);
    const std::size_t total_need = pidx_off + M * n_chunks * sizeof(std::int32_t);
    auto* base = static_cast<std::uint8_t*>(get_sycl_scratch(total_need));
    auto* x_tile = reinterpret_cast<std::int32_t*>(base);
    auto* x_scales = reinterpret_cast<float*>(base + scale_off);
    auto* part_val = reinterpret_cast<float*>(base + pval_off);
    auto* part_idx = reinterpret_cast<std::int32_t*>(base + pidx_off);

    quantize_rows_q8_tile_pad(x_f16, x_tile, x_scales, M, K, 1u);

    auto& q = get_sycl_queue();
    constexpr std::size_t WG = 16;
    const std::size_t nwg = (n_chunks + WG - 1u) / WG;
    const int M_i = static_cast<int>(M), N_i = static_cast<int>(N), K_i = static_cast<int>(K);
    const int nc_i = static_cast<int>(n_chunks);
    if ((N % 16u) == 0u) {
        q.parallel_for(sycl::nd_range<1>(nwg * WG, WG),
                       W4A8Argmax1x1Kernel<NT_CHUNK, false>{
                           x_tile, w_packed, x_scales, w_scales, part_val, part_idx, M_i, N_i, K_i, nc_i});
    } else {
        q.parallel_for(sycl::nd_range<1>(nwg * WG, WG),
                       W4A8Argmax1x1Kernel<NT_CHUNK, true>{
                           x_tile, w_packed, x_scales, w_scales, part_val, part_idx, M_i, N_i, K_i, nc_i});
    }

    constexpr std::size_t RWG = 256;
    q.submit([&](sycl::handler& ch) {
        sycl::local_accessor<float, 1> sm_v(RWG, ch);
        sycl::local_accessor<std::int32_t, 1> sm_i(RWG, ch);
        ch.parallel_for(sycl::nd_range<1>(M * RWG, RWG), [=](sycl::nd_item<1> item) {
            const std::size_t row = item.get_group(0);
            const std::size_t tid = item.get_local_id(0);
            const float* pv = part_val + row * n_chunks;
            const std::int32_t* pi = part_idx + row * n_chunks;
            float bv = -1e38f;
            std::int32_t bi = 0x7FFFFFFF;
            for (std::size_t c = tid; c < n_chunks; c += RWG) {
                const float v = pv[c];
                const std::int32_t idx = pi[c];
                if (v > bv || (v == bv && idx < bi)) {
                    bv = v;
                    bi = idx;
                }
            }
            sm_v[tid] = bv;
            sm_i[tid] = bi;
            sycl::group_barrier(item.get_group());
            for (std::size_t stride = RWG / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    const float ov = sm_v[tid + stride];
                    const std::int32_t oi = sm_i[tid + stride];
                    if (ov > sm_v[tid] || (ov == sm_v[tid] && oi < sm_i[tid])) {
                        sm_v[tid] = ov;
                        sm_i[tid] = oi;
                    }
                }
                sycl::group_barrier(item.get_group());
            }
            if (tid == 0) out_ids[row] = sm_i[0];
        });
    });
}

void kernel_linear_q4_w4a8_top64_f16(const std::uint16_t* x_f16,
                                     const std::uint32_t* w_packed,
                                     const std::uint16_t* w_scales,
                                     float* logits_tmp,
                                     float* out_vals,
                                     std::int32_t* out_ids,
                                     std::size_t M, std::size_t K, std::size_t N) {
    if (!x_f16 || !w_packed || !w_scales || !logits_tmp || !out_vals || !out_ids ||
        M == 0 || M > 8 || K == 0 || N == 0) return;
    if ((K % 32u) == 0u && K >= 128u) {
        kernel_linear_q4_w4a8_f16_f32(x_f16, w_packed, w_scales, logits_tmp, M, K, N);
    } else {
        kernel_linear_q4_f16_f32(x_f16, w_packed, w_scales, nullptr, logits_tmp, M, K, N);
    }
    kernel_dflash_top64_f32(logits_tmp, out_vals, out_ids, static_cast<int>(M), N);
}

// =========================================================================
// Stage 4.6: Compact-list QSA top-k + 8-head GQA-shared sparse Q8 FlashAttention
// Adapted in concept from SergiioB/xe-serve kernels/qwen4_ops.cl (Apache-2.0)
// =========================================================================
void kernel_qsa_index_topk_list_batch_f32(const float* idx_q_norm, const float* idx_pool_cache,
                                          std::int32_t* sel_groups_out, float* scores_scratch,
                                          int M, std::size_t pos0, std::size_t max_pool,
                                          int idx_h, int idx_dim, int kpool, int top_k,
                                          int n_top_cap) {
    if (M <= 0 || !sel_groups_out || n_top_cap <= 0) return;
    auto& q = get_sycl_queue();
    const float inv_sqrt_d = 1.0f / sycl::sqrt(static_cast<float>(idx_dim));
    const std::size_t kp = static_cast<std::size_t>(std::max(kpool, 1));
    const std::size_t scores_per_tok = max_pool + 64;
    const bool use_f4_h4 = (idx_h == 4) && ((idx_dim % 4) == 0);
    const std::size_t dim4 = static_cast<std::size_t>(idx_dim) / 4u;

    q.submit([&](sycl::handler& ch) {
        sycl::local_accessor<std::uint32_t, 1> sm_hist(256, ch);
        sycl::local_accessor<std::uint32_t, 1> sm_ctrl(4, ch);
        ch.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(M) * 128u, 128u),
                        [=](sycl::nd_item<1> item) {
            const std::size_t t = item.get_group(0);
            const std::size_t tid = item.get_local_id(0);
            const std::size_t pp = pos0 + t;
            const std::size_t tt = pp + 1;
            const std::size_t n_pool = tt / kp;
            const std::size_t n_top = std::min<std::size_t>(
                std::min<std::size_t>(n_pool, static_cast<std::size_t>(std::max(top_k, 0)) / kp),
                static_cast<std::size_t>(n_top_cap));
            std::int32_t* dst = sel_groups_out + t * static_cast<std::size_t>(n_top_cap);

            if (n_top >= n_pool || idx_h <= 0 || idx_dim <= 0) {
                for (int i = static_cast<int>(tid); i < n_top_cap; i += 128) {
                    dst[i] = (static_cast<std::size_t>(i) < n_pool) ? i : -1;
                }
                return;
            }

            float* sc = scores_scratch + t * scores_per_tok;
            const float* qh0 = idx_q_norm + t * static_cast<std::size_t>(idx_h * idx_dim);
            if (use_f4_h4) {
                const auto* q0 = reinterpret_cast<const sycl::float4*>(qh0 + 0 * idx_dim);
                const auto* q1 = reinterpret_cast<const sycl::float4*>(qh0 + 1 * idx_dim);
                const auto* q2 = reinterpret_cast<const sycl::float4*>(qh0 + 2 * idx_dim);
                const auto* q3 = reinterpret_cast<const sycl::float4*>(qh0 + 3 * idx_dim);
                for (std::size_t b = tid; b < n_pool; b += 128) {
                    const auto* kb = reinterpret_cast<const sycl::float4*>(
                        idx_pool_cache + b * static_cast<std::size_t>(idx_dim));
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    for (std::size_t k = 0; k < dim4; ++k) {
                        const sycl::float4 kv = kb[k];
                        const sycl::float4 v0 = q0[k];
                        const sycl::float4 v1 = q1[k];
                        const sycl::float4 v2 = q2[k];
                        const sycl::float4 v3 = q3[k];
                        d0 += v0.x() * kv.x() + v0.y() * kv.y() + v0.z() * kv.z() + v0.w() * kv.w();
                        d1 += v1.x() * kv.x() + v1.y() * kv.y() + v1.z() * kv.z() + v1.w() * kv.w();
                        d2 += v2.x() * kv.x() + v2.y() * kv.y() + v2.z() * kv.z() + v2.w() * kv.w();
                        d3 += v3.x() * kv.x() + v3.y() * kv.y() + v3.z() * kv.z() + v3.w() * kv.w();
                    }
                    float s = 0.0f;
                    if (d0 > 0.0f) s += d0;
                    if (d1 > 0.0f) s += d1;
                    if (d2 > 0.0f) s += d2;
                    if (d3 > 0.0f) s += d3;
                    sc[b] = s * inv_sqrt_d;
                }
            } else {
                for (std::size_t b = tid; b < n_pool; b += 128) {
                    const float* kb = idx_pool_cache + b * static_cast<std::size_t>(idx_dim);
                    float score = 0.0f;
                    for (int h = 0; h < idx_h; ++h) {
                        const float* qh = qh0 + static_cast<std::size_t>(h * idx_dim);
                        float dot = 0.0f;
                        for (int d = 0; d < idx_dim; ++d) dot += qh[d] * kb[d];
                        if (dot > 0.0f) score += dot;
                    }
                    sc[b] = score * inv_sqrt_d;
                }
            }
            sycl::group_barrier(item.get_group());

            // Exact 4-pass MSB-first 8-bit radix select (matches mask kernel tie-break).
            if (tid == 0) {
                sm_ctrl[0] = 0u; // prefix
                sm_ctrl[1] = 0u; // mask
                sm_ctrl[2] = static_cast<std::uint32_t>(n_top); // rem
                sm_ctrl[3] = 0u; // write cursor
            }
            sycl::group_barrier(item.get_group());
            for (int pass = 0; pass < 4; ++pass) {
                const std::uint32_t shift = static_cast<std::uint32_t>(24 - pass * 8);
                const std::uint32_t prefix = sm_ctrl[0];
                const std::uint32_t mask = sm_ctrl[1];
                sm_hist[tid] = 0u;
                sm_hist[tid + 128] = 0u;
                sycl::group_barrier(item.get_group());
                for (std::size_t b = tid; b < n_pool; b += 128) {
                    const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(sc[b]);
                    const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                    if ((ord & mask) == prefix) {
                        const std::uint32_t bin = (ord >> shift) & 0xFFu;
                        sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                         sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(sm_hist[bin]).fetch_add(1u);
                    }
                }
                sycl::group_barrier(item.get_group());
                if (tid == 0) {
                    std::uint32_t rem = sm_ctrl[2];
                    std::uint32_t chosen = 0u;
                    for (int bin = 255; bin >= 0; --bin) {
                        const std::uint32_t cnt = sm_hist[bin];
                        if (rem <= cnt) {
                            chosen = static_cast<std::uint32_t>(bin);
                            break;
                        }
                        rem -= cnt;
                    }
                    sm_ctrl[0] = prefix | (chosen << shift);
                    sm_ctrl[1] = mask | (0xFFu << shift);
                    sm_ctrl[2] = rem;
                }
                sycl::group_barrier(item.get_group());
            }
            const std::uint32_t thresh_ord = sm_ctrl[0];
            for (std::size_t b = tid; b < n_pool; b += 128) {
                const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(sc[b]);
                const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                if (ord > thresh_ord) {
                    const std::uint32_t slot = sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                                                sycl::memory_scope::work_group,
                                                                sycl::access::address_space::local_space>(sm_ctrl[3]).fetch_add(1u);
                    if (slot < static_cast<std::uint32_t>(n_top_cap)) {
                        dst[slot] = static_cast<std::int32_t>(b);
                    }
                }
            }
            sycl::group_barrier(item.get_group());
            if (tid == 0) {
                std::uint32_t cur = sm_ctrl[3];
                std::uint32_t tie_need = sm_ctrl[2];
                for (std::size_t b = 0; b < n_pool && tie_need > 0u && cur < static_cast<std::uint32_t>(n_top_cap); ++b) {
                    const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(sc[b]);
                    const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                    if (ord == thresh_ord) {
                        dst[cur++] = static_cast<std::int32_t>(b);
                        --tie_need;
                    }
                }
                while (cur < static_cast<std::uint32_t>(n_top_cap)) {
                    dst[cur++] = -1;
                }
            }
        });
    });
}

void kernel_qsa_attention_sparse_list_q8(std::int8_t* k_code, std::int8_t* v_code,
                                         std::uint16_t* k_scale, std::uint16_t* v_scale,
                                         std::size_t max_tok,
                                         const float* q_norm, const float* k_new, const float* v_new,
                                         const float* gate_q,
                                         const std::int32_t* sel_groups,
                                         std::uint16_t* out_gated_f16,
                                         int M, std::size_t pos0,
                                         int n_heads, int n_kv, int hd,
                                         int kpool, int n_top_cap) {
    if (M <= 0 || n_heads <= 0 || n_kv <= 0 || hd <= 0 || !sel_groups || n_top_cap <= 0) return;
    (void)max_tok;
    auto& q = get_sycl_queue();
    const std::size_t kv_dim = static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(hd);
    const std::size_t hd_z = static_cast<std::size_t>(hd);
    const std::size_t hd4 = hd_z / 4u;
    const std::size_t ng = (hd_z + 63u) / 64u;
    const std::size_t scale_tok = static_cast<std::size_t>(n_kv) * ng;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int gqa = n_heads / n_kv;
    const int kp = std::max(kpool, 1);
    auto* out16 = reinterpret_cast<sycl::half*>(out_gated_f16);

    // 1) Append & quantize new K/V rows into KV-Q8.
    {
        const std::size_t total_groups = static_cast<std::size_t>(M) * static_cast<std::size_t>(n_kv) * ng * 2u;
        constexpr std::size_t SG = 16;
        q.parallel_for(sycl::nd_range<1>(total_groups * SG, SG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t gidx = item.get_group(0);
            const std::size_t is_v = gidx % 2u;
            const std::size_t rest = gidx / 2u;
            const std::size_t g = rest % ng;
            const std::size_t h = (rest / ng) % static_cast<std::size_t>(n_kv);
            const std::size_t r = rest / (ng * static_cast<std::size_t>(n_kv));
            const std::size_t tok = pos0 + r;
            const std::size_t d0 = g * 64u;
            const std::size_t d1 = sycl::min(hd_z, d0 + 64u);
            const std::size_t count = d1 - d0;
            const float* src_row = (is_v ? v_new : k_new) + r * kv_dim + h * hd_z;
            float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float local_amax = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t loc = static_cast<std::size_t>(lane) * 4u + static_cast<std::size_t>(k);
                if (loc < count) {
                    const float v = src_row[d0 + loc];
                    vals[k] = v;
                    const float av = sycl::fabs(v);
                    if (av > local_amax) local_amax = av;
                }
            }
            const float amax = sycl::reduce_over_group(sg, local_amax, sycl::maximum<float>());
            const float sc_raw = (amax > 1e-12f) ? sycl::fmin(amax / 127.0f, 65504.0f) : 0.0f;
            const sycl::half sh = static_cast<sycl::half>(sc_raw);
            const float sc_q = static_cast<float>(sh);
            const float inv = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
            const std::size_t sidx = tok * scale_tok + h * ng + g;
            if (lane == 0) {
                (is_v ? v_scale : k_scale)[sidx] = sycl::bit_cast<std::uint16_t>(sh);
            }
            std::int8_t* dst = (is_v ? v_code : k_code) + tok * kv_dim + h * hd_z + d0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t loc = static_cast<std::size_t>(lane) * 4u + static_cast<std::size_t>(k);
                if (loc < count) {
                    const float v = vals[k] * inv;
                    int qi = static_cast<int>(v + (v >= 0.0f ? 0.5f : -0.5f));
                    qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
                    dst[loc] = static_cast<std::int8_t>(qi);
                }
            }
        });
    }

    // 2) Sparse list Q8 FlashAttention: 1 WG (128 threads = 8 SGs) per (token t, kv_h).
    //    All gqa (<=8) query heads share every selected KV block load in SLM!
    constexpr int BK = 16;
    constexpr std::size_t WG = 128;
    const bool use_char4 = ((hd_z % 4u) == 0u);
    const std::size_t num_wg = static_cast<std::size_t>(M) * static_cast<std::size_t>(n_kv);

    q.submit([&](sycl::handler& ch) {
        sycl::local_accessor<float, 1> K_slm(static_cast<std::size_t>(BK) * hd_z, ch);
        sycl::local_accessor<float, 1> V_slm(static_cast<std::size_t>(BK) * hd_z, ch);
        sycl::local_accessor<std::uint32_t, 1> tok_slm(BK, ch);
        sycl::local_accessor<int, 1> ntok_slm(1, ch);
        ch.parallel_for(sycl::nd_range<1>(num_wg * WG, WG),
                        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto grp = item.get_group();
            auto sg = item.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_id()[0]);
            const int lane = static_cast<int>(sg.get_local_id()[0]);
            const std::size_t tid = item.get_local_id(0);
            const std::size_t wg_id = item.get_group(0);
            const int t = static_cast<int>(wg_id / static_cast<std::size_t>(n_kv));
            const int kv_h = static_cast<int>(wg_id % static_cast<std::size_t>(n_kv));
            const int h = kv_h * gqa + sg_id;
            const bool active = (sg_id < gqa);
            const std::size_t pp = pos0 + static_cast<std::size_t>(t);
            const std::size_t n_cells = ((pp + 1u) / static_cast<std::size_t>(kp)) * static_cast<std::size_t>(kp);
            const int max_d = (hd > 0) ? (hd - 1) : 0;

            float q_reg[16];
            float o_reg[16];
            #pragma unroll
            for (int u = 0; u < 16; ++u) { q_reg[u] = 0.0f; o_reg[u] = 0.0f; }
            float m_i = -1e30f;
            float l_i = 0.0f;
            if (active) {
                const float* qh = q_norm + (static_cast<std::size_t>(t) * static_cast<std::size_t>(n_heads) +
                                            static_cast<std::size_t>(h)) * hd_z;
                #pragma unroll
                for (int u = 0; u < 16; ++u) {
                    const int d0 = lane + u * 16;
                    if (d0 < hd) q_reg[u] = qh[d0];
                }
            }

            const std::int32_t* sg_list = sel_groups + static_cast<std::size_t>(t) * static_cast<std::size_t>(n_top_cap);
            const int grp_per_tile = (kp <= BK) ? (BK / kp) : 1;

            auto attend_slm_tile = [&](int cur_bk) {
                if (cur_bk <= 0) return;
                if (use_char4) {
                    const std::size_t load_n = static_cast<std::size_t>(cur_bk) * hd4;
                    for (std::size_t idx = tid; idx < load_n; idx += WG) {
                        const std::size_t jj = idx / hd4;
                        const std::size_t d = (idx % hd4) * 4u;
                        const std::size_t j = tok_slm[jj];
                        const std::size_t kv_off = j * kv_dim + static_cast<std::size_t>(kv_h) * hd_z + d;
                        const std::size_t g = d >> 6;
                        const std::size_t s_idx = j * scale_tok + static_cast<std::size_t>(kv_h) * ng + g;
                        const float sk = static_cast<float>(sycl::bit_cast<sycl::half>(k_scale[s_idx]));
                        const float sv = static_cast<float>(sycl::bit_cast<sycl::half>(v_scale[s_idx]));
                        const sycl::char4 kc = *reinterpret_cast<const sycl::char4*>(k_code + kv_off);
                        const sycl::char4 vc = *reinterpret_cast<const sycl::char4*>(v_code + kv_off);
                        const std::size_t loc = jj * hd_z + d;
                        K_slm[loc + 0] = static_cast<float>(kc.x()) * sk;
                        K_slm[loc + 1] = static_cast<float>(kc.y()) * sk;
                        K_slm[loc + 2] = static_cast<float>(kc.z()) * sk;
                        K_slm[loc + 3] = static_cast<float>(kc.w()) * sk;
                        V_slm[loc + 0] = static_cast<float>(vc.x()) * sv;
                        V_slm[loc + 1] = static_cast<float>(vc.y()) * sv;
                        V_slm[loc + 2] = static_cast<float>(vc.z()) * sv;
                        V_slm[loc + 3] = static_cast<float>(vc.w()) * sv;
                    }
                } else {
                    const std::size_t load_n = static_cast<std::size_t>(cur_bk) * hd_z;
                    for (std::size_t idx = tid; idx < load_n; idx += WG) {
                        const std::size_t jj = idx / hd_z;
                        const std::size_t d = idx % hd_z;
                        const std::size_t j = tok_slm[jj];
                        const std::size_t kv_off = j * kv_dim + static_cast<std::size_t>(kv_h) * hd_z + d;
                        const std::size_t g = d / 64u;
                        const std::size_t s_idx = j * scale_tok + static_cast<std::size_t>(kv_h) * ng + g;
                        const float sk = static_cast<float>(sycl::bit_cast<sycl::half>(k_scale[s_idx]));
                        const float sv = static_cast<float>(sycl::bit_cast<sycl::half>(v_scale[s_idx]));
                        const std::size_t loc = jj * hd_z + d;
                        K_slm[loc] = static_cast<float>(k_code[kv_off]) * sk;
                        V_slm[loc] = static_cast<float>(v_code[kv_off]) * sv;
                    }
                }
                sycl::group_barrier(grp);
                if (active) {
                    for (int jj = 0; jj < cur_bk; ++jj) {
                        const std::size_t base = static_cast<std::size_t>(jj) * hd_z;
                        float dot = 0.0f;
                        #pragma unroll
                        for (int u = 0; u < 16; ++u) {
                            const int d = sycl::min(lane + u * 16, max_d);
                            dot += q_reg[u] * K_slm[base + static_cast<std::size_t>(d)];
                        }
                        dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                        const float m_new = sycl::fmax(m_i, dot);
                        const float alpha = (m_i <= -1e29f) ? 0.0f : sycl::native::exp2((m_i - m_new) * 1.4426950408889634f);
                        const float p = sycl::native::exp2((dot - m_new) * 1.4426950408889634f);
                        l_i = l_i * alpha + p;
                        m_i = m_new;
                        #pragma unroll
                        for (int u = 0; u < 16; ++u) {
                            const int d = sycl::min(lane + u * 16, max_d);
                            o_reg[u] = o_reg[u] * alpha + p * V_slm[base + static_cast<std::size_t>(d)];
                        }
                    }
                }
                sycl::group_barrier(grp);
            };

            // Iterate ONLY over selected block indices.
            for (int g0 = 0; g0 < n_top_cap; g0 += grp_per_tile) {
                if (tid == 0) {
                    int cnt = 0;
                    const int g_end = std::min(n_top_cap, g0 + grp_per_tile);
                    for (int gi = g0; gi < g_end; ++gi) {
                        const int blk = sg_list[gi];
                        if (blk < 0) continue;
                        const std::size_t b0 = static_cast<std::size_t>(blk) * static_cast<std::size_t>(kp);
                        for (int m = 0; m < kp && cnt < BK; ++m) {
                            const std::size_t tok = b0 + static_cast<std::size_t>(m);
                            if (tok <= pp) tok_slm[cnt++] = static_cast<std::uint32_t>(tok);
                        }
                    }
                    ntok_slm[0] = cnt;
                }
                sycl::group_barrier(grp);
                const int cur_bk = ntok_slm[0];
                if (cur_bk == 0) continue;
                attend_slm_tile(cur_bk);
            }

            // Attend causal tail [n_cells .. pp], and always preserve self-token pp if (pp+1)%kp==0 and not selected.
            if (tid == 0) {
                int cnt = 0;
                if (n_cells <= pp) {
                    for (std::size_t tok = n_cells; tok <= pp && cnt < BK; ++tok) {
                        tok_slm[cnt++] = static_cast<std::uint32_t>(tok);
                    }
                } else {
                    const int self_blk = static_cast<int>(pp / static_cast<std::size_t>(kp));
                    bool found = false;
                    for (int gi = 0; gi < n_top_cap; ++gi) {
                        if (sg_list[gi] == self_blk) { found = true; break; }
                    }
                    if (!found) tok_slm[cnt++] = static_cast<std::uint32_t>(pp);
                }
                ntok_slm[0] = cnt;
            }
            sycl::group_barrier(grp);
            if (ntok_slm[0] > 0) attend_slm_tile(ntok_slm[0]);

            if (active) {
                const float inv_l = l_i > 0.0f ? (1.0f / l_i) : 0.0f;
                const std::size_t ooff = (static_cast<std::size_t>(t) * static_cast<std::size_t>(n_heads) +
                                          static_cast<std::size_t>(h)) * hd_z;
                const float* gate_h = gate_q + ooff;
                sycl::half* out_h = out16 + ooff;
                #pragma unroll
                for (int u = 0; u < 16; ++u) {
                    const int d0 = lane + u * 16;
                    if (d0 < hd) {
                        const float g = 1.0f / (1.0f + sycl::exp(-gate_h[d0]));
                        out_h[d0] = static_cast<sycl::half>(o_reg[u] * inv_l * g);
                    }
                }
            }
        });
    });
}

// =========================================================================
// v1.1 Phase 1: Grouped FP16 ESIMD 2D-block-load XMX GEMM + strip accumulator
// =========================================================================
void kernel_grouped_xmx_f16_f32(const std::uint16_t* x_rot,
                                const std::uint16_t* w_fp16,
                                const std::uint32_t* strip_desc,
                                const std::uint32_t* tile_map,
                                float* y_out,
                                std::size_t total_m_tiles, std::size_t K, std::size_t N) {
    if (!x_rot || !w_fp16 || !strip_desc || !tile_map || !y_out ||
        total_m_tiles == 0 || (K % 16u) != 0u || (N % 128u) != 0u) return;
    auto& q = get_sycl_queue();
    constexpr int MT = 2;
    constexpr int NT = 2;
    constexpr int TM = MT * 8;    // 16
    constexpr int TN = NT * 16;   // 32
    constexpr int WGM = 2;
    constexpr int WGN = 4;
    constexpr int WG = WGM * WGN; // 8 work-items computing 32 x 128
    const std::size_t nbn = N / 128u;
    const std::size_t num_wg = total_m_tiles * nbn;
    const unsigned a_w = static_cast<unsigned>(K * 2u - 1u);
    const unsigned b_w = a_w;
    const unsigned b_h = static_cast<unsigned>(N - 1u);
    const unsigned y_w = static_cast<unsigned>(N * 4u - 1u);

    q.submit([&](sycl::handler& h) {
        struct GroupedEsimdF16GemmKernel {
            const std::uint16_t* x_rot;
            const std::uint16_t* w_fp16;
            const std::uint32_t* strip_desc;
            const std::uint32_t* tile_map;
            float* y_out;
            std::size_t nbn, K, N;
            unsigned a_w, b_w, b_h, y_w;

            auto get(syclexp::properties_tag) const {
                return syclexp::properties{sycl::ext::intel::experimental::grf_size<128>};
            }

            void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
                const std::size_t wg_id = it.get_group(0);
                const int lid = static_cast<int>(it.get_local_id(0));
                const int tm = lid / WGN;
                const int tn = lid % WGN;
                const std::size_t mt_global = wg_id / nbn;
                const std::size_t bn = wg_id % nbn;

                const std::uint32_t bi = tile_map[mt_global * 2u + 0u];
                const int local_m0 = static_cast<int>(tile_map[mt_global * 2u + 1u]);
                const std::uint32_t row0 = strip_desc[bi * 4u + 0u];
                const std::uint32_t cnt = strip_desc[bi * 4u + 1u];
                const int m0 = local_m0 + tm * TM;
                const int n0 = static_cast<int>(bn) * 128 + tn * TN;
                if (m0 >= static_cast<int>(cnt)) return;

                const std::uint32_t* Au = reinterpret_cast<const std::uint32_t*>(
                    x_rot + static_cast<std::size_t>(row0) * K);
                const std::uint32_t* Wu = reinterpret_cast<const std::uint32_t*>(
                    w_fp16 + static_cast<std::size_t>(bi) * N * K);
                float* Y = y_out + static_cast<std::size_t>(row0) * N;
                const unsigned a_h = cnt - 1u;
                const unsigned y_h = cnt - 1u;

                esimd_ns::simd<float, 128> acc[MT][NT];
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) acc[i][j] = 0.0f;

                const auto pfp = syclexp::properties{
                    esimd_ns::cache_hint_L1<esimd_ns::cache_hint::cached>,
                    esimd_ns::cache_hint_L2<esimd_ns::cache_hint::cached>};

                for (std::size_t k = 0; k < K; k += 16u) {
                    const int kd = static_cast<int>(k >> 1);
                    esimd_ns::simd<std::uint32_t, TM * 8> a =
                        esimd_ns::load_2d<std::uint32_t, 8, TM, 1, false, false>(
                            Au, a_w, a_h, a_w, kd, m0);
                    esimd_ns::simd<int, 128> b[NT];
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        esimd_ns::simd<std::uint32_t, 128> bw =
                            esimd_ns::load_2d<std::uint32_t, 8, 16, 1, true, false>(
                                Wu, b_w, b_h, b_w, kd, n0 + 16 * j);
                        b[j] = bw.template bit_cast_view<int>();
                    }
                    if (k + 32u < K) {
                        const int kp = static_cast<int>((k + 32u) >> 1);
                        esimd_ns::prefetch_2d<std::uint32_t, 8, TM, 1>(Au, a_w, a_h, a_w, kp, m0, pfp);
                        #pragma unroll
                        for (int j = 0; j < NT; ++j)
                            esimd_ns::prefetch_2d<std::uint32_t, 8, 16, 1>(Wu, b_w, b_h, b_w, kp, n0 + 16 * j, pfp);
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
                            Y, y_w, y_h, y_w, n0 + 16 * j, m0 + 8 * i, acc[i][j]);
                    }
                }
            }
        };
        h.parallel_for(sycl::nd_range<1>(num_wg * WG, WG),
                       GroupedEsimdF16GemmKernel{x_rot, w_fp16, strip_desc, tile_map, y_out,
                                                 nbn, K, N, a_w, b_w, b_h, y_w});
    });
}

void kernel_exl3_strip_post_f16(const float* d_rows,
                                 const std::int32_t* row_ex,
                                 std::uint64_t layer_base, std::uint64_t slot_bytes,
                                 std::uint64_t gu_proj_bytes, std::uint64_t d_tr_bytes,
                                 std::uint16_t* out_rows_f16,
                                 std::size_t n_rows, std::size_t embd, std::size_t ffn) {
    if (!d_rows || !row_ex || !out_rows_f16 || n_rows == 0 || (embd % 128u) != 0u) return;
    auto& q = get_sycl_queue();
    const std::size_t n_blk = embd / 128u;
    const std::size_t total_sg = n_rows * n_blk;
    auto* out16 = reinterpret_cast<sycl::half*>(out_rows_f16);
    q.parallel_for(sycl::nd_range<1>(ceil_div(total_sg, 8u) * 128u, 128u),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t gid = item.get_group(0) * 8u + sg.get_group_id()[0];
        if (gid >= total_sg) return;
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t blk = gid % n_blk;
        const std::size_t r = gid / n_blk;
        const std::int32_t ex = row_ex[r];
        const std::uint64_t sl = layer_base + static_cast<std::uint64_t>(ex) * slot_bytes;
        const auto* svh_d = reinterpret_cast<const sycl::half*>(sl + 2ull * gu_proj_bytes + d_tr_bytes) + ffn;
        const std::size_t sbase = blk * 128u + lane * 8u;
        const auto v0 = *reinterpret_cast<const sycl::float4*>(d_rows + r * embd + sbase);
        const auto v1 = *reinterpret_cast<const sycl::float4*>(d_rows + r * embd + sbase + 4u);
        float vd[8] = {v0.x(), v0.y(), v0.z(), v0.w(), v1.x(), v1.y(), v1.z(), v1.w()};
        had_r_128_sg16(sg, lane, vd);
        const auto sv = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(svh_d + sbase);
        sycl::vec<sycl::half, 8> ov;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            ov[i] = static_cast<sycl::half>(vd[i] * static_cast<float>(sv[i]));
        }
        *reinterpret_cast<sycl::vec<sycl::half, 8>*>(out16 + r * embd + sbase) = ov;
    });
}

void kernel_exl3_full_reduce_hc_f32(const std::uint16_t* d_all_f16,
                                    const std::int32_t* tok_slot_rows,
                                    const float* sel_w,
                                    const float* out_init,
                                    const float* inject,
                                    float* res_hc,
                                    int N, int n_used, std::size_t embd, int hc) {
    if (!d_all_f16 || !tok_slot_rows || !sel_w || !inject || !res_hc ||
        N <= 0 || n_used <= 0 || hc <= 0 || (embd % 128u) != 0u) return;
    auto& q = get_sycl_queue();
    const std::size_t n_blk = embd / 128u;
    const std::size_t total_sg = static_cast<std::size_t>(N) * n_blk;
    const auto* d_h = reinterpret_cast<const sycl::half*>(d_all_f16);
    q.parallel_for(sycl::nd_range<1>(ceil_div(total_sg, 8u) * 128u, 128u),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const std::size_t gid = item.get_group(0) * 8u + sg.get_group_id()[0];
        if (gid >= total_sg) return;
        const std::size_t lane = sg.get_local_id()[0];
        const std::size_t blk = gid % n_blk;
        const std::size_t t = gid / n_blk;
        const std::size_t sbase = blk * 128u + lane * 8u;
        float acc[8];
        if (out_init) {
            const auto o0 = *reinterpret_cast<const sycl::float4*>(out_init + t * embd + sbase);
            const auto o1 = *reinterpret_cast<const sycl::float4*>(out_init + t * embd + sbase + 4u);
            acc[0] = o0.x(); acc[1] = o0.y(); acc[2] = o0.z(); acc[3] = o0.w();
            acc[4] = o1.x(); acc[5] = o1.y(); acc[6] = o1.z(); acc[7] = o1.w();
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
        }
        const std::size_t t_base = t * static_cast<std::size_t>(n_used);
        for (int k = 0; k < n_used; ++k) {
            const std::int32_t row = tok_slot_rows[t_base + static_cast<std::size_t>(k)];
            if (row < 0) continue;
            const float wt = sel_w[t_base + static_cast<std::size_t>(k)];
            const auto sv = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(
                d_h + static_cast<std::size_t>(row) * embd + sbase);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] += wt * static_cast<float>(sv[i]);
        }
        for (int s = 0; s < hc; ++s) {
            const float inj = inject[t * static_cast<std::size_t>(hc) + static_cast<std::size_t>(s)];
            float* dst = res_hc + (t * static_cast<std::size_t>(hc) + static_cast<std::size_t>(s)) * embd + sbase;
            auto r0 = *reinterpret_cast<const sycl::float4*>(dst);
            auto r1 = *reinterpret_cast<const sycl::float4*>(dst + 4u);
            r0.x() += acc[0] * inj; r0.y() += acc[1] * inj; r0.z() += acc[2] * inj; r0.w() += acc[3] * inj;
            r1.x() += acc[4] * inj; r1.y() += acc[5] * inj; r1.z() += acc[6] * inj; r1.w() += acc[7] * inj;
            *reinterpret_cast<sycl::float4*>(dst) = r0;
            *reinterpret_cast<sycl::float4*>(dst + 4u) = r1;
        }
    });
}

void kernel_exl3_pref_xrot_asum_f16(const std::uint16_t* x_f16,
                                    const std::int32_t* row_tok, const std::int32_t* row_ex,
                                    std::uint64_t layer_base, std::uint64_t slot_bytes,
                                    std::uint64_t gu_proj_bytes, std::uint64_t gu_tr_bytes,
                                    std::uint16_t* x_rot_g, std::uint16_t* x_rot_u,
                                    float* asum_g, float* asum_u,
                                    std::size_t n_rows, std::size_t embd) {
    if (!x_f16 || !row_tok || !row_ex || !x_rot_g || !x_rot_u || !asum_g || !asum_u ||
        n_rows == 0 || (embd % 128u) != 0u) return;
    auto& q = get_sycl_queue();
    const std::size_t n_blk = embd / 128u;
    const auto* xh = reinterpret_cast<const sycl::half*>(x_f16);
    auto* og = reinterpret_cast<sycl::half*>(x_rot_g);
    auto* ou = reinterpret_cast<sycl::half*>(x_rot_u);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_g(16, h);
        sycl::local_accessor<float, 1> sm_u(16, h);
        h.parallel_for(sycl::nd_range<1>(n_rows * 256u, 256u),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t row = item.get_group(0);
            const std::size_t sg_id = sg.get_group_id()[0];
            const std::size_t lane = sg.get_local_id()[0];
            const std::int32_t tok = row_tok[row];
            const std::int32_t ex = row_ex[row];
            const std::uint8_t* slot = reinterpret_cast<const std::uint8_t*>(
                layer_base + static_cast<std::uint64_t>(ex) * slot_bytes);
            const auto* suh_g = reinterpret_cast<const sycl::half*>(slot + gu_tr_bytes);
            const auto* suh_u = reinterpret_cast<const sycl::half*>(slot + gu_proj_bytes + gu_tr_bytes);
            float psum_g = 0.0f, psum_u = 0.0f;
            for (std::size_t blk = sg_id; blk < n_blk; blk += 16u) {
                const std::size_t sbase = blk * 128u + lane * 8u;
                const auto xv = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(
                    xh + static_cast<std::size_t>(tok) * embd + sbase);
                const auto sgv = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(suh_g + sbase);
                const auto suv = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(suh_u + sbase);
                float vg[8], vu[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float xf = static_cast<float>(xv[i]);
                    vg[i] = xf * static_cast<float>(sgv[i]);
                    vu[i] = xf * static_cast<float>(suv[i]);
                }
                had_r_128_sg16(sg, lane, vg);
                had_r_128_sg16(sg, lane, vu);
                sycl::vec<sycl::half, 8> hg, hu;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    hg[i] = static_cast<sycl::half>(vg[i]);
                    hu[i] = static_cast<sycl::half>(vu[i]);
                    psum_g += static_cast<float>(hg[i]);
                    psum_u += static_cast<float>(hu[i]);
                }
                const std::size_t obase = row * embd + sbase;
                *reinterpret_cast<sycl::vec<sycl::half, 8>*>(og + obase) = hg;
                *reinterpret_cast<sycl::vec<sycl::half, 8>*>(ou + obase) = hu;
            }
            const float r_g = sycl::reduce_over_group(sg, psum_g, sycl::plus<float>());
            const float r_u = sycl::reduce_over_group(sg, psum_u, sycl::plus<float>());
            if (lane == 0) {
                sm_g[sg_id] = r_g;
                sm_u[sg_id] = r_u;
            }
            sycl::group_barrier(item.get_group());
            if (sg_id == 0) {
                const float tot_g = sycl::reduce_over_group(sg, sm_g[lane], sycl::plus<float>());
                const float tot_u = sycl::reduce_over_group(sg, sm_u[lane], sycl::plus<float>());
                if (lane == 0) {
                    asum_g[row] = tot_g;
                    asum_u[row] = tot_u;
                }
            }
        });
    });
}

void kernel_exl3_pref_swiglu_dprep_asum_f16(const float* yg, const float* yu,
                                            const std::int32_t* row_ex,
                                            std::uint64_t layer_base, std::uint64_t slot_bytes,
                                            std::uint64_t gu_proj_bytes, std::uint64_t gu_tr_bytes,
                                            std::uint64_t d_tr_bytes,
                                            std::uint16_t* a_rot_d, float* asum_d,
                                            std::size_t n_rows, std::size_t embd, std::size_t ffn) {
    if (!yg || !yu || !row_ex || !a_rot_d || !asum_d ||
        n_rows == 0 || (ffn % 128u) != 0u || (embd % 16u) != 0u) return;
    auto& q = get_sycl_queue();
    const std::size_t n_blk = ffn / 128u;
    auto* out = reinterpret_cast<sycl::half*>(a_rot_d);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_d(4, h);
        h.parallel_for(sycl::nd_range<1>(n_rows * 64u, 64u),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t row = item.get_group(0);
            const std::size_t sg_id = sg.get_group_id()[0];
            const std::size_t lane = sg.get_local_id()[0];
            const std::int32_t ex = row_ex[row];
            const std::uint8_t* slot = reinterpret_cast<const std::uint8_t*>(
                layer_base + static_cast<std::uint64_t>(ex) * slot_bytes);
            const auto* svh_g = reinterpret_cast<const sycl::half*>(slot + gu_tr_bytes) + embd;
            const auto* svh_u = reinterpret_cast<const sycl::half*>(slot + gu_proj_bytes + gu_tr_bytes) + embd;
            const auto* suh_d = reinterpret_cast<const sycl::half*>(slot + 2ull * gu_proj_bytes + d_tr_bytes);
            float psum_d = 0.0f;
            for (std::size_t blk = sg_id; blk < n_blk; blk += 4u) {
                const std::size_t sbase = blk * 128u + lane * 8u;
                const std::size_t fbase = row * ffn + sbase;
                const auto g0 = *reinterpret_cast<const sycl::float4*>(yg + fbase);
                const auto g1 = *reinterpret_cast<const sycl::float4*>(yg + fbase + 4u);
                const auto u0 = *reinterpret_cast<const sycl::float4*>(yu + fbase);
                const auto u1 = *reinterpret_cast<const sycl::float4*>(yu + fbase + 4u);
                float vg[8] = {g0.x(), g0.y(), g0.z(), g0.w(), g1.x(), g1.y(), g1.z(), g1.w()};
                float vu[8] = {u0.x(), u0.y(), u0.z(), u0.w(), u1.x(), u1.y(), u1.z(), u1.w()};
                had_r_128_sg16(sg, lane, vg);
                had_r_128_sg16(sg, lane, vu);
                const auto svg = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(svh_g + sbase);
                const auto svu = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(svh_u + sbase);
                const auto sud = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(suh_d + sbase);
                float va[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float gv = vg[i] * static_cast<float>(svg[i]);
                    const float uv = vu[i] * static_cast<float>(svu[i]);
                    const float act_v = (gv / (1.0f + sycl::exp(-gv))) * uv;
                    va[i] = act_v * static_cast<float>(sud[i]);
                }
                had_r_128_sg16(sg, lane, va);
                sycl::vec<sycl::half, 8> hd;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    hd[i] = static_cast<sycl::half>(va[i]);
                    psum_d += static_cast<float>(hd[i]);
                }
                *reinterpret_cast<sycl::vec<sycl::half, 8>*>(out + fbase) = hd;
            }
            const float r_d = sycl::reduce_over_group(sg, psum_d, sycl::plus<float>());
            if (lane == 0) sm_d[sg_id] = r_d;
            sycl::group_barrier(item.get_group());
            if (sg_id == 0) {
                const float tot_d = sycl::reduce_over_group(sg, lane < 4u ? sm_d[lane] : 0.0f, sycl::plus<float>());
                if (lane == 0) asum_d[row] = tot_d;
            }
        });
    });
}

// =========================================================================
// v1.1 Phase 2: QSA FP16 idx_pool + sparse-list FlashDecode + tile8_union prefill
// =========================================================================
void kernel_qsa_prep_norm_pool_f16(const float* idx_kraw, float* idx_raw_cache,
                                   const float* idx_q_raw, float* idx_q_norm_out,
                                   const float* qgate, float* qnorm_q, float* gate_q,
                                   const float* kcur, float* knorm_k,
                                   const float* idx_k_norm, const float* idx_q_norm_w,
                                   const float* attn_q_norm, const float* attn_k_norm,
                                   std::uint16_t* idx_pool_cache_f16,
                                   std::size_t pos, int n_heads, int n_kv, int hd,
                                   int idx_h, int idx_dim, int kpool, int rope_dim,
                                   float rope_theta, float rms_eps, const std::int64_t* pos_dev,
                                   std::size_t idx_raw_ring_tok) {
    auto& q = get_sycl_queue();
    const std::size_t pos_static = pos;
    const std::int64_t* pdev = pos_dev;
    const int half_r = rope_dim / 2;

    if (idx_kraw && idx_raw_cache && idx_dim > 0) {
        const bool do_pool = (idx_pool_cache_f16 != nullptr && kpool > 0);
        const std::size_t kp = static_cast<std::size_t>(do_pool ? kpool : 1);
        const float inv_k = 1.0f / static_cast<float>(kp);
        const std::size_t wg = 128;
        auto* pool_h = reinterpret_cast<sycl::half*>(idx_pool_cache_f16);
        q.submit([&](sycl::handler& ch) {
            sycl::local_accessor<float, 1> row_slm(static_cast<std::size_t>(idx_dim), ch);
            ch.parallel_for(sycl::nd_range<1>(wg, wg), [=](sycl::nd_item<1> item) {
                const std::size_t tid = item.get_local_id(0);
                const std::size_t pp = pdev ? static_cast<std::size_t>(*pdev) : pos_static;
                const std::size_t pp_row = (idx_raw_ring_tok > 0) ? (pp % idx_raw_ring_tok) : pp;
                for (int d = static_cast<int>(tid); d < idx_dim; d += 128) {
                    idx_raw_cache[pp_row * static_cast<std::size_t>(idx_dim) + d] = idx_kraw[d];
                }
                if (!do_pool) return;
                const std::size_t tt = pp + 1;
                if ((tt % kp) != 0) return;
                sycl::group_barrier(item.get_group());
                const std::size_t blk = tt / kp - 1;
                const std::size_t tok0 = blk * kp;
                float ss = 0.0f;
                for (int d = static_cast<int>(tid); d < idx_dim; d += 128) {
                    float s = 0.0f;
                    for (std::size_t m = 0; m < kp; ++m) {
                        const std::size_t tm = tok0 + m;
                        const std::size_t r_idx = (idx_raw_ring_tok > 0) ? (tm % idx_raw_ring_tok) : tm;
                        s += idx_raw_cache[r_idx * static_cast<std::size_t>(idx_dim) + d];
                    }
                    const float pv = s * inv_k;
                    row_slm[d] = pv;
                    ss += pv * pv;
                }
                ss = sycl::reduce_over_group(item.get_group(), ss, sycl::plus<float>());
                const float inv = 1.0f / sycl::sqrt(ss / static_cast<float>(idx_dim) + rms_eps);
                for (int d = static_cast<int>(tid); d < idx_dim; d += 128) {
                    row_slm[d] = row_slm[d] * inv * idx_k_norm[d];
                }
                sycl::group_barrier(item.get_group());
                if (rope_dim > 0 && half_r > 0) {
                    const float rpos = static_cast<float>(blk * kp);
                    for (int i = static_cast<int>(tid); i < half_r; i += 128) {
                        const float freq = sycl::exp2(static_cast<float>(i) * (-2.0f * sycl::log2(rope_theta) / static_cast<float>(rope_dim)));
                        const float ci = sycl::cos(rpos * freq);
                        const float si = sycl::sin(rpos * freq);
                        const float x0 = row_slm[i], x1 = row_slm[i + half_r];
                        row_slm[i] = x0 * ci - x1 * si;
                        row_slm[i + half_r] = x0 * si + x1 * ci;
                    }
                    sycl::group_barrier(item.get_group());
                }
                sycl::half* dst = pool_h + blk * static_cast<std::size_t>(idx_dim);
                for (int d = static_cast<int>(tid); d < idx_dim; d += 128) {
                    dst[d] = static_cast<sycl::half>(row_slm[d]);
                }
            });
        });
    }
    // Reuse existing Launch 3 for Q/K/idx_q norm + RoPE (no idx_pool write).
    kernel_qsa_prep_norm_f32(nullptr, nullptr, idx_q_raw, idx_q_norm_out,
                             qgate, qnorm_q, gate_q, kcur, knorm_k,
                             nullptr, idx_q_norm_w, attn_q_norm, attn_k_norm,
                             nullptr, pos, n_heads, n_kv, hd,
                             idx_h, idx_dim, 0, rope_dim, rope_theta, rms_eps, pos_dev, 0);
}

void kernel_qsa_pool_batch_pool_f16(const float* idx_raw_cache, std::uint16_t* idx_pool_cache_f16,
                                    const float* idx_k_norm,
                                    std::size_t pos0, int M, int idx_dim, int kpool,
                                    int rope_dim, float rope_theta, float rms_eps,
                                    std::size_t idx_raw_ring_tok,
                                    const std::int64_t* pos0_dev) {
    if (M <= 0 || idx_dim <= 0 || kpool <= 0 || !idx_pool_cache_f16) return;
    auto& q = get_sycl_queue();
    const std::size_t kp = static_cast<std::size_t>(kpool);
    std::size_t n_blk = 0;
    if (pos0_dev) {
        n_blk = (static_cast<std::size_t>(M) + kp - 1u) / kp + 1u;
    } else {
        const std::size_t tt_end = pos0 + static_cast<std::size_t>(M);
        const std::size_t blk_start = pos0 / kp;
        const std::size_t blk_end = tt_end / kp;
        if (blk_end <= blk_start) return;
        n_blk = blk_end - blk_start;
    }
    const std::size_t wg = 128;
    const int half_r = rope_dim / 2;
    const float inv_k = 1.0f / static_cast<float>(kpool);
    auto* pool_h = reinterpret_cast<sycl::half*>(idx_pool_cache_f16);
    q.submit([&](sycl::handler& ch) {
        sycl::local_accessor<float, 1> row_slm(static_cast<std::size_t>(idx_dim), ch);
        ch.parallel_for(sycl::nd_range<1>(n_blk * wg, wg), [=](sycl::nd_item<1> item) {
            const std::size_t base_pos = pos0_dev ? static_cast<std::size_t>(*pos0_dev) : pos0;
            const std::size_t blk_start = base_pos / kp;
            const std::size_t blk_end = (base_pos + static_cast<std::size_t>(M)) / kp;
            const std::size_t blk = blk_start + item.get_group(0);
            if (blk >= blk_end) return;
            const std::size_t tid = item.get_local_id(0);
            const std::size_t tok0 = blk * kp;
            float ss = 0.0f;
            for (int d = static_cast<int>(tid); d < idx_dim; d += 128) {
                float s = 0.0f;
                for (std::size_t m = 0; m < kp; ++m) {
                    const std::size_t tm = tok0 + m;
                    const std::size_t ridx = (idx_raw_ring_tok > 0) ? (tm % idx_raw_ring_tok) : tm;
                    s += idx_raw_cache[ridx * static_cast<std::size_t>(idx_dim) + static_cast<std::size_t>(d)];
                }
                const float pv = s * inv_k;
                row_slm[d] = pv;
                ss += pv * pv;
            }
            ss = sycl::reduce_over_group(item.get_group(), ss, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(ss / static_cast<float>(idx_dim) + rms_eps);
            for (int d = static_cast<int>(tid); d < idx_dim; d += 128) {
                row_slm[d] = row_slm[d] * inv * idx_k_norm[d];
            }
            sycl::group_barrier(item.get_group());
            if (rope_dim > 0 && half_r > 0) {
                const float rpos = static_cast<float>(tok0);
                for (int i = static_cast<int>(tid); i < half_r; i += 128) {
                    const float freq = sycl::exp2(static_cast<float>(i) * (-2.0f * sycl::log2(rope_theta) / static_cast<float>(rope_dim)));
                    const float ci = sycl::cos(rpos * freq);
                    const float si = sycl::sin(rpos * freq);
                    const float x0 = row_slm[i], x1 = row_slm[i + half_r];
                    row_slm[i] = x0 * ci - x1 * si;
                    row_slm[i + half_r] = x0 * si + x1 * ci;
                }
                sycl::group_barrier(item.get_group());
            }
            sycl::half* dst = pool_h + blk * static_cast<std::size_t>(idx_dim);
            for (int d = static_cast<int>(tid); d < idx_dim; d += 128) {
                dst[d] = static_cast<sycl::half>(row_slm[d]);
            }
        });
    });
}

void kernel_qsa_index_topk_list_ex(const float* idx_q_norm,
                                   const void* idx_pool_cache, bool idx_pool_fp16,
                                   std::int32_t* sel_groups_out, float* scores_scratch,
                                   int M, std::size_t pos0, std::size_t max_pool,
                                   int idx_h, int idx_dim, int kpool, int top_k,
                                   int n_top_cap, const std::int64_t* pos0_dev) {
    if (M <= 0 || !sel_groups_out || !scores_scratch || n_top_cap <= 0) return;
    auto& q = get_sycl_queue();
    const float inv_sqrt_d = 1.0f / sycl::sqrt(static_cast<float>(idx_dim));
    const std::size_t kp = static_cast<std::size_t>(std::max(kpool, 1));
    const std::size_t scores_per_tok = max_pool + 64u;
    const std::size_t max_top = static_cast<std::size_t>(std::min(std::max(top_k, 0) / static_cast<int>(kp), n_top_cap));
    const std::size_t dim8 = static_cast<std::size_t>(idx_dim) / 8u;
    const std::size_t dim4 = static_cast<std::size_t>(idx_dim) / 4u;
    const bool use_h8_h4 = idx_pool_fp16 && (idx_h == 4) && ((idx_dim % 8) == 0);
    const bool use_f4_h4 = (!idx_pool_fp16) && (idx_h == 4) && ((idx_dim % 4) == 0);
    const auto* pool_f16 = reinterpret_cast<const sycl::half*>(idx_pool_cache);
    const auto* pool_f32 = reinterpret_cast<const float*>(idx_pool_cache);

    // Stage 1: multi-WG vectorized scoring (saturates all 20 Xe-cores even at M=1, 104K ctx!).
    const std::size_t s_blocks = (M <= 8)
        ? std::min<std::size_t>(32u, std::max<std::size_t>(1u, ceil_div(max_pool, 256u)))
        : 1u;
    if (idx_h > 0 && idx_dim > 0) {
        q.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(M) * s_blocks * 128u, 128u),
                       [=](sycl::nd_item<1> item) {
            const std::size_t wg_id = item.get_group(0);
            const std::size_t t = wg_id / s_blocks;
            const std::size_t sb = wg_id % s_blocks;
            const std::size_t tid = item.get_local_id(0);
            const std::size_t base_pos = pos0_dev ? static_cast<std::size_t>(*pos0_dev) : pos0;
            const std::size_t n_pool = (base_pos + t + 1u) / kp;
            if (max_top >= n_pool) return;
            const std::size_t b_start = sb * 128u + tid;
            const std::size_t b_stride = s_blocks * 128u;
            float* sc = scores_scratch + t * scores_per_tok;
            const float* qh0 = idx_q_norm + t * static_cast<std::size_t>(idx_h * idx_dim);
            if (use_h8_h4) {
                const auto* q0 = reinterpret_cast<const sycl::float4*>(qh0 + 0 * idx_dim);
                const auto* q1 = reinterpret_cast<const sycl::float4*>(qh0 + 1 * idx_dim);
                const auto* q2 = reinterpret_cast<const sycl::float4*>(qh0 + 2 * idx_dim);
                const auto* q3 = reinterpret_cast<const sycl::float4*>(qh0 + 3 * idx_dim);
                for (std::size_t b = b_start; b < n_pool; b += b_stride) {
                    const auto* kb = reinterpret_cast<const sycl::vec<sycl::half, 8>*>(
                        pool_f16 + b * static_cast<std::size_t>(idx_dim));
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    for (std::size_t k = 0; k < dim8; ++k) {
                        const auto kv = kb[k];
                        const float k0 = static_cast<float>(kv[0]), k1 = static_cast<float>(kv[1]);
                        const float k2 = static_cast<float>(kv[2]), k3 = static_cast<float>(kv[3]);
                        const float k4 = static_cast<float>(kv[4]), k5 = static_cast<float>(kv[5]);
                        const float k6 = static_cast<float>(kv[6]), k7 = static_cast<float>(kv[7]);
                        const sycl::float4 a0 = q0[2 * k], b0 = q0[2 * k + 1];
                        const sycl::float4 a1 = q1[2 * k], b1 = q1[2 * k + 1];
                        const sycl::float4 a2 = q2[2 * k], b2 = q2[2 * k + 1];
                        const sycl::float4 a3 = q3[2 * k], b3 = q3[2 * k + 1];
                        d0 += a0.x()*k0 + a0.y()*k1 + a0.z()*k2 + a0.w()*k3 + b0.x()*k4 + b0.y()*k5 + b0.z()*k6 + b0.w()*k7;
                        d1 += a1.x()*k0 + a1.y()*k1 + a1.z()*k2 + a1.w()*k3 + b1.x()*k4 + b1.y()*k5 + b1.z()*k6 + b1.w()*k7;
                        d2 += a2.x()*k0 + a2.y()*k1 + a2.z()*k2 + a2.w()*k3 + b2.x()*k4 + b2.y()*k5 + b2.z()*k6 + b2.w()*k7;
                        d3 += a3.x()*k0 + a3.y()*k1 + a3.z()*k2 + a3.w()*k3 + b3.x()*k4 + b3.y()*k5 + b3.z()*k6 + b3.w()*k7;
                    }
                    float s = 0.0f;
                    if (d0 > 0.0f) s += d0;
                    if (d1 > 0.0f) s += d1;
                    if (d2 > 0.0f) s += d2;
                    if (d3 > 0.0f) s += d3;
                    sc[b] = s * inv_sqrt_d;
                }
            } else if (use_f4_h4) {
                const auto* q0 = reinterpret_cast<const sycl::float4*>(qh0 + 0 * idx_dim);
                const auto* q1 = reinterpret_cast<const sycl::float4*>(qh0 + 1 * idx_dim);
                const auto* q2 = reinterpret_cast<const sycl::float4*>(qh0 + 2 * idx_dim);
                const auto* q3 = reinterpret_cast<const sycl::float4*>(qh0 + 3 * idx_dim);
                for (std::size_t b = b_start; b < n_pool; b += b_stride) {
                    const auto* kb = reinterpret_cast<const sycl::float4*>(
                        pool_f32 + b * static_cast<std::size_t>(idx_dim));
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    for (std::size_t k = 0; k < dim4; ++k) {
                        const sycl::float4 kv = kb[k];
                        const sycl::float4 v0 = q0[k], v1 = q1[k], v2 = q2[k], v3 = q3[k];
                        d0 += v0.x()*kv.x() + v0.y()*kv.y() + v0.z()*kv.z() + v0.w()*kv.w();
                        d1 += v1.x()*kv.x() + v1.y()*kv.y() + v1.z()*kv.z() + v1.w()*kv.w();
                        d2 += v2.x()*kv.x() + v2.y()*kv.y() + v2.z()*kv.z() + v2.w()*kv.w();
                        d3 += v3.x()*kv.x() + v3.y()*kv.y() + v3.z()*kv.z() + v3.w()*kv.w();
                    }
                    float s = 0.0f;
                    if (d0 > 0.0f) s += d0;
                    if (d1 > 0.0f) s += d1;
                    if (d2 > 0.0f) s += d2;
                    if (d3 > 0.0f) s += d3;
                    sc[b] = s * inv_sqrt_d;
                }
            } else {
                for (std::size_t b = b_start; b < n_pool; b += b_stride) {
                    float score = 0.0f;
                    for (int h = 0; h < idx_h; ++h) {
                        const float* qh = qh0 + static_cast<std::size_t>(h * idx_dim);
                        float dot = 0.0f;
                        if (idx_pool_fp16) {
                            const sycl::half* kb = pool_f16 + b * static_cast<std::size_t>(idx_dim);
                            for (int d = 0; d < idx_dim; ++d) dot += qh[d] * static_cast<float>(kb[d]);
                        } else {
                            const float* kb = pool_f32 + b * static_cast<std::size_t>(idx_dim);
                            for (int d = 0; d < idx_dim; ++d) dot += qh[d] * kb[d];
                        }
                        if (dot > 0.0f) score += dot;
                    }
                    sc[b] = score * inv_sqrt_d;
                }
            }
        });
    }

    // Stage 2: Exact 4-pass MSB-first 8-bit radix select -> compact sel_groups list.
    q.submit([&](sycl::handler& ch) {
        sycl::local_accessor<std::uint32_t, 1> sm_hist(256, ch);
        sycl::local_accessor<std::uint32_t, 1> sm_ctrl(4, ch);
        ch.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(M) * 128u, 128u),
                        [=](sycl::nd_item<1> item) {
            const std::size_t t = item.get_group(0);
            const std::size_t tid = item.get_local_id(0);
            const std::size_t base_pos = pos0_dev ? static_cast<std::size_t>(*pos0_dev) : pos0;
            const std::size_t n_pool = (base_pos + t + 1u) / kp;
            const std::size_t n_top = sycl::min(n_pool, max_top);
            std::int32_t* dst = sel_groups_out + t * static_cast<std::size_t>(n_top_cap);

            if (n_top >= n_pool || idx_h <= 0 || idx_dim <= 0) {
                for (int i = static_cast<int>(tid); i < n_top_cap; i += 128) {
                    dst[i] = (static_cast<std::size_t>(i) < n_pool) ? i : -1;
                }
                return;
            }
            float* sc = scores_scratch + t * scores_per_tok;
            if (tid == 0) {
                sm_ctrl[0] = 0u;
                sm_ctrl[1] = 0u;
                sm_ctrl[2] = static_cast<std::uint32_t>(n_top);
                sm_ctrl[3] = 0u;
            }
            sycl::group_barrier(item.get_group());
            for (int pass = 0; pass < 4; ++pass) {
                const std::uint32_t shift = static_cast<std::uint32_t>(24 - pass * 8);
                const std::uint32_t prefix = sm_ctrl[0];
                const std::uint32_t mask = sm_ctrl[1];
                sm_hist[tid] = 0u;
                sm_hist[tid + 128] = 0u;
                sycl::group_barrier(item.get_group());
                for (std::size_t b = tid; b < n_pool; b += 128) {
                    const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(sc[b]);
                    const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                    if ((ord & mask) == prefix) {
                        const std::uint32_t bin = (ord >> shift) & 0xFFu;
                        sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                         sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(sm_hist[bin]).fetch_add(1u);
                    }
                }
                sycl::group_barrier(item.get_group());
                if (tid == 0) {
                    std::uint32_t rem = sm_ctrl[2];
                    std::uint32_t chosen = 0u;
                    for (int bin = 255; bin >= 0; --bin) {
                        const std::uint32_t cnt = sm_hist[bin];
                        if (rem <= cnt) { chosen = static_cast<std::uint32_t>(bin); break; }
                        rem -= cnt;
                    }
                    sm_ctrl[0] = prefix | (chosen << shift);
                    sm_ctrl[1] = mask | (0xFFu << shift);
                    sm_ctrl[2] = rem;
                }
                sycl::group_barrier(item.get_group());
            }
            const std::uint32_t thresh_ord = sm_ctrl[0];
            for (std::size_t b = tid; b < n_pool; b += 128) {
                const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(sc[b]);
                const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                if (ord > thresh_ord) {
                    const std::uint32_t slot = sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                                                sycl::memory_scope::work_group,
                                                                sycl::access::address_space::local_space>(sm_ctrl[3]).fetch_add(1u);
                    if (slot < static_cast<std::uint32_t>(n_top_cap)) dst[slot] = static_cast<std::int32_t>(b);
                }
            }
            sycl::group_barrier(item.get_group());
            if (tid == 0) {
                std::uint32_t cur = sm_ctrl[3];
                std::uint32_t tie_need = sm_ctrl[2];
                for (std::size_t b = 0; b < n_pool && tie_need > 0u && cur < static_cast<std::uint32_t>(n_top_cap); ++b) {
                    const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(sc[b]);
                    const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                    if (ord == thresh_ord) { dst[cur++] = static_cast<std::int32_t>(b); --tie_need; }
                }
                while (cur < static_cast<std::uint32_t>(n_top_cap)) dst[cur++] = -1;
            }
        });
    });
}

void kernel_qsa_attention_sparse_list_flash_q8(std::int8_t* k_code, std::int8_t* v_code,
                                               std::uint16_t* k_scale, std::uint16_t* v_scale,
                                               std::size_t max_tok,
                                               const float* q_norm, const float* k_new, const float* v_new,
                                               const float* gate_q,
                                               const std::int32_t* sel_groups,
                                               std::uint16_t* out_gated_f16,
                                               int M, std::size_t pos0,
                                               int n_heads, int n_kv, int hd,
                                               int kpool, int n_top_cap,
                                               const std::int64_t* pos0_dev) {
    if (M <= 0 || M > 8 || n_heads <= 0 || n_kv <= 0 || hd <= 0 || hd > 256 ||
        !sel_groups || n_top_cap <= 0 || (n_heads % n_kv) != 0) return;
    (void)max_tok;
    auto& q = get_sycl_queue();
    const std::size_t kv_dim = static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(hd);
    const std::size_t hd_z = static_cast<std::size_t>(hd);
    const std::size_t hd4 = hd_z / 4u;
    const std::size_t ng = (hd_z + 63u) / 64u;
    const std::size_t scale_tok = static_cast<std::size_t>(n_kv) * ng;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int gqa = n_heads / n_kv;
    const int kp = std::max(kpool, 1);

    // 1) Append & quantize M new K/V rows (graph-safe via pos0_dev).
    {
        const std::size_t total_groups = static_cast<std::size_t>(M) * static_cast<std::size_t>(n_kv) * ng * 2u;
        constexpr std::size_t SG = 16;
        q.parallel_for(sycl::nd_range<1>(total_groups * SG, SG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t gidx = item.get_group(0);
            const std::size_t is_v = gidx % 2u;
            const std::size_t rest = gidx / 2u;
            const std::size_t g = rest % ng;
            const std::size_t h = (rest / ng) % static_cast<std::size_t>(n_kv);
            const std::size_t r = rest / (ng * static_cast<std::size_t>(n_kv));
            const std::size_t base_pos = pos0_dev ? static_cast<std::size_t>(*pos0_dev) : pos0;
            const std::size_t tok = base_pos + r;
            const std::size_t d0 = g * 64u;
            const std::size_t d1 = sycl::min(hd_z, d0 + 64u);
            const std::size_t count = d1 - d0;
            const float* src_row = (is_v ? v_new : k_new) + r * kv_dim + h * hd_z;
            float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float local_amax = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t loc = lane * 4u + static_cast<std::size_t>(k);
                if (loc < count) {
                    const float v = src_row[d0 + loc];
                    vals[k] = v;
                    const float av = sycl::fabs(v);
                    if (av > local_amax) local_amax = av;
                }
            }
            const float amax = sycl::reduce_over_group(sg, local_amax, sycl::maximum<float>());
            const float sc_raw = (amax > 1e-12f) ? sycl::fmin(amax / 127.0f, 65504.0f) : 0.0f;
            const sycl::half sh = static_cast<sycl::half>(sc_raw);
            const float sc_q = static_cast<float>(sh);
            const float inv = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
            const std::size_t sidx = tok * scale_tok + h * ng + g;
            if (lane == 0) (is_v ? v_scale : k_scale)[sidx] = sycl::bit_cast<std::uint16_t>(sh);
            std::int8_t* dst = (is_v ? v_code : k_code) + tok * kv_dim + h * hd_z + d0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t loc = lane * 4u + static_cast<std::size_t>(k);
                if (loc < count) {
                    const float v = vals[k] * inv;
                    int qi = static_cast<int>(v + (v >= 0.0f ? 0.5f : -0.5f));
                    qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
                    dst[loc] = static_cast<std::int8_t>(qi);
                }
            }
        });
    }

    // 2) Split-KV FlashDecode strictly over the n_top_cap selected groups + unpooled tail.
    int nsplit = (M == 1) ? 32 : 16;
    if (const char* ns_env = bm_getenv_cstr("BATTLEMAGE_QSA_FD_NSPLIT")) {
        const int forced = std::atoi(ns_env);
        if (forced >= 1 && forced <= 64) nsplit = forced;
    }
    const int NSPLIT = nsplit;
    const std::size_t nsplit_z = static_cast<std::size_t>(NSPLIT);
    const std::size_t q_total = static_cast<std::size_t>(M) * static_cast<std::size_t>(n_heads);
    const std::size_t m_bytes = ((q_total * nsplit_z * sizeof(float)) + 255u) & ~std::size_t(255u);
    const std::size_t l_bytes = m_bytes;
    const std::size_t o_bytes = q_total * nsplit_z * hd_z * sizeof(float);
    auto* base_ptr = static_cast<std::uint8_t*>(get_sycl_scratch(m_bytes + l_bytes + o_bytes));
    auto* partial_m = reinterpret_cast<float*>(base_ptr);
    auto* partial_l = reinterpret_cast<float*>(base_ptr + m_bytes);
    auto* partial_o = reinterpret_cast<float*>(base_ptr + m_bytes + l_bytes);

    // Split item = 1 selected group (index 0..n_top_cap-1) or the tail sentinel (index n_top_cap).
    const int total_items = n_top_cap + 1;
    const int chunk = (total_items + NSPLIT - 1) / NSPLIT;
    constexpr int BK = 16;
    const std::size_t WG = static_cast<std::size_t>(gqa) * 16u;
    const std::size_t total_wg = static_cast<std::size_t>(M) * static_cast<std::size_t>(n_kv) * nsplit_z;
    const bool use_char4 = ((hd_z % 4u) == 0u);
    const int grp_per_tile = (kp <= BK) ? (BK / kp) : 1;

    q.submit([&](sycl::handler& ch) {
        sycl::local_accessor<float, 1> K_slm(static_cast<std::size_t>(BK) * hd_z, ch);
        sycl::local_accessor<float, 1> V_slm(static_cast<std::size_t>(BK) * hd_z, ch);
        sycl::local_accessor<std::uint32_t, 1> tok_slm(BK, ch);
        sycl::local_accessor<int, 1> ntok_slm(1, ch);
        ch.parallel_for(sycl::nd_range<1>(total_wg * WG, WG),
                        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto grp = item.get_group();
            auto sg = item.get_sub_group();
            const std::size_t wg_id = item.get_group(0);
            const std::size_t split_id = wg_id % nsplit_z;
            const std::size_t rem = wg_id / nsplit_z;
            const int kv_h = static_cast<int>(rem % static_cast<std::size_t>(n_kv));
            const int t = static_cast<int>(rem / static_cast<std::size_t>(n_kv));
            const int sg_id = static_cast<int>(sg.get_group_id()[0]);
            const int lane = static_cast<int>(sg.get_local_id()[0]);
            const std::size_t tid = item.get_local_id(0);
            const int h = kv_h * gqa + sg_id;
            const std::size_t qidx = static_cast<std::size_t>(t) * static_cast<std::size_t>(n_heads) + static_cast<std::size_t>(h);
            const int i_begin = static_cast<int>(split_id) * chunk;
            const int i_end = sycl::min(total_items, i_begin + chunk);
            if (i_begin >= i_end) {
                if (lane == 0) {
                    partial_m[qidx * nsplit_z + split_id] = -1e30f;
                    partial_l[qidx * nsplit_z + split_id] = 0.0f;
                }
                return;
            }
            const std::size_t base_pos = pos0_dev ? static_cast<std::size_t>(*pos0_dev) : pos0;
            const std::size_t pp = base_pos + static_cast<std::size_t>(t);
            const std::size_t n_cells = ((pp + 1u) / static_cast<std::size_t>(kp)) * static_cast<std::size_t>(kp);
            const std::int32_t* sg_list = sel_groups + static_cast<std::size_t>(t) * static_cast<std::size_t>(n_top_cap);
            const int max_d = hd - 1;

            float q_reg[16];
            float o_reg[16];
            const float* qh = q_norm + qidx * hd_z;
            #pragma unroll
            for (int u = 0; u < 16; ++u) {
                const int d = lane + u * 16;
                q_reg[u] = (d < hd) ? qh[d] : 0.0f;
                o_reg[u] = 0.0f;
            }
            float m_i = -1e30f;
            float l_i = 0.0f;

            auto attend_tile = [&](int cur_bk) {
                if (cur_bk <= 0) return;
                if (use_char4) {
                    const std::size_t load_n = static_cast<std::size_t>(cur_bk) * hd4;
                    for (std::size_t idx = tid; idx < load_n; idx += WG) {
                        const std::size_t jj = idx / hd4;
                        const std::size_t d = (idx % hd4) * 4u;
                        const std::size_t j = tok_slm[jj];
                        const std::size_t kv_off = j * kv_dim + static_cast<std::size_t>(kv_h) * hd_z + d;
                        const std::size_t s_idx = j * scale_tok + static_cast<std::size_t>(kv_h) * ng + (d >> 6);
                        const float sk = static_cast<float>(sycl::bit_cast<sycl::half>(k_scale[s_idx]));
                        const float sv = static_cast<float>(sycl::bit_cast<sycl::half>(v_scale[s_idx]));
                        const sycl::char4 kc = *reinterpret_cast<const sycl::char4*>(k_code + kv_off);
                        const sycl::char4 vc = *reinterpret_cast<const sycl::char4*>(v_code + kv_off);
                        const std::size_t loc = jj * hd_z + d;
                        K_slm[loc + 0] = static_cast<float>(kc.x()) * sk;
                        K_slm[loc + 1] = static_cast<float>(kc.y()) * sk;
                        K_slm[loc + 2] = static_cast<float>(kc.z()) * sk;
                        K_slm[loc + 3] = static_cast<float>(kc.w()) * sk;
                        V_slm[loc + 0] = static_cast<float>(vc.x()) * sv;
                        V_slm[loc + 1] = static_cast<float>(vc.y()) * sv;
                        V_slm[loc + 2] = static_cast<float>(vc.z()) * sv;
                        V_slm[loc + 3] = static_cast<float>(vc.w()) * sv;
                    }
                } else {
                    const std::size_t load_n = static_cast<std::size_t>(cur_bk) * hd_z;
                    for (std::size_t idx = tid; idx < load_n; idx += WG) {
                        const std::size_t jj = idx / hd_z;
                        const std::size_t d = idx % hd_z;
                        const std::size_t j = tok_slm[jj];
                        const std::size_t kv_off = j * kv_dim + static_cast<std::size_t>(kv_h) * hd_z + d;
                        const std::size_t s_idx = j * scale_tok + static_cast<std::size_t>(kv_h) * ng + (d / 64u);
                        const float sk = static_cast<float>(sycl::bit_cast<sycl::half>(k_scale[s_idx]));
                        const float sv = static_cast<float>(sycl::bit_cast<sycl::half>(v_scale[s_idx]));
                        K_slm[jj * hd_z + d] = static_cast<float>(k_code[kv_off]) * sk;
                        V_slm[jj * hd_z + d] = static_cast<float>(v_code[kv_off]) * sv;
                    }
                }
                sycl::group_barrier(grp);
                for (int jj = 0; jj < cur_bk; ++jj) {
                    const std::size_t base = static_cast<std::size_t>(jj) * hd_z;
                    float dot = 0.0f;
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        const int d = sycl::min(lane + u * 16, max_d);
                        dot += q_reg[u] * K_slm[base + static_cast<std::size_t>(d)];
                    }
                    dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                    const float m_new = sycl::fmax(m_i, dot);
                    const float alpha = (m_i <= -1e29f) ? 0.0f : sycl::native::exp2((m_i - m_new) * 1.4426950408889634f);
                    const float p = sycl::native::exp2((dot - m_new) * 1.4426950408889634f);
                    l_i = l_i * alpha + p;
                    m_i = m_new;
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        const int d = sycl::min(lane + u * 16, max_d);
                        o_reg[u] = o_reg[u] * alpha + p * V_slm[base + static_cast<std::size_t>(d)];
                    }
                }
                sycl::group_barrier(grp);
            };

            const int g_end_max = sycl::min(i_end, n_top_cap);
            for (int g0 = i_begin; g0 < g_end_max; g0 += grp_per_tile) {
                if (tid == 0) {
                    int cnt = 0;
                    const int g_end = sycl::min(g_end_max, g0 + grp_per_tile);
                    for (int gi = g0; gi < g_end; ++gi) {
                        const int blk = sg_list[gi];
                        if (blk < 0) continue;
                        const std::size_t b0 = static_cast<std::size_t>(blk) * static_cast<std::size_t>(kp);
                        for (int m = 0; m < kp && cnt < BK; ++m) {
                            const std::size_t tok = b0 + static_cast<std::size_t>(m);
                            if (tok <= pp) tok_slm[cnt++] = static_cast<std::uint32_t>(tok);
                        }
                    }
                    ntok_slm[0] = cnt;
                }
                sycl::group_barrier(grp);
                const int cur_bk = ntok_slm[0];
                if (cur_bk > 0) attend_tile(cur_bk);
            }
            if (i_end == total_items) {
                if (tid == 0) {
                    int cnt = 0;
                    if (n_cells <= pp) {
                        for (std::size_t tok = n_cells; tok <= pp && cnt < BK; ++tok) {
                            tok_slm[cnt++] = static_cast<std::uint32_t>(tok);
                        }
                    } else {
                        const int self_blk = static_cast<int>(pp / static_cast<std::size_t>(kp));
                        bool found = false;
                        for (int gi = 0; gi < n_top_cap; ++gi) {
                            if (sg_list[gi] == self_blk) { found = true; break; }
                        }
                        if (!found) tok_slm[cnt++] = static_cast<std::uint32_t>(pp);
                    }
                    ntok_slm[0] = cnt;
                }
                sycl::group_barrier(grp);
                if (ntok_slm[0] > 0) attend_tile(ntok_slm[0]);
            }

            if (lane == 0) {
                partial_m[qidx * nsplit_z + split_id] = m_i;
                partial_l[qidx * nsplit_z + split_id] = l_i;
            }
            if (l_i > 0.0f) {
                float* od = partial_o + (qidx * nsplit_z + split_id) * hd_z;
                #pragma unroll
                for (int u = 0; u < 16; ++u) {
                    const int d = lane + u * 16;
                    if (d < hd) od[d] = o_reg[u];
                }
            }
        });
    });

    // Pass 2: Log-Sum-Exp merge across splits + sigmoid output gate.
    auto* out16 = reinterpret_cast<sycl::half*>(out_gated_f16);
    constexpr std::size_t WGR = 128;
    q.submit([&](sycl::handler& ch) {
        sycl::local_accessor<float, 1> slm_w(64, ch);
        ch.parallel_for(sycl::nd_range<1>(q_total * WGR, WGR),
                        [=](sycl::nd_item<1> item) {
            auto grp = item.get_group();
            const std::size_t qidx = item.get_group(0);
            const std::size_t tid = item.get_local_id(0);
            float gm = -1e30f;
            if (tid < nsplit_z) gm = partial_m[qidx * nsplit_z + tid];
            gm = sycl::reduce_over_group(grp, gm, sycl::maximum<float>());
            float w = 0.0f;
            if (tid < nsplit_z) {
                const float li = partial_l[qidx * nsplit_z + tid];
                if (li > 0.0f && gm > -1e29f) {
                    w = li * sycl::native::exp2((partial_m[qidx * nsplit_z + tid] - gm) * 1.4426950408889634f);
                }
                slm_w[tid] = w;
            }
            const float sum_l = sycl::reduce_over_group(grp, w, sycl::plus<float>());
            sycl::group_barrier(grp);
            const float inv_l = (sum_l > 0.0f) ? (1.0f / sum_l) : 0.0f;
            const std::size_t ooff = qidx * hd_z;
            for (int d = static_cast<int>(tid); d < hd; d += static_cast<int>(WGR)) {
                float acc = 0.0f;
                for (std::size_t s = 0; s < nsplit_z; ++s) {
                    const float ws = slm_w[s];
                    if (ws > 0.0f) {
                        const float li = partial_l[qidx * nsplit_z + s];
                        acc += (ws / li) * partial_o[(qidx * nsplit_z + s) * hd_z + static_cast<std::size_t>(d)];
                    }
                }
                const float g = 1.0f / (1.0f + sycl::exp(-gate_q[ooff + static_cast<std::size_t>(d)]));
                out16[ooff + static_cast<std::size_t>(d)] = static_cast<sycl::half>(acc * inv_l * g);
            }
        });
    });
}

void kernel_qsa_attention_sparse_list_tile8_q8(std::int8_t* k_code, std::int8_t* v_code,
                                               std::uint16_t* k_scale, std::uint16_t* v_scale,
                                               std::size_t max_tok,
                                               const float* q_norm, const float* k_new, const float* v_new,
                                               const float* gate_q,
                                               const std::int32_t* sel_groups,
                                               std::uint16_t* out_gated_f16,
                                               int M, std::size_t pos0,
                                               int n_heads, int n_kv, int hd,
                                               int kpool, int n_top_cap,
                                               std::size_t max_pool) {
    if (M <= 0 || n_heads <= 0 || n_kv <= 0 || hd <= 0 || !sel_groups || n_top_cap <= 0) return;
    if (max_pool > 32768u || hd > 256 || kpool > 8) {
        kernel_qsa_attention_sparse_list_flash_q8(k_code, v_code, k_scale, v_scale, max_tok,
                                                  q_norm, k_new, v_new, gate_q, sel_groups,
                                                  out_gated_f16, M, pos0, n_heads, n_kv, hd,
                                                  kpool, n_top_cap, nullptr);
        return;
    }
    auto& q = get_sycl_queue();
    const std::size_t kv_dim = static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(hd);
    const std::size_t hd_z = static_cast<std::size_t>(hd);
    const std::size_t hd4 = hd_z / 4u;
    const std::size_t ng = (hd_z + 63u) / 64u;
    const std::size_t scale_tok = static_cast<std::size_t>(n_kv) * ng;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int gqa = n_heads / n_kv;
    const int kp = std::max(kpool, 1);
    auto* out16 = reinterpret_cast<sycl::half*>(out_gated_f16);

    // 1) Append & quantize new K/V rows into KV-Q8.
    {
        const std::size_t total_groups = static_cast<std::size_t>(M) * static_cast<std::size_t>(n_kv) * ng * 2u;
        constexpr std::size_t SG = 16;
        q.parallel_for(sycl::nd_range<1>(total_groups * SG, SG),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::size_t lane = sg.get_local_id()[0];
            const std::size_t gidx = item.get_group(0);
            const std::size_t is_v = gidx % 2u;
            const std::size_t rest = gidx / 2u;
            const std::size_t g = rest % ng;
            const std::size_t h = (rest / ng) % static_cast<std::size_t>(n_kv);
            const std::size_t r = rest / (ng * static_cast<std::size_t>(n_kv));
            const std::size_t tok = pos0 + r;
            const std::size_t d0 = g * 64u;
            const std::size_t d1 = sycl::min(hd_z, d0 + 64u);
            const std::size_t count = d1 - d0;
            const float* src_row = (is_v ? v_new : k_new) + r * kv_dim + h * hd_z;
            float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float local_amax = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t loc = lane * 4u + static_cast<std::size_t>(k);
                if (loc < count) {
                    const float v = src_row[d0 + loc];
                    vals[k] = v;
                    const float av = sycl::fabs(v);
                    if (av > local_amax) local_amax = av;
                }
            }
            const float amax = sycl::reduce_over_group(sg, local_amax, sycl::maximum<float>());
            const float sc_raw = (amax > 1e-12f) ? sycl::fmin(amax / 127.0f, 65504.0f) : 0.0f;
            const sycl::half sh = static_cast<sycl::half>(sc_raw);
            const float sc_q = static_cast<float>(sh);
            const float inv = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
            const std::size_t sidx = tok * scale_tok + h * ng + g;
            if (lane == 0) (is_v ? v_scale : k_scale)[sidx] = sycl::bit_cast<std::uint16_t>(sh);
            std::int8_t* dst = (is_v ? v_code : k_code) + tok * kv_dim + h * hd_z + d0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t loc = lane * 4u + static_cast<std::size_t>(k);
                if (loc < count) {
                    const float v = vals[k] * inv;
                    int qi = static_cast<int>(v + (v >= 0.0f ? 0.5f : -0.5f));
                    qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
                    dst[loc] = static_cast<std::int8_t>(qi);
                }
            }
        });
    }

    // 2) Tile-8 Union Sparse-List Q8 Attention:
    //    1 WG (128 threads = 8 SGs) handles 8 adjacent query tokens x 1 query head h.
    //    SLM bitmask bmask[n_words] (4 x uint8_t/word) deduplicates selected KV blocks across all 8 tokens!
    //    Each byte stores the exact 8-bit token membership mask. K/V staged in BK=8 FP32 SLM (16 KB).
    constexpr int BT = 8;
    constexpr int BK = 8;
    constexpr std::size_t WG = 128;
    const std::size_t n_tiles = ceil_div(static_cast<std::size_t>(M), static_cast<std::size_t>(BT));
    const std::size_t n_words = std::max<std::size_t>(1u, ceil_div(max_pool, 4u));
    const std::size_t num_wg = n_tiles * static_cast<std::size_t>(n_heads);
    const bool use_char4 = ((hd_z % 4u) == 0u);

    q.submit([&](sycl::handler& ch) {
        sycl::local_accessor<std::uint32_t, 1> bmask_words(n_words, ch);
        sycl::local_accessor<float, 1> K_slm(static_cast<std::size_t>(BK) * hd_z, ch);
        sycl::local_accessor<float, 1> V_slm(static_cast<std::size_t>(BK) * hd_z, ch);
        sycl::local_accessor<std::uint32_t, 1> tok_slm(BK, ch);
        sycl::local_accessor<std::uint32_t, 1> mask_slm(BK, ch);
        sycl::local_accessor<std::size_t, 1> ntok_slm(2, ch);
        ch.parallel_for(sycl::nd_range<1>(num_wg * WG, WG),
                        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto grp = item.get_group();
            auto sg = item.get_sub_group();
            const int bt = static_cast<int>(sg.get_group_id()[0]); // 0..7 token within tile
            const int lane = static_cast<int>(sg.get_local_id()[0]);
            const std::size_t tid = item.get_local_id(0);
            const std::size_t wg_id = item.get_group(0);
            const std::size_t tile_id = wg_id / static_cast<std::size_t>(n_heads);
            const int h = static_cast<int>(wg_id % static_cast<std::size_t>(n_heads));
            const int kv_h = h / gqa;
            const int t0 = static_cast<int>(tile_id) * BT;
            const int cur_bt = sycl::min(BT, M - t0);
            const int t = t0 + bt;
            const bool active = (bt < cur_bt);
            const std::size_t max_pp = pos0 + static_cast<std::size_t>(t0 + cur_bt - 1);
            const std::size_t n_pool_max = sycl::min(max_pool, (max_pp + 1u) / static_cast<std::size_t>(kp));
            const std::size_t nw_active = ceil_div(n_pool_max, 4u);
            const int max_d = hd - 1;

            // Zero SLM membership words covering [0..n_pool_max).
            for (std::size_t w = tid; w < nw_active; w += WG) bmask_words[w] = 0u;
            sycl::group_barrier(grp);

            // Populate deduplicated union + 8-bit membership masks.
            const std::size_t total_sel = static_cast<std::size_t>(cur_bt) * static_cast<std::size_t>(n_top_cap);
            for (std::size_t idx = tid; idx < total_sel; idx += WG) {
                const int lbt = static_cast<int>(idx / static_cast<std::size_t>(n_top_cap));
                const int gi = static_cast<int>(idx % static_cast<std::size_t>(n_top_cap));
                const int blk = sel_groups[static_cast<std::size_t>(t0 + lbt) * static_cast<std::size_t>(n_top_cap) +
                                           static_cast<std::size_t>(gi)];
                if (blk >= 0 && static_cast<std::size_t>(blk) < n_pool_max) {
                    const std::uint32_t widx = static_cast<std::uint32_t>(blk) >> 2;
                    const std::uint32_t shift = (static_cast<std::uint32_t>(blk) & 3u) * 8u;
                    const std::uint32_t bit = (1u << static_cast<std::uint32_t>(lbt)) << shift;
                    sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                     sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(bmask_words[widx]).fetch_or(bit);
                }
            }

            float q_reg[16];
            float o_reg[16];
            #pragma unroll
            for (int u = 0; u < 16; ++u) { q_reg[u] = 0.0f; o_reg[u] = 0.0f; }
            float m_i = -1e30f;
            float l_i = 0.0f;
            if (active) {
                const float* qh = q_norm + (static_cast<std::size_t>(t) * static_cast<std::size_t>(n_heads) +
                                            static_cast<std::size_t>(h)) * hd_z;
                #pragma unroll
                for (int u = 0; u < 16; ++u) {
                    const int d = lane + u * 16;
                    if (d < hd) q_reg[u] = qh[d];
                }
            }
            sycl::group_barrier(grp);

            const std::uint32_t my_bit = 1u << static_cast<std::uint32_t>(bt);
            auto attend_union_tile = [&](int cur_bk) {
                if (cur_bk <= 0) return;
                if (use_char4) {
                    const std::size_t load_n = static_cast<std::size_t>(cur_bk) * hd4;
                    for (std::size_t idx = tid; idx < load_n; idx += WG) {
                        const std::size_t jj = idx / hd4;
                        const std::size_t d = (idx % hd4) * 4u;
                        const std::size_t j = tok_slm[jj];
                        const std::size_t kv_off = j * kv_dim + static_cast<std::size_t>(kv_h) * hd_z + d;
                        const std::size_t s_idx = j * scale_tok + static_cast<std::size_t>(kv_h) * ng + (d >> 6);
                        const float sk = static_cast<float>(sycl::bit_cast<sycl::half>(k_scale[s_idx]));
                        const float sv = static_cast<float>(sycl::bit_cast<sycl::half>(v_scale[s_idx]));
                        const sycl::char4 kc = *reinterpret_cast<const sycl::char4*>(k_code + kv_off);
                        const sycl::char4 vc = *reinterpret_cast<const sycl::char4*>(v_code + kv_off);
                        const std::size_t loc = jj * hd_z + d;
                        K_slm[loc + 0] = static_cast<float>(kc.x()) * sk;
                        K_slm[loc + 1] = static_cast<float>(kc.y()) * sk;
                        K_slm[loc + 2] = static_cast<float>(kc.z()) * sk;
                        K_slm[loc + 3] = static_cast<float>(kc.w()) * sk;
                        V_slm[loc + 0] = static_cast<float>(vc.x()) * sv;
                        V_slm[loc + 1] = static_cast<float>(vc.y()) * sv;
                        V_slm[loc + 2] = static_cast<float>(vc.z()) * sv;
                        V_slm[loc + 3] = static_cast<float>(vc.w()) * sv;
                    }
                } else {
                    const std::size_t load_n = static_cast<std::size_t>(cur_bk) * hd_z;
                    for (std::size_t idx = tid; idx < load_n; idx += WG) {
                        const std::size_t jj = idx / hd_z;
                        const std::size_t d = idx % hd_z;
                        const std::size_t j = tok_slm[jj];
                        const std::size_t kv_off = j * kv_dim + static_cast<std::size_t>(kv_h) * hd_z + d;
                        const std::size_t s_idx = j * scale_tok + static_cast<std::size_t>(kv_h) * ng + (d / 64u);
                        const float sk = static_cast<float>(sycl::bit_cast<sycl::half>(k_scale[s_idx]));
                        const float sv = static_cast<float>(sycl::bit_cast<sycl::half>(v_scale[s_idx]));
                        K_slm[jj * hd_z + d] = static_cast<float>(k_code[kv_off]) * sk;
                        V_slm[jj * hd_z + d] = static_cast<float>(v_code[kv_off]) * sv;
                    }
                }
                sycl::group_barrier(grp);
                if (active) {
                    for (int jj = 0; jj < cur_bk; ++jj) {
                        if ((mask_slm[jj] & my_bit) == 0u) continue;
                        const std::size_t base = static_cast<std::size_t>(jj) * hd_z;
                        float dot = 0.0f;
                        #pragma unroll
                        for (int u = 0; u < 16; ++u) {
                            const int d = sycl::min(lane + u * 16, max_d);
                            dot += q_reg[u] * K_slm[base + static_cast<std::size_t>(d)];
                        }
                        dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                        const float m_new = sycl::fmax(m_i, dot);
                        const float alpha = (m_i <= -1e29f) ? 0.0f : sycl::native::exp2((m_i - m_new) * 1.4426950408889634f);
                        const float p = sycl::native::exp2((dot - m_new) * 1.4426950408889634f);
                        l_i = l_i * alpha + p;
                        m_i = m_new;
                        #pragma unroll
                        for (int u = 0; u < 16; ++u) {
                            const int d = sycl::min(lane + u * 16, max_d);
                            o_reg[u] = o_reg[u] * alpha + p * V_slm[base + static_cast<std::size_t>(d)];
                        }
                    }
                }
                sycl::group_barrier(grp);
            };

            // Stream through non-zero union blocks in batches of BK tokens (cursor shared in SLM).
            if (tid == 0) ntok_slm[1] = 0u;
            sycl::group_barrier(grp);
            while (true) {
                if (tid == 0) {
                    std::size_t scan_blk = ntok_slm[1];
                    int cnt = 0;
                    while (scan_blk < n_pool_max && (cnt + kp) <= BK) {
                        const std::uint32_t w = bmask_words[scan_blk >> 2];
                        if (w == 0u) {
                            scan_blk = ((scan_blk >> 2) + 1u) << 2;
                            continue;
                        }
                        const std::uint32_t bm = (w >> ((scan_blk & 3u) * 8u)) & 0xFFu;
                        if (bm != 0u) {
                            const std::size_t b0 = scan_blk * static_cast<std::size_t>(kp);
                            for (int m = 0; m < kp; ++m) {
                                const std::size_t tok = b0 + static_cast<std::size_t>(m);
                                if (tok <= max_pp) {
                                    tok_slm[cnt] = static_cast<std::uint32_t>(tok);
                                    mask_slm[cnt] = bm;
                                    ++cnt;
                                }
                            }
                        }
                        ++scan_blk;
                    }
                    ntok_slm[0] = static_cast<std::size_t>(cnt);
                    ntok_slm[1] = scan_blk;
                }
                sycl::group_barrier(grp);
                const int cur_bk = static_cast<int>(ntok_slm[0]);
                if (cur_bk == 0) break;
                attend_union_tile(cur_bk);
            }

            // Attend causal tail across all tokens in tile: [min_n_cells .. max_pp],
            // plus self-token lpp whenever (lpp+1)%kp==0 and its block wasn't selected.
            const std::size_t min_pp = pos0 + static_cast<std::size_t>(t0);
            const std::size_t min_n_cells = ((min_pp + 1u) / static_cast<std::size_t>(kp)) * static_cast<std::size_t>(kp);
            const std::size_t tail_start = sycl::min(min_pp, min_n_cells);
            for (std::size_t tok0 = tail_start; tok0 <= max_pp; tok0 += static_cast<std::size_t>(BK)) {
                if (tid == 0) {
                    int cnt = 0;
                    for (int m = 0; m < BK && (tok0 + static_cast<std::size_t>(m)) <= max_pp; ++m) {
                        const std::size_t tk = tok0 + static_cast<std::size_t>(m);
                        std::uint32_t tm = 0u;
                        for (int lbt = 0; lbt < cur_bt; ++lbt) {
                            const std::size_t lpp = pos0 + static_cast<std::size_t>(t0 + lbt);
                            const std::size_t lcells = ((lpp + 1u) / static_cast<std::size_t>(kp)) * static_cast<std::size_t>(kp);
                            if (tk >= lcells && tk <= lpp) {
                                tm |= (1u << static_cast<std::uint32_t>(lbt));
                            } else if (tk == lpp && lcells > lpp) {
                                const std::size_t sb = lpp / static_cast<std::size_t>(kp);
                                const std::uint32_t sbm = (sb < n_pool_max)
                                    ? ((bmask_words[sb >> 2] >> ((sb & 3u) * 8u)) & 0xFFu)
                                    : 0u;
                                if ((sbm & (1u << static_cast<std::uint32_t>(lbt))) == 0u) {
                                    tm |= (1u << static_cast<std::uint32_t>(lbt));
                                }
                            }
                        }
                        if (tm != 0u) {
                            tok_slm[cnt] = static_cast<std::uint32_t>(tk);
                            mask_slm[cnt] = tm;
                            ++cnt;
                        }
                    }
                    ntok_slm[0] = static_cast<std::size_t>(cnt);
                }
                sycl::group_barrier(grp);
                const int cur_bk = static_cast<int>(ntok_slm[0]);
                if (cur_bk > 0) attend_union_tile(cur_bk);
            }

            if (active) {
                const float inv_l = l_i > 0.0f ? (1.0f / l_i) : 0.0f;
                const std::size_t ooff = (static_cast<std::size_t>(t) * static_cast<std::size_t>(n_heads) +
                                          static_cast<std::size_t>(h)) * hd_z;
                const float* gate_h = gate_q + ooff;
                sycl::half* out_h = out16 + ooff;
                #pragma unroll
                for (int u = 0; u < 16; ++u) {
                    const int d0 = lane + u * 16;
                    if (d0 < hd) {
                        const float g = 1.0f / (1.0f + sycl::exp(-gate_h[d0]));
                        out_h[d0] = static_cast<sycl::half>(o_reg[u] * inv_l * g);
                    }
                }
            }
        });
    });
}

void kernel_qsa_list_to_mask(const std::int32_t* sel_groups, std::uint8_t* keep_mask_out,
                             int M, std::size_t pos0, std::size_t max_tok,
                             int kpool, int n_top_cap) {
    if (M <= 0 || !sel_groups || !keep_mask_out || max_tok == 0 || n_top_cap <= 0) return;
    auto& q = get_sycl_queue();
    const std::size_t kp = static_cast<std::size_t>(std::max(kpool, 1));
    q.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(M) * 128u, 128u),
                   [=](sycl::nd_item<1> item) {
        const std::size_t t = item.get_group(0);
        const std::size_t tid = item.get_local_id(0);
        const std::size_t pp = pos0 + t;
        const std::size_t tt = pp + 1u;
        const std::size_t n_cells = (tt / kp) * kp;
        std::uint8_t* dst = keep_mask_out + t * max_tok;
        for (std::size_t c = tid; c < tt && c < max_tok; c += 128u) {
            dst[c] = (c >= n_cells || c == pp) ? 1u : 0u;
        }
        sycl::group_barrier(item.get_group());
        const std::int32_t* sg = sel_groups + t * static_cast<std::size_t>(n_top_cap);
        for (int gi = static_cast<int>(tid); gi < n_top_cap; gi += 128) {
            const int blk = sg[gi];
            if (blk >= 0) {
                const std::size_t b0 = static_cast<std::size_t>(blk) * kp;
                for (std::size_t m = 0; m < kp; ++m) {
                    const std::size_t tok = b0 + m;
                    if (tok < tt && tok < max_tok) dst[tok] = 1u;
                }
            }
        }
    });
}

} // namespace battlemage
