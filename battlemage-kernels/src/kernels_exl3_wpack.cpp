#include "kernels.h"

#include <battlemage/sycl_context.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace battlemage {

namespace {

namespace syclexp = sycl::ext::oneapi::experimental;
namespace esimd_ns = sycl::ext::intel::esimd;
namespace esimd_xmx = sycl::ext::intel::esimd::xmx;

constexpr std::size_t ceil_div_wpack(std::size_t a, std::size_t b) {
    return (a + b - 1) / b;
}

constexpr float kExl3Mul1CF32 = 0.00676727294921875f;  // 0x1EEE in FP16 (exact)
constexpr float kExl3Mul1DF32 = -10.3828125f;          // 0xC931 in FP16 (exact)

template <bool Mask16 = true>
SYCL_ESIMD_FUNCTION ESIMD_INLINE esimd_ns::simd<std::uint32_t, 16> exl3_wpack_row_raw1024(
    esimd_ns::simd<std::uint32_t, 16> w16) {
    const auto m = Mask16 ? (w16 & 0xFFFFu) : w16;
    // Note: EXL3_MUL16 (two uint16_t 16x16 multiplies) triggers an Intel oneAPI 2026.3 ocloc VLD
    // multi-entry-point error in this VC module; keep the single uint32_t multiply here.
    const auto x = m * 0x83DCD12Du;
    return esimd_ns::dp4a<std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>(
        esimd_ns::simd<std::uint32_t, 16>(0x6400u),
        x,
        esimd_ns::simd<std::uint32_t, 16>(0x01010101u));
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE esimd_ns::simd<std::uint32_t, 8> esimd_shrd8_u32(
    esimd_ns::simd<std::uint32_t, 8> lo, esimd_ns::simd<std::uint32_t, 8> hi) {
    // Byte-strided moves avoid Intel oneAPI 2026.3 ocloc VLD multi-entry-point bug triggered by llvm.fshl.
    esimd_ns::simd<std::uint32_t, 8> out(0);
    auto ob = out.bit_cast_view<std::uint8_t>();
    auto lb = lo.bit_cast_view<std::uint8_t>();
    auto hb = hi.bit_cast_view<std::uint8_t>();
    ob.select<8, 4>(0) = lb.select<8, 4>(1);
    ob.select<8, 4>(1) = lb.select<8, 4>(2);
    ob.select<8, 4>(2) = lb.select<8, 4>(3);
    ob.select<8, 4>(3) = hb.select<8, 4>(0);
    return out;
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE esimd_ns::simd<int, 128> exl3_wpack_tile_to_dpas_b(
    const std::uint32_t* tile_ptr) {
    esimd_ns::simd<std::uint32_t, 16> w = esimd_ns::block_load<std::uint32_t, 16>(tile_ptr);
    esimd_ns::simd<std::uint32_t, 8> wb = w.select<8, 1>(0);
    esimd_ns::simd<std::uint32_t, 8> wd = w.select<8, 1>(8);
    esimd_ns::simd<std::uint32_t, 8> wa;
    wa[0] = wd[7];
    wa.select<7, 1>(1) = wd.select<7, 1>(0);

    esimd_ns::simd<std::uint32_t, 16> lo0, hi0, lo1, hi1;
    lo0.select<8, 1>(0) = esimd_shrd8_u32(wb, wa);
    lo0.select<8, 1>(8) = wb;
    hi0.select<8, 1>(0) = wa >> 8u;
    hi0.select<8, 1>(8) = wa;
    lo1.select<8, 1>(0) = esimd_shrd8_u32(wd, wb);
    lo1.select<8, 1>(8) = wd;
    hi1.select<8, 1>(0) = wb >> 8u;
    hi1.select<8, 1>(8) = wb;

    esimd_ns::simd<std::uint32_t, 128> b_u32;
    b_u32.select<16, 1>(0 * 16) =
        exl3_wpack_row_raw1024<false>((lo0 >> 22u) | ((hi0 & 0x3Fu) << 10u)) |
        (exl3_wpack_row_raw1024<false>((lo0 >> 20u) | ((hi0 & 0xFu) << 12u)) << 16u);
    b_u32.select<16, 1>(1 * 16) =
        exl3_wpack_row_raw1024<true>(lo0 >> 6u) |
        (exl3_wpack_row_raw1024<true>(lo0 >> 4u) << 16u);
    b_u32.select<16, 1>(2 * 16) =
        exl3_wpack_row_raw1024<false>((lo1 >> 22u) | ((hi1 & 0x3Fu) << 10u)) |
        (exl3_wpack_row_raw1024<false>((lo1 >> 20u) | ((hi1 & 0xFu) << 12u)) << 16u);
    b_u32.select<16, 1>(3 * 16) =
        exl3_wpack_row_raw1024<true>(lo1 >> 6u) |
        (exl3_wpack_row_raw1024<true>(lo1 >> 4u) << 16u);
    b_u32.select<16, 1>(4 * 16) =
        exl3_wpack_row_raw1024<false>((lo0 >> 18u) | ((hi0 & 0x3u) << 14u)) |
        (exl3_wpack_row_raw1024<false>(lo0 >> 16u) << 16u);
    b_u32.select<16, 1>(5 * 16) =
        exl3_wpack_row_raw1024<true>(lo0 >> 2u) |
        (exl3_wpack_row_raw1024<true>(lo0) << 16u);
    b_u32.select<16, 1>(6 * 16) =
        exl3_wpack_row_raw1024<false>((lo1 >> 18u) | ((hi1 & 0x3u) << 14u)) |
        (exl3_wpack_row_raw1024<false>(lo1 >> 16u) << 16u);
    b_u32.select<16, 1>(7 * 16) =
        exl3_wpack_row_raw1024<true>(lo1 >> 2u) |
        (exl3_wpack_row_raw1024<true>(lo1) << 16u);
    return b_u32.bit_cast_view<int>();
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE float esimd_hsum16(esimd_ns::simd<float, 16> v) {
    auto s8 = v.select<8, 1>(0) + v.select<8, 1>(8);
    auto s4 = s8.select<4, 1>(0) + s8.select<4, 1>(4);
    auto s2 = s4.select<2, 1>(0) + s4.select<2, 1>(2);
    return static_cast<float>(s2[0]) + static_cast<float>(s2[1]);
}

template <int RC>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void exl3_wpack_gemm_rows_esimd(
    const std::uint32_t* w_nt,
    const sycl::half* a_base,
    const float* asum_base,
    bool apply_bias,
    const int* tok_rows, int ntoks,
    std::size_t K, std::size_t N,
    std::size_t kt0, std::size_t kt1,
    std::size_t c0,
    float* out_base) {
    esimd_ns::simd<float, RC * 16> acc(0.0f);

    const auto pfp = syclexp::properties{
        esimd_ns::cache_hint_L1<esimd_ns::cache_hint::cached>,
        esimd_ns::cache_hint_L2<esimd_ns::cache_hint::cached>};

    const std::uint32_t* tp = w_nt + kt0 * 16u;
    for (std::size_t kt = kt0; kt < kt1; ++kt, tp += 16u) {
        if (kt + 4u < kt1) {
            esimd_ns::prefetch<std::uint32_t, 16>(tp + 64u, pfp);
        }
        esimd_ns::simd<int, 128> b = exl3_wpack_tile_to_dpas_b(tp);
        esimd_ns::simd<int, RC * 8> ai(0);
        const std::size_t k0 = kt * 16u;
        #pragma unroll
        for (int m = 0; m < RC; ++m) {
            if (m < ntoks) {
                const int* xp = reinterpret_cast<const int*>(
                    a_base + static_cast<std::size_t>(tok_rows[m]) * K + k0);
                ai.template select<8, 1>(m * 8) = esimd_ns::block_load<int, 8>(xp);
            }
        }
        acc = esimd_xmx::dpas<8, RC, float, float, int, int,
                              esimd_xmx::dpas_argument_type::fp16,
                              esimd_xmx::dpas_argument_type::fp16>(acc, b, ai);
    }

    #pragma unroll
    for (int m = 0; m < RC; ++m) {
        if (m < ntoks) {
            esimd_ns::simd<float, 16> out = acc.template select<16, 1>(m * 16) * kExl3Mul1CF32;
            if (apply_bias) {
                out += (kExl3Mul1DF32 * asum_base[tok_rows[m]]);
            }
            esimd_ns::block_store<float, 16>(
                out_base + static_cast<std::size_t>(tok_rows[m]) * N + c0, out);
        }
    }
}

inline int wpack_32col_mode() {
    static const int mode = []() {
#ifdef _WIN32
        char buf[16];
        const DWORD n = GetEnvironmentVariableA("BATTLEMAGE_EXL3_WPACK_32COL", buf, sizeof(buf));
        if (n > 0 && n < sizeof(buf)) {
            if (buf[0] == '0') return 0; // force 16-col
            if (buf[0] == '2') return 2; // force 32-col
        }
        return 1; // auto: 16-col for M<=2 (higher WG occupancy), 32-col for M>=3 (shared ai)
#else
        const char* e = std::getenv("BATTLEMAGE_EXL3_WPACK_32COL");
        if (e && e[0] == '0') return 0;
        if (e && e[0] == '2') return 2;
        return 1;
#endif
    }();
    return mode;
}

inline bool wpack_32col_enabled(std::size_t M_z) {
    const int mode = wpack_32col_mode();
    return mode == 2 || (mode == 1 && M_z >= 3u);
}

template <int RC>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void exl3_wpack_gemm_rows32_esimd(
    const std::uint32_t* w_nt0,
    const std::uint32_t* w_nt1,
    const sycl::half* a_base,
    const float* asum_base,
    bool apply_bias,
    const int* tok_rows, int ntoks,
    std::size_t K, std::size_t N,
    std::size_t kt0, std::size_t kt1,
    std::size_t c0,
    float* out_base) {
    esimd_ns::simd<float, RC * 16> acc0(0.0f);
    esimd_ns::simd<float, RC * 16> acc1(0.0f);

    const auto pfp = syclexp::properties{
        esimd_ns::cache_hint_L1<esimd_ns::cache_hint::cached>,
        esimd_ns::cache_hint_L2<esimd_ns::cache_hint::cached>};

    const std::uint32_t* tp0 = w_nt0 + kt0 * 16u;
    const std::uint32_t* tp1 = w_nt1 + kt0 * 16u;
    for (std::size_t kt = kt0; kt < kt1; ++kt, tp0 += 16u, tp1 += 16u) {
        if (kt + 4u < kt1) {
            esimd_ns::prefetch<std::uint32_t, 16>(tp0 + 64u, pfp);
            esimd_ns::prefetch<std::uint32_t, 16>(tp1 + 64u, pfp);
        }
        esimd_ns::simd<int, RC * 8> ai(0);
        const std::size_t k0 = kt * 16u;
        #pragma unroll
        for (int m = 0; m < RC; ++m) {
            if (m < ntoks) {
                const int* xp = reinterpret_cast<const int*>(
                    a_base + static_cast<std::size_t>(tok_rows[m]) * K + k0);
                ai.template select<8, 1>(m * 8) = esimd_ns::block_load<int, 8>(xp);
            }
        }
        esimd_ns::simd<int, 128> b0 = exl3_wpack_tile_to_dpas_b(tp0);
        acc0 = esimd_xmx::dpas<8, RC, float, float, int, int,
                               esimd_xmx::dpas_argument_type::fp16,
                               esimd_xmx::dpas_argument_type::fp16>(acc0, b0, ai);
        esimd_ns::simd<int, 128> b1 = exl3_wpack_tile_to_dpas_b(tp1);
        acc1 = esimd_xmx::dpas<8, RC, float, float, int, int,
                               esimd_xmx::dpas_argument_type::fp16,
                               esimd_xmx::dpas_argument_type::fp16>(acc1, b1, ai);
    }

    #pragma unroll
    for (int m = 0; m < RC; ++m) {
        if (m < ntoks) {
            const float bias = apply_bias ? (kExl3Mul1DF32 * asum_base[tok_rows[m]]) : 0.0f;
            float* dst = out_base + static_cast<std::size_t>(tok_rows[m]) * N + c0;
            esimd_ns::block_store<float, 16>(
                dst, acc0.template select<16, 1>(m * 16) * kExl3Mul1CF32 + bias);
            esimd_ns::block_store<float, 16>(
                dst + 16u, acc1.template select<16, 1>(m * 16) * kExl3Mul1CF32 + bias);
        }
    }
}

template <int RC>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void exl3_wpack_gemm_contig_esimd(
    const std::uint32_t* w_nt,
    const sycl::half* a_row0,
    int ntoks,
    std::size_t K, std::size_t N,
    std::size_t KT, std::size_t c0,
    float* out_row0) {
    esimd_ns::simd<float, RC * 16> acc(0.0f);
    esimd_ns::simd<float, 16> a_sum_v[RC];
    #pragma unroll
    for (int m = 0; m < RC; ++m) a_sum_v[m] = 0.0f;

    const auto pfp = syclexp::properties{
        esimd_ns::cache_hint_L1<esimd_ns::cache_hint::cached>,
        esimd_ns::cache_hint_L2<esimd_ns::cache_hint::cached>};

    const std::uint32_t* tp = w_nt;
    for (std::size_t kt = 0; kt < KT; ++kt, tp += 16u) {
        if (kt + 4u < KT) {
            esimd_ns::prefetch<std::uint32_t, 16>(tp + 64u, pfp);
        }
        esimd_ns::simd<int, 128> b = exl3_wpack_tile_to_dpas_b(tp);
        esimd_ns::simd<int, RC * 8> ai(0);
        const std::size_t k0 = kt * 16u;
        #pragma unroll
        for (int m = 0; m < RC; ++m) {
            if (m < ntoks) {
                const int* xp = reinterpret_cast<const int*>(
                    a_row0 + static_cast<std::size_t>(m) * K + k0);
                esimd_ns::simd<int, 8> ax = esimd_ns::block_load<int, 8>(xp);
                ai.template select<8, 1>(m * 8) = ax;
                a_sum_v[m] += esimd_ns::simd<float, 16>(ax.template bit_cast_view<sycl::half>());
            }
        }
        acc = esimd_xmx::dpas<8, RC, float, float, int, int,
                              esimd_xmx::dpas_argument_type::fp16,
                              esimd_xmx::dpas_argument_type::fp16>(acc, b, ai);
    }

    #pragma unroll
    for (int m = 0; m < RC; ++m) {
        if (m < ntoks) {
            const float asum = esimd_hsum16(a_sum_v[m]);
            esimd_ns::simd<float, 16> out =
                acc.template select<16, 1>(m * 16) * kExl3Mul1CF32 + (kExl3Mul1DF32 * asum);
            esimd_ns::block_store<float, 16>(
                out_row0 + static_cast<std::size_t>(m) * N + c0, out);
        }
    }
}

template <int MT>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void exl3_wpack_gemm_tile32_esimd(
    const std::uint32_t* w_nt0,
    const std::uint32_t* w_nt1,
    const sycl::half* a_row0,
    const float* asum_row0,
    int cnt,
    std::size_t K, std::size_t N,
    std::size_t KT, std::size_t c0,
    float* out_row0) {
    esimd_ns::simd<float, 128> acc0[MT];
    esimd_ns::simd<float, 128> acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const auto pfp = syclexp::properties{
        esimd_ns::cache_hint_L1<esimd_ns::cache_hint::cached>,
        esimd_ns::cache_hint_L2<esimd_ns::cache_hint::cached>};

    const std::uint32_t* tp0 = w_nt0;
    const std::uint32_t* tp1 = w_nt1;
    for (std::size_t kt = 0; kt < KT; ++kt, tp0 += 16u, tp1 += 16u) {
        if (kt + 4u < KT) {
            esimd_ns::prefetch<std::uint32_t, 16>(tp0 + 64u, pfp);
            esimd_ns::prefetch<std::uint32_t, 16>(tp1 + 64u, pfp);
        }
        const std::size_t k0 = kt * 16u;
        esimd_ns::simd<int, 64> ai[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            ai[m] = 0;
            #pragma unroll
            for (int rm = 0; rm < 8; ++rm) {
                const int r = m * 8 + rm;
                if (r < cnt) {
                    const int* xp = reinterpret_cast<const int*>(
                        a_row0 + static_cast<std::size_t>(r) * K + k0);
                    ai[m].template select<8, 1>(rm * 8) = esimd_ns::block_load<int, 8>(xp);
                }
            }
        }
        esimd_ns::simd<int, 128> b0 = exl3_wpack_tile_to_dpas_b(tp0);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            acc0[m] = esimd_xmx::dpas<8, 8, float, float, int, int,
                                      esimd_xmx::dpas_argument_type::fp16,
                                      esimd_xmx::dpas_argument_type::fp16>(acc0[m], b0, ai[m]);
        }
        esimd_ns::simd<int, 128> b1 = exl3_wpack_tile_to_dpas_b(tp1);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            acc1[m] = esimd_xmx::dpas<8, 8, float, float, int, int,
                                      esimd_xmx::dpas_argument_type::fp16,
                                      esimd_xmx::dpas_argument_type::fp16>(acc1[m], b1, ai[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        #pragma unroll
        for (int rm = 0; rm < 8; ++rm) {
            const int r = m * 8 + rm;
            if (r < cnt) {
                const float bias = kExl3Mul1DF32 * asum_row0[r];
                float* dst = out_row0 + static_cast<std::size_t>(r) * N + c0;
                esimd_ns::block_store<float, 16>(
                    dst, acc0[m].template select<16, 1>(rm * 16) * kExl3Mul1CF32 + bias);
                esimd_ns::block_store<float, 16>(
                    dst + 16u, acc1[m].template select<16, 1>(rm * 16) * kExl3Mul1CF32 + bias);
            }
        }
    }
}

template <int RC>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void exl3_wpack_gemm_small32_esimd(
    const std::uint32_t* w_nt0,
    const std::uint32_t* w_nt1,
    const sycl::half* a_row0,
    const float* asum_row0,
    int cnt,
    std::size_t K, std::size_t N,
    std::size_t KT, std::size_t c0,
    float* out_row0) {
    esimd_ns::simd<float, RC * 16> acc0(0.0f);
    esimd_ns::simd<float, RC * 16> acc1(0.0f);

    const auto pfp = syclexp::properties{
        esimd_ns::cache_hint_L1<esimd_ns::cache_hint::cached>,
        esimd_ns::cache_hint_L2<esimd_ns::cache_hint::cached>};

    const std::uint32_t* tp0 = w_nt0;
    const std::uint32_t* tp1 = w_nt1;
    for (std::size_t kt = 0; kt < KT; ++kt, tp0 += 16u, tp1 += 16u) {
        if (kt + 4u < KT) {
            esimd_ns::prefetch<std::uint32_t, 16>(tp0 + 64u, pfp);
            esimd_ns::prefetch<std::uint32_t, 16>(tp1 + 64u, pfp);
        }
        const std::size_t k0 = kt * 16u;
        esimd_ns::simd<int, RC * 8> ai(0);
        #pragma unroll
        for (int r = 0; r < RC; ++r) {
            if (r < cnt) {
                const int* xp = reinterpret_cast<const int*>(
                    a_row0 + static_cast<std::size_t>(r) * K + k0);
                ai.template select<8, 1>(r * 8) = esimd_ns::block_load<int, 8>(xp);
            }
        }
        esimd_ns::simd<int, 128> b0 = exl3_wpack_tile_to_dpas_b(tp0);
        acc0 = esimd_xmx::dpas<8, RC, float, float, int, int,
                               esimd_xmx::dpas_argument_type::fp16,
                               esimd_xmx::dpas_argument_type::fp16>(acc0, b0, ai);
        esimd_ns::simd<int, 128> b1 = exl3_wpack_tile_to_dpas_b(tp1);
        acc1 = esimd_xmx::dpas<8, RC, float, float, int, int,
                               esimd_xmx::dpas_argument_type::fp16,
                               esimd_xmx::dpas_argument_type::fp16>(acc1, b1, ai);
    }

    #pragma unroll
    for (int r = 0; r < RC; ++r) {
        if (r < cnt) {
            const float bias = kExl3Mul1DF32 * asum_row0[r];
            float* dst = out_row0 + static_cast<std::size_t>(r) * N + c0;
            esimd_ns::block_store<float, 16>(
                dst, acc0.template select<16, 1>(r * 16) * kExl3Mul1CF32 + bias);
            esimd_ns::block_store<float, 16>(
                dst + 16u, acc1.template select<16, 1>(r * 16) * kExl3Mul1CF32 + bias);
        }
    }
}

} // namespace

void launch_exl3_wpack_gu_esimd(const std::uint16_t* x_rot_g_u16,
                                const std::uint16_t* x_rot_u_u16,
                                const std::uint32_t* desc,
                                const std::uint32_t* exp_tok_mask,
                                const std::uint32_t* n_exp_dev,
                                const float* asum_g, const float* asum_u,
                                float* yg_f32, float* yu_f32,
                                std::size_t ne_cap, std::size_t M_z,
                                std::size_t embd, std::size_t ffn,
                                int ksplit_gu, std::uint32_t m_bits) {
    auto& q = get_sycl_queue();
    const std::size_t NT = ffn / 16u;
    const std::size_t KT = embd / 16u;
    const std::size_t total_th = 2u * ne_cap * NT * static_cast<std::size_t>(ksplit_gu);
    const std::size_t WG = 8u;
    const std::size_t y_part = ne_cap * M_z * ffn;
    if (total_th == 0) return;
    const auto* x_rot_g = reinterpret_cast<const sycl::half*>(x_rot_g_u16);
    const auto* x_rot_u = reinterpret_cast<const sycl::half*>(x_rot_u_u16);
    if (wpack_32col_enabled(M_z) && (ffn % 32u) == 0u) {
        const std::size_t NT2 = ffn / 32u;
        const std::size_t total_th2 = 2u * ne_cap * NT2 * static_cast<std::size_t>(ksplit_gu);
        constexpr std::size_t WG2 = 16u;
        q.submit([&](sycl::handler& h) {
            struct Exl3WpackGu32Kernel {
                const sycl::half* x_rot_g;
                const sycl::half* x_rot_u;
                const std::uint32_t* desc;
                const std::uint32_t* exp_tok_mask;
                const std::uint32_t* n_exp_dev;
                const float* asum_g;
                const float* asum_u;
                float* yg_f32;
                float* yu_f32;
                std::size_t total_th, ne_cap, M_z, embd, ffn, NT2, KT, y_part;
                int ksplit_gu;
                std::uint32_t m_bits;

                auto get(syclexp::properties_tag) const {
                    return syclexp::properties{sycl::ext::intel::experimental::grf_size<128>};
                }

                void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
                    const std::size_t gid = it.get_global_id(0);
                    if (gid >= total_th) return;
                    const std::size_t ks = gid % static_cast<std::size_t>(ksplit_gu);
                    const std::size_t tmp = gid / static_cast<std::size_t>(ksplit_gu);
                    const std::size_t nt2 = tmp % NT2;
                    const std::size_t tmp2 = tmp / NT2;
                    const std::size_t proj = tmp2 & 1u;
                    const std::size_t ei = tmp2 >> 1u;
                    const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
                    if (ei >= ne) return;
                    const std::uint32_t mask = exp_tok_mask[ei] & m_bits;
                    if (mask == 0u) return;
                    const std::uint32_t* d = desc + ei * 16u;
                    const std::uint32_t qfmt = (d[14] & 3u) != 0u ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                    if (qfmt != 3u) return;
                    const std::uint64_t pt = proj == 0u
                        ? (static_cast<std::uint64_t>(d[0]) | (static_cast<std::uint64_t>(d[1]) << 32))
                        : (static_cast<std::uint64_t>(d[4]) | (static_cast<std::uint64_t>(d[5]) << 32));
                    const auto* w_nt0 = reinterpret_cast<const std::uint32_t*>(pt) + (nt2 * 2u) * KT * 16u;
                    const auto* w_nt1 = w_nt0 + KT * 16u;
                    const sycl::half* a_base = (proj == 0u ? x_rot_g : x_rot_u) + ei * M_z * embd;
                    const float* asum_base = (proj == 0u ? asum_g : asum_u) + ei * M_z;
                    float* out_base = (proj == 0u ? yg_f32 : yu_f32) + ks * y_part + ei * M_z * ffn;
                    int tok[8];
                    int ntoks = 0;
                    for (int t = 0; t < 8; ++t) {
                        if ((mask >> static_cast<std::uint32_t>(t)) & 1u) tok[ntoks++] = t;
                    }
                    const std::size_t kt0 = (KT * ks) / static_cast<std::size_t>(ksplit_gu);
                    const std::size_t kt1 = (KT * (ks + 1u)) / static_cast<std::size_t>(ksplit_gu);
                    const std::size_t c0 = nt2 * 32u;
                    const bool apply_bias = (ks == 0u);
                    if (ntoks == 1) {
                        exl3_wpack_gemm_rows32_esimd<1>(w_nt0, w_nt1, a_base, asum_base, apply_bias, tok, ntoks, embd, ffn, kt0, kt1, c0, out_base);
                    } else if (ntoks == 2) {
                        exl3_wpack_gemm_rows32_esimd<2>(w_nt0, w_nt1, a_base, asum_base, apply_bias, tok, ntoks, embd, ffn, kt0, kt1, c0, out_base);
                    } else if (ntoks <= 4) {
                        exl3_wpack_gemm_rows32_esimd<4>(w_nt0, w_nt1, a_base, asum_base, apply_bias, tok, ntoks, embd, ffn, kt0, kt1, c0, out_base);
                    } else {
                        exl3_wpack_gemm_rows32_esimd<8>(w_nt0, w_nt1, a_base, asum_base, apply_bias, tok, ntoks, embd, ffn, kt0, kt1, c0, out_base);
                    }
                }
            };
            h.parallel_for(sycl::nd_range<1>(ceil_div_wpack(total_th2, WG2) * WG2, WG2),
                           Exl3WpackGu32Kernel{x_rot_g, x_rot_u, desc, exp_tok_mask, n_exp_dev,
                                               asum_g, asum_u, yg_f32, yu_f32,
                                               total_th2, ne_cap, M_z, embd, ffn, NT2, KT, y_part,
                                               ksplit_gu, m_bits});
        });
        return;
    }
    q.submit([&](sycl::handler& h) {
        struct Exl3WpackGuKernel {
            const sycl::half* x_rot_g;
            const sycl::half* x_rot_u;
            const std::uint32_t* desc;
            const std::uint32_t* exp_tok_mask;
            const std::uint32_t* n_exp_dev;
            const float* asum_g;
            const float* asum_u;
            float* yg_f32;
            float* yu_f32;
            std::size_t total_th, ne_cap, M_z, embd, ffn, NT, KT, y_part;
            int ksplit_gu;
            std::uint32_t m_bits;

            auto get(syclexp::properties_tag) const {
                return syclexp::properties{sycl::ext::intel::experimental::grf_size<128>};
            }

            void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
                const std::size_t gid = it.get_global_id(0);
                if (gid >= total_th) return;
                const std::size_t ks = gid % static_cast<std::size_t>(ksplit_gu);
                const std::size_t tmp = gid / static_cast<std::size_t>(ksplit_gu);
                const std::size_t proj = tmp & 1u;
                const std::size_t itemidx = tmp >> 1u;
                const std::size_t ei = itemidx / NT;
                const std::size_t nt = itemidx % NT;
                const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
                if (ei >= ne) return;
                const std::uint32_t mask = exp_tok_mask[ei] & m_bits;
                if (mask == 0u) return;
                const std::uint32_t* d = desc + ei * 16u;
                const std::uint32_t qfmt = (d[14] & 3u) != 0u ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                if (qfmt != 3u) return;
                const std::uint64_t pt = proj == 0u
                    ? (static_cast<std::uint64_t>(d[0]) | (static_cast<std::uint64_t>(d[1]) << 32))
                    : (static_cast<std::uint64_t>(d[4]) | (static_cast<std::uint64_t>(d[5]) << 32));
                const auto* w_nt = reinterpret_cast<const std::uint32_t*>(pt) + nt * KT * 16u;
                const sycl::half* a_base = (proj == 0u ? x_rot_g : x_rot_u) + ei * M_z * embd;
                const float* asum_base = (proj == 0u ? asum_g : asum_u) + ei * M_z;
                float* out_base = (proj == 0u ? yg_f32 : yu_f32) + ks * y_part + ei * M_z * ffn;
                int tok[8];
                int ntoks = 0;
                for (int t = 0; t < 8; ++t) {
                    if ((mask >> static_cast<std::uint32_t>(t)) & 1u) tok[ntoks++] = t;
                }
                const std::size_t kt0 = (KT * ks) / static_cast<std::size_t>(ksplit_gu);
                const std::size_t kt1 = (KT * (ks + 1u)) / static_cast<std::size_t>(ksplit_gu);
                const std::size_t c0 = nt * 16u;
                const bool apply_bias = (ks == 0u);
                if (ntoks == 1) {
                    exl3_wpack_gemm_rows_esimd<1>(w_nt, a_base, asum_base, apply_bias, tok, ntoks, embd, ffn, kt0, kt1, c0, out_base);
                } else if (ntoks == 2) {
                    exl3_wpack_gemm_rows_esimd<2>(w_nt, a_base, asum_base, apply_bias, tok, ntoks, embd, ffn, kt0, kt1, c0, out_base);
                } else if (ntoks <= 4) {
                    exl3_wpack_gemm_rows_esimd<4>(w_nt, a_base, asum_base, apply_bias, tok, ntoks, embd, ffn, kt0, kt1, c0, out_base);
                } else {
                    exl3_wpack_gemm_rows_esimd<8>(w_nt, a_base, asum_base, apply_bias, tok, ntoks, embd, ffn, kt0, kt1, c0, out_base);
                }
            }
        };
        h.parallel_for(sycl::nd_range<1>(ceil_div_wpack(total_th, WG) * WG, WG),
                       Exl3WpackGuKernel{x_rot_g, x_rot_u, desc, exp_tok_mask, n_exp_dev,
                                         asum_g, asum_u,
                                         yg_f32, yu_f32, total_th, ne_cap, M_z, embd, ffn, NT, KT, y_part,
                                         ksplit_gu, m_bits});
    });
}

void launch_exl3_wpack_down_esimd(const std::uint16_t* a_rot_d_u16,
                                  const std::uint32_t* desc,
                                  const std::uint32_t* exp_tok_mask,
                                  const std::uint32_t* n_exp_dev,
                                  const float* asum_d,
                                  float* d_f32,
                                  std::size_t ne_cap, std::size_t M_z,
                                  std::size_t embd, std::size_t ffn,
                                  int ksplit_d, std::uint32_t m_bits) {
    auto& q = get_sycl_queue();
    const std::size_t NT = embd / 16u;
    const std::size_t KT = ffn / 16u;
    const std::size_t total_th = ne_cap * NT * static_cast<std::size_t>(ksplit_d);
    const std::size_t WG = 8u;
    const std::size_t d_part = ne_cap * M_z * embd;
    if (total_th == 0) return;
    const auto* a_rot_d = reinterpret_cast<const sycl::half*>(a_rot_d_u16);
    if (wpack_32col_enabled(M_z) && (embd % 32u) == 0u) {
        const std::size_t NT2 = embd / 32u;
        const std::size_t total_th2 = ne_cap * NT2 * static_cast<std::size_t>(ksplit_d);
        constexpr std::size_t WG2 = 16u;
        q.submit([&](sycl::handler& h) {
            struct Exl3WpackDown32Kernel {
                const sycl::half* a_rot_d;
                const std::uint32_t* desc;
                const std::uint32_t* exp_tok_mask;
                const std::uint32_t* n_exp_dev;
                const float* asum_d;
                float* d_f32;
                std::size_t total_th, ne_cap, M_z, embd, ffn, NT2, KT, d_part;
                int ksplit_d;
                std::uint32_t m_bits;

                auto get(syclexp::properties_tag) const {
                    return syclexp::properties{sycl::ext::intel::experimental::grf_size<128>};
                }

                void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
                    const std::size_t gid = it.get_global_id(0);
                    if (gid >= total_th) return;
                    const std::size_t ks = gid % static_cast<std::size_t>(ksplit_d);
                    const std::size_t tmp = gid / static_cast<std::size_t>(ksplit_d);
                    const std::size_t nt2 = tmp % NT2;
                    const std::size_t ei = tmp / NT2;
                    const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
                    if (ei >= ne) return;
                    const std::uint32_t mask = exp_tok_mask[ei] & m_bits;
                    if (mask == 0u) return;
                    const std::uint32_t* d = desc + ei * 16u;
                    const std::uint32_t qfmt = (d[14] & 3u) != 0u ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                    if (qfmt != 3u) return;
                    const std::uint64_t pd = static_cast<std::uint64_t>(d[8]) |
                                             (static_cast<std::uint64_t>(d[9]) << 32);
                    const auto* w_nt0 = reinterpret_cast<const std::uint32_t*>(pd) + (nt2 * 2u) * KT * 16u;
                    const auto* w_nt1 = w_nt0 + KT * 16u;
                    const sycl::half* a_base = a_rot_d + ei * M_z * ffn;
                    const float* asum_base = asum_d + ei * M_z;
                    float* out_base = d_f32 + ks * d_part + ei * M_z * embd;
                    int tok[8];
                    int ntoks = 0;
                    for (int t = 0; t < 8; ++t) {
                        if ((mask >> static_cast<std::uint32_t>(t)) & 1u) tok[ntoks++] = t;
                    }
                    const std::size_t kt0 = (KT * ks) / static_cast<std::size_t>(ksplit_d);
                    const std::size_t kt1 = (KT * (ks + 1u)) / static_cast<std::size_t>(ksplit_d);
                    const std::size_t c0 = nt2 * 32u;
                    const bool apply_bias = (ks == 0u);
                    if (ntoks == 1) {
                        exl3_wpack_gemm_rows32_esimd<1>(w_nt0, w_nt1, a_base, asum_base, apply_bias, tok, ntoks, ffn, embd, kt0, kt1, c0, out_base);
                    } else if (ntoks == 2) {
                        exl3_wpack_gemm_rows32_esimd<2>(w_nt0, w_nt1, a_base, asum_base, apply_bias, tok, ntoks, ffn, embd, kt0, kt1, c0, out_base);
                    } else if (ntoks <= 4) {
                        exl3_wpack_gemm_rows32_esimd<4>(w_nt0, w_nt1, a_base, asum_base, apply_bias, tok, ntoks, ffn, embd, kt0, kt1, c0, out_base);
                    } else {
                        exl3_wpack_gemm_rows32_esimd<8>(w_nt0, w_nt1, a_base, asum_base, apply_bias, tok, ntoks, ffn, embd, kt0, kt1, c0, out_base);
                    }
                }
            };
            h.parallel_for(sycl::nd_range<1>(ceil_div_wpack(total_th2, WG2) * WG2, WG2),
                           Exl3WpackDown32Kernel{a_rot_d, desc, exp_tok_mask, n_exp_dev,
                                                 asum_d, d_f32, total_th2, ne_cap, M_z, embd, ffn, NT2, KT, d_part,
                                                 ksplit_d, m_bits});
        });
        return;
    }
    q.submit([&](sycl::handler& h) {
        struct Exl3WpackDownKernel {
            const sycl::half* a_rot_d;
            const std::uint32_t* desc;
            const std::uint32_t* exp_tok_mask;
            const std::uint32_t* n_exp_dev;
            const float* asum_d;
            float* d_f32;
            std::size_t total_th, ne_cap, M_z, embd, ffn, NT, KT, d_part;
            int ksplit_d;
            std::uint32_t m_bits;

            auto get(syclexp::properties_tag) const {
                return syclexp::properties{sycl::ext::intel::experimental::grf_size<128>};
            }

            void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
                const std::size_t gid = it.get_global_id(0);
                if (gid >= total_th) return;
                const std::size_t ks = gid % static_cast<std::size_t>(ksplit_d);
                const std::size_t itemidx = gid / static_cast<std::size_t>(ksplit_d);
                const std::size_t ei = itemidx / NT;
                const std::size_t nt = itemidx % NT;
                const std::size_t ne = *n_exp_dev <= ne_cap ? *n_exp_dev : ne_cap;
                if (ei >= ne) return;
                const std::uint32_t mask = exp_tok_mask[ei] & m_bits;
                if (mask == 0u) return;
                const std::uint32_t* d = desc + ei * 16u;
                const std::uint32_t qfmt = (d[14] & 3u) != 0u ? (d[14] & 3u) : ((d[14] >> 2) & 3u);
                if (qfmt != 3u) return;
                const std::uint64_t pd = static_cast<std::uint64_t>(d[8]) |
                                         (static_cast<std::uint64_t>(d[9]) << 32);
                const auto* w_nt = reinterpret_cast<const std::uint32_t*>(pd) + nt * KT * 16u;
                const sycl::half* a_base = a_rot_d + ei * M_z * ffn;
                const float* asum_base = asum_d + ei * M_z;
                float* out_base = d_f32 + ks * d_part + ei * M_z * embd;
                int tok[8];
                int ntoks = 0;
                for (int t = 0; t < 8; ++t) {
                    if ((mask >> static_cast<std::uint32_t>(t)) & 1u) tok[ntoks++] = t;
                }
                const std::size_t kt0 = (KT * ks) / static_cast<std::size_t>(ksplit_d);
                const std::size_t kt1 = (KT * (ks + 1u)) / static_cast<std::size_t>(ksplit_d);
                const std::size_t c0 = nt * 16u;
                const bool apply_bias = (ks == 0u);
                if (ntoks == 1) {
                    exl3_wpack_gemm_rows_esimd<1>(w_nt, a_base, asum_base, apply_bias, tok, ntoks, ffn, embd, kt0, kt1, c0, out_base);
                } else if (ntoks == 2) {
                    exl3_wpack_gemm_rows_esimd<2>(w_nt, a_base, asum_base, apply_bias, tok, ntoks, ffn, embd, kt0, kt1, c0, out_base);
                } else if (ntoks <= 4) {
                    exl3_wpack_gemm_rows_esimd<4>(w_nt, a_base, asum_base, apply_bias, tok, ntoks, ffn, embd, kt0, kt1, c0, out_base);
                } else {
                    exl3_wpack_gemm_rows_esimd<8>(w_nt, a_base, asum_base, apply_bias, tok, ntoks, ffn, embd, kt0, kt1, c0, out_base);
                }
            }
        };
        h.parallel_for(sycl::nd_range<1>(ceil_div_wpack(total_th, WG) * WG, WG),
                       Exl3WpackDownKernel{a_rot_d, desc, exp_tok_mask, n_exp_dev,
                                           asum_d,
                                           d_f32, total_th, ne_cap, M_z, embd, ffn, NT, KT, d_part,
                                           ksplit_d, m_bits});
    });
}

void kernel_exl3_pref_gateup_wpack_f32(const std::uint32_t* blocks,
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
    const std::size_t total_th = 2u * n_blocks * NT;
    const std::size_t WG = 8u;
    const auto* xg = reinterpret_cast<const sycl::half*>(x_rot_g);
    const auto* xu = reinterpret_cast<const sycl::half*>(x_rot_u);
    q.submit([&](sycl::handler& h) {
        struct Exl3PrefGuWpackKernel {
            const std::uint32_t* blocks;
            const sycl::half* xg;
            const sycl::half* xu;
            std::uint64_t layer_base, slot_bytes, gu_proj_bytes;
            float* yg;
            float* yu;
            std::size_t total_th, embd, ffn, NT, KT;

            auto get(syclexp::properties_tag) const {
                return syclexp::properties{sycl::ext::intel::experimental::grf_size<128>};
            }

            void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
                const std::size_t gid = it.get_global_id(0);
                if (gid >= total_th) return;
                const std::size_t proj = gid & 1u;
                const std::size_t itemidx = gid >> 1u;
                const std::size_t bi = itemidx / NT;
                const std::size_t nt = itemidx % NT;
                const std::uint32_t ex = blocks[bi * 4u + 0u];
                const std::size_t row0 = blocks[bi * 4u + 1u];
                const int cnt = static_cast<int>(blocks[bi * 4u + 2u]);
                const std::uint8_t* slot = reinterpret_cast<const std::uint8_t*>(
                    layer_base + static_cast<std::uint64_t>(ex) * slot_bytes);
                const auto* w_nt = reinterpret_cast<const std::uint32_t*>(
                    slot + (proj == 0u ? 0ull : gu_proj_bytes)) + nt * KT * 16u;
                const sycl::half* a_row0 = (proj == 0u ? xg : xu) + row0 * embd;
                float* out_row0 = (proj == 0u ? yg : yu) + row0 * ffn;
                const std::size_t c0 = nt * 16u;
                if (cnt == 1) {
                    exl3_wpack_gemm_contig_esimd<1>(w_nt, a_row0, cnt, embd, ffn, KT, c0, out_row0);
                } else if (cnt == 2) {
                    exl3_wpack_gemm_contig_esimd<2>(w_nt, a_row0, cnt, embd, ffn, KT, c0, out_row0);
                } else if (cnt <= 4) {
                    exl3_wpack_gemm_contig_esimd<4>(w_nt, a_row0, cnt, embd, ffn, KT, c0, out_row0);
                } else {
                    exl3_wpack_gemm_contig_esimd<8>(w_nt, a_row0, cnt, embd, ffn, KT, c0, out_row0);
                }
            }
        };
        h.parallel_for(sycl::nd_range<1>(ceil_div_wpack(total_th, WG) * WG, WG),
                       Exl3PrefGuWpackKernel{blocks, xg, xu, layer_base, slot_bytes, gu_proj_bytes,
                                             yg, yu, total_th, embd, ffn, NT, KT});
    });
}

void kernel_exl3_pref_down_wpack_f32(const std::uint32_t* blocks,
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
    const std::size_t total_th = n_blocks * NT;
    const std::size_t WG = 8u;
    const auto* ar = reinterpret_cast<const sycl::half*>(a_rot_d);
    q.submit([&](sycl::handler& h) {
        struct Exl3PrefDownWpackKernel {
            const std::uint32_t* blocks;
            const sycl::half* ar;
            std::uint64_t layer_base, slot_bytes, gu_proj_bytes;
            float* d_rows;
            std::size_t total_th, ffn, embd, NT, KT;

            auto get(syclexp::properties_tag) const {
                return syclexp::properties{sycl::ext::intel::experimental::grf_size<128>};
            }

            void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
                const std::size_t gid = it.get_global_id(0);
                if (gid >= total_th) return;
                const std::size_t bi = gid / NT;
                const std::size_t nt = gid % NT;
                const std::uint32_t ex = blocks[bi * 4u + 0u];
                const std::size_t row0 = blocks[bi * 4u + 1u];
                const int cnt = static_cast<int>(blocks[bi * 4u + 2u]);
                const std::uint8_t* slot = reinterpret_cast<const std::uint8_t*>(
                    layer_base + static_cast<std::uint64_t>(ex) * slot_bytes);
                const auto* w_nt = reinterpret_cast<const std::uint32_t*>(
                    slot + 2ull * gu_proj_bytes) + nt * KT * 16u;
                const sycl::half* a_row0 = ar + row0 * ffn;
                float* out_row0 = d_rows + row0 * embd;
                const std::size_t c0 = nt * 16u;
                if (cnt == 1) {
                    exl3_wpack_gemm_contig_esimd<1>(w_nt, a_row0, cnt, ffn, embd, KT, c0, out_row0);
                } else if (cnt == 2) {
                    exl3_wpack_gemm_contig_esimd<2>(w_nt, a_row0, cnt, ffn, embd, KT, c0, out_row0);
                } else if (cnt <= 4) {
                    exl3_wpack_gemm_contig_esimd<4>(w_nt, a_row0, cnt, ffn, embd, KT, c0, out_row0);
                } else {
                    exl3_wpack_gemm_contig_esimd<8>(w_nt, a_row0, cnt, ffn, embd, KT, c0, out_row0);
                }
            }
        };
        h.parallel_for(sycl::nd_range<1>(ceil_div_wpack(total_th, WG) * WG, WG),
                       Exl3PrefDownWpackKernel{blocks, ar, layer_base, slot_bytes, gu_proj_bytes,
                                               d_rows, total_th, ffn, embd, NT, KT});
    });
}

void kernel_exl3_wpack_dequant_batch_f16(const std::uint32_t* ex_ids,
                                         std::uint64_t layer_base, std::uint64_t slot_bytes,
                                         std::uint64_t proj_off,
                                         std::uint16_t* w_fp16,
                                         std::size_t n_ex, std::size_t K, std::size_t N) {
    if (!ex_ids || !w_fp16 || n_ex == 0 || (K % 32u) != 0u || (N % 16u) != 0u) return;
    auto& q = get_sycl_queue();
    const std::size_t NT = N / 16u;
    const std::size_t KT = K / 16u;
    const std::size_t KT2 = KT / 2u;
    const std::size_t total_th = n_ex * NT * KT2;
    constexpr std::size_t WG = 16u;
    auto* out_u32 = reinterpret_cast<std::uint32_t*>(w_fp16);
    const std::size_t K_u32 = K / 2u;

    q.submit([&](sycl::handler& h) {
        struct Exl3WpackDequantBatchF16Kernel {
            const std::uint32_t* ex_ids;
            std::uint64_t layer_base, slot_bytes, proj_off;
            std::uint32_t* out_u32;
            std::size_t total_th, NT, KT, KT2, N, K_u32;

            auto get(syclexp::properties_tag) const {
                return syclexp::properties{sycl::ext::intel::experimental::grf_size<256>};
            }

            static SYCL_ESIMD_FUNCTION ESIMD_INLINE esimd_ns::simd<std::uint32_t, 128>
            decode_tile_fp16_pk(const std::uint32_t* tp) {
                esimd_ns::simd<int, 128> b = exl3_wpack_tile_to_dpas_b(tp);
                esimd_ns::simd<std::uint32_t, 128> bu = b.bit_cast_view<std::uint32_t>();
                esimd_ns::simd<std::uint32_t, 128> pk;
                #pragma unroll
                for (int kp = 0; kp < 8; ++kp) {
                    const esimd_ns::simd<std::uint32_t, 16> raw_pair = bu.select<16, 1>(kp * 16);
                    esimd_ns::simd<std::uint16_t, 16> raw_lo = raw_pair & 0xFFFFu;
                    esimd_ns::simd<std::uint16_t, 16> raw_hi = raw_pair >> 16u;
                    const esimd_ns::simd<float, 16> f_lo =
                        esimd_ns::simd<float, 16>(raw_lo.bit_cast_view<sycl::half>()) * kExl3Mul1CF32 + kExl3Mul1DF32;
                    const esimd_ns::simd<float, 16> f_hi =
                        esimd_ns::simd<float, 16>(raw_hi.bit_cast_view<sycl::half>()) * kExl3Mul1CF32 + kExl3Mul1DF32;
                    esimd_ns::simd<sycl::half, 16> w_lo = f_lo;
                    esimd_ns::simd<sycl::half, 16> w_hi = f_hi;
                    esimd_ns::simd<std::uint16_t, 16> h_lo = w_lo.bit_cast_view<std::uint16_t>();
                    esimd_ns::simd<std::uint16_t, 16> h_hi = w_hi.bit_cast_view<std::uint16_t>();
                    pk.select<16, 1>(kp * 16) =
                        esimd_ns::simd<std::uint32_t, 16>(h_lo) |
                        (esimd_ns::simd<std::uint32_t, 16>(h_hi) << 16u);
                }
                return pk;
            }

            void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
                const std::size_t gid = it.get_global_id(0);
                if (gid >= total_th) return;
                const std::size_t kp2 = gid % KT2;
                const std::size_t tmp = gid / KT2;
                const std::size_t nt = tmp % NT;
                const std::size_t bi = tmp / NT;
                const std::uint32_t ex = ex_ids[bi];
                const std::uint32_t* tp0 = reinterpret_cast<const std::uint32_t*>(
                    layer_base + static_cast<std::uint64_t>(ex) * slot_bytes + proj_off) +
                    (nt * KT + kp2 * 2u) * 16u;

                esimd_ns::simd<std::uint32_t, 128> pk0 = decode_tile_fp16_pk(tp0);
                esimd_ns::simd<std::uint32_t, 128> pk1 = decode_tile_fp16_pk(tp0 + 16u);

                // Full 64-byte cache-line-aligned row stores (zero RFO write amplification).
                std::uint32_t* dst_base = out_u32 + (bi * N + nt * 16u) * K_u32 + kp2 * 16u;
                #pragma unroll
                for (int nl = 0; nl < 16; ++nl) {
                    esimd_ns::simd<std::uint32_t, 16> row16;
                    row16.select<8, 1>(0) = pk0.select<8, 16>(nl);
                    row16.select<8, 1>(8) = pk1.select<8, 16>(nl);
                    esimd_ns::block_store<std::uint32_t, 16>(dst_base + static_cast<std::size_t>(nl) * K_u32, row16);
                }
            }
        };
        h.parallel_for(sycl::nd_range<1>(ceil_div_wpack(total_th, WG) * WG, WG),
                       Exl3WpackDequantBatchF16Kernel{ex_ids, layer_base, slot_bytes, proj_off,
                                                      out_u32, total_th, NT, KT, KT2, N, K_u32});
    });
}

void kernel_exl3_pref_gu_fused32_wpack_f32(const std::uint32_t* blocks,
                                           const std::uint16_t* x_rot_g, const std::uint16_t* x_rot_u,
                                           const float* asum_g, const float* asum_u,
                                           std::uint64_t layer_base, std::uint64_t slot_bytes,
                                           std::uint64_t gu_proj_bytes,
                                           float* yg, float* yu,
                                           std::size_t n_blocks, std::size_t embd, std::size_t ffn) {
    if (!blocks || !x_rot_g || !x_rot_u || !asum_g || !asum_u || !yg || !yu || n_blocks == 0 ||
        (embd % 16u) != 0u || (ffn % 32u) != 0u) return;
    auto& q = get_sycl_queue();
    const std::size_t NT2 = ffn / 32u;
    const std::size_t KT = embd / 16u;
    const std::size_t total_th = 2u * n_blocks * NT2;
    constexpr std::size_t WG = 16u;
    const auto* xg = reinterpret_cast<const sycl::half*>(x_rot_g);
    const auto* xu = reinterpret_cast<const sycl::half*>(x_rot_u);

    q.submit([&](sycl::handler& h) {
        struct Exl3PrefGuFused32Kernel {
            const std::uint32_t* blocks;
            const sycl::half* xg;
            const sycl::half* xu;
            const float* asum_g;
            const float* asum_u;
            std::uint64_t layer_base, slot_bytes, gu_proj_bytes;
            float* yg;
            float* yu;
            std::size_t total_th, embd, ffn, NT2, KT;

            auto get(syclexp::properties_tag) const {
                return syclexp::properties{sycl::ext::intel::experimental::grf_size<256>};
            }

            void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
                const std::size_t gid = it.get_global_id(0);
                if (gid >= total_th) return;
                const std::size_t nt2 = gid % NT2;
                const std::size_t tmp = gid / NT2;
                const std::size_t proj = tmp & 1u;
                const std::size_t bi = tmp >> 1u;
                const std::uint32_t ex = blocks[bi * 4u + 0u];
                const std::size_t row0 = blocks[bi * 4u + 1u];
                const int cnt = static_cast<int>(blocks[bi * 4u + 2u]);
                const std::uint8_t* slot = reinterpret_cast<const std::uint8_t*>(
                    layer_base + static_cast<std::uint64_t>(ex) * slot_bytes);
                const auto* w_nt0 = reinterpret_cast<const std::uint32_t*>(
                    slot + (proj == 0u ? 0ull : gu_proj_bytes)) + (nt2 * 2u) * KT * 16u;
                const auto* w_nt1 = w_nt0 + KT * 16u;
                const sycl::half* a_row0 = (proj == 0u ? xg : xu) + row0 * embd;
                const float* asum_row0 = (proj == 0u ? asum_g : asum_u) + row0;
                float* out_row0 = (proj == 0u ? yg : yu) + row0 * ffn;
                const std::size_t c0 = nt2 * 32u;
                if (cnt > 16) {
                    exl3_wpack_gemm_tile32_esimd<4>(w_nt0, w_nt1, a_row0, asum_row0, cnt, embd, ffn, KT, c0, out_row0);
                } else if (cnt > 8) {
                    exl3_wpack_gemm_tile32_esimd<2>(w_nt0, w_nt1, a_row0, asum_row0, cnt, embd, ffn, KT, c0, out_row0);
                } else if (cnt > 4) {
                    exl3_wpack_gemm_tile32_esimd<1>(w_nt0, w_nt1, a_row0, asum_row0, cnt, embd, ffn, KT, c0, out_row0);
                } else {
                    exl3_wpack_gemm_small32_esimd<4>(w_nt0, w_nt1, a_row0, asum_row0, cnt, embd, ffn, KT, c0, out_row0);
                }
            }
        };
        h.parallel_for(sycl::nd_range<1>(ceil_div_wpack(total_th, WG) * WG, WG),
                       Exl3PrefGuFused32Kernel{blocks, xg, xu, asum_g, asum_u,
                                               layer_base, slot_bytes, gu_proj_bytes,
                                               yg, yu, total_th, embd, ffn, NT2, KT});
    });
}

void kernel_exl3_pref_down_fused32_wpack_f32(const std::uint32_t* blocks,
                                             const std::uint16_t* a_rot_d,
                                             const float* asum_d,
                                             std::uint64_t layer_base, std::uint64_t slot_bytes,
                                             std::uint64_t gu_proj_bytes,
                                             float* d_rows,
                                             std::size_t n_blocks, std::size_t ffn, std::size_t embd) {
    if (!blocks || !a_rot_d || !asum_d || !d_rows || n_blocks == 0 ||
        (ffn % 16u) != 0u || (embd % 32u) != 0u) return;
    auto& q = get_sycl_queue();
    const std::size_t NT2 = embd / 32u;
    const std::size_t KT = ffn / 16u;
    const std::size_t total_th = n_blocks * NT2;
    constexpr std::size_t WG = 16u;
    const auto* ar = reinterpret_cast<const sycl::half*>(a_rot_d);

    q.submit([&](sycl::handler& h) {
        struct Exl3PrefDownFused32Kernel {
            const std::uint32_t* blocks;
            const sycl::half* ar;
            const float* asum_d;
            std::uint64_t layer_base, slot_bytes, gu_proj_bytes;
            float* d_rows;
            std::size_t total_th, ffn, embd, NT2, KT;

            auto get(syclexp::properties_tag) const {
                return syclexp::properties{sycl::ext::intel::experimental::grf_size<256>};
            }

            void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
                const std::size_t gid = it.get_global_id(0);
                if (gid >= total_th) return;
                const std::size_t nt2 = gid % NT2;
                const std::size_t bi = gid / NT2;
                const std::uint32_t ex = blocks[bi * 4u + 0u];
                const std::size_t row0 = blocks[bi * 4u + 1u];
                const int cnt = static_cast<int>(blocks[bi * 4u + 2u]);
                const std::uint8_t* slot = reinterpret_cast<const std::uint8_t*>(
                    layer_base + static_cast<std::uint64_t>(ex) * slot_bytes);
                const auto* w_nt0 = reinterpret_cast<const std::uint32_t*>(
                    slot + 2ull * gu_proj_bytes) + (nt2 * 2u) * KT * 16u;
                const auto* w_nt1 = w_nt0 + KT * 16u;
                const sycl::half* a_row0 = ar + row0 * ffn;
                const float* asum_row0 = asum_d + row0;
                float* out_row0 = d_rows + row0 * embd;
                const std::size_t c0 = nt2 * 32u;
                if (cnt > 16) {
                    exl3_wpack_gemm_tile32_esimd<4>(w_nt0, w_nt1, a_row0, asum_row0, cnt, ffn, embd, KT, c0, out_row0);
                } else if (cnt > 8) {
                    exl3_wpack_gemm_tile32_esimd<2>(w_nt0, w_nt1, a_row0, asum_row0, cnt, ffn, embd, KT, c0, out_row0);
                } else if (cnt > 4) {
                    exl3_wpack_gemm_tile32_esimd<1>(w_nt0, w_nt1, a_row0, asum_row0, cnt, ffn, embd, KT, c0, out_row0);
                } else {
                    exl3_wpack_gemm_small32_esimd<4>(w_nt0, w_nt1, a_row0, asum_row0, cnt, ffn, embd, KT, c0, out_row0);
                }
            }
        };
        h.parallel_for(sycl::nd_range<1>(ceil_div_wpack(total_th, WG) * WG, WG),
                       Exl3PrefDownFused32Kernel{blocks, ar, asum_d,
                                                 layer_base, slot_bytes, gu_proj_bytes,
                                                 d_rows, total_th, ffn, embd, NT2, KT});
    });
}

} // namespace battlemage
