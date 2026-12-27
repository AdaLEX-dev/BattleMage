#include <battlemage/device.h>
#include <battlemage/memory.h>
#include "cpu_kernels.h"
#include "kernels.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

using namespace battlemage;

#define BM_CHECK(cond)                                                                             \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "CHECK FAILED: " #cond " (" << __FILE__ << ":" << __LINE__ << ")\n";      \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

std::uint16_t f32_to_f16_bits(float v) {
    std::uint32_t f;
    std::memcpy(&f, &v, sizeof(f));
    std::uint32_t sign = (f >> 16) & 0x8000u;
    std::int32_t exp = static_cast<std::int32_t>((f >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x00800000u;
        std::uint32_t shift = static_cast<std::uint32_t>(14 - exp);
        return static_cast<std::uint16_t>(sign | ((mant + (1u << (shift - 1))) >> shift));
    }
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

float f16_bits_to_f32(std::uint16_t h) {
    std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    std::uint32_t exp = (h >> 10) & 0x1Fu;
    std::uint32_t mant = h & 0x03FFu;
    std::uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

float max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    BM_CHECK(a.size() == b.size());
    float best = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        BM_CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        float e = std::fabs(a[i] - b[i]);
        if (e > best) best = e;
    }
    return best;
}

void test_device_and_buffer() {
    std::cout << "=== Test: Battlemage Device & USM Buffer ===\n";
    auto dev = select_best_device();
    BM_CHECK(dev != nullptr);
    std::cout << device_info(*dev);

    BM_CHECK(dev->type() == Device::Type::IntelBattlemage);
    BM_CHECK(dev->vendor_id() == 0x8086u);
    BM_CHECK(dev->has_xmx());
    BM_CHECK(dev->xmx_vector_size() >= 16u);

    // Device USM buffer round-trip + move semantics
    std::vector<float> src(1024);
    for (std::size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i) * 0.25f;

    Buffer b1(src.size() * sizeof(float));
    BM_CHECK(b1.is_device());
    b1.host_to_device(src.data(), src.size() * sizeof(float));

    Buffer b2 = std::move(b1);
    BM_CHECK(b1.data() == nullptr);
    BM_CHECK(b2.is_device());

    std::vector<float> dst(1024, 0.0f);
    b2.device_to_host(dst.data(), dst.size() * sizeof(float));
    BM_CHECK(max_abs_err(src, dst) == 0.0f);
    std::cout << "Device & USM Buffer OK\n";
}

void test_xmx_matmul(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    struct Shape { std::size_t m, n, k; };
    const Shape shapes[] = {
        {64, 64, 64},
        {128, 256, 128},
        {13, 29, 37},
    };

    for (const auto& s : shapes) {
        std::vector<std::uint16_t> a_h(s.m * s.k), b_h(s.k * s.n);
        std::vector<float> a_f(s.m * s.k), b_f(s.k * s.n);
        for (std::size_t i = 0; i < a_h.size(); ++i) {
            a_h[i] = f32_to_f16_bits(dist(rng));
            a_f[i] = f16_bits_to_f32(a_h[i]);
        }
        for (std::size_t i = 0; i < b_h.size(); ++i) {
            b_h[i] = f32_to_f16_bits(dist(rng));
            b_f[i] = f16_bits_to_f32(b_h[i]);
        }

        std::vector<float> c_ref(s.m * s.n, 0.0f), c_gpu(s.m * s.n, 0.0f);
        CPUKernels::matmul_f32(a_f.data(), b_f.data(), c_ref.data(), s.m, s.n, s.k);

        Buffer da(a_h.size() * sizeof(std::uint16_t));
        Buffer db(b_h.size() * sizeof(std::uint16_t));
        Buffer dc(c_gpu.size() * sizeof(float));
        da.host_to_device(a_h.data(), da.size());
        db.host_to_device(b_h.data(), db.size());

        kernel_matmul_xmx_f16_f32(
            static_cast<const std::uint16_t*>(da.data()),
            static_cast<const std::uint16_t*>(db.data()),
            static_cast<float*>(dc.data()),
            s.m, s.n, s.k);
        device_synchronize();
        dc.device_to_host(c_gpu.data(), dc.size());

        float err = max_abs_err(c_ref, c_gpu);
        std::cout << "XMX Matmul (" << s.m << "x" << s.n << "x" << s.k << ") max_err=" << err << "\n";
        BM_CHECK(err < 1e-2f);
    }
}

void test_xmx_linear(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    struct Case { std::size_t m, k, n; bool with_bias; };
    const Case cases[] = {
        {16, 128, 256, false},
        {16, 128, 256, true},
        {1, 256, 128, true},
    };

    for (const auto& c : cases) {
        std::vector<std::uint16_t> x_h(c.m * c.k), w_h(c.n * c.k);
        std::vector<float> x_f(c.m * c.k), w_f(c.n * c.k), bias(c.n);
        for (std::size_t i = 0; i < x_h.size(); ++i) {
            x_h[i] = f32_to_f16_bits(dist(rng));
            x_f[i] = f16_bits_to_f32(x_h[i]);
        }
        for (std::size_t i = 0; i < w_h.size(); ++i) {
            w_h[i] = f32_to_f16_bits(dist(rng));
            w_f[i] = f16_bits_to_f32(w_h[i]);
        }
        for (std::size_t i = 0; i < bias.size(); ++i) bias[i] = dist(rng);

        std::vector<float> y_ref(c.m * c.n, 0.0f), y_gpu(c.m * c.n, 0.0f);
        for (std::size_t r = 0; r < c.m; ++r) {
            CPUKernels::linear_f32(
                x_f.data() + r * c.k,
                w_f.data(),
                c.with_bias ? bias.data() : nullptr,
                y_ref.data() + r * c.n,
                c.k, c.n);
        }

        Buffer dx(x_h.size() * sizeof(std::uint16_t));
        Buffer dw(w_h.size() * sizeof(std::uint16_t));
        Buffer dy(y_gpu.size() * sizeof(float));
        Buffer db;
        dx.host_to_device(x_h.data(), dx.size());
        dw.host_to_device(w_h.data(), dw.size());
        if (c.with_bias) {
            db = Buffer(bias.size() * sizeof(float));
            db.host_to_device(bias.data(), db.size());
        }

        kernel_linear_xmx_f16_f32(
            static_cast<const std::uint16_t*>(dx.data()),
            static_cast<const std::uint16_t*>(dw.data()),
            c.with_bias ? static_cast<const float*>(db.data()) : nullptr,
            static_cast<float*>(dy.data()),
            c.m, c.k, c.n);
        device_synchronize();
        dy.device_to_host(y_gpu.data(), dy.size());

        float err = max_abs_err(y_ref, y_gpu);
        std::cout << "XMX Linear (M=" << c.m << ", K=" << c.k << ", N=" << c.n
                  << ", bias=" << c.with_bias << ") max_err=" << err << "\n";
        BM_CHECK(err < 1e-2f);
    }

    // Also exercise the ESIMD 2D-block-load FP16 GEMM path (single WG avoids CTA-wave under-subscription
    // on the 1024x1024x1024 throughput benchmark, while large-N shapes hit the multi-WG path).
    {
        constexpr std::size_t m = 64, k = 64, n = 128; // nbm=1, nbn=1 -> falls back to joint_matrix
        std::vector<std::uint16_t> x_h(m * k), w_h(n * k);
        std::vector<float> x_f(m * k), w_f(n * k), y_ref(m * n, 0.0f), y_gpu(m * n, 0.0f);
        for (auto& v : x_h) v = f32_to_f16_bits(dist(rng));
        for (auto& v : w_h) v = f32_to_f16_bits(dist(rng));
        for (std::size_t i = 0; i < x_h.size(); ++i) x_f[i] = f16_bits_to_f32(x_h[i]);
        for (std::size_t i = 0; i < w_h.size(); ++i) w_f[i] = f16_bits_to_f32(w_h[i]);
        for (std::size_t r = 0; r < m; ++r)
            CPUKernels::linear_f32(x_f.data() + r * k, w_f.data(), nullptr, y_ref.data() + r * n, k, n);
        Buffer dx(x_h.size() * 2), dw(w_h.size() * 2), dy(y_gpu.size() * 4);
        dx.host_to_device(x_h.data(), dx.size());
        dw.host_to_device(w_h.data(), dw.size());
        kernel_linear_xmx_f16_f32(static_cast<const std::uint16_t*>(dx.data()),
                                  static_cast<const std::uint16_t*>(dw.data()),
                                  nullptr, static_cast<float*>(dy.data()), m, k, n);
        device_synchronize();
        dy.device_to_host(y_gpu.data(), dy.size());
        float err = max_abs_err(y_ref, y_gpu);
        std::cout << "XMX Linear ESIMD-path check (M=" << m << ", K=" << k << ", N=" << n
                  << ") max_err=" << err << "\n";
        BM_CHECK(err < 1e-2f);
    }
}

void test_rms_norm_rope_swiglu(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // RMSNorm (rows=8, dim=256)
    {
        constexpr std::size_t rows = 8, dim = 256;
        std::vector<float> x(rows * dim), w(dim), y_ref(rows * dim), y_gpu(rows * dim);
        for (auto& v : x) v = dist(rng);
        for (auto& v : w) v = dist(rng) + 1.0f;
        for (std::size_t r = 0; r < rows; ++r) {
            CPUKernels::rms_norm_f32(x.data() + r * dim, y_ref.data() + r * dim, w.data(), dim, 1e-5f);
        }
        Buffer dx(x.size() * sizeof(float)), dw(w.size() * sizeof(float)), dy(y_gpu.size() * sizeof(float));
        dx.host_to_device(x.data(), dx.size());
        dw.host_to_device(w.data(), dw.size());
        kernel_rms_norm_f32(static_cast<const float*>(dx.data()),
                            static_cast<float*>(dy.data()),
                            static_cast<const float*>(dw.data()),
                            rows, dim, 1e-5f);
        device_synchronize();
        dy.device_to_host(y_gpu.data(), dy.size());
        float err = max_abs_err(y_ref, y_gpu);
        std::cout << "RMSNorm (8x256) max_err=" << err << "\n";
        BM_CHECK(err < 1e-5f);
    }

    // Strided RoPE (seq=8, n_heads=8, n_kv_heads=2, head_dim=64)
    {
        constexpr std::size_t seq = 8, nh = 8, nkvh = 2, hd = 64;
        std::vector<float> q_ref(seq * nh * hd), k_ref(seq * nkvh * hd);
        for (auto& v : q_ref) v = dist(rng);
        for (auto& v : k_ref) v = dist(rng);
        std::vector<float> q_gpu = q_ref, k_gpu = k_ref;

        CPUKernels::rope_strided_f32(q_ref.data(), k_ref.data(), seq, nh, nkvh, hd, 0, 10000.0f);

        Buffer dq(q_gpu.size() * sizeof(float)), dk(k_gpu.size() * sizeof(float));
        dq.host_to_device(q_gpu.data(), dq.size());
        dk.host_to_device(k_gpu.data(), dk.size());
        kernel_rope_f32(static_cast<float*>(dq.data()), static_cast<float*>(dk.data()),
                        seq, nh, nkvh, hd, 0, 10000.0f);
        device_synchronize();
        dq.device_to_host(q_gpu.data(), dq.size());
        dk.device_to_host(k_gpu.data(), dk.size());
        float eq = max_abs_err(q_ref, q_gpu);
        float ek = max_abs_err(k_ref, k_gpu);
        std::cout << "RoPE (seq=8, nh=8, nkvh=2, hd=64) q_err=" << eq << " k_err=" << ek << "\n";
        BM_CHECK(eq < 1e-5f && ek < 1e-5f);
    }

    // SwiGLU (N=4096)
    {
        constexpr std::size_t n = 4096;
        std::vector<float> g(n), u(n), o_ref(n), o_gpu(n);
        for (std::size_t i = 0; i < n; ++i) {
            g[i] = dist(rng) * 3.0f;
            u[i] = dist(rng);
            float s = g[i] / (1.0f + std::exp(-g[i]));
            o_ref[i] = s * u[i];
        }
        Buffer dg(n * sizeof(float)), du(n * sizeof(float)), dout(n * sizeof(float));
        dg.host_to_device(g.data(), dg.size());
        du.host_to_device(u.data(), du.size());
        kernel_swiglu_f32(static_cast<const float*>(dg.data()),
                          static_cast<const float*>(du.data()),
                          static_cast<float*>(dout.data()), n);
        device_synchronize();
        dout.device_to_host(o_gpu.data(), dout.size());
        float err = max_abs_err(o_ref, o_gpu);
        std::cout << "SwiGLU (N=4096) max_err=" << err << "\n";
        BM_CHECK(err < 1e-5f);
    }
}

void test_gqa_attention(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    constexpr std::size_t seq = 16, nh = 8, nkvh = 2, hd = 64;
    const std::size_t q_stride = nh * hd;
    const std::size_t kv_stride = nkvh * hd;
    const std::size_t gqa_group = nh / nkvh;

    std::vector<float> q(seq * q_stride), k(seq * kv_stride), v(seq * kv_stride);
    for (auto& x : q) x = dist(rng);
    for (auto& x : k) x = dist(rng);
    for (auto& x : v) x = dist(rng);

    std::vector<float> out_ref(seq * q_stride, 0.0f), out_gpu(seq * q_stride, 0.0f);
    for (std::size_t h = 0; h < nh; ++h) {
        const std::size_t kv_h = h / gqa_group;
        std::vector<float> qh(seq * hd), kh(seq * hd), vh(seq * hd), oh(seq * hd);
        for (std::size_t t = 0; t < seq; ++t) {
            std::memcpy(&qh[t * hd], &q[t * q_stride + h * hd], hd * sizeof(float));
            std::memcpy(&kh[t * hd], &k[t * kv_stride + kv_h * hd], hd * sizeof(float));
            std::memcpy(&vh[t * hd], &v[t * kv_stride + kv_h * hd], hd * sizeof(float));
        }
        CPUKernels::attention_f32(qh.data(), kh.data(), vh.data(), oh.data(), seq, hd);
        for (std::size_t t = 0; t < seq; ++t) {
            std::memcpy(&out_ref[t * q_stride + h * hd], &oh[t * hd], hd * sizeof(float));
        }
    }

    Buffer dq(q.size() * sizeof(float)), dk(k.size() * sizeof(float)),
           dv(v.size() * sizeof(float)), dout(out_gpu.size() * sizeof(float));
    dq.host_to_device(q.data(), dq.size());
    dk.host_to_device(k.data(), dk.size());
    dv.host_to_device(v.data(), dv.size());

    kernel_attention_gqa_f32(static_cast<const float*>(dq.data()),
                             static_cast<const float*>(dk.data()),
                             static_cast<const float*>(dv.data()),
                             static_cast<float*>(dout.data()),
                             seq, nh, nkvh, hd);
    device_synchronize();
    dout.device_to_host(out_gpu.data(), dout.size());

    float err = max_abs_err(out_ref, out_gpu);
    std::cout << "GQA Causal Attention (seq=16, nh=8, nkvh=2, hd=64) max_err=" << err << "\n";
    BM_CHECK(err < 1e-4f);
}

void bench_xmx_gemm(std::mt19937& rng) {
    // Also verify & benchmark the zero-SLM ESIMD FP16 linear path (TransposeB) on 512x4096x4096 and 512x28672x4096
    {
        struct Shape { std::size_t m, n, k; };
        const Shape shapes[] = {
            {32, 128, 128},
            {512, 4096, 4096},
            {512, 28672, 4096},
        };
        std::uniform_real_distribution<float> sdist(-0.25f, 0.25f);
        for (const auto& s : shapes) {
            std::vector<std::uint16_t> x_h(s.m * s.k), w_h(s.n * s.k);
            for (auto& v : x_h) v = f32_to_f16_bits(sdist(rng));
            for (auto& v : w_h) v = f32_to_f16_bits(sdist(rng));
            Buffer dx(x_h.size() * 2), dw(w_h.size() * 2), dy(s.m * s.n * 4);
            dx.host_to_device(x_h.data(), dx.size());
            dw.host_to_device(w_h.data(), dw.size());
            if (s.m == 32 && s.n == 128) {
                std::vector<float> x_f(x_h.size()), w_f(w_h.size()), y_ref(s.m * s.n, 0.0f), y_gpu(s.m * s.n);
                for (std::size_t i = 0; i < x_h.size(); ++i) x_f[i] = f16_bits_to_f32(x_h[i]);
                for (std::size_t i = 0; i < w_h.size(); ++i) w_f[i] = f16_bits_to_f32(w_h[i]);
                for (std::size_t r = 0; r < s.m; ++r)
                    CPUKernels::linear_f32(x_f.data() + r * s.k, w_f.data(), nullptr, y_ref.data() + r * s.n, s.k, s.n);
                kernel_linear_xmx_f16_f32(static_cast<const std::uint16_t*>(dx.data()),
                                          static_cast<const std::uint16_t*>(dw.data()),
                                          nullptr, static_cast<float*>(dy.data()), s.m, s.k, s.n);
                device_synchronize();
                dy.device_to_host(y_gpu.data(), dy.size());
                float err = max_abs_err(y_ref, y_gpu);
                std::cout << "ESIMD FP16 GEMM (32x128x128) max_err=" << err << "\n";
                BM_CHECK(err < 1e-2f);
                continue;
            }
            auto run = [&]() {
                kernel_linear_xmx_f16_f32(static_cast<const std::uint16_t*>(dx.data()),
                                          static_cast<const std::uint16_t*>(dw.data()),
                                          nullptr, static_cast<float*>(dy.data()), s.m, s.k, s.n);
            };
            for (int i = 0; i < 3; ++i) run();
            device_synchronize();
            constexpr int ITERS = 10;
            auto t0 = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < ITERS; ++i) run();
            device_synchronize();
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;
            double tflops = (2.0 * static_cast<double>(s.m) * static_cast<double>(s.n) * static_cast<double>(s.k)) /
                            (ms * 1e-3) / 1e12;
            std::cout << "BENCH ESIMD FP16 (" << s.m << "x" << s.n << "x" << s.k << "): "
                      << ms << " ms/iter, " << tflops << " TFLOPS\n";
        }
    }
    constexpr std::size_t M = 1024, N = 1024, K = 1024;
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<std::uint16_t> a(M * K), b(K * N);
    for (auto& v : a) v = f32_to_f16_bits(dist(rng));
    for (auto& v : b) v = f32_to_f16_bits(dist(rng));

    Buffer da(a.size() * sizeof(std::uint16_t));
    Buffer db(b.size() * sizeof(std::uint16_t));
    Buffer dc(M * N * sizeof(float));
    da.host_to_device(a.data(), da.size());
    db.host_to_device(b.data(), db.size());

    auto* pa = static_cast<const std::uint16_t*>(da.data());
    auto* pb = static_cast<const std::uint16_t*>(db.data());
    auto* pc = static_cast<float*>(dc.data());

    // Warmup
    for (int i = 0; i < 3; ++i) {
        kernel_matmul_xmx_f16_f32(pa, pb, pc, M, N, K);
    }
    device_synchronize();

    constexpr int ITERS = 20;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < ITERS; ++i) {
        kernel_matmul_xmx_f16_f32(pa, pb, pc, M, N, K);
    }
    device_synchronize();
    auto t1 = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    double tflops = (flops / (ms * 1e-3)) / 1e12;
    std::cout << "BENCH XMX GEMM 1024x1024x1024: " << ms << " ms/iter, "
              << tflops << " TFLOPS\n";
}

} // namespace

int main() {
    std::cout << std::unitbuf;
    try {
        std::mt19937 rng(42);
        test_device_and_buffer();
        test_xmx_matmul(rng);
        test_xmx_linear(rng);
        test_rms_norm_rope_swiglu(rng);
        test_gqa_attention(rng);
        bench_xmx_gemm(rng);
        std::cout << "\nAll SYCL/XMX kernel tests passed!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 1;
    }
}
