#include <battlemage/device.h>
#include <battlemage/memory.h>
#include "cpu_kernels.h"
#include "kernels.h"
#include "quant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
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

std::vector<float> dequant_f16_host(const std::vector<std::uint16_t>& h) {
    std::vector<float> out(h.size());
    for (std::size_t i = 0; i < h.size(); ++i) out[i] = fp16_bits_to_f32(h[i]);
    return out;
}

void test_int8_xmx(std::mt19937& rng) {
    std::cout << "=== Test: INT8 XMX DPAS ===\n";
    std::uniform_int_distribution<int> idist(-127, 127);

    struct Shape { std::size_t m, n, k; };
    const Shape shapes[] = {
        {64, 64, 64},
        {128, 256, 128},
        {13, 29, 45},
    };

    for (const auto& s : shapes) {
        std::vector<std::int8_t> a(s.m * s.k), b(s.k * s.n);
        for (auto& v : a) v = static_cast<std::int8_t>(idist(rng));
        for (auto& v : b) v = static_cast<std::int8_t>(idist(rng));

        std::vector<std::int32_t> c_ref(s.m * s.n, 0), c_gpu(s.m * s.n, 0);
        for (std::size_t i = 0; i < s.m; ++i) {
            for (std::size_t j = 0; j < s.n; ++j) {
                std::int32_t sum = 0;
                for (std::size_t p = 0; p < s.k; ++p) {
                    sum += static_cast<std::int32_t>(a[i * s.k + p]) *
                           static_cast<std::int32_t>(b[p * s.n + j]);
                }
                c_ref[i * s.n + j] = sum;
            }
        }

        Buffer da(a.size()), db(b.size()), dc(c_gpu.size() * sizeof(std::int32_t));
        da.host_to_device(a.data(), da.size());
        db.host_to_device(b.data(), db.size());
        kernel_matmul_xmx_i8_i32(
            static_cast<const std::int8_t*>(da.data()),
            static_cast<const std::int8_t*>(db.data()),
            static_cast<std::int32_t*>(dc.data()),
            s.m, s.n, s.k);
        device_synchronize();
        dc.device_to_host(c_gpu.data(), dc.size());

        std::int32_t max_diff = 0;
        for (std::size_t i = 0; i < c_ref.size(); ++i) {
            std::int32_t d = std::abs(c_ref[i] - c_gpu[i]);
            if (d > max_diff) max_diff = d;
        }
        std::cout << "INT8 XMX (" << s.m << "x" << s.n << "x" << s.k << ") max_diff=" << max_diff << "\n";
        BM_CHECK(max_diff == 0);
    }

    // Benchmark 1024x1024x1024 INT8 XMX
    constexpr std::size_t M = 1024, N = 1024, K = 1024;
    std::vector<std::int8_t> a(M * K), b(K * N);
    for (auto& v : a) v = static_cast<std::int8_t>(idist(rng));
    for (auto& v : b) v = static_cast<std::int8_t>(idist(rng));
    Buffer da(a.size()), db(b.size()), dc(M * N * sizeof(std::int32_t));
    da.host_to_device(a.data(), da.size());
    db.host_to_device(b.data(), db.size());
    auto* pa = static_cast<const std::int8_t*>(da.data());
    auto* pb = static_cast<const std::int8_t*>(db.data());
    auto* pc = static_cast<std::int32_t*>(dc.data());

    for (int i = 0; i < 3; ++i) kernel_matmul_xmx_i8_i32(pa, pb, pc, M, N, K);
    device_synchronize();

    constexpr int ITERS = 20;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < ITERS; ++i) kernel_matmul_xmx_i8_i32(pa, pb, pc, M, N, K);
    device_synchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;
    double tops = (2.0 * M * N * K) / (ms * 1e-3) / 1e12;
    std::cout << "BENCH INT8 XMX 1024x1024x1024: " << ms << " ms/iter, " << tops << " TOPS\n";
}

void test_quant_formats_and_linear(std::mt19937& rng) {
    std::cout << "=== Test: BMG-Q4 / BMG-Q3 / BMG-FP8 ===\n";
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    constexpr std::size_t N = 256, K = 128;

    std::vector<float> w(N * K);
    std::vector<float> bias(N);
    for (auto& v : w) v = dist(rng);
    for (auto& v : bias) v = dist(rng) * 0.25f;

    std::vector<std::uint16_t> x16_h(16 * K), x1_h(K);
    std::vector<float> x16_f(16 * K), x1_f(K);
    for (std::size_t i = 0; i < x16_h.size(); ++i) {
        x16_h[i] = f32_to_fp16_bits(dist(rng));
        x16_f[i] = fp16_bits_to_f32(x16_h[i]);
    }
    for (std::size_t i = 0; i < x1_h.size(); ++i) {
        x1_h[i] = f32_to_fp16_bits(dist(rng));
        x1_f[i] = fp16_bits_to_f32(x1_h[i]);
    }

    Buffer dx16(x16_h.size() * 2), dx1(x1_h.size() * 2), dbias(bias.size() * 4);
    dx16.host_to_device(x16_h.data(), dx16.size());
    dx1.host_to_device(x1_h.data(), dx1.size());
    dbias.host_to_device(bias.data(), dbias.size());

    auto compute_ref = [&](const std::vector<float>& wd, const std::vector<float>& x, std::size_t m) {
        std::vector<float> y(m * N, 0.0f);
        for (std::size_t r = 0; r < m; ++r) {
            CPUKernels::linear_f32(x.data() + r * K, wd.data(), bias.data(), y.data() + r * N, K, N);
        }
        return y;
    };

    // ----- BMG-Q4 -----
    {
        auto q4 = quantize_matrix_bmg_q4(w.data(), N, K);
        std::vector<float> w_cpu(N * K);
        dequantize_matrix_bmg_q4(q4, w_cpu.data());

        Buffer dp(q4.packed.size() * 4), ds(q4.scales.size() * 2), dw16(N * K * 2);
        dp.host_to_device(q4.packed.data(), dp.size());
        ds.host_to_device(q4.scales.data(), ds.size());
        kernel_dequant_q4_to_f16(
            static_cast<const std::uint32_t*>(dp.data()),
            static_cast<const std::uint16_t*>(ds.data()),
            static_cast<std::uint16_t*>(dw16.data()), N, K);
        device_synchronize();
        std::vector<std::uint16_t> w16_host(N * K);
        dw16.device_to_host(w16_host.data(), dw16.size());
        float dq_err = max_abs_err(w_cpu, dequant_f16_host(w16_host));
        std::cout << "BMG-Q4 dequant max_err=" << dq_err << "\n";
        BM_CHECK(dq_err < 1e-3f);

        Buffer dy16(16 * N * 4), dy1(N * 4);
        kernel_linear_q4_f16_f32(
            static_cast<const std::uint16_t*>(dx16.data()),
            static_cast<const std::uint32_t*>(dp.data()),
            static_cast<const std::uint16_t*>(ds.data()),
            static_cast<const float*>(dbias.data()),
            static_cast<float*>(dy16.data()), 16, K, N);
        kernel_linear_q4_f16_f32(
            static_cast<const std::uint16_t*>(dx1.data()),
            static_cast<const std::uint32_t*>(dp.data()),
            static_cast<const std::uint16_t*>(ds.data()),
            static_cast<const float*>(dbias.data()),
            static_cast<float*>(dy1.data()), 1, K, N);
        device_synchronize();
        std::vector<float> y16(16 * N), y1(N);
        dy16.device_to_host(y16.data(), dy16.size());
        dy1.device_to_host(y1.data(), dy1.size());
        float e16 = max_abs_err(compute_ref(w_cpu, x16_f, 16), y16);
        float e1 = max_abs_err(compute_ref(w_cpu, x1_f, 1), y1);
        std::cout << "BMG-Q4 linear prefill(M=16) err=" << e16 << ", decode(M=1) err=" << e1 << "\n";
        BM_CHECK(e16 < 1e-2f && e1 < 1e-2f);
    }

    // ----- BMG-Q3 -----
    {
        auto q3 = quantize_matrix_bmg_q3(w.data(), N, K);
        std::vector<float> w_cpu(N * K);
        dequantize_matrix_bmg_q3(q3, w_cpu.data());

        Buffer dp(q3.packed.size() * 4), ds(q3.scales.size() * 2), dw16(N * K * 2);
        dp.host_to_device(q3.packed.data(), dp.size());
        ds.host_to_device(q3.scales.data(), ds.size());
        kernel_dequant_q3_to_f16(
            static_cast<const std::uint32_t*>(dp.data()),
            static_cast<const std::uint16_t*>(ds.data()),
            static_cast<std::uint16_t*>(dw16.data()), N, K);
        device_synchronize();
        std::vector<std::uint16_t> w16_host(N * K);
        dw16.device_to_host(w16_host.data(), dw16.size());
        float dq_err = max_abs_err(w_cpu, dequant_f16_host(w16_host));
        std::cout << "BMG-Q3 dequant max_err=" << dq_err << "\n";
        BM_CHECK(dq_err < 1e-3f);

        Buffer dy16(16 * N * 4), dy1(N * 4);
        kernel_linear_q3_f16_f32(
            static_cast<const std::uint16_t*>(dx16.data()),
            static_cast<const std::uint32_t*>(dp.data()),
            static_cast<const std::uint16_t*>(ds.data()),
            static_cast<const float*>(dbias.data()),
            static_cast<float*>(dy16.data()), 16, K, N);
        kernel_linear_q3_f16_f32(
            static_cast<const std::uint16_t*>(dx1.data()),
            static_cast<const std::uint32_t*>(dp.data()),
            static_cast<const std::uint16_t*>(ds.data()),
            static_cast<const float*>(dbias.data()),
            static_cast<float*>(dy1.data()), 1, K, N);
        device_synchronize();
        std::vector<float> y16(16 * N), y1(N);
        dy16.device_to_host(y16.data(), dy16.size());
        dy1.device_to_host(y1.data(), dy1.size());
        float e16 = max_abs_err(compute_ref(w_cpu, x16_f, 16), y16);
        float e1 = max_abs_err(compute_ref(w_cpu, x1_f, 1), y1);
        std::cout << "BMG-Q3 linear prefill(M=16) err=" << e16 << ", decode(M=1) err=" << e1 << "\n";
        BM_CHECK(e16 < 1e-2f && e1 < 1e-2f);
    }

    // ----- BMG-FP8 (E4M3FN) -----
    {
        auto q8 = quantize_matrix_fp8_e4m3(w.data(), N, K);
        std::vector<float> w_cpu(N * K);
        dequantize_matrix_fp8_e4m3(q8, w_cpu.data());

        Buffer dd(q8.data.size()), ds(q8.row_scales.size() * 4), dw16(N * K * 2);
        dd.host_to_device(q8.data.data(), dd.size());
        ds.host_to_device(q8.row_scales.data(), ds.size());
        kernel_dequant_fp8_to_f16(
            static_cast<const std::uint8_t*>(dd.data()),
            static_cast<const float*>(ds.data()),
            static_cast<std::uint16_t*>(dw16.data()), N, K);
        device_synchronize();
        std::vector<std::uint16_t> w16_host(N * K);
        dw16.device_to_host(w16_host.data(), dw16.size());
        float dq_err = max_abs_err(w_cpu, dequant_f16_host(w16_host));
        std::cout << "BMG-FP8 dequant max_err=" << dq_err << "\n";
        BM_CHECK(dq_err < 1e-3f);

        Buffer dy16(16 * N * 4), dy1(N * 4);
        kernel_linear_fp8_f16_f32(
            static_cast<const std::uint16_t*>(dx16.data()),
            static_cast<const std::uint8_t*>(dd.data()),
            static_cast<const float*>(ds.data()),
            static_cast<const float*>(dbias.data()),
            static_cast<float*>(dy16.data()), 16, K, N);
        kernel_linear_fp8_f16_f32(
            static_cast<const std::uint16_t*>(dx1.data()),
            static_cast<const std::uint8_t*>(dd.data()),
            static_cast<const float*>(ds.data()),
            static_cast<const float*>(dbias.data()),
            static_cast<float*>(dy1.data()), 1, K, N);
        device_synchronize();
        std::vector<float> y16(16 * N), y1(N);
        dy16.device_to_host(y16.data(), dy16.size());
        dy1.device_to_host(y1.data(), dy1.size());
        float e16 = max_abs_err(compute_ref(w_cpu, x16_f, 16), y16);
        float e1 = max_abs_err(compute_ref(w_cpu, x1_f, 1), y1);
        std::cout << "BMG-FP8 linear prefill(M=16) err=" << e16 << ", decode(M=1) err=" << e1 << "\n";
        BM_CHECK(e16 < 1e-2f && e1 < 1e-2f);
    }
}

void bench_decode_gemv(std::mt19937& rng) {
    std::cout << "=== Benchmark: LLM Decode GEMV (M=1, K=4096, N=4096) ===\n";
    constexpr std::size_t K = 4096, N = 4096;
    constexpr int WARMUP = 5;
    constexpr int ITERS = 50;

    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> w(N * K);
    std::vector<std::uint16_t> w16(N * K), x16(K);
    for (std::size_t i = 0; i < w.size(); ++i) {
        w[i] = dist(rng);
        w16[i] = f32_to_fp16_bits(w[i]);
    }
    for (auto& v : x16) v = f32_to_fp16_bits(dist(rng));

    auto q8 = quantize_matrix_fp8_e4m3(w.data(), N, K);
    auto q4 = quantize_matrix_bmg_q4(w.data(), N, K);
    auto q3 = quantize_matrix_bmg_q3(w.data(), N, K);

    Buffer dx(K * 2), dy(N * 4);
    Buffer dw16(w16.size() * 2);
    Buffer dw8(q8.data.size()), ds8(q8.row_scales.size() * 4);
    Buffer dw4(q4.packed.size() * 4), ds4(q4.scales.size() * 2);
    Buffer dw3(q3.packed.size() * 4), ds3(q3.scales.size() * 2);

    dx.host_to_device(x16.data(), dx.size());
    dw16.host_to_device(w16.data(), dw16.size());
    dw8.host_to_device(q8.data.data(), dw8.size());
    ds8.host_to_device(q8.row_scales.data(), ds8.size());
    dw4.host_to_device(q4.packed.data(), dw4.size());
    ds4.host_to_device(q4.scales.data(), ds4.size());
    dw3.host_to_device(q3.packed.data(), dw3.size());
    ds3.host_to_device(q3.scales.data(), ds3.size());

    auto* px = static_cast<const std::uint16_t*>(dx.data());
    auto* py = static_cast<float*>(dy.data());

    double base_ms = 0.0;
    auto run_bench = [&](const char* label, std::size_t w_bytes, auto&& fn) {
        for (int i = 0; i < WARMUP; ++i) fn();
        device_synchronize();
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < ITERS; ++i) fn();
        device_synchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;
        if (base_ms == 0.0) base_ms = ms;
        double gbps = (static_cast<double>(w_bytes) / (ms * 1e-3)) / 1e9;
        double speedup = base_ms / ms;
        std::cout << std::left << std::setw(10) << label
                  << std::fixed << std::setprecision(4) << ms << " ms | "
                  << std::setprecision(1) << gbps << " GB/s | "
                  << std::setprecision(2) << speedup << "x vs FP16 | "
                  << std::setprecision(2) << (static_cast<double>(w_bytes) / (1024.0 * 1024.0)) << " MiB\n";
    };

    run_bench("FP16", dw16.size(), [&] {
        kernel_linear_xmx_f16_f32(px, static_cast<const std::uint16_t*>(dw16.data()), nullptr, py, 1, K, N);
    });
    run_bench("FP8", dw8.size() + ds8.size(), [&] {
        kernel_linear_fp8_f16_f32(px, static_cast<const std::uint8_t*>(dw8.data()),
                                  static_cast<const float*>(ds8.data()), nullptr, py, 1, K, N);
    });
    run_bench("BMG-Q4", dw4.size() + ds4.size(), [&] {
        kernel_linear_q4_f16_f32(px, static_cast<const std::uint32_t*>(dw4.data()),
                                 static_cast<const std::uint16_t*>(ds4.data()), nullptr, py, 1, K, N);
    });
    run_bench("BMG-Q3", dw3.size() + ds3.size(), [&] {
        kernel_linear_q3_f16_f32(px, static_cast<const std::uint32_t*>(dw3.data()),
                                 static_cast<const std::uint16_t*>(ds3.data()), nullptr, py, 1, K, N);
    });
}

void test_and_bench_w4a16_prefill(std::mt19937& rng) {
    std::cout << "=== Test & Benchmark: Fused W4A16 XMX Prefill ===\n";
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    struct Shape { std::size_t m, n, k; };
    const Shape test_shapes[] = {
        {64, 256, 128},  // SG_M_TILES = 2
        {128, 256, 128}, // SG_M_TILES = 4
        {128, 128, 256}, // multi-group K
    };
    for (const auto& s : test_shapes) {
        std::vector<float> w(s.n * s.k), x_f(s.m * s.k), y_ref(s.m * s.n, 0.0f), y_gpu(s.m * s.n, 0.0f);
        std::vector<std::uint16_t> x_h(s.m * s.k);
        for (auto& v : w) v = dist(rng);
        for (std::size_t i = 0; i < x_h.size(); ++i) {
            x_h[i] = f32_to_fp16_bits(dist(rng));
            x_f[i] = fp16_bits_to_f32(x_h[i]);
        }
        auto q4 = quantize_matrix_bmg_q4(w.data(), s.n, s.k);
        std::vector<float> w_cpu(s.n * s.k);
        dequantize_matrix_bmg_q4(q4, w_cpu.data());
        for (std::size_t r = 0; r < s.m; ++r) {
            CPUKernels::linear_f32(x_f.data() + r * s.k, w_cpu.data(), nullptr, y_ref.data() + r * s.n, s.k, s.n);
        }

        Buffer dx(x_h.size() * 2), dp(q4.packed.size() * 4), ds(q4.scales.size() * 2), dy(y_gpu.size() * 4);
        dx.host_to_device(x_h.data(), dx.size());
        dp.host_to_device(q4.packed.data(), dp.size());
        ds.host_to_device(q4.scales.data(), ds.size());
        kernel_linear_q4_f16_f32(
            static_cast<const std::uint16_t*>(dx.data()),
            static_cast<const std::uint32_t*>(dp.data()),
            static_cast<const std::uint16_t*>(ds.data()),
            nullptr,
            static_cast<float*>(dy.data()),
            s.m, s.k, s.n);
        device_synchronize();
        dy.device_to_host(y_gpu.data(), dy.size());
        float err = max_abs_err(y_ref, y_gpu);
        std::cout << "Fused W4A16 (" << s.m << "x" << s.n << "x" << s.k << ") max_err=" << err << "\n";
        BM_CHECK(err < 2e-2f);
    }

    const Shape bench_shapes[] = {
        {512, 4096, 4096},
        {512, 4096, 14336},
        {512, 28672, 4096},
    };
    constexpr int WARMUP = 5;
    constexpr int ITERS = 20;
    for (const auto& s : bench_shapes) {
        std::vector<float> w(s.n * s.k);
        std::vector<std::uint16_t> x_h(s.m * s.k);
        for (auto& v : w) v = dist(rng);
        for (auto& v : x_h) v = f32_to_fp16_bits(dist(rng));
        auto q4 = quantize_matrix_bmg_q4(w.data(), s.n, s.k);

        Buffer dx(x_h.size() * 2), dp(q4.packed.size() * 4), ds(q4.scales.size() * 2), dy(s.m * s.n * 4);
        dx.host_to_device(x_h.data(), dx.size());
        dp.host_to_device(q4.packed.data(), dp.size());
        ds.host_to_device(q4.scales.data(), ds.size());

        auto run_once = [&] {
            kernel_linear_q4_f16_f32(
                static_cast<const std::uint16_t*>(dx.data()),
                static_cast<const std::uint32_t*>(dp.data()),
                static_cast<const std::uint16_t*>(ds.data()),
                nullptr,
                static_cast<float*>(dy.data()),
                s.m, s.k, s.n);
        };
        for (int i = 0; i < WARMUP; ++i) run_once();
        device_synchronize();
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < ITERS; ++i) run_once();
        device_synchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;
        double tflops = (2.0 * static_cast<double>(s.m) * static_cast<double>(s.n) * static_cast<double>(s.k)) /
                        (ms * 1e-3) / 1e12;
        std::cout << "BENCH W4A16 (" << s.m << "x" << s.n << "x" << s.k << "): "
                  << std::fixed << std::setprecision(3) << ms << " ms/iter, "
                  << std::setprecision(2) << tflops << " TFLOPS\n";
    }
}

void test_and_bench_w4a8_prefill(std::mt19937& rng) {
    std::cout << "=== Test & Benchmark: W4A8 s4 x s8 ESIMD XMX Prefill ===\n";
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    struct Shape { std::size_t m, n, k; };
    const Shape verify_shapes[] = {
        {16, 64, 128},
        {25, 64, 128},
        {128, 256, 256},
        {7, 260, 128},
        {11, 260, 256},
        {25, 260, 128},
        {31, 64, 128},
        {16, 64, 32},
        {16, 64, 64},
    };
    for (const auto& s : verify_shapes) {
        std::vector<float> w(s.n * s.k), x_f(s.m * s.k), y_ref(s.m * s.n, 0.0f), y_gpu(s.m * s.n, 0.0f);
        std::vector<std::uint16_t> x_h(s.m * s.k);
        for (auto& v : w) v = dist(rng);
        for (std::size_t i = 0; i < x_h.size(); ++i) {
            x_h[i] = f32_to_fp16_bits(dist(rng));
            x_f[i] = fp16_bits_to_f32(x_h[i]);
        }
        auto q4 = quantize_matrix_bmg_q4(w.data(), s.n, s.k);
        std::vector<float> w_cpu(s.n * s.k);
        dequantize_matrix_bmg_q4(q4, w_cpu.data());
        for (std::size_t r = 0; r < s.m; ++r) {
            CPUKernels::linear_f32(x_f.data() + r * s.k, w_cpu.data(), nullptr, y_ref.data() + r * s.n, s.k, s.n);
        }

        Buffer dx(x_h.size() * 2), dp(q4.packed.size() * 4), ds(q4.scales.size() * 2), dy(y_gpu.size() * 4);
        dx.host_to_device(x_h.data(), dx.size());
        dp.host_to_device(q4.packed.data(), dp.size());
        ds.host_to_device(q4.scales.data(), ds.size());
        kernel_linear_q4_w4a8_f16_f32(
            static_cast<const std::uint16_t*>(dx.data()),
            static_cast<const std::uint32_t*>(dp.data()),
            static_cast<const std::uint16_t*>(ds.data()),
            static_cast<float*>(dy.data()),
            s.m, s.k, s.n);
        device_synchronize();
        dy.device_to_host(y_gpu.data(), dy.size());
        float err = 0.0f, max_ref = 0.0f;
        for (std::size_t i = 0; i < y_ref.size(); ++i) {
            err = std::max(err, std::fabs(y_ref[i] - y_gpu[i]));
            max_ref = std::max(max_ref, std::fabs(y_ref[i]));
        }
        std::cout << "W4A8 s4xs8 (" << s.m << "x" << s.n << "x" << s.k << ") max_err=" << err
                  << " (max_ref=" << max_ref << ", rel=" << (err / (max_ref + 1e-6f)) << ")\n";
        BM_CHECK(err < 5e-2f + 0.02f * max_ref);
    }

    const Shape bench_shapes[] = {
        {512, 4096, 4096},
        {512, 4096, 14336},
        {512, 28672, 4096},
    };
    constexpr int WARMUP = 5;
    constexpr int ITERS = 20;
    for (const auto& s : bench_shapes) {
        std::vector<float> w(s.n * s.k);
        std::vector<std::uint16_t> x_h(s.m * s.k);
        for (auto& v : w) v = dist(rng);
        for (auto& v : x_h) v = f32_to_fp16_bits(dist(rng));
        auto q4 = quantize_matrix_bmg_q4(w.data(), s.n, s.k);

        Buffer dx(x_h.size() * 2), dp(q4.packed.size() * 4), ds(q4.scales.size() * 2), dy(s.m * s.n * 4);
        dx.host_to_device(x_h.data(), dx.size());
        dp.host_to_device(q4.packed.data(), dp.size());
        ds.host_to_device(q4.scales.data(), ds.size());

        auto run_once = [&] {
            kernel_linear_q4_w4a8_f16_f32(
                static_cast<const std::uint16_t*>(dx.data()),
                static_cast<const std::uint32_t*>(dp.data()),
                static_cast<const std::uint16_t*>(ds.data()),
                static_cast<float*>(dy.data()),
                s.m, s.k, s.n);
        };
        for (int i = 0; i < WARMUP; ++i) run_once();
        device_synchronize();
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < ITERS; ++i) run_once();
        device_synchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;
        double tops = (2.0 * static_cast<double>(s.m) * static_cast<double>(s.n) * static_cast<double>(s.k)) /
                      (ms * 1e-3) / 1e12;
        std::cout << "BENCH W4A8 (" << s.m << "x" << s.n << "x" << s.k << "): "
                  << std::fixed << std::setprecision(3) << ms << " ms/iter, "
                  << std::setprecision(2) << tops << " TOPS\n";

        // Also time quantization alone
        const std::size_t tm = (s.m + 7) / 8, ng = s.k / 32;
        Buffer txbuf(tm * ng * 64 * 4), xsop(tm * ng * 8 * 4);
        for (int i = 0; i < WARMUP; ++i)
            kernel_quantize_rows_q8_tile_f16(static_cast<const std::uint16_t*>(dx.data()),
                                             static_cast<std::int32_t*>(txbuf.data()),
                                             static_cast<float*>(xsop.data()), s.m, s.k);
        device_synchronize();
        auto q0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < ITERS; ++i)
            kernel_quantize_rows_q8_tile_f16(static_cast<const std::uint16_t*>(dx.data()),
                                             static_cast<std::int32_t*>(txbuf.data()),
                                             static_cast<float*>(xsop.data()), s.m, s.k);
        device_synchronize();
        auto q1 = std::chrono::high_resolution_clock::now();
        std::cout << "  quant-only: " << std::fixed << std::setprecision(3)
                  << std::chrono::duration<double, std::milli>(q1 - q0).count() / ITERS << " ms/iter\n";
    }
}

} // namespace

int main() {
    std::cout << std::unitbuf;
    try {
        std::mt19937 rng(2026);
        test_int8_xmx(rng);
        test_quant_formats_and_linear(rng);
        bench_decode_gemv(rng);
        test_and_bench_w4a16_prefill(rng);
        test_and_bench_w4a8_prefill(rng);
        std::cout << "\nAll M4 quantized SYCL/XMX tests passed!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 1;
    }
}
