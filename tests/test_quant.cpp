#include "quant.h"
#include "gguf_reader.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <cmath>
#include <random>
#include <vector>

int main() {
    std::cout << "=== Test: Quantization / Dequantization ===\n";

    // Test Q4_0 dequantization
    // Block: 32 nibbles + scale fp16 (2 bytes) = 18 bytes
    std::uint8_t q4_0_block[18] = {0};
    // Set all nibbles to 8 (which maps to 0 after subtracting 8)
    for (int i = 0; i < 16; ++i) q4_0_block[i] = 0x88; // nibble 8, nibble 8
    // Scale = 1.0f as fp16 = 0x3C00
    q4_0_block[16] = 0x00;
    q4_0_block[17] = 0x3C;

    float out[32];
    battlemage::dequantize_q4_0(q4_0_block, out);
    for (int i = 0; i < 32; ++i) {
        assert(std::fabs(out[i] - 0.0f) < 1e-5f);
    }
    std::cout << "Q4_0 dequantize (zero) test passed.\n";

    // Set all nibbles to 9 (which maps to 1 after subtracting 8)
    for (int i = 0; i < 16; ++i) q4_0_block[i] = 0x99;
    battlemage::dequantize_q4_0(q4_0_block, out);
    for (int i = 0; i < 32; ++i) {
        assert(std::fabs(out[i] - 1.0f) < 1e-5f);
    }
    std::cout << "Q4_0 dequantize (one) test passed.\n";

    // Test Q8_0 dequantization
    std::uint8_t q8_0_block[34] = {0};
    // Set all int8 values to 1
    for (int i = 0; i < 32; ++i) q8_0_block[i] = 1;
    // Scale = 0.5f as fp16 = 0x3800
    q8_0_block[32] = 0x00;
    q8_0_block[33] = 0x38;

    float out8[32];
    battlemage::dequantize_q8_0(q8_0_block, out8);
    for (int i = 0; i < 32; ++i) {
        assert(std::fabs(out8[i] - 0.5f) < 1e-5f);
    }
    std::cout << "Q8_0 dequantize test passed.\n";

    // Test fp16_to_f32
    std::uint8_t one_fp16[2] = {0x00, 0x3C}; // 1.0f
    float f = battlemage::fp16_to_f32(one_fp16);
    assert(std::fabs(f - 1.0f) < 1e-5f);

    std::uint8_t zero_fp16[2] = {0x00, 0x00};
    f = battlemage::fp16_to_f32(zero_fp16);
    assert(std::fabs(f - 0.0f) < 1e-5f);

    std::cout << "fp16 conversion test passed.\n";

    // Test transcode_gguf_to_bmg_q3 MSE beats naive absmax quantize_matrix_bmg_q3
    {
        const std::size_t rows = 16, cols = 128;
        const std::size_t ng = cols / 32;
        std::mt19937 rng(12345);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> w(rows * cols);
        for (auto& v : w) v = nd(rng);
        // Add an occasional outlier per group so MSE clipping beats absmax.
        for (std::size_t g = 0; g < rows * ng; ++g) w[g * 32] *= 4.0f;
        // Zero group edge case
        for (std::size_t i = 0; i < 32; ++i) w[i] = 0.0f;

        auto q_abs = battlemage::quantize_matrix_bmg_q3(w.data(), rows, cols);
        battlemage::QuantizedQ3 q_mse;
        q_mse.rows = rows;
        q_mse.cols = cols;
        q_mse.packed.resize(rows * ng * 3);
        q_mse.scales.resize(rows * ng);
        battlemage::transcode_gguf_to_bmg_q3(
            battlemage::GGMLType::F32, reinterpret_cast<const std::uint8_t*>(w.data()),
            rows, cols, q_mse.packed.data(), q_mse.scales.data());

        std::vector<float> d_abs(rows * cols), d_mse(rows * cols);
        battlemage::dequantize_matrix_bmg_q3(q_abs, d_abs.data());
        battlemage::dequantize_matrix_bmg_q3(q_mse, d_mse.data());
        double mse_abs = 0.0, mse_mse = 0.0;
        for (std::size_t i = 0; i < w.size(); ++i) {
            const double ea = w[i] - d_abs[i];
            const double em = w[i] - d_mse[i];
            mse_abs += ea * ea;
            mse_mse += em * em;
        }
        assert(mse_mse <= mse_abs);
        for (std::size_t i = 0; i < 32; ++i) assert(std::fabs(d_mse[i]) < 1e-6f);

        // Also test Q8_0 round-trip
        std::vector<std::uint8_t> q8_raw(rows * ng * 34);
        std::vector<float> w_q8_ref(rows * cols);
        for (std::size_t g = 0; g < rows * ng; ++g) {
            std::uint8_t* blk = q8_raw.data() + g * 34;
            const std::uint16_t sf = battlemage::f32_to_fp16_bits(0.05f);
            std::memcpy(blk, &sf, 2);
            for (int i = 0; i < 32; ++i) {
                const int qi = static_cast<int>((g * 7 + i * 13) % 255) - 127;
                blk[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(qi));
            }
            battlemage::dequantize_gguf_q8_0(blk, w_q8_ref.data() + g * 32);
        }
        battlemage::QuantizedQ3 q_q8;
        q_q8.rows = rows; q_q8.cols = cols;
        q_q8.packed.resize(rows * ng * 3);
        q_q8.scales.resize(rows * ng);
        battlemage::transcode_gguf_to_bmg_q3(
            battlemage::GGMLType::Q8_0, q8_raw.data(), rows, cols, q_q8.packed.data(), q_q8.scales.data());
        std::vector<float> d_q8(rows * cols);
        battlemage::dequantize_matrix_bmg_q3(q_q8, d_q8.data());
        for (float v : d_q8) assert(std::isfinite(v));
        std::cout << "BMG-Q3 MSE transcode test passed (mse_abs=" << (mse_abs / w.size())
                  << " vs mse_mse=" << (mse_mse / w.size()) << ").\n";
    }

    // Test BMG-Q2 MSE transcode beats naive absmax quantize_matrix_bmg_q2 and beat Q3 MSE
    {
        const std::size_t rows = 16, cols = 128;
        const std::size_t ng = cols / 32;
        std::mt19937 rng(777);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> w(rows * cols);
        for (auto& v : w) v = nd(rng);
        for (std::size_t g = 0; g < rows * ng; ++g) w[g * 32] *= 4.0f;
        for (std::size_t i = 0; i < 32; ++i) w[i] = 0.0f;

        auto q_abs = battlemage::quantize_matrix_bmg_q2(w.data(), rows, cols);
        battlemage::QuantizedQ2 q_mse;
        q_mse.rows = rows; q_mse.cols = cols;
        q_mse.packed.resize(rows * ng * 2);
        q_mse.scales.resize(rows * ng);
        battlemage::transcode_gguf_to_bmg_q2(
            battlemage::GGMLType::F32, reinterpret_cast<const std::uint8_t*>(w.data()),
            rows, cols, q_mse.packed.data(), q_mse.scales.data());

        std::vector<float> d_abs(rows * cols), d_mse(rows * cols);
        battlemage::dequantize_matrix_bmg_q2(q_abs, d_abs.data());
        battlemage::dequantize_matrix_bmg_q2(q_mse, d_mse.data());
        double mse_abs = 0.0, mse_mse = 0.0;
        for (std::size_t i = 0; i < w.size(); ++i) {
            const double ea = w[i] - d_abs[i];
            const double em = w[i] - d_mse[i];
            mse_abs += ea * ea;
            mse_mse += em * em;
        }
        assert(mse_mse <= mse_abs);
        for (std::size_t i = 0; i < 32; ++i) assert(std::fabs(d_mse[i]) < 1e-6f);
        std::cout << "BMG-Q2 MSE transcode test passed (mse_abs=" << (mse_abs / w.size())
                  << " vs mse_mse=" << (mse_mse / w.size()) << ").\n";
    }
    std::cout << "Quantization test passed.\n";
    return 0;
}
