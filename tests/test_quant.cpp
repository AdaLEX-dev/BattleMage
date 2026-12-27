#include "quant.h"
#include "gguf_reader.h"
#include <cassert>
#include <iostream>
#include <cmath>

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
    std::cout << "Quantization test passed.\n";
    return 0;
}
