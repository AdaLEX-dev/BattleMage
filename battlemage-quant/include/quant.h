#pragma once

#include <battlemage/tensor.h>
#include <cstdint>
#include <vector>

namespace battlemage {

// Quantization/dequantization utilities (CPU reference; GPU kernels later)

template <typename T>
void quantize_f32_to_int4(const float* src, T* dst, std::size_t n);

void dequantize_int4_to_f32(const std::uint8_t* src, float* dst, std::size_t n);

std::vector<std::uint8_t> quantize_block_int4(const float* block, std::size_t n);

} // namespace battlemage
