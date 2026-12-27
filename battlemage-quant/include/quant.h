#pragma once

#include <battlemage/tensor.h>
#include <cstdint>
#include <vector>
#include <string>
#include "gguf_reader.h"

namespace battlemage {

// ----- Quantization/dequantization utilities (CPU reference; GPU kernels later) -----

template <typename T>
void quantize_f32_to_int4(const float* src, T* dst, std::size_t n);

void dequantize_int4_to_f32(const std::uint8_t* src, float* dst, std::size_t n);

std::vector<std::uint8_t> quantize_block_int4(const float* block, std::size_t n);

// ----- GGUF quantized type dequantization -----

// Read a little-endian fp16 from bytes
float fp16_to_f32(const std::uint8_t* ptr);

// Dequantize Q4_0 block: 32 elements packed as 4-bit (16 bytes) + scale fp16 (2 bytes) = 18 bytes
void dequantize_q4_0(const std::uint8_t* block_data, float* out);

// Dequantize Q4_1 block: 32 elements + scale fp16 + min fp16 = 20 bytes
void dequantize_q4_1(const std::uint8_t* block_data, float* out);

// Dequantize Q8_0 block: 32 elements as int8 (32 bytes) + scale fp16 (2 bytes) = 34 bytes
void dequantize_q8_0(const std::uint8_t* block_data, float* out);

// Dequantize Q8_1 block: 32 elements + scale fp16 + min fp16 = 36 bytes
void dequantize_q8_1(const std::uint8_t* block_data, float* out);

// Generic dequantizer: takes a TensorInfo (from GGUF) and raw bytes, produces F32 tensor
bool dequantize_tensor(const TensorInfo& info, const std::uint8_t* raw, Tensor& out);

// Convenience: load + dequantize a tensor from GGUF reader
bool load_and_dequantize_tensor(const GGUFReader& reader, std::size_t tensor_idx, Tensor& out);

} // namespace battlemage
