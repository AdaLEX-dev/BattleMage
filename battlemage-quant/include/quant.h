#pragma once

#include <battlemage/tensor.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "gguf_reader.h"

namespace battlemage {

// ----- Quantization/dequantization utilities (CPU reference; GPU kernels in battlemage-kernels) -----

template <typename T>
void quantize_f32_to_int4(const float* src, T* dst, std::size_t n);

void dequantize_int4_to_f32(const std::uint8_t* src, float* dst, std::size_t n);

std::vector<std::uint8_t> quantize_block_int4(const float* block, std::size_t n);

// ----- FP16 conversion helpers -----

// Read a little-endian fp16 from bytes
float fp16_to_f32(const std::uint8_t* ptr);
float fp16_bits_to_f32(std::uint16_t bits);
std::uint16_t f32_to_fp16_bits(float v);
float bf16_bits_to_f32(std::uint16_t bits);

// ----- GGUF quantized type dequantization -----

// Legacy helpers (kept for existing unit test compatibility)
void dequantize_q4_0(const std::uint8_t* block_data, float* out);
void dequantize_q4_1(const std::uint8_t* block_data, float* out);
void dequantize_q8_0(const std::uint8_t* block_data, float* out);
void dequantize_q8_1(const std::uint8_t* block_data, float* out);

// Official GGUF v3 block dequantizers (matches ggml-common.h layout exactly)
void dequantize_gguf_q4_0(const std::uint8_t* block_data, float* out);
void dequantize_gguf_q4_1(const std::uint8_t* block_data, float* out);
void dequantize_gguf_q8_0(const std::uint8_t* block_data, float* out);
void dequantize_gguf_q4_k(const std::uint8_t* block_data, float* out);
void dequantize_gguf_q5_k(const std::uint8_t* block_data, float* out);
void dequantize_gguf_q6_k(const std::uint8_t* block_data, float* out);
void dequantize_gguf_iq4_nl(const std::uint8_t* block_data, float* out);
void dequantize_gguf_iq4_xs(const std::uint8_t* block_data, float* out);
void dequantize_gguf_mxfp4(const std::uint8_t* block_data, float* out);

// Generic dequantizer: takes a TensorInfo (from GGUF) and raw bytes, produces F32 tensor
bool dequantize_tensor(const TensorInfo& info, const std::uint8_t* raw, Tensor& out);

// Convenience: load + dequantize a tensor from GGUF reader
bool load_and_dequantize_tensor(const GGUFReader& reader, std::size_t tensor_idx, Tensor& out);

// ----- Battlemage-native GPU-aligned SOA quantization formats (M4) -----

inline constexpr std::size_t BMG_QUANT_GROUP = 32;

// OCP FP8 E4M3FN (1 sign, 4 exponent bias=7, 3 mantissa; max normal 448.0f, no Inf)
std::uint8_t f32_to_fp8_e4m3(float v);
float fp8_e4m3_to_f32(std::uint8_t b);

struct QuantizedFP8 {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<std::uint8_t> data;   // [rows * cols] FP8 E4M3FN
    std::vector<float> row_scales;    // [rows] FP32 scale per row
};

QuantizedFP8 quantize_matrix_fp8_e4m3(const float* w, std::size_t rows, std::size_t cols);
void dequantize_matrix_fp8_e4m3(const QuantizedFP8& q, float* out);

// BMG-Q4: Group-32 symmetric INT4 in SOA layout (16-byte aligned: 4 uint32_t words per group)
// Each weight is quantized to q in [0..15] with zero-point 8: w ~= (q - 8) * scale.
struct QuantizedQ4 {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<std::uint32_t> packed; // [rows * (cols/32) * 4]
    std::vector<std::uint16_t> scales; // [rows * (cols/32)] FP16 scales
};

QuantizedQ4 quantize_matrix_bmg_q4(const float* w, std::size_t rows, std::size_t cols);
// Bit-exact direct transcoder: GGUF Q4_0 (18B/block) -> BMG-Q4 (16B uint4 + FP16 scale)
// Zero float dequant/requant overhead.
QuantizedQ4 transcode_gguf_q4_0_to_bmg_q4(const std::uint8_t* raw, std::size_t rows, std::size_t cols);
// Fused single-pass GGUF -> BMG-Q4 transcoder for Q4_K / Q5_K / Q6_K / IQ4_XS / Q4_0 / Q8_0 / F16 / BF16 / F32.
// No intermediate F32 buffer, no internal threading (caller parallelizes over rows).
// `raw` holds `rows` contiguous rows of `cols` elements in GGUF block layout.
void transcode_gguf_to_bmg_q4(GGMLType type, const std::uint8_t* raw, std::size_t rows, std::size_t cols,
                              std::uint32_t* packed_out, std::uint16_t* scales_out);
// Fused GEMV directly from GGUF-quantized weights: y[rows] = W[rows, cols] * x[cols]
// Reads raw GGUF blocks (Q4_0/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL/F16/BF16/F32) without materializing F32.
void gemv_gguf_quant(GGMLType type, const std::uint8_t* raw, std::size_t rows, std::size_t cols,
                     const float* x, float* y, int n_threads = 1);

// Pre-quantized Q8_K activation vector (K-quant blocks of 256: int8 values + float scale +
// per-32-element int8 sums) for reusing one quantized activation across many K-quant rows.
struct Q8KVec {
    std::vector<std::int8_t> q;
    std::vector<float> d;
    std::vector<std::int32_t> bsum;
};
// Quantize x[cols] (cols % 256 == 0) into Q8_K blocks.
void quantize_q8k_vec(const float* x, std::size_t cols, Q8KVec& out);
// Single row dot product against a pre-quantized Q8_K activation (Q4_K/Q5_K/Q6_K/IQ4_XS).
float dot_gguf_q8k_row(GGMLType type, const std::uint8_t* row_raw, std::size_t cols, const Q8KVec& qx);

void dequantize_matrix_bmg_q4(const QuantizedQ4& q, float* out);

// BMG-Q3: Group-32 symmetric INT3 in SOA layout (3 uint32_t words = 12 bytes per group)
// Each weight is quantized to q in [1..7] with zero-point 4: w ~= (q - 4) * scale (range [-3..+3]).
// Packing:
//   w0: bits [0..29] = elem 0..9 (3b each), bits [30..31] = low 2b of elem 30
//   w1: bits [0..29] = elem 10..19 (3b each), bit 30 = high 1b of elem 30, bit 31 = low 1b of elem 31
//   w2: bits [0..29] = elem 20..29 (3b each), bits [30..31] = high 2b of elem 31
struct QuantizedQ3 {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<std::uint32_t> packed; // [rows * (cols/32) * 3]
    std::vector<std::uint16_t> scales; // [rows * (cols/32)] FP16 scales
};

QuantizedQ3 quantize_matrix_bmg_q3(const float* w, std::size_t rows, std::size_t cols);
// Fused single-pass GGUF -> BMG-Q3 transcoder with 4-point MSE scale grid search per group-32.
// No intermediate F32 buffer, no internal threading (caller parallelizes over rows).
void transcode_gguf_to_bmg_q3(GGMLType type, const std::uint8_t* raw, std::size_t rows, std::size_t cols,
                              std::uint32_t* packed_out, std::uint16_t* scales_out);
void dequantize_matrix_bmg_q3(const QuantizedQ3& q, float* out);

// BMG-Q2: Group-32 symmetric INT2 in SOA layout (2 uint32_t words = 8 bytes per group)
// Values q in [0..3], half-integer centered: w ~= (q - 1.5f) * scale.
// Packing:
//   w0: bits [0..31] = elems 0..15 (2b each, elem i at bit 2*i)
//   w1: bits [0..31] = elems 16..31 (2b each, elem 16+i at bit 2*i)
struct QuantizedQ2 {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<std::uint32_t> packed; // [rows * (cols/32) * 2]
    std::vector<std::uint16_t> scales; // [rows * (cols/32)] FP16 scales
};

QuantizedQ2 quantize_matrix_bmg_q2(const float* w, std::size_t rows, std::size_t cols);
// Fused single-pass GGUF -> BMG-Q2 transcoder with 5-point MSE scale grid search per group-32.
void transcode_gguf_to_bmg_q2(GGMLType type, const std::uint8_t* raw, std::size_t rows, std::size_t cols,
                              std::uint32_t* packed_out, std::uint16_t* scales_out);
void dequantize_matrix_bmg_q2(const QuantizedQ2& q, float* out);

} // namespace battlemage
