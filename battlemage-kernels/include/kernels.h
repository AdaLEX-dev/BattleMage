#pragma once

#include <battlemage/device.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace battlemage {

// Legacy FP16 kernel declarations (implemented per-backend: SYCL or CPU reference)
void kernel_matmul_f16(const void* a, const void* b, void* c,
                       std::size_t m, std::size_t n, std::size_t k);

void kernel_attention_f16(const void* q, const void* k, const void* v, void* out,
                          std::size_t seq_len, std::size_t head_dim);

void kernel_rms_norm_f16(const void* input, void* output, const void* weight,
                         std::size_t n, float eps);

// Precision conversion (device pointers when BATTLEMAGE_USE_SYCL is ON)
void kernel_f32_to_f16(const float* src, std::uint16_t* dst, std::size_t n);
void kernel_f16_to_f32(const std::uint16_t* src, float* dst, std::size_t n);

// Xe2-HPG XMX GEMM: C[M, N] = A[M, K] * B[K, N]
// A, B are row-major IEEE FP16 (uint16_t bits); C is row-major FP32.
void kernel_matmul_xmx_f16_f32(const std::uint16_t* a, const std::uint16_t* b, float* c,
                               std::size_t m, std::size_t n, std::size_t k);

// Xe2-HPG XMX Linear: Y[M, out_features] = X[M, in_features] * W[out_features, in_features]^T + bias
// Uses SIMD16 subgroup-reduction GEMV when M == 1, and SLM-tiled Xe2 XMX joint_matrix when M > 1.
void kernel_linear_xmx_f16_f32(const std::uint16_t* x, const std::uint16_t* w, const float* bias,
                               float* y, std::size_t m, std::size_t in_features,
                               std::size_t out_features);

// Multi-row RMSNorm: Y[row, i] = X[row, i] * weight[i] / sqrt(mean(X[row]^2) + eps)
void kernel_rms_norm_f32(const float* x, float* y, const float* weight,
                         std::size_t rows, std::size_t dim, float eps);

// Strided RoPE in-place on Q[seq_len, n_heads * head_dim] and K[seq_len, n_kv_heads * head_dim]
void kernel_rope_f32(float* q, float* k, std::size_t seq_len,
                     std::size_t n_heads, std::size_t n_kv_heads,
                     std::size_t head_dim, std::size_t pos_offset = 0,
                     float rope_theta = 10000.0f);

// Fused SwiGLU: out[i] = silu(gate[i]) * up[i]
void kernel_swiglu_f32(const float* gate, const float* up, float* out, std::size_t n);

// Residual add: y[i] += x[i]
void kernel_add_f32(float* y, const float* x, std::size_t n);

// Token embedding lookup: out[t, d] = table[tokens[t], d]
void kernel_embedding_f32(const std::int32_t* tokens, const float* table, float* out,
                          std::size_t seq_len, std::size_t embd_dim, std::size_t vocab_size);

// Causal GQA Scaled Dot-Product Attention (online softmax, O(1) extra memory):
// Q: [seq_len, n_heads * head_dim], K/V: [seq_len, n_kv_heads * head_dim], Out: [seq_len, n_heads * head_dim]
void kernel_attention_gqa_f32(const float* q, const float* k, const float* v, float* out,
                              std::size_t seq_len, std::size_t n_heads, std::size_t n_kv_heads,
                              std::size_t head_dim);

} // namespace battlemage
