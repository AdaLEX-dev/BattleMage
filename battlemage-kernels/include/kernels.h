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
                     float rope_theta = 10000.0f,
                     const float* rope_freqs = nullptr,
                     bool neox = false);

// Fused SwiGLU: out[i] = silu(gate[i]) * up[i]
void kernel_swiglu_f32(const float* gate, const float* up, float* out, std::size_t n);

// Residual add: y[i] += x[i]
void kernel_add_f32(float* y, const float* x, std::size_t n);

// Token embedding lookup: out[t, d] = table[tokens[t], d]
void kernel_embedding_f32(const std::int32_t* tokens, const float* table, float* out,
                          std::size_t seq_len, std::size_t embd_dim, std::size_t vocab_size);

// FP16 table embedding lookup: out[t, d] = float(table_f16[tokens[t], d])
void kernel_embedding_f16_to_f32(const std::int32_t* tokens, const std::uint16_t* table_f16,
                                 float* out, std::size_t seq_len, std::size_t embd_dim,
                                 std::size_t vocab_size);

// Quantized table embedding lookups (for tied token_embd / lm_head deduplication)
void kernel_embedding_q4_to_f32(const std::int32_t* tokens, const std::uint32_t* packed,
                                const std::uint16_t* scales, float* out,
                                std::size_t seq_len, std::size_t embd_dim, std::size_t vocab_size);
void kernel_embedding_q3_to_f32(const std::int32_t* tokens, const std::uint32_t* packed,
                                const std::uint16_t* scales, float* out,
                                std::size_t seq_len, std::size_t embd_dim, std::size_t vocab_size);
void kernel_embedding_fp8_to_f32(const std::int32_t* tokens, const std::uint8_t* weights_fp8,
                                 const float* row_scales, float* out,
                                 std::size_t seq_len, std::size_t embd_dim, std::size_t vocab_size);

// Gather selected rows: dst[i, d] = src[row_indices[i], d]
void kernel_gather_rows_f32(const float* src, const std::int32_t* row_indices, float* dst,
                            std::size_t num_out_rows, std::size_t dim);

// Fused v0.2 elementwise / norm / QKV / argmax kernels
void kernel_rms_norm_to_f16(const float* x, std::uint16_t* y_f16, const float* weight,
                            std::size_t rows, std::size_t dim, float eps);
void kernel_add_rms_norm_to_f16(float* hidden, const float* delta, std::uint16_t* y_f16,
                                const float* weight, std::size_t rows, std::size_t dim, float eps);
void kernel_swiglu_split_to_f16(const float* gate_up, std::uint16_t* out_f16,
                                std::size_t rows, std::size_t ffn_dim);
void kernel_split_qkv_f32(const float* qkv, float* q_out, float* k_out, float* v_out,
                          std::size_t num_rows, std::size_t embd_dim, std::size_t kv_dim);
void kernel_argmax_f32(const float* logits, std::int32_t* out_ids,
                       std::size_t batch_size, std::size_t vocab_size);

// Causal GQA Scaled Dot-Product Attention (online softmax, O(1) extra memory):
// Q: [seq_len, n_heads * head_dim], K/V: [seq_len, n_kv_heads * head_dim], Out: [seq_len, n_heads * head_dim]
void kernel_attention_gqa_f32(const float* q, const float* k, const float* v, float* out,
                              std::size_t seq_len, std::size_t n_heads, std::size_t n_kv_heads,
                              std::size_t head_dim);

// ----- M4 Quantization & INT8 XMX DPAS kernels -----

// Hardware Xe2-HPG INT8 XMX DPAS GEMM: C[M, N] = A[M, K] * B[K, N] (int8 -> int32)
void kernel_matmul_xmx_i8_i32(const std::int8_t* a, const std::int8_t* b, std::int32_t* c,
                              std::size_t m, std::size_t n, std::size_t k);

// BMG-Q4 (group-32 SOA INT4, 4 uint32_t words + 1 FP16 scale per group)
void kernel_dequant_q4_to_f16(const std::uint32_t* packed, const std::uint16_t* scales,
                              std::uint16_t* out_f16, std::size_t rows, std::size_t cols);
void kernel_linear_q4_f16_f32(const std::uint16_t* x, const std::uint32_t* w_packed,
                              const std::uint16_t* w_scales, const float* bias, float* y,
                              std::size_t m, std::size_t in_features, std::size_t out_features);

// W4A8 s4 x s8 XMX prefill: dynamic per-32-group INT8 quantization of row-major FP16 activations
// into tile-VNNI layout [ceil(M/8)][K/32][64 int32] + scales [ceil(M/8)][K/32][8] fp32.
// Pads rows up to ceil(M/8)*8 with zeros. K must be a multiple of 32.
void kernel_quantize_rows_q8_tile_f16(const std::uint16_t* x_f16, std::int32_t* out_tile,
                                      float* out_scales, std::size_t M, std::size_t K);

// W4A8 s4 x s8 XMX GEMM directly from BMG-Q4 weights [N][K/32][4] uint32 + fp16 scales [N][K/32]
// and FP16 activations (Fused on-the-fly quantization + ESIMD DPAS s4 x s8).
// Requires K % 32 == 0 and N % 32 == 0.
void kernel_linear_q4_w4a8_f16_f32(const std::uint16_t* x_f16, const std::uint32_t* w_packed,
                                   const std::uint16_t* w_scales, float* y,
                                   std::size_t M, std::size_t K, std::size_t N);

// W4A8 s4 x s8 GEMM for concatenated [gate; up] weights followed by fused SwiGLU to FP16.
void kernel_linear_q4_w4a8_gate_up_swiglu_f16(const std::uint16_t* x_f16,
                                              const std::uint32_t* w_packed,
                                              const std::uint16_t* w_scales,
                                              std::uint16_t* out_f16,
                                              std::size_t M, std::size_t K, std::size_t ffn_dim);

// Fused BMG-Q4 Gate+Up+SwiGLU -> FP16 (w_gate_up has [gate(ffn_dim); up(ffn_dim)] rows)
// m == 1 uses 4-in-1 decode kernel; m > 1 uses paired-tile XMX prefill with fused SwiGLU.
void kernel_linear_q4_gate_up_swiglu_f16(const std::uint16_t* x,
                                         const std::uint32_t* w_packed,
                                         const std::uint16_t* w_scales,
                                         std::uint16_t* out_f16,
                                         std::size_t m,
                                         std::size_t in_features,
                                         std::size_t ffn_dim);

// BMG-Q3 (group-32 SOA INT3, 3 uint32_t words + 1 FP16 scale per group)
void kernel_dequant_q3_to_f16(const std::uint32_t* packed, const std::uint16_t* scales,
                              std::uint16_t* out_f16, std::size_t rows, std::size_t cols);
void kernel_linear_q3_f16_f32(const std::uint16_t* x, const std::uint32_t* w_packed,
                              const std::uint16_t* w_scales, const float* bias, float* y,
                              std::size_t m, std::size_t in_features, std::size_t out_features);

// BMG-FP8 (OCP E4M3FN + per-row FP32 scale)
void kernel_dequant_fp8_to_f16(const std::uint8_t* weights_fp8, const float* row_scales,
                               std::uint16_t* out_f16, std::size_t rows, std::size_t cols);
void kernel_linear_fp8_f16_f32(const std::uint16_t* x, const std::uint8_t* w_fp8,
                               const float* w_row_scales, const float* bias, float* y,
                               std::size_t m, std::size_t in_features, std::size_t out_features);

// ----- M5 Paged KV Cache & Continuous Batching kernels -----

// Batched strided RoPE with per-row absolute positions[num_rows]
void kernel_rope_batched_f32(float* q, float* k, const std::int32_t* positions,
                             std::size_t num_rows, std::size_t n_heads,
                             std::size_t n_kv_heads, std::size_t head_dim,
                             float rope_theta = 10000.0f,
                             const float* rope_freqs = nullptr,
                             bool neox = false);

// Append K/V rows into paged FP16 KV pool:
// Pool layout: [num_pages, n_layers, 2 (K=0, V=1), page_tokens, n_kv_heads, head_dim]
void kernel_kv_cache_write_f16(const float* k_in, const float* v_in,
                               std::uint16_t* kv_pool_f16,
                               const std::int32_t* slot_pages,
                               const std::int32_t* slot_offsets,
                               std::size_t num_rows, std::size_t layer,
                               std::size_t n_layers, std::size_t page_tokens,
                               std::size_t n_kv_heads, std::size_t head_dim);

// Fused RoPE on packed QKV + direct FP16 KV cache write (writes contiguous q_out and optional q_out_f16)
void kernel_rope_qkv_and_kv_write_f16(const float* qkv, float* q_out,
                                      std::uint16_t* kv_pool_f16,
                                      const std::int32_t* positions,
                                      const std::int32_t* slot_pages,
                                      const std::int32_t* slot_offsets,
                                      std::size_t num_rows, std::size_t layer,
                                      std::size_t n_layers, std::size_t page_tokens,
                                      std::size_t n_heads, std::size_t n_kv_heads,
                                      std::size_t head_dim, float rope_theta = 10000.0f,
                                      std::uint16_t* q_out_f16 = nullptr,
                                      const float* rope_freqs = nullptr,
                                      bool neox = false);

// Unified Causal GQA PagedAttention (solo decode, multi-token prefill, mixed continuous batches)
void kernel_paged_attention_f32(const float* q, const std::uint16_t* kv_pool_f16,
                                const std::int32_t* row_seq_ids,
                                const std::int32_t* row_positions,
                                const std::int32_t* block_tables,
                                float* out,
                                std::size_t num_rows, std::size_t max_pages_per_seq,
                                std::size_t layer, std::size_t n_layers,
                                std::size_t page_tokens,
                                std::size_t n_heads, std::size_t n_kv_heads,
                                std::size_t head_dim);

// Same unified PagedAttention, writing directly to FP16 output (eliminates f32_to_f16 cast launch).
// When q_f16 is provided on prefill (num_rows >= 32, head_dim in {64,128}, page_tokens % 16 == 0),
// dispatches hardware Xe2-HPG FlashAttention-2 XMX joint_matrix kernel.
void kernel_paged_attention_f16_out(const float* q, const std::uint16_t* kv_pool_f16,
                                    const std::int32_t* row_seq_ids,
                                    const std::int32_t* row_positions,
                                    const std::int32_t* block_tables,
                                    std::uint16_t* out_f16,
                                    std::size_t num_rows, std::size_t max_pages_per_seq,
                                    std::size_t layer, std::size_t n_layers,
                                    std::size_t page_tokens,
                                    std::size_t n_heads, std::size_t n_kv_heads,
                                    std::size_t head_dim,
                                    const std::uint16_t* q_f16 = nullptr);

// ----- v0.7: Quantized Paged KV Cache (KV-Q8: int8 codes + fp16 scale per 64-dim group) -----
// Pool layout per page (bytes):
//   [codes:  n_layers * 2 * page_tokens * kv_dim  (int8)]
//   [scales: n_layers * 2 * page_tokens * n_kv_heads * ng * 2  (fp16)], ng = ceil(head_dim / 64)
// Fused RoPE on Q (writes q_out / optional q_out_f16) + group-quantized KV-Q8 cache write.
void kernel_rope_qkv_and_kv_write_q8(const float* qkv, float* q_out,
                                     std::uint8_t* kv_code_pool,
                                     std::uint16_t* kv_scale_pool,
                                     const std::int32_t* positions,
                                     const std::int32_t* slot_pages,
                                     const std::int32_t* slot_offsets,
                                     std::size_t num_rows, std::size_t layer,
                                     std::size_t n_layers, std::size_t page_tokens,
                                     std::size_t n_heads, std::size_t n_kv_heads,
                                     std::size_t head_dim, float rope_theta = 10000.0f,
                                     std::uint16_t* q_out_f16 = nullptr,
                                     const float* rope_freqs = nullptr,
                                     bool neox = false);

// Direct INT8-reading PagedAttention writing FP16 output.
void kernel_paged_attention_q8_f16_out(const float* q,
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
                                       std::size_t head_dim);

} // namespace battlemage
