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

// Native-quant GGUF MoE expert GEMV on device (no weight transcode):
// Raw GGUF blocks of gate/up/down expert slices live directly in VRAM.
// `exps` packs, per selected expert e (0..n_exp-1):
//   ptr_gate_lo, ptr_gate_hi, ptr_up_lo, ptr_up_hi, ptr_down_lo, ptr_down_hi (device byte offsets),
//   expert index (u32), weight (f32 bits as u32).
// Supports gate/up types Q4_K(12)/Q5_K(13)/IQ4_XS(23), down types Q4_K(12)/Q5_K(13)/Q6_K(14).
// x_f16[embd] fp16 activation, y_f32[embd] fp32 output.
void kernel_moe_native_f16(const std::uint16_t* x_f16,
                           const std::uint8_t* slot_base,
                           const std::uint32_t* exp_desc, // [n_exp * 8] u32
                           float* y_f32,
                           std::size_t n_exp, std::size_t embd, std::size_t ffn,
                           std::uint32_t gate_type, std::uint32_t down_type);

// Gated DeltaNet recurrent state update (fused single-pass, in-place on device fp32 state).
// state: [n_v, S, S] row-major (row j = state[j][0..S-1]), q/k: [n_k, S], v/gate/beta: [n_v],
// out: [n_v, S]. Each work-item handles one (head h, row j): reads row j once, decays by
// exp(gate[h]), computes dot(state_row, k), applies delta update, computes dot(state_row, q).
// `out` is written with either 0 (not computed) or the per-row output value p[j]; a second tiny
// kernel (or the same kernel with reduction) produces attn_out[h][i] = sum_j p[j]*...
// Simpler contract: compute the full updated row and write p[j] = out_proj[j] (dot with q).
// If reset_state is true, zero the state rows rather than reusing them.
void kernel_gdn_state_update_f32(float* state, const float* q, const float* k, const float* v,
                                 const float* gate, const float* beta, float* out_rows,
                                 std::size_t n_v, std::size_t n_k, std::size_t S,
                                 bool reset_state);

// Per-head RMSNorm + sigmoid(z) gate + multiply by norm[S], writing fp16 output.
// oh: [n_v, S] fp32 (from kernel_gdn_state_update_f32), z: [n_v, S], norm: [S],
// out_f16: [n_v, S] uint16 fp16.
void kernel_gdn_norm_gate_f16(const float* oh, const float* z, const float* norm,
                              std::uint16_t* out_f16, std::size_t n_v, std::size_t S,
                              float eps);

// Tiny helper kernels for fused HC mix on device.
// lo_inject[n_total] = down_out[n_total] / hc; lo_f16[hc_lr] = fp16(silu(lo_inject[0..hc_lr-1]));
// inject[hc] = 2*sigmoid(lo_inject[hc_lr + s]) (if has_inject).
void kernel_hc_down_post_f32(const float* down_out, std::uint16_t* lo_f16, float* inject,
                             int hc, int hc_lr, bool has_inject);
// Final HC mix producing both fp32 (optional, may be null) and fp16 copies of `mixed`.
void kernel_hc_mix_final_f32(const float* xn, const float* gate, float* mixed, int hc, int embd);
void kernel_hc_mix_final_f32_f16(const float* xn, const float* gate, float* mixed,
                                 std::uint16_t* mixed_f16, int hc, int embd);
// Broadcast emb[embd] into all hc streams of res_hc[hc * embd].
void kernel_hc_broadcast_f32(const float* emb, float* res_hc, int hc, int embd);
// In-place residual combine: res_hc[s, i] += block_out[i] * inject[s].
void kernel_hc_combine_f32(float* res_hc, const float* block_out, const float* inject,
                           int hc, int embd);

// QSA gated attention over device-resident K/V cache (fp32 rows appended in-place):
// kcache/vcache layout: [total_tok, n_kv * hd] fp32. For token `pos` (0-based, total = pos+1):
//   q_norm: [n_heads * hd], k_new/v_new: [n_kv * hd] appended at row pos,
//   gate_q: [n_heads * hd], keep_mask: [pos+1] u8 (may be null => keep all),
//   out_gated: [n_heads * hd] (optional, may be null),
//   out_gated_f16: [n_heads * hd] fp16 (optional, may be null).
void kernel_qsa_attention_step_f32(float* kcache, float* vcache, std::size_t max_tok,
                                   const float* q_norm, const float* k_new, const float* v_new,
                                   const float* gate_q, const std::uint8_t* keep_mask,
                                   float* out_gated, std::size_t pos,
                                   std::size_t n_heads, std::size_t n_kv, std::size_t hd,
                                   std::uint16_t* out_gated_f16 = nullptr);

// Hyper-connections mix on device:
//   xn[s,i] = res[s,i] * w_norm[s,i] / sqrt(mean(res[s]^2) + eps)  (per stream s)
//   lo_inject = (xn @ w_down^T) / hc      (w_down layout: [n_total, hc*embd] row-major)
//   inject[s] = 2*sigmoid(lo_inject[hc_lr + s])  (if has_inject)
//   gate = silu(lo_inject[0:hc_lr]) @ w_up^T   (w_up layout: [hc*embd, hc_lr])
//   mixed[i] = (sum_s xn[s,i] * sigmoid(gate[s,i])) / hc
// Uses BMG-Q4 packed weights (w_norm/w_down/w_up are fp32 on host, uploaded on the fly).
void kernel_hc_mix_f32(const float* res_hc, const float* w_norm, const float* w_down,
                       const float* w_up, float* mixed, float* inject,
                       int hc, int embd, int hc_lr, bool has_inject, float eps);

// Hyper-connections helper kernels (device-side pieces of the fused HC mix):
// xn_f16[hc*embd] = fp16(res_hc[s,i] * w_norm[s,i] / sqrt(mean(res_hc[s]^2) + eps));
// xn_f32[hc*embd] = f32 of the same value (for the final mix).
void kernel_hc_xn_f32_f16(const float* res_hc, const float* w_norm,
                          float* xn_f32, std::uint16_t* xn_f16,
                          int hc, int embd, float eps);

// Gated DeltaNet full prep step on device (conv1d + silu + beta/gate + L2 norms + hist update):
//   qkvz: [qkvz_rows] (qkv_dim + z_dim), ba: [2*n_v] (beta then alpha),
//   conv_w: [conv_channels, d_conv], hist: [d_conv-1, conv_channels] updated in place,
//   dt: [n_v], a: [n_v] (gate = softplus(ba[n_v+h]+dt[h]) * a[h]),
//   qn: [n_k, S] output, kn: [n_k, S] output, v_conv: [n_v, S] output,
//   beta: [n_v] output, gate: [n_v] output.
void kernel_gdn_prep_f32(const float* qkvz, const float* ba, const float* conv_w,
                         float* hist, const float* dt, const float* a,
                         float* qn, float* kn, float* v_conv, float* beta, float* gate,
                         int qkv_dim, int z_dim, int conv_channels, int n_k, int n_v,
                         int S, int d_conv, float eps, bool reset_hist = false);

// BMG-Q4 MoE expert FFN on device (fast packed INT4 group-32 layout):
// `desc` has 16 u32 per selected expert:
//   [0..1] gate_packed byte off (u64 lo,hi), [2..3] gate_scales byte off,
//   [4..5] up_packed off, [6..7] up_scales off,
//   [8..9] down_packed off, [10..11] down_scales off,
//   [12] expert idx, [13] weight (f32 bits), [14..15] pad.
// Gate/up: [ffn rows x embd cols] BMG-Q4; down: [embd rows x ffn cols] BMG-Q4.
// x_f16[embd] fp16 activation; y_f32[embd] fp32 output (weighted sum of expert FFNs).
void kernel_moe_bmg_q4_f16(const std::uint16_t* x_f16,
                           const std::uint8_t* slot_base,
                           const std::uint32_t* desc,
                           float* y_f32,
                           std::size_t n_exp, std::size_t embd, std::size_t ffn);

// Shared-expert post-processing on device: given gate_f32[n_ff] and up_f32[n_ff] (from
// BMG-Q4), computes act_f16 = fp16(silu(gate) * up) for the down projection.
void kernel_moe_shexp_swiglu_f16(const float* gate, const float* up,
                                 std::uint16_t* act_f16, std::size_t n_ff);

// Weighted combine: out[i] += share * shexp_down[i] + share_routed_scale.
// Simply: out[i] = share * down[i], where down[i] is the shared expert's down output.
void kernel_moe_shexp_combine_f32(const float* down, float share, float* out, std::size_t embd);

// Add a second vector scaled by 1.0: out[i] += a[i].
void kernel_add_inplace_f32(float* out, const float* a, std::size_t n);

// out[i] = routed[i] + share * shexp_down[i].
void kernel_moe_combine_f32(const float* routed, const float* shexp_down, float share,
                            float* out, std::size_t embd);

// Like kernel_moe_combine_f32 but computes share = sigmoid(dot(x, gate_vec)) on device.
void kernel_moe_combine_share_f32(const float* routed, const float* shexp_down,
                                  const float* x, const float* gate_vec,
                                  float* out, std::size_t embd);

} // namespace battlemage
