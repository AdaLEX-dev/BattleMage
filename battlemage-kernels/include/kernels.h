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
// (kernel_gdn_state_update_f32 declaration is below with optional reset_flag_dev.)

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
// Same as kernel_hc_broadcast_f32 but reads emb directly from pinned host USM (graph-replayable).
void kernel_hc_broadcast_from_host(const float* host_emb, float* res_hc, int hc, int embd);
// Convert n floats from pinned host USM directly to device fp16 (graph-replayable).
void kernel_f32_to_f16_from_host(const float* host_src, std::uint16_t* dev_dst, std::size_t n);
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
                                   std::uint16_t* out_gated_f16 = nullptr,
                                   const std::int64_t* pos_dev = nullptr);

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
                         int S, int d_conv, float eps, bool reset_hist = false,
                         const std::int32_t* reset_flag_dev = nullptr,
                         float* hist_out = nullptr);

// Gated DeltaNet recurrent state update (fused single-pass; out-of-place when state_out != nullptr).
void kernel_gdn_state_update_f32(float* state, const float* q, const float* k, const float* v,
                                 const float* gate, const float* beta, float* out_rows,
                                 std::size_t n_v, std::size_t n_k, std::size_t S,
                                 bool reset_state, const std::int32_t* reset_flag_dev = nullptr,
                                 float* state_out = nullptr);

// Gated DeltaNet recurrent state update with FP16 storage + FP32 delta-rule math (halves VRAM & bandwidth).
void kernel_gdn_state_update_f16_state(std::uint16_t* state_f16, const float* q, const float* k,
                                       const float* v, const float* gate, const float* beta,
                                       float* out_rows, std::size_t n_v, std::size_t n_k,
                                       std::size_t S, bool reset_state,
                                       const std::int32_t* reset_flag_dev = nullptr,
                                       std::uint16_t* state_f16_out = nullptr);

// Step 2.1: Fused batched GDN prep & state update for speculative verify (M <= 8).
// Keeps conv history and recurrent state in registers across m=0..M-1 while writing
// bit-exact rollback snapshots to snap_ptrs.p[m] (graph-safe value struct, 0 extra buffers).
struct GdnVerifySnapPtrs {
    std::uint64_t p[8] = {};
};

void kernel_gdn_prep_batch_f32(const float* qkvz_batch, const float* ba_batch, const float* conv_w,
                               const float* hist_in, GdnVerifySnapPtrs hist_snaps,
                               const float* dt, const float* a,
                               float* qn_batch, float* kn_batch, float* vc_batch,
                               float* beta_batch, float* gate_batch,
                               int M, int qkv_dim, int z_dim, int conv_channels,
                               int n_k, int n_v, int S, int d_conv, float eps,
                               int reset_m_idx = -1);

void kernel_gdn_state_update_batch_f16_state(const std::uint16_t* state_f16_in,
                                             GdnVerifySnapPtrs state_snaps,
                                             const float* q_batch, const float* k_batch,
                                             const float* v_batch, const float* gate_batch,
                                             const float* beta_batch, float* out_rows_batch,
                                             int M, std::size_t n_v, std::size_t n_k,
                                             std::size_t S, int reset_m_idx = -1);

void kernel_gdn_state_update_batch_f32(const float* state_in,
                                       GdnVerifySnapPtrs state_snaps,
                                       const float* q_batch, const float* k_batch,
                                       const float* v_batch, const float* gate_batch,
                                       const float* beta_batch, float* out_rows_batch,
                                       int M, std::size_t n_v, std::size_t n_k,
                                       std::size_t S, int reset_m_idx = -1);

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

// ----- v0.9.5 zero-sync Qwen4 fused kernels -----

// Fused HC stream RMSNorm + low-rank down GEMV (replaces kernel_hc_xn_f32_f16 + wd GEMV).
// Computes xn_f16[hc*embd] in SLM, writes xn_f32[hc*embd] once (wg 0), and down_out[n_rows].
// n_rows = hc_lr + (has_inject ? hc : 0) for layer mixers, or hc_lr for output mixer.
void kernel_hc_xn_wd_q4_f32(const float* res_hc, const float* w_norm,
                            float* xn_f32, const std::uint32_t* wd_packed,
                            const std::uint16_t* wd_scales, float* down_out,
                            int hc, int embd, int n_rows, float eps);

// Fused HC down-post + up GEMV + final mix (replaces down_post + wu GEMV + mix_final).
// Computes lo_f16[hc_lr] in SLM, writes inject[hc] (if has_inject && wg0), gate per stream,
// and outputs mixed[embd] (if non-null) and mixed_f16[embd].
void kernel_hc_up_mix_q4_f32(const float* down_out, const float* xn_f32,
                             const std::uint32_t* wu_packed, const std::uint16_t* wu_scales,
                             float* inject, float* mixed, std::uint16_t* mixed_f16,
                             int hc, int embd, int hc_lr, bool has_inject);

// Lean 3-kernel HC mix helpers (replaces 5-kernel default):
// 1) kernel_hc_xn_f32_f16 (existing, 4 WGs, computes xn once).
// 2) kernel_hc_wd_post_q4_f16: ROWS_PER_SG=2 wd GEMV + fused /hc, silu->lo_f16, 2*sigmoid->inject.
void kernel_hc_wd_post_q4_f16(const std::uint16_t* xn_f16,
                              const std::uint32_t* wd_packed,
                              const std::uint16_t* wd_scales,
                              std::uint16_t* lo_f16,
                              float* inject,
                              int hc, int embd, int hc_lr, bool has_inject);
// 3) kernel_hc_wu_mix_q4_f16: zero-SLM, zero-barrier wu GEMV + sigmoid gate + stream mix.
void kernel_hc_wu_mix_q4_f16(const std::uint16_t* lo_f16,
                             const float* xn_f32,
                             const std::uint32_t* wu_packed,
                             const std::uint16_t* wu_scales,
                             float* mixed,
                             std::uint16_t* mixed_f16,
                             int hc, int embd, int hc_lr);

// Fused MoE combine_share + HC residual combine (replaces kernel_moe_combine_share_f32 +
// kernel_hc_combine_f32): res_hc[s,i] += (routed[i] + share*shexp_down[i]) * inject[s].
void kernel_moe_combine_share_hc_f32(const float* routed, const float* shexp_down,
                                     const float* x, const float* gate_vec,
                                     float* res_hc, const float* inject,
                                     std::size_t embd, int hc);

// GPU-side MoE top-k router + LocalMaxxer bias + BMG-Q4 descriptor builder (zero host sync
// for all-VRAM/spillover layers). Single workgroup of 256 threads:
//   logits[n_exp] -> softmax -> top n_used (with optional bias toward VRAM/spillover experts),
//   builds descriptors into desc_out (16 u32/expert) using absolute addresses for both VRAM
//   and pinned spillover slots, appends shared-expert descriptor with weight=share, and
//   records any missing experts (slot_table == 0xFFFFFFFF).
// out_meta: [0]=n_exp_for_moe (routed_gpu + 1 shared), [1]=miss_flag, [2]=n_routed_gpu, [3]=n_miss.
void kernel_moe_router_topk_desc(const float* logits,
                                 const std::uint32_t* slot_table,
                                 const float* x_f32,
                                 const float* gate_inp,
                                 std::uint32_t* desc_out,
                                 std::uint32_t* out_meta,
                                 std::uint32_t* out_sel_ids,
                                 std::uint32_t* out_miss_ids,
                                 float* out_miss_w,
                                 std::uint64_t vram_arena_base,
                                 std::uint64_t spill_base,
                                 std::uint64_t layer_base_off,
                                 std::uint64_t slot_size,
                                 std::uint64_t spill_slot_size,
                                 std::uint64_t g_off, std::uint64_t g_pb,
                                 std::uint64_t u_off, std::uint64_t u_pb,
                                 std::uint64_t d_off, std::uint64_t d_pb,
                                 std::uint64_t sh_gp, std::uint64_t sh_gs,
                                 std::uint64_t sh_up, std::uint64_t sh_us,
                                 std::uint64_t sh_dp, std::uint64_t sh_ds,
                                 float lam, int prot,
                                 std::uint32_t n_exp, std::uint32_t n_used, int embd,
                                 std::uint32_t* miss_flag_host = nullptr,
                                 std::uint32_t* meta_host_out = nullptr,
                                 std::uint64_t q3_layer_base_off = 0,
                                 std::uint64_t q3_slot_size = 0,
                                 std::uint64_t q3_g_off = 0, std::uint64_t q3_g_pb = 0,
                                 std::uint64_t q3_u_off = 0, std::uint64_t q3_u_pb = 0,
                                 std::uint64_t q3_d_off = 0, std::uint64_t q3_d_pb = 0,
                                 std::uint64_t q2_layer_base_off = 0, std::uint64_t q2_slot_size = 0,
                                 std::uint64_t q2_g_off = 0, std::uint64_t q2_g_pb = 0,
                                 std::uint64_t q2_u_off = 0, std::uint64_t q2_u_pb = 0,
                                 std::uint64_t q2_d_off = 0, std::uint64_t q2_d_pb = 0);

// Bit-exact GPU unpack of N BMG-Q3 expert slots into BMG-Q4 staging slots (q4 = q3 + 4, scales copied).
void kernel_unpack_bmg_q3_slots_to_q4(const std::uint8_t* arena_base,
                                      const std::uint64_t* src_q3_offs_dev,
                                      std::uint8_t* dst_q4_stage,
                                      std::size_t n_slots,
                                      std::size_t q3_g_off, std::size_t q3_g_pb, std::size_t q3_g_sb,
                                      std::size_t q3_u_off, std::size_t q3_u_pb, std::size_t q3_u_sb,
                                      std::size_t q3_d_off, std::size_t q3_d_pb, std::size_t q3_d_sb,
                                      std::size_t q4_slot_size,
                                      std::size_t q4_g_off, std::size_t q4_g_pb,
                                      std::size_t q4_u_off, std::size_t q4_u_pb,
                                      std::size_t q4_d_off, std::size_t q4_d_pb);

// Bit-exact GPU unpack of N BMG-Q2 expert slots into BMG-Q4 staging slots (q4 = q2 + 0.5).
void kernel_unpack_bmg_q2_slots_to_q4(const std::uint8_t* arena_base,
                                      const std::uint64_t* src_q2_offs_dev,
                                      std::uint8_t* dst_q4_stage,
                                      std::size_t n_slots,
                                      std::size_t q2_g_off, std::size_t q2_g_pb, std::size_t q2_g_sb,
                                      std::size_t q2_u_off, std::size_t q2_u_pb, std::size_t q2_u_sb,
                                      std::size_t q2_d_off, std::size_t q2_d_pb, std::size_t q2_d_sb,
                                      std::size_t q4_slot_size,
                                      std::size_t q4_g_off, std::size_t q4_g_pb,
                                      std::size_t q4_u_off, std::size_t q4_u_pb,
                                      std::size_t q4_d_off, std::size_t q4_d_pb);

// Dynamic-count fused BMG-Q4 MoE kernel (routed + shared expert) that writes directly into
// res_hc[s*embd + r] += acc * inject[s], eliminating intermediate routed/out buffers and
// separate combine/hc_combine kernels. Reads n_exp from `n_exp_dev`.
void kernel_moe_bmg_q4_f16_dyn_hc(const std::uint16_t* x_f16,
                                  const std::uint8_t* slot_base,
                                  const std::uint32_t* desc,
                                  const std::uint32_t* n_exp_dev,
                                  float* res_hc,
                                  const float* inject,
                                  std::size_t max_exp, std::size_t embd, std::size_t ffn,
                                  int hc);
// Optional internal sub-profiling sinks (zero overhead when nullptr).
void set_moe_dyn_hc_subprofile_sinks(double* p1_ms_acc, double* p2_ms_acc);

// GPU QSA prep: RMSNorm + IMROPE on qgate->(qnorm, gate_q), kcur->knorm, idx_q; writes
// idx_kraw into idx_raw_cache[pos]; if (pos+1)%kpool==0, pools + norms + ropes new block.
void kernel_qsa_prep_norm_f32(const float* idx_kraw, float* idx_raw_cache,
                              const float* idx_q_raw, float* idx_q_norm_out,
                              const float* qgate, float* qnorm_q, float* gate_q,
                              const float* kcur, float* knorm_k,
                              const float* idx_k_norm, const float* idx_q_norm,
                              const float* attn_q_norm, const float* attn_k_norm,
                              float* idx_pool_cache,
                              std::size_t pos, int n_heads, int n_kv, int hd,
                              int idx_h, int idx_dim, int kpool, int rope_dim,
                              float rope_theta, float rms_eps,
                              const std::int64_t* pos_dev = nullptr,
                              std::size_t idx_raw_ring_tok = 0);

// GPU QSA indexer + top-k block keep_mask (device pointer, zero host sync).
// Fast path: if top_k >= n_pool * kpool, fills keep_mask[0..total_tok) = 1.
void kernel_qsa_index_topk_mask_f32(const float* idx_q_norm, const float* idx_pool_cache,
                                    std::uint8_t* keep_mask_out, float* scores_scratch,
                                    std::size_t pos, std::size_t total_tok,
                                    int idx_h, int idx_dim, int kpool, int top_k,
                                    const std::int64_t* pos_dev = nullptr);

// GPU PLE post-processing: key_n/query_n RMSNorm, dot-gate, grouped norm, dilated conv with
// device history (`ple_hist` [(kern-1)*dil, hc_dim] updated in place), and residual add into
// `res_hc` (no host round-trip).
void kernel_ple_post_f32(const float* key, const float* value,
                         float* ple_hist,
                         const float* norm_key, const float* norm_query,
                         const float* norm_conv, const float* conv_w,
                         float* res_hc, float* gated_scratch, float* normed_scratch,
                         int hc, int embd, float eps,
                         int ngram, int kern, int first_token,
                         const std::int32_t* first_tok_dev = nullptr,
                         float* ple_hist_out = nullptr);

// GPU greedy argmax: reads logits[vocab], writes 1 int32 token id to `out_id_dev`.
void kernel_argmax_f32_single(const float* logits, std::int32_t* out_id_dev, std::size_t vocab);

// ----- v0.9.7 Stage 2: Chunked Prefill batch kernels -----
void kernel_hc_broadcast_batch_f32(const float* emb, float* res_hc, int M, int hc, int embd);
void kernel_hc_xn_batch_f32_f16(const float* res_hc, const float* w_norm,
                                float* xn_f32, std::uint16_t* xn_f16,
                                int M, int hc, int embd, float eps);
void kernel_hc_down_post_batch_f32(const float* down_out, std::uint16_t* lo_f16,
                                   float* inject, int M, int hc, int hc_lr, bool has_inject);
void kernel_hc_mix_final_batch_f32(const float* xn_f32, const float* gate,
                                   float* mixed, std::uint16_t* mixed_f16,
                                   int M, int hc, int embd);
void kernel_hc_combine_batch_f32(float* res_hc, const float* block_out,
                                 const float* inject, int M, int hc, int embd);

void kernel_gdn_prep_batch_f32(const float* qkvz, const float* ba, const float* conv_w,
                               const float* hist_in, float* hist_out,
                               const float* dt, const float* a,
                               float* qn, float* kn, float* v_conv,
                               float* beta, float* gate,
                               int M, int qkv_stride, int qkv_dim, int z_dim, int conv_channels,
                               int n_k, int n_v, int S, int d_conv, float eps,
                               bool reset_hist = false);
void kernel_gdn_wy_state_update_f32(float* state, const float* qn, const float* kn,
                                    const float* v_conv, const float* gate, const float* beta,
                                    float* attn_out, int M, int n_v, int n_k, int S,
                                    bool reset_state);
void kernel_gdn_wy_state_update_f16_state(std::uint16_t* state_f16, const float* qn, const float* kn,
                                          const float* v_conv, const float* gate, const float* beta,
                                          float* attn_out, int M, int n_v, int n_k, int S,
                                          bool reset_state);
void kernel_gdn_norm_gate_batch_f16(const float* oh, const float* z_base, int z_stride,
                                    const float* norm, std::uint16_t* out_f16,
                                    int M, int n_v, int S, float eps);

void kernel_qsa_copy_idx_raw(const float* idx_kraw, float* idx_raw_cache,
                             int M, std::size_t pos0, int idx_dim,
                             std::size_t idx_raw_ring_tok = 0,
                             const std::int64_t* pos0_dev = nullptr);
void kernel_qsa_pool_batch_f32(const float* idx_raw_cache, float* idx_pool_cache,
                               const float* idx_k_norm,
                               std::size_t pos0, int M, int idx_dim, int kpool,
                               int rope_dim, float rope_theta, float rms_eps,
                               std::size_t idx_raw_ring_tok = 0,
                               const std::int64_t* pos0_dev = nullptr);
void kernel_qsa_norm_rope_batch_f32(const float* idx_q_raw, float* idx_q_norm_out,
                                    const float* qgate, float* qnorm_q, float* gate_q,
                                    const float* kcur, float* knorm_k,
                                    const float* idx_q_norm_w,
                                    const float* attn_q_norm, const float* attn_k_norm,
                                    int M, std::size_t pos0,
                                    int n_heads, int n_kv, int hd,
                                    int idx_h, int idx_dim, int rope_dim,
                                    float rope_theta, float rms_eps,
                                    const std::int64_t* pos0_dev = nullptr);
void kernel_qsa_index_topk_mask_batch_f32(const float* idx_q_norm, const float* idx_pool_cache,
                                          std::uint8_t* keep_mask_out, float* scores_scratch,
                                          int M, std::size_t pos0,
                                          std::size_t max_tok, std::size_t max_pool,
                                          int idx_h, int idx_dim, int kpool, int top_k,
                                          const std::int64_t* pos0_dev = nullptr);
void kernel_qsa_attention_batch_f32(float* kcache, float* vcache, std::size_t max_tok,
                                    const float* q_norm, const float* k_new, const float* v_new,
                                    const float* gate_q, const std::uint8_t* keep_mask,
                                    std::uint16_t* out_gated_f16,
                                    int M, std::size_t pos0,
                                    int n_heads, int n_kv, int hd,
                                    const std::int64_t* pos0_dev = nullptr);
// Phase C (v1.0.0): Quantized QSA KV-Q8 batch append + attention.
// k_code/v_code: [max_tok, kv_dim] int8; k_scale/v_scale: [max_tok, n_kv * (hd/G)] fp16.
void kernel_qsa_attention_batch_q8(std::int8_t* k_code, std::int8_t* v_code,
                                   std::uint16_t* k_scale, std::uint16_t* v_scale,
                                   std::size_t max_tok,
                                   const float* q_norm, const float* k_new, const float* v_new,
                                   const float* gate_q, const std::uint8_t* keep_mask,
                                   std::uint16_t* out_gated_f16,
                                   int M, std::size_t pos0,
                                   int n_heads, int n_kv, int hd,
                                   const std::int64_t* pos0_dev = nullptr);
void kernel_qsa_attention_step_q8(std::int8_t* k_code, std::int8_t* v_code,
                                  std::uint16_t* k_scale, std::uint16_t* v_scale,
                                  std::size_t max_tok,
                                  const float* q_norm, const float* k_new, const float* v_new,
                                  const float* gate_q, const std::uint8_t* keep_mask,
                                  float* out_gated, std::size_t pos,
                                  std::size_t n_heads, std::size_t n_kv, std::size_t hd,
                                  std::uint16_t* out_gated_f16, const std::int64_t* pos_dev);

void kernel_ple_post_batch_f32(const float* key, const float* value,
                               const float* hist_in, float* hist_out,
                               const float* norm_key, const float* norm_query,
                               const float* norm_conv, const float* conv_w,
                               float* res_hc, float* gated_scratch, float* normed_scratch,
                               int M, int hc, int embd, float eps,
                               int ngram, int kern, bool reset_hist = false);

void kernel_swiglu_f32_to_f16(const float* gate, const float* up, std::uint16_t* out_f16, std::size_t n);
void kernel_moe_shexp_share_batch_f32(const float* x_f32, const float* gate_inp,
                                      float* share, int M, int embd);
void kernel_moe_router_batch_f32(const float* logits, const std::uint32_t* slot_table,
                                 float lam, int prot,
                                 std::uint32_t* out_ids, float* out_w,
                                 int M, int n_exp, int n_used);
void kernel_moe_gather_pad_f16(const std::uint16_t* x_f16, const std::int32_t* grp_tok_ids,
                               std::uint16_t* dst_f16, int n_pad_rows, int embd);
void kernel_moe_grouped_gate_up_swiglu_f16(const std::int32_t* x_q8_tile,
                                           const float* x_q8_scales,
                                           const std::uint32_t* grp_desc,
                                           const std::int32_t* grp_tok_ids,
                                           const std::uint32_t* tile_to_grp,
                                           std::uint16_t* act_f16,
                                           int total_tiles, int embd, int ffn);
void kernel_moe_grouped_down_f32(const std::int32_t* act_q8_tile,
                                 const float* act_q8_scales,
                                 const std::uint32_t* grp_desc,
                                 const std::int32_t* grp_tok_ids,
                                 const std::uint32_t* tile_to_grp,
                                 float* down_rows,
                                 int total_tiles, int embd, int ffn);
// Tail GEMV for 1-2 token buckets (or small dims < 128) in 2 launches.
// tail_meta: [n_items * 4] u32 = {tok_id, out_row, desc_idx, 0}.
void kernel_moe_grouped_tail_gemv_f16(const std::uint16_t* x_f16,
                                      const std::uint32_t* grp_desc,
                                      const std::uint32_t* tail_meta,
                                      std::uint16_t* act_f16,
                                      float* down_rows,
                                      int n_items, int embd, int ffn);
void kernel_moe_down_reduce_f32(const float* down_rows, const std::int32_t* tok_slot_rows,
                                const float* sel_w, float* moe_out,
                                int M, int n_used, int embd);
void kernel_moe_scatter_weighted_f32(const float* down_f32, const std::int32_t* tok_ids,
                                     const float* tok_w, float* moe_out,
                                     int n_rows, int embd);
void kernel_moe_chunk_combine_hc_f32(const float* moe_out, const float* sh_down,
                                     const float* share, const float* inject,
                                     float* res_hc, int M, int hc, int embd);
void kernel_moe_shexp_init_out_f32(const float* share, const float* sh_down,
                                   float* moe_out, int M, int embd);
void kernel_moe_accum_batch_f32(const float* down_rows,
                                const std::int32_t* tok_local_row_map,
                                const float* sel_w,
                                const std::int32_t* touched_toks,
                                float* moe_out,
                                int n_touched, int n_used, int embd);

void kernel_cast_f32_to_f16(const float* src, std::uint16_t* dst, std::size_t n);
void kernel_cast_f16_to_f32(const std::uint16_t* src, float* dst, std::size_t n);

// ----- Phase D (v1.0.5): Native blk.40 MTP & low-M speculative verify kernels -----
// Builds [M * hc, 2 * embd] FP16 input for blk.40.nextn.eh_proj:
//   e_norm[t] = RMSNorm(tok_embd[t], w_enorm, embd, eps)
//   h_norm[t] = RMSNorm(h_in[t], w_hnorm, hc * embd, eps)   (single RMS over all hc*embd)
//   eh_out[(t*hc + s)*(2*embd) + 0..embd-1] = fp16(e_norm[t])
//   eh_out[(t*hc + s)*(2*embd) + embd..2*embd-1] = fp16(h_norm[t, s*embd..])
void kernel_mtp_eh_input_f32_f16(const float* tok_embd,
                                 const float* h_in,
                                 const float* w_enorm,
                                 const float* w_hnorm,
                                 std::uint16_t* eh_out_f16,
                                 int M, int hc, int embd, float eps);

// Batched greedy argmax: writes out_ids_dev[t] = argmax(logits[t * vocab .. (t+1) * vocab]).
void kernel_argmax_f32_batch(const float* logits, std::int32_t* out_ids_dev,
                             int M, std::size_t vocab);

// Deduplicated MoE router + descriptor builder for low-M (M <= 8) speculative verify.
// Deduplicates resident experts (VRAM Q4 / bit-30 Q3 / bit-31 spill) across all M tokens
// and emits per-expert token bitmasks + per-token weights so Phase 1/2 load each weight once.
void kernel_moe_router_topk_verify_desc(const float* logits,
                                        const std::uint32_t* slot_table,
                                        const float* x_f32,
                                        const float* gate_inp,
                                        std::uint32_t* desc_out,
                                        std::uint32_t* exp_tok_mask,
                                        float* exp_tok_w,
                                        std::uint32_t* out_meta_dev,
                                        std::uint32_t* out_sel_ids,
                                        std::uint32_t* out_miss_tok,
                                        std::uint32_t* out_miss_ids,
                                        float* out_miss_w,
                                        std::uint64_t vram_arena_base,
                                        std::uint64_t spill_base,
                                        std::uint64_t layer_base_off,
                                        std::uint64_t slot_size,
                                        std::uint64_t spill_slot_size,
                                        std::uint64_t g_off, std::uint64_t g_pb,
                                        std::uint64_t u_off, std::uint64_t u_pb,
                                        std::uint64_t d_off, std::uint64_t d_pb,
                                        std::uint64_t sh_gp, std::uint64_t sh_gs,
                                        std::uint64_t sh_up, std::uint64_t sh_us,
                                        std::uint64_t sh_dp, std::uint64_t sh_ds,
                                        float lam, int prot,
                                        int M, std::uint32_t n_exp, std::uint32_t n_used, int embd,
                                        std::uint32_t* miss_flag_host = nullptr,
                                        std::uint32_t* meta_host_out = nullptr,
                                        std::uint64_t q3_layer_base_off = 0,
                                        std::uint64_t q3_slot_size = 0,
                                        std::uint64_t q3_g_off = 0, std::uint64_t q3_g_pb = 0,
                                        std::uint64_t q3_u_off = 0, std::uint64_t q3_u_pb = 0,
                                        std::uint64_t q3_d_off = 0, std::uint64_t q3_d_pb = 0,
                                        std::uint64_t q2_layer_base_off = 0, std::uint64_t q2_slot_size = 0,
                                        std::uint64_t q2_g_off = 0, std::uint64_t q2_g_pb = 0,
                                        std::uint64_t q2_u_off = 0, std::uint64_t q2_u_pb = 0,
                                        std::uint64_t q2_d_off = 0, std::uint64_t q2_d_pb = 0);

// Low-M (M <= 8) deduplicated MoE verify kernel (Q4 + Q3 + shared expert, fused HC combine).
// Loads each unique expert's weights once across all active tokens in exp_tok_mask[ei].
void kernel_moe_verify_batch_hc_f16(const std::uint16_t* x_f16,
                                    const std::uint32_t* desc,
                                    const std::uint32_t* exp_tok_mask,
                                    const float* exp_tok_w,
                                    const std::uint32_t* n_exp_dev,
                                    float* res_hc,
                                    const float* inject,
                                    int M, std::size_t max_exp,
                                    std::size_t embd, std::size_t ffn, int hc);

// Zero-D2H top-64 GPU sampler + grammar bitmask.
void kernel_logit_bitmask_f32(float* logits, const std::uint32_t* bitmask_words,
                              std::size_t bitmask_words_n, std::size_t vocab, std::int32_t veto_id);
void kernel_sample_top64_f32(const float* logits, const std::uint32_t* bitmask_words,
                             std::size_t bitmask_words_n, float* out_val64,
                             std::int32_t* out_idx64, std::size_t vocab);

// ----- Track C: DFlash-2 (Sagittarius-A) drafter kernels -----
void kernel_zero_f32(float* dst, std::size_t n);
// Mean across hc residual streams: out[m, d] = (1/hc) * sum_s res_hc[(m*hc+s)*embd + d].
void kernel_hc_stream_mean_f32(const float* res_hc, float* out, int M, int hc, int embd);
// Same, writing into a ring buffer dst_ring[slot, d] at slot (pos0+m) % ring_cap.
// If pos_dev != nullptr, per-row position is read from *pos_dev (for command_graph replay).
void kernel_hc_stream_mean_ring_f32(const float* res_hc, float* dst_ring, int pos0,
                                    const std::int64_t* pos_dev, int M, int hc, int embd,
                                    int ring_cap);

// Grouped dynamic 2-tap causal conv over a block [B, H] (rows p=0..B-1 within block).
void kernel_dflash_gconv_f32(const float* x, const float* dyn_coeff, const float* base,
                             const float* add_residual, const float* norm_w, float* norm_out,
                             float* y_out, int B, int H, int group_size, int side, float eps,
                             const float* inj_src = nullptr, const float* inj_gate = nullptr);

// Per-head Q/K RMSNorm + full 128-dim NeoX RoPE + V copy (separate q/k/v projections).
// q_in: [B, Hq, 128]; k_in/v_in: [B, Hkv, 128].
void kernel_dflash_qkv_norm_rope_f32(const float* q_in, const float* k_in, const float* v_in,
                                     const float* q_norm_w, const float* k_norm_w,
                                     const float* inv_freq, float* q_out, float* kb_out,
                                     float* vb_out, int anchor_pos, int B, int Hq, int Hkv,
                                     float eps, const std::int64_t* anchor_pos_dev = nullptr);

// Context K/V norm+rope+ring store: k_in/v_in [M, Hkv*128] -> ring[pos % ring_cap, Hkv, 128].
// If pos_dev != nullptr, positions start at *pos_dev (for command_graph replay).
void kernel_dflash_ctx_kv_store_f32(const float* k_in, const float* v_in,
                                    const float* k_norm_w, const float* inv_freq,
                                    float* k_ring, float* v_ring,
                                    int pos0, int M, int Hkv, int ring_cap, float eps,
                                    const std::int64_t* pos_dev = nullptr);

// Gather 5 taps for rows [start_pos, start_pos+m) from tap buffers.
// tap_src: either contiguous [n_taps, ring_cap, H] (ring_mode=1) or [n_taps, max_rows, H] (ring_mode=0).
// Output dst: [m, n_taps * H] (tap-major per row).
void kernel_dflash_gather_taps_f32(const float* tap_src, float* dst, int start_pos, int m,
                                   int n_taps, int H, int ring_cap, int max_rows,
                                   int ring_mode);

// Top-16 values + indices per row over [rows, vocab] FP32 logits (values descending, ties lower id).
void kernel_dflash_top16_f32(const float* logits, float* out_vals, std::int32_t* out_ids,
                             int rows, std::size_t vocab);

// Exact top-64 values + indices per row over [rows, vocab] FP32 logits (values descending, ties lower id).
void kernel_dflash_top64_f32(const float* logits, float* out_vals, std::int32_t* out_ids,
                             int rows, std::size_t vocab);

// Block causal GQA attention over context ring [ring_cap, Hkv, 128] + block K/V [B, Hkv, 128].
// Query row b at position anchor_pos+b attends to context positions
// q in [max(0, anchor_pos+b-(window-1)), anchor_pos-1] (or [max(0, anchor_pos-window), anchor_pos-1]
// when glimpse_window=true) and block keys j=0..b.
// q_in: [B, Hq, 128] -> out: [B, Hq, 128].
void kernel_dflash_attn_f32(const float* q_in, const float* k_ring, const float* v_ring,
                            const float* k_blk, const float* v_blk, float* out,
                            int anchor_pos, int B, int Hq, int Hkv,
                            int window, int ring_cap, float scale,
                            const std::int64_t* anchor_pos_dev = nullptr,
                            bool glimpse_window = false);

// ===== Phase E Milestone 2: Native EXL3 (mul1, bits=2) 100%-VRAM-resident MoE kernels =====
// 128-point normalized Walsh-Hadamard transform (r_scale = 1/sqrt(128)) with optional pre/post FP16 scales.
void kernel_had_r_128_f16(const std::uint16_t* x_f16, const std::uint16_t* pre_scale_f16,
                          const std::uint16_t* post_scale_f16, std::uint16_t* out_f16,
                          std::size_t rows, std::size_t dim);

// Reconstruct rotated-basis [K, N] EXL3 2-bit mul1 trellis matrix into row-major FP16.
// trellis: [K/16, N/16, 16] uint32_t (64 B per 16x16 tile).
void kernel_exl3_reconstruct_f16(const std::uint32_t* trellis, std::uint16_t* out_w_f16,
                                 std::size_t K, std::size_t N);

// EXL3 2-bit mul1 batched MoE kernel (M in 1..8) with XMX 8x16x16 DPAS for gate/up/down.
// Descriptor layout matches kernel_moe_verify_batch_hc_f16 with qfmt == 3u:
//   d[0..1]=gate_trellis, d[2..3]=gate_suh (followed immediately by gate_svh),
//   d[4..5]=up_trellis,   d[6..7]=up_suh   (followed immediately by up_svh),
//   d[8..9]=down_trellis, d[10..11]=down_suh (followed immediately by down_svh).
// Shared expert (qfmt != 3u) is executed separately via BMG-Q4 or skipped here.
void kernel_moe_exl3_batch_hc_f16(const std::uint16_t* x_f16,
                                  const std::uint32_t* desc,
                                  const std::uint32_t* exp_tok_mask,
                                  const float* exp_tok_w,
                                  const std::uint32_t* n_exp_dev,
                                  float* res_hc,
                                  const float* inject,
                                  int M, std::size_t max_exp,
                                  std::size_t embd, std::size_t ffn, int hc);

// EXL3 router top-k + unique-expert deduplication + direct arena descriptor builder (M in 1..8).
// Fills desc[ei] with exl3_base + (layer_base_ex + ex) * exl3_slot_bytes and qfmt = 3u.
void kernel_moe_router_topk_exl3_desc(const float* router_logits,
                                      std::uint32_t* out_desc_dev,
                                      std::uint32_t* out_tok_mask_dev,
                                      float* out_tok_w_dev,
                                      std::uint32_t* out_meta_dev,
                                      std::uint64_t exl3_layer_base,
                                      std::uint64_t exl3_slot_bytes,
                                      std::uint64_t gu_proj_bytes,
                                      std::uint64_t gu_tr_bytes,
                                      std::uint64_t d_tr_bytes,
                                      int M, std::uint32_t n_experts, std::uint32_t n_used);

// Lightweight 1-expert BMG-Q4 shared-expert runner (or non-EXL3 entries in desc).
void kernel_moe_exl3_add_shared_q4_hc_f16(const std::uint16_t* x_f16,
                                          const std::uint32_t* sh_gp, const std::uint16_t* sh_gs,
                                          const std::uint32_t* sh_up, const std::uint16_t* sh_us,
                                          const std::uint32_t* sh_dp, const std::uint16_t* sh_ds,
                                          const float* sh_gate_inp,
                                          float* res_hc, const float* inject,
                                          int M, std::size_t embd, std::size_t ffn, int hc);


// ===== Phase E Step A: Raw-layout EXL3 streaming v2 kernels =====
// Same signature/descriptor semantics as kernel_moe_exl3_batch_hc_f16, implemented with
// direct-FMA raw-layout streaming (no SLM/barriers in the inner K loop, WG=128/8 SG, 128 GRF,
// fused gate+up, KSPLIT=2 for M<=2, compacted active tokens specialized for cnt 1/2/<=8).
void kernel_moe_exl3_stream_hc_f16(const std::uint16_t* x_f16,
                                   const std::uint32_t* desc,
                                   const std::uint32_t* exp_tok_mask,
                                   const float* exp_tok_w,
                                   const std::uint32_t* n_exp_dev,
                                   float* res_hc,
                                   const float* inject,
                                   int M, std::size_t max_exp,
                                   std::size_t embd, std::size_t ffn, int hc);

// Parallel 1-WG (128-thread, 8-SG) exact-parity EXL3 router top-k + unique-expert descriptor builder.
void kernel_moe_router_topk_exl3_desc_par(const float* router_logits,
                                          std::uint32_t* out_desc_dev,
                                          std::uint32_t* out_tok_mask_dev,
                                          float* out_tok_w_dev,
                                          std::uint32_t* out_meta_dev,
                                          std::uint64_t exl3_layer_base,
                                          std::uint64_t exl3_slot_bytes,
                                          std::uint64_t gu_proj_bytes,
                                          std::uint64_t gu_tr_bytes,
                                          std::uint64_t d_tr_bytes,
                                          int M, std::uint32_t n_experts, std::uint32_t n_used);

// Batched EXL3 chunked-prefill kernels (5 launches/layer).
void kernel_exl3_pref_xrot_f16(const std::uint16_t* x_f16,
                               const std::int32_t* row_tok, const std::int32_t* row_ex,
                               std::uint64_t layer_base, std::uint64_t slot_bytes,
                               std::uint64_t gu_proj_bytes, std::uint64_t gu_tr_bytes,
                               std::uint16_t* x_rot_g, std::uint16_t* x_rot_u,
                               std::size_t n_rows, std::size_t embd);

void kernel_exl3_pref_gateup_stream_f32(const std::uint32_t* blocks,
                                        const std::uint16_t* x_rot_g, const std::uint16_t* x_rot_u,
                                        std::uint64_t layer_base, std::uint64_t slot_bytes,
                                        std::uint64_t gu_proj_bytes,
                                        float* yg, float* yu,
                                        std::size_t n_blocks, std::size_t embd, std::size_t ffn);

void kernel_exl3_pref_swiglu_dprep_f16(const float* yg, const float* yu,
                                       const std::int32_t* row_ex,
                                       std::uint64_t layer_base, std::uint64_t slot_bytes,
                                       std::uint64_t gu_proj_bytes, std::uint64_t gu_tr_bytes,
                                       std::uint64_t d_tr_bytes,
                                       std::uint16_t* a_rot_d,
                                       std::size_t n_rows, std::size_t embd, std::size_t ffn);

void kernel_exl3_pref_down_stream_f32(const std::uint32_t* blocks,
                                      const std::uint16_t* a_rot_d,
                                      std::uint64_t layer_base, std::uint64_t slot_bytes,
                                      std::uint64_t gu_proj_bytes,
                                      float* d_rows,
                                      std::size_t n_blocks, std::size_t ffn, std::size_t embd);

void kernel_exl3_pref_final_hc_f32(const float* d_rows,
                                   const std::uint32_t* sel_ids, const float* sel_w,
                                   const std::int32_t* tok_slot_rows,
                                   std::uint64_t layer_base, std::uint64_t slot_bytes,
                                   std::uint64_t gu_proj_bytes, std::uint64_t d_tr_bytes,
                                   const float* sh_down, const float* share, const float* inject,
                                   float* res_hc, int M, int n_used,
                                   std::size_t embd, std::size_t ffn, int hc);

// ===== Phase E Step A2: W_pack ESIMD dp4a + XMX DPAS EXL3 kernels =====
// Repacked cache layout (magic "BMGEWP01", same size as raw .bmgexl3):
//   trellis transposed [KT][NT][16] -> [NT][KT][16], intra-tile words permuted to
//   [0,2,4,6,8,10,12,14, 1,3,5,7,9,11,13,15] so each 64B tile loads sequentially
//   with zero select_from_group shuffles and zero 8 KiB down-projection stride.
void kernel_moe_exl3_wpack_hc_f16(const std::uint16_t* x_f16,
                                  const std::uint32_t* desc,
                                  const std::uint32_t* exp_tok_mask,
                                  const float* exp_tok_w,
                                  const std::uint32_t* n_exp_dev,
                                  float* res_hc,
                                  const float* inject,
                                  int M, std::size_t max_exp,
                                  std::size_t embd, std::size_t ffn, int hc);

void kernel_exl3_pref_gateup_wpack_f32(const std::uint32_t* blocks,
                                       const std::uint16_t* x_rot_g, const std::uint16_t* x_rot_u,
                                       std::uint64_t layer_base, std::uint64_t slot_bytes,
                                       std::uint64_t gu_proj_bytes,
                                       float* yg, float* yu,
                                       std::size_t n_blocks, std::size_t embd, std::size_t ffn);

void kernel_exl3_pref_down_wpack_f32(const std::uint32_t* blocks,
                                     const std::uint16_t* a_rot_d,
                                     std::uint64_t layer_base, std::uint64_t slot_bytes,
                                     std::uint64_t gu_proj_bytes,
                                     float* d_rows,
                                     std::size_t n_blocks, std::size_t ffn, std::size_t embd);

// ===== v1.1 Phase 1: L2-strip EXL3 W_pack dequant -> grouped FP16 XMX prefill =====
void kernel_exl3_wpack_dequant_batch_f16(const std::uint32_t* ex_ids,
                                         std::uint64_t layer_base, std::uint64_t slot_bytes,
                                         std::uint64_t proj_off,
                                         std::uint16_t* w_fp16,
                                         std::size_t n_ex, std::size_t K, std::size_t N);

void kernel_grouped_xmx_f16_f32(const std::uint16_t* x_rot,
                                const std::uint16_t* w_fp16,
                                const std::uint32_t* strip_desc,
                                const std::uint32_t* tile_map,
                                float* y_out,
                                std::size_t total_m_tiles, std::size_t K, std::size_t N);

void kernel_exl3_strip_post_f16(const float* d_rows,
                                 const std::int32_t* row_ex,
                                 std::uint64_t layer_base, std::uint64_t slot_bytes,
                                 std::uint64_t gu_proj_bytes, std::uint64_t d_tr_bytes,
                                 std::uint16_t* out_rows_f16,
                                 std::size_t n_rows, std::size_t embd, std::size_t ffn);

void kernel_exl3_full_reduce_hc_f32(const std::uint16_t* d_all_f16,
                                    const std::int32_t* tok_slot_rows,
                                    const float* sel_w,
                                    const float* out_init,
                                    const float* inject,
                                    float* res_hc,
                                    int N, int n_used, std::size_t embd, int hc);

// ===== v1.1 Phase 1 v3: Fused BM=32 x BN=32 on-the-fly EXL3->XMX prefill + SLM asum =====
void kernel_exl3_pref_xrot_asum_f16(const std::uint16_t* x_f16,
                                    const std::int32_t* row_tok, const std::int32_t* row_ex,
                                    std::uint64_t layer_base, std::uint64_t slot_bytes,
                                    std::uint64_t gu_proj_bytes, std::uint64_t gu_tr_bytes,
                                    std::uint16_t* x_rot_g, std::uint16_t* x_rot_u,
                                    float* asum_g, float* asum_u,
                                    std::size_t n_rows, std::size_t embd);

void kernel_exl3_pref_swiglu_dprep_asum_f16(const float* yg, const float* yu,
                                            const std::int32_t* row_ex,
                                            std::uint64_t layer_base, std::uint64_t slot_bytes,
                                            std::uint64_t gu_proj_bytes, std::uint64_t gu_tr_bytes,
                                            std::uint64_t d_tr_bytes,
                                            std::uint16_t* a_rot_d, float* asum_d,
                                            std::size_t n_rows, std::size_t embd, std::size_t ffn);

void kernel_exl3_pref_gu_fused32_wpack_f32(const std::uint32_t* blocks,
                                           const std::uint16_t* x_rot_g, const std::uint16_t* x_rot_u,
                                           const float* asum_g, const float* asum_u,
                                           std::uint64_t layer_base, std::uint64_t slot_bytes,
                                           std::uint64_t gu_proj_bytes,
                                           float* yg, float* yu,
                                           std::size_t n_blocks, std::size_t embd, std::size_t ffn);

void kernel_exl3_pref_down_fused32_wpack_f32(const std::uint32_t* blocks,
                                             const std::uint16_t* a_rot_d,
                                             const float* asum_d,
                                             std::uint64_t layer_base, std::uint64_t slot_bytes,
                                             std::uint64_t gu_proj_bytes,
                                             float* d_rows,
                                             std::size_t n_blocks, std::size_t ffn, std::size_t embd);

// ===== v1.1 Phase 2: QSA FP16 idx_pool + sparse-list FlashDecode + tile8_union prefill =====
void kernel_qsa_prep_norm_pool_f16(const float* idx_kraw, float* idx_raw_cache,
                                   const float* idx_q_raw, float* idx_q_norm_out,
                                   const float* qgate, float* qnorm_q, float* gate_q,
                                   const float* kcur, float* knorm_k,
                                   const float* idx_k_norm, const float* idx_q_norm_w,
                                   const float* attn_q_norm, const float* attn_k_norm,
                                   std::uint16_t* idx_pool_cache_f16,
                                   std::size_t pos, int n_heads, int n_kv, int hd,
                                   int idx_h, int idx_dim, int kpool, int rope_dim,
                                   float rope_theta, float rms_eps, const std::int64_t* pos_dev = nullptr,
                                   std::size_t idx_raw_ring_tok = 0);

void kernel_qsa_pool_batch_pool_f16(const float* idx_raw_cache, std::uint16_t* idx_pool_cache_f16,
                                    const float* idx_k_norm,
                                    std::size_t pos0, int M, int idx_dim, int kpool,
                                    int rope_dim, float rope_theta, float rms_eps,
                                    std::size_t idx_raw_ring_tok = 0,
                                    const std::int64_t* pos0_dev = nullptr);

void kernel_qsa_index_topk_list_ex(const float* idx_q_norm,
                                   const void* idx_pool_cache, bool idx_pool_fp16,
                                   std::int32_t* sel_groups_out, float* scores_scratch,
                                   int M, std::size_t pos0, std::size_t max_pool,
                                   int idx_h, int idx_dim, int kpool, int top_k,
                                   int n_top_cap, const std::int64_t* pos0_dev = nullptr);

void kernel_qsa_attention_sparse_list_flash_q8(std::int8_t* k_code, std::int8_t* v_code,
                                               std::uint16_t* k_scale, std::uint16_t* v_scale,
                                               std::size_t max_tok,
                                               const float* q_norm, const float* k_new, const float* v_new,
                                               const float* gate_q,
                                               const std::int32_t* sel_groups,
                                               std::uint16_t* out_gated_f16,
                                               int M, std::size_t pos0,
                                               int n_heads, int n_kv, int hd,
                                               int kpool, int n_top_cap,
                                               const std::int64_t* pos0_dev = nullptr);

void kernel_qsa_attention_sparse_list_tile8_q8(std::int8_t* k_code, std::int8_t* v_code,
                                               std::uint16_t* k_scale, std::uint16_t* v_scale,
                                               std::size_t max_tok,
                                               const float* q_norm, const float* k_new, const float* v_new,
                                               const float* gate_q,
                                               const std::int32_t* sel_groups,
                                               std::uint16_t* out_gated_f16,
                                               int M, std::size_t pos0,
                                               int n_heads, int n_kv, int hd,
                                               int kpool, int n_top_cap,
                                               std::size_t max_pool);

void kernel_qsa_list_to_mask(const std::int32_t* sel_groups, std::uint8_t* keep_mask_out,
                             int M, std::size_t pos0, std::size_t max_tok,
                             int kpool, int n_top_cap);

// ===== Stage 4.2: Batched fused Hyper-Connections (M = 1..8, 0 intermediate global round-trips) =====
void kernel_hc_wd_post_batch_q4_f16(const std::uint16_t* xn_f16,
                                    const std::uint32_t* wd_packed,
                                    const std::uint16_t* wd_scales,
                                    std::uint16_t* lo_f16,
                                    float* inject,
                                    int M, int hc, int embd, int hc_lr, bool has_inject);

void kernel_hc_wu_mix_batch_q4_f16(const std::uint16_t* lo_f16,
                                   const float* xn_f32,
                                   const std::uint32_t* wu_packed,
                                   const std::uint16_t* wu_scales,
                                   float* mixed,
                                   std::uint16_t* mixed_f16,
                                   int M, int hc, int embd, int hc_lr);

// ===== Stage 4.3: Fused W4A8 greedy LM head + per-tile argmax (M = 1..8, skips [M, vocab] write) =====
void kernel_linear_q4_w4a8_argmax_f16(const std::uint16_t* x_f16,
                                      const std::uint32_t* w_packed,
                                      const std::uint16_t* w_scales,
                                      std::int32_t* out_ids,
                                      std::size_t M, std::size_t K, std::size_t N);

// ===== v1.1 Phase 4a: W4A8 LM head -> exact global top-64 (516 B/row Zero-D2H packet) =====
void kernel_linear_q4_w4a8_top64_f16(const std::uint16_t* x_f16,
                                     const std::uint32_t* w_packed,
                                     const std::uint16_t* w_scales,
                                     float* logits_tmp,
                                     float* out_vals,
                                     std::int32_t* out_ids,
                                     std::size_t M, std::size_t K, std::size_t N);

// ===== Stage 4.6: Compact-list QSA top-k + 8-head GQA-shared sparse Q8 FlashAttention =====
void kernel_qsa_index_topk_list_batch_f32(const float* idx_q_norm, const float* idx_pool_cache,
                                          std::int32_t* sel_groups_out, float* scores_scratch,
                                          int M, std::size_t pos0, std::size_t max_pool,
                                          int idx_h, int idx_dim, int kpool, int top_k,
                                          int n_top_cap);

void kernel_qsa_attention_sparse_list_q8(std::int8_t* k_code, std::int8_t* v_code,
                                         std::uint16_t* k_scale, std::uint16_t* v_scale,
                                         std::size_t max_tok,
                                         const float* q_norm, const float* k_new, const float* v_new,
                                         const float* gate_q,
                                         const std::int32_t* sel_groups,
                                         std::uint16_t* out_gated_f16,
                                         int M, std::size_t pos0,
                                         int n_heads, int n_kv, int hd,
                                         int kpool, int n_top_cap);

} // namespace battlemage
