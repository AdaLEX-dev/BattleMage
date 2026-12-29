#pragma once

#include "cpu_kernels.h"

#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace battlemage {

struct Qwen4BackendStats {
    std::size_t vram_hits = 0, spill_hits = 0, disk_hits = 0;
    std::size_t cpu_misses = 0, promotes = 0, swaps = 0;
    double free_vram_mb = 0.0, vram_usage_mb = 0.0, vram_budget_mb = 0.0;
    // Prefill diagnostics (per prompt)
    std::size_t unique_non_vram_experts = 0;
    std::size_t total_non_vram_loads = 0;
    double disk_writeback_ms = 0.0;
    std::size_t disk_writeback_count = 0;
    std::size_t prefill_tokens = 0;
    double prefill_wall_ms = 0.0;
    double prefill_emb_ms = 0.0;
    double prefill_ple_ms = 0.0, prefill_ple_rows_ms = 0.0;
    double prefill_ple_gather_ms = 0.0, prefill_ple_lin_ms = 0.0, prefill_ple_post_ms = 0.0;
    double prefill_gdn_ms = 0.0, prefill_gdn_hc_ms = 0.0, prefill_gdn_proj_ms = 0.0;
    double prefill_gdn_prep_ms = 0.0, prefill_gdn_wy_ms = 0.0;
    double prefill_gdn_state_ms = 0.0, prefill_gdn_out_ms = 0.0;
    double prefill_qsa_ms = 0.0, prefill_qsa_hc_ms = 0.0, prefill_qsa_proj_idx_ms = 0.0;
    double prefill_qsa_proj_qkv_ms = 0.0, prefill_qsa_norm_rope_ms = 0.0;
    double prefill_qsa_topk_ms = 0.0, prefill_qsa_attn_ms = 0.0, prefill_qsa_wo_ms = 0.0;
    double prefill_moe_ms = 0.0, prefill_moe_hc_ms = 0.0, prefill_moe_router_ms = 0.0;
    double prefill_moe_bucket_ms = 0.0, prefill_moe_vram_ms = 0.0, prefill_moe_nonvram_ms = 0.0;
    double prefill_moe_epilogue_ms = 0.0, prefill_moe_h2d_wait_ms = 0.0;
    double prefill_nv_t2_ms = 0.0, prefill_nv_t3_ms = 0.0, prefill_nv_t4_ms = 0.0;
    double prefill_nv_spill_ms = 0.0, prefill_nv_wait_ms = 0.0, prefill_nv_disp_ms = 0.0;
    std::size_t prefill_nv_t2_n = 0, prefill_nv_t3_n = 0, prefill_nv_t4_n = 0, prefill_nv_waves = 0;
    double prefill_end_ms = 0.0, prefill_lm_ms = 0.0;
};

struct Qwen4Subprofile {
    std::size_t tokens_profiled = 0; // decode tokens with pos >= 4
    // PLE (Layer 1)
    double ple_rows_ms = 0.0, ple_prefetch_ms = 0.0, ple_dequant_ms = 0.0;
    double ple_h2d_f16_ms = 0.0, ple_key_val_ms = 0.0, ple_post_ms = 0.0;
    // FFN (40 layers summed)
    double ffn_hc_mix_ms = 0.0, ffn_hc_xn_ms = 0.0, ffn_hc_wd_ms = 0.0, ffn_hc_wu_ms = 0.0;
    double ffn_router_gemv_ms = 0.0, ffn_router_topk_ms = 0.0;
    double ffn_moe_p1_ms = 0.0, ffn_moe_p2_ms = 0.0, ffn_moe_miss_ms = 0.0;
    // QSA (10 layers summed)
    double qsa_hc_mix_ms = 0.0, qsa_proj_idx_ms = 0.0, qsa_proj_qkv_ms = 0.0;
    double qsa_prep_norm_ms = 0.0, qsa_indexer_topk_ms = 0.0;
    double qsa_attn_ms = 0.0, qsa_wo_combine_ms = 0.0;
    // GDN (30 layers summed)
    double gdn_hc_mix_ms = 0.0, gdn_proj_ms = 0.0, gdn_prep_ms = 0.0;
    double gdn_state_ms = 0.0, gdn_norm_gate_ms = 0.0, gdn_out_combine_ms = 0.0;
    // LM + graph snapshot
    double lm_hc_mix_ms = 0.0, lm_head_ms = 0.0, lm_argmax_ms = 0.0, graph_snap_ms = 0.0;
};

// Optional GPU (or other) acceleration backend for Qwen4 linear projections.
// Weights are identified either by GGUF tensor name (non-expert matrices) or by
// (layer, expert, kind) for routed experts (kind: 0=gate, 1=up, 2=down).
struct Qwen4LinearJob {
    std::string name;      // non-expert tensor name (empty for expert job)
    int layer = -1;        // layer index for expert jobs
    int expert = -1;       // expert index for expert jobs
    int kind = 0;          // 0=gate 1=up 2=down for expert jobs
    const float* x = nullptr;
    std::size_t in_dim = 0;
    std::size_t out_dim = 0;
    float* y = nullptr;
};

class Qwen4LinearBackend {
public:
    virtual ~Qwen4LinearBackend() = default;
    // Returns true if this tensor is held on the backend (so CPU need not dequantize it).
    virtual bool has_weight(const std::string& name) const = 0;
    virtual bool has_experts() const = 0;
    // Hint: prefetch/load expert slices (may convert in parallel before a batched run).
    virtual void prefetch_experts(const std::vector<std::tuple<int,int,int>>& /*layer_expert_kind*/) {}
    // Execute a batch of independent linear projections (one synchronization per batch).
    virtual bool run_batch(const std::vector<Qwen4LinearJob>& jobs) = 0;
    // Full MoE expert FFN for one layer: accum = sum_i weights[i] * expert_i(x).
    // Implementations may mix GPU (cached) and CPU (miss) paths; returns false to request caller fallback.
    virtual bool expert_ffn_layer(int /*il*/, const std::vector<int>& /*experts*/,
                                  const std::vector<float>& /*weights*/, const float* /*x*/,
                                  float* /*acc_out*/, int /*embd*/, int /*n_ff*/) { return false; }
    // True if expert (il, ex) is fully resident in fast backend memory (VRAM).
    virtual bool is_expert_resident(int /*il*/, int /*ex*/) const { return false; }
    // Profiling hooks: return and reset accumulated GPU batch time/calls since last query.
    virtual double take_batch_ms() { return 0.0; }
    virtual std::size_t take_batch_calls() { return 0; }
    virtual double take_moe_ms() { return 0.0; }
    virtual std::size_t take_moe_syncs() { return 0; }
    // Device-resident 4-stream residual (`res_hc`) pipeline hooks.
    // All return false by default to fall back to the host-staged per-step path.
    virtual bool begin_token_res_hc(const float* /*emb*/, int /*hc*/, int /*embd*/) { return false; }
    virtual bool upload_res_hc(const float* /*res_hc*/, int /*hc*/, int /*embd*/) { return false; }
    virtual bool download_res_hc(float* /*res_hc*/, int /*hc*/, int /*embd*/) { return false; }
    // Fused HC-attn mix + GDN layer + HC combine entirely on device (0 syncs).
    virtual bool gdn_hc_dev_step(int /*il*/, std::int64_t /*pos*/, const float* /*hc_norm*/,
                                 const float* /*conv_w*/, const float* /*dt*/, const float* /*a*/,
                                 const float* /*ssm_norm*/, int /*hc*/, int /*embd*/, int /*hc_lr*/,
                                 int /*n_k*/, int /*n_v*/, int /*S*/, int /*d_conv*/, float /*eps*/) {
        return false;
    }
    // Fused HC-attn mix + QSA input projections (keeps hc_inject & res_hc on device; 1 sync).
    virtual bool qsa_hc_proj_dev_step(int /*il*/, const float* /*hc_norm*/, int /*hc*/, int /*embd*/,
                                      int /*hc_lr*/, float /*eps*/,
                                      float* /*idx_kraw*/, int /*idx_dim*/,
                                      float* /*idx_q*/, int /*idx_q_dim*/,
                                      float* /*qgate*/, int /*qg_dim*/,
                                      float* /*kcur*/, int /*kv_dim*/,
                                      float* /*vcur*/, int /*v_dim*/) { return false; }
    // Fused QSA attention + attn_output projection + HC combine on device (0 syncs).
    virtual bool qsa_attn_out_combine_dev_step(int /*il*/, std::int64_t /*pos*/,
                                               const float* /*q_norm*/, const float* /*k_new*/,
                                               const float* /*v_new*/, const float* /*gate_q*/,
                                               const std::uint8_t* /*keep_mask*/,
                                               std::size_t /*total_tok*/, int /*n_heads*/,
                                               int /*n_kv*/, int /*hd*/, int /*hc*/, int /*embd*/) {
        return false;
    }
    // Fused HC-FFN mix + MoE (router + shexp + BMG-Q4 hits + CPU misses) + HC combine on device.
    virtual bool moe_hc_dev_step(int /*il*/, const float* /*hc_norm*/, int /*hc*/, int /*embd*/,
                                 int /*hc_lr*/, float /*eps*/, int /*n_ff*/, int /*n_ff_sh*/,
                                 float /*lam*/, int /*prot*/) { return false; }
    // Fused output HC mix + LM head projection on device (1 sync).
    virtual bool output_hc_lm_dev_step(const float* /*hc_norm*/, int /*hc*/, int /*embd*/,
                                       int /*hc_lr*/, float /*eps*/, int /*vocab*/,
                                       float* /*logits_out*/) { return false; }
    // Fully fused GPU GDN layer: projections -> conv+silu+l2norm+beta/gate -> state update ->
    // norm/gate -> ssm_out. All intermediate state (conv hist, recurrent state) stays on device.
    virtual bool gdn_layer_step(int /*il*/, std::int64_t /*pos*/, const float* /*cur*/,
                                const float* /*conv_w*/, const float* /*dt*/, const float* /*a*/,
                                const float* /*ssm_norm*/, int /*embd*/, int /*n_k*/,
                                int /*n_v*/, int /*S*/, int /*d_conv*/, float /*eps*/,
                                float* /*out*/) { return false; }
    // Optional GPU QSA attention: full causal attention + gate over K/V cache for the current token.
    // q_norm: [n_heads, hd], k_new/v_new: [n_kv, hd], gate_q: [n_heads, hd], keep_mask: [total_tok]
    // (empty => all tokens kept), out_gated: [n_heads * hd] (attn_out * sigmoid(gate_q)).
    virtual bool qsa_attention_step(int /*il*/, std::int64_t /*pos*/,
                                    const float* /*q_norm*/, const float* /*k_new*/,
                                    const float* /*v_new*/, const float* /*gate_q*/,
                                    const std::uint8_t* /*keep_mask*/, std::size_t /*total_tok*/,
                                    int /*n_heads*/, int /*n_kv*/, int /*hd*/,
                                    float* /*out_gated*/) { return false; }
    // Optional GPU hyper-connection mix: computes mixed[embd] and inject[hc] from res_hc[hc*embd].
    virtual bool hc_mix_step(const std::string& /*prefix*/, const float* /*res_hc*/,
                             const float* /*w_norm*/, const float* /*w_down*/,
                             const float* /*w_up*/, bool /*has_inject*/, int /*hc*/, int /*embd*/,
                             int /*hc_lr*/, float /*eps*/, float* /*mixed*/, float* /*inject*/) {
        return false;
    }
    // Optional PLE embedding fetch + linear projections (ple_key + ple_value) on backend;
    // rows are the n_heads n-gram hash row indices. Returns true if handled.
    virtual bool ple_forward_step(int /*il*/, const std::int64_t* /*rows*/, int /*n_heads*/,
                                  int /*head_dim*/, int /*hc_dim*/, int /*embd*/,
                                  float* /*emb*/, float* /*key*/, float* /*value*/) {
        return false;
    }
    // Optional fused MoE layer step: computes router logits, routing bias, expert FFN (BMG-Q4 on
    // GPU), shared expert FFN and gate, and gates both into out[embd]. On device: one sync total.
    // Returns false to fall back to the per-step path.
    virtual bool moe_layer_step(int /*il*/, const float* /*cur*/, int /*embd*/, int /*n_ff*/,
                                int /*n_ff_sh*/, float /*lam*/, int /*prot*/,
                                float* /*out*/) { return false; }

    // v0.9.5 zero-sync QSA layer: HC mix -> Q/K/V/idx projections -> GPU prep/norm/mRoPE/top-k
    // -> GPU QSA attention -> attn_out linear -> HC combine. Leaves `hc_res_dev` updated with
    // ZERO host syncs. Returns false to fall back to the per-step path.
    virtual bool qsa_full_dev_step(int /*il*/, std::int64_t /*pos*/,
                                   const float* /*hc_norm*/,
                                   const float* /*idx_k_norm*/, const float* /*idx_q_norm*/,
                                   const float* /*attn_q_norm*/, const float* /*attn_k_norm*/,
                                   int /*hc*/, int /*embd*/, int /*hc_lr*/,
                                   int /*n_heads*/, int /*n_kv*/, int /*hd*/,
                                   int /*idx_h*/, int /*idx_dim*/, int /*kpool*/, int /*top_k*/,
                                   int /*rope_dim*/, float /*rope_theta*/, float /*eps*/) {
        return false;
    }

    // v0.9.5 GPU PLE full step: runs ple_key/ple_value linears and PLE post-processing
    // (norm/dot/conv/residual add) entirely on device, keeping `res_hc` on GPU (zero sync).
    virtual bool ple_full_dev_step(int /*il*/, const float* /*emb*/,
                                   const float* /*norm_key*/, const float* /*norm_query*/,
                                   const float* /*norm_conv*/, const float* /*conv_w*/,
                                   int /*hc*/, int /*embd*/, int /*n_heads*/, int /*head_dim*/,
                                   float /*eps*/, int /*ngram*/, int /*kern*/,
                                   bool /*first_token*/) {
        return false;
    }

    // v0.9.5 GPU greedy argmax LM head: runs output HC mix + LM head + GPU argmax and
    // transfers only 1 int32 (4 bytes) to host.
    virtual bool output_hc_lm_argmax_dev_step(const float* /*hc_norm*/, int /*hc*/, int /*embd*/,
                                              int /*hc_lr*/, float /*eps*/, int /*vocab*/,
                                              std::int32_t* /*out_token*/) {
        return false;
    }

    // v0.9.5 zero-sync position & rollback hooks.
    virtual void set_token_pos(std::int64_t /*pos*/) {}
    virtual void reset_backend_state() {}
    virtual bool snapshot_recurrent_state() { return false; }
    virtual bool restore_recurrent_state() { return false; }
    virtual bool take_and_clear_moe_miss_flag() { return false; }
    virtual void set_force_safe_moe(bool /*force*/) {}
    // v0.9.5 GPU PLE embedding gather (parallel mmap/dequant without running linears).
    virtual bool ple_gather_emb(const std::int64_t* /*rows*/, int /*n_heads*/, int /*head_dim*/,
                                float* /*emb_out*/) { return false; }
    virtual bool ple_gpu_enabled() const { return false; }

    // v0.9.5 whole-token SYCL command_graph capture/replay hooks.
    // Flow:
    //   1) After at least one eager full-GPU token warms all buffers (mark_graph_buffers_warmed()),
    //      graph_can_capture() returns true.
    //   2) graph_begin_capture(...) starts recording; normal layer loop records kernels;
    //      graph_end_capture() finalizes the executable graph.
    //   3) graph_launch_and_wait(...) executes the graph for the current token inputs and
    //      reports whether any MoE expert was missing (requiring safe rollback + fallback).
    //   4) For subsequent tokens: graph_prepare_token(...) + graph_set_ple_input(...) +
    //      graph_launch_and_wait(...).
    virtual bool graph_enabled() const { return false; }
    virtual bool graph_is_recording() const { return false; }
    virtual bool graph_can_replay(bool /*argmax_mode*/, std::int64_t /*pos*/, float /*lam*/,
                                  int /*prot*/, int /*hc*/, int /*embd*/, int /*hc_lr*/,
                                  int /*vocab*/) const { return false; }
    virtual bool graph_can_capture(std::int64_t /*pos*/, int /*vocab*/) const { return false; }
    virtual bool graph_begin_capture(bool /*argmax_mode*/, float /*lam*/, int /*prot*/,
                                     int /*hc*/, int /*embd*/, int /*hc_lr*/, int /*vocab*/,
                                     std::int64_t /*pos*/) { return false; }
    virtual bool graph_end_capture() { return false; }
    virtual void graph_abort_capture() {}
    virtual bool graph_prepare_token(const float* /*emb*/, int /*hc*/, int /*embd*/,
                                     std::int64_t /*pos*/) { return false; }
    virtual bool graph_set_ple_input(int /*il*/, const float* /*emb*/, std::size_t /*n_floats*/) {
        return false;
    }
    virtual bool graph_launch_and_wait(bool /*argmax_mode*/, bool& had_miss) {
        had_miss = false;
        return false;
    }
    // Split-graph PLE overlap hooks: execute Layer 0..pl-1 on GPU while CPU gathers PLE rows.
    virtual bool ple_overlap_enabled() const { return false; }
    virtual bool graph_split_before_ple(int /*il*/) { return false; }
    virtual bool graph_has_ple_split(bool /*argmax_mode*/) const { return false; }
    virtual bool graph_launch_pre_ple(bool /*argmax_mode*/) { return false; }
    virtual bool graph_launch_post_ple_and_wait(bool /*argmax_mode*/, bool& had_miss) {
        had_miss = false;
        return false;
    }
    virtual bool ple_gather_emb_to_pinned(int /*il*/, const std::int64_t* /*rows*/,
                                          int /*n_heads*/, int /*head_dim*/) { return false; }
    // Ping-pong dual-bank capture hooks (pre-captures opposite bank before first replay).
    virtual bool graph_needs_second_bank_capture(bool /*argmax_mode*/) const { return false; }
    virtual bool graph_begin_second_bank_capture(bool /*argmax_mode*/, float /*lam*/, int /*prot*/,
                                                 int /*hc*/, int /*embd*/, int /*hc_lr*/, int /*vocab*/,
                                                 std::int64_t /*pos*/) { return false; }
    virtual void graph_commit_usage() {}
    virtual void graph_invalidate() {}
    virtual void mark_graph_buffers_warmed() {}
    virtual const float* graph_last_logits(std::size_t* /*n*/) const { return nullptr; }
    virtual std::int32_t graph_last_argmax() const { return -1; }

    // v0.9.7 chunked prefill hooks (batch of M tokens at once on GPU).
    virtual bool prefill_chunk_begin(const std::vector<std::int32_t>& /*tokens*/, std::int64_t /*pos0*/,
                                     int /*M*/, int /*hc*/, int /*embd*/) { return false; }
    virtual bool prefill_chunk_ple(int /*il*/, int /*M*/,
                                   const std::int64_t* /*ple_rows_all*/,
                                   int /*n_heads*/, int /*head_dim*/,
                                   const float* /*norm_k*/, const float* /*norm_q*/,
                                   const float* /*norm_c*/, const float* /*conv_w*/,
                                   int /*hc*/, int /*embd*/, int /*ngram*/, int /*kern*/,
                                   float /*eps*/, bool /*first_token*/) { return false; }
    virtual bool prefill_chunk_gdn(int /*il*/, std::int64_t /*pos0*/, int /*M*/,
                                   const float* /*hc_norm*/, const float* /*conv_w*/,
                                   const float* /*dt*/, const float* /*a*/,
                                   const float* /*ssm_norm*/, int /*hc*/, int /*embd*/,
                                   int /*hc_lr*/, int /*n_k*/, int /*n_v*/, int /*S*/,
                                   int /*d_conv*/, float /*eps*/) { return false; }
    virtual bool prefill_chunk_qsa(int /*il*/, std::int64_t /*pos0*/, int /*M*/,
                                   const float* /*hc_norm*/, const float* /*idx_k_norm*/,
                                   const float* /*idx_q_norm*/, const float* /*attn_q_norm*/,
                                   const float* /*attn_k_norm*/, int /*hc*/, int /*embd*/,
                                   int /*hc_lr*/, int /*n_heads*/, int /*n_kv*/, int /*hd*/,
                                   int /*idx_h*/, int /*idx_dim*/, int /*kpool*/, int /*top_k*/,
                                   int /*rope_dim*/, float /*rope_theta*/, float /*eps*/) { return false; }
    virtual bool prefill_chunk_moe(int /*il*/, int /*M*/, const float* /*hc_ffn_norm*/,
                                   float /*lam*/, int /*prot*/) { return false; }
    virtual bool prefill_chunk_end(int /*M*/, int /*hc*/, int /*embd*/, int /*hc_lr*/,
                                   float /*eps*/, int /*vocab*/,
                                   std::vector<float>& /*last_logits*/) { return false; }

    // v0.9.8 Layer-Major full-prompt prefill hooks (each non-VRAM expert loaded once per layer).
    virtual bool prefill_full_begin(const std::vector<std::int32_t>& /*tokens*/, std::int64_t /*pos0*/,
                                    int /*N*/, int /*hc*/, int /*embd*/) { return false; }
    virtual bool prefill_full_set_slice(int /*t0*/, int /*M*/, int /*hc*/, int /*embd*/) { return false; }
    virtual bool prefill_full_layer_moe(int /*il*/, int /*N*/, const float* /*hc_ffn_norm*/,
                                        float /*lam*/, int /*prot*/) { return false; }
    virtual bool prefill_full_end(int /*N*/, int /*hc*/, int /*embd*/,
                                  std::vector<float>& /*last_logits*/) { return false; }

    // Telemetry & internal sub-profiling (zero overhead when subprofile_enabled() == false).
    virtual void get_stats(Qwen4BackendStats& /*out*/) const {}
    virtual bool subprofile_enabled() const { return false; }
    virtual void get_subprofile(Qwen4Subprofile& /*out*/) const {}
    virtual void reset_subprofile() {}
    virtual void add_ple_rows_ms(double /*ms*/) {}
    virtual void add_prefill_lm_ms(double /*ms*/) {}
    virtual void add_prefill_ple_rows_ms(double /*ms*/) {}
    virtual void add_prefill_wall_ms(double /*ms*/) {}
    virtual void drain_promotions() {}

    // Phase D (v1.0.5): Native blk.40 MTP & low-M speculative verify hooks.
    virtual bool has_mtp() const { return false; }
    virtual int spec_mode() const { return 0; }
    virtual int spec_draft_k() const { return 2; }
    virtual std::int64_t mtp_kv_len() const { return 0; }
    virtual bool mtp_prefill_catchup(const std::vector<std::int32_t>& /*tokens*/,
                                     std::int64_t /*pos0*/, int /*N*/) { return false; }
    virtual bool mtp_draft_step(const std::vector<std::int32_t>& /*catchup_tokens*/,
                                int /*n_catchup_from_verify*/,
                                std::int32_t /*draft_in_tok*/,
                                std::int64_t /*pos0*/,
                                bool /*use_last_mtp_h*/,
                                bool /*want_logits*/,
                                std::int32_t& /*out_tok*/,
                                std::vector<float>* /*out_logits*/) { return false; }
    virtual bool verify_trunk_batch(const std::vector<std::int32_t>& /*tokens*/,
                                    std::int64_t /*pos0*/,
                                    const std::vector<std::int64_t>& /*ple_rows_all*/,
                                    bool /*want_argmax*/,
                                    std::vector<std::int32_t>& /*out_argmax*/,
                                    std::vector<float>* /*out_logits*/) { return false; }
    virtual bool verify_commit_accept(int /*accepted_idx*/, int /*M*/, std::int64_t /*pos0*/) {
        return false;
    }
    virtual void mtp_sync_last_trunk_h(std::int64_t /*pos*/) {}
    virtual void mtp_reset_state() {}

    // Track C (DFlash-2 / Sagittarius-A): draft block + target tap ingest.
    // Loads drafter from `gguf_path` when BATTLEMAGE_SPEC_MODE=4 and enabled.
    virtual void init_dflash(const Model* /*model*/, const std::string& /*gguf_path*/) {}
    virtual void dflash_reset_state() {}
    virtual bool has_dflash() const { return false; }
    virtual bool exl3_active() const { return false; }
    // Stage 1: after prefill/verify tokens are committed at positions pos0..pos0+N-1,
    // compute context K/V from the captured target taps and write into the ring.
    virtual bool dflash_ingest_taps(int /*pos0*/, int /*N*/) { return false; }
    // Stage 2: draft `k` tokens after `anchor_pos` using `anchor_tok`; returns token ids.
    virtual void dflash_observe_tokens(const std::int32_t* /*tokens*/, std::size_t /*count*/) {}
    virtual bool dflash_draft_tokens(std::int64_t /*anchor_pos*/, std::int32_t /*anchor_tok*/,
                                     int /*k*/, std::vector<std::int32_t>& /*out_drafts*/,
                                     float /*temperature*/ = 0.0f, float /*top_p*/ = 1.0f,
                                     int /*top_k*/ = 0, std::uint64_t /*seed*/ = 42,
                                     std::vector<std::vector<std::pair<std::int32_t, float>>>* /*out_q_sparse*/ = nullptr) {
        return false;
    }
    virtual bool dflash_verify_commit(std::int64_t /*pos0*/, int /*n_total*/) { return false; }
    // Internal tap-capture state captured in verify/ingest paths.
    struct DFlashTap {};
    virtual void set_dflash_tap_capture(bool /*on*/) {}
};

// Complete CPU reference implementation for Qwen4 (qwen4exp) inference:
//   - Hyper-Connections (4-stream residuals, grouped RMSNorm, low-rank mix + inject)
//   - Gated DeltaNet linear attention (depthwise conv1d, L2 norm, recurrent delta rule, gated output norm)
//   - Qwen Sparse Attention (QSA): k-pooled lightning indexer + top-k block selection + GQA with output gate
//   - PLE (per-layer n-gram hash embeddings + dilated depthwise conv)
//   - Mixture-of-Experts FFN (256 routed top-8 + shared expert with sigmoid gate)
//   - Partial interleaved mRoPE (NEOX pairs on first rope_dim dims) for Q/K and indexer
// Supports incremental token-by-token forward with per-sequence recurrent/KV/PLE state.
class Qwen4CpuEngine {
public:
    Qwen4CpuEngine();
    ~Qwen4CpuEngine();

    // Prepare from a loaded Model (must have is_qwen4() == true).
    bool init(const Model* model);

    // Reset all recurrent/KV/PLE state for a sequence id (starts a fresh conversation).
    void reset_sequence(int seq_id = 0);

    // Run forward on `tokens` (appended to the sequence's history).
    // Outputs last-token logits [vocab_size]; optionally all-token logits [tokens.size() * vocab].
    bool forward(const std::vector<std::int32_t>& tokens,
                 std::vector<float>& last_logits,
                 int seq_id = 0,
                 std::vector<float>* all_logits = nullptr,
                 bool verbose = false);

    // Single-token forward that returns greedy argmax token directly when GPU argmax is
    // available (avoids 1 MB logits D2H). Falls back to full logits + CPU argmax otherwise.
    bool forward_token_argmax(int seq_id, std::int32_t token,
                              std::span<float> logits, std::int32_t& out_token);

    // Single-token forward core; when `argmax_out` is non-null and `skip_logits` is true,
    // attempts GPU argmax LM head to avoid downloading all vocab logits.
    bool forward_token_impl(int seq_id, std::int32_t token, std::vector<float>& logits,
                            bool verbose, std::int32_t* argmax_out);

    // v0.9.7 chunked GPU prefill path: processes tokens in chunks via W4A8 XMX.
    // If chunk_size <= 0, reads BATTLEMAGE_PREFILL_CHUNK (default 512).
    bool forward_prefill_chunked(int seq_id, const std::vector<std::int32_t>& tokens,
                                 std::vector<float>& last_logits, int chunk_size = 0,
                                 bool compute_logits = true);
    bool forward_prefill_only(int seq_id, const std::vector<std::int32_t>& tokens);

    const Qwen4Config& config() const { return cfg_; }
    void set_linear_backend(Qwen4LinearBackend* backend);
    bool has_backend() const { return backend_ != nullptr; }
    void get_backend_stats(Qwen4BackendStats& out) const;
    void get_backend_subprofile(Qwen4Subprofile& out) const;
    void reset_backend_subprofile();
    void drain_backend_promotions();

    // Phase D (v1.0.5): Native blk.40 MTP & speculative verification helpers.
    bool has_mtp() const;
    int spec_mode() const;
    int spec_draft_k() const;
    std::int64_t mtp_kv_len() const;
    bool mtp_draft_step(const std::vector<std::int32_t>& catchup_tokens,
                        int n_catchup_from_verify,
                        std::int32_t draft_in_tok,
                        std::int64_t pos0,
                        bool use_last_mtp_h,
                        bool want_logits,
                        std::int32_t& out_tok,
                        std::vector<float>* out_logits);
    bool forward_verify_batch(int seq_id,
                              const std::vector<std::int32_t>& tokens,
                              bool want_argmax,
                              std::vector<std::int32_t>& out_argmax,
                              std::vector<float>* out_logits);
    bool commit_verify_accept(int seq_id,
                              const std::vector<std::int32_t>& tokens,
                              int accepted_idx);
    bool has_dflash() const;
    void dflash_observe_tokens(const std::int32_t* tokens, std::size_t count);
    bool dflash_draft_tokens(std::int64_t anchor_pos, std::int32_t anchor_tok,
                             int k, std::vector<std::int32_t>& out_drafts,
                             float temperature = 0.0f, float top_p = 1.0f,
                             int top_k = 0, std::uint64_t seed = 42,
                             std::vector<std::vector<std::pair<std::int32_t, float>>>* out_q_sparse = nullptr);
    void dflash_reset_state();

private:
    struct LayerWeights;
    struct SeqState {
        std::int64_t num_tokens = 0;
        std::vector<std::int32_t> prev_tokens; // last ple_ngram_size-1 tokens
        std::vector<std::vector<float>> ssm_state;  // [n_v_heads * hv * hv]
        std::vector<std::vector<float>> conv_hist;  // [(dconv-1) * conv_channels]
        std::vector<std::vector<float>> k_cache;    // [T * kv_dim]
        std::vector<std::vector<float>> v_cache;    // [T * kv_dim]
        std::vector<std::vector<float>> idx_raw;    // [T * idx_dim]
        std::vector<std::vector<float>> idx_pooled; // [n_blocks * idx_dim]
        std::vector<std::vector<std::vector<float>>> ple_hist; // per layer: ring of hist vectors
    };

    bool load_layer(int il, LayerWeights& lw, bool verbose) const;
    bool forward_token(int seq_id, std::int32_t token, std::vector<float>& logits, bool verbose);

    void hc_mix(const std::vector<float>& res_hc,
                const std::vector<float>& w_norm,
                const std::vector<float>& w_down,
                const std::vector<float>& w_up,
                const std::string& prefix,
                std::vector<float>& mixed,
                std::vector<float>& inject,
                bool has_inject,
                int hc, int embd, float eps) const;

    void hc_combine(std::vector<float>& res_hc,
                    const std::vector<float>& block_out,
                    const std::vector<float>& inject,
                    int hc, int embd) const;

    static void apply_imrope_head(float* x, int head_dim, int rope_dim,
                                  float freq_base, double pos);

    void linear_attn_layer(const LayerWeights& lw, SeqState& st, int il,
                           const float* cur, std::vector<float>& out) const;
    void full_attn_layer(const LayerWeights& lw, SeqState& st, int il,
                         const float* cur, std::int64_t pos, std::vector<float>& out) const;
    void moe_ffn_layer(const LayerWeights& lw, int il, const float* cur,
                       std::vector<float>& out) const;
    void ple_layer(const LayerWeights& lw, SeqState& st, int il,
                   std::int32_t token, std::vector<float>& res_hc) const;
    void compute_ple_rows(const SeqState& st, std::int32_t token,
                          std::vector<std::int64_t>& rows) const;

    SeqState& ensure_seq(int seq_id);

    const Model* model_ = nullptr;
    Qwen4Config cfg_;
    Qwen4LinearBackend* backend_ = nullptr;
    mutable std::vector<std::unique_ptr<LayerWeights>> layers_;
    mutable std::vector<float> head_hc_norm_, head_hc_up_, head_hc_down_;
    mutable bool head_hc_loaded_ = false;
    std::map<int, SeqState> seqs_;
    // Cached runtime env knobs (parsed once in init()).
    float moe_lam_ = 0.0f;
    int moe_prot_ = 5;
    bool timing_enabled_ = false;
    bool use_gpu_argmax_ = true;
    int graph_cooldown_ = 0; // adaptive hysteresis: eager tokens left after a graph miss
    std::vector<std::int64_t> ple_rows_scratch_;
};

} // namespace battlemage
