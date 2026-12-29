#pragma once

#include "qwen4_cpu.h"

#include <cstddef>
#include <memory>
#include <string>

namespace battlemage {

class Model;

// GPU (Intel Arc Battlemage SYCL) acceleration backend for Qwen4 linear projections.
// - Non-expert weights: resident in VRAM as BMG-Q4 (group-32), using XMX/GEMV kernels.
// - Routed MoE experts: transcoded to BMG-Q4 slots in a VRAM arena and executed with
//   kernel_moe_bmg_q4_f16. Uncached experts run on CPU via AVX2 Q8_K fused GEMV from a
//   host RAM slice cache while background promotion fills VRAM slots.
// - Supports a device-resident 4-stream residual (`res_hc`) pipeline with pinned USM staging.
class Qwen4GpuBackend final : public Qwen4LinearBackend {
public:
    Qwen4GpuBackend();
    ~Qwen4GpuBackend() override;

    // Build resident weights from `model`, reserve up to `expert_cache_mb` VRAM for expert slots
    // (or auto-sized via DXGI against `target_ctx` when BATTLEMAGE_DXGI_ARENA != 0).
    bool init(const Model* model, std::size_t expert_cache_mb = 8192, bool verbose = true,
              std::size_t target_ctx = 0);

    bool has_weight(const std::string& name) const override;
    bool has_experts() const override { return true; }
    bool is_expert_resident(int il, int ex) const override;

    bool begin_token_res_hc(const float* emb, int hc, int embd) override;
    bool upload_res_hc(const float* res_hc, int hc, int embd) override;
    bool download_res_hc(float* res_hc, int hc, int embd) override;
    bool gdn_hc_dev_step(int il, std::int64_t pos, const float* hc_norm,
                         const float* conv_w, const float* dt, const float* a,
                         const float* ssm_norm, int hc, int embd, int hc_lr,
                         int n_k, int n_v, int S, int d_conv, float eps) override;
    bool qsa_hc_proj_dev_step(int il, const float* hc_norm, int hc, int embd,
                              int hc_lr, float eps,
                              float* idx_kraw, int idx_dim,
                              float* idx_q, int idx_q_dim,
                              float* qgate, int qg_dim,
                              float* kcur, int kv_dim,
                              float* vcur, int v_dim) override;
    bool qsa_attn_out_combine_dev_step(int il, std::int64_t pos,
                                       const float* q_norm, const float* k_new,
                                       const float* v_new, const float* gate_q,
                                       const std::uint8_t* keep_mask,
                                       std::size_t total_tok, int n_heads,
                                       int n_kv, int hd, int hc, int embd) override;
    bool moe_hc_dev_step(int il, const float* hc_norm, int hc, int embd,
                         int hc_lr, float eps, int n_ff, int n_ff_sh,
                         float lam, int prot) override;
    bool qsa_full_dev_step(int il, std::int64_t pos, const float* hc_norm,
                           const float* idx_k_norm, const float* idx_q_norm,
                           const float* attn_q_norm, const float* attn_k_norm,
                           int hc, int embd, int hc_lr,
                           int n_heads, int n_kv, int hd,
                           int idx_h, int idx_dim, int kpool, int top_k,
                           int rope_dim, float rope_theta, float eps) override;
    bool ple_full_dev_step(int il, const float* emb,
                           const float* norm_key, const float* norm_query,
                           const float* norm_conv, const float* conv_w,
                           int hc, int embd, int n_heads, int head_dim,
                           float eps, int ngram, int kern,
                           bool first_token) override;
    bool output_hc_lm_argmax_dev_step(const float* hc_norm, int hc, int embd,
                                      int hc_lr, float eps, int vocab,
                                      std::int32_t* out_token) override;
    bool output_hc_lm_dev_step(const float* hc_norm, int hc, int embd,
                               int hc_lr, float eps, int vocab,
                               float* logits_out) override;
    void set_token_pos(std::int64_t pos) override;
    void reset_backend_state() override;
    bool snapshot_recurrent_state() override;
    bool restore_recurrent_state() override;
    bool take_and_clear_moe_miss_flag() override;
    void set_force_safe_moe(bool force) override;
    bool ple_gather_emb(const std::int64_t* rows, int n_heads, int head_dim,
                        float* emb_out) override;
    bool ple_gpu_enabled() const override;
    bool graph_enabled() const override;
    bool graph_is_recording() const override;
    bool graph_can_replay(bool argmax_mode, std::int64_t pos, float lam, int prot,
                          int hc, int embd, int hc_lr, int vocab) const override;
    bool graph_can_capture(std::int64_t pos, int vocab) const override;
    bool graph_begin_capture(bool argmax_mode, float lam, int prot, int hc, int embd,
                             int hc_lr, int vocab, std::int64_t pos) override;
    bool graph_end_capture() override;
    void graph_abort_capture() override;
    bool graph_prepare_token(const float* emb, int hc, int embd, std::int64_t pos) override;
    bool graph_set_ple_input(int il, const float* emb, std::size_t n_floats) override;
    bool graph_launch_and_wait(bool argmax_mode, bool& had_miss) override;
    bool ple_overlap_enabled() const override;
    bool graph_split_before_ple(int il) override;
    bool graph_has_ple_split(bool argmax_mode) const override;
    bool graph_launch_pre_ple(bool argmax_mode) override;
    bool graph_launch_post_ple_and_wait(bool argmax_mode, bool& had_miss) override;
    bool ple_gather_emb_to_pinned(int il, const std::int64_t* rows,
                                  int n_heads, int head_dim) override;
    bool graph_needs_second_bank_capture(bool argmax_mode) const override;
    bool graph_begin_second_bank_capture(bool argmax_mode, float lam, int prot, int hc, int embd,
                                         int hc_lr, int vocab, std::int64_t pos) override;
    void graph_commit_usage() override;
    void graph_invalidate() override;
    void mark_graph_buffers_warmed() override;
    const float* graph_last_logits(std::size_t* n) const override;
    std::int32_t graph_last_argmax() const override;

    bool gdn_layer_step(int il, std::int64_t pos, const float* cur, const float* conv_w,
                        const float* dt, const float* a, const float* ssm_norm,
                        int embd, int n_k, int n_v, int S, int d_conv, float eps,
                        float* out) override;
    bool qsa_attention_step(int il, std::int64_t pos, const float* q_norm,
                            const float* k_new, const float* v_new, const float* gate_q,
                            const std::uint8_t* keep_mask, std::size_t total_tok,
                            int n_heads, int n_kv, int hd, float* out_gated) override;
    bool hc_mix_step(const std::string& prefix, const float* res_hc,
                     const float* w_norm, const float* w_down, const float* w_up,
                     bool has_inject, int hc, int embd, int hc_lr, float eps,
                     float* mixed, float* inject) override;
    bool ple_forward_step(int il, const std::int64_t* rows, int n_heads, int head_dim,
                          int hc_dim, int embd, float* emb, float* key, float* value) override;
    bool moe_layer_step(int il, const float* cur, int embd, int n_ff, int n_ff_sh,
                        float lam, int prot, float* out) override;
    double take_batch_ms() override;
    std::size_t take_batch_calls() override;
    double take_moe_ms() override;
    std::size_t take_moe_syncs() override;
    void prefetch_experts(const std::vector<std::tuple<int,int,int>>& items) override;
    bool run_batch(const std::vector<Qwen4LinearJob>& jobs) override;
    bool expert_ffn_layer(int il, const std::vector<int>& experts,
                          const std::vector<float>& weights, const float* x,
                          float* acc_out, int embd, int n_ff) override;

    void get_stats(Qwen4BackendStats& out) const override;
    bool subprofile_enabled() const override;
    void get_subprofile(Qwen4Subprofile& out) const override;
    void reset_subprofile() override;
    void add_ple_rows_ms(double ms) override;
    void add_prefill_lm_ms(double ms) override;
    void add_prefill_ple_rows_ms(double ms) override;
    void add_prefill_wall_ms(double ms) override;
    void drain_promotions() override;

    bool prefill_chunk_begin(const std::vector<std::int32_t>& tokens, std::int64_t pos0,
                             int M, int hc, int embd) override;
    bool prefill_chunk_ple(int il, int M,
                           const std::int64_t* ple_rows_all,
                           int n_heads, int head_dim,
                           const float* norm_k, const float* norm_q,
                           const float* norm_c, const float* conv_w,
                           int hc, int embd, int ngram, int kern,
                           float eps, bool first_token) override;
    bool prefill_chunk_gdn(int il, std::int64_t pos0, int M,
                           const float* hc_norm, const float* conv_w,
                           const float* dt, const float* a,
                           const float* ssm_norm, int hc, int embd,
                           int hc_lr, int n_k, int n_v, int S,
                           int d_conv, float eps) override;
    bool prefill_chunk_qsa(int il, std::int64_t pos0, int M,
                           const float* hc_norm, const float* idx_k_norm,
                           const float* idx_q_norm, const float* attn_q_norm,
                           const float* attn_k_norm, int hc, int embd,
                           int hc_lr, int n_heads, int n_kv, int hd,
                           int idx_h, int idx_dim, int kpool, int top_k,
                           int rope_dim, float rope_theta, float eps) override;
    bool prefill_chunk_moe(int il, int M, const float* hc_ffn_norm, float lam, int prot) override;
    bool prefill_chunk_end(int M, int hc, int embd, int hc_lr,
                           float eps, int vocab,
                           std::vector<float>& last_logits) override;
    bool prefill_full_begin(const std::vector<std::int32_t>& tokens, std::int64_t pos0,
                            int N, int hc, int embd) override;
    bool prefill_full_set_slice(int t0, int M, int hc, int embd) override;
    bool prefill_full_layer_moe(int il, int N, const float* hc_ffn_norm, float lam, int prot) override;
    bool prefill_full_end(int N, int hc, int embd, std::vector<float>& last_logits) override;

    // Phase D (v1.0.5): Native blk.40 MTP & low-M speculative verify.
    bool has_mtp() const override;
    int spec_mode() const override;
    int spec_draft_k() const override;
    std::int64_t mtp_kv_len() const override;
    bool mtp_prefill_catchup(const std::vector<std::int32_t>& tokens,
                             std::int64_t pos0, int N) override;
    bool mtp_draft_step(const std::vector<std::int32_t>& catchup_tokens,
                        int n_catchup_from_verify,
                        std::int32_t draft_in_tok,
                        std::int64_t pos0,
                        bool use_last_mtp_h,
                        bool want_logits,
                        std::int32_t& out_tok,
                        std::vector<float>* out_logits) override;
    bool verify_trunk_batch(const std::vector<std::int32_t>& tokens,
                            std::int64_t pos0,
                            const std::vector<std::int64_t>& ple_rows_all,
                            bool want_argmax,
                            std::vector<std::int32_t>& out_argmax,
                            std::vector<float>* out_logits) override;
    bool verify_commit_accept(int accepted_idx, int M, std::int64_t pos0) override;
    void mtp_sync_last_trunk_h(std::int64_t pos) override;
    void mtp_reset_state() override;

    // Track C: DFlash-2 (Sagittarius-A) drafter backend hooks.
    void init_dflash(const Model* model, const std::string& gguf_path) override;
    void dflash_reset_state() override;
    bool has_dflash() const override;
    bool exl3_active() const override;
    bool dflash_ingest_taps(int pos0, int N) override;
    void dflash_observe_tokens(const std::int32_t* tokens, std::size_t count) override;
    bool dflash_draft_tokens(std::int64_t anchor_pos, std::int32_t anchor_tok,
                             int k, std::vector<std::int32_t>& out_drafts,
                             float temperature = 0.0f, float top_p = 1.0f,
                             int top_k = 0, std::uint64_t seed = 42,
                             std::vector<std::vector<std::pair<std::int32_t, float>>>* out_q_sparse = nullptr) override;

    std::size_t resident_bytes() const;
    std::size_t expert_cache_bytes() const;
    std::size_t expert_misses() const;
    std::size_t expert_hits() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace battlemage
