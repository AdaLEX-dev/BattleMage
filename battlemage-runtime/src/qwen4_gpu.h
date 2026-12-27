#pragma once

#include "qwen4_cpu.h"

#include <cstddef>
#include <memory>
#include <string>

namespace battlemage {

class Model;

// GPU (Intel Arc Battlemage SYCL) acceleration backend for Qwen4 linear projections.
// - Non-expert weights: resident in VRAM as BMG-Q4 (group-32), using XMX/GEMV kernels.
// - Routed MoE experts: raw GGUF quantized slices (Q4_K/Q5_K/Q6_K/IQ4_XS) copied directly into
//   a VRAM slot pool (no transcode) and executed with a native-quant MoE kernel
//   (kernel_moe_native_f16). Uncached experts run on CPU via AVX2 Q8_K fused GEMV from a
//   host RAM slice cache.
class Qwen4GpuBackend final : public Qwen4LinearBackend {
public:
    Qwen4GpuBackend();
    ~Qwen4GpuBackend() override;

    // Build resident weights from `model`, reserve `expert_cache_mb` VRAM for raw expert slots.
    bool init(const Model* model, std::size_t expert_cache_mb = 8192, bool verbose = true);

    bool has_weight(const std::string& name) const override;
    bool has_experts() const override { return true; }
    bool is_expert_resident(int il, int ex) const override;
    bool gdn_tail_step(int il, std::int64_t pos, const float* qn, const float* kn,
                       const float* v, const float* z_raw, const float* gate, const float* beta,
                       const float* ssm_norm, int n_v, int n_k, int S, int embd, float eps,
                       float* out) override;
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

    std::size_t resident_bytes() const;
    std::size_t expert_cache_bytes() const;
    std::size_t expert_misses() const;
    std::size_t expert_hits() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace battlemage
