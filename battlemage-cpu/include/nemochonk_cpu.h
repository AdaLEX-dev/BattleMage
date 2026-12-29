#pragma once

#include <cstddef>
#include <vector>

namespace battlemage::nemochonk {

// FP32 CPU reference primitives for the NemoChonk / BattleTendency architecture.
// These are deliberately simple, scalar implementations used as the source of truth
// for unit tests and as the fallback parity target for SYCL/XMX kernels.
// All matrix weights are row-major [out_features, in_features] (F.linear convention).

void rms_norm_rows(const float* x, const float* weight, float* out, int rows, int dim, float eps);
void layer_norm_rows(const float* x, const float* weight, const float* bias, float* out, int rows, int dim, float eps);

// Non-gated clamped ReLU^2: relu(c * tanh(x / c))^2, c = clamp_scale (16.0 upstream).
void clamped_relu2(const float* x, float* out, std::size_t n, float clamp_scale = 16.0f);

// y[out_dim] = W[out_dim, in_dim] * x[in_dim] + (bias ? bias[out_dim] : 0).
void linear(const float* x, const float* w, const float* bias, float* y, int in_dim, int out_dim);

// Wide residual (static-logit 3-stream residual):
//   read:  r = sum_s sigmoid(read_logit[s]) * R[s]; out = rmsnorm(r, norm_w, eps)
//   write: w_s = 2*sigmoid(write_logit[s]); a_s = 1 - max_forget*sigmoid(-retention_logit[s]);
//          out_s = a_s * R_s + w_s * update
// R/out are [streams, dim].
void wide_residual_read(const float* R, const float* read_logit, const float* norm_w, float* out,
                        int streams, int dim, float eps);
void wide_residual_write(const float* R, const float* update, const float* write_logit,
                         const float* retention_logit, float* out, int streams, int dim,
                         float max_forget);

// Dense non-gated clamped-ReLU^2 MLP: out = W2 * clamped_relu2(W1 * x), no bias.
// w1: [hidden, dim], w2: [dim, hidden].
void clamped_relu2_mlp(const float* x, const float* w1, const float* w2, float* out,
                       int dim, int hidden, float clamp_scale = 16.0f);

// ---- Shortcut latent MoE ----

struct MoeRoute {
    std::vector<int> ids;          // selected expert ids (length top_k)
    std::vector<float> weights;    // normalized sigmoid scores * routed_scale (length top_k)
};

// Router reference: logits[E] -> scores = sigmoid(logits); keys = scores + bias;
// stable top-k by key (ties prefer lower expert id); weights = score/sum(scores)*routed_scale.
MoeRoute moe_route(const float* logits, const float* bias, int n_experts, int top_k, float routed_scale);

// Same, computing logits = gate_w[E, dim] * x[dim] (no gate bias upstream).
MoeRoute moe_route_from_x(const float* x, const float* gate_w, const float* bias,
                          int dim, int n_experts, int top_k, float routed_scale);

// All pointers are views into one MoE block's weights:
//   gate_w:       [n_experts, dim]
//   router_bias:  [n_experts]
//   down_w:       [latent, dim]
//   latent_norm_w:[latent]
//   up_w:         [dim, latent]
//   expert_w1:    [n_experts, expert_hidden, latent]
//   expert_w2:    [n_experts, latent, expert_hidden]
//   shared_w1:    [shared_hidden, dim]
//   shared_w2:    [dim, shared_hidden]
// x_routed is the pre-mixer shortcut read (drives router + latent down/expert/up path);
// x_shared is the FFN-site read (drives the dense shared clamped-ReLU^2 expert).
// out[dim] = up(latent_rmsnorm(combine(experts(down(x_routed))))) + shared(x_shared).
struct ShortcutLatentMoeWeights {
    const float* gate_w = nullptr;
    const float* router_bias = nullptr;
    const float* down_w = nullptr;
    const float* latent_norm_w = nullptr;
    const float* up_w = nullptr;
    const float* expert_w1 = nullptr;
    const float* expert_w2 = nullptr;
    const float* shared_w1 = nullptr;
    const float* shared_w2 = nullptr;
    int dim = 0;
    int latent = 0;
    int expert_hidden = 0;
    int shared_hidden = 0;
    int n_experts = 0;
    int top_k = 0;
    float routed_scale = 1.0f;
    float clamp_scale = 16.0f;
    float norm_eps = 1e-5f;
};

void shortcut_latent_moe(const float* x_routed, const float* x_shared,
                         const ShortcutLatentMoeWeights& w, float* out,
                         MoeRoute* route_out = nullptr);

// ---- GDP-3 linear attention mixer ----

// Persistent state for one GDP layer: FP32 S [heads, dv, dk] and causal conv history
// [C, conv_kernel-1] holding the most recent raw qkv projections (oldest first).
struct GdpMixerState {
    int heads = 0;
    int dv = 0;
    int dk = 0;
    int num_householder = 0;
    int conv_kernel = 0;
    std::vector<float> state;      // [heads, dv, dk]
    std::vector<float> conv_state; // [C, conv_kernel-1]

    static GdpMixerState make(int heads, int dv, int dk, int num_householder, int conv_kernel);
};

// g[h] = -exp(a_log[h]) * softplus(decay_raw[h] + dt_bias[h])  (optional clamp_min(lower_bound))
// beta[h, kh] = sigmoid(beta_raw[h, kh]); decay_raw is decay_beta[0:H], beta_raw is decay_beta[H:H+H*K].
void gdp_decay_beta(const float* decay_beta_raw, const float* a_log, const float* dt_bias,
                    float* g, float* beta, int heads, int num_householder,
                    bool has_decay_lower_bound = false, float decay_lower_bound = 0.0f);

// One token through the projected GDP mixer (all projections already applied by caller):
//   qkv_gate:  [C + heads*dv], C = heads*dk*(1+kh) + heads*kh*dv
//              layout: q[heads,dk] | k[heads,kh,dk] | v[heads,kh,dv] | gate_z[heads,dv]
//   decay_beta:[heads + heads*kh] raw w_decay / w_beta projections
//   a_log, dt_bias: [heads]
//   conv_w:    [C, conv_kernel] (cat q/k/v conv weights)
//   o_norm:    [heads*dv] grouped RMSNorm weight (groups of dv)
//   out:       [heads*dv] = grouped_rmsnorm(silu(gate_z) * (S @ q), o_norm)
// The state S is decayed once by exp(g) before all kh Householder updates; each update uses an
// L2-normalized key (eps=1e-6) and q is L2-normalized then scaled by dk^-0.5.
void gdp_mixer_step(const float* qkv_gate, const float* decay_beta, const float* a_log,
                    const float* dt_bias, const float* conv_w, const float* o_norm,
                    float* out, GdpMixerState& state, float eps = 1e-5f,
                    bool has_decay_lower_bound = false, float decay_lower_bound = 0.0f);

// ---- DSA indexer + sparse MQA (FP32 reference, no FP8 cache quantization) ----

// DSA scores for one query: score[n] = (1/sqrt(H*D)) * sum_h weights[h] * relu(q_h . k_n).
// q: [H, D], keys: [n_keys, D], weights: [H].
void dsa_scores_f32(const float* q, const float* weights, const float* keys,
                    int n_keys, int n_heads, int head_dim, float* out_scores);

// Deterministic top-k of the DSA scores (descending, ties prefer lower key position).
// Returns min(topk, n_keys) indices.
void dsa_topk_indices(const float* q, const float* weights, const float* keys,
                      int n_keys, int n_heads, int head_dim, int topk,
                      std::vector<int>& out_indices);

// Sparse multi-query attention (1 KV head, NoPE):
//   q: [n_heads, head_dim]; k/v: [n_keys, head_dim]; indices: selected key positions.
//   out[h] = sum_j softmax_j(q_h . k_idx / sqrt(head_dim)) * v_idx.
// Negative or out-of-range indices are skipped; with no valid keys the output is zero.
void sparse_mqa_attention(const float* q, const float* k, const float* v, int n_keys,
                          const int* indices, int n_indices, float* out,
                          int n_heads, int head_dim);

// Gated grouped RMSNorm used by the GDP output: norm each group of group_size, scale by
// weight[h*group_size + d], multiply by SiLU(gate).
void gated_grouped_rmsnorm(const float* x, const float* gate, const float* weight, float* out,
                           int n_groups, int group_size, float eps);

} // namespace battlemage::nemochonk
