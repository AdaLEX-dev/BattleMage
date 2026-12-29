#include "nemochonk_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

namespace battlemage::nemochonk {

namespace {

inline float sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

inline float silu(float x) { return x * sigmoid(x); }

inline float softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

float dot_f32(const float* a, const float* b, int n) {
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

}  // namespace

void rms_norm_rows(const float* x, const float* weight, float* out, int rows, int dim, float eps) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * static_cast<std::size_t>(dim);
        float* yr = out + static_cast<std::size_t>(r) * static_cast<std::size_t>(dim);
        float ss = 0.0f;
        for (int i = 0; i < dim; ++i) ss += xr[i] * xr[i];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
        for (int i = 0; i < dim; ++i) {
            const float w = weight ? weight[i] : 1.0f;
            yr[i] = xr[i] * inv * w;
        }
    }
}

void layer_norm_rows(const float* x, const float* weight, const float* bias, float* out,
                     int rows, int dim, float eps) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * static_cast<std::size_t>(dim);
        float* yr = out + static_cast<std::size_t>(r) * static_cast<std::size_t>(dim);
        float mean = 0.0f;
        for (int i = 0; i < dim; ++i) mean += xr[i];
        mean /= static_cast<float>(dim);
        float var = 0.0f;
        for (int i = 0; i < dim; ++i) {
            const float d = xr[i] - mean;
            var += d * d;
        }
        var /= static_cast<float>(dim);
        const float inv = 1.0f / std::sqrt(var + eps);
        for (int i = 0; i < dim; ++i) {
            const float w = weight ? weight[i] : 1.0f;
            const float b = bias ? bias[i] : 0.0f;
            yr[i] = (xr[i] - mean) * inv * w + b;
        }
    }
}

void clamped_relu2(const float* x, float* out, std::size_t n, float clamp_scale) {
    const float c = clamp_scale;
    const float inv_c = 1.0f / c;
    for (std::size_t i = 0; i < n; ++i) {
        const float clamped = c * std::tanh(x[i] * inv_c);
        const float r = clamped > 0.0f ? clamped : 0.0f;
        out[i] = r * r;
    }
}

void linear(const float* x, const float* w, const float* bias, float* y, int in_dim, int out_dim) {
    for (int o = 0; o < out_dim; ++o) {
        const float* wo = w + static_cast<std::size_t>(o) * static_cast<std::size_t>(in_dim);
        float acc = bias ? bias[o] : 0.0f;
        for (int i = 0; i < in_dim; ++i) acc += wo[i] * x[i];
        y[o] = acc;
    }
}

void wide_residual_read(const float* R, const float* read_logit, const float* norm_w, float* out,
                        int streams, int dim, float eps) {
    std::vector<float> mix(static_cast<std::size_t>(dim), 0.0f);
    for (int s = 0; s < streams; ++s) {
        const float factor = sigmoid(read_logit[s]);
        const float* rs = R + static_cast<std::size_t>(s) * static_cast<std::size_t>(dim);
        for (int i = 0; i < dim; ++i) mix[static_cast<std::size_t>(i)] += factor * rs[i];
    }
    rms_norm_rows(mix.data(), norm_w, out, 1, dim, eps);
}

void wide_residual_write(const float* R, const float* update, const float* write_logit,
                         const float* retention_logit, float* out, int streams, int dim,
                         float max_forget) {
    for (int s = 0; s < streams; ++s) {
        const float w = 2.0f * sigmoid(write_logit[s]);
        const float a = 1.0f - max_forget * sigmoid(-retention_logit[s]);
        const float* rs = R + static_cast<std::size_t>(s) * static_cast<std::size_t>(dim);
        float* os = out + static_cast<std::size_t>(s) * static_cast<std::size_t>(dim);
        for (int i = 0; i < dim; ++i) os[i] = a * rs[i] + w * update[i];
    }
}

void clamped_relu2_mlp(const float* x, const float* w1, const float* w2, float* out,
                       int dim, int hidden, float clamp_scale) {
    std::vector<float> h(static_cast<std::size_t>(hidden));
    linear(x, w1, nullptr, h.data(), dim, hidden);
    clamped_relu2(h.data(), h.data(), static_cast<std::size_t>(hidden), clamp_scale);
    linear(h.data(), w2, nullptr, out, hidden, dim);
}

MoeRoute moe_route(const float* logits, const float* bias, int n_experts, int top_k, float routed_scale) {
    MoeRoute route;
    if (n_experts <= 0 || top_k <= 0) return route;
    const int k = std::min(top_k, n_experts);
    std::vector<float> scores(static_cast<std::size_t>(n_experts));
    std::vector<float> keys(static_cast<std::size_t>(n_experts));
    std::vector<int> order(static_cast<std::size_t>(n_experts));
    for (int e = 0; e < n_experts; ++e) {
        scores[static_cast<std::size_t>(e)] = sigmoid(logits[e]);
        keys[static_cast<std::size_t>(e)] = scores[static_cast<std::size_t>(e)] + (bias ? bias[e] : 0.0f);
        order[static_cast<std::size_t>(e)] = e;
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const float ka = keys[static_cast<std::size_t>(a)];
        const float kb = keys[static_cast<std::size_t>(b)];
        if (ka != kb) return ka > kb;
        return a < b;
    });
    route.ids.resize(static_cast<std::size_t>(k));
    route.weights.resize(static_cast<std::size_t>(k));
    double sum_scores = 0.0;
    for (int i = 0; i < k; ++i) {
        const int id = order[static_cast<std::size_t>(i)];
        route.ids[static_cast<std::size_t>(i)] = id;
        sum_scores += static_cast<double>(scores[static_cast<std::size_t>(id)]);
    }
    for (int i = 0; i < k; ++i) {
        const float sc = scores[static_cast<std::size_t>(route.ids[static_cast<std::size_t>(i)])];
        route.weights[static_cast<std::size_t>(i)] =
            sum_scores > 0.0 ? static_cast<float>(static_cast<double>(sc) / sum_scores *
                                                  static_cast<double>(routed_scale))
                             : 0.0f;
    }
    return route;
}

MoeRoute moe_route_from_x(const float* x, const float* gate_w, const float* bias,
                          int dim, int n_experts, int top_k, float routed_scale) {
    std::vector<float> logits(static_cast<std::size_t>(std::max(0, n_experts)));
    if (n_experts > 0) linear(x, gate_w, nullptr, logits.data(), dim, n_experts);
    return moe_route(logits.data(), bias, n_experts, top_k, routed_scale);
}

void shortcut_latent_moe(const float* x_routed, const float* x_shared,
                         const ShortcutLatentMoeWeights& w, float* out, MoeRoute* route_out) {
    const int D = w.dim;
    const int L = w.latent;
    const int H = w.expert_hidden;
    const int SH = w.shared_hidden;
    const int E = w.n_experts;
    const MoeRoute route =
        moe_route_from_x(x_routed, w.gate_w, w.router_bias, D, E, w.top_k, w.routed_scale);
    if (route_out) *route_out = route;

    // Routed latent path: z = down(x_routed).
    std::vector<float> z(static_cast<std::size_t>(L));
    linear(x_routed, w.down_w, nullptr, z.data(), D, L);

    std::vector<float> combined(static_cast<std::size_t>(L), 0.0f);
    std::vector<float> h(static_cast<std::size_t>(H));
    std::vector<float> ye(static_cast<std::size_t>(L));
    for (std::size_t j = 0; j < route.ids.size(); ++j) {
        const int e = route.ids[j];
        const float weight = route.weights[j];
        const std::size_t e1 = static_cast<std::size_t>(e) * static_cast<std::size_t>(H) *
                               static_cast<std::size_t>(L);
        const std::size_t e2 = static_cast<std::size_t>(e) * static_cast<std::size_t>(L) *
                               static_cast<std::size_t>(H);
        linear(z.data(), w.expert_w1 + e1, nullptr, h.data(), L, H);
        clamped_relu2(h.data(), h.data(), static_cast<std::size_t>(H), w.clamp_scale);
        linear(h.data(), w.expert_w2 + e2, nullptr, ye.data(), H, L);
        for (int l = 0; l < L; ++l) combined[static_cast<std::size_t>(l)] += weight * ye[static_cast<std::size_t>(l)];
    }

    // Post-combine latent RMSNorm, then up-expand to d_model.
    std::vector<float> mn(static_cast<std::size_t>(L));
    rms_norm_rows(combined.data(), w.latent_norm_w, mn.data(), 1, L, w.norm_eps);
    std::vector<float> out_routed(static_cast<std::size_t>(D));
    linear(mn.data(), w.up_w, nullptr, out_routed.data(), L, D);

    // Shared dense clamped-ReLU^2 expert on x_shared.
    std::vector<float> hs(static_cast<std::size_t>(SH));
    linear(x_shared, w.shared_w1, nullptr, hs.data(), D, SH);
    clamped_relu2(hs.data(), hs.data(), static_cast<std::size_t>(SH), w.clamp_scale);
    std::vector<float> out_shared(static_cast<std::size_t>(D));
    linear(hs.data(), w.shared_w2, nullptr, out_shared.data(), SH, D);

    for (int d = 0; d < D; ++d) {
        out[d] = out_routed[static_cast<std::size_t>(d)] + out_shared[static_cast<std::size_t>(d)];
    }
}

GdpMixerState GdpMixerState::make(int heads, int dv, int dk, int num_householder, int conv_kernel) {
    GdpMixerState st;
    st.heads = heads;
    st.dv = dv;
    st.dk = dk;
    st.num_householder = num_householder;
    st.conv_kernel = conv_kernel;
    st.state.assign(static_cast<std::size_t>(heads) * static_cast<std::size_t>(dv) *
                        static_cast<std::size_t>(dk),
                    0.0f);
    const int C = heads * (dk * (1 + num_householder) + num_householder * dv);
    const int taps = std::max(0, conv_kernel - 1);
    st.conv_state.assign(static_cast<std::size_t>(C) * static_cast<std::size_t>(taps), 0.0f);
    return st;
}

void gdp_decay_beta(const float* decay_beta_raw, const float* a_log, const float* dt_bias,
                    float* g, float* beta, int heads, int num_householder,
                    bool has_decay_lower_bound, float decay_lower_bound) {
    for (int h = 0; h < heads; ++h) {
        float gh = -std::exp(a_log[h]) * softplus(decay_beta_raw[h] + dt_bias[h]);
        if (has_decay_lower_bound && gh < decay_lower_bound) gh = decay_lower_bound;
        g[h] = gh;
    }
    const int beta_base = heads;
    for (int h = 0; h < heads; ++h) {
        for (int kh = 0; kh < num_householder; ++kh) {
            beta[static_cast<std::size_t>(h) * static_cast<std::size_t>(num_householder) +
                 static_cast<std::size_t>(kh)] =
                sigmoid(decay_beta_raw[beta_base + h * num_householder + kh]);
        }
    }
}

void gated_grouped_rmsnorm(const float* x, const float* gate, const float* weight, float* out,
                           int n_groups, int group_size, float eps) {
    for (int h = 0; h < n_groups; ++h) {
        const std::size_t off = static_cast<std::size_t>(h) * static_cast<std::size_t>(group_size);
        float ss = 0.0f;
        std::vector<float> xg(static_cast<std::size_t>(group_size));
        for (int d = 0; d < group_size; ++d) {
            const float v = x[off + static_cast<std::size_t>(d)] * silu(gate[off + static_cast<std::size_t>(d)]);
            xg[static_cast<std::size_t>(d)] = v;
            ss += v * v;
        }
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(group_size) + eps);
        for (int d = 0; d < group_size; ++d) {
            out[off + static_cast<std::size_t>(d)] =
                xg[static_cast<std::size_t>(d)] * inv * weight[off + static_cast<std::size_t>(d)];
        }
    }
}

void gdp_mixer_step(const float* qkv_gate, const float* decay_beta, const float* a_log,
                    const float* dt_bias, const float* conv_w, const float* o_norm,
                    float* out, GdpMixerState& st, float eps, bool has_decay_lower_bound,
                    float decay_lower_bound) {
    const int H = st.heads;
    const int Dv = st.dv;
    const int Dk = st.dk;
    const int Kh = st.num_householder;
    const int K = st.conv_kernel;
    const int taps = std::max(0, K - 1);
    const int q_dim = H * Dk;
    const int k_dim = H * Kh * Dk;
    const int v_dim = H * Kh * Dv;
    const int C = q_dim + k_dim + v_dim;
    const int out_dim = H * Dv;

    // 1. Causal conv1d + SiLU over q|k|v, then shift the conv history.
    std::vector<float> y(static_cast<std::size_t>(C));
    for (int c = 0; c < C; ++c) {
        float acc = 0.0f;
        const float* wc = conv_w + static_cast<std::size_t>(c) * static_cast<std::size_t>(K);
        const float* hist = st.conv_state.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(taps);
        for (int j = 0; j < taps; ++j) acc += wc[j] * hist[j];
        acc += wc[taps] * qkv_gate[c];
        y[static_cast<std::size_t>(c)] = silu(acc);
        for (int j = 0; j + 1 < taps; ++j) {
            st.conv_state[static_cast<std::size_t>(c) * static_cast<std::size_t>(taps) + static_cast<std::size_t>(j)] =
                hist[j + 1];
        }
        if (taps > 0) {
            st.conv_state[static_cast<std::size_t>(c) * static_cast<std::size_t>(taps) +
                          static_cast<std::size_t>(taps - 1)] = qkv_gate[c];
        }
    }

    // 2. Decay and beta from raw per-token projections.
    std::vector<float> g(static_cast<std::size_t>(H));
    std::vector<float> beta(static_cast<std::size_t>(H) * static_cast<std::size_t>(Kh));
    gdp_decay_beta(decay_beta, a_log, dt_bias, g.data(), beta.data(), H, Kh,
                   has_decay_lower_bound, decay_lower_bound);

    // 3. Per-head normalized q/k + Householder delta-rule recurrence + readout.
    const float inv_sqrt_dk = 1.0f / std::sqrt(static_cast<float>(Dk));
    std::vector<float> qn(static_cast<std::size_t>(Dk));
    std::vector<float> khat(static_cast<std::size_t>(Dk));
    std::vector<float> o(static_cast<std::size_t>(out_dim), 0.0f);
    for (int h = 0; h < H; ++h) {
        const float* qraw = y.data() + static_cast<std::size_t>(h) * static_cast<std::size_t>(Dk);
        float qss = 0.0f;
        for (int d = 0; d < Dk; ++d) qss += qraw[d] * qraw[d];
        const float qscale = 1.0f / std::sqrt(qss + 1e-6f) * inv_sqrt_dk;
        for (int d = 0; d < Dk; ++d) qn[static_cast<std::size_t>(d)] = qraw[d] * qscale;

        float* S = st.state.data() + static_cast<std::size_t>(h) * static_cast<std::size_t>(Dv) *
                                       static_cast<std::size_t>(Dk);
        const float eg = std::exp(g[static_cast<std::size_t>(h)]);
        for (int i = 0; i < Dv * Dk; ++i) S[i] *= eg;

        for (int kh = 0; kh < Kh; ++kh) {
            const float* kraw = y.data() + static_cast<std::size_t>(q_dim) +
                                (static_cast<std::size_t>(h) * static_cast<std::size_t>(Kh) +
                                 static_cast<std::size_t>(kh)) * static_cast<std::size_t>(Dk);
            float kss = 0.0f;
            for (int d = 0; d < Dk; ++d) kss += kraw[d] * kraw[d];
            const float kscale = 1.0f / std::sqrt(kss + 1e-6f);
            for (int d = 0; d < Dk; ++d) khat[static_cast<std::size_t>(d)] = kraw[d] * kscale;
            const float b = beta[static_cast<std::size_t>(h) * static_cast<std::size_t>(Kh) +
                                 static_cast<std::size_t>(kh)];
            const float* vraw = y.data() + static_cast<std::size_t>(q_dim + k_dim) +
                                (static_cast<std::size_t>(h) * static_cast<std::size_t>(Kh) +
                                 static_cast<std::size_t>(kh)) * static_cast<std::size_t>(Dv);
            for (int dv = 0; dv < Dv; ++dv) {
                float* sd = S + static_cast<std::size_t>(dv) * static_cast<std::size_t>(Dk);
                const float kv = dot_f32(sd, khat.data(), Dk);
                const float delta = (vraw[dv] - kv) * b;
                for (int d = 0; d < Dk; ++d) sd[d] += delta * khat[static_cast<std::size_t>(d)];
            }
        }

        for (int dv = 0; dv < Dv; ++dv) {
            const float* sd = S + static_cast<std::size_t>(dv) * static_cast<std::size_t>(Dk);
            o[static_cast<std::size_t>(h) * static_cast<std::size_t>(Dv) + static_cast<std::size_t>(dv)] =
                dot_f32(sd, qn.data(), Dk);
        }
    }

    // 4. SiLU output gate (raw projection tail, NOT convolved) + grouped RMSNorm.
    gated_grouped_rmsnorm(o.data(), qkv_gate + C, o_norm, out, H, Dv, eps);
}

void dsa_scores_f32(const float* q, const float* weights, const float* keys,
                    int n_keys, int n_heads, int head_dim, float* out_scores) {
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(n_heads) * static_cast<float>(head_dim));
    for (int n = 0; n < n_keys; ++n) {
        const float* kn = keys + static_cast<std::size_t>(n) * static_cast<std::size_t>(head_dim);
        float s = 0.0f;
        for (int h = 0; h < n_heads; ++h) {
            const float* qh = q + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
            const float dot = dot_f32(qh, kn, head_dim);
            if (dot > 0.0f) s += weights[h] * dot;
        }
        out_scores[n] = s * w_scale;
    }
}

void dsa_topk_indices(const float* q, const float* weights, const float* keys,
                      int n_keys, int n_heads, int head_dim, int topk,
                      std::vector<int>& out_indices) {
    out_indices.clear();
    if (n_keys <= 0 || topk <= 0) return;
    std::vector<float> scores(static_cast<std::size_t>(n_keys));
    dsa_scores_f32(q, weights, keys, n_keys, n_heads, head_dim, scores.data());
    std::vector<int> order(static_cast<std::size_t>(n_keys));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const float sa = scores[static_cast<std::size_t>(a)];
        const float sb = scores[static_cast<std::size_t>(b)];
        if (sa != sb) return sa > sb;
        return a < b;
    });
    const int k = std::min(topk, n_keys);
    out_indices.assign(order.begin(), order.begin() + k);
}

void sparse_mqa_attention(const float* q, const float* k, const float* v, int n_keys,
                          const int* indices, int n_indices, float* out,
                          int n_heads, int head_dim) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<int> valid;
    valid.reserve(static_cast<std::size_t>(std::max(0, n_indices)));
    for (int j = 0; j < n_indices; ++j) {
        if (indices[j] >= 0 && indices[j] < n_keys) valid.push_back(indices[j]);
    }
    if (valid.empty()) {
        std::fill(out, out + static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(head_dim), 0.0f);
        return;
    }
    std::vector<float> logits(valid.size());
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = q + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
        float mx = -std::numeric_limits<float>::infinity();
        for (std::size_t j = 0; j < valid.size(); ++j) {
            const float* kj = k + static_cast<std::size_t>(valid[j]) * static_cast<std::size_t>(head_dim);
            const float l = dot_f32(qh, kj, head_dim) * scale;
            logits[j] = l;
            if (l > mx) mx = l;
        }
        float denom = 0.0f;
        for (std::size_t j = 0; j < valid.size(); ++j) {
            logits[j] = std::exp(logits[j] - mx);
            denom += logits[j];
        }
        float* oh = out + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
        std::fill(oh, oh + head_dim, 0.0f);
        for (std::size_t j = 0; j < valid.size(); ++j) {
            const float p = denom > 0.0f ? logits[j] / denom : 0.0f;
            const float* vj = v + static_cast<std::size_t>(valid[j]) * static_cast<std::size_t>(head_dim);
            for (int d = 0; d < head_dim; ++d) oh[d] += p * vj[d];
        }
    }
}

} // namespace battlemage::nemochonk
