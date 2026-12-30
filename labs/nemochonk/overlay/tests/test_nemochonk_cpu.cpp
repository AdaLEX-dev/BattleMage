#include "nemochonk_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace battlemage::nemochonk;

namespace {

int g_failures = 0;

void check(bool cond, const std::string& what) {
    if (!cond) {
        std::cerr << "FAIL: " << what << "\n";
        ++g_failures;
    }
}

void check_near(float got, float want, float tol, const std::string& what) {
    if (!(std::fabs(got - want) <= tol)) {
        std::cerr << "FAIL: " << what << " got=" << got << " want=" << want << " tol=" << tol << "\n";
        ++g_failures;
    }
}

void check_vec(const std::vector<float>& got, const std::vector<float>& want, float tol, const std::string& what) {
    if (got.size() != want.size()) {
        std::cerr << "FAIL: " << what << " size got=" << got.size() << " want=" << want.size() << "\n";
        ++g_failures;
        return;
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!(std::fabs(got[i] - want[static_cast<std::size_t>(i)]) <= tol)) {
            std::cerr << "FAIL: " << what << "[" << i << "] got=" << got[i] << " want=" << want[i]
                      << " tol=" << tol << "\n";
            ++g_failures;
            return;
        }
    }
}

}  // namespace

int main() {
    std::cout << "=== Test: NemoChonk CPU reference ===\n";

    // --- Basic numerical helpers ---
    {
        const float x[] = {3.0f, 4.0f};
        const float w[] = {1.0f, 0.5f};
        float y[2] = {};
        rms_norm_rows(x, w, y, 1, 2, 1.0f);
        check_near(y[0], 0.81649658f, 1e-6f, "rms_norm[0]");
        check_near(y[1], 0.54433105f, 1e-6f, "rms_norm[1]");

        const float lx[] = {1.0f, 3.0f};
        const float lw[] = {1.0f, 2.0f};
        const float lb[] = {0.0f, 1.0f};
        layer_norm_rows(lx, lw, lb, y, 1, 2, 0.0f);
        check_near(y[0], -1.0f, 1e-6f, "layer_norm[0]");
        check_near(y[1], 3.0f, 1e-6f, "layer_norm[1]");

        const float ax[] = {-2.0f, 0.0f, 0.001f, 100.0f};
        float ay[4] = {};
        clamped_relu2(ax, ay, 4, 16.0f);
        check_near(ay[0], 0.0f, 0.0f, "clamped_relu2 negative");
        check_near(ay[1], 0.0f, 0.0f, "clamped_relu2 zero");
        check(std::fabs(ay[2] - 1e-6f) < 1e-8f, "clamped_relu2 small");
        check(std::fabs(ay[3] - 256.0f) < 1e-2f, "clamped_relu2 saturation");

        const float mw[] = {1.0f, 0.0f, 0.0f, -1.0f, 2.0f, 2.0f};
        const float mb[] = {1.0f, 0.0f, -1.0f};
        const float mx[] = {1.0f, 2.0f};
        float my[3] = {};
        linear(mx, mw, mb, my, 2, 3);
        check_near(my[0], 2.0f, 0.0f, "linear[0]");
        check_near(my[1], -2.0f, 0.0f, "linear[1]");
        check_near(my[2], 5.0f, 0.0f, "linear[2]");
    }

    // --- Wide residual (3 streams) ---
    {
        const float R[] = {1.0f, 0.0f, 0.0f, 2.0f, -1.0f, 1.0f};
        const float rl[] = {0.0f, 0.0f, 0.0f};
        const float nw[] = {1.0f, 1.0f};
        float read[2] = {};
        wide_residual_read(R, rl, nw, read, 3, 2, 1.0f);
        check_vec({read[0], read[1]}, {0.0f, 1.02899158f}, 1e-6f, "wide_read");

        const float wl[] = {0.0f, static_cast<float>(std::log(3.0)), 0.0f};
        const float ret[] = {0.0f, -100.0f, 100.0f};
        const float upd[] = {2.0f, -4.0f};
        float out[6] = {};
        wide_residual_write(R, upd, wl, ret, out, 3, 2, 0.2f);
        const std::vector<float> want = {
            2.9f, -4.0f,
            3.0f, -4.4f,
            1.0f, -3.0f,
        };
        check_vec(std::vector<float>(out, out + 6), want, 1e-5f, "wide_write");
    }

    // --- GDP-3: decay/beta + 3-token sequence (golden from tools/nemochonk_reference.py) ---
    {
        const float ab[] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float a_log[] = {0.0f, static_cast<float>(std::log(2.0))};
        const float dt_bias[] = {0.0f, 0.0f};
        float g[2] = {};
        float beta[2] = {};
        gdp_decay_beta(ab, a_log, dt_bias, g, beta, 2, 1);
        check_near(g[0], -0.69314718f, 1e-6f, "gdp g0");
        check_near(g[1], -1.38629436f, 1e-6f, "gdp g1");
        check_near(beta[0], 0.5f, 1e-7f, "gdp beta0");
        check_near(beta[1], 0.5f, 1e-7f, "gdp beta1");

        // Lower bound clamp + large positive softplus stability.
        const float ab2[] = {0.0f, 0.0f, 100.0f, -100.0f};
        const float a2[] = {0.0f, 0.0f};
        float g2[2] = {};
        float b2[2] = {};
        gdp_decay_beta(ab2, a2, dt_bias, g2, b2, 2, 1, true, -0.5f);
        check_near(g2[0], -0.5f, 1e-7f, "gdp lower_bound clamps");
        check_near(g2[1], -0.5f, 1e-7f, "gdp lower_bound clamps2");

        const int H = 2, Dv = 2, Dk = 4, Kh = 3, K = 4;
        const int C = H * (Dk * (1 + Kh) + Kh * Dv);
        const int out_dim = H * Dv;
        const float al[] = {0.1f, -0.2f};
        const float dt[] = {0.05f, -0.03f};
        std::vector<float> conv_w(static_cast<std::size_t>(C) * K);
        for (int i = 0; i < C * K; ++i) {
            conv_w[static_cast<std::size_t>(i)] = static_cast<float>(std::sin(0.07 * (i + 1)) * 0.5);
        }
        std::vector<float> o_norm(static_cast<std::size_t>(out_dim));
        for (int i = 0; i < out_dim; ++i) {
            o_norm[static_cast<std::size_t>(i)] = 1.0f + 0.1f * std::sin(static_cast<float>(i + 1));
        }
        GdpMixerState st = GdpMixerState::make(H, Dv, Dk, Kh, K);
        const float want_out[] = {
            -0.67107660f, -1.09481275f, 1.14086211f, 0.76380980f,
            -0.77162337f, -1.28683293f, 1.17744148f, 0.73594666f,
            -0.89396256f, -1.23226535f, 1.20569503f, 0.69656765f,
        };
        for (int t = 0; t < 3; ++t) {
            std::vector<float> qkvg(static_cast<std::size_t>(C + out_dim));
            for (int i = 0; i < C + out_dim; ++i) {
                qkvg[static_cast<std::size_t>(i)] =
                    static_cast<float>(0.8 * std::sin(0.17 * (i + 1) + 0.31 * t));
            }
            std::vector<float> db(static_cast<std::size_t>(H + H * Kh));
            for (int i = 0; i < H + H * Kh; ++i) {
                db[static_cast<std::size_t>(i)] =
                    static_cast<float>(0.7 * std::cos(0.11 * (i + 1) + 0.23 * t));
            }
            std::vector<float> out(static_cast<std::size_t>(out_dim));
            gdp_mixer_step(qkvg.data(), db.data(), al, dt, conv_w.data(), o_norm.data(),
                           out.data(), st, 1e-5f);
            for (int i = 0; i < out_dim; ++i) {
                check_near(out[static_cast<std::size_t>(i)], want_out[t * out_dim + i], 3e-5f,
                           "gdp token " + std::to_string(t) + " out[" + std::to_string(i) + "]");
            }
        }
        double state_sum = 0.0;
        for (float v : st.state) state_sum += static_cast<double>(v);
        double conv_sum = 0.0;
        for (float v : st.conv_state) conv_sum += static_cast<double>(v);
        check_near(static_cast<float>(state_sum), 0.46190328f, 2e-4f, "gdp state sum");
        check_near(static_cast<float>(conv_sum), 12.919291f, 2e-3f, "gdp conv state sum");

        // Snapshot/restore determinism: two runs from the same state must match bit-for-bit.
        GdpMixerState a = GdpMixerState::make(H, Dv, Dk, Kh, K);
        GdpMixerState b = a;
        std::vector<float> qkvg(static_cast<std::size_t>(C + out_dim));
        std::vector<float> db(static_cast<std::size_t>(H + H * Kh));
        for (int t = 0; t < 3; ++t) {
            for (int i = 0; i < C + out_dim; ++i) {
                qkvg[static_cast<std::size_t>(i)] =
                    static_cast<float>(0.8 * std::sin(0.17 * (i + 1) + 0.31 * t));
            }
            for (int i = 0; i < H + H * Kh; ++i) {
                db[static_cast<std::size_t>(i)] =
                    static_cast<float>(0.7 * std::cos(0.11 * (i + 1) + 0.23 * t));
            }
            std::vector<float> oa(static_cast<std::size_t>(out_dim));
            std::vector<float> ob(static_cast<std::size_t>(out_dim));
            gdp_mixer_step(qkvg.data(), db.data(), al, dt, conv_w.data(), o_norm.data(), oa.data(), a, 1e-5f);
            gdp_mixer_step(qkvg.data(), db.data(), al, dt, conv_w.data(), o_norm.data(), ob.data(), b, 1e-5f);
            check_vec(oa, ob, 0.0f, "gdp deterministic clone step " + std::to_string(t));
        }
        check_vec(st.state, a.state, 0.0f, "gdp deterministic final state");
        check_vec(st.conv_state, a.conv_state, 0.0f, "gdp deterministic conv state");
    }

    // --- MoE routing ---
    {
        const float logits0[] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float bias0[] = {0.1f, 0.3f, 0.3f, 0.0f};
        MoeRoute r = moe_route(logits0, bias0, 4, 2, 3.16f);
        check(r.ids == std::vector<int>({1, 2}), "moe route tie-break ids");
        check_vec(r.weights, {1.58f, 1.58f}, 1e-6f, "moe route tie-break weights");

        const float logits1[] = {2.0f, -2.0f, 0.0f, 0.0f};
        const float bias1[] = {0.0f, 0.0f, 2.5f, 0.0f};
        r = moe_route(logits1, bias1, 4, 2, 3.16f);
        check(r.ids == std::vector<int>({2, 0}), "moe route bias-space score ids");
        const float s0 = 1.0f / (1.0f + std::exp(-2.0f));
        const float s2 = 0.5f;
        const float sum1 = s2 + s0;
        check_vec(r.weights, {s2 / sum1 * 3.16f, s0 / sum1 * 3.16f}, 1e-6f, "moe route bias-space weights");

        r = moe_route(logits0, nullptr, 3, 10, 3.0f);
        check(r.ids == std::vector<int>({0, 1, 2}), "moe route clamps top_k");
        check_vec(r.weights, {1.0f, 1.0f, 1.0f}, 1e-6f, "moe route scale weights");
    }

    // --- Shortcut latent MoE (golden from Python reference) ---
    {
        const int D = 4, L = 2, EH = 3, SH = 3, E = 4, topk = 2;
        std::vector<float> gate_w(static_cast<std::size_t>(E * D));
        for (int i = 0; i < E * D; ++i) gate_w[static_cast<std::size_t>(i)] = static_cast<float>(std::sin(0.37 * (i + 1)));
        std::vector<float> rbias(static_cast<std::size_t>(E));
        for (int e = 0; e < E; ++e) rbias[static_cast<std::size_t>(e)] = static_cast<float>(0.1 * std::cos(e + 0.5));
        std::vector<float> down_w(static_cast<std::size_t>(L * D));
        for (int i = 0; i < L * D; ++i) down_w[static_cast<std::size_t>(i)] = static_cast<float>(0.5 * std::sin(0.23 * (i + 1)));
        std::vector<float> lnw(static_cast<std::size_t>(L));
        for (int i = 0; i < L; ++i) lnw[static_cast<std::size_t>(i)] = 1.0f + 0.1f * std::sin(static_cast<float>(i + 1));
        std::vector<float> up_w(static_cast<std::size_t>(D * L));
        for (int i = 0; i < D * L; ++i) up_w[static_cast<std::size_t>(i)] = static_cast<float>(0.4 * std::cos(0.19 * (i + 1)));
        std::vector<float> ew1(static_cast<std::size_t>(E * EH * L));
        for (int i = 0; i < E * EH * L; ++i) ew1[static_cast<std::size_t>(i)] = static_cast<float>(0.3 * std::sin(0.13 * (i + 1)));
        std::vector<float> ew2(static_cast<std::size_t>(E * L * EH));
        for (int i = 0; i < E * L * EH; ++i) ew2[static_cast<std::size_t>(i)] = static_cast<float>(0.3 * std::cos(0.29 * (i + 1)));
        std::vector<float> sw1(static_cast<std::size_t>(SH * D));
        for (int i = 0; i < SH * D; ++i) sw1[static_cast<std::size_t>(i)] = static_cast<float>(0.25 * std::sin(0.17 * (i + 1)));
        std::vector<float> sw2(static_cast<std::size_t>(D * SH));
        for (int i = 0; i < D * SH; ++i) sw2[static_cast<std::size_t>(i)] = static_cast<float>(0.25 * std::cos(0.31 * (i + 1)));
        const float xr[] = {0.3f, -0.7f, 1.1f, 0.2f};
        const float xs[] = {-0.4f, 0.9f, -0.2f, 0.6f};

        ShortcutLatentMoeWeights w;
        w.gate_w = gate_w.data();
        w.router_bias = rbias.data();
        w.down_w = down_w.data();
        w.latent_norm_w = lnw.data();
        w.up_w = up_w.data();
        w.expert_w1 = ew1.data();
        w.expert_w2 = ew2.data();
        w.shared_w1 = sw1.data();
        w.shared_w2 = sw2.data();
        w.dim = D;
        w.latent = L;
        w.expert_hidden = EH;
        w.shared_hidden = SH;
        w.n_experts = E;
        w.top_k = topk;
        w.routed_scale = 3.16f;
        w.clamp_scale = 4.0f;
        w.norm_eps = 1e-5f;

        std::vector<float> out(static_cast<std::size_t>(D));
        MoeRoute route;
        shortcut_latent_moe(xr, xs, w, out.data(), &route);
        check(route.ids == std::vector<int>({0, 1}), "shortcut moe route ids");
        check_vec(route.weights, {1.71513450f, 1.44486547f}, 1e-5f, "shortcut moe route weights");
        check_vec(out, {-0.75206017f, -0.62365317f, -0.40524948f, -0.11458941f}, 4e-5f, "shortcut moe out");
    }

    // --- DSA scores / top-k / sparse MQA attention ---
    {
        const int H = 2, D = 2;
        const float q[] = {1.0f, 0.0f, 0.0f, 1.0f};
        const float wts[] = {1.0f, 2.0f};
        const float keys[] = {1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 0.0f, 0.5f, 0.5f};
        float scores[4] = {};
        dsa_scores_f32(q, wts, keys, 4, H, D, scores);
        check_vec({scores[0], scores[1], scores[2], scores[3]}, {0.5f, 1.0f, 0.0f, 0.75f}, 1e-6f, "dsa scores");
        std::vector<int> top;
        dsa_topk_indices(q, wts, keys, 4, H, D, 2, top);
        check(top == std::vector<int>({1, 3}), "dsa top2");
        // Tie-break prefers lower key index.
        const float ties[] = {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f};
        dsa_topk_indices(q, wts, ties, 3, H, D, 2, top);
        check(top == std::vector<int>({0, 1}), "dsa tie-break lower index");
        dsa_topk_indices(q, wts, keys, 4, H, D, 10, top);
        check(top.size() == 4, "dsa topk clamps to n_keys");
        dsa_topk_indices(q, wts, keys, 0, H, D, 2, top);
        check(top.empty(), "dsa topk empty keys");

        const float k_att[] = {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
        const float v_att[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        const int idx[] = {0, 2, -1};
        float att[4] = {};
        sparse_mqa_attention(q, k_att, v_att, 3, idx, 3, att, H, D);
        check_vec({att[0], att[1], att[2], att[3]}, {3.0f, 4.0f, 3.67904615f, 4.67904568f}, 1e-5f,
                  "sparse mqa attention");
        const int bad_idx[] = {-1, -5, 99};
        std::fill(att, att + 4, 7.0f);
        sparse_mqa_attention(q, k_att, v_att, 3, bad_idx, 3, att, H, D);
        check_vec({att[0], att[1], att[2], att[3]}, {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, "sparse mqa no valid keys");
    }

    // --- Gated grouped RMSNorm ---
    {
        const float x[] = {1.0f, 2.0f, 3.0f, 4.0f};
        const float gate[] = {10.0f, 10.0f, 0.0f, 0.0f};
        const float w[] = {1.0f, 2.0f, 1.0f, 1.0f};
        float out[4] = {};
        gated_grouped_rmsnorm(x, gate, w, out, 2, 2, 1e-5f);
        check_vec({out[0], out[1], out[2], out[3]}, {0.63245553f, 2.52982211f, 0.0f, 0.0f}, 1e-5f,
                  "gated grouped rmsnorm");
    }

    // --- Shortcut latent MoE shared path only sanity: zero routing weights? not needed ---
    if (g_failures == 0) {
        std::cout << "NemoChonk CPU reference test passed.\n";
        return 0;
    }
    std::cerr << g_failures << " check(s) failed.\n";
    return 1;
}
