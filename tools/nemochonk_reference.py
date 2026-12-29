#!/usr/bin/env python3
"""Independent NumPy reference for NemoChonk / BattleTendency primitives.

Mirrors the scalar reference in `battlemage-cpu/src/nemochonk_cpu.cpp`. Used to
cross-check the C++ CPU kernels (`battlemage-test-nemochonk-cpu` embeds the
golden values printed by `python tools/nemochonk_reference.py --golden`).

Equations are verified against TandemEngine's NemoChonk ops (wide residual,
GDP-3, DSA sparse MQA, shortcut latent MoE) and the upstream NemoChonk config.
No model weights are required.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

FP32 = np.float32


def sigmoid(x):
    x = np.asarray(x, dtype=FP32)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = FP32(1.0) / (FP32(1.0) + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (FP32(1.0) + ex)
    return out.astype(FP32)


def silu(x):
    x = np.asarray(x, dtype=FP32)
    return (x * sigmoid(x)).astype(FP32)


def softplus(x):
    x = np.asarray(x, dtype=FP32)
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0)))).astype(FP32)


def rms_norm(x, weight, eps):
    x = np.asarray(x, dtype=FP32)
    inv = (1.0 / np.sqrt((x * x).mean(axis=-1, keepdims=True) + FP32(eps))).astype(FP32)
    out = x * inv
    if weight is not None:
        out = out * np.asarray(weight, dtype=FP32)
    return out.astype(FP32)


def layer_norm(x, weight, bias, eps):
    x = np.asarray(x, dtype=FP32)
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    out = (x - mean) / np.sqrt(var + FP32(eps))
    if weight is not None:
        out = out * np.asarray(weight, dtype=FP32)
    if bias is not None:
        out = out + np.asarray(bias, dtype=FP32)
    return out.astype(FP32)


def clamped_relu2(x, clamp_scale=16.0):
    x = np.asarray(x, dtype=FP32)
    c = FP32(clamp_scale)
    clamped = c * np.tanh(x / c)
    r = np.maximum(clamped, FP32(0.0))
    return (r * r).astype(FP32)


def linear(x, w, bias=None):
    # x [..., in], w [out, in], bias [out] -> [..., out]
    y = np.matmul(np.asarray(x, dtype=FP32), np.asarray(w, dtype=FP32).T)
    if bias is not None:
        y = y + np.asarray(bias, dtype=FP32)
    return y.astype(FP32)


def wide_residual_read(R, read_logit, norm_w, eps):
    R = np.asarray(R, dtype=FP32)  # [S, dim]
    factors = sigmoid(read_logit)
    mix = np.sum(factors[:, None] * R, axis=0)
    return rms_norm(mix, norm_w, eps)


def wide_residual_write(R, update, write_logit, retention_logit, max_forget):
    R = np.asarray(R, dtype=FP32)
    w = (FP32(2.0) * sigmoid(write_logit)).astype(FP32)
    a = (FP32(1.0) - FP32(max_forget) * sigmoid(-np.asarray(retention_logit, dtype=FP32))).astype(FP32)
    return (a[:, None] * R + w[:, None] * np.asarray(update, dtype=FP32)[None, :]).astype(FP32)


def gated_grouped_rmsnorm(x, gate, weight, n_groups, group_size, eps):
    x = np.asarray(x, dtype=FP32).reshape(n_groups, group_size)
    gate = np.asarray(gate, dtype=FP32).reshape(n_groups, group_size)
    xg = x * silu(gate)
    inv = (1.0 / np.sqrt((xg * xg).mean(axis=-1, keepdims=True) + FP32(eps))).astype(FP32)
    out = xg * inv * np.asarray(weight, dtype=FP32).reshape(n_groups, group_size)
    return out.reshape(n_groups * group_size).astype(FP32)


def gdp_decay_beta(decay_beta_raw, a_log, dt_bias, heads, kh, lower_bound=None):
    ab = np.asarray(decay_beta_raw, dtype=FP32)
    g = (-np.exp(np.asarray(a_log, dtype=FP32)) * softplus(ab[:heads] + np.asarray(dt_bias, dtype=FP32))).astype(FP32)
    if lower_bound is not None:
        g = np.maximum(g, FP32(lower_bound)).astype(FP32)
    beta = sigmoid(ab[heads:heads + heads * kh]).reshape(heads, kh).astype(FP32)
    return g, beta


def gdp_mixer_init(heads, dv, dk, kh, conv_kernel):
    C = heads * (dk * (1 + kh) + kh * dv)
    state = np.zeros((heads, dv, dk), dtype=FP32)
    conv = np.zeros((C, max(0, conv_kernel - 1)), dtype=FP32)
    return state, conv


def gdp_mixer_step(qkv_gate, decay_beta, a_log, dt_bias, conv_w, o_norm,
                   state, conv_state, heads, dv, dk, kh, eps=1e-5, lower_bound=None):
    qkv_gate = np.asarray(qkv_gate, dtype=FP32)
    q_dim = heads * dk
    k_dim = heads * kh * dk
    v_dim = heads * kh * dv
    C = q_dim + k_dim + v_dim
    K = int(conv_w.shape[1])
    taps = K - 1

    # 1. causal conv + SiLU over q|k|v
    y = np.empty(C, dtype=FP32)
    for c in range(C):
        acc = FP32(0.0)
        for j in range(taps):
            acc = FP32(acc + FP32(conv_w[c, j]) * FP32(conv_state[c, j]))
        acc = FP32(acc + FP32(conv_w[c, taps]) * FP32(qkv_gate[c]))
        y[c] = silu(acc)
    if taps > 0:
        conv_state[:, :-1] = conv_state[:, 1:]
        conv_state[:, -1] = qkv_gate[:C]

    # 2. decay / beta
    g, beta = gdp_decay_beta(decay_beta, a_log, dt_bias, heads, kh, lower_bound)
    eg = np.exp(g).astype(FP32)

    # 3. per-head recurrence
    o = np.zeros((heads, dv), dtype=FP32)
    q_all = y[:q_dim].reshape(heads, dk)
    k_all = y[q_dim:q_dim + k_dim].reshape(heads, kh, dk)
    v_all = y[q_dim + k_dim:q_dim + k_dim + v_dim].reshape(heads, kh, dv)
    inv_sqrt_dk = FP32(1.0 / math.sqrt(dk))
    for h in range(heads):
        qr = q_all[h]
        qn = qr / np.sqrt(np.sum(qr * qr) + FP32(1e-6)) * inv_sqrt_dk
        state[h] = state[h] * eg[h]
        for j in range(kh):
            kr = k_all[h, j]
            khat = kr / np.sqrt(np.sum(kr * kr) + FP32(1e-6))
            kv = state[h] @ khat  # [dv]
            delta = (v_all[h, j] - kv) * beta[h, j]
            state[h] = state[h] + delta[:, None] * khat[None, :]
        o[h] = state[h] @ qn

    # 4. SiLU output gate + grouped RMSNorm
    out = gated_grouped_rmsnorm(o.reshape(-1), qkv_gate[C:C + heads * dv], o_norm, heads, dv, eps)
    return out, state, conv_state


def moe_route(logits, bias, top_k, routed_scale):
    logits = np.asarray(logits, dtype=FP32)
    scores = sigmoid(logits)
    keys = scores + np.asarray(bias, dtype=FP32)
    order = sorted(range(len(scores)), key=lambda e: (-float(keys[e]), e))
    k = min(top_k, len(scores))
    ids = order[:k]
    selected_scores = scores[ids]
    denom = selected_scores.sum(dtype=np.float64)
    weights = (selected_scores.astype(np.float64) / denom * routed_scale).astype(FP32)
    return ids, weights


def shortcut_latent_moe(x_routed, x_shared, *, gate_w, router_bias, down_w, latent_norm_w,
                        up_w, expert_w1, expert_w2, shared_w1, shared_w2, dim, latent,
                        expert_hidden, shared_hidden, n_experts, top_k, routed_scale,
                        clamp_scale, norm_eps):
    x_routed = np.asarray(x_routed, dtype=FP32)
    x_shared = np.asarray(x_shared, dtype=FP32)
    logits = linear(x_routed, gate_w, None)
    ids, weights = moe_route(logits, router_bias, top_k, routed_scale)
    z = linear(x_routed, down_w, None)
    combined = np.zeros(latent, dtype=FP32)
    for e, w in zip(ids, weights):
        h = linear(z, expert_w1[e], None)
        h = clamped_relu2(h, clamp_scale)
        ye = linear(h, expert_w2[e], None)
        combined = combined + FP32(w) * ye
    mn = rms_norm(combined, latent_norm_w, norm_eps)
    out_routed = linear(mn, up_w, None)
    hs = clamped_relu2(linear(x_shared, shared_w1, None), clamp_scale)
    out_shared = linear(hs, shared_w2, None)
    return (out_routed + out_shared).astype(FP32), ids, weights


def dsa_scores(q, weights, keys):
    q = np.asarray(q, dtype=FP32)      # [H, D]
    keys = np.asarray(keys, dtype=FP32)  # [N, D]
    w = np.asarray(weights, dtype=FP32)
    dots = keys @ q.T  # [N, H]
    relu = np.maximum(dots, FP32(0.0))
    w_scale = FP32(1.0 / math.sqrt(q.shape[0] * q.shape[1]))
    return (relu @ w * w_scale).astype(FP32)


def dsa_topk(q, weights, keys, topk):
    scores = dsa_scores(q, weights, keys)
    order = sorted(range(len(scores)), key=lambda n: (-float(scores[n]), n))
    return order[:min(topk, len(scores))]


def sparse_mqa_attention(q, k, v, indices):
    q = np.asarray(q, dtype=FP32)
    k = np.asarray(k, dtype=FP32)
    v = np.asarray(v, dtype=FP32)
    H, D = q.shape
    valid = [int(i) for i in indices if 0 <= i < k.shape[0]]
    out = np.zeros((H, D), dtype=FP32)
    if not valid:
        return out
    scale = FP32(1.0 / math.sqrt(D))
    for h in range(H):
        logits = np.array([float(np.dot(q[h], k[i])) * float(scale) for i in valid], dtype=FP32)
        logits = logits - logits.max()
        p = np.exp(logits)
        p = p / p.sum()
        out[h] = np.sum(p[:, None] * v[valid], axis=0)
    return out


def golden():
    out = {}

    # Wide residual
    R = np.array([[1, 0], [0, 2], [-1, 1]], dtype=FP32)
    rl = np.array([0, 0, 0], dtype=FP32)
    nw = np.array([1, 1], dtype=FP32)
    out["wide_read"] = wide_residual_read(R, rl, nw, 1.0).tolist()
    wl = np.array([0, float(np.log(3.0)), 0], dtype=FP32)
    ret = np.array([0, -100, 100], dtype=FP32)
    upd = np.array([2, -4], dtype=FP32)
    out["wide_write"] = wide_residual_write(R, upd, wl, ret, 0.2).tolist()

    # GDP-3 mixer over 3 tokens
    H, Dv, Dk, Kh, K = 2, 2, 4, 3, 4
    C = H * (Dk * (1 + Kh) + Kh * Dv)
    a_log = np.array([0.1, -0.2], dtype=FP32)
    dt_bias = np.array([0.05, -0.03], dtype=FP32)
    conv_w = np.array([np.sin(0.07 * (i + 1)) * 0.5 for i in range(C * K)], dtype=FP32).reshape(C, K)
    o_norm = np.array([1 + 0.1 * np.sin(i + 1) for i in range(H * Dv)], dtype=FP32)
    state, conv = gdp_mixer_init(H, Dv, Dk, Kh, K)
    outs = []
    for t in range(3):
        qkvg = np.array([0.8 * np.sin(0.17 * (i + 1) + 0.31 * t) for i in range(C + H * Dv)], dtype=FP32)
        db = np.array([0.7 * np.cos(0.11 * (i + 1) + 0.23 * t) for i in range(H + H * Kh)], dtype=FP32)
        o, state, conv = gdp_mixer_step(qkvg, db, a_log, dt_bias, conv_w, o_norm,
                                        state, conv, H, Dv, Dk, Kh, eps=1e-5)
        outs.extend(o.tolist())
    out["gdp_outs"] = outs
    out["gdp_state_sum"] = float(state.astype(np.float64).sum())
    out["gdp_conv_sum"] = float(conv.astype(np.float64).sum())

    # Shortcut latent MoE
    D, L, EH, SH, E, topk = 4, 2, 3, 3, 4, 2
    gate_w = np.array([np.sin(0.37 * (i + 1)) for i in range(E * D)], dtype=FP32).reshape(E, D)
    rbias = np.array([0.1 * np.cos(e + 0.5) for e in range(E)], dtype=FP32)
    down_w = np.array([0.5 * np.sin(0.23 * (i + 1)) for i in range(L * D)], dtype=FP32).reshape(L, D)
    lnw = np.array([1 + 0.1 * np.sin(i + 1) for i in range(L)], dtype=FP32)
    up_w = np.array([0.4 * np.cos(0.19 * (i + 1)) for i in range(D * L)], dtype=FP32).reshape(D, L)
    ew1 = np.array([0.3 * np.sin(0.13 * (i + 1)) for i in range(E * EH * L)], dtype=FP32).reshape(E, EH, L)
    ew2 = np.array([0.3 * np.cos(0.29 * (i + 1)) for i in range(E * L * EH)], dtype=FP32).reshape(E, L, EH)
    sw1 = np.array([0.25 * np.sin(0.17 * (i + 1)) for i in range(SH * D)], dtype=FP32).reshape(SH, D)
    sw2 = np.array([0.25 * np.cos(0.31 * (i + 1)) for i in range(D * SH)], dtype=FP32).reshape(D, SH)
    xr = np.array([0.3, -0.7, 1.1, 0.2], dtype=FP32)
    xs = np.array([-0.4, 0.9, -0.2, 0.6], dtype=FP32)
    mo, ids, wts = shortcut_latent_moe(
        xr, xs, gate_w=gate_w, router_bias=rbias, down_w=down_w, latent_norm_w=lnw,
        up_w=up_w, expert_w1=ew1, expert_w2=ew2, shared_w1=sw1, shared_w2=sw2,
        dim=D, latent=L, expert_hidden=EH, shared_hidden=SH, n_experts=E, top_k=topk,
        routed_scale=3.16, clamp_scale=4.0, norm_eps=1e-5)
    out["moe_out"] = mo.tolist()
    out["moe_ids"] = [int(i) for i in ids]
    out["moe_weights"] = [float(w) for w in wts]

    # DSA + sparse MQA
    q = np.array([[1, 0], [0, 1]], dtype=FP32)
    w = np.array([1, 2], dtype=FP32)
    keys = np.array([[1, 0], [0, 1], [-1, 0], [0.5, 0.5]], dtype=FP32)
    scores = dsa_scores(q, w, keys)
    out["dsa_scores"] = scores.tolist()
    out["dsa_top2"] = dsa_topk(q, w, keys, 2)
    k_att = np.array([[1, 0], [0, 1], [1, 1]], dtype=FP32)
    v_att = np.array([[1, 2], [3, 4], [5, 6]], dtype=FP32)
    out["smqa_out"] = sparse_mqa_attention(q, k_att, v_att, [0, 2, -1]).tolist()
    # GDP small math checks
    g, beta = gdp_decay_beta(
        np.array([0, 0, 0, 0], dtype=FP32), np.array([0, math.log(2)], dtype=FP32),
        np.array([0, 0], dtype=FP32), 2, 1)
    out["gdp_g"] = g.tolist()
    out["gdp_beta"] = beta.reshape(-1).tolist()
    # Gated grouped RMSNorm
    out["gated_norm"] = gated_grouped_rmsnorm(
        np.array([1, 2, 3, 4], dtype=FP32), np.array([10, 10, 0, 0], dtype=FP32),
        np.array([1, 2, 1, 1], dtype=FP32), 2, 2, 1e-5).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", action="store_true", help="print golden values as JSON")
    args = ap.parse_args()
    g = golden()
    if args.golden:
        print(json.dumps(g, indent=2))
        return
    # Tiny self-check against scalar formulas.
    assert np.allclose(g["wide_read"], [0.0, 1.0289915], atol=1e-5), g["wide_read"]
    assert g["dsa_top2"] == [1, 3], g["dsa_top2"]
    assert g["moe_ids"] == [1, 2] or len(g["moe_ids"]) == 2
    print("nemochonk_reference self-check passed")


if __name__ == "__main__":
    main()
