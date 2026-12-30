# Muse-Glimmer 1.5 30B — Battlemage B580 flagship plan

> **Status:** planning only — **no engine code written yet** (2026-12-30).
> **Target hardware:** Intel Arc B580 (`bmg-g21`, 20 Xe2 cores, 12 GB GDDR6 @ 456 GB/s),
> Ryzen 5 5600, 16 GB DDR4, Windows 11, oneAPI 2026.3 SYCL / ESIMD AOT (`bmg-g21`).
> **Primary target:** `Honkware/Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-2.5bpw`
> + `Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw` (official `DFlash-2` drafter).
> **Frozen baseline:** Qwen4 v1.0.5 at commit **`bf16590`**. NemoChonk/BattleTendency work is
> parked under [`labs/nemochonk/`](../labs/nemochonk/README.md) and is not built by the root CMake tree.

---

## 0. Verified facts on which this plan is grounded

Everything in this section was checked against the live Hugging Face checkpoint metadata
(2026-12-30) and the Hugging Face `transformers` Muse-Glimmer implementation, or is explicitly
marked as a target/assumption. The checkpoint SHAs inspected:

- Primary: `Honkware/Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-2.5bpw` rev `be513cf4d0aed22e2f8db7cb8052fbfb5cf05e26`
- Drafter: `Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw` rev `0bf84e090e902fe40e99c3c269f50bad18e38456`
- Base reference: `meta-models/Muse-Glimmer-1.5-30B` rev `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`
- Uncensored base: `OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored` rev `efcdce88c6f18667ce7e03fc3b03a910c06586ef`

All weights stay outside git (`models/` is ignored). The upstream/base cards are Apache-2.0-tagged,
and carry a separate **Muse Glimmer Usage Policy**; review before redistributing weights or derivatives.
Battlemage ships code, packers, manifests, and tests only.

### 0.1 Target checkpoints

| Role | Repository | On disk / measured | Notes |
|---|---|---:|---|
| **Primary target** | `Honkware/Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-2.5bpw` | 13.024 GB (2 shards; 12.13 GiB) | EXL3 SC mixed bit widths, `mul1`, head 5-bit, vision 6-bit; med KL `0.0395` (README, wiki2 10×2048) |
| Primary text weights (VRAM) | same, text layers + `lm_head` | **8.273 GiB** (8.883 GB) | EXL3 only; excludes BF16 `embed_tokens` (2.505 GiB) and vision |
| Fallback low-VRAM | `Honkware/...-exl3-SC-2.0bpw` | README: 11.4 GB / 6.8 GiB VRAM | med KL `0.1015`; for budget emergency only |
| Stretch/high-quality | `Honkware/...-exl3-SC-3.0bpw` | README: 14.6 GB / 9.8 GiB VRAM | med KL `0.0195`; tight with drafter (`9.8 + 1.3 > 11.2` usable unless KV small) |
| **DFlash-2 drafter** | `Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw` | 1.388 GB file (1.293 GiB) = 1.099 GiB EXL3/BF16 weights + 0.193 GiB selector codebooks | mixed EXL3 `mul1`, conv/norm/selector FP16/BF16 |
| Drafter higher quality | `Honkware/...-assistant-exl3-4.0bpw` | 1.7 GB (README) | optional if MG-2 shows headroom |
| Reference weights | `meta-models/Muse-Glimmer-1.5-30B` (BF16), `OpenUncensored/...`, `OS-Software/...-Heretic` | ~56 GiB BF16 | parity/math checks only; not downloaded for MG-2 |

Primary `quantization_config.json` facts (v1.7.5, `quant_method: exl3`, `codebook: mul1`,
`bits: 2.55` top-level, `head_bits: 5`, `vision_bits: 6`, `out_scales: auto`,
`mul1_multiplier: 2212286765` = `0x83DCD12D`, calibration `250×2048`):
**the repository name `(H5)` means 5-bit head**; `QTIP`-style Hadamard rotations are the per-tensor
`suh`/`svh` FP16 vectors, not a separate format flag. Mixed bit-widths are recorded per tensor in
`tensor_storage[*].bits_per_weight`. Most importantly, the primary uses **half-integer bit widths
(1.5 / 2.5 / 3.5 bpw)** in addition to integer widths — ExLlamaV3's SC (sensitivity-calibrated)
extension to the EXL3 trellis, not a uniform 2.0/2.5 bpw format.

### 0.2 Verified text architecture (`muse_glimmer_text`)

From `config.json` (`text_config`) and Hugging Face `modeling_muse_glimmer.py`:

| Field | Value |
|---|---|
| Model type | `muse_glimmer` / `muse_glimmer_text`; `MuseGlimmerForConditionalGeneration` |
| Layers | 52 dense layers, **NO MoE routing, NO GDN/QSA** |
| Layer pattern | 3:1 hybrid: **39 `sliding_attention`** + **13 `full_attention`** (`layer_types`; full = layer indices 3, 7, …, 51) |
| Sliding window | 2048 tokens, causal; `create_sliding_window_causal_mask` allows `kv_idx > q_idx - 2048` → exactly **2048 keys** including current |
| RoPE / NoPE | `layer_rope_theta` is `500000` on the 39 sliding layers, **`0` on all 13 full layers → NoPE** (`rope_type: default`) |
| Hidden | `hidden_size = 6656` |
| MLP | `intermediate_size = 19968`, SwiGLU: `down(silu(gate(x)) * up(x))`, no biases |
| Attention | `num_attention_heads = 32`, `num_key_value_heads = 2` (**16:1 GQA**), `head_dim = 128`, no biases |
| Attention gate | extra `self_attn.gate_proj` `6656 → 4096`; sigmoid gate applied to attention output before `o_proj` |
| Vocab / head | `vocab_size = 202048`, untied BF16 `embed_tokens`, EXL3 5-bit `lm_head` (padded to `202112` N) |
| Max positions | `1,048,576` |
| Norms | `rms_norm_eps = 1e-5`, `post_norm_eps = 1e-8`; centered RMSNorm `(1 + weight)` for the four layer norms; weightless RMSNorm for `embed_norm` and per-head QK-norm; standard RMSNorm (with scale) for the final text `norm` |
| Numeric multipliers | `qk_scale_factor = 3.87`, `output_multiplier = 0.19611613513818404` (= `1/sqrt(26)`), `final_logit_softcapping = 20.0` |
| Special IDs | BOS `200000`, EOS `[200001, 200008]`, pad `200018`, drafter mask token `201818` |

**Exact forward equations (lock these in MG-0 against `modeling_muse_glimmer.py` at the pinned
Transformers revision):**

1. **Embedding:** `x = embed_tokens.weight[token]` (BF16) followed by a **weightless RMSNorm**
   (`eps = 1e-5`, no scale) — `MuseGlimmerTextNormedEmbedding.embed_norm`.
2. **Per decoder layer** (`L` 0…51):
   - `r = x`
   - `h = CenteredRMSNorm(x, input_layernorm.weight, eps=1e-5)` where
     `CenteredRMSNorm(x,w) = rsqrt(mean(x²)+eps) * x * (1 + w)`.
   - `q = q_proj(h)` → `[32,128]`; `k = k_proj(h)` → `[2,128]`; `v = v_proj(h)` → `[2,128]`
     (all no bias).
   - **QK-norm:** weightless RMSNorm per head over `head_dim=128`, `eps=1e-5`:
     `q = rmsnorm(q)`, `k = rmsnorm(k)`, then **`q *= 3.87`**; `k` is not multiplied. `qk_scale_factor`
     is separate from the softmax scale `1/sqrt(128)`.
   - **RoPE:** only when `layer_rope_theta[L] != 0` (the 39 sliding layers), standard half-split
     `rotate_half` using `theta=500000`; NoPE on the 13 full layers.
   - **GQA attention:** 32 query heads share 2 KV heads (16 query heads per KV head). Logits scaled
     by `1/sqrt(128)`; causal mask; sliding layers also apply the 2048-window mask.
   - `attn = attn_out.reshape(4096) * sigmoid(gate_proj(h))`; `attn = o_proj(attn)` (`4096 → 6656`).
   - `x = r + CenteredRMSNorm(attn, post_attention_layernorm.weight, eps=1e-8)`.
   - `r = x`; `h = CenteredRMSNorm(x, pre_feedforward_layernorm.weight, eps=1e-5)`.
   - `mlp = down_proj(silu(gate_proj(h)) * up_proj(h))`.
   - `x = r + CenteredRMSNorm(mlp, post_feedforward_layernorm.weight, eps=1e-8)`.
3. **Final norm:** `h = RMSNorm(x, model.language_model.norm.weight, eps=1e-5)` (with scale).
4. **Logits:** `raw = lm_head(h)`; `logits = 20 * tanh(raw * 0.19611613513818404 / 20)`.

Confirmed indexing/prefixes in the checkpoint: `model.language_model.layers.<L>.self_attn.{q,k,v,gate,o}_proj`,
`...mlp.{gate,up,down}_proj`, `...input_layernorm.weight`, `...post_attention_layernorm.weight`,
`...pre_feedforward_layernorm.weight`, `...post_feedforward_layernorm.weight`,
`model.language_model.norm.weight`, `lm_head.*`. Every EXL3 linear is stored as
`<prefix>.{trellis,suh,svh,mul1}`; norm/embedding tensors are BF16.

### 0.3 Verified quantization layout and size histogram (primary SC-2.5)

`quantization_config.json` lists **417 EXL3 tensors** (52 layers × 8 projections = 416 + `lm_head`)
and **263 BF16 tensors** (norms/embedding). Stored totals:

| Component | Bytes | GiB |
|---|---:|---:|
| EXL3 text layers (`model.language_model.layers.*`) | 8,042,273,408 | 7.490 |
| EXL3 `lm_head` (5 bpw, padded N=202112) | 841,203,460 | 0.783 |
| **= Text layers + `lm_head` (the ~8.3 GiB VRAM target)** | **8,883,476,868** | **8.273** |
| BF16 `model.language_model.embed_tokens.weight` (202048×6656) | 2,689,662,976 | 2.505 |
| EXL3/BF16 quant-config total (text) | 11,573,139,844 | 10.778 |
| Vision tower/adapter/projection (from index; 6-bit EXL3/BF16) | ~1,450,862,000 | ~1.351 |
| Full primary on-disk (HF file sizes) | 13,024,001,821 | 12.130 |

Per-tensor bit-width histogram (text layers + `lm_head`):

| bpw | Tensors | Bytes | MiB | Where |
|---:|---:|---:|---:|---|
| **1.5** | 4 | 99.9 MB | 95.3 | L00/L01 `mlp.gate_proj` + `mlp.up_proj` (half-integer SC) |
| **2.0** | 39 | 942.2 MB | 898.6 | early/late attention (layers 0, 2, 45, 49), many MLP gate/up |
| **2.5** | 200 | 4,925.4 MB | 4,697.2 | dominant attention/MLP rate |
| **3.0** | 105 | 1,481.2 MB | 1,412.6 | attention early/mid, MLP down |
| **3.5** | 3 | 35.8 MB | 34.2 | L04/L29/L34 `self_attn.o_proj` |
| **4.0** | 65 | 555.0 MB | 529.3 | 13 full-attention layers × 5 projections (NoPE floor `>=4b`) |
| **5.0** | 1 | 841.2 MB | 802.2 | `lm_head` (`head_bits=5`) |

Projection summary:
- `q/k/v/gate_proj` have identical bit widths within every layer (mixed per layer: 2, 2.5, 3, 4).
- `o_proj` is mostly 3 (32 layers), 2.5 (4), 3.5 (3), 4 (13 full layers).
- `mlp.gate_proj` and `mlp.up_proj` are identical per layer (1.5, 2, 2.5, 3); `down_proj` is 2, 2.5, or 3.
- All 13 full-attention layers have all five attention projections at **4.0 bpw**.
- Every linear K dimension is a multiple of 128 and every N dimension is a multiple of 128
  (`lm_head` is padded to 202112 = 1579×128; valid vocab 202048). This is ideal for 128-K EXL3
  supertiles and 128-wide Hadamard blocks; validate the exact trellis shapes in MG-0.

### 0.4 Verified DFlash-2 drafter (`DFlash2DraftModel`)

Config (`Honkware/...-assistant-exl3-3.0bpw/config.json`, rev `0bf84e09…`):
`architectures=["DFlash2DraftModel"]`, `model_type="qwen3"`, 5 layers, hidden 6656,
intermediate 19968, 32 Q heads, **8 KV heads (not 2)**, head_dim 128, `rms_norm_eps=1e-5`,
`rope_theta=500000`, `vocab_size=202048`, `is_causal=false`, `sliding_window=2048`,
`use_sliding_window=true`, `max_window_layers=5`, `num_target_layers=52`.
`dflash_config`: `block_size=16`, `mask_token_id=201818`, `target_layer_ids=[1,13,25,37,49]`,
`conv_kernel_size=2`, `conv_group_size=16`, `selector_rank=256`, `selector_top_k=16`.
`head_bits=16` is recorded but the drafter has **no `lm_head`**; proposals score through the target's
lm_head (see below).

**Drafter weight recipe (from `quantization_config.json` + `recipe.yaml`, total 1.293 GiB):**

| Part | Format / bpw | Approx bytes |
|---|---|---:|
| `fc` `[6656, 33280]` context projection | EXL3 4 bpw | 110.8 MB |
| 5 × attention `q_proj` 6656→4096, `o_proj` 4096→6656 | EXL3 4 bpw | 5 × 27.3 MB |
| 5 × attention `k_proj`, `v_proj` 6656→1024 | EXL3 5 bpw | 5 × 8.5 MB |
| 5 × MLP `gate_proj`, `up_proj` 6656→19968 | EXL3 2.5 bpw | 5 × 83.1 MB |
| 5 × MLP `down_proj` 19968→6656 | EXL3 3 bpw | 5 × 49.8 MB |
| 5 × `attention_conv` + 5 × `mlp_conv`: `kernel_projection` `[1664,6656]` FP16 + `base_kernel` `[2,2,6656]` BF16 | FP16/BF16 | ~221.8 MB |
| `fc` norms, layer norms, q/k norms, final `norm` | BF16 | small |
| `candidate_selector.hidden_projection` `[256,6656]` FP16 | FP16 | 3.4 MB |
| `candidate_selector.predecessor_codebook` + `successor_codebook` `[202048,256]` BF16 | BF16 | **206.9 MB (197.3 MiB)** |

`quantization_config` stored sum = 1,180,533,392 B (1.099 GiB) **does not include the two selector
codebooks**; with them the checkpoint totals 1,387,980,000 B ≈ 1.293 GiB, matching the 1.388 GB
`model.safetensors` file. Important for budget: codebooks can live in pinned host RAM (ExLlamaV3
does this by default, saving ~197 MiB VRAM) or in VRAM.

**Verified DFlash-2 behavior (ExLlamaV3 `dflash2.py` + HF `muse_glimmer_assistant`):**
- Target taps: `target_layer_ids` are 0-based layer IDs; the drafter consumes the residual **after**
  layer `id` (HF `hidden_states[id+1]`), i.e. after layers **1, 13, 25, 37, 49**. Concatenate the 5
  taps to width `5 × 6656 = 33280`; project with `fc` → 6656 and RMSNorm with `hidden_norm` (with
  scale, eps 1e-5). This projected stream is the **context** fed to every draft layer.
- Block input = `[anchor_token, mask_token × 15]` (block_size 16), embedded with **raw target
  `embed_tokens.weight` without the target `embed_norm`**.
- Each of 5 draft layers is a DFlash-2 block:
  - separate grouped dynamic causal convolutions wrap attention and MLP;
  - `attn_norm` RMSNorm (with weight) → `attention_conv.prepare` → attention → `attention_conv.finish`
    added to the fp32 residual → `post_attention_layernorm` → `mlp_conv.prepare` → SwiGLU MLP →
    `mlp_conv.finish` added to residual;
  - grouped dynamic conv (`conv_kernel_size=2`, `conv_group_size=16`, `groups=6656/16=416`):
    `kernel_projection` maps hidden 6656 → `2 × 2 × 416 = 1664` values `[prepare/finish][tap][group]`;
    `output[t] = Σ_{tap=0,1} (base[mode][tap] + dyn[mode][tap, group]) * x[t-tap]`, causal over the
    active block/context rows; `base_kernel` is `[2,2,6656]`; finish adds the fp32 residual.
  - attention: `q_proj` on draft rows; `k_proj`/`v_proj` on **context + draft rows** (context K/V
    cached per layer); QK RMSNorm per head (with weight, eps 1e-5); RoPE theta 500000 applied to q
    and k; GQA 32 Q / 8 KV (4:1); softmax scale `1/sqrt(128)`; `is_causal=false` → bidirectional
    block attention over the sliding window (2048) with cached context; all 5 draft layers are
    `sliding_attention`.
- Final `norm` (RMSNorm with weight, eps 1e-5) → draft logits via the **target `lm_head`**. Per
  xe-serve's verified Muse implementation, draft logits are taken **without** the target
  `output_multiplier`/softcap (`DFlash2Config` defaults `output_multiplier=1.0`,
  `final_logit_softcapping=0.0`). Re-verify against ExLlamaV3 in MG-0; lock as a golden test.
- Selector walk (ExLlamaV3 `DFlash2Selector`): top-16 draft candidates per draft row from draft
  logits; `gate = hidden_projection(h)` `[rows,256]`; start `pred = anchor_token`;
  for each row: `score(c) = unary[c] + Σ_r pred_codebook[pred,r] * gate[row,r] * succ_codebook[c,r]`;
  pick argmax candidate, append to path, set `pred` to it. Rows are denoised in parallel by the
  draft model; selector walk is sequential across the 15 proposed tokens. Greedy proposals
  (temperature-independent) are verified by the target.

### 0.5 Memory budget, KV math, and B580 roofline

**VRAM (usable `~11.2 GiB` from 12 GB B580):**

| Item | GiB |
|---|---:|
| Text layers + `lm_head` (SC-2.5, verified bytes) | **8.273** |
| DFlash-2 EXL3/BF16 core (`fc`, 5 layers, convs, norms, hidden_proj) | **1.099** |
| Subtotal (selector codebooks in host RAM) | 9.372 |
| Optional: selector codebooks in VRAM | +0.193 |
| KV_Q8 full-attention, 64K (`429 MiB`) + SWA rings (`40.2 MiB`) | 0.458 |
| Draft KV rings, 5 layers × 2048 × 8 KV × 128 × K+V, BF16 (Q8 in parentheses) | 0.039 (0.020) |
| **64K subtotal** (codebooks host / VRAM) | 9.870 / 10.063 |
| **64K headroom** for activations + SYCL graph scratch | **~1.14 / 0.95 GiB** |
| KV_Q8 full-attention, 128K (`858 MiB`) + SWA rings | 0.877 |
| **128K subtotal** (codebooks host / VRAM) | 10.288 / 10.482 |
| **128K headroom** | **~0.91 / 0.72 GiB** |

- **64K is the comfortable target; 128K is a stretch** that requires measuring graph/scratch peak
  (`< ~0.7 GiB`). 256K/1M are out of Phase 1/2 scope on 12 GB.
- **The BF16 embedding table is the hidden budget trap.** The 8.3 GiB text figure **excludes**
  `embed_tokens` (202048×6656 BF16 = **2.505 GiB**). If it is naively put in host RAM, the host
  target `< 1.5 GiB` is already exceeded before the selector codebooks (`197 MiB`) or any scratch.
  Plan: MG-0/MG-2 must test **row-quantized embedding** (BMG-Q4 group-32 ≈ **0.70–0.72 GiB**, or
  6-bit/8-bit variants) stored in host pinned RAM with per-token row decode, plus selector
  codebooks in host pinned RAM (~0.19 GiB) → host steady state ~0.9–1.0 GiB, scratch included
  < 1.5 GiB. Keep BF16-host (2.5 GiB) only as a temporary parity fallback and label it as not
  meeting the host budget. Embedding row quantization is independent per row, so lookup stays a
  single ~3.7 KB/row gather (Q4) or ~13 KB/row gather (BF16); test quality vs BF16 in MG-2.
- **Drafter codebooks:** default to pinned host RAM (ExLlamaV3 default, saves ~197 MiB VRAM); an
  env toggle can pin them in VRAM for A/B if host latency matters. They are read-only lookup tables
  indexed by `pred`/candidate token; 15 rows × 16 candidates per round is tiny host work, but the
  selector walk should be profiled and optionally moved to a tiny GPU kernel in MG-3 if it adds
  > ~0.3 ms/round.

**KV cache math (verified):**
- Per token across 13 full layers: `13 × 2(K/V) × 2 heads × 128 = 6,656` values → FP16 **13,312 B/token**;
  KV_Q8 (int8 codes + FP16 scale per 64-dim group = `1 + 2/64 = 1.03125 B/value`) = **6,864 B/token**
  (matches the 6.7 KB/tok figure).
  - 64K: `6,864 × 65,536 = 449,839,104 B = 429.0 MiB`.
  - 128K: `858.0 MiB`; 256K: `1,716.0 MiB`; 1M: `6.70 GiB` (not feasible with weights).
- 39 SWA layers × 2048 ring slots × `2 × 2 × 128` values × `1.03125 B` = **42,172,416 B = 40.22 MiB
  total**, constant for any context length.
- Draft KV rings: 5 layers × 2048 × `2(K/V) × 8 KV heads × 128` × 2 B BF16 = **41,943,040 B = 40.0 MiB**
  (Q8 ≈ 20.6 MiB). This assumes draft context K/V is also window-bounded (ExLlamaV3 `SlidingAttention`
  rings); confirm in MG-0 from the DFlash-2 reference/cache semantics.

**B580 roofline (idealized, 456 GB/s pin, dense model):**
Dense `M = 1..16` verify reads the target weight stream **once** per step — unlike Qwen4 MoE where
`M=8` activates ~45 unique experts and multiplies traffic. Exact target stream = 8.883 GB (text
layers + lm_head); drafter stream = 1.181 GB EXL3/BF16 core (selector codebooks host).

| Effective weight BW (% of 456 GB/s) | M=1 AR step | AR ceiling | Draft pass (core) | Target+draft round | AL=3 ceiling | AL=4 ceiling |
|---|---:|---:|---:|---:|---:|---:|
| 456 GB/s (100%) | 19.5 ms | 51.3 tok/s | 2.6 ms | 22.1 ms | 136 tok/s | 181 tok/s |
| 410 GB/s (90%) | 21.7 ms | 46.2 tok/s | 2.9 ms | 24.5 ms | 122 tok/s | 163 tok/s |
| 388 GB/s (85%) | 22.9 ms | 43.6 tok/s | 3.0 ms | 26.0 ms | 116 tok/s | 154 tok/s |
| 365 GB/s (80%) | 24.4 ms | 41.1 tok/s | 3.2 ms | 27.6 ms | 109 tok/s | 145 tok/s |
| 342 GB/s (75%) | 26.0 ms | 38.5 tok/s | 3.5 ms | 29.4 ms | 102 tok/s | 136 tok/s |

- The `AL` columns are idealized memory-only ceilings; they ignore attention, norms, activation
  traffic, XMX compute, graph gaps, and draft acceptance realism (`AL` ≈ 2–4 typical at `T=0.6`,
  higher on math/code). They justify the target band (**~35–42 tok/s AR**, **~70–110+ tok/s DFlash
  on good workloads**) but are not promises. Measure every number in MG-2/MG-3 on the actual B580
  with `BATTLEMAGE_*` cold-shot methodology, n=3 medians at `T=0.6`.
- Compute check for `M=16`: dense 29.6B × 2 FLOP/param ≈ 59 GFLOP/token? Text active ≈ 27.8B →
  ~50.3 GFLOP/token (xe-serve's measured figure); `M=16` ≈ 805 GFLOP per target pass. B580 XMX
  FP16/INT8 throughput must be measured by the MG-1 microbench; if weight-BW and compute overlap
  cleanly, `M=16` stays near the one-read memory floor; if compute dominates, `M=8` buckets or INT8
  prefill/verify fallbacks are tuning knobs (never W4A4). Use M=1 vs M=2..16 row invariance gate.

---

## 1. Repository layout and isolation

### 1.1 Relocation status (done before this plan)

- **Qwen4 v1.0.5 commit `bf16590` is untouched.** `git rev-parse bf16590` is unchanged; Qwen4
  kernels/backend remain the frozen baseline. The only engine diff vs `bf16590` in the current tree
  is the already-committed post-baseline command-graph UAF fix (`51bd069`, `qwen4_gpu.cpp`), plus
  the already-committed C-ABI / BowandArrow / OpenCodeBattemage additions. No new Qwen4 changes are
  part of this relocation.
- **NemoChonk / BattleTendency is parked** under **`labs/nemochonk/`**:
  - docs moved: `labs/nemochonk/docs/battletendency-plan.md`, `battletendency-bake.md`,
    `architecture-seams-nemochonk.md`, `fixtures/nemochonk-params.json`
  - source/tests/tools mirrored under `labs/nemochonk/overlay/` (see `labs/nemochonk/README.md`)
  - CMake/CTest wiring saved in `labs/nemochonk/integration/cmake-tests.patch`
  - shared files (`include/battlemage/architecture_seams.h`, `docs/architecture-seams.md`,
    `battlemage-core/CMakeLists.txt`, `battlemage-cpu/CMakeLists.txt`, `tests/CMakeLists.txt`) restored
    to their pre-NemoChonk state; `labs/` is not built by root CMake
  - local 5.2 MB safetensors index metadata moved to gitignored `labs/nemochonk/meta/`
- **No PhantomBlood files were in BattleMage** at relocation: commit `f6504bf` removed them; they
  live outside this repository. Nothing in-tree needed archiving beyond the NemoChonk work.
- Post-relocation CPU CTest: **8/8 pass** (device, memory, tokenizer, sampling, quant,
  gpu-inference, paged-kv, qwen4), zero warnings.

### 1.2 Planned Muse-Glimmer integration layout (additive first)

New model-specific files (names indicative; lock in MG-0):

| Area | New files | Reused (unchanged where possible) |
|---|---|---|
| Runtime config/loader | `battlemage-runtime/src/muse_glimmer_config.hpp`, `muse_glimmer_gpu.h`, `muse_glimmer_gpu.cpp`, `muse_glimmer_loader.cpp` | SYCL queue/`Buffer`/`PinnedBuf`/`LargeBinaryFile`, `sycl_context.h`, command-graph helper patterns |
| Dense EXL3 kernels | `battlemage-kernels/src/kernels_exl3_dense.cpp` + declarations in `kernels.h` (or dedicated header) | existing `kernels_exl3_wpack.cpp` as the 2-bit reference; **do not modify Qwen4 W_pack layout/magic** (`BMGEWP01`) |
| Offline packing | `BowandArrow/bowandarrow/muse_exl3_pack.py` (or `tools/muse_exl3_pack.py`) | BowandArrow safetensors header reader/CLI style; new `.bmgexl3` v2 container |
| Tokenizer/chat | `include/battlemage/muse_tokenizer.h`, `battlemage-core/src/muse_tokenizer.cpp`; `muse_chat.h/.cpp` (channel renderer/parser) | existing `SamplingParams`/`sample_token` (top-p/top-k/temperature; verify deterministic seeded sampling for Leviathan), `Tokenizer` UTF-8 helpers; core tokenizer itself is new |
| DFlash-2 drafter | `battlemage-runtime/src/muse_dflash.h/.cpp` (or split `muse_dflash.cpp` + selector header) | design/plumbing patterns from `qwen4_gpu.cpp` Track C & Glimpse v1, `copy_drafter.h`, `copy_drafter` adaptive policy; **do not regress Qwen4 Glimpse/sagittarius paths** |
| Server/CLI | small additions to `tools/main.cpp`, `tools/api_server.h`, `tools/battlemage_capi.cpp` | loopback HTTP/SSE server, JSON grammar, ToolLoopGuard, `/v1/models`, `--bench-json` fields |
| Tests | `tests/test_muse_glimmer.cpp` (config/packing/CPU ref/KV/parser), optional SYCL kernel tests in `test_muse_glimmer.cpp` | existing test harness style, 0-warning build, AOT spill/FP64 audit scripts |

First bring-up should be **one new `MuseGlimmerBackend` class** with a new model-detection branch in
`Runtime` (`config.json` with `model_type` `muse_glimmer`/`muse_glimmer_text` or `architectures`
`DFlash2DraftModel`) rather than forcing Muse into `Qwen4GpuBackend` switch/flag branches. Shared
sampling, tokenizer/UTF-8, HTTP server, graphs, and EXL3 math helpers stay common; **Qwen4 code paths
remain untouched** and all 8 existing CTest tests + Qwen4 SYCL tests remain mandatory regression
gates at every milestone.

Local model directories (gitignored under `models/`):
```
models/muse-glimmer/target/        # Honkware primary files (safetensors + configs + tokenizer)
models/muse-glimmer/draft/         # Honkware assistant 3.0bpw
models/muse-glimmer/packed/        # generated .bmgexl3 v2 package + manifest
models/muse-glimmer/reference/     # optional HF reference logits/teacher-forced fixtures
```

---

## 2. Generalizing EXL3 `W_pack` beyond 2-bit (MG-1, the #1 kernel decision)

### 2.1 What Battlemage has today and why it cannot load Muse

- `battlemage-kernels/src/kernels_exl3_wpack.cpp` and `BowandArrow/bowandarrow/exl3_pack.py` are
  **hardcoded to `bits = 2` and the MoE routed-expert layout**:
  - 64-byte header `BMGEWP01`, `bits=2`, `n_layers=40`, `n_experts=256`, `embd=2048`, `ffn=512`,
    slot = 3 projections; `qwen4_gpu.cpp` rejects any `hdr.bits != 2`.
  - Tile conversion `exl3_wpack_tile_to_dpas_b` expects exactly 16 uint32 words per 16×16 tile
    (2-bit mul1), with the fixed `[0,2,4,...,1,3,...,15]` permutation; `exl3_wpack_row_raw1024`
    uses `dp4a(0x6400, x, 0x01010101)` + FP16 affine (`C=0.00676727294921875`, `D=-10.3828125`)
    applied in the DPAS epilogue with per-token activation row sums (`asum`).
  - No dense EXL3 linear kernel exists; no per-tensor bit-width parsing; no SC half-integer tiles;
    no Hadamard-128 `suh`/`svh` support for dense layers at runtime (Qwen4 applies the Hadamard input
    rotation and output epilogue outside the W_pack MoE kernel).
- Muse needs **mixed per-tensor × 8 projections × 52 layers + lm_head + drafter (5 layers + fc)**
  with widths `1.5, 2, 2.5, 3, 3.5, 4, 5` bpw; training-free and load-time-free (weights are already
  EXL3, we only repack offline, like Qwen4's W_pack cache).

### 2.2 Reference findings (`scratch/refs/` inspected; clones were re-fetched because `scratch/refs/`
was absent in this checkout)

Clone state inspected: `SergiioB/xe-serve` **`f9e3671`** (v0.19+), `sybil-solutions/exl3xpu`
**`15ded2f`**, local `references/ExLlamaV3` **`a7c9ade`** (v1.7.6). Licenses: xe-serve Apache-2.0,
exl3xpu MIT, ExLlamaV3 MIT. Findings:

1. **ExLlamaV3 v1.7.5/1.7.6 is the canonical format oracle for SC half-integer rates.**
   - `modules/quant/exl3_lib/quantize.py`: `K` is the bit rate; `frac_k(K)` returns
     `(KA, MASK=0xAAAA)` for half-integer `K = KA + 0.5` — alternating `KA` and `KA+1` bit trellis
     steps (odd positions carry the extra bit), period 16; `trellis_words(K) = 16*K` uint16 words
     per 256-weight tile. Fractional rates require codebook `mul1`.
   - `exl3_dq.cuh`: `dq8_half<KA, cb>` decodes 8 consecutive positions with two funnel-shift
     groups spanning `18 + 3*KA` bits; integer rates use 16-bit windows ending at `(t+1)*K` bits in
     the circular tile bitstream; tile value order maps `t` to `(row, col)` via
     `row = 8*((t>>1)&1) + 2*((t>>3)&3) + (t&1)`, `col = (t>>5) + 8*((t>>2)&1)`.
   - `mul1` codebook: `x = state * 0x83DCD12D`; `h = fp16(1024 + bytesum(x))`;
     `w = h * 0x1EEE + 0xC931` (fp16 values `0.00676727294921875`, `-10.3828125`), applied to
     the dot product as `C*acc + D*asum` to avoid per-weight multiply/add. Other codebooks (mcg,
     3inst) are rejected by xe-serve and unnecessary for the target; fail closed on them.
2. **`sybil-solutions/exl3xpu` (MIT) — raw trellis, templated bit periodicity, no repack.**
   - `csrc/exl3_esimd.h`: `Geo<K>` with `g=gcd(K,32)`, `D=K/g` words/period, `V=32/g` values/period,
     `G=256/V` vector lanes, `WORDS=8*K` words/tile; `static_assert(V >= 8)` **excludes K=8**
     (gcd 8 → V=4). Decodes each state via byte-level funnel/selects + `dp4a` codebook; ESIMD
     GEMV (M≤4 within vector path; MR templates 1/2/4/8) and DPAS GEMM (MB 8/16/32/64; fused
     Hadamard + split-K partial reduction); reconstruct + oneDNN/INT8 prefill for larger M.
   - `csrc/exl3_ops.sycl`: default `exl3_supported` = **only K=4 or K=6, codebook mul1**; K=2/3/5
     and other codebooks are behind `EXL3_ALL_CODEBOOKS` compile flag; fused path only K=4/6;
     Big-M path uses reconstruct + oneDNN. Its vector/DPAS kernels use raw HF layout, not a
     supertile repack, and it does not support SC half-integer bit rates (`K` is an integer
     template). Useful reference for register-level periodic bit extraction, dp4a codebook, and
     DPAS/split-K structure; **not sufficient by itself** for b=1.5/2.5/3.5 or mixed SC.
3. **`SergiioB/xe-serve` (Apache-2.0) — canonical 128-K supertile repacker + multi-bpw dense
   kernels, currently the closest design to what Battlemage needs.**
   - `src/qwen4_exl3.hpp` `exl3_pack_supertile*`: raw HF trellis `[K/16][N/16][8*bits2]` uint16 →
     packed `[(K/128)*(2*bits2)][N]` uint32; supports `bits2` (twice bpw)
     `{3,4,5,6,7,8,10,12,14,16}` → bpw `{1.5,2,2.5,3,3.5,4,5,6,7,8}`, including fractional
     b5/b7 (SC-style alternating windows) and b3. Packer uses `tile[(h_off+j)^1]` halfword order
     for both integer and fractional; requires `K % 128 == 0`, `N % 16 == 0`.
   - `src/exl3_dense_dec_sk.hpp`: Split-K dense decode (`exl3_mul1_dense_dec_sk_b4..b16` +
     `pass1_b3` for 1.5 bpw), 128-column tiles; Split-K factor depends only on `(N,K)`, never `M`,
     to keep `M=1` vs `M=2..16` rows bit-identical; pair/quad fusion kernels for b6/b8/b10/b12;
     EXL3 fast decode path is **`M <= 16`** (beyond that it drops to prefill kernels; xe-serve
     documents the M=16 cliff for EXL3).
   - `kernels/exl3_dense_prefill_l2.cl`: L2-strip dequant once per 128-K block into DPAS B images,
     `b4,b5,b6,b7,b8,b10,b12,b14,b16` for INT8 W8A8 and exact FP16 prefill; **no b3 strip** in the
     prefill list (b3 is decode-only in xe-serve; use reconstruct/FP16 fallback for 1.5 bpw prefill).
   - `docs/EXL3-CONVERSION-GUIDE.md`: xe-serve loads EXL3 directly from HF safetensors (no repack
     step; repacks in host RAM at load), **only `mul1` codebook**, rejects mcg/3inst/legacy; notes
     `L2-strip` was silicon-tested only on B70 (`bmg_g31`); B580 (`bmg_g21`, 20 cores, 12 GB)
     passes 0-spill but is not tuned/validated. Their Muse-Glimmer live receipts are on 1×/2×
     Arc Pro B70 using EXL3 **4.0bpw** and **5.0bpw** checkpoints, not Honkware's SC-2.5 mixed-rate
     checkpoint. So the bit-width coverage is proven in code for b4..b16, b5/b7 fractional, and b3
     decode-only, but **SC-2.5 mixed-rate Muse on B580 is new ground**.
   - Also relevant: xe-serve's Muse playbook notes dense-model decode is memory-bound, no CPU-cold
     path, `--no-vision` for text-only, and EXL3 M>16 falls off the fast decode cliff. Do not copy
     B70 performance numbers to B580 (32 vs 20 Xe cores, 608 vs 456 GB/s).

### 2.3 Decision: EXL3 dense `W_pack` v2 + `.bmgexl3` v2 container

**Do not touch Qwen4's `BMGEWP01` layout or its `bits=2` kernels.** Add a parallel dense format and
kernel family so Qwen4 v1.0.5 cannot regress:

1. **Offline repacker (Python, streaming, no weights held in VRAM):**
   - Input: EXL3 safetensors shards + `quantization_config.json` + `model.safetensors.index.json`
     (for target/draft; text-only for target — skip `model.vision_*`, optionally record that they
     were skipped).
   - Validate fail-closed: `quant_method == "exl3"`, `codebook == "mul1"`, versions/metadata sane,
     `mul1` marker present once per tensor, `mul1_multiplier` matches `0x83DCD12D`, trellis shape
     `[K/16, N/16, 8*bits2]` and dtype int16, `suh`/`svh` FP16 shapes `[K]`/`[N]`,
     `bits2 = round(2*bits_per_weight)` is integer and in supported set, shapes `K%128==0`,
     `N%16==0`. Record exact per-tensor `bits2`, source dtype/name, hashes.
   - Pack to canonical 128-K supertile `[(K/128)*(2*bits2)][N]` uint32 (same construction as
     xe-serve `exl3_pack_supertile`; this is the natural DPAS-blocked layout), preserve `suh`/`svh`
     FP16; optionally record paired/fused tensor groups when two or more projections share `suh`
     and `bits2` (target Q/K/V/G per layer, MLP gate/up; drafter k/v, gate/up). Verify in MG-0
     whether target Q/K/V/G `suh` vectors are identical (README mentions fused Q/K/V/G attention
     tying); if not identical, keep separate input Hadamard transforms.
   - Output **`.bmgexl3` v2 package** (new magic, e.g. `BMGEGL02`; design to be finalized MG-0):
     - 64/128-byte aligned header: magic, version, flag bits (text-only, layout=supertile), tensor
       count, blob offset/size, vocab/model dims, config hash;
     - tensor table: `name_id`, `role` enum (embed/lm_head/q/k/v/gate_attn/o/gate_mlp/up/down/fc/
       conv_selector/norm), `K`, `N`, `bits2`, `is_fractional` (bits2 odd), `mul1`, data offset
       (trellis), `suh` offset, `svh` offset, optional fused-group id; 128-byte alignment per
       tensor for cacheline/XMX operands;
     - raw BF16/FP16 tensors for norms / convs / selector / (optional) embedding section;
     - JSON manifest sidecar or embedded table with SHA-256 per section, total sizes, source file
       hashes, and `quantization_config` provenance; loader validates size/hash and fails closed.
   - Support two package variants: target text-only `.bmgexl3` (8.27 GiB EXL3 + separately stored
     embedding strategy) and drafter `.bmgexl3` + selector/FP16 attachments (1.29 GiB).
2. **Kernel family (`kernels_exl3_dense`)** templated on `bits2` / `(KA, fractional)`:
   - Required `bits2`: **`3, 4, 5, 6, 7, 8, 10`** for primary + drafter (1.5, 2, 2.5, 3, 3.5, 4, 5 bpw).
     Also instantiate `12, 14, 16` (6, 7, 8 bpw) only if we want to support SC-3.0/5.0 or future
     tensors; keep compile time/binary size bounded by a per-model descriptor table so only used
     widths are dispatched (template instantiations can still cover all 10).
   - Bitstream decode:
     - integer `bits2=2K`: 16-bit windows at `(t+1)*K` bits (same as ExLlamaV3 reference);
     - fractional `bits2=2KA+1`: alternating `KA`/`KA+1` windows, `MASK=0xAAAA` period 16, odd
       positions carry the extra bit (ExLlamaV3 `dq8_half` pattern); `mul1` only;
     - codebook: `st * 0x83DCD12D` → `dp4a(0x6400, x, 0x01010101)` → fp16 affine factored into
       `C*acc + D*asum` epilogue (no per-weight FP32); `suh` Hadamard-128 input transform and
       `svh` output Hadamard + scale in epilogue; FP32 accumulation; no FP64;
     - **oneAPI 2026.3 hazard:** do not emit `llvm.fshl` vector funnel shifts in ESIMD; use the
       existing byte-view shift pattern (`esimd_shrd8_u32` / masked shifts) from
       `kernels_exl3_wpack.cpp` and validate with `ocloc` + AOT `.spv` scan. This bit-window code
       is the main VLD risk.
   - **Decode / dense verify (`M=1..16`):**
     - Persistent per-output-tile WG(s) stream 128-K supertiles; each 16×16 tile decoded to XMX
       DPAS B operand (or vector-domain for M=1 if faster on B580), K-loop order fixed; `asum` per
       input row computed once from the rotated activation and reused across N tiles;
     - `M=1` path and rows inside `M=2..16` must execute the **same per-row arithmetic order**
       (no M-dependent K-split selection or reduction order). This is the `ndiff=0` foundation
       for speculative verify. Verify bit-identical rows `M=1` vs `M=16` in MG-1.
     - Parallelism for B580 (20 Xe2 cores, 12 GB): tile outputs by 128-column strips; for narrow
       projections (`k_proj`/`v_proj` N=256 = only 2 strips, drafter or target) use **split-K**
       (Split-K count depends only on `(N,K)`, not M) and/or fused multi-projection calls:
       - Target per layer: `Q|K|V|Gate` share identical `bits2` (2/2.5/3/4 depending on layer) and
         input; fuse into one quad-projection launcher with one input Hadamard (`suh` shared if
         verified equal; otherwise group only equal-`suh` shards), one K/V split-K pass.
       - `o_proj` separate; MLP `gate|up` fused pair (identical widths per layer; SwiGLU in
         epilogue); `down_proj` separate; `lm_head` dedicated kernel with fused top-k / top-64
         logits + output multiplier/softcap (for target) and raw top-16 candidate extraction (for
         drafter).
       - Drafter per layer: `k|v` fused pair (5 bpw, N=1024 total), `q` (4 bpw), `o` (4 bpw),
         `gate|up` fused (2.5 bpw, SwiGLU), `down` (3 bpw), `fc` 4 bpw.
     - Split-K partial buffers in FP32; deterministic ordered reduction.
   - **Chunked prefill (`M=32..128+`, and prompt chunks up to chosen size):**
     - First implementation: **exact FP16 strip dequant + XMX GEMM** (works for all widths including
       b3/1.5 bpw), or reconstruct dense tiles to FP16 in L2/SLAM strips, matching xe-serve's
       exact-FP16 L2-strip idea. This is the parity-safe default, especially for small prompts.
     - Optional second path (MG-2/3): **INT8 W8A8** XMX prefill for `bits2 ∈ {4,5,6,7,8,10}` after
       a quality gate (xe-serve reports ~1.9× linear speedup at +0.17% NLL, 97.2% top-1 on their
       model, but that is not our gate); b3/1.5 bpw stays on exact FP16 strip. Never W4A4.
   - **CPU reference for tests:** add a small, independent CPU EXL3 decoder covering all `bits2`
     values (integer and `KA+0.5`) and verify offline-repacked trellis (and fused supertile
     layout) against:
     - ExLlamaV3 `reconstruct()`/reference decode if a CUDA machine is available locally/remote
       (golden vectors can be generated offline), and/or
     - an independent NumPy/PyTorch reference implementing ExLlamaV3's bit-window rules; embed
       golden hashes/vectors for unit tests that do not need torch at runtime.
   - **Byte-accounting sanity:** per 16×16 tile, `bits2` bits/weight means 8*K? in uint16 terms
     16*bpw = 8*bits2 uint16 = 4*bits2 uint32; per 128×16 column strip: 2*bits2 uint32 per column.
     The packer outputs exactly that; assert total package bytes ≈ sum over tensors
     `K*N*bits2/16 + 2*K + 2*N` + headers.

3. **MG-1 acceptance gates (standalone, before any Muse model work):**
   - Repacker unit tests on synthetic trellis tiles for bits2 `3,4,5,6,7,8,10,12,14,16`: integer
     and fractional bit windows decode bit-identically to the reference on all 256 tile positions;
     shape/align/fail-closed tests; byte-size checks.
   - SYCL/ESIMD AOT `bmg-g21` kernels: 0 spill (`ocloc`), 0 FP64 (extract `.spv` modules and grep
     FP64/double), no `llvm.fshl` VLD failures.
   - Standalone GPU parity vs CPU reference for representative shapes:
     `6656×4096` (q), `6656×256` (k/v), `4096×6656` (o), `6656×19968` (gate/up), `19968×6656`
     (down), `33280×6656` (fc), `6656→202112` (lm_head), plus drafter shapes; for every `bits2`
     present in target/draft recipes; `M=1`, `M=7`, `M=16`, and prefill `M=512/4096`.
   - Bit-exact row invariance: `M=1` output equals each row of `M=2/8/16` (or documented exact
     FP32 accumulation equality), and no M-dependent kernel path for `M≤16`.
   - Microbench on B580: achieved GB/s for each shape/width at M=1 and M=16 (target: maximize
     toward pin bandwidth; measure, do not assume B70 numbers), % of 456 GB/s, runtime for a full
     52-layer target pass. Record in `docs/muse-glimmer-bench.md` or plan progress log.

---

## 3. Dense hybrid attention and split KV_Q8 pool (MG-2)

### 3.1 Exact equations (from HF reference, pinned in MG-0)

See §0.2. Key traps to test individually in `tests/test_muse_glimmer.cpp`:
- **Embedding norm is weightless**; layer input/pre-FFN norms are **centered** `(1 + w)` with
  `eps=1e-5`; post-attention/post-FFN norms are centered with `eps=1e-8`; final norm is standard
  RMSNorm with scale `eps=1e-5`.
- **QK-norm** is per-head weightless RMSNorm `eps=1e-5`, `q *= 3.87` **only on q**, before RoPE;
  softmax scaling is `1/sqrt(128)` (do not merge with `qk_scale_factor`).
- **NoPE**: full-attention layers (indices 3,7,…,51) have `layer_rope_theta=0`; only sliding
  layers rotate at `theta=500000`; use the half-split `rotate_half` convention (not interleaved).
- **Attention gate**: elementwise `sigmoid(gate_proj(h))` multiplied into the attention output
  before `o_proj`.
- **Sliding mask**: `kv > q - 2048` and causal `kv <= q` → 2048 keys including self.
- **LM head**: 202112 padded columns; use first 202048 only; apply `20*tanh(logits*0.196116…/20)`.
  Draft logits use raw target `lm_head` (no multiplier/softcap) — verify and lock.

### 3.2 Split KV_Q8 layout

- **Reuse** Battlemage's verified KV-Q8 format (`battlemage-kernels/include/kernels.h` paged/QSA
  helpers, `kernels_sycl.cpp` quantize/dot kernels): signed int8 codes + FP16 scale per **64-dim
  group** (2 groups per head_dim 128). Bytes/value = `1 + 2/64 = 1.03125`.
- New Muse-specific pools (do not touch Qwen4's pools):
  - **Full attention (13 layers):** per layer 2 KV heads × 128 dim; K and V codes each
    `[max_ctx, 2, 128]` int8; scales `[max_ctx, 2, 2]` fp16 (2 groups). Total `6,864 B/token`
    across 13 layers. Support contiguous `max_ctx` at 64K/128K; page or ring later if needed
    (one lane initially; prefix cache optional stretch).
  - **Sliding attention (39 layers):** fixed **2048-slot ring per layer**; write at
    `pos & 2047`; attention reads the last `min(pos+1,2048)` slots; mask uses logical positions to
    avoid stale-slot reads. Total **40.22 MiB** for all 39 layers regardless of context.
  - **Draft KV (5 layers):** 8 KV heads × 128; window ring 2048 slots; BF16 (40.0 MiB) or Q8
    (~20.6 MiB) — compare accuracy/perf; context+draft attention. Context K/V is per layer from
    projected taps; when a new draft round starts, transient draft rows overwrite only the
    temporary block slots/crop (match ExLlamaV3 crop semantics). Confirm exact draft cache
    behavior in MG-0.
- Attention kernels (new, GQA-aware):
  - `M=1` decode: Split-KV FlashDecoding for full layers (13 layers grow with context) and direct
    ring attention for SWA; GQA 32 q heads / 2 kv heads = 16 query heads per KV head → each KV row
    is reused by 16 q heads (must exploit; do not loop 32× over KV). QK dot in FP32 from int8 codes
    × scales; online softmax (FP32); PV accumulation.
  - `M=2..16` verify: rows share KV; implement batched query rows with GQA reuse, per-row causal/
    window masks including speculative verify positions. Must be **row-invariant** (same KV dot
    order per row regardless of M) for `ndiff=0`.
  - Prefill: chunked causal/SWA attention; reuse existing XMX FlashAttention / Split-K patterns
    where dims fit (`head_dim=128`, GQA 2 KV), or implement simple correctness-first FP32/Q8
    prefill kernel in MG-2 then optimize in MG-3. Start with exact reference parity over speed.
- Memory checkpoints in MG-2: at 4K/64K/128K record allocated pools, scratch, graph scratch, DXGI
  usage; 64K must fit with healthy margin; 128K pass/fail gate with measured headroom.

---

## 4. Native DFlash-2 (`block_size=16`) + CopySuffixDrafter (MG-3)

### 4.1 What to reuse vs generalize from Qwen4's verified Glimpse v1 / sagittarius-a stack

Battlemage already has verified pieces for Qwen4:
- GGUF `MXFP4` DFlash-2 (`sagittarius-a.gguf`, block_size 8, 5 layers, hidden 2048, 2 KV heads)
  with `dflash_gconv`, `dflash_qkv_norm_rope`, `dflash_attn`, `dflash_top16`, tap capture and
  graph-captured verify in `qwen4_gpu.cpp` + SYCL kernels, and exact top-16.
- `Glimpse v1` directory checkpoint (`xedraft_config`, QAT W4A16, compact LM head, host AR32
  micro-decoder, `xedraft_ar32.h`, suffix ring) with graph-captured draft/propose and its own
  vocab map; Test 17 covers gconv injection, exact top-64, AR32/suffix ring.
- `CopySuffixDrafter` (`battlemage-runtime/src/copy_drafter.h`): zero-alloc multi-order open
  addressed suffix table + 16K history ring, orders `{16,8,6,4,3}`, ramp+backoff, `max_draft`
  currently clamped to **7** for Qwen4's M≤8 verify.
- Qwen4 runtime speculative verification with greedy lossless acceptance and sampled paths,
  `SPEC_MODE`, `--bench-json` stats.

**Reuse principles:**
- Keep Qwen4 DFlash/Glimpse/sagittarius code and constants intact; do not widen/alter existing
  kernels in place if it risks Qwen4 parity. Build a new `MuseDFlash` module (shared low-level
  helpers only where identical semantics):
  - **Context encoder:** 5 target taps [layers 1,13,25,37,49] × 6656 → concat 33280 → `fc`
    (EXL3 4bpw linear, using MG-1 kernels) → RMSNorm `hidden_norm` (weight, eps 1e-5).
  - **Target tap capture:** during target prefill/verify, capture post-layer residual after layers
    1,13,25,37,49. For prefill, stream `fc` over prompt chunks and fill the draft context KV rings
    (only last 2048 positions matter due to draft SWA; do not store all tokens × 5 taps). For
    decode/verify, maintain a 5-tap ring of the last 2048 tokens (5 × 6656 × 2048 × 2 B ≈ 136 MiB
    if stored BF16 — **avoid**; instead ingest taps into draft K/V rings incrementally as tokens
    commit, or store compact BF16 last-window only when needed; verify memory). Alternative:
    keep only last 2048 raw taps in host RAM? 136 MiB host counts against budget; better update
    draft KV cache incrementally per committed token segment. Plan MG-3 to design incremental
    context KV append with exact crop/rollback on speculative verify.
  - **Draft block (5 layers, hidden 6656, GQA 32/8, head_dim 128, sliding 2048, RL=1e-5, RoPE
    500000):** implement each layer with:
    - RMSNorm with weight → fp16 activation (matching ExLlamaV3 residual fp32, normed fp16);
    - two grouped dynamic causal convs (attn/mlp) with `kernel_size=2`, `groups=416`:
      `kernel_projection` `[1664,6656]` FP16 ≈ 22.15 MB ×2 per layer (linear via XMX FP16), base
      kernel `[2,2,6656]` BF16; conv kernel computes `Σ_tap (base+dynamic)*x[t-tap]` across 16-channel
      groups (vectorizable `float4`/SLM); fuse finish-conv with residual add;
    - attention: QKV projections via EXL3 kernels (q 4bpw, k/v 5bpw), QK RMSNorm with weight,
      RoPE, GQA 4:1, BF16/FP32 K/V rings (or Q8 test), context+draft concatenation, bidirectional
      block attention over sliding window, `o_proj` 4bpw;
    - MLP: gate/up 2.5bpw fused pair + silu*up → down 3bpw;
    - final RMSNorm (weight) → target `lm_head` raw logits (5bpw EXL3, padded 202112, truncate
      202048; **no target output_multiplier/softcap** for draft scores per xe-serve; lock with
      parity test).
  - **Selector:** `candidate_selector.hidden_projection` FP16 `[256,6656]`; top-16 candidates from
    each draft row's raw logits; predecessor/successor codebooks BF16 `[202048,256]` (host pinned
    by default; 197.3 MiB). Walk 15 draft rows sequentially from anchor token; produce proposals
    `K ≤ 15`. Implementation can start on host (pointers to pinned codebooks) with exact parity;
    optionally a tiny GPU kernel later. Top-16 per row must be exact and deterministic (lowest id
    tie-break matching Qwen4 kernel semantics).
  - **Draft input embeddings:** raw target `embed_tokens` rows (no `embed_norm`) for anchor + mask
    token 201818 × 15. If target embedding is quantized/host-resident for target model, drafter
    needs raw BF16 rows of the same embedding for 16 token IDs per round — easiest: keep a small
    host-side BF16 copy? Can't store 2.5GiB; use target embed storage (quantized Q4 host decode is
    slightly different from raw BF16: **draft input must match reference raw BF16 embedding** for
    parity; alternatively keep BF16 embed in pinned host (2.5 GiB) temporarily in MG-3 parity,
    then decide quantization tolerance or host-mapped/mmap file page cache for those 16 rows).
    This couples the embedding strategy to DFlash parity: highlight in MG-0 decision.
  - **CopySuffixDrafter:** generalize `copy_drafter.h` limits from 7 to **15** drafts (configurable
    clamp; leave Qwen4 default at 7), support `block_size=16` verify M≤16; keep zero-alloc table;
    consider `table_bits=17/18` and `hist_bits=18` (still ~few MiB host) if copy hit rate benefits;
    reuse/port the history-only adaptive policy from xe-serve `muse_spec_policy.hpp` ideas
    (context-copy vs DFlash choice, draft K length adapt, no clock dependence; deterministic from
    prompt/history) as an optional env-gated policy in MG-3, default measured and documented.
    `xedraft_ar32.h` hash-suffix ring is optional alternative; CopySuffixDrafter remains the
    required baseline.
  - **Speculative engine:** verify M = K+1 ≤ 16 rows in one target pass (dense weights once).
    Target graph capture for M=1..16 (and draft propose graphs); dynamic position device metadata
    or Qwen4 graph pattern. Draft KV rollback/crop after partial acceptance; target KV commit
    compacted rows; keep all state graph-safe.

### 4.2 Lossless verification at T=0 and T>0

- **Greedy `T=0`:** proposals are deterministic DFlash-selector/copy tokens. Verify with target
  argmax per row; accept the leading matching run; always emit one bonus token from the target row
  after the last accepted draft position. Gate: **`ndiff = 0`** vs serial `M=1` AR with identical
  cold-shot prompts, including at 64K context; bit-identical target weights/quant path; note
  M=1 vs M=2..16 row invariance from MG-1.
- **Sampled `T>0` (Leviathan):** treat each proposal token as a **point-mass (one-hot) draft
  distribution `q`** (DFlash selector and CopySuffix produce T-independent tokens; ExLlamaV3 notes
  this is trivially lossless at every temperature). At target row `t`, accept proposal `x` with
  probability `min(1, p_target(x)/q(x)) = p_target(x)`; if accepted, advance; on first rejection,
  sample from the residual `norm(max(0, p_target - q))` = target renormalized over `vocab \ {x}`
  (equivalently sample target, reject/repeat if it draws `x`), emit that token, stop verifying
  further drafts, and resume from the target row. Use a stateless RNG keyed by
  `(seed, absolute_position, token/candidate?)` for reproducibility and exact marginal parity.
  Validate via (a) fixed-seed parity with an independent reference verifier, (b) distributional
  tests (chi-square/empirical marginals vs direct target sampling) on small synthetic logits, and
  (c) end-to-end `T=0.6` repeated-seed statistics. Never report `T>0` parity as `ndiff=0` unless
  using the same coupled RNG construction (Qwen4/xe-serve use coupled Gumbel-max for bit-exact
  sampled parity; Battlemage may implement coupled sampling later as stretch, but MG-3 must prove
  correct marginal sampling, not claim greedy-style equality).
- **No W4A4** / lossy activation shortcuts in accept path; verify target logits are identical to
  AR path for the same prefix.

### 4.3 MG-3 benchmark matrix (cold-shot, B580)

Run cold-shot protocol (unseen prompts, fresh process/cache per measurement; report exact
commands/env, weights hashes, commit, `n=3` medians at `T=0.6`; `T=0` single-run parity):

| Axis | Values |
|---|---|
| Workloads | `prose`, `code`, `json`, `math`, `file_edit`, `post4k` (long prompt), `64K+` needle recall |
| Mode | `AR M=1`; `DFlash-2 (T=0)`; `DFlash-2 (T=0.6, n=3 median)`; optional `CopySuffix`-focused `file_edit`; optional `DFlash 4.0bpw` if headroom |
| Metrics | TTFT ms, prefill tok/s, decode mean/median/p10/peak tok/s, accepted tokens/round AL, draft ms, verify ms, target/draft/expert stats (n/a dense), free VRAM, peak host RAM, per-round `ndiff` at T=0 |
| Gates | T=0 `ndiff=0` on all prompts; M=1 AR quality gate pass; 64K needle recall pass; 128K fit/fail documented; no disk spill, no CPU expert path; host steady state target <1.5 GiB (see §0.5) |

Performance gates (to confirm against measured MG-1 microbench; targets):
- M=1 AR median **≥ 35 tok/s** on B580 (`code`/`prose` at 4K context), stretch 42.
- DFlash T=0.6 median **≥ 70 tok/s** on `code`/`math` (stretch 100+), with realistic AL reported;
  do not publish headline numbers without cold-shot raw outputs and sampler settings.
- Report `T=0.6` n=3 medians; never mix greedy and sampling results.

---

## 5. Tokenizer, channel-scoped parser, and OpenAI SSE (MG-0 tokenizer, MG-4 API)

### 5.1 Tokenizer (verified facts)

- Checkpoint ships `tokenizer.json` (28.1 MB), `tokenizer_config.json`, `chat_template.jinja`;
  `tokenizer_class: TokenizersBackend`.
- `tokenizer.json` model: BPE, vocab **200,000** entries + **2,048 added special tokens** =
  total **202,048**; **439,802 merges**; ByteLevel decoder; pre-tokenizer = Unicode regex
  (letters/numbers with contractions, 1–3 digit runs, punctuation with `[\r\n/]*`, whitespace runs)
  followed by ByteLevel (`add_prefix_space=false`, `use_regex=false`).
- Special IDs verified: BOS `<|begin_of_text|>` 200000; EOS `<|end_of_text|>` 200001 + `<|eot|>`
  200008; pad 200018; `<|eom|>` 200007; `<|start|>` 200022; `<|message|>` 200023;
  `<|image|>` 200090; `<|patch|>` 200092; `<|finetune_right_pad|>` 200018. (Confirm full table in
  MG-0 against `added_tokens`.)
- Implementation choice: new `MuseTokenizer::load_tokenizer_json(path)` in core, parsing JSON
  (reuse a small new JSON reader; do not drag NemoChonk lab code into main tree without review),
  building byte-level BPE ranks and added-token trie/longest-match. The existing GGUF BPE loader
  (`battlemage-core/src/tokenizer.cpp`) handles `llama-bpe`/`qwen2` heuristics but not this exact
  HF pre-tokenizer; implement an exact pre-tokenizer (Unicode categories/properties + contractions)
  in C++ or via a small vendored regex engine/table (decide in MG-0; no external runtime download).
  Gate: encode/decode corpus parity (English, code, JSON, Unicode/emoji, special-token boundaries)
  vs HF `tokenizers` reference, including all chat-template prompt strings.

### 5.2 Channel-scoped chat format and parser

Verified from `chat_template.jinja` (same template base/primary; primary replaces
"reasoning effort" with "reasoning strength" in system instructions):

- System prompt starts `<|start|>system<|message|>...<|eot|>` with Meta attribution, knowledge
  cutoff / current date, optional tools (`<atem:function_calls>` instructions), reasoning strength
  line, valid recipients list.
- Message channel grammar:
  - user: `<|start|>user<|message|>{content}<|eot|>`
  - system/developer: `<|start|>system<|message|>{content}<|eot|>`
  - tool result: `<|start|>tool {name}<|message|><tool_output name="{name}">\n{content}\n</tool_output><|eot|>`
  - assistant reasoning channel: `<|start|>assistant to=self<|message|>{reasoning}<|eom|>`
  - assistant commentary / channel: `<|start|>assistant to=commentary<|message|>{text}<|eom|>`
  - assistant final: `<|start|>assistant to=user<|message|>{content}<|eot|>` (inside multi-message
    turns `to=user` can end with `<|eom|>` and a final `<|eot|>` on last channel)
  - tool call: `<|start|>assistant to={function_name}<|message|><atem:function_calls>\n
    <atem:invoke name="{name}">\n<atem:parameter name="{arg}">value</atem:parameter>\n
    </atem:invoke>\n</atem:function_calls><|eom|>` (multiple parallel calls = separate
    `<|start|>assistant to=...` messages within one turn)
  - generation prompt = `<|start|>assistant` (model continues from there, emitting channels).
- Reasoning strength map in template: `low → 8`, `medium → 32`, `high → 256`, `xhigh → 512`
  (default `xhigh`); template raises on unsupported values. These are **not** Qwen4 `think` tags
  and not NemoChonk low/high/max. Implement template-equivalent renderer (including `esc` of
  `<|`, `<image>`, `<video>` and header/attribute escaping) and verify exact string match vs
  Jinja outputs on prompt fixtures.
- Streaming parser for CLI + OpenAI API:
  - consume token IDs atomically for special tokens; state machine starts in assistant turn,
    waits for `<|start|>`, role/recipient until `<|message|>`, then buffers channel content until
    `<|eom|>` or `<|eot|>`/EOS (200001, 200008);
  - `to=self` → `reasoning_content` deltas; `to=user` → `content`; `to=commentary` → commentary/
    content (define mapping: likely `content` unless API has commentary field; document);
    `to=<tool_name>` with `<atem:function_calls>` XML → OpenAI `tool_calls` (id, type function,
    function.name, function.arguments JSON reconstructed from `<atem:parameter>` values with
    booleans/nulls/JSON objects/strings; stream partial JSON arguments safely);
  - handle malformed/truncated channels, EOS without `<|eot|>` (finish_reason length), tool
    results next turn, parallel tool calls, and partial UTF-8 token pieces.
- Server:
  - existing `tools/api_server.h` loopback-only HTTP/SSE (`127.0.0.1`); invoke with
    `--serve --port 18080` per target contract (`127.0.0.1:18080`). Add Muse parser wiring for
    `/v1/chat/completions` SSE deltas (`reasoning_content`, `content`, `tool_calls`, finish_reason,
    `[DONE]`) and CLI `--chat` streaming; `/v1/models` identifies Muse-Glimmer; strict JSON
    grammar/ToolLoopGuard hooks must work with the Muse tokenizer (token-id/bitmask interfaces);
  - preserve existing Qwen4 API behavior/tests (model-specific parser selected by `model_type`).

---

## 6. Phased milestones and quality gates

### MG-0 — Inspect & lock the model contract (no engine code yet beyond docs/scripts)

**Goal:** turn every assumption in §0 into pinned fixtures/scripts so MG-1..MG-4 have exact ground
truth.

Tasks:
1. Download primary (`SC-2.5bpw`), drafter (`assistant-exl3-3.0bpw`) and reference `config.json`,
   `quantization_config.json`, `model.safetensors.index.json`, `modeling_muse_glimmer.py` +
   `modeling_muse_glimmer_assistant.py`, tokenizer/template files; pin commits/SHA-256 in
   `docs/muse-glimmer-audit.md` (weights themselves remain gitignored under `models/`).
2. Lock exact tensor inventory (names, shapes, dtypes, bit widths per tensor, padding
   `lm_head` 202112 vs vocab 202048, vision tensors skipped, BF16 norms/embed), validate against
   the actual safetensors headers (not just `quantization_config`); produce a compact JSON manifest
   fixture + expected per-tensor bit histogram in `docs/fixtures/muse-glimmer-manifest.json`
   (metadata only, no weights).
3. Lock exact forward equations from the pinned HF code; write independent NumPy/PyTorch reference
   forward for tiny synthetic config (e.g., 4 layers, small hidden/vocab, mixed layer types) and
   golden logits for: centered RMSNorm, qk-norm/qk_scale_factor, sliding-window boundary,
   NoPE vs RoPE, sigmoid attention gate, post norms, embedding norm, final norm + output
   multiplier + softcap. Include DFlash-2 tiny block golden (tap concat/fc/hidden_norm, dynamic
   grouped conv, context+draft KV attention mask, selector walk, raw lm_head).
4. Lock drafter contract: tap capture indexing (`hidden_states[id+1]`), raw embed without
   `embed_norm`, raw target lm_head without multiplier/softcap, draft `is_causal=false`/sliding
   mask semantics, draft cache crop behavior, selector codebook placement, exact drafter recipe
   (q=4,k/v=5,o=4,up/gate=2.5,down=3,fc=4, conv FP16/base BF16, hidden_proj FP16, codebooks BF16).
5. Verify target `Q/K/V/G` `suh` identity hypothesis (README "fused Q/K/V/G tying") from actual
   weights or quantization metadata; record whether input Hadamard can be shared or per-shard.
6. Decide embedding placement to satisfy host budget: evaluate row-quantized embed (BMG-Q4/6-bit/
   8-bit) vs BF16-host fallback; measure quality impact on a small teacher-forced panel vs BF16
   reference; document choice and expected host/VReam bytes.
7. Write standalone Python/CPU EXL3 reference decoder for all `bits2` values (integer and SC
   half-integer) and confirm against ExLlamaV3 corpus/one known tensor (if CUDA available
   off-machine, generate golden vectors; otherwise check against ExLlamaV3 reference formulas
   and xe-serve container bytes).
8. Record license/usage policy constraints in the audit doc; verify derived abliterated model
   usage obligations.

Exit gates: all configs/tensors/bit widths/equations locked; tiny-reference goldens committed as
small JSON/py fixtures (no weights); embedding plan and go/no-go for MG-1..3 documented.

### MG-1 — Generalized multi-bpw EXL3 dense `W_pack` v2 (offline packer + kernels)

**Goal:** load and run any EXL3 `mul1` tensor at bits2 `{3,4,5,6,7,8,10,(12,14,16)}` on B580 for
`M=1`, `M=2..16`, and prefill, with bit-exact CPU-reference parity and zero spill/FP64.

Deliverables:
- `muse_exl3_pack.py` producing `.bmgexl3` v2 packages + manifest/hashes; tests on synthetic and
  real target/drafter tensors.
- `kernels_exl3_dense.cpp` (ESIMD/X MX) with integer and half-integer SC decode, Hadamard input/
  output, fused QKVG / K,V / gate+up / lm_head top-k options, split-K deterministic only on
  `(N,K)`, `M=1..16` row-invariant decode, exact FP16 strip prefill (and optional INT8 strip after
  quality check).
- `tests/test_muse_exl3.cpp` standalone GPU/CPU parity + microbench + `ocloc` spill audit + zero-
  FP64 `.spv` audit.

Exit gates:
- Packer/unit tests pass for all widths; bit window decode matches reference bit-for-bit.
- GPU outputs match CPU reference on representative shapes/widths: bit-exact for integer fp16
  decode path where defined; documented tolerance for FP16 accumulation vs CPU; `M=1` row equals
  `M=16` rows bit-for-bit.
- `ocloc` 0 spill on `bmg-g21` for every dispatched kernel; zero FP64 in extracted SPIR-V; oneAPI
  2026.3 VLD clean.
- B580 microbench table recorded: GB/s per projection/width at M=1 and M=16, estimated full-layer
  time; no claim of full-model speed yet.

### MG-2 — Muse-Glimmer 30B text engine, `M=1` AR, split KV_Q8

**Goal:** run primary target text-only on B580 with correct outputs and memory, before
speculation.

Deliverables:
- `MuseGlimmerConfig` parser + strict validation (layer types/rope list/num layers/norms/quant
  manifest), `.bmgexl3` loader, text-only skip vision.
- Host embedding path + selector/none; tokenizer loader & template renderer; CLI `--model
  models/muse-glimmer/packed/target --chat ... --tokens ...`.
- 52-layer M=1 forward: MG-1 EXL3 dense kernels, centered RMSNorm kernels, QK-norm+RoPE/NoPE,
  GQA attention with split KV_Q8 pools (39 SWA rings + 13 full pools), sigmoid gate, SwiGLU, final
  norm + lm_head softcap + sampler (T=0 greedy and T=0.95/64 top-p/k), KV append; first 4K context.
- Reference parity harness: layer-by-layer / final logits vs HF/NumPy reference on small prompts
  (teacher-forced), tokenizer prompt parity; quality sanity gate.

Exit gates (all must pass):
1. **Teacher-forced logit parity** on a small prompt suite vs an independent reference (same
   EXL3 dequantized weights or BF16 reference with documented SC quant gap): report cosine/max
   abs/mean abs/KL; lock concrete thresholds in MG-0 (e.g., argmax/top-1 agreement high, KL within
   published SC-2.5 KL ballpark, no layer drift beyond tolerance).
2. **4-tier quality & refusal sanity gate** (exact prompt suite in test script):
   - arithmetic `17*23 = 391` exact;
   - `is_prime` code/task correct;
   - strict JSON output parses and conforms;
   - C++20 `Cache` debug task produces valid compilable/plausible C++ no refusal/hallucinated
     compile errors.
3. **Token/stop/prompt behavior:** EOS 200001/200008 stop, pad handling, channel output parses
   (basic); no crash on long prompts.
4. **Memory:** 4K/64K KV_Q8 fit; 64K headroom reported; no spill; host steady state target
   <1.5 GiB (embedding decision proven); 128K fit result documented (pass with measured margin or
   explicit fix list).
5. **Regressions:** Qwen4 CPU 8/8 + Qwen4 SYCL tests still pass; no Qwen4 code changes.

### MG-3 — Native DFlash-2 (`3.0bpw`) + CopySuffixDrafter + SYCL graphs (`M=1..16`)

**Goal:** lossless speculative decoding on B580 with dense one-pass verify; benchmark matrix.

Deliverables:
- `MuseDFlash` loader for drafter `.bmgexl3` package + FP16 conv/base/norm/selector attachments;
  `CopySuffixDrafter` extended to K≤15 (Qwen4 defaults untouched).
- Tap capture after target layers 1,13,25,37,49; `fc`+`hidden_norm` context ingest into draft KV
  rings; draft 5-layer block with dynamic grouped convs, context+draft GQA attention, RoPE,
  selector walk; target lm_head raw draft logits; draft KV crop/rollback.
- Target verify M=2..16 and draft propose graphs; command graph replay with dynamic positions;
  runtime policy for K/adaptive backoff; CLI/bench-json reporting (`drafted`, `accepted`, AL,
  draft/verify ms, `ndiff`).
- Lossless verification: T=0 greedy accept-while-match `ndiff=0`; T>0 Leviathan sampled
  verification (one-hot q) with seeded reproducibility/marginal tests.
- Benchmark report (`docs/muse-glimmer-bench.md`) with cold-shot matrix.

Exit gates:
- `T=0` `ndiff=0` across all matrix prompts vs serial M=1 AR (same weights/quant/tokenizer),
  including 64K needle prompt; M=1 vs M=16 row invariance verified.
- T>0 (T=0.6) sampler correctness test passes; n=3 medians recorded for prose/code/json/math/
  file_edit/post4k.
- 64K+ needle recall exact; 128K KV fit documented.
- No spill, zero FP64, graph capture doesn't change outputs (eager vs graph `ndiff=0`).
- Performance gates per §4.3; if below gate, report honest numbers + bottleneck profile before
  optimizing.

### MG-4 — Channel-scoped OpenAI SSE API, docs, HQ push

**Goal:** usable local server and documented release state.

Deliverables:
- `MuseTokenizer` + exact template renderer + channel parser end-to-end; `tools/api_server.h`
  model-specific SSE handling at `127.0.0.1:18080` (`--serve --port 18080`) for chat completions,
  streaming reasoning/content/tool calls, strict JSON smoke, `/v1/models`, `/health`.
- CLI parity: `--chat`, `--prompt`, `--bench-json` fields for Muse (prefill/decode, spec stats,
  memory, quant/tensor info, tokenizer path).
- Docs: `docs/MODELS.md` support matrix (Muse-Glimmer primary + drafter, DFlash-2, requirements,
  commands), `README.md`, `docs/README.md`, `docs/roadmap.md` / new model doc; plan progress log
  with real receipts; explicit non-goals (vision deferred to Phase 2, 1M KV out of scope, no
  continuous batching unless separately scheduled).
- HQ push: publish docs/plan/results per operator instruction (static docs only; no HQ runtime
  dependency or hidden endpoints in public docs).
- Optional Phase 2 (after MG-4 sign-off): Muse vision tower/adapters (`vision_tower`,
  `vision_adapter`, `vision_projection`) with 6-bit EXL3 or BF16 host residency, image tokens
  `<|image|>/<|patch|>`; not part of MG-0..4.

Exit gates: API smoke test passes with a real prompt + tool call + stream; docs build/link check;
full CPU + SYCL AOT regressions green; operator sign-off.

---

## 7. Risks, open decisions, non-goals

| Risk / decision | Detail / mitigation |
|---|---|
| **SC half-integer EXL3 + b3 prefill** | Primary uses 1.5/2.5/3.5 bpw (bits2 3/5/7) beyond current Battlemage 2-bit W_pack and beyond exl3xpu default. Mitigate with ExLlamaV3 `frac_k` spec + phase 1 standalone tile parity; support b3 prefill via exact FP16 strip/reconstruct because xe-serve's prefill strip list starts at b4. |
| **OneAPI 2026.3 VLD / `llvm.fshl`** | Generalized bit-window extraction will tempt funnel-shift intrinsics; Qwen4 already hit `llvm.fshl` VLD failure. Reuse byte-view `esimd_shrd8` pattern; verify with `ocloc` + AOT .spv zero-FP64/spill script each kernel. |
| **B580 kernel tuning** | xe-serve/xl3xpu numbers are B70 (32 cores/608 GB/s); B580 has 20 cores/456 GB/s and 12 GB. Narrow K/V projections (N=256) starve without split-K/QKVG fusion; L2 size/workgroups differ. MG-1 microbench on B580 before MG-2. |
| **Host RAM <1.5 GiB vs BF16 embed** | Embedding 2.505 GiB not included in 8.3 GiB VRAM; must solve via host row-quantized embed (~0.7–0.95 GiB) or accept temporary fallback (2.5 GiB, misses target). Also drafter needs raw BF16 embed rows for block input vs target quantized embed — decide in MG-0. |
| **VRAM 128K / headroom** | At 128K, KV+SWA ~0.88 GiB + core 9.37–9.56 GiB leaves 0.7–0.9 GiB for activations/scratch/graphs. 64K is safe target; 128K must be measured, fall back to 64K max or reduce scratch, never page experts. 1M out of scope. |
| **DFlash-2 exactness details** | Target tap indexing (`hidden_states[id+1]`), raw embed without embed_norm, raw target lm_head without output multiplier/softcap, draft sliding/bidirectional mask, context KV crop/rollback, selector top-16 tie-break — all locked in MG-0 and tested against generated HF/ExLlama golden outputs. |
| **T>0 exactness** | Greedy `ndiff=0` is straightforward; T>0 needs mathematically correct Leviathan acceptance/resampling with one-hot q and deterministic RNG. Do not label T>0 as `ndiff=0` unless coupled Gumbel parity is implemented; test statistical exactness + seeded reproducibility. |
| **Tokenizer Unicode pre-tokenizer** | HF tokenizer uses Unicode-property regex + ByteLevel; existing C++ tokenizer lacks this. Build exact tokenizer or table; gate on corpus parity. |
| **License / usage policy** | Card tags Apache-2.0 but Muse Glimmer Usage Policy applies; verify before publishing weights/packs/derivatives; never commit weights. |
| **Vision / unused tensors** | `model.vision_tower`, `vision_adapter`, `vision_projection` are not needed for text-only Phase 1; skip them in the packer and verify fail-closed behavior when they are absent. |

**Non-goals for Phase 1 (MG-0..4):** vision encoder/images, 1M context, multi-lane/continuous
batching, W4A4/INT4 activation shortcuts, changing Qwen4 v1.0.5 code paths, and re-enabling
NemoChonk work in shared engine files.

---

## 8. Immediate next actions after sign-off

1. **MG-0** (start here): download metadata/config/tokenizer files; generate verified manifest +
   tensor inventory; write tiny reference forward & golden fixtures (including DFlash-2 block and
   selector walk); decide embedding placement; write `docs/muse-glimmer-audit.md`.
2. **MG-1**: implement streaming `.bmgexl3` v2 repacker first (pure CPU tests, no model weights
   needed for synthetic tiles), then the ESIMD/XMX dense kernel templates starting with `bits2=4`
   (2bpw, known W_pack reference) and `bits2=5` (SC 2.5) / `bits2=3` (1.5), then all widths.
3. Build the MG-1 parity/microbench test target on `bmg-g21`; do not start MG-2 layer code until
   W_pack dense parity + zero-spill/FP64 gates pass.
