# BattleTendency — architecture exploration & implementation plan

> **Status:** planning only — nothing in this document is implemented yet.
> **Target model:** **BattleTendency** = Battlemage's custom text/code build of **Mistral Neo / NemoChonk**
> (`Mistral 5 Nano Preview`, `NemoChonk-Nano-95B-A7B`).
> **Companions:** [`battletendency-bake.md`](battletendency-bake.md) (Path B recipe), [`architecture-seams.md`](architecture-seams.md) (shared runtime seams), [`MODELS.md`](MODELS.md) (support matrix).

This plan combines the repository's existing Phase 4 notes with the **actual upstream NemoChonk config** (verified
2026-12-30 from `mistralai/NemoChonk-Nano-95B-A7B-Preview/params.json` and public NemoChonk engine notes). Where
older notes gave rough block counts, this document uses the real config and calls out the differences.

---

## 1. How BattleTendency is supposed to work

### 1.1 What it is

- **Upstream base:** Mistral's `NemoChonk-Nano-95B-A7B-Preview` — **95.2B total text MoE, 6.7B active per token**
  (100.2B including the MTP head + 30-layer Pixtral vision tower), **1,048,576-token** context, n4-v6 (tekken,
  ~262k vocab) tokenizer, multimodal input (text+image) upstream.
- **Upstream precision:** MXFP4 routed experts, MXFP8 dense layers, BF16 linear-attention paths; official
  consolidated safetensors are ~63.3 GB across 4 shards. Standalone EXL3 community packs are ~41–46 GB.
- **BattleTendency (Path B):** Battlemage's own **text/code-focused** build of that model:
  1. **Patched dense trunk** from `CreeJee Arm H4` — combine `Heretic-Uncensored` + orthogonal `Concise v2` into
     the exact patched trunk (all **312 dense trunk matrices**; full trunk weights, not only a rank-64 LoRA).
     **Freeze `w_decay` and `w_beta` on all 32 `w_gdp_in` tensors.** Reference for pure 72-writer abliteration:
     `OpenUncensored` `abliteration_edit.safetensors`.
  2. **Calibrated mixed-precision routed experts** — use Phase 3 transcripts (coding, Rust/SYCL, JSON tool calls,
     RE) to measure expert importance; keep hot code experts in Q4 / higher bitrate, cold experts in low-bit
     (`GSQ-RCO` / 2–3-bit mixed EXL3/BMG). Target package size: **~35 GB on disk**.
  3. **Text/code only** — skip the 30-layer Pixtral vision encoder (no image tower in the BattleTendency build).
  4. **Compressed MTP drafter** — prefer the compressed **1.08–1.80 GB** MTP variant over the 3.53 GB Q8_0 GGUF
     drafter; keep speculative decoding lossless.
  5. **New battle-tested behavior** — `--effort low|high|max` reasoning levels and agent-friendly tool calling.
- **License:** upstream weights are under the **Mistral 5 Ecosystem Open-Weight License** (not MIT; separate terms
  for large commercial / model-as-a-service use). Battlemage code stays MIT; **never commit or redistribute base
  weights** in this repo — ship conversion/bake scripts, patches, manifests, and instructions only.

### 1.2 Verified upstream architecture (from `params.json` + public NemoChonk engine notes)

| Part | NemoChonk-Nano-95B-A7B (actual config) |
|---|---|
| Backbone | **40 Transformer blocks / 72 sublayers**: `hybrid_layer_pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"` → **32 GDP linear-attention mixers (`M`) + 8 sparse MQA full-attention mixers (`*`) = 40 mixer layers**, **28 shortcut latent MoE FFNs (`E`) + 4 dense FFNs (`-`)**, and **8 mixer-only blocks** with no FFN |
| Hidden size | `d_model = 3072`, wide residual with **3 streams** (`num_residuals=3`, retention init `0.999`, max forget `0.1`, write init scale `0.01`, no wide embedding) |
| GDP-3 linear attention | 24 QK heads (`head_dim=128`) + 24 V heads (`head_dim=64`), conv kernel `4`, Mamba2 output gate, softplus decay, **`num_householder = 3`** (rank-3 Householder delta-product, 3-step); constant recurrent state per lane |
| Sparse MQA + DSA | 16 Q heads, **1 KV head**, `head_dim=256`, **NoPE** (`nope`), **DSA indexer**: 4 heads × 128 dim, top-k **2048** keys, FP8 indexer + FP8 group-128 KV cache; ~**4,224 bytes state per token** across the 8 sparse-MQA layers |
| Dense FFN (4 blocks) | squared-ReLU / clamped ReLU² (`ffn_type=squared_relu`, clamp scale `16`), `hidden_dim=12288` |
| Shortcut latent MoE (28 blocks) | **512 routed experts, top-10 + 1 shared expert**; `expert_latent_dim=768` squeeze/expand with latent RMSNorm, `expert_hidden_dim=4096`, `routed_scale=3.16`, normalized-sigmoid router + load-balancing bias (`router_bias_space=score`), `shortcut_moe_pos1=true`, `ffn_type=squared_relu` |
| Embeddings / LM head | `vocab_size=262144`, untied embeddings, `unemb_logits_in_fp32=true`; tekken (`n4-v6`) tokenizer |
| MTP | **1-layer sequential MTP**, depth `3`, is MoE with shortcut + DSA top-2048; upstream pairs it with a 48k-vocab NVFP4 draft head + lookup drafter |
| Vision (skip for BattleTendency) | 30-layer Pixtral tower, hidden 2048 / intermediate 6144, 16 heads, patch 14, 2×2 patch-merge projector, image size 1540 |
| Context | 1,048,576 tokens in checkpoint; state ≈ 4,224 B/token ≈ **4.125 GiB per full 1M lane** (before account resident weights) |
| Upstream sampling / reasoning | Recommended `temperature=1.0`, `top_p=1.0`, `min_p=0.005`; reasoning effort **low / high / max (default high)**; Mistral reasoning parser; tool-call format `bracket_args`: `[TOOL_CALLS]{fn}([CALL_ID]{id})?[ARGS]{json}` |

**Correction to older repo notes:** `battletendency-bake.md` / `architecture-seams.md` describe "44 blocks" and
"4 dense MLPs" loosely. The real config has **40 blocks / 72 sublayers** as above (32 GDP + 8 MQA = 40 mixer
layers; 28 MoE + 4 dense FFN sublayers; 8 mixer-only blocks). Treat the actual `params.json` + tensor index as
the source of truth when implementing.

### 1.3 How it maps onto Battlemage today

| Model piece | Existing Battlemage building block | Gap / work needed |
|---|---|---|
| 3-stream wide residual | Qwen4 4-stream Hyper-Connections kernels (`kernel_hc_*`, `res_hc`) | Generalize to `ResidualSpec { streams=3, retention, max_forget, write_init }`; retention/forget update math is new |
| GDP-3 linear attention | Qwen4 GDN 1-step recurrence + chunk prefill | New mixer: 3-step rank-3 Householder delta-product, conv1d kernel 4, Mamba2 output gate, softplus decay; constant per-lane state + rollback |
| Sparse MQA + DSA | QSA FlashAttention XMX / KV-Q8 / indexer-style kernels | 16Q/1KV/HD256 NoPE; DSA top-2048 indexer (4h×128, FP8); sparse paged FP8 group-128 KV; ~4.2 KB/token |
| Dense clamped ReLU² | Dense MLP kernels | New activation (squared ReLU clamp 16), 12288 hidden |
| Shortcut latent MoE | Qwen4 grouped paired-tile MoE + tiered expert arena + `.bmgq4` disk cache | Dual-input shortcut, 3072→768 squeeze / latent RMSNorm / 768→4096 experts / expand, 512 experts top-10 + shared, normalized-sigmoid router + bias, routed scale 3.16 |
| LM head / embeddings | Dense `lm_head` + argsort argmax | 262,144 vocab: chunked/fp32 unembed, optional 5-bit EXL3 stacked LM head, embedding lookup strategy |
| MTP | Qwen4 `blk.40` MTP + spec decode loop | New 1-layer MoE MTP block (depth 3) + 48k NVFP4/compressed draft head; lossless verifier + rollback |
| Tokenizer / chat | GGUF BPE tokenizer + Qwen4/Llama templates | Mistral **tekken `tekken.json`** tokenizer + n4-v6 vocabulary; effort tags; `bracket_args` tool parser |
| Vision | — | **Explicitly omitted** in BattleTendency v1 (text/code only) |

---

## 2. Implementation plan

### Phase 0 — Pin facts, make decisions, prepare assets

- [ ] Store a pinned reference snapshot of upstream `params.json` + a reduced tensor-name/shape inventory in
      `docs/` or a small fixture (no weights, no huge files).
- [ ] Confirm the exact available base assets and provenance for BattleTendency Path B:
      `NemoChonk-Nano-95B-A7B-Preview` checkpoint, `CreeJee Arm H4` (Heretic-Uncensored + Concise v2), and
      `OpenUncensored` reference patch. If any artifact is unavailable, document it and adjust Phase 5.
- [ ] Decide format strategy for bring-up:
      - **Preferred:** stream-convert official safetensors → Battlemage native `.bmg` package with a manifest
        (dense trunk resident, routed experts in an indexed tiered bank, LM head, MTP separately) so Path B
        patches/quantization can be applied in tensor space before baking.
      - **Optional fast probe:** add read support for Unsloth NemoChonk GGUF (UD-Q2_K_XL / UD-Q3_K_XL) if that is
        cheaper for first end-to-end smoke; keep `.bmg` as the real BattleTendency target.
- [ ] Make scope cuts explicit for v1:
      - text/code only, **no Pixtral vision**;
      - single-user / single-lane first; multi-lane later;
      - context tiers: start **4K/8K**, then **32K/64K**; treat 1M-token context as a later host-state tier
        (1M state alone ≈ 4.1 GiB/lane) — not an initial bring-up goal;
      - no DEC/FP64; stick to BF16/FP16/BMG-Q4/Q3/Q2/EXL3 paths available on B580.
- [ ] Update `docs/battletendency-bake.md` / `docs/architecture-seams.md` with the verified architecture facts.

### Phase 1 — Model spec, config parser & tokenizer

- [ ] Add a `ModelSpec`/`NemoChonkConfig` C++ parser (JSON parser already lives in `tools/api_server.h`; factor a
      small reusable JSON reader if needed):
      - parse `dim`, `n_layers`, `head_dim`, `hidden_dim`, `n_heads`, `n_kv_heads`, `vocab_size`,
        `max_position_embeddings`, `hybrid_layer_pattern`, `gdp`, `dsa`, `moe`, `residual`, `mtp`, `vision_encoder`.
      - expand `hybrid_layer_pattern` into ordered sublayer descriptors (`MixerKind` = GDP-3 / sparse-MQA,
        `FfnKind` = dense-ReLU² / shortcut-MoE / none).
- [ ] Add Mistral tekken tokenizer (`tekken.json`) support: encode/decode, special tokens, chat template for
      system/user/assistant/tool, reasoning-effort markers (`low|high|max`), `bracket_args` tool-call parsing
      (`[TOOL_CALLS]{fn}([CALL_ID]{id})?[ARGS]{json}`) and stream parsing.
- [ ] Unit tests: pattern parser (exact 72-symbol pattern → counts 32/8/28/4/8), odd patterns rejected, synthetic
      tiny NemoChonk config round-trip, tokenizer fixture tests.

### Phase 2 — Reference math + tiny synthetic parity harness

Before touching 95B weights, make every new block provably correct on tiny dims:

- [ ] Implement a Python (or independent C++) reference for the NemoChonk block math:
      wide-residual 3-stream update, GDP-3 (conv4, softplus decay, 3× rank-3 Householder, Mamba2 output gate),
      sparse MQA + DSA top-2048 indexer (FP8 group-128 KV), clamped squared-ReLU² dense MLP,
      shortcut latent MoE (squeeze 3072→768, latent RMSNorm, 512 top-10 + shared, normalized sigmoid router,
      bias, routed scale 3.16), untied embedding + FP32 unembed, 1-layer MoE MTP.
- [ ] Add C++ CPU reference kernels in `battlemage-cpu/` (scalar, no FP64 requirements in runtime kernels) and
      compare against the reference on small dims: max abs/rel error, cosine, argmax.
- [ ] Add golden tests:
      - wide residual retention/forget/rollback;
      - GDP-3 single-step and chunked-prefill vs step-by-step parity;
      - DSA indexer top-k selection vs reference;
      - shortcut MoE routing (top-10 + shared, routed scale, bias);
      - tiny end-to-end random-weight model logits vs reference.
- [ ] Extend `battlemage-test-qwen4`-style test executable (new `battlemage-test-nemochonk`) so CPU 0-warning
      `-Wall -Wextra -Werror` gate stays green.

### Phase 3 — GPU kernels & engine integration (Arc B580 SYCL/XMX)

Work bottom-up, each kernel measured against its CPU reference before composing:

1. **Wide residual 3-stream kernel** — generalize HC kernels with `ResidualSpec`; retention/forget state in
   registers/SLM; test parity and no-spill.
2. **GDP-3 mixer** — causal conv1d (k=4) projections, 3× Householder delta-product recurrence, softplus decay,
   Mamba2 gate; fused projection kernels; chunk-prefill formulation (reuse GDN WY/chunked-prefill patterns);
   per-layer constant state (host/VRAM pool), ping-pong snapshots for rollback.
3. **Sparse MQA + DSA** — QKV projections (16Q / 1KV / HD256, NoPE), DSA indexer (4×128, FP8 scores → top-2048
   keys), sparse FlashAttention XMX kernel templated for HD=256; paged FP8 group-128 KV cache (~4.2 KB/token
   target); causal masking for prefill.
4. **Dense ReLU² MLP** — squared-ReLU clamp-16 kernel fused with gate/up/down projections (XMX prefill + GEMV
   decode), 12288 hidden.
5. **Shortcut latent MoE** — squeeze 3072→768 + latent RMSNorm; router (normalized sigmoid + bias, top-10/512 +
   shared, routed scale 3.16); expert gate/up 768→4096 and down 4096→768 + expand back to 3072 + dual-input
   shortcut path; reuse **grouped paired-tile XMX MoE** and **tiered expert storage** (VRAM arena + pinned host
   spillover + overlapped NVMe reads) from `qwen4_gpu.cpp`, generalized for NemoChonk expert layout and 28 layers.
6. **Embedding + LM head** — 262k embedding lookup + FP32 logits unembed; support chunked/streamed LM head (VRAM
   budget); add `min_p` sampling (upstream recommends `min_p=0.005`) and effort controls.
7. **Engine dispatch** — replace Qwen4-only branches in `Runtime`/`qwen4_gpu` with a `ModelBackend` dispatch on
   `ModelKind`/`ModelSpec`; preserve existing Qwen4 paths untouched behind their own backend.
8. **MTP / speculative decode** — 1-layer MoE MTP block, depth 3, draft head; verify/rollback + lossless
   acceptance identical to Qwen4's contract; measure draft acceptance before enabling by default.
9. **Continuous batching / API** — single-lane first; loopback API/C ABI accept NemoChonk model dir; multi-lane /
   long-context KV pooling is a later optimization.

**Definition of done for engine bring-up:** tiny random-weight NemoChonk test passes CPU+GPU parity, then a
real converted text-only NemoChonk package loads and generates coherent text on the B580 with measured memory
(no spill/leak, stable decode) and real tok/s numbers recorded.

### Phase 4 — 95B bring-up on the B580 (text-only, non-custom)

- [ ] Write `tools/nemochonk_convert.py` (or extend BowandArrow with a model plugin): stream official safetensors
      shards (never load 63 GB into RAM), map tensor names, skip vision tensors, quantize/transcode into
      Battlemage package:
      - dense trunk/resident tensors: 4–6 bit / EXL3/BMG-Q4/Q3 or BF16 where required for parity;
      - routed experts: indexed per-layer/expert bank (BMG-Q4/Q3/Q2 or EXL3) suitable for streaming;
      - LM head / embeddings / MTP separate.
      Emit manifest with SHA-256, config, tensor table, quant report.
- [ ] Measure actual package sizes vs 12 GB VRAM / 16 GB host RAM:
      resident dense trunk + LM head + hot expert slots + KV state in VRAM; pinned host spillover bounded;
      cold experts streamed from NVMe (reuse overlapped positional read + background writer).
- [ ] Benchmark real numbers: load time, prefill/decode tok/s warm/cold, expert hit rates, disk reads, peak RAM,
      VRAM budget, context scaling (4K → 32K/64K). Record in `docs/` (no invented numbers).
- [ ] First sanity gates: coherent chat, `echo`/code prompt, JSON, tool-call bracket_args, needle recall at
      supported context.

### Phase 5 — Bake BattleTendency (Path B custom model)

- [ ] Build the **dense trunk patch pipeline**:
      - apply `CreeJee Arm H4` exact patched dense matrices (312) combining `Heretic-Uncensored` + orthogonal
        `Concise v2`; use full trunk weights (not rank-64 LoRA);
      - **freeze `w_decay` and `w_beta` on all 32 `w_gdp_in` tensors** (assert in script + unit check);
      - record per-tensor provenance and the `OpenUncensored` 72-writer abliteration reference.
- [ ] Build the **routed-expert calibration + mixed-precision baker**:
      - collect Phase 3 transcripts (coding, Rust/SYCL, JSON/tool calls, RE) and run forward passes over the
        converted model to log router scores and per-expert activations;
      - compute per-expert importance; assign hot code experts to Q4/higher-bit, cold experts to low-bit
        (`GSQ-RCO` / 2–3-bit EXL3/BMG); consider sensitive-layer boost (upstream measured top-8 sensitive MoE
        layers `L03,L04,L05,L07,L10,L12,L32,L33`; +0.5 bit there gave ~1.5 GiB tradeoff — verify on our pipeline);
      - emit `quant_report.json` (per-layer bits, size, sensitivity) and aim for **~35 GB** total package.
- [ ] **Skip vision** in the bake; keep MTP compressed (**1.08–1.80 GB** target), drop 3.53 GB Q8_0 drafter unless
      needed for a temporary bring-up check.
- [ ] **Baking verification gates** (must pass before calling it BattleTendency):
      1. activation drift on low-bit experts vs FP16/BF16 reference (per-layer and end-to-end logits/KL/NLL);
      2. MTP draft acceptance + lossless exactness vs greedy target;
      3. `--effort low|high|max` behavior and tool-call/JSON smoke tests;
      4. manifest SHA-256 verification (extend BowandArrow-style manifest/verify tooling for BattleTendency).
- [ ] Package as `models/battletendency/` on disk (gitignored) + release docs; **do not commit weights**.

### Phase 6 — Integrate with CLI, C ABI, API server & OpenCode

- [ ] CLI: `battlemage.exe --model models\battletendency --chat ...`, `--serve`, `--effort low|high|max`,
      `--tokens`, `--ctx`; `--bench-json` fields extended for NemoChonk (GDP/MoE/MTP stats).
- [ ] `battlemage_capi.dll`: `bm_load` recognizes BattleTendency package; `bm_generate_messages` uses
      tekken/bracket_args chat template, effort levels, tool calls.
- [ ] `OpenCodeBattlemage`: register `battletendency` model (display name `BattleTendency — Mistral Neo (NemoChonk version)`),
      default effort; verify `/v1/chat/completions`, tools, streaming.
- [ ] Update `docs/MODELS.md` support matrix from planned → supported only after gates pass.

### Phase 7 — Validation, benchmarks & release

- [ ] Test matrix: CPU 0-warning build, SYCL AOT build, all old Qwen4 tests unchanged, new NemoChonk unit/tiny
      tests, full-model smoke, MTP lossless, long-context tiers, memory/no-spill/no-FP64 checks.
- [ ] Benchmarks: prefill/decode/load/RAM/VRAM at 4K, 32K, 64K (and longer if feasible); compare against
      Qwen4 baseline and any reference runner available locally; record exact environment and commits.
- [ ] Docs: update README/MODELS/roadmap, archive quant report and manifest, tag release when the user approves.

---

## 3. Risks, blockers & open decisions

| Item | Risk / decision |
|---|---|
| **Licensing** | NemoChonk weights use the Mistral 5 Ecosystem Open-Weight License. Do not redistribute weights; verify obligations for custom abliterated derivatives before publishing. Code/scripts stay MIT. |
| **Model availability** | `CreeJee Arm H4` / Heretic-Uncensored + Concise v2 patches and `OpenUncensored` reference must be obtained/verified before Phase 5; otherwise engine bring-up still proceeds on stock NemoChonk and custom bake waits. |
| **Hardware fit** | 95B model on **12 GB VRAM + 16 GB RAM + NVMe** is the core engineering challenge: resident dense trunk + LM head + hot experts in VRAM, cold experts streamed. Success depends on expert cache hit rates; measure early (Phase 4) before baking the custom model. |
| **Context length** | 1M-token context ≈ 4.1 GiB state per lane at 4,224 B/token, on top of weights. Plan starts at 4K–64K; multi-lane/1M needs KV/state offload and is out of v1 scope. |
| **Precision mapping** | Upstream MXFP4/MXFP8/BF16 don't map 1:1 to B580 formats. Use BMG-Q4/Q3/Q2/EXL3/BF16/FP16; prove parity on dense/tiny paths first; keep FP64 out of runtime kernels. |
| **Scope creep** | Do **not** start Pixtral vision, 1M context, multi-lane serving, or full abliteration until text-only NemoChonk works end-to-end on B580. |
| **Old docs** | Repo notes had approximate architecture counts; the new plan and verified config must be the reference. |

---

## 4. Recommended first week (ordered)

1. Commit this plan + verified config facts; update `battletendency-bake.md` / `architecture-seams.md` counts.
2. Add `NemoChonkConfig` parser + hybrid-pattern tests + `docs/fixtures/nemochonk-params.json` (tiny metadata).
3. Add Python reference math + C++ CPU kernels/tests for wide residual, clamped ReLU², GDP-3, sparse MQA/DSA,
   shortcut latent MoE (tiny dims) — this de-risks Phase 3 before GPU work.
4. Start `nemochonk_convert.py` streaming converter for text-only weights + manifest writer; validate tensor
   inventory on the official index without downloading the whole checkpoint if possible.
5. Probe memory/bandwidth feasibility with a small converted slice or tiny synthetic GPU test before the full
   95B download.
