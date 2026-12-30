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

- [x] Store a pinned reference snapshot of upstream `params.json` at `docs/fixtures/nemochonk-params.json`
      (verified 2026-12-30; the full 5.2 MB `consolidated.safetensors.index.json` inventory was also pulled to the
      local, gitignored `models/nemochonk-meta/` for inspection).
- [ ] Add a **reduced** tensor-name/shape inventory fixture under `docs/fixtures/` (no weights, no huge files).
- [ ] Confirm the exact available base assets and provenance for BattleTendency Path B:
      `NemoChonk-Nano-95B-A7B-Preview` checkpoint, `CreeJee Arm H4` (Heretic-Uncensored + Concise v2), and
      `OpenUncensored` reference patch. If any artifact is unavailable, document it and adjust Phase 5.
- [x] Decide format strategy for bring-up (decision 2026-12-30):
      - **Preferred / chosen:** stream-convert official safetensors → Battlemage native `.bmg` package with a manifest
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
- [x] Update `docs/battletendency-bake.md` / `docs/architecture-seams.md` with the verified architecture facts.

### Phase 1 — Model spec, config parser & tokenizer

- [x] Add a reusable strict JSON parser (`include/battlemage/json.h`, `battlemage-core/src/json.cpp`) and remove
      the need to copy the `api_server.h` mini parser for config/manifest work.
- [x] Add a `NemoChonkConfig` C++ parser (`include/battlemage/nemochonk.h`,
      `battlemage-core/src/nemochonk_config.cpp`):
      - parses `dim`, `n_layers`, `head_dim`, `hidden_dim`, `n_heads`, `n_kv_heads`, `vocab_size`,
        `max_position_embeddings`, `hybrid_layer_pattern`, `gdp`, `dsa` (+ sharing list), `moe`, `residual`
        (wide residual), `mtp` (+ DSA), `vision_encoder`, `quantization`, `converted`.
      - expands `hybrid_layer_pattern` into 40 `NemoBlockSpec` blocks / 72 sublayers with tensor-layer indices
        (`mixer_sublayer`, `ffn_symbol_sublayer`, `ffn_tensor_sublayer`; MoE fused into its mixer's tensor layer).
      - exposes `to_model_seams()` and extends `architecture_seams.h` with verified residual/GDP/shortcut-MoE/DSA/MTP
        parameters.
- [ ] Add Mistral tekken tokenizer (`tekken.json`) support: encode/decode, special tokens, chat template for
      system/user/assistant/tool, reasoning-effort markers (`low|high|max`), `bracket_args` tool-call parsing
      (`[TOOL_CALLS]{fn}([CALL_ID]{id})?[ARGS]{json}`) and stream parsing.
- [x] Config unit tests: pattern parser (exact 72-symbol pattern → counts 32/8/28/4/8), odd/malformed patterns
      rejected, synthetic tiny NemoChonk config round-trip, seam mapping (`battlemage-test-nemochonk-config`).
- [ ] Tokenizer fixture tests.

### Phase 2 — Reference math + tiny synthetic parity harness

Before touching 95B weights, make every new block provably correct on tiny dims:

- [x] Independent NumPy reference for core primitives (`tools/nemochonk_reference.py`):
      wide-residual read/write, GDP-3 decay/beta + full projected mixer step with causal conv, clamped-ReLU² and
      dense MLP, normalized-sigmoid+bias router, full shortcut latent MoE, DSA scores/top-k, sparse MQA attention,
      gated grouped RMSNorm.
- [x] C++ CPU reference kernels for those primitives (`battlemage-cpu/include/nemochonk_cpu.h`,
      `battlemage-cpu/src/nemochonk_cpu.cpp`), checked against Python-generated golden values.
- [ ] Remaining reference work: FP8 E4M3/UE8M0 indexer + group-128 KV cache quantization emulation, full DSA
      indexer writer/selector state, full layer/block composition with projections, untied embedding + FP32
      unembed, 1-layer MoE MTP, tiny end-to-end random-weight logits.
- [x] Golden tests (`tests/test_nemochonk_cpu.cpp`): wide residual read/write; GDP-3 3-token sequence vs Python
      golden + state sums + clone determinism; MoE routing tie-break/bias/scale; shortcut latent MoE output/route;
      DSA scores/top-k ties; sparse MQA attention; gated grouped RMSNorm.
- [ ] Remaining golden tests: FP8 cache path, chunked-prefill vs step-by-step on GPU, tiny end-to-end logits.
- [x] New CPU reference test target `battlemage-test-nemochonk-cpu` (and `battlemage-test-nemochonk-config`), both
      compiled with the existing 0-warning `-Wall -Wextra -Werror` gate and green.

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

---

## 5. Progress log

### 2026-12-30 — Phase 0/1 foundations + Phase 2 CPU reference primitives

**Added**

- `docs/fixtures/nemochonk-params.json` — pinned copy of upstream `mistralai/NemoChonk-Nano-95B-A7B-Preview/params.json`
  (no weights). Local ignored metadata: `models/nemochonk-meta/consolidated.safetensors.index.json` (60,861 tensors,
  4 shards, 63.28 GB BF16/MXFP4/MXFP8 checkpoint).
- `include/battlemage/json.h` + `battlemage-core/src/json.cpp` — strict JSON DOM parser (escapes, surrogate pairs,
  number grammar, nesting limit) for configs/manifests/tokenizer metadata.
- `include/battlemage/nemochonk.h` + `battlemage-core/src/nemochonk_config.cpp` — verified NemoChonk config parser,
  hybrid pattern → 40 blocks / 72 sublayers, DSA sharing mapping, sublayer tensor indices, seam bridge.
- `include/battlemage/architecture_seams.h` — extended `ResidualSpec`/`RecurrentSpec`/`AttnSpec`/`MoeSpec`/
  `SpecDecodeSpec`/`ModelSeams` and added `MixerKind::SPARSE_MQA`.
- `battlemage-cpu/include/nemochonk_cpu.h` + `battlemage-cpu/src/nemochonk_cpu.cpp` — FP32 CPU reference kernels:
  RMSNorm, LayerNorm, clamped-ReLU², linear, wide residual read/write, clamped-ReLU² MLP, normalized-sigmoid+bias
  router, full shortcut latent MoE, GDP-3 decay/beta + causal conv + 3-step Householder mixer step, DSA score/top-k,
  sparse MQA attention, gated grouped RMSNorm.
- `tools/nemochonk_reference.py` — independent NumPy reference used to generate golden values.
- Tests: `tests/test_json.cpp`, `tests/test_nemochonk_config.cpp`, `tests/test_nemochonk_cpu.cpp`.

**Understood from upstream references (TandemEngine ops + Mistral params)**

- `n_layers=72` is the **sublayer** count, not blocks. `hybrid_layer_pattern` has 40 mixer symbols = 40 blocks
  (`M` 32 GDP-3, `*` 8 sparse MQA) and 32 FFN symbols (28 `E` shortcut latent MoE, 4 `-` dense clamped-ReLU²);
  8 blocks are mixer-only. MoE tensors live in the mixer's tensor layer index; dense FFN gets its own tensor layer.
- Wide residual formulas (3 streams): read factors = `sigmoid(read_logit[s])`; write scale = `2*sigmoid(write_logit[s])`;
  retention decay `a_s = 1 - max_forget*sigmoid(-retention_logit[s])`; `R'_s = a_s*R_s + w_s*u`.
- GDP-3: conv1d(`k=4`)+SiLU on q|k|v; `g = -exp(A_log)*softplus(w_decay x + dt_bias)`;
  `beta = sigmoid(w_beta x)` [H×3]; state decayed once by `exp(g)`, then 3 sequential normalized-key Householder
  updates; readout `S·q` with L2-normalized q scaled by `1/sqrt(dk)`; SiLU output gate + grouped RMSNorm per head
  (`group_size=Dv`); output projection `wo`.
- Sparse MQA: raw Q (16 heads) / K (1 head) / V (1 head), D=256, NoPE, scale `1/sqrt(256)`; DSA indexer applies
  LayerNorm to input for Q, LayerNorm to K, `w_eff = weights_proj(x) * q_scale / sqrt(H*D)`, FP8 ReLU-indexer
  top-2048; KV cached FP8 group-128 (`~528 B/token/attention layer`).
- Shortcut latent MoE is **dual-input**: routed path (`gate`, `down 3072→768`, 512 experts top-10, latent RMSNorm,
  `up 768→3072`) reads the saved pre-mixer shortcut (`shortcut_moe_reader` + `shortcut_moe_pre_norm` via
  `wide_residual_read`), while the shared clamped-ReLU² dense expert reads the FFN-site normed input; outputs add.
- MTP config: 1-layer sparse-MQA MoE head, depth 3, FP8 indexer on, KV cache BF16 (`fp8_kv_cache=false` in `mtp.dsa`).

**Verified**

- Fresh CPU Ninja/Clang build (`build-cpu/`): all 11 CTest tests pass, including new JSON, NemoChonk config and
  NemoChonk CPU reference tests; zero compiler warnings under `-Wall -Wextra -Werror`.
- Real fixture invariants: 40 blocks / 72 sublayers / 32 GDP / 8 sparse MQA / 28 MoE / 4 dense FFN / 8 mixer-only; DSA
  sharing has 72 entries with 8 `full`; MTP and 30-layer Pixtral vision config parsed (vision is still omitted from
  the BattleTendency build).
- Tensor-name inventory check against full index: 44 actual `layers.<idx>` layer ids (40 mixer layers + 4 dense FFN
  layers), MoE experts fused into mixer layers; 512 routed experts × 28 MoE layers = 14,336 expert banks (2,048
  tensors per MoE layer with weight/scale pairs; 60,861 tensors total).

**Next**

1. Add FP8 E4M3/UE8M0 emulation + DSA indexer cache/select reference and full tiny layer composition; cross-check
   C++ vs NumPy.
2. Build the compact tensor inventory fixture and `tools/nemochonk_inventory.py` / streaming converter skeleton
   (safetensors header parsing, text-only tensor filter, `.bmg` manifest).
3. Implement tekken tokenizer (`tekken.json`) + chat/effort/tool-call format; or start SYCL kernels for the already
   verified wide-residual/GDP-3/clamped-ReLU² pieces on a tiny synthetic config.
