# Battlemage Master Roadmap (Phases 1–9)

> **Status:** Phase 1 (`v0.9.8`, Qwen4 Layer-Major XMX prefill + decode capstone) is verified on Arc B580 (`experimental`). Phase 2 (`PhantomBlood`) and Phase 4 (`BattleTendency`) are planned and **not yet started**. Detailed Qwen4 work is tracked in [`docs/qwen4-roadmap.md`](qwen4-roadmap.md) and [`docs/breakthrough-audit-200tps.md`](breakthrough-audit-200tps.md). See [`docs/README.md`](README.md) for the full doc index.

---

## Phase 1 — Finish Qwen4 Optimizations & Verification (`v0.9.8 → v1.0.5`)

- **Goal:** Make Battlemage's core Tier 1/2/3 async engine rock-solid, cleanly verified, and parameterized for sibling architectures such as `NemoChonk`.
- **Verified `v0.9.8` baseline:** Warm 4K prefill `1,183.6 tok/s` best / `1,166.8 tok/s` final verify (3.21–3.28 s, exact `COBALT-HERON-4827`, 6.1 GiB RAM; beats ArcAngel `1,056.0 tok/s`), cold 4K `216.5 tok/s` (`BMG_CACHE=0`), warm 16t plain AR decode `124.41 tok/s` median of medians (peak `129.23`), CPU 8/8 & SYCL AOT 10/10.
- **Remaining checklist:** See [`docs/qwen4-roadmap.md`](qwen4-roadmap.md):
  1. Quick wins & safety audit (fix/revert `emb` dedup regression; verify `ple` dedup keys; audit `pre_moe_stage_host[2]`, `tensor_raw_ptr`/`get_ram_slice` thread safety, `.bmgq4` cache-hash isolation, cold RAM margin).
  2. Phase C (`v1.0.0`): 96K+ quantized QSA KV (`KV-Q8`/`KV-K8V4`) + DXGI-sized tiered `BMG-Q4`/`BMG-Q3` arena.
  3. Phase D (`v1.0.5`): native `blk.40` MTP speculative decode + suffix n-gram drafter.
  4. Architecture seam cleanup for `NemoChonk` / multi-model support (see [`docs/architecture-seams.md`](architecture-seams.md)).
  5. Final Qwen4 verification matrix.

---

## Phase 2 — Build `PhantomBlood` Agent Harness

- **Goal:** Modular agent harness written primarily in **Anomaly's Blood** (`anomalyco/blood`, NOT `jkindrix/blood`; v0.0.26 pre-alpha as of Dec 2026; Windows 10/11 experimental). Consult `skills/blood/SKILL.md` and `blood guide` offline docs before coding.
- **Modular sidecars (swappable without core rewrites):**
  - **`MemKernel`** (`flufy3d/MemKernel`): 128 KB fixed-size store, `U > T > A` trust ring for untrusted binary strings, CPU AVX2 execution to preserve VRAM, prefetch ~35–60 ms ahead.
  - **`Zword`** (`sai2fast/zword`): `zword-mcp` over stdio or loopback HTTP `127.0.0.1:8765/mcp`.
  - **`REA`** (`morluto/rea` / `rea-agents` npm only): lazy/family-scoped tool loading instead of dumping all ~139 tool schemas (~2 MB) at once.
- **Specification:** [`docs/phantomblood-spec.md`](phantomblood-spec.md).

---

## Phase 3 — Test Qwen4 inside `PhantomBlood` & Collect Calibration Transcripts

- **Goal:** Validate real tool-calling and coding workflows on Qwen4-35B-A3B via Battlemage's loopback API.
- **Deliverables:** Real saved transcripts of coding, Rust/SYCL, JSON tool-calling, and reverse-engineering (RE) tasks for Phase 4 expert-routing calibration.
- **Harness guardrails:** `preserve_thinking: true`, `reasoning_effort: "high"`, echo `reasoning_content`, sampling profiles (`temp=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0` thinking; `temp=0.7, top_p=0.80, presence_penalty=1.5` non-thinking), repeated-poll circuit breaker, separate `` budget below generous `max_tokens`.

---

## Phase 4 — Bake `BattleTendency` (`NemoChonk-Nano-95B-A7B`)

- **Goal:** Custom `.bmg` build of `BattleTendency` using **Path B**: exact patched dense trunk (`CreeJee Arm H4`: `Heretic-Uncensored` + orthogonal `Concise v2`) + code-weighted Q4 + low-bit routed experts calibrated on Phase 3 transcripts (target ~35 GB on disk).
- **Optional Path A check:** Parser sanity check on `Enpora` Seraph `Hybrid 179` (34.9 GiB) only if useful.
- **Recipe & guardrails:** [`docs/battletendency-bake.md`](battletendency-bake.md).

---

## Phase 5 — Extend Battlemage to Multi-Model Serving

- **Goal:** Wrap Qwen4, `BattleTendency`, and sibling architectures behind one minimal **loopback OpenAI-compatible API** (`127.0.0.1` only).
- **Seams required:** Parameterize residual streams (`hc_streams`), recurrent mixer (`GDN` 1-step vs `GDP` 3-step), attention/indexer (`QSA` vs sparse MQA), MoE/dense layout (standard vs 768-dim latent shortcut), MTP head, sampler/sampling options. See [`docs/architecture-seams.md`](architecture-seams.md).

---

## Phase 6 — Confirm Multi-Model Execution

- **Goal:** Verify Battlemage runs cleanly across Qwen4, `BattleTendency`, and additional target models.
- **Validation tier:** Optional `Dory 2.0 4B` weekend port as a zero-spill GDP kernel sanity test before 95B NVMe streaming gets validated.

---

## Phase 7 — Add `BattleTendency` to `PhantomBlood`

- **Goal:** Register `BattleTendency` as a first-class harness model with per-model sampling and `--effort low|high|max` configs, alongside `MemKernel`, `Zword`, and `REA` lazy tool loading.

---

## Phase 8 — End-to-End Testing

- **Goal:** Test both models (Qwen4 and `BattleTendency`), both harnesses (Battlemage loopback API + `PhantomBlood`), adding/swapping models dynamically, tool calling (`Zword`, `REA`), long-context recall, and regression suites.

---

## Phase 9 — Polish & Tag Done

- **Goal:** Optional final polish/improvement pass, update docs and HQ Pages, verify all tests green, tag release done (never push to GitHub; HQ `experimental` only).
