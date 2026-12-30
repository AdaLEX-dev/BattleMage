# Battlemage Master Roadmap (Phases 1–9)

> **Status:** **Phase 1 (`v1.0.5`, Qwen4 Final + Heretic-v3 default + graph UAF fix)** is frozen at **`bf16590`**; **agent-harness integration (Hermes bridge + BowandArrow)** and **`BowandArrow` converter/verifier/archiver** are complete and verified on Arc B580 (`experimental`). **Next flagship target: Muse-Glimmer 1.5 30B (Uncensored EXL3 SC-2.5bpw + official DFlash-2 drafter)**, planning only through MG-0..MG-4 in [`docs/muse-glimmer-plan.md`](muse-glimmer-plan.md). NemoChonk / `BattleTendency` is parked under [`labs/nemochonk/`](../labs/nemochonk/README.md). Detailed receipts: [`docs/qwen4-roadmap.md`](qwen4-roadmap.md), [`docs/ARCHITECTURE.md`](ARCHITECTURE.md), [`docs/breakthrough-audit-200tps.md`](breakthrough-audit-200tps.md), [`README.md`](../README.md).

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

## Phase 2 — Agent-Harness Integration — ✅ COMPLETE

- Native in-process harness retired Dec 2026. Battlemage now serves the Hermes Agent harness via BowandArrow's `hermes` bridge: loopback OpenAI-compatible endpoint with native `tools`/`tool_calls`, streaming, hosted base prompt, and Hermes skills discovery, backed by `battlemage_capi.dll` in-process.

## Phase 3 — Flagship Model Calibration (`Qwen4 Heretic-v3`) — ✅ COMPLETE

- Flagship swapped to `Qwen4-35B-A3B-Uncensored-Heretic-v3` (`UD-Q4_K_XL`, `EXL3 2.0 W_pack`) via `BowandArrow` bake + A/B compare; OG Qwen4 archived intact at `models/archive/qwen4-og/`.
- Live 27-step autonomous coding verification on the Dio Tkinter GUI prompt (`F:\Programming\DioEasterEgg`, commit `5d390c9`, `95`-frame `dio.wav` player + `smoke_test.py` PASS).
- **Parked:** Longer multi-turn coding/RE transcripts for NemoChonk expert-routing calibration are parked with the NemoChonk work (archived under `labs/nemochonk/`).

## Phase 4 — Muse-Glimmer 1.5 30B (`muse_glimmer_text`) — NEXT

- **Goal:** First flagship port on Arc B580 (12 GB, 456 GB/s) with **zero spill, 100% VRAM-resident text-only**: `Honkware/Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-2.5bpw` (`8.273 GiB` text layers + `lm_head`, mixed EXL3 SC 1.5–4 bpw, 5-bit head) + official `DFlash-2` drafter (`3.0bpw`, `1.293 GiB` including selector codebooks), split KV_Q8 (39 SWA-2048 rings + 13 full-attention pools), channel-scoped parser/OpenAI SSE at `127.0.0.1:18080`.
- **Milestones:** MG-0 lock spec/inventory → MG-1 generalized multi-bpw EXL3 dense `W_pack` v2 + kernels (`M=1`, `M=2..16`, prefill, 0 spill/FP64) → MG-2 text engine `M=1` AR + parity/quality gate → MG-3 `DFlash-2` + `CopySuffixDrafter` + graphs `M≤16` + cold-shot benchmark matrix → MG-4 SSE API, docs, HQ push.
- **Plan & frozen facts:** [`docs/muse-glimmer-plan.md`](muse-glimmer-plan.md).
- **Parked:** NemoChonk / `BattleTendency` under [`labs/nemochonk/`](../labs/nemochonk/README.md).

---

## Phase 5 — Extend Battlemage to Multi-Model Serving

- **Goal:** Wrap Qwen4, Muse-Glimmer, and future sibling architectures behind one minimal **loopback OpenAI-compatible API** (`127.0.0.1` only; Muse-Glimmer target port `18080`).
- **Seams required:** Model-kind dispatch (`qwen4exp` vs `muse_glimmer_text`), tokenizer/chat-template adapters, EXL3 dense `W_pack` v2, split KV_Q8 pools, MTP/DFlash drafter hooks, sampler/sampling options. Qwen4 v1.0.5 (`bf16590`) paths stay frozen and regression-tested.

---

## Phase 6 — Confirm Multi-Model Execution

- **Goal:** Verify Battlemage runs cleanly across Qwen4 and Muse-Glimmer, then additional target models.
- **Validation tier:** Muse-Glimmer MG-2/MG-3 parity and cold-shot gates; parked NemoChonk only if/when re-prioritized.

---

## Phase 7 — Add Muse-Glimmer to the Agent Harness

- **Goal:** Register `Muse-Glimmer` as a first-class harness model with per-model sampling, channel-scoped reasoning/tool parsing, and effort configs.

---

## Phase 8 — End-to-End Testing

- **Goal:** Test Qwen4 and Muse-Glimmer, both harness paths (the Hermes bridge + the Battlemage loopback API), adding/swapping models dynamically, tool calling, long-context recall, and regression suites.

---

## Phase 9 — Polish & Tag Done

- **Goal:** Optional final polish/improvement pass, update docs and HQ Pages, verify all tests green, tag release done (never push to GitHub; HQ `experimental` only).
