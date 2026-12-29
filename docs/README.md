# Battlemage Documentation Index

This directory is the primary index for Battlemage (`v1.0.5` Phase D, `experimental`) and the multi-phase roadmap across `Qwen4`, `PhantomBlood`, and `BattleTendency`.

## Current Active Stage

- **Version:** `v1.0.5` **Qwen4 Final** (`experimental`) — `EXL3 2.0 W_pack` + fused batched HC + fused W4A8 greedy `lm_head` argmax + `Glimpse v1` Q4 `w_sel_h` + `CopySuffixDrafter` hybrid copy-first+MTP (`SPEC_MODE=3`) + compact-list sparse QSA prefill (`8192` crossover). **100% VRAM-resident, `0` spill, `690–1,003 MiB` peak RAM incl. `104K`.**
  - Prefill: `src_dump_4k` **`1,133.9 tok/s`**, `b4k` **`1,258.7 tok/s`**, `src_dump_16k` **`1,008.5 tok/s`**, **`b96k_104k` `851.0 tok/s` (`122.7 s`, 1.88× faster!)** with exact `OBSIDIAN-LYNX-9642.` recall.
  - Decode (`T=0`, `EXPERT_USAGE=0`): `prose` **`82.52`** (`87.29` pure MTP K=3), `code` **`104.38`** (`152.16` med), `json` **`122.85`** (`236.41` peak), `math` **`116.32`** (`sag`), `file_edit` **`129.25`** (`236.71` peak), `post4k` **`91.37`**, `fib` **`141.63`** (`glimpse`, `AL=6.12`).
  - Quality & Verification: CPU **`8/8` (`0` warnings)**, SYCL AOT **`1–19` ALL PASS**, **`FP64_MODULES=0`**, `EXL3 2.0 W_pack` **`4/4` quality gate PASS (`raw=PASS, helper_prefix=False`)**, **4/4 loopback OpenAI SSE API modes PASS**.
- **Live portal:** <https://foccidant.pages.dev/sites/Battlemage/>
- **Primary model:** `Qwen4-35B-A3B` (`qwen4exp`) on Intel Arc B580 (`bmg-g21`, 12 GB VRAM) under a 16 GB host RAM ceiling.
- **Next milestones:** **Qwen4 cleared for Phase 2 `PhantomBlood`** ([`docs/qwen4-roadmap.md`](qwen4-roadmap.md) §15, [`docs/excavation-audit.md`](excavation-audit.md)); next phases are `PhantomBlood` (Phase 2), Qwen4-in-`PhantomBlood` calibration (Phase 3), and `BattleTendency` (Phase 4).

## Master & Stage Roadmaps

- [`docs/roadmap.md`](roadmap.md) — Battlemage Master Roadmap (Phases 1–9: Qwen4 polish, `PhantomBlood`, Qwen4-in-`PhantomBlood` calibration, `BattleTendency` baking, unified loopback OpenAI API, multi-model portability, `PhantomBlood` integration, end-to-end test, polish/tag).
- [`docs/qwen4-roadmap.md`](qwen4-roadmap.md) — Detailed Qwen4 verified state and sequential remaining checklist (Item 1 quick wins/safety, Phase C `v1.0.0`, Phase D `v1.0.5`, architecture seam cleanup, final verification matrix, §15 final sign-off).
- [`docs/excavation-audit.md`](excavation-audit.md) — Stage 1–4 profiling, locked B580 rival scoreboard (`ArcAngel`, `xe-serve`), 5-repo code excavation (`exl3xpu`, `trellis-serve`, `tandem.cpp`), and measured integration receipts.
- [`docs/breakthrough-audit-200tps.md`](breakthrough-audit-200tps.md) — Deep architecture audit of `xe-serve v0.19.0`, `ExLlamaV3`/`EXL3`/`magma`, `Glimpse v1`/`sagittarius-a`/`SoloSpec`, `tandem.cpp`, `Betelgeuse`, `ArcAngel`, and Arc B580 200+ tok/s roofline gap breakdown.

## Architecture & Design Contracts

- [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) — Battlemage engine architecture, module map, SYCL/ESIMD/XMX kernel catalog, CLI flags, environment variables.
- [`docs/MEMORY_MAP.md`](MEMORY_MAP.md) — Exact Arc B580 VRAM map, 16 GB host RAM budget, `BMG-Q4`/`BMG-Q3` layouts, `.bmgq4` `BMGR0001`/`BMGE0001` cache specs.
- [`docs/architecture-seams.md`](architecture-seams.md) — Shared Battlemage subsystems vs. model-specific modules for `Qwen4-35B-A3B` and `NemoChonk-Nano-95B-A7B` (the seam cleanup target for Phase 5).
- [`docs/phantomblood-spec.md`](phantomblood-spec.md) — Design contract for `PhantomBlood` (`Anomaly Blood`, `MemKernel`, `Zword`, `REA` lazy tool loading) and Qwen4 / `BattleTendency` harness guardrails.
- [`docs/battletendency-bake.md`](battletendency-bake.md) — Path B baking recipe for `BattleTendency` (`NemoChonk-Nano-95B-A7B`, `CreeJee Arm H4` dense trunk + calibrated `Q4`/low-bit experts).

## Historical & Portal Docs

- [`HANDOFF.MD`](../HANDOFF.MD) — Standalone onboarding handoff, operational rules, and verified `v0.9.0`–`v0.9.8` benchmark logs.
- [`docs/ROADMAP_V09_V12.md`](ROADMAP_V09_V12.md) — Historical `v0.9.0 → v1.2.0` engineering progression table and phase checklist.
- [`docs/index.html`](index.html) — Static Fortress Occidant HQ Pages portal mirroring verified `v0.9.8` metrics.
- [`BENCHMARKS.md`](../BENCHMARKS.md), [`FRONTIER_COMPARISON.md`](../FRONTIER_COMPARISON.md), [`PROJECT_SKETCH.md`](../PROJECT_SKETCH.md), [`ROADMAP.md`](../ROADMAP.md), [`SERVER_USAGE.md`](../SERVER_USAGE.md) — Additional root-level reference notes.
