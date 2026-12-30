# Battlemage Documentation Index

This directory is the primary index for Battlemage (`v1.0.5` Phase D, `experimental`), `BowandArrow`, and the next-model roadmap (`Muse-Glimmer 1.5 30B` + `DFlash-2` on Arc B580). NemoChonk/BattleTendency is parked under [`labs/nemochonk/`](../labs/nemochonk/README.md).

## Current Active State

- **Version:** `v1.0.5` **Qwen4 Final + Heretic-v3 Default** (`experimental`) — `EXL3 2.0 W_pack` + fused batched HC + fused W4A8 greedy `lm_head` argmax + `Glimpse v1` Q4 `w_sel_h` + `CopySuffixDrafter` hybrid copy-first+MTP (`SPEC_MODE=3`) + compact-list sparse QSA prefill (`8192` crossover) + **`clear_graphs()` queue-wait / scratch-realloc UAF fixes** (eliminating `ze_intel_gpu64.dll` multi-turn crashes at default `SPEC_MODE=3` + `GRAPH=1`). **100% VRAM-resident, `0` spill, `690–1,003 MiB` peak RAM incl. `104K`.**
  - **Active flagship model:** `Qwen4-35B-A3B-Uncensored-Heretic-v3` (`UD-Q4_K_XL`, `models/qwen4-heretic-v3/`, `10,240/10,240` experts in `BMGEWP01` W_pack arena, `8,210,350,144` B, resident fingerprint `0xd1ee5e35c179ce4a`). Archive of OG Qwen4: `models/archive/qwen4-og/` (`32` files, `109,390,157,421` B, resident fingerprint `0x6e42845fbc1342e3`).
  - Prefill: `src_dump_4k` **`1,133.9 tok/s`**, `b4k` **`1,258.7 tok/s`**, `src_dump_16k` **`1,008.5 tok/s`**, **`b96k_104k` `851.0 tok/s` (`122.7 s`, 1.88× faster!)** with exact `OBSIDIAN-LYNX-9642.` recall.
  - Decode (`T=0`, `EXPERT_USAGE=0`): `prose` **`82.52`** (`87.29` pure MTP K=3; Heretic-v3 `91.16`), `code` **`104.38`** (`152.16` med; Heretic-v3 `120.92` mean), `json` **`122.85`** (`236.41` peak), `math` **`116.32`** (`sag`), `file_edit` **`129.25`** (`236.71` peak), `post4k` **`91.37`**, `fib` **`141.63`** (`glimpse`, `AL=6.12`).
  - Quality & Verification: CPU **`8/8` (`0` warnings)**, SYCL AOT **`1–19` ALL PASS**, **`FP64_MODULES=0`**, `EXL3 2.0 W_pack` **`4/4` quality gate PASS (`raw=PASS, helper_prefix=False`)**, **4/4 loopback OpenAI SSE API modes PASS**, Heretic-v3 A/B (`3/3` quality, `0` spill/disk/cpu).
- **Default client:** OpenCode via the `OpenCodeBattlemage` bridge/plugin (loopback OpenAI-compatible endpoint backed by in-process `battlemage_capi.dll`, model `battlemage/qwen4-heretic-v3`).
- **Supported models & preparation:** [`docs/MODELS.md`](MODELS.md) — Qwen4-35B-A3B (verified flagship, BowandArrow package), dense Llama 3.x GGUF (run directly, no equipping), next target Muse-Glimmer 1.5 30B (planning).
- **Model equipper:** [BowandArrow](../BowandArrow/README.md) (`inspect`, `pack-exl3`, `bake`, `verify`, `compare`, `archive`) — Qwen4-35B-A3B only, not a generic converter; OpenCode adapter: [OpenCodeBattlemage](../OpenCodeBattlemage/README.md).
- **Next model onboarding:** [`docs/muse-glimmer-plan.md`](muse-glimmer-plan.md) — Muse-Glimmer 1.5 30B EXL3 SC-2.5 + official DFlash-2 on Arc B580 (MG-0..MG-4, planning only).
- **Parked:** [`labs/nemochonk/`](../labs/nemochonk/README.md) — NemoChonk / BattleTendency work, isolated from the Qwen4 baseline.

## Master & Stage Roadmaps

- [`docs/roadmap.md`](roadmap.md) — Battlemage Master Roadmap (Qwen4 frozen baseline, agent-harness integration, next-target Muse-Glimmer bring-up, unified loopback OpenAI API, multi-model portability, harness model registration, end-to-end test, polish/tag).
- [`docs/qwen4-roadmap.md`](qwen4-roadmap.md) — Detailed Qwen4 verified state and sequential remaining checklist (Item 1 quick wins/safety, Phase C `v1.0.0`, Phase D `v1.0.5`, architecture seam cleanup, final verification matrix, §15 final sign-off).
- [`docs/excavation-audit.md`](excavation-audit.md) — Stage 1–4 profiling, locked B580 rival scoreboard (`ArcAngel`, `xe-serve`), 5-repo code excavation (`exl3xpu`, `trellis-serve`, `tandem.cpp`), and measured integration receipts.
- [`docs/breakthrough-audit-200tps.md`](breakthrough-audit-200tps.md) — Deep architecture audit of `xe-serve v0.19.0`, `ExLlamaV3`/`EXL3`/`magma`, `Glimpse v1`/`sagittarius-a`/`SoloSpec`, `tandem.cpp`, `Betelgeuse`, `ArcAngel`, and Arc B580 200+ tok/s roofline gap breakdown.

## Architecture & Design Contracts

- [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) — Battlemage engine architecture, module map, SYCL/ESIMD/XMX kernel catalog, CLI flags, environment variables.
- [`docs/MEMORY_MAP.md`](MEMORY_MAP.md) — Exact Arc B580 VRAM map, 16 GB host RAM budget, `BMG-Q4`/`BMG-Q3` layouts, `.bmgq4` `BMGR0001`/`BMGE0001` cache specs.
- [`docs/architecture-seams.md`](architecture-seams.md) — Shared Battlemage subsystems vs. model-specific modules (frozen Qwen4 baseline; NemoChonk-era seam notes live under `labs/nemochonk/`).
- [`docs/muse-glimmer-plan.md`](muse-glimmer-plan.md) — Next flagship plan: Muse-Glimmer 1.5 30B EXL3 SC-2.5 + DFlash-2 drafter, generalized multi-bpw W_pack v2, split SWA/full KV_Q8, channel parser/SSE, MG-0..MG-4 gates.
- [`labs/nemochonk/README.md`](../labs/nemochonk/README.md) — Parked NemoChonk / BattleTendency overlay, docs and CTest wiring (not built by root CMake).

## Historical & Portal Docs

- [`HANDOFF.MD`](../HANDOFF.MD) — Standalone onboarding handoff, operational rules, and verified `v0.9.0`–`v0.9.8` benchmark logs.
- [`docs/ROADMAP_V09_V12.md`](ROADMAP_V09_V12.md) — Historical `v0.9.0 → v1.2.0` engineering progression table and phase checklist.
- [`docs/index.html`](index.html) — Static project page (GitHub Pages ready) portal mirroring verified `v0.9.8` metrics.
- [`BENCHMARKS.md`](../BENCHMARKS.md), [`FRONTIER_COMPARISON.md`](../FRONTIER_COMPARISON.md), [`PROJECT_SKETCH.md`](../PROJECT_SKETCH.md), [`ROADMAP.md`](../ROADMAP.md) — Additional root-level reference notes.
