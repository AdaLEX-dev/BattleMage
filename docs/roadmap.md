# Battlemage Master Roadmap (Phases 1–9)

> **Status:** **Phase 1 (`v1.0.5`, Qwen4 Final + Heretic-v3 default + graph UAF fix)**, **Phase 2 (`PhantomBlood` workbench, zero-server in-process, 66/66 tests, live tools/sub-agents/processes)**, and **`BowandArrow` converter/verifier/archiver** are complete and verified on Arc B580 (`experimental`). **Phase 4 (`BattleTendency` / `NemoChonk-Nano-95B-A7B`)** and further new-model onboarding are next, using [`docs/architecture-seams.md`](architecture-seams.md) and [`F:\Programming\PhantomBlood\docs\next-model-onboarding.md`](../../PhantomBlood/docs/next-model-onboarding.md). Detailed receipts: [`docs/qwen4-roadmap.md`](qwen4-roadmap.md), [`docs/ARCHITECTURE.md`](ARCHITECTURE.md), [`docs/breakthrough-audit-200tps.md`](breakthrough-audit-200tps.md), [`README.md`](../README.md).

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

## Phase 2 — Build `PhantomBlood` Agent Harness — ✅ COMPLETE

- Built in pure **Blood** (`anomalyco/blood` v0.0.26, Windows x64) + minimal Win32 C shims, **zero Rust**, **zero HTTP server** (in-process `battlemage_capi.dll`). See [`F:\Programming\PhantomBlood\README.md`](../../PhantomBlood/README.md).
- Features: Antigravity-style Fullscreen/Halfscreen WinRust Green UI, Project Directories + git branch detection, separate `Processes` tab (Job Objects + live stdout tail), Tasks (`set_tasks`/`update_task`), cooperative depth-1 Sub-Agents (`spawn_subagent`), gated Computer Control (`OFF` by default), Base Prompt Editor (global + per-model, v4 PowerShell 5.1 / `yt-dlp` / `imageio_ffmpeg` guidance), `+ Attach` uploads, `@` mention & `/` slash popovers, 48-step agent loop with duplicate-call / `inspect.getsource` loop breaker, history compaction, and `--agent-run` harness. **66/66 Blood tests passing.**

## Phase 3 — Test Flagship Model inside `PhantomBlood` & Calibrate — ✅ COMPLETE (`Qwen4 Heretic-v3`)

- Flagship swapped to `Qwen4-35B-A3B-Uncensored-Heretic-v3` (`UD-Q4_K_XL`, `EXL3 2.0 W_pack`) via `BowandArrow` bake + A/B compare; OG Qwen4 archived intact at `models/archive/qwen4-og/`.
- Live 27-step autonomous coding verification on the Dio Tkinter GUI prompt (`F:\Programming\DioEasterEgg`, commit `5d390c9`, `95`-frame `dio.wav` player + `smoke_test.py` PASS).
- **Remaining Phase 3 calibration:** Collect longer multi-turn coding/RE transcripts for Phase 4 expert-routing calibration and `BattleTendency` training/baking.

## Phase 4 — Bake `BattleTendency` (`NemoChonk-Nano-95B-A7B`) — NEXT

- **Goal:** Custom `.bmg` build of `BattleTendency` using **Path B**: exact patched dense trunk (`CreeJee Arm H4`: `Heretic-Uncensored` + orthogonal `Concise v2`) + code-weighted Q4 + low-bit routed experts calibrated on Phase 3 transcripts (target ~35 GB on disk).
- **Recipe & guardrails:** [`docs/battletendency-bake.md`](battletendency-bake.md), [`docs/architecture-seams.md`](architecture-seams.md), and [`F:\Programming\PhantomBlood\docs\next-model-onboarding.md`](../../PhantomBlood/docs/next-model-onboarding.md).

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
