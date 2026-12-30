# Parked — NemoChonk / BattleTendency (Mistral Neo)

> **Status:** set aside 2026-12-30. Not built by the root CMake tree and not part of
> the Qwen4 v1.0.5 baseline. Muse-Glimmer (`docs/muse-glimmer-plan.md`) is the active
> next-model target.

This directory holds all in-progress **BattleTendency** work for
`NemoChonk-Nano-95B-A7B` (Mistral Neo / Mistral 5 Nano Preview). It was moved out of
the shared Battlemage source tree so the Qwen4 baseline (`bf16590`, plus the
already-committed post-baseline harness/API work) stays untouched.

**No PhantomBlood files were present in BattleMage at relocation time** — those were
already removed in commit `f6504bf` and live outside this repository. There is
nothing else to relocate here for PhantomBlood.

## What is here

| Path | Contents |
|---|---|
| `docs/battletendency-plan.md` | Verified upstream architecture, phased plan, progress log (through Phase 2 CPU primitives). |
| `docs/battletendency-bake.md` | Path B bake recipe (`CreeJee Arm H4` dense trunk + calibrated QAT/EXL3-ish experts). |
| `docs/architecture-seams-nemochonk.md` | Snapshot of the shared architecture-seams doc as it existed with the NemoChonk edits. |
| `docs/fixtures/nemochonk-params.json` | Pinned upstream `mistralai/NemoChonk-Nano-95B-A7B-Preview/params.json` (metadata only). |
| `overlay/` | Repository-path mirror of the parked source/tests/tools. |
| `integration/cmake-tests.patch` | CMake + CTest wiring for the parked files, rebased to expect the fixture under `labs/nemochonk/`. |
| `meta/` | Gitignored local copy of the 5.2 MB `consolidated.safetensors.index.json` used during inspection. |

### Overlay map (originally at repo-relative paths)

- `overlay/include/battlemage/json.h` ← `include/battlemage/json.h`
- `overlay/include/battlemage/nemochonk.h` ← `include/battlemage/nemochonk.h`
- `overlay/include/battlemage/architecture_seams.h` ← extended copy of `include/battlemage/architecture_seams.h`
  (the main tree has been restored to the frozen baseline header)
- `overlay/battlemage-core/src/json.cpp` ← `battlemage-core/src/json.cpp`
- `overlay/battlemage-core/src/nemochonk_config.cpp` ← `battlemage-core/src/nemochonk_config.cpp`
- `overlay/battlemage-cpu/include/nemochonk_cpu.h` ← `battlemage-cpu/include/nemochonk_cpu.h`
- `overlay/battlemage-cpu/src/nemochonk_cpu.cpp` ← `battlemage-cpu/src/nemochonk_cpu.cpp`
- `overlay/tests/test_json.cpp`, `test_nemochonk_config.cpp`, `test_nemochonk_cpu.cpp` ← `tests/…`
- `overlay/tools/nemochonk_reference.py` ← `tools/nemochonk_reference.py`

## Parked state / verification from commit `c57c0f5`

- Config parser + seams: 40 blocks / 72 sublayers / 32 GDP / 8 sparse MQA / 28 shortcut-latent MoE /
  4 dense FFN / 8 mixer-only; MTP + vision metadata parsed.
- CPU reference primitives + Python golden: wide residual, GDP-3, normalized-sigmoid router,
  shortcut latent MoE, DSA score/top-k, sparse MQA attention, gated grouped RMSNorm.
- At parking time the CPU CTest suite was 11/11 (8 baseline + 3 NemoChonk tests), zero warnings.

## How to resume / re-integrate later

From a BattleMage checkout based on the same pre-NemoChonk tree:

```powershell
# copy overlay files back to their repo-relative paths, then:
git apply labs/nemochonk/integration/cmake-tests.patch
```

Then rebuild with CMake; the former tests reappear as `battlemage-test-json`,
`battlemage-test-nemochonk-config`, and `battlemage-test-nemochonk-cpu`. The overlay's
`architecture_seams.h` replaces the baseline header — review the diff first if another
model has since changed the shared seams. The fixture path in the CTest patch points at
`labs/nemochonk/docs/fixtures/nemochonk-params.json`.

## Notes for the next NemoChonk session

- Upstream NemoChonk `n_layers=72` is a sublayer count; blocks = 40. See `docs/battletendency-plan.md`.
- Remaining Phase 2 work: FP8 E4M3/UE8M0 emulation, DSA K-cache state, full tiny layer composition,
  tokenizer (`tekken.json` is 33.5 MB, Mistral v15 format).
- Phase 4 converter has not been written; full index metadata is in `meta/`.
- Do not put NemoChonk changes back in shared engine files until that model is re-prioritized.
