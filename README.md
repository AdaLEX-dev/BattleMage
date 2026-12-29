# Battlemage

**From-scratch C++20 / SYCL / ESIMD XMX LLM inference engine targeting Intel Arc Battlemage (`bmg-g21`, Xe2-HPG, 12 GB VRAM, 456 GB/s GDDR6).**

Battlemage runs **Qwen4-35B-A3B (`qwen4exp`)** 100% VRAM-resident (`0` spill / `0` disk / `0` CPU misses) under a 16 GB host RAM ceiling and exposes both a standalone CLI (`battlemage.exe`) and a zero-server in-process C-ABI library (`battlemage_capi.dll`) consumed by [PhantomBlood](..\PhantomBlood\README.md).

> **Current default flagship (Dec 2026):** **`Qwen4-35B-A3B-Uncensored-Heretic-v3` (`UD-Q4_K_XL`, `EXL3 2.0 W_pack`, `10,240/10,240` experts in VRAM)** at `F:\Programming\Battlemage\models\qwen4-heretic-v3\`. Original OG Qwen4 is archived intact in `F:\Programming\Battlemage\models\archive\qwen4-og\`.

---

## Verified Performance (Intel Arc B580, `EXL3 2.0 W_pack`, `EXPERT_USAGE=0`, `0` spill)

| Metric | Result |
|---|---|
| 4K prefill (`b4k.txt`, 3,798 tok) | **1,258.7 tok/s** (`3.017 s`, exact `COBALT-HERON-4827.`) |
| 16K prefill (`src_dump_16k`) | **1,008.5 tok/s** (`18.15 s`) |
| 104K prefill (`b96k_104k`) | **851.0 tok/s** (`122.7 s`, exact `OBSIDIAN-LYNX-9642.`, `696 MiB` peak RAM, `366 MiB` free VRAM) |
| Cold-shot decode (`T=0`) | `prose` **82.52** (`87.29` MTP K=3), `code` **104.38** mean / **152.16** med, `json` **122.85** mean / **236.41** peak, `math` **116.32**, `file_edit` **129.25** mean / **236.71** peak |
| `Qwen4 Heretic-v3` A/B vs OG (`UD-Q4_K_XL`) | Load `5,793 ms` vs `6,283 ms`; `prose_256` `91.16` vs `81.46 tok/s`; `code_256` `120.92` vs `118.87 tok/s`; `3/3` quality (`391`, `is_prime` `11/11`, strict JSON); `0` spill/disk/cpu |
| Quality & tests | `EXL3 2.0 W_pack` `4/4` quality gate PASS, CPU `8/8`, SYCL AOT `1–19` ALL PASS, `FP64_MODULES=0` |

---

## Building

All toolchains live in `F:\ProgrammingToolsLocal\` (`agent manifest: F:\Programming\AGENTS.md`).

```powershell
# AOT SYCL build for Arc Battlemage (bmg-g21) — builds battlemage.exe + battlemage_capi.dll
cmd /c "call F:\ProgrammingToolsLocal\oneAPI\setvars.bat intel64 --force && cmake --build F:\Programming\Battlemage\build-sycl-aot --target battlemage battlemage_capi"

# CPU-only build (8/8 tests, -Wall -Wextra -Werror)
cmd /c "call F:\ProgrammingToolsLocal\env.bat && cmake --build F:\Programming\Battlemage\build"
```

### Quick CLI use

```powershell
# Chat (Qwen4 EXL3 W_pack auto-detected from sibling folder)
F:\Programming\Battlemage\build-sycl-aot\bin\battlemage.exe `
  --model F:\Programming\Battlemage\models\qwen4-heretic-v3\Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf `
  --chat "What is 17 * 23?" --tokens 64 --ctx 4096 --temp 0
```

### Converting & verifying models with `BowandArrow` (`F:\Programming\BowandArrow`)

```powershell
# Inspect GGUF, count blk.40 MTP tensors, verify routed expert equivalence
python F:\Programming\BowandArrow\bowandarrow.py inspect <model.gguf> --diff-experts <og.gguf>

# Bake full Battlemage package (EXL3 W_pack + resident + MTP caches + drafters + SHA-256 manifest)
python F:\Programming\BowandArrow\bowandarrow.py bake <model.gguf> --out-dir <dir> --tier exl3-wpack --exl3-dir <exl3-dir>

# Verify manifest SHA-256 + live battlemage_capi.dll GPU load
python F:\Programming\BowandArrow\bowandarrow.py verify <dir>

# A/B compare two models (integrity, fingerprints, perf, quality trio, refusal battery)
python F:\Programming\BowandArrow\bowandarrow.py compare <og.gguf> <new.gguf> --out ab_report.json

# Archive old model intact (zero deletion; PhantomBlood skips archive/)
python F:\Programming\BowandArrow\bowandarrow.py archive <old_dir> --archive-root models\archive --name <slug>
```

---

## Repository Layout

| Path | Role |
|---|---|
| `battlemage-core/` | SYCL device/queue/scratch, `Buffer`/`KVCache`, GGUF BPE tokenizer, sampling |
| `battlemage-gguf/` | Zero-copy mmap GGUF v3 multi-shard reader |
| `battlemage-quant/` | GGUF dequantizers, `BMG-Q4`/`BMG-Q3`/`FP8` SOA formats, EXL3 helpers |
| `battlemage-cpu/` | Reference CPU `Qwen4CpuEngine` + graph orchestration |
| `battlemage-kernels/` | SYCL / ESIMD / XMX kernels (`EXL3 W_pack`, FP16/INT8 DPAS, MoE, QSA, GDN, PLE, MTP) |
| `battlemage-runtime/` | `Runtime`, `qwen4_gpu.cpp`, `ContinuousBatchScheduler` |
| `tools/` | `main.cpp` (`battlemage.exe`), `bench.cpp`, `api_server.h`, `battlemage_capi.cpp` (`battlemage_capi.dll`) |
| `tests/` | Unit & parity suites (`test_qwen4` 19 tests, `test_sycl_kernels`, `test_quant`, etc.) |
| `docs/` | Full engineering docs — start at [`docs/README.md`](docs/README.md) |

---

## Documentation Index

- [`docs/README.md`](docs/README.md) — Full documentation hub
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Architecture, kernel catalog, CLI/env flags, C-ABI wrapper
- [`docs/MEMORY_MAP.md`](docs/MEMORY_MAP.md) — VRAM & host RAM budget, `BMGR0001`/`BMGEWP01` cache specs
- [`docs/qwen4-roadmap.md`](docs/qwen4-roadmap.md) — Verified Qwen4 baseline history, benchmarks, Heretic-v3 A/B, graph safety fix
- [`docs/architecture-seams.md`](docs/architecture-seams.md) — Parameterization seams for new model architectures (`NemoChonk` / `BattleTendency`)
- [`docs/battletendency-bake.md`](docs/battletendency-bake.md) — `BattleTendency` baking recipe
- [`docs/breakthrough-audit-200tps.md`](docs/breakthrough-audit-200tps.md) — B580 roofline math & competitive scoreboard
- [`docs/excavation-audit.md`](docs/excavation-audit.md) — 5-repo architecture excavation & measured integrations
- [`docs/roadmap.md`](docs/roadmap.md) — Master roadmap (Phases 1–9)
- [`HANDOFF.MD`](HANDOFF.MD) — Onboarding handoff & operational rules
- [`F:\Programming\PhantomBlood\docs\next-model-onboarding.md`](../PhantomBlood/docs/next-model-onboarding.md) — End-to-end checklist to add another model to Battlemage + PhantomBlood
