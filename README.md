# Battlemage

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)](#)
[![SYCL / ESIMD](https://img.shields.io/badge/SYCL-ESIMD%20%2F%20XMX-0f7bff)](#)
[![Intel Arc B580](https://img.shields.io/badge/Intel%20Arc-B580%20%7C%20bmg--g21-0071c5)](#)
[![Qwen4 v1.1](https://img.shields.io/badge/Qwen4-v1.1-6f42c1)](#)

**From-scratch C++20 / SYCL / ESIMD XMX LLM inference engine targeting Intel Arc Battlemage (`bmg-g21`, Xe2-HPG, 12 GB VRAM, 456 GB/s GDDR6).**

Battlemage runs **Qwen4-35B-A3B (`qwen4exp`)** as a 100% VRAM-resident flagship (`0` spill / `0` disk / `0` CPU misses
under a 16 GB host RAM ceiling) and also runs **dense GGUF models** (Llama 3.x) through a streaming paged-KV pipeline.
It exposes a standalone CLI (`battlemage.exe`), a loopback OpenAI-compatible server (`--serve`), and an in-process
C-ABI library (`battlemage_capi.dll`) consumed by the bundled **OpenCodeBattlemage** adapter.

The repository bundles the whole stack:

| Component | Path | Role |
|---|---|---|
| **Battlemage engine** | `battlemage-core/`, `battlemage-gguf/`, `battlemage-quant/`, `battlemage-cpu/`, `battlemage-kernels/`, `battlemage-runtime/`, `tools/`, `tests/` | LLM runtime, kernels, CLI, API server, C ABI |
| **BowandArrow** | [`BowandArrow/`](BowandArrow/README.md) | Model equipper for Qwen4-35B-A3B: `inspect`, `pack-exl3`, `bake`, `verify`, `compare`, `archive` |
| **OpenCodeBattlemage** | [`OpenCodeBattlemage/`](OpenCodeBattlemage/README.md) | OpenCode bridge + Desktop plugin (`⚡ Load Battlemage` button, panel, hosted base prompt) |

---

## Supported models & model preparation

See **[`docs/MODELS.md`](docs/MODELS.md)** for the full support matrix, package layout, and preparation guide.

| Model family | Status | Preparation |
|---|---|---|
| **Qwen4-35B-A3B** (`qwen4exp`, incl. `Qwen4-35B-A3B-Uncensored-Heretic-v3`) | **Verified flagship** | **Use BowandArrow** (`bake` with `exl3-wpack` / `q2` / `q3` / `q4`) to build a Battlemage package |
| **Llama 3.x dense GGUF** (1B / 3B / 8B Instruct) | Dense pipeline present and exercised | **No equipping** — pass the GGUF directly to `battlemage.exe` |
| Other dense GGUF architectures (Qwen dense, Gemma, …) | Generic dense path only; **not validated** yet | No BowandArrow step; verify per model |
| **Mistral Neo — NemoChonk** (`BattleTendency`) | **Parked** under [`labs/nemochonk/`](labs/nemochonk/README.md) | Not built, not supported; archived plan/code in `labs/nemochonk/` |

> **BowandArrow is a Qwen4-35B-A3B equipper, not a generic converter.** `pack-exl3` and `bake --tier exl3-wpack`
> target Qwen4 (`qwen4exp`) routed experts; dense models need no baking. NemoChonk/BattleTendency is parked under `labs/nemochonk/`.

---

## Verified performance

Intel Arc B580 (`bmg-g21`, 12 GB VRAM, Windows 11), **`v1.1`** (`experimental`), `EXL3 2.0 W_pack` (`Qwen4-35B-A3B-Uncensored-Heretic-v3`), `EXPERT_USAGE=0`, `DXGI=1`, `QSA_KV_Q8=1`, `0` spill / `0` disk / `0` CPU misses, **`< 1 GiB` host RAM**:

| Metric | `v1.0.5` baseline (`6c3a093`) | **`v1.1` final (`b04326c`)** | Gain |
|---|---:|---:|---:|
| 4K prefill (`b4k.txt`, 4,879 tok) | 1,158.2 tok/s (`4,212.6 ms`) | **1,603.4 tok/s** (`3,042.8 ms`, exact `COBALT-HERON-4827.`, `736.3 MiB` RAM) | **+38.4%** |
| 16K prefill (`src_dump_16k.txt`, 16,522 tok) | 987.4 tok/s (`16,732.6 ms`) | **1,326.0 tok/s** (`12,459.7 ms`, exact `bm_getenv_cstr`, `1,023.1 MiB` RAM) | **+34.3%** |
| 104K prefill (`b96k_104k.txt`, 103,809 tok) | 830.1 tok/s (`125,057.5 ms`) | **1,032.5 tok/s** (`100,544.4 ms`, `PREFILL_PROFILE=0`: **1,047.3 tok/s / `99.1 s`**, exact `OBSIDIAN-LYNX-9642`, `737.4 MiB` RAM, `439.2 MiB` free VRAM) | **+24.4–26.2%** |
| Post-104K decode (AR) | 25.08 mean / 25.91 med / 28.65 peak | **35.15 mean / 37.08 med / 46.83 peak** | **+43.1% med / +63.5% peak** |
| Cold-shot `prose` (`T=0`, `hyb3` / AR) | 74.12 / 79.72 (`AR` 79.96 / 80.94) | **86.10 mean / 122.62 med / 175.96 peak** (`AR` **81.45 / 82.22**) | **+16.2% mean / +53.8% med** |
| Cold-shot `code` (`T=0`, `hyb3`) | 116.62 mean / 151.11 med / 206.93 peak | **135.11 mean / 167.29 med / 258.95 peak** (`al=0.699`) | **+15.9% mean / +10.7% med / +25.1% peak** |
| Cold-shot `json` (`T=0`, `hyb3`) | 109.83 mean / 151.97 med / 230.04 peak | **110.96 mean / 164.62 med / 257.15 peak** (`al=0.528`) | **+8.3% med / +11.8% peak** |
| Cold-shot `file_edit` (`T=0`, `hyb3`) | 135.23 mean / 168.00 med / 205.70 peak (`al=0.776`) | 97.16 mean / 122.88 med / **250.80 peak** (`al=0.496`; `T=0.6 s777`: **112.55 / 142.23**, `al=0.780`) | **peak +21.9%** |
| Cold-shot `T=0.6` 3-seed medians (`hyb3`) | `prose` 58.37/60.13, `code` 92.82/113.56, `json` 89.87/115.91 | `prose` **60.62/63.70**, `code` **99.29/122.88**, `json` **92.98/120.36**, `file_edit` **92.91/118.28** | **+4–8%** |
| Quality, API & tests | CPU `8/8`, SYCL `10/10` (Tests 1–19), `FP64_MODULES=0` | `4/4` quality gate (`391`, `is_prime` `11/11`, strict raw JSON, C++20 3-bug debug), OpenAI SSE (`SPEC_MODE=0 & 3`), CPU `8/8` (`0` warnings), SYCL AOT `10/10` (Tests 1–24), `17` images / **`FP64_MODULES=0`** | **100% pass** |

*Full v1.1 phase-by-phase breakdown, new kernels, env flags, and A/B receipts: [`docs/qwen4-roadmap.md`](docs/qwen4-roadmap.md) §17 and [`docs/breakthrough-audit-200tps.md`](docs/breakthrough-audit-200tps.md) §9.*

---

## Repository layout

| Path | Role |
|---|---|
| `battlemage-core/` | SYCL device/queue/scratch, `Buffer`/`KVCache`, GGUF BPE tokenizer, sampling |
| `battlemage-gguf/` | Zero-copy mmap GGUF v3 multi-shard reader |
| `battlemage-quant/` | GGUF dequantizers, `BMG-Q4`/`BMG-Q3`/`FP8` SOA formats, EXL3 helpers |
| `battlemage-cpu/` | Reference CPU `Qwen4CpuEngine` + graph orchestration + dense pipeline |
| `battlemage-kernels/` | SYCL / ESIMD / XMX kernels (`EXL3 W_pack`, FP16/INT8 DPAS, MoE, QSA, GDN, PLE, MTP) |
| `battlemage-runtime/` | `Runtime`, `qwen4_gpu.cpp`, `ContinuousBatchScheduler` |
| `tools/` | `main.cpp` (`battlemage.exe`), `bench.cpp`, `api_server.h`, `battlemage_capi.cpp` (`battlemage_capi.dll`) |
| `tests/` | Unit & parity suites (`test_qwen4` 19 tests, `test_sycl_kernels`, `test_quant`, etc.) |
| `BowandArrow/` | Qwen4 model equipper (Python stdlib + optional numpy): inspect / pack / bake / verify / compare / archive |
| `OpenCodeBattlemage/` | OpenCode bridge CLI, Desktop GUI plugin, hosted base prompt, tests |
| `docs/` | Engineering docs, roadmaps, audits, model guide — start at [`docs/README.md`](docs/README.md) |

---

## Building

Prerequisites on Windows 11: Intel Arc B580 driver + Level Zero, Visual Studio 2022 Build Tools, CMake ≥ 3.21,
Ninja, and (for the GPU backend) Intel oneAPI 2026.3 (`icx`/`icpx`, `ocloc`).

```powershell
# Activate oneAPI (adjust path to your oneAPI install)
cmd /c "call C:\Program Files (x86)\Intel\oneAPI\setvars.bat intel64 --force && cmake -S . -B build-sycl-aot -G Ninja -DCMAKE_CXX_COMPILER=icx -DBATTLEMAGE_USE_SYCL=ON -DBATTLEMAGE_SYCL_AOT_BMG=ON && cmake --build build-sycl-aot --target battlemage battlemage_capi"

# CPU-only build (8/8 tests, -Wall -Wextra -Werror)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

GPU build output lands in `build-sycl-aot/bin/battlemage.exe` and `build-sycl-aot/bin/battlemage_capi.dll`.

### Quick CLI use

```powershell
# Dense GGUF — no preparation needed
build-sycl-aot\bin\battlemage.exe --model models\Llama-3.2-3B-Instruct-Q4_0.gguf --chat "What is 17 * 23?" --tokens 64 --ctx 4096 --temp 0

# Qwen4 package prepared by BowandArrow
build-sycl-aot\bin\battlemage.exe --model models\qwen4-heretic-v3\Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf --chat "What is 17 * 23?" --tokens 64 --ctx 4096 --temp 0

# Loopback OpenAI-compatible server
build-sycl-aot\bin\battlemage.exe --model models\qwen4-heretic-v3\Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf --serve --port 18080 --ctx 64000
```

### Equipping Qwen4 with BowandArrow

```powershell
# Inspect (and optionally verify routed experts match the OG base)
python BowandArrow\bowandarrow.py inspect <model.gguf> --diff-experts <og.gguf>

# Bake a full package (EXL3 W_pack experts + resident/MTP caches + drafters + SHA-256 manifest)
python BowandArrow\bowandarrow.py bake <model.gguf> --out-dir models\<name> --tier exl3-wpack --exl3-dir <exl3-dir> --copy-drafters <drafter-dir>

# Verify manifest SHA-256 + headers + live C-API load
python BowandArrow\bowandarrow.py verify models\<name> --skip-large
```

### Use from OpenCode

```powershell
python OpenCodeBattlemage\opencode_battlemage.py register --model qwen4-heretic-v3 --port 8091 --ctx 64000
python OpenCodeBattlemage\opencode_battlemage.py serve --model qwen4-heretic-v3 --port 8091 --ctx 64000
```

OpenCode Desktop then gets the `battlemage/qwen4-heretic-v3` provider plus the `⚡ Load Battlemage` title-bar button,
Battlemage panel, and hosted base prompt. Details: [`OpenCodeBattlemage/README.md`](OpenCodeBattlemage/README.md).

---

## Documentation

- [`docs/README.md`](docs/README.md) — Full documentation hub
- [`docs/MODELS.md`](docs/MODELS.md) — Supported models, Qwen4 package layout, BowandArrow scope, parked model work
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Architecture, kernel catalog, CLI/env flags, C-ABI wrapper
- [`docs/MEMORY_MAP.md`](docs/MEMORY_MAP.md) — VRAM & host RAM budget, `BMGR0001`/`BMGEWP01` cache specs
- [`docs/qwen4-roadmap.md`](docs/qwen4-roadmap.md) — Verified Qwen4 baseline history, benchmarks, Heretic-v3 A/B, graph safety fix
- [`docs/architecture-seams.md`](docs/architecture-seams.md) — Parameterization seams for shared core vs. model-specific modules
- [`labs/nemochonk/README.md`](labs/nemochonk/README.md) — Parked NemoChonk / BattleTendency work (not built by root CMake)
- [`docs/breakthrough-audit-200tps.md`](docs/breakthrough-audit-200tps.md) — B580 roofline math & competitive scoreboard
- [`docs/excavation-audit.md`](docs/excavation-audit.md) — 5-repo architecture excavation & measured integrations
- [`docs/roadmap.md`](docs/roadmap.md) — Master roadmap (Phases 1–9)
- [`HANDOFF.MD`](HANDOFF.MD) — Onboarding handoff & engineering notes
- [`BENCHMARKS.md`](BENCHMARKS.md), [`FRONTIER_COMPARISON.md`](FRONTIER_COMPARISON.md), [`PROJECT_SKETCH.md`](PROJECT_SKETCH.md), [`ROADMAP.md`](ROADMAP.md) — Additional reference notes

## Tests

```powershell
ctest --test-dir build --output-on-failure        # CPU engine suite
ctest --test-dir build-sycl-aot --output-on-failure # SYCL AOT suite (on Arc B580)
python -m unittest discover -s BowandArrow/tests
python -m unittest discover -s OpenCodeBattlemage/tests
```

## License

MIT — see [`LICENSE`](LICENSE).
