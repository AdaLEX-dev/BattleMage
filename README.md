# Battlemage

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)](#)
[![SYCL / ESIMD](https://img.shields.io/badge/SYCL-ESIMD%20%2F%20XMX-0f7bff)](#)
[![Intel Arc B580](https://img.shields.io/badge/Intel%20Arc-B580%20%7C%20bmg--g21-0071c5)](#)
[![Qwen4 v1.0.5 frozen](https://img.shields.io/badge/Qwen4%20v1.0.5-bf16590-6f42c1)](#)
[![Muse-Glimmer](https://img.shields.io/badge/Muse--Glimmer-Battlemage--Muse-ff6b6b)](https://github.com/AdaLEX-dev/Battlemage-Muse)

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
| **Muse-Glimmer 1.5 30B** | **Active development in a separate repo** | **[AdaLEX-dev/Battlemage-Muse](https://github.com/AdaLEX-dev/Battlemage-Muse)** — EXL3 SC-2.5 + DFlash-2 port for Arc B580 |

> **Muse-Glimmer development moved out of this repository** to the standalone
> **[Battlemage-Muse](https://github.com/AdaLEX-dev/Battlemage-Muse)** workspace. Battlemage stays
> the frozen Qwen4 v1.0.5 baseline (`bf16590`) plus the agent-harness/BowandArrow tooling and the
> parked NemoChonk lab.
>
> **BowandArrow is a Qwen4-35B-A3B equipper, not a generic converter.** `pack-exl3` and `bake --tier exl3-wpack`
> target Qwen4 (`qwen4exp`) routed experts; dense models need no baking.

---

## Verified performance

Intel Arc B580, `v1.0.5` / `experimental`, `EXL3 2.0 W_pack` for Qwen4, `EXPERT_USAGE=0`, `0` spill:

| Metric | Result |
|---|---|
| 4K prefill (`b4k.txt`, 3,798 tok) | **1,258.7 tok/s** (`3.017 s`, exact `COBALT-HERON-4827.`) |
| 16K prefill (`src_dump_16k`) | **1,008.5 tok/s** (`18.15 s`) |
| 104K prefill (`b96k_104k`) | **851.0 tok/s** (`122.7 s`, exact `OBSIDIAN-LYNX-9642.`, `696 MiB` peak RAM, `366 MiB` free VRAM) |
| Cold-shot decode (`T=0`) | `prose` **82.52** (`87.29` MTP K=3), `code` **104.38** mean / **152.16** med, `json` **122.85** mean / **236.41** peak, `math` **116.32**, `file_edit` **129.25** mean / **236.71** peak |
| `Qwen4 Heretic-v3` A/B vs OG (`UD-Q4_K_XL`) | Load `5,793 ms` vs `6,283 ms`; `prose_256` `91.16` vs `81.46 tok/s`; `code_256` `120.92` vs `118.87 tok/s`; `3/3` quality (`391`, `is_prime` `11/11`, strict JSON); `0` spill/disk/cpu |
| Quality & tests | `EXL3 2.0 W_pack` `4/4` quality gate PASS, CPU `8/8`, SYCL AOT `1–19` ALL PASS, `FP64_MODULES=0` |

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
- **[Battlemage-Muse](https://github.com/AdaLEX-dev/Battlemage-Muse)** — Separate active repository for Muse-Glimmer 1.5 30B (EXL3 SC-2.5 + DFlash-2, Arc B580)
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
