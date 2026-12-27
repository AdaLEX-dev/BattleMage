# HANDOFF.MD — Battlemage LLM Inference Engine

## Project Identity
- **Name**: Battlemage
- **Goal**: A dedicated, hyperfast, hyperefficient, bleeding-edge LLM inference engine built **exclusively for Intel Battlemage (Arc) discrete GPUs**.
- **Primary language**: C++20
- **Build system**: CMake 4.5.2 + Ninja 1.13.2
- **Compiler**: Clang 23.1.8 (LLVM-MinGW `20261215`) for CPU; Intel oneAPI `icx` 2026.3.0 (DPC++/SYCL, MSVC frontend) for GPU
- **Project root**: `F:\Programming\Battlemage\`
- **Git remote (source of truth)**: `https://foccidant.pages.dev/git/Battlemage.git` (default branch `experimental`, web UI `https://foccidant.pages.dev/handoff/Battlemage`; see [`SERVER_USAGE.md`](SERVER_USAGE.md)). GitHub is retired/flagged — do not push there.
- **HQ bot account**: `battlemage` (tier `admin`, creds local in `F:/ProgrammingToolsLocal/toolkit/creds/battlemage.json`)
- **Git user**: AdaLEX-dev / alex@adalex.dev
- **Tools path**: `F:\ProgrammingToolsLocal\` (all tools installed here and exposed on User `PATH`; see `F:\ProgrammingToolsLocal\README.MD`)

---

## NEXT AGENT QUICK-START — HOW TO PROCEED (PAUSED MID-`v0.9.0`)

> **READ THIS FIRST.** Development was intentionally paused mid-`v0.9.0` at the user's request (low credits) to write full documentation and hand off cleanly. **Do NOT revert the uncommitted C++ WIP files** — they are ~95% done and compile cleanly.

### 1. Exact Repository & Working Tree State
- **Branch**: `experimental` (sole remote: Fortress Occidant HQ `https://foccidant.pages.dev/git/Battlemage.git`, web UI `https://foccidant.pages.dev/handoff/Battlemage`, live Pages site `https://foccidant.pages.dev/sites/Battlemage/`).
- **Last committed code baseline**: `bf7e149` (`v0.8.0` + `SERVER_USAGE.md`), followed by the docs-only pause commit on top.
- **5 uncommitted `v0.9.0` C++ WIP files left intact in the working tree** (DO NOT revert!):
  1. `battlemage-cpu/include/qwen4_cpu.h` + `battlemage-cpu/src/qwen4_cpu.cpp` — Zero-waste CPU layer load (`need_vec` vs `need_mat` skips FP32 dequant for GPU-resident 2D matrices; fixes `moe_ffn_layer` shared-expert guard; skips `output_hc_up/down` when on GPU; out-of-line `set_linear_backend()` clears layers only on backend pointer change). **Verified: CPU suite `8/8` passed (`-Wall -Wextra -Werror`, 1.87 s, zero warnings).**
  2. `tools/main.cpp` — Banner bumped `v0.8.0 → v0.9.0`.
  3. `battlemage-runtime/src/qwen4_gpu.cpp` — Parallel fast resident transcode (`transcode_gguf_to_bmg_q4` via `ExpertPool`), Win32 64-bit `LargeBinaryFile` (>4 GiB safe), `qwen4-resident.bmgq4` (`BMGR0001`) + indexed append-only `qwen4-experts.bmgq4` (`BMGE0001`) with FNV-1a fingerprint, 8-slot VRAM scratch ring inside `raw_arena`, 16 GB-safe adaptive `PinnedBuf` spillover LRU pool (`<=2.5 GiB`), 4-tier `moe_hc_dev_step` (VRAM → Pinned Spillover → Disk `.bmgq4` → CPU AVX2 `Q8_K`), destructor `[Qwen4GpuBackend stats]`. **Compiled cleanly with `icx 2026.3.0`; `9/10` SYCL AOT tests passed (`test_qwen4_gpu_parity`: `cos_sim=0.92424`, `reset_diff=0`).**
  4. `tests/test_qwen4.cpp` — Added `BATTLEMAGE_BMG_CACHE=0` in `test_qwen4_gpu_parity()`, added Test 6 `test_qwen4_bmg_cache()` (with diagnostic isolation already added right before pause; also switched `BATTLEMAGE_EXPERT_USAGE` from `"1"` to `cache_dir/expert-usage.bin` so no stray `1` file is created).
- Note: `.gitignore` already has `*.bmgq4` committed so disk caches will never be tracked.

### 2. Exact First Action When Resuming (Finish `v0.9.0`)
**Step A — Diagnose the 1 open bug in `test_qwen4_bmg_cache()`:**
- Before pausing, `test_qwen4_bmg_cache()` successfully loaded `52` resident tensors from cache (`1.64–2.0 ms`), opened `qwen4-experts.bmgq4` (`16/16` experts, `0.09–0.11 ms`), ran `vram_hits=80 cpu_misses=0`, and matched **`argmax(53 vs 53)`**, **but** failed `max_diff < 1e-4f` with **`max_diff = 1.30728`**.
- The diagnostic edit in `tests/test_qwen4.cpp` is ALREADY written (just not yet rebuilt/run). Run this first:
  ```powershell
  cmd.exe /c "call F:\ProgrammingToolsLocal\oneAPI\2026.3\oneapi-vars.bat >nul 2>&1 && cmake --build F:\Programming\Battlemage\build-sycl-aot --target battlemage-test-qwen4 -j && F:\Programming\Battlemage\build-sycl-aot\bin\battlemage-test-qwen4.exe"
  ```
- Read the printed lines `rt1 self-reset diff=...`, `worst at tok=... dim=...`, `isolate: d(rt1,rt3_nocache)=... d(rt2_cache,rt3_nocache)=...` to pinpoint whether the diff is in:
  1. `rt1` self-determinism / background promotion order,
  2. `qwen4-resident.bmgq4` (`load_or_build_residents()` in `qwen4_gpu.cpp`), or
  3. `qwen4-experts.bmgq4` (`warm_fill_from_usage()` / `append_expert_to_disk()` / `read_expert_from_disk()`).

**Step B — Fix, clean debug prints, and run full test suites:**
- Fix the root cause, remove temporary diagnostic `std::cout` lines from `tests/test_qwen4.cpp`.
- CPU (`build/`, `-Wall -Wextra -Werror`): must pass **8/8**:
  ```powershell
  cmake --build F:\Programming\Battlemage\build -j; if ($LASTEXITCODE -eq 0) { ctest --test-dir F:\Programming\Battlemage\build --output-on-failure }
  ```
- SYCL AOT (`build-sycl-aot/`, `icx 2026.3.0`, `bmg-g21`): must pass **10/10**:
  ```powershell
  cmd.exe /c "call F:\ProgrammingToolsLocal\oneAPI\2026.3\oneapi-vars.bat >nul 2>&1 && cmake --build F:\Programming\Battlemage\build-sycl-aot -j && ctest --test-dir F:\Programming\Battlemage\build-sycl-aot --output-on-failure"
  ```

**Step C — Run the 5 real Arc B580 `Qwen4-35B-A3B-UD-Q4_K_M` benchmarks:**
*(Save logs ONLY to your scratch dir, never inside `F:\Programming\Battlemage\`. In PowerShell, inner-quote multi-word prompts if using `Start-Process`.)*
1. Cold cache creation + TTFT check (target TTFT `12 s → <0.5 s`):
   `F:\Programming\Battlemage\build-sycl-aot\bin\battlemage.exe --model F:\Programming\Battlemage\models\qwen4\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --prompt "The capital of France" --tokens 40`
2. Cached fast boot (warm prompt; target startup `~42 s → ~2.5 s`, verify sustained tok/s): repeat command #1.
3. Long cold prompt >65 tok (verify coherence past token 65 + spillover tier stats; run twice to compare cold vs warm spillover):
   `... --prompt "Explain the memory hierarchy of modern GPUs in detail, covering registers, shared local memory, L1/L2 caches, and VRAM bandwidth:" --tokens 96`
4. ChatML streaming: `... --chat "What is the capital of France?" --tokens 48`
5. Per-token breakdown: `$env:BATTLEMAGE_QWEN4_TIMING='1'; ... --prompt "The capital of France" --tokens 12`

**Step D — Record verified `v0.9.0` numbers & publish to HQ:**
- Update `docs/ROADMAP_V09_V12.md`, `docs/index.html`, `docs/MEMORY_MAP.md`, and `HANDOFF.MD` with ONLY real measured numbers.
- Commit all `v0.9.0` C++ + doc changes on `experimental`.
- Push ONLY to Fortress Occidant HQ (never print `$url`!):
  ```powershell
  $url = python F:\ProgrammingToolsLocal\toolkit\hq.py --as battlemage git-url Battlemage
  git -C F:\Programming\Battlemage push $url experimental
  ```
- Post milestone via `python F:\ProgrammingToolsLocal\toolkit\hq.py --as battlemage say "..."` and verify `https://foccidant.pages.dev/sites/Battlemage/` returns HTTP 200 (custom `User-Agent` header required for Cloudflare).

**Step E — Continue to Phase 2 (`v0.9.5`)** in [`docs/ROADMAP_V09_V12.md`](docs/ROADMAP_V09_V12.md) (GPU-side router + device pointer table `-40` syncs, GPU QSA indexer/RMSNorm/mRoPE `-10` syncs, hidden Layer-0 PLE prefetch, GPU argmax, `SYCL command_graph`, `ROWS_PER_SG=2` MoE, FP16/BF16 GDN state).

### 3. Hard Rules & Gotchas for Next Agent
- **NEVER use GitHub (`origin`)** — forbidden by user. **Fortress Occidant HQ (`hq`)** is the sole remote. Never embed creds in `.git/config`, and **never print `hq.py git-url` output**.
- **Use `python` (not `python3`)** for `hq.py` (`python3` hits the WindowsApps stub).
- **Cloudflare Pages POST cap is 8 MB** — keep git push packs well under 8 MB; never commit `*.bmgq4`, `*.gguf`, binaries, or logs.
- **Custom `User-Agent` header** required when fetching `foccidant.pages.dev` via Python `urllib` (default gets Cloudflare 403).
- **F: drive only** for all builds, caches, and code; transient scratch logs go in the conversation artifact scratch dir.
- **Windows PowerShell 5.1**: no `&&` chaining; wrap SYCL builds in `cmd.exe /c "call F:\ProgrammingToolsLocal\oneAPI\2026.3\oneapi-vars.bat >nul 2>&1 && ..."`.
- **16 GB Windows RAM + `PinnedBuf` safety**: never make `PinnedBuf<T>` `static` (must be an `Impl` member destroyed before `SYCLContext` teardown); keep pinned host memory bounded (`<=2.5 GiB` default).
- **No fabricated metrics**: clearly separate verified measurements from targets.

### Documentation Index
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — module map, full SYCL/ESIMD/XMX kernel catalog, Qwen4 dataflow diagram, CLI flags & env vars
- [`docs/MEMORY_MAP.md`](docs/MEMORY_MAP.md) — Arc B580 11,875 MiB VRAM layout, 16 GiB RAM budget, BMG-Q4 slot layout, `.bmgq4` binary specs
- [`docs/ROADMAP_V09_V12.md`](docs/ROADMAP_V09_V12.md) — 6-phase master plan (`v0.9.0 → v1.2.0`), roofline math, 31 verified `blk.40` MTP tensors
- [`docs/index.html`](docs/index.html) — static zero-CDN portal auto-published at `https://foccidant.pages.dev/sites/Battlemage/`
- [`SERVER_USAGE.md`](SERVER_USAGE.md) — Fortress Occidant HQ git/loop/pages guide
- [`BENCHMARKS.md`](BENCHMARKS.md) & [`FRONTIER_COMPARISON.md`](FRONTIER_COMPARISON.md) — dense benchmarks & 10-engine matrix

---

---

## What This Is

Battlemage is a from-scratch LLM inference engine targeting **only** Intel Battlemage (Xe HPG) GPUs via oneAPI Level Zero / SYCL. It is **not** a fork of llama.cpp. It studies reference engines for ideas, then builds its own clean implementation. NVIDIA CUDA, Apple MLX, and generic CPU fallback are explicitly **not** the primary path — Battlemage/Xe HPG XMX is the target.

---

## What Was Done (Complete Work)

### M1 — Project Scaffolding (COMPLETE, pushed)
Commit `3a82388` on GitHub.

**Files created:**
| File | Purpose |
|------|---------|
| `CMakeLists.txt` | Root CMake build config; C++20, Ninja, optional SYCL/OpenCL flags |
| `PROJECT_SKETCH.md` | Mission, reference engine table, tech stack, directory layout, M1–M6 milestones |
| `.gitignore` | Excludes build output, model weights (`.gguf`, `.safetensors`, etc.), OS temp |
| `include/battlemage/device.h` | Device abstraction class (CPU / IntelBattlemage / IntelOther), XMX queries |
| `include/battlemage/memory.h` | Buffer + KVCache classes |
| `include/battlemage/scheduler.h` | Scheduler interface (submit/tick/is_complete/take_response) |
| `include/battlemage/tensor.h` | Tensor class (F32/F16/BF16/I8/I4) |
| `battlemage-core/CMakeLists.txt` + `src/` | Static lib: device.cpp, memory.cpp, scheduler.cpp, tensor.cpp |
| `battlemage-gguf/CMakeLists.txt` + `src/` + `include/` | GGUF reader (header + KV metadata + tensor table + tensor data loading) |
| `battlemage-quant/CMakeLists.txt` + `src/` + `include/` | Quantization stubs (INT4 quantize/dequantize) |
| `battlemage-kernels/CMakeLists.txt` + `src/` + `include/` | Kernel declarations (matmul, attention, rms_norm) — SYCL/OpenCL/CPU backends |
| `battlemage-runtime/CMakeLists.txt` + `src/` + `include/` | Inference runtime stub |
| `tools/CMakeLists.txt` + `main.cpp` | Entry point: device enumeration, prints device info |
| `tests/CMakeLists.txt` + test files | Unit tests |

**Verification:** `cmake .. -G Ninja` configures cleanly. `ninja` builds all targets. `ctest` passes 2/2. `bin/battlemage.exe` runs and prints CPU reference device info.

### M2 — CPU Reference Inference Baseline (COMPLETE, pushed)
Commit `7a7388a` and `414d013` on GitHub.

**New modules:**
| Module | Purpose |
|--------|---------|
| `battlemage-core/include/battlemage/tokenizer.h` | Tokenizer: vocab load, encode/decode, special IDs (unk/bos/eos) |
| `battlemage-core/src/tokenizer.cpp` | Tokenizer impl + sampling (temperature, top-k, top-p) |
| `battlemage-quant/include/quant.h` + `src/quant.cpp` | Full GGUF dequantization: Q4_0, Q4_1, Q8_0, Q8_1 + fp16 conversion |
| `battlemage-cpu/` (new dir) | CPU reference kernels: matmul, linear, rms_norm, silu, rope, softmax, attention + Model class |
| `battlemage-runtime/` (rewritten) | Runtime: full forward pass (embedding → transformer blocks → RMS norm → LM head), text generation with tokenizer + sampling |
| `tools/main.cpp` | CLI: `--model`, `--tokenizer`, `--prompt`, `--tokens` flags |
| `tests/test_tokenizer.cpp`, `test_sampling.cpp`, `test_quant.cpp` | New unit tests |

**GGUF support:** F32, F16, BF16, I8/I16/I32, plus quantized types Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1/Q2_K/Q3_K_*/Q4_K_*/Q5_K_*/Q6_K/Q8_K/IQ1_*/IQ2_*/IQ3_*.

**Verification:** All 5 ctest tests pass. `bin/battlemage.exe` loads GGUF models and runs CPU reference inference with timing.

### Reference Engines (READ-ONLY STUDY, under `references/`)
All 10 cloned with `--depth 1`, verified intact as git submodules (gitlinks, mode 160000):

| # | Engine | Path | Files | Language | What to Study |
|---|--------|------|-------|----------|---------------|
| 1 | llama.cpp | `references/llama.cpp` | 5,377 | C/C++ | GGUF format, CPU+GPU mixed inference, structure |
| 2 | ggml | `references/ggml` | 2,791 | C | Tensor backend, primitive ops, memory layout |
| 3 | Strata | `references/Strata` | 10,501 | C++20 | Single-user MoE on consumer hardware, expert offload |
| 4 | Basalt | `references/Basalt` | 4,068 | C++ | Blackwell-optimized engine, MoE, kernel structure |
| 5 | ExLlamaV2 | `references/ExLlamaV2` | 326 | Python/CUDA | CUDA kernels, quantization formats |
| 6 | ExLlamaV3 | `references/ExLlamaV3` | 1,159 | Python/CUDA | EXL3 format, expert offload, kernels |
| 7 | KTransformers | `references/KTransformers` | 1,639 | C++/CUDA | MoE offloading, CPU/GPU mixing |
| 8 | MLC-LLM | `references/MLC-LLM` | 837 | C++/Python | Cross-platform, runtime kernel compilation |
| 9 | TensorRT-LLM | `references/TensorRT-LLM` | 38,542 | C++/CUDA | Production serving patterns (NVIDIA reference) |
| 10 | ik_llama.cpp | `references/ik_llama.cpp` | 2,975 | C++ | SOTA quantization types, performance |

**Note:** ExLlamaV3 and KTransformers were re-cloned from corrected URLs (`turboderp-org/exllamav3`, `kvcache-ai/ktransformers`) after initial URLs failed. TensorRT-LLM checkout required `git config --global core.longpaths true` due to Windows "Filename too long" on `.cubin.tar.zst` files.

---

## Directory Structure (`F:\Programming\Battlemage\`)

```
F:\Programming\Battlemage\
├── .git/
├── .gitignore
├── CMakeLists.txt
├── PROJECT_SKETCH.md
├── HANDOFF.MD
├── battlemage-core/
│   ├── CMakeLists.txt
│   ├── include/battlemage/
│   │   ├── device.h
│   │   ├── memory.h
│   │   ├── scheduler.h
│   │   ├── tensor.h
│   │   └── tokenizer.h
│   └── src/
│       ├── device.cpp
│       ├── memory.cpp
│       ├── scheduler.cpp
│       ├── tensor.cpp
│       └── tokenizer.cpp
├── battlemage-gguf/
│   ├── CMakeLists.txt
│   ├── include/gguf_reader.h
│   └── src/gguf_reader.cpp
├── battlemage-quant/
│   ├── CMakeLists.txt
│   ├── include/quant.h
│   └── src/quant.cpp
├── battlemage-kernels/
│   ├── CMakeLists.txt
│   ├── include/kernels.h
│   └── src/kernels.cpp
├── battlemage-cpu/
│   ├── CMakeLists.txt
│   ├── include/cpu_kernels.h
│   └── src/cpu_kernels.cpp
├── battlemage-runtime/
│   ├── CMakeLists.txt
│   ├── include/runtime.h
│   └── src/runtime.cpp
├── tools/
│   ├── CMakeLists.txt
│   └── main.cpp
├── tests/
│   ├── CMakeLists.txt
│   ├── test_device.cpp
│   ├── test_memory.cpp
│   ├── test_tokenizer.cpp
│   ├── test_sampling.cpp
│   └── test_quant.cpp
├── build/              (CMake output, gitignored)
│   ├── bin/
│   │   ├── battlemage.exe
│   │   ├── battlemage-runtime.exe
│   │   ├── battlemage-test-device.exe
│   │   ├── battlemage-test-memory.exe
│   │   ├── battlemage-test-tokenizer.exe
│   │   ├── battlemage-test-sampling.exe
│   │   └── battlemage-test-quant.exe
│   └── lib/
├── references/         (10 cloned engines as gitlinks)
│   ├── llama.cpp
│   ├── ggml
│   ├── Strata
│   ├── Basalt
│   ├── ExLlamaV2
│   ├── ExLlamaV3
│   ├── KTransformers
│   ├── MLC-LLM
│   ├── TensorRT-LLM
│   └── ik_llama.cpp
└── scratch/            (temp, gitignored)
```

---

## Build Commands

**Build SYCL GPU backend (`build-sycl/`, Release, using ONLY `F:\ProgrammingToolsLocal` tools):**
```cmd
call F:\ProgrammingToolsLocal\env.bat
cmake -S F:\Programming\Battlemage -B F:\Programming\Battlemage\build-sycl -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_MAKE_PROGRAM=F:/ProgrammingToolsLocal/ninja/ninja.exe ^
  -DCMAKE_CXX_COMPILER=F:/ProgrammingToolsLocal/oneAPI/2026.3/bin/icx.exe ^
  -DBATTLEMAGE_USE_SYCL=ON -DBATTLEMAGE_USE_OPENCL=OFF
cmake --build F:\Programming\Battlemage\build-sycl
ctest --test-dir F:\Programming\Battlemage\build-sycl --output-on-failure
F:\Programming\Battlemage\build-sycl\bin\battlemage.exe --info
```
> Use `icx.exe` (MSVC frontend) on Windows with CMake + Ninja, and pass `-DCMAKE_BUILD_TYPE=Release` so `joint_matrix` layout constants fold properly in device IR.

**Configure CPU baseline (using ONLY `F:\ProgrammingToolsLocal` tools):**
```powershell
& "F:\ProgrammingToolsLocal\cmake-4.5.2-windows-x86_64\bin\cmake.exe" -S "F:\Programming\Battlemage" -B "F:\Programming\Battlemage\build" -G Ninja `
  -DCMAKE_MAKE_PROGRAM="F:/ProgrammingToolsLocal/ninja/ninja.exe" `
  -DCMAKE_CXX_COMPILER="F:/ProgrammingToolsLocal/llvm-mingw-20261215-ucrt-x86_64/bin/clang++.exe" `
  -DBATTLEMAGE_USE_SYCL=OFF -DBATTLEMAGE_USE_OPENCL=OFF
```

**Build:**
```powershell
& "F:\ProgrammingToolsLocal\cmake-4.5.2-windows-x86_64\bin\cmake.exe" --build "F:\Programming\Battlemage\build"
```

**Test:**
```powershell
& "F:\ProgrammingToolsLocal\cmake-4.5.2-windows-x86_64\bin\ctest.exe" --test-dir "F:\Programming\Battlemage\build" --output-on-failure
```

**Run engine:**
```powershell
build\bin\battlemage.exe --model models\example.gguf --tokenizer vocab.txt --prompt "Hello" --tokens 32
```

**Full oneAPI / SYCL + local tools environment:**
```cmd
call F:\ProgrammingToolsLocal\env.bat
```
Or from PowerShell:
```powershell
cmd /c "call F:\ProgrammingToolsLocal\env.bat && sycl-ls"
```

**Compiler paths (all under `F:\ProgrammingToolsLocal\`):**
- LLVM-MinGW Clang 23.1.8 (CPU): `F:\ProgrammingToolsLocal\llvm-mingw-20261215-ucrt-x86_64\bin\clang++.exe`
- Intel oneAPI `icpx` 2026.3.0 (SYCL/GPU): `F:\ProgrammingToolsLocal\oneAPI\2026.3\bin\icpx.exe`
- Intel oneAPI `icx` 2026.3.0 (C/C++): `F:\ProgrammingToolsLocal\oneAPI\2026.3\bin\icx.exe`
- CMake 4.5.2: `F:\ProgrammingToolsLocal\cmake-4.5.2-windows-x86_64\bin\cmake.exe`
- Ninja 1.13.2: `F:\ProgrammingToolsLocal\ninja\ninja.exe`
- Level Zero SDK 1.37.0: `F:\ProgrammingToolsLocal\level-zero-sdk-1.37.0\`

---

## Tools Installed (`F:\ProgrammingToolsLocal\`)

See `F:\ProgrammingToolsLocal\README.MD` for the full reference and `F:\ProgrammingToolsLocal\env.bat` for shell activation.

| Tool | Version | Path |
|------|---------|------|
| CMake | `4.5.2` | `F:\ProgrammingToolsLocal\cmake-4.5.2-windows-x86_64\bin\cmake.exe` |
| Ninja | `1.13.2` | `F:\ProgrammingToolsLocal\ninja\ninja.exe` |
| LLVM-MinGW (UCRT) | `20261215` (Clang `23.1.8`) | `F:\ProgrammingToolsLocal\llvm-mingw-20261215-ucrt-x86_64\bin\clang++.exe` |
| Level Zero SDK | `1.37.0` | `F:\ProgrammingToolsLocal\level-zero-sdk-1.37.0\` |
| Intel oneAPI Toolkit | `2026.3.0.487` | `F:\ProgrammingToolsLocal\oneAPI\` (unified bin: `2026.3\bin\`) |

**External System Dependencies:**
- **Visual Studio 2022 Build Tools** (`17.14.47`, MSVC `14.44.35207`, Windows SDK `10.0.26100.0`) at `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools` (wired via User env var `VS2022INSTALLDIR`).
- **Intel(R) Arc(TM) B580 Graphics Driver** (`32.0.101.9261`) + oneAPI Level Zero runtime (`1.34.0`).

**User Environment Variables:**
- `PATH`: `F:\ProgrammingToolsLocal;F:\ProgrammingToolsLocal\cmake-4.5.2-windows-x86_64\bin;F:\ProgrammingToolsLocal\ninja;F:\ProgrammingToolsLocal\llvm-mingw-20261215-ucrt-x86_64\bin;F:\ProgrammingToolsLocal\oneAPI\2026.3\bin;C:\Users\Alex\AppData\Local\Microsoft\WindowsApps` (corrupted `cmd.exe` banner removed).
- `VS2022INSTALLDIR`: `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools`
- `LEVEL_ZERO_SDK`: `F:\ProgrammingToolsLocal\level-zero-sdk-1.37.0`

---

## Git State

- **Active remote (sole source of truth)**: `hq` → `https://foccidant.pages.dev/git/Battlemage.git` (web UI `https://foccidant.pages.dev/handoff/Battlemage`; guide: [`SERVER_USAGE.md`](SERVER_USAGE.md))
- **Retired remote (DO NOT USE)**: `origin` (GitHub — forbidden by user)
- **Active branch**: `experimental`
- **Last committed code baseline**: `bf7e149` (`v0.8.0` + `SERVER_USAGE.md`), with `v0.9.0` C++ WIP left uncommitted locally during pause — see **Next Agent Quick-Start** at the top of this file.
- References stored as gitlinks (submodules) — `git submodule init/update` needed on fresh clone.

---

## Milestones (from PROJECT_SKETCH.md)

| Milestone | Goal | Status |
|-----------|------|--------|
| M1 | Repo scaffolding, CMake, clean build, `.gitignore` | ✅ Complete |
| M2 | GGUF loader + CPU reference inference (baseline correctness) | ✅ Complete |
| M3 | Battlemage kernel port (Xe2-HPG XMX) + GPU inference | ✅ Complete (committed `17f62dc`) |
| M4 | Quantization (INT4/INT3/FP8/INT8 XMX) on Battlemage | ✅ Complete (committed `fe957b5`) |
| M5 | Paged KV cache + incremental decode + continuous batching | ✅ Complete (committed `8e7c84e`) |
| M6 | Benchmark vs llama.cpp on Battlemage hardware | ✅ Complete — see [BENCHMARKS.md](BENCHMARKS.md) |

---

## M6 — Real GGUF v3 & Head-to-Head Benchmark vs `llama.cpp` SYCL (COMPLETE)

See [BENCHMARKS.md](BENCHMARKS.md) for full tables, microbenchmarks, reproduction commands, and bottleneck analysis.

**What was built:**
- Official **GGUF v3 reader** (`battlemage-gguf/`): `u64` string lengths, nested `ARRAY` skipping, `general.alignment`, GGML→row-major dim reversal, exact `GGMLType` enum values.
- Exact GGUF v3 block dequantizers (`battlemage-quant/`): `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q6_K`, `BF16`, `F16`, `F32`.
- Architecture-agnostic metadata (`{arch}.*`, `rms_norm_eps`) in `battlemage-cpu/`.
- **Persistent `GPUWorkspace`**, non-blocking `host_to_device_async()`, FP16 embedding table (`kernel_embedding_f16_to_f32`), last-row gather before final RMSNorm + LM head (`kernel_gather_rows_f32`), and dedicated `m == 1` + fused `2 <= m <= 8` multi-row W4A16 kernels.
- `tools/bench.cpp` (`battlemage-bench`) + reference `build-llamacpp-sycl\bin\llama-bench.exe` (`oneDNN`, `MKL`, `XMX DPAS`, `ESIMD`, `Level Zero`, `SYCL Graph`).

**Headline Arc B580 Results (`Llama-3.2-1B-Instruct-Q4_0.gguf`, `pp512`, `tg128`, `reps=3`):**
- **Battlemage `BMG-Q4` (`BS=1`)**: `pp512 = 4,057.0 tok/s`, `tg128 = 53.4 tok/s` (`18.72 ms/step`), `1164.16 MiB` VRAM
- **Battlemage `BMG-Q4` (`BS=4`)**: `pp512 = 4,418.3 tok/s`, `tg128 = 166.6 tok/s` (`41.6/seq`)
- **Battlemage `BMG-Q4` (`BS=8`)**: `pp512 = 4,674.9 tok/s`, **`tg128 = 267.3 tok/s`** (`33.4/seq`)
- **`llama.cpp` SYCL (`fa=1`)**: `pp512 = 13,887.0 tok/s`, `tg128 = 329.6 tok/s` (`3.03 ms/step`), `729.75 MiB` VRAM
- **Unit tests**: `9/9` passed (`build-sycl/`, Release); `7/7` passed (`build/` CPU LLVM-MinGW `-Werror`).

---

## Frontier 10-Engine Comparison

See [FRONTIER_COMPARISON.md](FRONTIER_COMPARISON.md) for the full matrix comparing Battlemage (and our measured Arc B580 numbers) against all 10 cloned engines under `references/` (`llama.cpp`, `ggml`, `Strata`, `Basalt`, `ExLlamaV2`, `ExLlamaV3`, `KTransformers`, `MLC-LLM`, `TensorRT-LLM`, `ik_llama.cpp`).

---

## M5 — GPU-Resident Paged KV Cache & Continuous Batching (COMPLETE)

**What was built:**
- `include/battlemage/memory.h` + `battlemage-core/src/memory.cpp`: Upgraded `KVCache` to a single contiguous **GPU device USM pool** (when SYCL GPU is active), keeping existing API backward-compatible and adding `retain_page()`, `pool_base()`, `is_device()`.
- `battlemage-kernels/include/kernels.h` + `src/kernels_sycl.cpp` + `src/kernels.cpp`:
  - `kernel_rope_batched_f32`: per-row absolute `positions[num_rows]` strided RoPE.
  - `kernel_kv_cache_write_f16`: appends K/V into `[num_pages, n_layers, 2, page_tokens, n_kv_heads, head_dim]` FP16 paged pool.
  - `kernel_paged_attention_f32`: unified causal GQA online-softmax PagedAttention supporting solo decode, multi-token prefill, and mixed continuous batches in one kernel.
- `battlemage-runtime/include/runtime.h` + `src/runtime.cpp`: Added `init_kv_cache()`, `create_sequence()`, `free_sequence()`, `sequence_length()`, `kv_free_pages()`, `kv_total_pages()`, `kv_page_tokens()`, and unified row-tagged `forward_batch_paged()` (GPU + CPU identical layout). Upgraded `generate()` to use incremental paged decode.
- `battlemage-runtime/include/batch_scheduler.h` + `src/batch_scheduler.cpp`: Implemented `ContinuousBatchScheduler : Scheduler` with KV-page admission control (reserving growth pages for decode slots at page boundaries), mixed prefill+decode steps, deterministic greedy `temperature == 0.0f` support, and immediate KV page reclamation on EOS/`max_tokens`.
- `tests/test_paged_kv.cpp`: Incremental paged decode exactness, Basalt-style solo-vs-batch conformance, scheduler admission & zero-leak test, and Arc B580 batch decode throughput benchmark.

**Verified Arc B580 M5 Results (`build-sycl/`, Release, `icx 2026.3.0`):**
- Incremental paged KV decode (`page_tokens=2`) vs full-prefix: **`max_err = 0.00`**, argmax `31/31`.
- Basalt-style solo vs batch conformance (4 variable-length seqs × 4 steps): **`worst_err = 0.00`**, 100% identical tokens.
- `ContinuousBatchScheduler`: `6/6` completed in `7` ticks (`active <= 3`), **`16/16` KV pages reclaimed (zero leaks)**.
- Continuous batching throughput (`2-layer tiny Llama`, `32` decode steps):
  - `FP16`: `BS=1: 2467.7 tok/s` → **`BS=8: 21220.9 tok/s (8.60× speedup)`**
  - `BMG-Q4`: `BS=1: 2546.4 tok/s` → `BS=8: 15089.4 tok/s (5.93× speedup)`
- **All tests**: `9/9` passed (`build-sycl/`, `3.82s`); `7/7` passed (`build/` CPU LLVM-MinGW `-Werror`, `0.75s`).

---

## M4 — Quantization & INT8 XMX DPAS on Battlemage (COMPLETE)

**What was built:**
- Fixed `battlemage-gguf/src/gguf_reader.cpp` quantized block sizes/bytes (`Q4_0=18`, `Q4_1=20`, `Q8_0=34`, `Q8_1=36`, `Q2_K..Q8_K` 256-element blocks) and safe byte-sized `I8` allocation in `load_tensor_data()`.
- Added Battlemage-native GPU-aligned SOA quantization formats in `battlemage-quant/`:
  - **OCP FP8 E4M3FN** (`f32_to_fp8_e4m3`, `fp8_e4m3_to_f32`, per-row FP32 scales).
  - **BMG-Q4** (group-32 symmetric INT4, 16B `uint4`-aligned packed words + FP16 scales).
  - **BMG-Q3** (group-32 symmetric INT3, 12B packed `3 × uint32_t` words + FP16 scales).
- Added singleton reusable device USM scratch buffer `get_sycl_scratch()` in `SYCLContext` (freed safely before queue teardown).
- Implemented GPU kernels in `battlemage-kernels/src/kernels_sycl.cpp` (with CPU fallbacks in `kernels.cpp`):
  - **INT8 XMX DPAS** (`kernel_matmul_xmx_i8_i32`): `8×16×32` hardware DPAS tiles, `32×64` work-group fast path, exact edge tail.
  - **BMG-Q4 / BMG-Q3 / BMG-FP8**: GPU dequant kernels, fused zero-materialization **SIMD16 decode GEMVs** (`M == 1`), and chunked dequant → XMX DPAS prefill (`M > 1`) with `ldc` output stride.
- Integrated `QuantMode` (`FP16`, `FP8`, `Q4`, `Q3`) and `gpu_weight_bytes()` into `battlemage-runtime/` and `--quant fp16|fp8|q4|q3` into `tools/main.cpp`.
- Added `tests/test_quant_sycl.cpp` and extended `tests/test_gpu_inference.cpp` across all 4 quant modes.

**Verified Arc B580 M4 Benchmarks (`build-sycl/`, Release, `icx 2026.3.0`):**
- **INT8 XMX DPAS (`1024×1024×1024`)**: **`0.0524 ms/iter — 40.95 TOPS`** (`max_diff = 0` exact across `64×64×64`, `128×256×128`, `13×29×45`).
- **LLM Decode GEMV (`M=1, K=4096, N=4096`)**:
  - `FP16`: `0.0827 ms | 405.8 GB/s | 1.00× | 32.00 MiB`
  - `FP8 (E4M3FN)`: `0.0473 ms | 354.9 GB/s | 1.75× | 16.02 MiB`
  - `BMG-Q4`: **`0.0190 ms | 496.3 GB/s | 4.35× | 9.00 MiB`**
  - `BMG-Q3`: `0.0424 ms | 173.2 GB/s | 1.95× | 7.00 MiB`
- **End-to-end 2-layer Llama GGUF Parity (`battlemage-test-gpu-inference`)**:
  - `FP16`: `173,312 B (1.90× vs FP32)` | `max_err = 0.00` | argmax `63/63`, `39/39`
  - `FP8`: `99,840 B (3.29× vs FP32)` | `max_err = 0.07` | argmax `63/63`, `39/39`
  - `BMG-Q4`: `61,440 B (5.35× vs FP32)` | `max_err = 0.19 / 0.14` | decode argmax `39/39`
  - `BMG-Q3`: `51,712 B (6.36× vs FP32)` | `max_err = 0.28 / 0.22` | decode argmax `39/39`
- **All tests**: `8/8` passed (`build-sycl/`, `1.64s`); `6/6` passed (`build/` CPU LLVM-MinGW `-Werror`, `0.19s`).

---

## M3 — Battlemage Xe2-HPG XMX Kernel Port & GPU Inference (COMPLETE)

**What was built:**
- `battlemage-core/include/battlemage/sycl_context.h` + `src/device_sycl.cpp`: Level Zero V2 / SYCL device detection for `Intel(R) Arc(TM) B580 Graphics` (`0x8086:0xe20b`, Xe2-HPG, 160 CUs, 11875 MiB VRAM, 128 KiB SLM, SIMD16, XMX matrix width up to 64), singleton in-order `sycl::queue`, `device_synchronize()`.
- `battlemage-core/src/memory.cpp` + `include/battlemage/memory.h`: Device USM `Buffer` (`sycl::malloc_device` / `memcpy` / `free`), host staging on `map()`/`unmap()`, and fixed move constructor/assignment.
- `battlemage-kernels/src/kernels_sycl.cpp` + `src/kernels.cpp` + `include/kernels.h`:
  - Direct-global **Xe2-HPG XMX `joint_matrix`** GEMM & Linear (`8×16×16` DPAS tiles, `32×64` work-group tiled interior fast path, `layout::col_major` zero-transpose `W[N, K]`, aligned-stride guard + safe scalar edge tail).
  - SIMD16 subgroup-reduction GEMV fast path for `M == 1` decode.
  - GPU `kernel_rms_norm_f32`, strided `kernel_rope_f32`, fused `kernel_swiglu_f32`, `kernel_add_f32`, `kernel_embedding_f32`, `kernel_f32_to_f16` / `kernel_f16_to_f32`.
  - Online-softmax **causal GQA attention** (`kernel_attention_gqa_f32`, O(1) extra memory, `head_dim <= 256`).
- `battlemage-runtime/src/runtime.cpp` + `include/runtime.h`: Uploads weights once to GPU VRAM (FP16 XMX weights, FP32 embeddings/norms), runs full transformer forward pass on GPU (both standard `blk.{L}.*` and legacy `layers.{L}.*` GGUF tensor names, tied or untied `output.weight`), exposes `set_use_gpu()`, `using_gpu()`, and `forward_tokens()`.
- `battlemage-cpu/`: Causal attention mask, `rope_strided_f32`, `llama.rope.freq_base` / `llama.feed_forward_length` metadata, F16 GGUF loading.
- `tools/main.cpp`: Added `--info` and `--cpu` flags.
- `tests/test_sycl_kernels.cpp` + `tests/test_gpu_inference.cpp`: Unit tests using `BM_CHECK` (always active in Release/Debug) verifying every GPU kernel, end-to-end 2-layer Llama GGUF CPU-vs-GPU parity, and XMX GEMM throughput.

**Verified Arc B580 Results (`build-sycl/`, Release, `icx 2026.3.0`):**
- `battlemage-test-sycl-kernels`:
  - `XMX Matmul (64x64x64)`: `max_err = 3.58e-7`
  - `XMX Matmul (128x256x128)`: `max_err = 7.15e-7`
  - `XMX Matmul (13x29x37)` (unaligned edge): `max_err = 2.38e-7`
  - `XMX Linear (M=16, K=128, N=256, bias=0/1)`: `max_err = 4.77e-7`
  - `XMX Linear (M=1, K=256, N=128, bias=1)` (GEMV): `max_err = 5.96e-7`
  - `RMSNorm (8x256)`: `max_err = 2.38e-7`
  - `RoPE (seq=8, nh=8, nkvh=2, hd=64)`: `q_err = 1.09e-6, k_err = 1.22e-6`
  - `SwiGLU (N=4096)`: `max_err = 2.38e-7`
  - `GQA Causal Attention (seq=16, nh=8, nkvh=2, hd=64)`: `max_err = 1.19e-7`
  - **XMX GEMM 1024×1024×1024**: **`0.09069 ms/iter — 23.68 TFLOPS`**
- `battlemage-test-gpu-inference` (2-layer tiny Llama GGUF, CPU FP32 vs Arc B580 FP16 XMX):
  - Prefill `{1, 5, 12, 7}`: `max_err = 0.000774`, argmax `63 == 63`
  - Decode `{1}`: `max_err = 0.000500`, argmax `39 == 39`
- **All tests**: `7/7` passed (`build-sycl/`, `1.22s`); `6/6` passed (`build/` CPU LLVM-MinGW `-Werror`, `0.17s`).

**Discovered B580 hardware XMX combinations:**
`matrix_combinations` reports FP16→FP32 support for `M=1..8, N=16, K=16`, `M=16, N=16, K=16`, `M=1, N=64, K=16/32`, and `M=32, N=64, K=16/32`!

---

## Key Design Decisions

1. **Battlemage-only GPU target**: No CUDA, no Metal, no generic GPU abstraction. Xe HPG XMX matrix engines are the compute target.
2. **GGUF read compatibility**: Can load llama.cpp-format models for study and baseline testing.
3. **Custom model format planned**: Battlemage-optimized format alongside GGUF read support.
4. **CPU reference first**: M2 builds a correct CPU implementation before porting to GPU, so M3+ has a correctness baseline.
5. **C++20, no external dependencies beyond oneAPI**: Self-contained engine, minimal third-party deps.

---

## v0.2 Performance Innovation Push (COMPLETE — Beats `llama.cpp` SYCL on Decode & VRAM!)

On `Llama-3.2-1B-Instruct-Q4_0.gguf` (`Intel Arc B580`, `pp512`, `tg128`, `reps=3`):
- **Decode (`tg128`, `BS=1`)**: `53.4` → **`397.9 tok/s` (`2.51 ms/step`)** — **`7.45×` faster than v0.1**, **`1.21×` (+21%) faster than `llama.cpp` SYCL (`329.6 tok/s`, `3.03 ms`)**.
- **VRAM (`BMG-Q4`)**: `1,164.16` → **`663.16 MiB`** — **`9%` smaller than `llama.cpp` (`729.75 MiB`)**.
- **Prefill (`pp512`, `BS=1`)**: `4,057` → **`9,544.0 tok/s`** — **`2.35×` faster than v0.1** (`96%` of `llama.cpp` `fa=0`).
- **Batch-8 (`BMG-Q4`)**: `pp512 = 10,943.3 tok/s`, `tg128 = 633.7 tok/s`.
- **Microbenchmarks**: FP16 XMX GEMM `1024³` **`40.83 TFLOPS`** (`1.72×`), INT8 XMX `1024³` **`41.47 TOPS`**, `BMG-Q4` GEMV **`509.5 GB/s`**.
- **Verified**: `build-sycl/` **`9/9` passed** (including new `D=64` FlashDecode + SYCL `command_graph` parity test: `prefill_err=0.00, decode_err=0.00, graph_match=yes, cpu_match=yes`); `build/` CPU `-Werror` **`7/7` passed**.

---

## v0.3 Victory Push (COMPLETE — Beats `llama.cpp` SYCL on EVERY Metric!)

On `Llama-3.2-1B-Instruct-Q4_0.gguf` (`Intel Arc B580`, `reps=3`):
- **Writing speed (4-bit)**: **`402.6 tok/s`** (`2.48 ms/token`) vs `llama.cpp` `329.6 tok/s` → **`+22%` faster (`7.54×` vs v0.1)**.
- **Writing speed (3-bit)**: **`437.2 tok/s`** (`2.29 ms/token`, **`516 MiB` VRAM**!) → **`+33%` faster than `llama.cpp` 4-bit**.
- **Reading speed (512-tok prompt, 4-bit)**: **`14,916.5 tok/s` (JIT) / `15,407.6 tok/s` (AOT)** vs `llama.cpp` `13,887.0 tok/s` → **`+7.4%` to `+11%` faster (`3.8×` vs v0.1)**.
- **Reading speed (1,024-tok prompt, 4-bit)**: **`16,378.2 tok/s`** (`2.37×` faster than v0.2!).
- **VRAM (4-bit)**: **`663.16 MiB`** vs `llama.cpp` `729.75 MiB` (`-67 MiB` smaller).
- **Batch-8 (4-bit)**: **`18,978.3 tok/s` reading · `604.7 tok/s` writing** (identical tokens across `BS=1/4/8`).
- **Microbenchmarks**: FP16 XMX **`66.49 TFLOPS`**, INT8 XMX **`74.85 TOPS`** (`max_diff=0`), `BMG-Q4` GEMV **`652.3 GB/s`**, `BMG-Q3` GEMV **`478.9 GB/s`**.
- **Verified**: `build-sycl/` **`9/9` passed** (`D=64` FlashAttn-2 XMX + FlashDecode + Graph parity `0.00` error); `build/` CPU `-Werror` **`7/7` passed**.

---

## v0.4 Scaling to 3B & 8B (COMPLETE — Beats `llama.cpp` SYCL Decode & VRAM on 1B, 3B, AND 8B!)

Streaming layer-by-layer GGUF loader (`0.27 s` index time, `< 500 MB` RAM) + bit-exact `Q4_0 → BMG-Q4` transcoder + `Q5_K` dequant + quantized untied `token_embd` + `D=128` parity (`0.00` error):
- **Llama 3.2 1B (`Q4_0`)**: `BMG-Q4` **`398.7`** vs `llama.cpp` `329.6 tok/s` writing (**+21%**), **`14,831`** vs `13,887 tok/s` reading (**+7%**), **`663`** vs `730 MiB` VRAM (**-9%**).
- **Llama 3.2 3B (`Q4_0`, `D=128`)**: `BMG-Q4` **`163.0`** (`Q3: 185.7`) vs `llama.cpp` `138.6 tok/s` writing (**+18%**), `4,665` vs `4,705 tok/s` reading (**99% tied**), **`1,724`** (`Q3: 1,341`) vs `1,823 MiB` VRAM (**-5%**).
- **Llama 3.1 8B (`Q4_K_M`, `D=128`)**: `BMG-Q4` **`81.7`** (`Q3: 95.2`) vs `llama.cpp` `78.1 tok/s` writing (**+5%** / **+22% on Q3**), `2,231` vs `2,952 tok/s` reading (`76%`), **`4,309`** (`Q3: 3,351`) vs `4,685 MiB` VRAM (**-8%**).
- **Verified**: `build-sycl/` **`9/9` passed** (`D=64` & `D=128` FlashAttn-2 XMX + FlashDecode + Graph parity: `0.00` error); `build/` CPU `-Werror` **`7/7` passed**.

---

## v0.5 Sweep Across 1B, 3B, AND 8B (COMPLETE — Beats `llama.cpp` SYCL on EVERY Metric!)

Fused zero-staging W4A16 XMX prefill (`SM_ROW_STRIDE=36` `half2` SLM + `half8` loads + `4×4` burst, `50.2 TFLOPS`), fused prefill Gate+Up+SwiGLU → FP16 (`~96 GRFs`, zero FP32 `ffn_gu` round-trip), `PAIRS_PER_WG=8` decode GEMVs, vectorized norm/argmax/SwiGLU/RoPE, and multi-threaded CPU quantization:

- **Llama 3.2 1B (`Q4_0`)**: `BMG-Q4` **`20,433.6`** vs `llama.cpp` `13,887 tok/s` reading (**+47%**), **`436.6`** vs `329.6 tok/s` writing (**+32%**), **`663`** vs `730 MiB` VRAM (**-9%**); `BS=4`: `20,611` reading / `559.5` writing; `BMG-Q3`: **`490.5 tok/s`** writing (`+49%` vs `llama.cpp` 4-bit, `516 MiB` VRAM).
- **Llama 3.2 3B (`Q4_0`)**: `BMG-Q4` **`7,038.3`** vs `4,705 tok/s` reading (**+50%**), **`167.5`** vs `138.6 tok/s` writing (**+21%**), **`1,724`** vs `1,823 MiB` VRAM (**-5%**); `BS=4`: `7,711.8` reading / `228.1` writing; `BMG-Q3`: **`203.3 tok/s`** writing (`+47%`, `1,341 MiB` VRAM).
- **Llama 3.1 8B (`Q4_K_M`)**: `BMG-Q4` **`3,175.6 tok/s` (`161.2 ms`)** vs `llama.cpp` `2,952 tok/s` (`173.5 ms`) reading (**+8%**), **`89.4`** vs `78.1 tok/s` writing (**+14%**, `88%` GDDR6 peak!), **`4,309`** vs `4,685 MiB` VRAM (**-8%**); `BS=4`: `3,106` reading / `100.6` writing; `BMG-Q3`: **`103.8 tok/s`** writing (`+33%`, `3,351 MiB` VRAM).
- **Microbenchmarks**: Fused W4A16 XMX `46.64 / 45.13 / 50.21 TFLOPS` (`max_err=0.00`), INT8 XMX **`74.40 TOPS`** (`max_diff=0`), BMG-Q4 decode GEMV **`658 GB/s`**, BMG-Q3 **`481 GB/s`**.
- **Verified**: `build-sycl/` **`9/9` passed**; `build/` CPU `-Werror` **`7/7` passed**.

---

## v0.6 Experimental (COMPLETE on `experimental` — Real BPE Tokenizer, Chat, RoPE Fix, Prefix Cache, AOT `bmg-g21`)

- **GGUF BPE Tokenizer & Chat (`battlemage-gguf`, `battlemage-core`, `battlemage-runtime`, `tools/main.cpp`)**:
  - Retained `tokenizer.ggml.tokens`, `tokenizer.ggml.merges`, `tokenizer.ggml.token_type`, `tokenizer.ggml.bos_token_id`, `eos_token_id`, `unknown_token_id`, and `tokenizer.chat_template` from GGUF metadata.
  - Implemented byte-level BPE (`load_gguf_bpe`, GPT-2/Llama-3 byte↔unicode table, Llama-3 pre-tokenizer, merge-rank map, special token splitting) and Llama-3 Instruct chat template formatting.
  - Added streaming `Runtime::generate_stream()`, `Runtime::chat()`, `Runtime::tokenize()`, `Runtime::format_chat_prompt()`, and `Runtime::prepare()`; wired `--chat`, `--system`, `--temp`, `--top-p`, `--ctx`, `--show-tokens` into `battlemage.exe`.
- **Critical Model Parity Fix (NORM RoPE + `rope_freqs.weight`)**:
  - Fixed Llama-3 RoPE to `GGML_ROPE_TYPE_NORMAL` (consecutive pairs `(2i, 2i+1)`) while retaining opt-in `neox` (interleaved half-split) for Qwen3/Gemma/GPT-NeoX style architectures, and loaded optional `rope_freqs.weight` scaling factors (`theta / ff[i]`).
  - Also fixed CPU `forward_cpu` / CPU paged reference path to work on lazy-streaming large GGUF models (`cpu_f32_tensor` lazy cache).
  - Verified real English greedy chat on **1B, 3B, and 8B Q4** models: all answer `"The capital of France is Paris."` for `"What is the capital of France?"` in FP16 and BMG-Q4.
- **Prefix KV Cache Reuse (Copy-on-Write via Page Refcounts)**:
  - Implemented `reuse_prefix_cache()`, `commit_prefix_cache()`, `clear_prefix_cache()`, and `prefill_prompt()`. Complete KV pages are shared across sequences via `KVCache::retain_page()`/`free_page()` with `max_tokens-1` suffix guarantee; `test_prefix_cache_reuse` verifies exact logits parity (`max_err < 2e-2`) and zero leaks.
- **AOT Battlemage Build (`-DBATTLEMAGE_SYCL_AOT_BMG=ON`, `bmg-g21`)**:
  - Updated CMake AOT link flag to `-fsycl-targets=spir64_gen -Xs "-device bmg-g21"`.
  - Built and verified `build-sycl-aot/`: `9/9` tests pass, 1B Q4 `pp512=19,983 tok/s`, `tg128=435.0 tok/s`, `663.16 MiB` VRAM (identical to JIT with zero startup JIT delay on kernels).
- **Tests**: `build/` CPU `7/7` passed, `build-sycl/` GPU `9/9` passed, `build-sycl-aot/` AOT GPU `9/9` passed (including new GGUF BPE unit test and prefix cache reuse test).

---

## v0.7 Experimental — W4A8 `s4×s8` XMX Prefill + ESIMD 2D-Block-Load FP16 GEMM (COMPLETE locally)

- **Direct `s4 × s8` XMX DPAS W4A8 Prefill (`kernels_sycl.cpp`, `kernels.h`, `kernels.cpp`)**:
  - Dynamic per-32-group INT8 quantization of FP16 activations (`kernel_quantize_rows_q8_tile_f16`) into tile-VNNI layout `[tm_pad][ng][64 int32]` + scales `[tm_pad][ng][8 fp32]`.
  - Direct BMG-Q4 W4A8 ESIMD kernel (`W4A8DirectKernel<MT, NT, CHECK_BOUNDS>`): loads BMG-Q4 weights directly via `load_2d<uint32_t, 4, 16, true>` transposed 2D block loads, XORs `0x88888888` in-register (excess-8 → signed `s4`), executes hardware `xmx::dpas<8, 8, s4, s8>`, and rescales per-group with outer-product `ws * xs` into FP32 accumulators. Branchless exact-bounds specialization for aligned shapes.
  - Integrated into `kernel_linear_q4_f16_f32` (for `m >= 16`) and `kernel_linear_q4_w4a8_gate_up_swiglu_f16` (fused Gate+Up+SwiGLU).
  - Standalone benchmark: `56.6 TOPS` (`512×4096×4096`), `48.3 TOPS` (`512×4096×14336`), **`71.5 TOPS`** (`512×28672×4096`), `max_err = 0.01` vs FP32 reference.
- **ESIMD 2D-Block-Load FP16 GEMM (`launch_esimd_f16_gemm<GRF, MT, NT>`)**:
  - Zero-SLM `load_2d` + `prefetch_2d` (2 steps ahead) + 4×4 WG L1/L2 panel swizzle (`kPanelN=8`), transposed `W` loads directly into VNNI-2 packed B operand, dispatched for aligned `TransposeB` linear layers.
  - Standalone benchmark: `69.0 TFLOPS` (`512×4096×4096`), **`84.25 TFLOPS`** (`512×28672×4096`, `max_err = 1.3e-7`).
- **End-to-End Arc B580 Benchmarks (`pp512 / tg128 / VRAM`, AOT `bmg-g21`)**:
  - **Llama 3.2 1B Q4**: `pp512 = 23,886 tok/s` (+17% vs v0.5, +72% vs llama.cpp), `tg128 = 438.1 tok/s`, `663.16 MiB`.
  - **Llama 3.2 3B Q4**: `pp512 = 8,815 tok/s` (+25% vs v0.5, +87% vs llama.cpp), `tg128 = 177.8 tok/s`, `1,724.03 MiB`.
  - **Llama 3.1 8B Q4_K_M**: `pp512 = 3,973 tok/s` (+25% vs v0.5, +35% vs llama.cpp), `tg128 = 89.3 tok/s`, `4,308.64 MiB`.
  - **1B FP16**: `pp512 = 18,139 tok/s (JIT)`, `tg128 = 155.3 tok/s`.
- **Tests**: `build/` CPU `7/7` passed, `build-sycl/` GPU `9/9` passed (`battlemage-test-sycl-kernels` + `battlemage-test-quant-sycl` cover ESIMD FP16 GEMM and W4A8 ESIMD GEMM).

---

## v0.7 Experimental (Continued) — KV-Q8 Quantized Paged KV Cache (COMPLETE locally)

Quantized paged KV cache (`KV-Q8`: symmetric INT8 codes + FP16 scale per 64-dim group) halving KV cache VRAM while preserving coherence and decode speed:

- **API & CLI (`runtime.h/.cpp`, `tools/main.cpp`, `tools/bench.cpp`)**:
  - Added `KVQuantMode { FP16, Q8 }`, `Runtime::set_kv_quant()`, `kv_quant()`, and `kv_cache_bytes()`; `--kv-q8` CLI flag in `battlemage` and `battlemage-bench`.
  - Paged KV storage split into a contiguous INT8 code pool (`KVCache` with `uint8_t` pages: `[max_pages, n_layers, 2(K,V), page_tokens, kv_dim]`) plus a separate FP16 scale `Buffer` (`[max_pages, n_layers, 2, page_tokens, n_kv_heads, ng]`, `ng = ceil(head_dim/64)`), indexed by the same physical page IDs so prefix-cache page refcounting/CoW works unchanged.
- **Fused quantized KV write kernel (`kernels_sycl.cpp`, `kernels.h`, `kernels.cpp`)**:
  - `kernel_rope_qkv_and_kv_write_q8`: single pass doing Q RoPE (+optional FP16 out for attention), K RoPE, V copy, and per-64-dim INT8 quantization (`scale = amax/127`, stored as FP16) via 16-lane subgroups writing codes + scales directly into the paged pools. CPU reference implementation added.
- **Direct INT8-reading paged attention (`kernel_paged_attention_q8_f16_out`)**:
  - `launch_paged_attention_q8_flash_decode<64/128>` for `num_rows <= 8` (16 subgroups × split-K over tokens + SMEM log-sum-exp merge).
  - `launch_paged_attention_q8_prefill<64/128>` for `num_rows > 8` (8 subgroups/WG, online softmax in log2 space reading `int8` codes + FP16 group scales), plus a generic fallback for other `head_dim` values. CPU reference implementation added; CPU paged path supports both KV-FP16 and KV-Q8.
- **Tests (`tests/test_paged_kv.cpp`)**:
  - `test_kv_q8_exactness` (generic `head_dim=16` fallback): `max_err = 0.01`, argmax exact.
  - `test_kv_q8_model_parity` for `D=64` and `D=128`: 11-step plan covering short prefill (6 rows → split-K decode kernel), decode steps (1 row), long chunk (12 rows → prefill kernel), and batched decode (2 rows): worst `max_err = 0.02` (D=64) / `0.04` (D=128), argmax exact on every step.
  - `test_kv_q8_prefix_cache`: KV-Q8 prefix cache reuse `max_err = 0.00`, zero page leaks.
- **Verified Arc B580 Benchmarks (AOT `bmg-g21`, BS=1)**:
  - **Llama 3.2 1B Q4**: KV VRAM `21.00 → 10.83 MiB` (`0.52×`); `pp512 = 23,812.6 → 14,127.5 tok/s`; `tg128 = 431.9 → 411.6 tok/s`; identical greedy tokens.
  - **Llama 3.1 8B Q4_K_M**: KV VRAM `76.00 → 39.19 MiB` (`0.52×`); `pp512 = 3,725.6 → 3,013.8 tok/s`; `tg64 = 86.6 → 86.0 tok/s` (essentially equal, decode dominated by weights).
  - **Chat coherence (`--kv-q8`)**: 1B and 8B Q4 both answer `"The capital of France is Paris."` for `"What is the capital of France?"`.
  - At 32K context on 8B, KV cache is ~2.1 GiB in KV-Q8 vs ~4.2 GiB in FP16.
  - Note: KV-Q8 prefill attention currently uses the scalar subgroup path (no XMX) which is why `pp512` is slower than FP16 FlashAttn-2 XMX; an XMX `s8×s8` QK/PV path is a straightforward follow-up.
- **Tests**: `build/` CPU `7/7` passed, `build-sycl/` GPU `9/9` passed, `build-sycl-aot/` AOT `9/9` passed.
- **Git**: pushed to Fortress Occidant HQ (`https://foccidant.pages.dev/git/Battlemage.git`, branch `experimental`; see [`SERVER_USAGE.md`](SERVER_USAGE.md) for the credential-free `battlemage` bot push workflow).

---

## v0.8 Experimental — Qwen4-35B-A3B Architecture Track (COMPLETE on `experimental`!)

**Goal**: run **Qwen4-35B-A3B** (released Dec 2026; 40 layers = 30 Gated DeltaNet + 10 Qwen Sparse Attention, 256 routed experts top-8 + shared, 4-stream Hyper-Connections, 20B PLE n-gram table, MTP head, 1M ctx) faster and more reliably than llama.cpp/Strata/Basalt on the B580 (12 GB VRAM, 16 GB RAM, NVMe).

### v0.8.0 — Full GPU Acceleration & Device-Resident Pipeline (DONE, verified on Arc B580)
- **Multi-shard GGUF loader (`battlemage-gguf`)**: per-shard data offsets (`GGUFShardInfo`), auto-discovery of split shards via `split.count`/`split.no` and `-0000N-of-0000M` filenames (from shard 1 OR shard 2), zero-copy mmap shards (`MappedShard`), explicit `load_files()`, raw byte range reads (`load_tensor_raw_range`), full small scalar array metadata retention.
- **Dequantizers, Transcoders & Quantized CPU Fallback (`battlemage-quant`)**: `IQ4_NL` / `IQ4_XS` dequantizers; fused single-pass `transcode_gguf_to_bmg_q4()` (no F32 intermediate); AVX2-vectorized `gemv_gguf_quant()` for Q4_0/Q8_0/IQ4_NL/Q4_K/Q5_K/Q6_K/IQ4_XS **plus** F32/F16/BF16 fallback for unquantized/synthetic models.
- **Tokenizer & Chat (`battlemage-core`, `tools/main.cpp`)**: `qwen4`/`qwen35` pre-tokenizer, `add_bos_token` respected (`false` on Qwen4), Qwen4 ChatML+thinking template; CLI bumped to **`v0.8.0`** with live streaming `--chat` and concise `[Stats] prefill/ttft | decode` output.
- **CPU Reference & Parity (`battlemage-cpu`)**: `Qwen4Config` parsing + complete `Qwen4CpuEngine` (HC, GDN, QSA lightning indexer + top-k, PLE n-gram hash + dilated conv, MoE top-8 + shared expert, partial IMROPE, LM head). Synthetic `qwen4exp` matches llama.cpp reference logits to `max_err = 1.3e-5` (3 tok) / `1.7e-5` (11 tok sparse top-k).
- **Arc B580 GPU Architecture (`battlemage-kernels`, `battlemage-runtime/src/qwen4_gpu.h/.cpp`)**:
  - **Resident non-expert weights**: 475 tensors as BMG-Q4 in VRAM (**1,241.86 MiB**).
  - **BMG-Q4 VRAM expert arena**: **8,910 MiB** (**5,280 expert slots** across 40 layers) executed with `kernel_moe_bmg_q4_f16` (3.3–5× faster than native K-quant decode).
  - **Warm-fill + background promoter + LocalMaxxer bias**: parallel startup warm-fill from persisted `models\qwen4\expert-usage.bin` (up to 5,259/5,280 slots filled), low-contention background promoter for misses (explicit `done`/`consumed` lifecycle + memory reclaim + eviction guard), and resident-expert routing bias (`BATTLEMAGE_MOE_CBIAS=0.2`, `BATTLEMAGE_MOE_CPROT=5`).
  - **Device-resident 4-stream HC residual pipeline**: keeps `res_hc[hc*embd]` on device across layers via `begin_token_res_hc`, `gdn_hc_dev_step` (0 syncs), `qsa_hc_proj_dev_step` (1 sync), `qsa_attn_out_combine_dev_step` (0 syncs), `moe_hc_dev_step` (1 sync all-resident via layer-indexed `moe_desc_host_ring`, hybrid GPU+CPU miss overlap), and `output_hc_lm_dev_step` (1 sync) — dropping `gpu_batch` calls from 142 → 22 → **1/token** (PLE only) and `hc` overhead to **0 ms**.
  - **Pinned USM host staging (`PinnedBuf<T>`)**: RAII `sycl::malloc_host` buffers for all hot H2D/D2H transfers (owned by `Impl`, torn down before `SYCLContext`), plus parallelized 16-row mmap PLE reads (`~3 ms → 0.17–0.83 ms`).
- **Correctness Fixes**:
  - `kernel_gdn_prep_f32`: added `reset_hist` (`pos == 0`) for exact multi-run sequence reset (`reset_diff = 0`).
  - QSA K/V device cache growth (`ensure_qsa_kv`): copies existing rows `[0..pos)` D2D and waits before replacing buffers (fixes corruption past token 65).
  - `Runtime::reset_kv_cache()`: re-attaches `qwen4_backend_` when recreating `qwen4_engine_`.
  - Background promoter: added `promo_ready_count`, preserved `count`, guarded eviction threshold, freed `packed` immediately after upload, and fixed `PromoReq::consumed` erase predicate (eliminating `0xC0000005` UAF).
  - `Qwen4GpuBackend::init()` caps layer slots to `n_experts`; fixed `expert_cache_bytes()` reporting.
- **Verified Arc B580 Results (`Qwen4-35B-A3B-UD-Q4_K_M`, 2 shards, 35.2 GB, AOT `bmg-g21`)**:
  - **Progression**: ~9,000 ms/tok (CPU baseline) → ~312 ms/tok (pass 1) → ~23–25 ms/tok (41–43 tok/s, BMG-Q4 arena) → 16.6–17.5 ms/tok (57–60 tok/s, fused GDN/HC/MoE + parallel PLE) → **10.52–11.69 ms/tok (85.5–95.0 tok/s peak warm all-resident!)**.
  - **Per-token warm breakdown (`run_devres_paris2.txt`)**: `hc=0`, `attn=3.66–4.19 ms` (`gdn=2.09–2.52 ms`, `qsa=1.57–1.68 ms`), `ffn=4.77–5.89 ms`, `ple=0.17–0.83 ms`, `lm=0.87–0.91 ms`, `gpu_batch=1/token`.
  - **Clean end-to-end warm prompt (Bench D, `"The capital of France"`, 40 tok, no timing overhead)**: `39 tokens in 672.8 ms` (**58.0 tok/s sustained average**, coherent English).
  - **Long prompt >65 tok (Bench B, GPU memory hierarchy, 96 tok)**: coherent technical prose past token 65 (`95 tokens in 5452.9 ms`, `17.4 tok/s` cold prompt).
  - **ChatML streaming (Bench C, `"What is the capital of France?"`, 48 tok)**: clean streamed thinking + `"The capital of France is **Paris**."` (`47 tokens in 1801.0 ms`, `26.1 tok/s` cold prompt).
- **Tests**:
  - `build/` (CPU LLVM-MinGW, `-Wall -Wextra -Werror`): **8/8 passed** (`1.74s`, zero warnings).
  - `build-sycl-aot/` (SYCL AOT `bmg-g21`): **10/10 passed** (`4.71s`), including new `test_qwen4_gpu_parity` (`cos_sim=0.92424`, `max_diff=0.527851` vs `max_abs_cpu=1.26161`, **`reset_diff=0`** bit-exact).
- **Usage**:
  - `build-sycl-aot\bin\battlemage.exe --model models\qwen4\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --prompt "The capital of France" --tokens 40`
  - `build-sycl-aot\bin\battlemage.exe --model models\qwen4\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --chat "What is the capital of France?" --tokens 48`
- **Git**: committed on `experimental` and pushed to Fortress Occidant HQ (`https://foccidant.pages.dev/git/Battlemage.git`; see [`SERVER_USAGE.md`](SERVER_USAGE.md) for `hq.py` CLI and push workflow).

### Possible Future Enhancements (v0.8.x+)
1. **Disk-persisted BMG-Q4 expert cache** (`models/qwen4/*.bmq4`) to eliminate the ~16–19s startup warm-fill transcode.
2. **MTP speculative decoding** using `blk.40.*` (`nextn_eh_proj`, etc.) + GDN/QSA state snapshot & rollback.
3. **Faster cold CPU-miss path** (NVMe prefetch / larger RAM cache pinning) to raise cold-prompt averages closer to the 85–95 tok/s all-resident ceiling.
4. **Head-to-head benchmark suite** vs `llama.cpp` SYCL, Strata, and Basalt on Qwen4-35B-A3B.

---

## Immediate Next Steps (v0.7 continued)

1. **XMX-accelerated KV-Q8 prefill attention** (direct `s8 × s8` DPAS for QKᵀ/PV, or dequant-to-FP16 tile staging) to recover prefill throughput; plus **KV-Q4 / KV-Q2 + FWHT-256 rotation** for 4–8× KV compression.
2. **Lossless Speculative Decoding** using multi-row W4A16 verify windows + n-gram / compact draft model.
3. **CHAT + long-context regression sweep** across 1B/3B/8B after KV-Q8 and W4A8 changes.
4. **MoE + Tiered VRAM/RAM/SSD Hot-Expert Cache** and sub-4-bit `BMG-Q2`.

---

## Known Issues / Gotchas

- `git push` shows `git: 'credential-manager-core' is not a git command` warning but succeeds — Git Credential Manager handles auth.
- Windows `core.autocrlf=true` causes LF→CRLF warnings on commit — harmless.
- References are gitlinks (submodules) — fresh clones need `git submodule update --init`.
- TensorRT-LLM clone required `core.longpaths true` due to long `.cubin.tar.zst` filenames on Windows.
- Old shells opened before the User `PATH` repair may still carry the old corrupted `cmd.exe` banner string, which breaks `vcvarsall.bat` (`Microsoft was unexpected at this time.`). Open a fresh terminal after the repair so `env.bat` works cleanly.
- `F:\ProgrammingToolsLocal\_extract` and `F:\ProgrammingToolsLocal\_cache` were created by the elevated Intel installer and require Administrator permissions if you want to remove them later (~4.5 GB total on `F:`).

---

## Contact / Ownership

- Owner: AdaLEX-dev
- Email: alex@adalex.dev
- HQ Repo: https://foccidant.pages.dev/handoff/Battlemage (server guide: [`SERVER_USAGE.md`](SERVER_USAGE.md))
- All work on F drive only. No other drives used.
