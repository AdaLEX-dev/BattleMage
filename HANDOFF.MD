# HANDOFF.MD — Battlemage LLM Inference Engine

## Project Identity
- **Name**: Battlemage
- **Goal**: A dedicated, hyperfast, hyperefficient, bleeding-edge LLM inference engine built **exclusively for Intel Battlemage (Arc) discrete GPUs**.
- **Primary language**: C++20
- **Build system**: CMake 3.31.4 + Ninja 1.12.1
- **Compiler**: Clang 23.1.7 (LLVM-MinGW) for CPU; Intel oneAPI clang++ (DPC++/SYCL) for GPU
- **Project root**: `F:\Programming\Battlemage\`
- **Git remote**: `https://github.com/AdaLEX-dev/Battlemage` (branch `main`)
- **GitHub user**: AdaLEX-dev
- **Git user**: AdaLEX-dev / alex@adalex.dev
- **Tools path**: `F:\ProgrammingToolsLocal\` (cmake, ninja, oneAPI on PATH)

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

**Configure (from `F:\Programming\Battlemage\build\`):**
```
cmake .. -G Ninja -DBATTLEMAGE_USE_SYCL=OFF -DBATTLEMAGE_USE_OPENCL=OFF
```

**Build:**
```
ninja
```

**Test:**
```
ctest --output-on-failure
```

**Run engine:**
```
bin\battlemage.exe --model models\example.gguf --tokenizer vocab.txt --prompt "Hello" --tokens 32
```

**oneAPI environment (for SYCL builds):**
```
cmd /c "C:\Progra~2\Intel\oneAPI\setvars.bat"
```

**Compiler paths:**
- Clang 23 (CPU): `C:\Program Files\WinGet\Packages\MartinStorsjo.LLVM-MinGW.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\llvm-mingw-20261202-ucrt-x86_64\bin\c++.exe`
- Intel oneAPI clang++ (SYCL): `C:\Program Files (x86)\Intel\oneAPI\compiler\2025.1\bin\clang++.exe`
- CMake: `F:\ProgrammingToolsLocal\cmake-3.31.4-windows-x86_64\bin\cmake.exe`
- Ninja: `F:\ProgrammingToolsLocal\ninja.exe`

---

## Tools Installed (`F:\ProgrammingToolsLocal\`)

| Tool | Version | Path |
|------|---------|------|
| CMake | 3.31.4 | `cmake-3.31.4-windows-x86_64\bin\cmake.exe` |
| Ninja | 1.12.1 | `ninja.exe` |
| Intel oneAPI Base Toolkit | 2025.1.3.8 | `C:\Program Files (x86)\Intel\oneAPI\oneapi-base-toolkit\` |
| LLVM-MinGW Clang | 23.1.7 | `C:\Program Files\WinGet\Packages\MartinStorsjo.LLVM-MinGW.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\` |

**PATH:** `F:\ProgrammingToolsLocal` and `F:\ProgrammingToolsLocal\cmake-3.31.4-windows-x86_64\bin` added persistently via `setx`.

---

## Git State

- Remote: `origin` → `https://github.com/AdaLEX-dev/Battlemage`
- Branch: `main`
- Last commit: `414d013` "feat: CPU-side text generation pipeline" (pushed)
- Previous commits: `7a7388a` (M2), `3a8238a` (M1), `16c083a` (initial sketch)
- References stored as gitlinks (submodules) — `git submodule init/update` needed on fresh clone

---

## Milestones (from PROJECT_SKETCH.md)

| Milestone | Goal | Status |
|-----------|------|--------|
| M1 | Repo scaffolding, CMake, clean build, `.gitignore` | ✅ Complete |
| M2 | GGUF loader + CPU reference inference (baseline correctness) | ✅ Complete |
| M3 | Battlemage kernel port (XMX) + GPU inference | ⏸️ PAUSED — needs oneAPI SYCL |
| M4 | Quantization (INT4/INT3/FP8) on Battlemage | ⏸️ Not started |
| M5 | Paged KV cache + continuous batching | ⏸️ Not started |
| M6 | Benchmark vs llama.cpp on Battlemage hardware | ⏸️ Not started |

---

## What Was Paused / Blocked

**M3 (Battlemage XMX kernel port) is blocked on Intel oneAPI SYCL setup.**

oneAPI Base Toolkit 2025.1.3.8 IS installed at `C:\Program Files (x86)\Intel\oneAPI\oneapi-base-toolkit\`, but:
1. **No Visual Studio** found — `setvars.bat` warns VS not in standard location. SYCL/DPC++ compilation typically needs MSVC headers/libs.
2. **icpx not found** — only `clang++.exe` available in `compiler/2025.1\bin/`. Need to verify SYCL support.
3. **No Battlemage GPU confirmed** — system has Intel Graphics Software/drivers but no verified Arc/Battlemage dGPU detected yet.

**To unblock M3:**
- Install Visual Studio 2022 Build Tools (or set `VS2022INSTALLDIR`)
- Run `setvars.bat` to activate oneAPI env
- Test `clang++ -fsycl` compilation
- Detect Battlemage GPU via Level Zero (`zeInit`/`zeDriverGet`) or SYCL (`sycl::device::get_devices()`)
- Write `battlemage-core/src/device_sycl.cpp` and `battlemage-kernels/src/kernels_sycl.cpp`
- Enable `-DBATTLEMAGE_USE_SYCL=ON` in CMake

---

## Key Design Decisions

1. **Battlemage-only GPU target**: No CUDA, no Metal, no generic GPU abstraction. Xe HPG XMX matrix engines are the compute target.
2. **GGUF read compatibility**: Can load llama.cpp-format models for study and baseline testing.
3. **Custom model format planned**: Battlemage-optimized format alongside GGUF read support.
4. **CPU reference first**: M2 builds a correct CPU implementation before porting to GPU, so M3+ has a correctness baseline.
5. **C++20, no external dependencies beyond oneAPI**: Self-contained engine, minimal third-party deps.

---

## Immediate Next Steps (in order)

1. **Install VS 2022 Build Tools** — needed for oneAPI SYCL compilation on Windows.
2. **Activate oneAPI env**: `cmd /c "C:\Progra~2\Intel\oneAPI\setvars.bat"`
3. **Verify SYCL compiler**: `clang++ -fsycl --version` or `icpx --version`
4. **Detect Battlemage GPU**: Write a small SYCL/Level Zero probe to list devices.
5. **Implement `device_sycl.cpp`**: Level Zero/SYCL device detection, XMX capability queries.
6. **Implement `kernels_sycl.cpp`**: SYCL kernels for matmul, attention, rms_norm targeting XMX.
7. **Enable SYCL in CMake**: `-DBATTLEMAGE_USE_SYCL=ON`
8. **M4**: INT4/INT3/FP8 quantization kernels on XMX.
9. **M5**: Paged KV cache + continuous batching on device memory.
10. **M6**: Benchmark vs llama.cpp on same Battlemage hardware.

---

## Known Issues / Gotchas

- `git push` shows `git: 'credential-manager-core' is not a git command` warning but succeeds — Git Credential Manager handles auth.
- Windows `core.autocrlf=true` causes LF→CRLF warnings on commit — harmless.
- References are gitlinks (submodules) — fresh clones need `git submodule update --init`.
- TensorRT-LLM clone required `core.longpaths true` due to long `.cubin.tar.zst` filenames on Windows.
- oneAPI offline installer ran as administrator; VS integration disabled (`NEED_VS2019_INTEGRATION=0`, `NEED_VS2022_INTEGRATION=0`).
- No Battlemage GPU confirmed in system yet — verify hardware before M3 kernel work.

---

## Contact / Ownership

- Owner: AdaLEX-dev
- Email: alex@adalex.dev
- GitHub: https://github.com/AdaLEX-dev/Battlemage
- All work on F drive only. No other drives used.
