# BENCHMARKS.md — Intel Arc B580 Scaling Results (1B → 3B → 8B, v0.5)

Apples-to-apples real-model benchmarks on the **exact same Intel Arc B580 GPU** comparing **Battlemage v0.5** against **`llama.cpp` SYCL** (`oneDNN`, `MKL`, `XMX DPAS`, `ESIMD`, `Level Zero`).

## Plain-English Scoreboard (1 User, 4-bit, Arc B580)

| Model | Writing Speed: **OURS** vs `llama.cpp` | Reading Speed: **OURS** vs `llama.cpp` | VRAM: **OURS** vs `llama.cpp` |
|-------|----------------------------------------|----------------------------------------|-------------------------------|
| **Llama 3.2 1B** (`Q4_0`) | **`436.6`** vs `329.6 tok/s` (**+32%**) | **`20,434`** vs `13,887 tok/s` (**+47%**) | **`663`** vs `730 MiB` (**-9%**) |
| **Llama 3.2 3B** (`Q4_0`) | **`167.5`** vs `138.6 tok/s` (**+21%**) | **`7,038`** vs `4,705 tok/s` (**+50%**) | **`1,724`** vs `1,823 MiB` (**-5%**) |
| **Llama 3.1 8B** (`Q4_K_M`) | **`89.4`** vs `78.1 tok/s` (**+14%**) | **`3,176`** vs `2,952 tok/s` (**+8%**) | **`4,309`** vs `4,685 MiB` (**-8%**) |

*Note: On `3B` and `8B`, `llama.cpp` SYCL's `command_graph` hung on `3B tg128`, so `llama-bench` ran with `GGML_SYCL_DISABLE_GRAPH=1 -fa 1 -r 3`. Battlemage ran its default full stack including SYCL `command_graph` replay with zero hangs.*

---

## Full v0.5 Scaling Matrix (`pp512`, `tg128`, `reps=3`)

| Model | Engine / Mode | Users | VRAM | Load Index | Reading (`pp512`) | Writing agg (`tg128`) | ms/token |
|-------|---------------|------:|-----:|-----------:|------------------:|----------------------:|---------:|
| **1B** | **Battlemage v0.5 `BMG-Q4`** | 1 | **`663.16 MiB`** | `0.28 s` | **`20,433.6 tok/s`** | **`436.6 tok/s`** | **`2.29 ms`** |
| **1B** | Battlemage v0.5 `BMG-Q4` | 4 | **`663.16 MiB`** | `0.26 s` | **`20,611.0 tok/s`** | **`559.5 tok/s`** | `7.15 ms` |
| **1B** | **Battlemage v0.5 `BMG-Q3`** | 1 | **`515.85 MiB`** | `0.28 s` | `10,265.0 tok/s` | **`490.5 tok/s`** | **`2.04 ms`** |
| **1B** | `llama.cpp` SYCL (`fa=1`) | 1 | `729.75 MiB` | — | `13,887.0 tok/s` | `329.6 tok/s` | `3.03 ms` |
| **3B** | **Battlemage v0.5 `BMG-Q4`** | 1 | **`1,724.03 MiB`** | `0.27 s` | **`7,038.3 tok/s`** | **`167.5 tok/s`** | **`5.99 ms`** |
| **3B** | Battlemage v0.5 `BMG-Q4` | 4 | `1,724.03 MiB` | `0.28 s` | **`7,711.8 tok/s`** | **`228.1 tok/s`** | `17.54 ms` |
| **3B** | **Battlemage v0.5 `BMG-Q3`** | 1 | **`1,341.06 MiB`** | `0.27 s` | `3,345.1 tok/s` | **`203.3 tok/s`** | **`4.92 ms`** |
| **3B** | `llama.cpp` SYCL (`fa=1`, no-graph) | 1 | `1,822.72 MiB` | — | `4,705.3 tok/s` | `138.6 tok/s` | `7.22 ms` |
| **8B** | **Battlemage v0.5 `BMG-Q4`** | 1 | **`4,308.64 MiB`** | `0.30 s` | **`3,175.6 tok/s`** | **`89.4 tok/s`** | **`11.19 ms`** |
| **8B** | Battlemage v0.5 `BMG-Q4` | 4 | `4,308.64 MiB` | `0.26 s` | **`3,106.4 tok/s`** | **`100.6 tok/s`** | `39.77 ms` |
| **8B** | **Battlemage v0.5 `BMG-Q3`** | 1 | **`3,351.39 MiB`** | `0.26 s` | `1,530.1 tok/s` | **`103.8 tok/s`** | **`9.63 ms`** |
| **8B** | `llama.cpp` SYCL (`fa=1`, no-graph) | 1 | `4,685.30 MiB` | — | `2,951.8 tok/s` | `78.1 tok/s` | `12.80 ms` |

*Sanity: On all three models (`1B`, `3B`, `8B`), `BMG-Q4` `BS=1` and `BS=4` emitted identical greedy tokens. Battlemage v0.5 wins EVERY metric (Reading, Writing, and VRAM) on 1B, 3B, and 8B.*

---

## Microbenchmarks (Arc B580 Hardware Kernels, v0.5)

| Kernel | Shape | v0.1 | v0.3/v0.4 | **v0.5 (JIT)** | Accuracy |
|--------|-------|-----:|----------:|---------------:|---------:|
| FP16 XMX GEMM (`128×128`, `4×4`/SG) | `1024³` | `23.7 TFLOPS` | `66.49 TFLOPS` | **`62.7–66.5 TFLOPS`** | `max_err = 3.6e-7` |
| INT8 XMX DPAS (`64×128`, `2×4`/SG) | `1024³` | `40.95 TOPS` | `74.85 TOPS` | **`74.40 TOPS`** | **`max_diff = 0`** |
| Fused W4A16 XMX (`512×4096×4096`) | `down_proj` | — | `26.1 TFLOPS`* | **`46.64 TFLOPS`** | `max_err = 0.00` |
| Fused W4A16 XMX (`512×4096×14336`) | `up/gate` | — | `25.4 TFLOPS`* | **`45.13 TFLOPS`** | `max_err = 0.00` |
| Fused W4A16 XMX (`512×28672×4096`) | `gate_up` | — | `28.8 TFLOPS`* | **`50.21 TFLOPS`** | `max_err = 0.00` |
| Decode GEMV **`BMG-Q4`** | `M=1, 4096²` | `502.1 GB/s` | `652.3 GB/s` | **`654.0–658.1 GB/s`** | `max_err = 4.8e-7` |
| Decode GEMV **`BMG-Q3`** | `M=1, 4096²` | `174.0 GB/s` | `478.9 GB/s` | **`480.7 GB/s`** | `max_err = 2.7e-7` |

*\*Initial v0.5 fused W4A16 baseline before SLM half2 optimization.*

---

## What Changed in v0.5
1. **Fused Zero-Staging W4A16 XMX Prefill Kernel** ([kernels_sycl.cpp](file:///f:/Programming/Battlemage/battlemage-kernels/src/kernels_sycl.cpp)): Cooperative 32-byte coalesced `uint4` loads + `4×`-reduced `half2` magic-bias (`0x64006400u`) unpack into 16-byte-aligned conflict-free SLM (`SM_ROW_STRIDE = 36` `half2`), `128`-bit `half8` SLM loads, and full `4×4` back-to-back 16-DPAS systolic burst — eliminating the `13.95 GB` FP16 GDDR6 staging buffer and lifting W4A16 prefill from `26 → 50.2 TFLOPS` (`max_err = 0.00`).
2. **Fused W4A16 Prefill Gate+Up+SwiGLU → FP16** ([kernels_sycl.cpp](file:///f:/Programming/Battlemage/battlemage-kernels/src/kernels_sycl.cpp), [runtime.cpp](file:///f:/Programming/Battlemage/battlemage-runtime/src/runtime.cpp)): Paired `64 gate + 64 up` columns per workgroup (`~96 GRFs`, zero spills), shared `tA[4]` halving activation traffic, in-register SwiGLU + hardware `joint_matrix_store` directly to FP16 — eliminating the `58.7 MB/layer` FP32 `ffn_gu` GDDR6 round-trip and separate SwiGLU kernel.
3. **Decode & Elementwise Kernel Upgrades** ([kernels_sycl.cpp](file:///f:/Programming/Battlemage/battlemage-kernels/src/kernels_sycl.cpp)): `PAIRS_PER_WG = 8` (`128` threads) + `#pragma unroll 2` in Q4/Q3 decode GEMVs & fused Q4 gate+up+SwiGLU; vectorized `float4`/`half4` RMSNorm/Add+RMSNorm/Argmax/SwiGLU/Add; `native::exp2 + native::cos/sin` RoPE.
4. **Multi-Threaded CPU Quantization** ([quant.cpp](file:///f:/Programming/Battlemage/battlemage-quant/src/quant.cpp)): Up to 12 host threads for matrices `>= 1M` elements, slashing 8B `Q4_K_M` load time.
5. **Reverted Regressed Swizzle/L2-Chunk Trial**: Restored `M`-outer/`N`-inner order on FP16/INT8 XMX GEMM (`62.7 TFLOPS` / `74.4 TOPS`) and `PREFILL_CHUNK_N = 8192` fallback.

## Environment
- **GPU**: `Intel(R) Arc(TM) B580 Graphics` (`0x8086:0xe20b`, BMG-G21, Xe2-HPG, 160 CUs, 11875 MiB GDDR6, 456 GB/s nominal)
- **Toolchain**: `F:\ProgrammingToolsLocal\` — Intel oneAPI `2026.3.0.487` (`icx.exe`, Release), CMake `4.5.2`, Ninja `1.13.2`, Level Zero SDK `1.37.0`
- **Host RAM**: `15.88 GB` total (`8.16 GB` free)
