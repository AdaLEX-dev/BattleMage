# BENCHMARKS.md — Intel Arc B580 Scaling Results (1B → 3B → 8B, v0.4)

Apples-to-apples real-model benchmarks on the **exact same Intel Arc B580 GPU** comparing **Battlemage v0.4** against **`llama.cpp` SYCL** (`oneDNN`, `MKL`, `XMX DPAS`, `ESIMD`, `Level Zero`).

## Plain-English Scoreboard (1 User, 4-bit, Arc B580)

| Model | Writing Speed: **OURS** vs `llama.cpp` | Reading Speed: **OURS** vs `llama.cpp` | VRAM: **OURS** vs `llama.cpp` |
|-------|----------------------------------------|----------------------------------------|-------------------------------|
| **Llama 3.2 1B** (`Q4_0`) | **`398.7`** vs `329.6 tok/s` (**+21%**) | **`14,831`** vs `13,887 tok/s` (**+7%**) | **`663`** vs `730 MiB` (**-9%**) |
| **Llama 3.2 3B** (`Q4_0`) | **`163.0`** vs `138.6 tok/s` (**+18%**) | `4,665` vs `4,705 tok/s` (**99% tied**) | **`1,724`** vs `1,823 MiB` (**-5%**) |
| **Llama 3.1 8B** (`Q4_K_M`) | **`81.7`** vs `78.1 tok/s` (**+5%**) | `2,231` vs `2,952 tok/s` *(76%)* | **`4,309`** vs `4,685 MiB` (**-8%**) |

*Note: On `3B` and `8B`, `llama.cpp` SYCL's `command_graph` hung on `3B tg128`, so `llama-bench` ran with `GGML_SYCL_DISABLE_GRAPH=1 -fa 1 -r 3`. Battlemage ran its default full stack including SYCL `command_graph` replay with zero hangs.*

---

## Full v0.4 Scaling Matrix (`pp512`, `tg128`, `reps=3`)

| Model | Engine / Mode | Users | VRAM | Load Index | Reading (`pp512`) | Writing agg (`tg128`) | ms/token |
|-------|---------------|------:|-----:|-----------:|------------------:|----------------------:|---------:|
| **1B** | **Battlemage v0.4 `BMG-Q4`** | 1 | **`663.16 MiB`** | `0.27 s` | **`14,830.7 tok/s`** | **`398.7 tok/s`** | **`2.51 ms`** |
| **1B** | Battlemage v0.3 `BMG-Q3` | 1 | **`515.85 MiB`** | — | `10,053.8 tok/s` | **`437.2 tok/s`** | **`2.29 ms`** |
| **1B** | `llama.cpp` SYCL (`fa=1`) | 1 | `729.75 MiB` | — | `13,887.0 tok/s` | `329.6 tok/s` | `3.03 ms` |
| **3B** | **Battlemage v0.4 `BMG-Q4`** | 1 | **`1,724.03 MiB`** | `0.27 s` | `4,664.9 tok/s` | **`163.0 tok/s`** | **`6.13 ms`** |
| **3B** | Battlemage v0.4 `BMG-Q4` | 4 | `1,724.03 MiB` | `0.25 s` | **`6,249.6 tok/s`** | **`220.1 tok/s`** | `18.18 ms` |
| **3B** | **Battlemage v0.4 `BMG-Q3`** | 1 | **`1,341.06 MiB`** | `0.29 s` | `3,288.5 tok/s` | **`185.7 tok/s`** | **`5.38 ms`** |
| **3B** | `llama.cpp` SYCL (`fa=1`, no-graph) | 1 | `1,822.72 MiB` | — | **`4,705.3 tok/s`** | `138.6 tok/s` | `7.22 ms` |
| **8B** | **Battlemage v0.4 `BMG-Q4`** | 1 | **`4,308.64 MiB`** | `0.27 s` | `2,230.6 tok/s` | **`81.7 tok/s`** | **`12.24 ms`** |
| **8B** | Battlemage v0.4 `BMG-Q4` | 4 | `4,308.64 MiB` | `0.26 s` | **`2,723.9 tok/s`** | **`99.2 tok/s`** | `40.33 ms` |
| **8B** | **Battlemage v0.4 `BMG-Q3`** | 1 | **`3,351.39 MiB`** | `0.31 s` | `1,485.4 tok/s` | **`95.2 tok/s`** | **`10.51 ms`** |
| **8B** | `llama.cpp` SYCL (`fa=1`, no-graph) | 1 | `4,685.30 MiB` | — | **`2,951.8 tok/s`** | `78.1 tok/s` | `12.80 ms` |

*Sanity: On all three models (`1B`, `3B`, `8B`), `BMG-Q4` `BS=1` and `BS=4` emitted identical greedy tokens.*

---

## Microbenchmarks (Arc B580 Hardware Kernels)

| Kernel | Shape | v0.1 | v0.2 | **v0.3/v0.4 (JIT)** | Accuracy |
|--------|-------|-----:|-----:|--------------------:|---------:|
| FP16 XMX GEMM (`128×128`, `4×4`/SG) | `1024³` | `23.7 TFLOPS` | `40.83 TFLOPS` | **`66.49 TFLOPS` (`2.81×`)** | `max_err = 3.6e-7` |
| INT8 XMX DPAS (`64×128`, `2×4`/SG) | `1024³` | `40.95 TOPS` | `41.47 TOPS` | **`74.85 TOPS` (`1.83×`)** | **`max_diff = 0`** |
| Decode GEMV **`BMG-Q4`** | `M=1, 4096²` | `502.1 GB/s` | `509.5 GB/s` | **`652.3 GB/s` (`0.0145 ms`)** | `max_err = 4.8e-7` |
| Decode GEMV **`BMG-Q3`** | `M=1, 4096²` | `174.0 GB/s` | `174.6 GB/s` | **`478.9 GB/s` (`0.0153 ms`)** | `max_err = 2.7e-7` |

---

## What Changed in v0.4
1. **Streaming Layer-by-Layer GGUF Loader** ([cpu_kernels.cpp](file:///f:/Programming/Battlemage/battlemage-cpu/src/cpu_kernels.cpp), [gguf_reader.cpp](file:///f:/Programming/Battlemage/battlemage-gguf/src/gguf_reader.cpp)): Indexes large GGUF files (`> 32 MiB`) in `0.27 s` and streams 1 matrix at a time straight to GPU VRAM — peak host RAM for 8B dropped from `32 GB` to `< 500 MB`.
2. **Bit-Exact `Q4_0 → BMG-Q4` Transcoder + `Q5_K` Dequant** ([quant.cpp](file:///f:/Programming/Battlemage/battlemage-quant/src/quant.cpp)): Direct nibble repack with zero float dequant/requant loss (`1B` load dropped `8.7 s → 0.27 s`, `32×` faster).
3. **Quantized Untied `token_embd` + `D=128` Parity Verified**: Verified `D=128` FlashAttention-2 XMX + FlashDecoding + SYCL `command_graph` parity at `prefill_err=0.00, decode_err=0.00, graph_match=yes, cpu_match=yes`.

## Environment
- **GPU**: `Intel(R) Arc(TM) B580 Graphics` (`0x8086:0xe20b`, BMG-G21, Xe2-HPG, 160 CUs, 11875 MiB GDDR6, 456 GB/s nominal)
- **Toolchain**: `F:\ProgrammingToolsLocal\` — Intel oneAPI `2026.3.0.487` (`icx.exe`, Release), CMake `4.5.2`, Ninja `1.13.2`, Level Zero SDK `1.37.0`
- **Host RAM**: `15.88 GB` total (`8.16 GB` free)
