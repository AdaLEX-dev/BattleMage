# BENCHMARKS.md — Intel Arc B580 Head-to-Head Results (M6)

Apples-to-apples real-model benchmarks on the **exact same Intel Arc B580 GPU** comparing **Battlemage (from scratch, oneAPI 2026.3 SYCL / Level Zero V2)** against **`llama.cpp` SYCL** (compiled with `oneDNN`, `MKL`, `XMX DPAS`, `ESIMD`, `Level Zero`, and `SYCL Graph`).

## Environment
- **GPU**: `Intel(R) Arc(TM) B580 Graphics` (`0x8086:0xe20b`, BMG-G21, Xe2-HPG, 160 CUs, 11875 MiB GDDR6, 128 KiB SLM, 456 GB/s nominal bandwidth)
- **Driver / Runtime**: `32.0.101.9261` / Level Zero V2 `1.18.40674+3`
- **Toolchain**: `F:\ProgrammingToolsLocal\` — Intel oneAPI Toolkit `2026.3.0.487` (`icx.exe`, Release), CMake `4.5.2`, Ninja `1.13.2`, Level Zero SDK `1.37.0`
- **Model**: `Llama-3.2-1B-Instruct-Q4_0.gguf` (`773,025,920` bytes, `1.24B` params, `16` layers, `embd=2048`, `GQA 32/8`, `rope_theta=500000`, `128K` ctx, `147` tensors)
- **Protocol**: Sequential uncontended runs, `pp512` (prompt processing), `tg128` (token generation), `reps=3`

---

## 1. Head-to-Head: `Llama-3.2-1B-Instruct-Q4_0.gguf`

| Engine / Mode | Batch | Weights VRAM | `pp512` (tok/s) | `tg128` (tok/s agg) | `tg128` (tok/s/seq) | `tg128` (ms/step) |
|---------------|------:|-------------:|----------------:|--------------------:|--------------------:|------------------:|
| **Battlemage `BMG-Q4`** | 1 | `1164.16 MiB` | `4,057.0` | `53.4` | `53.4` | `18.72 ms` |
| **Battlemage `BMG-Q4`** | 4 | `1164.16 MiB` | `4,418.3` | `166.6` | `41.6` | `24.01 ms` |
| **Battlemage `BMG-Q4`** | 8 | `1164.16 MiB` | `4,674.9` | **`267.3`** | `33.4` | `29.93 ms` |
| Battlemage `FP8 (E4M3FN)` | 1 | `1681.68 MiB` | `4,099.8` | `48.5` | `48.5` | `20.63 ms` |
| Battlemage `FP16` | 1 | `2858.26 MiB` | `3,733.8` | `43.3` | `43.3` | `23.07 ms` |
| Battlemage `BMG-Q3` | 1 | `1016.85 MiB` | `3,934.0` | `49.6` | `49.6` | `20.15 ms` |
| `llama.cpp` SYCL (`fa=0`) | 1 | `729.75 MiB` | `9,952.1 ± 108.7` | `282.0 ± 5.0` | `282.0` | `3.55 ms` |
| **`llama.cpp` SYCL (`fa=1`)** | 1 | `729.75 MiB` | **`13,887.0 ± 227.3`** | **`329.6 ± 0.2`** | **`329.6`** | **`3.03 ms`** |

*Note: Battlemage `BMG-Q4` stores the tied `token_embd.weight` in FP16 (`~500 MiB`) plus a quantized `lm_head` copy (`~144 MiB`); sharing/quantizing the embedding table will drop total VRAM to `~660 MiB`.*

---

## 2. Microbenchmarks (Direct Arc B580 Hardware Kernels)

| Kernel | Shape | Latency | Throughput | Accuracy vs CPU Ref |
|--------|-------|--------:|-----------:|--------------------:|
| FP16 XMX GEMM (`joint_matrix`) | `1024×1024×1024` | `0.090 ms` | **`23.7 TFLOPS`** | `max_err = 2.4e-7 – 7.2e-7` |
| INT8 XMX DPAS (`joint_matrix`) | `1024×1024×1024` | `0.0524 ms` | **`40.95 TOPS`** | **`max_diff = 0` (exact)** |
| Decode GEMV `FP16` | `M=1, 4096×4096` | `0.0825 ms` | `406.8 GB/s` | `max_err = 5.96e-7` |
| Decode GEMV `FP8 (E4M3FN)` | `M=1, 4096×4096` | `0.0472 ms` | `356.1 GB/s` (`1.75×`) | `max_err = 4.77e-7` |
| Decode GEMV **`BMG-Q4`** | `M=1, 4096×4096` | **`0.0188 ms`** | **`502.1 GB/s` (`4.39×`)** | `max_err = 2.98e-7` |
| Decode GEMV `BMG-Q3` | `M=1, 4096×4096` | `0.0422 ms` | `174.0 GB/s` (`1.96×`) | `max_err = 2.68e-7` |

---

## 3. Honest Bottleneck Analysis (Where the 6× Decode & 3.4× Prefill Gap Lives)

Our weight-read math is **already near hardware bandwidth**:
- Comparing Battlemage `FP16` (`2858 MiB`, `23.07 ms`) vs `BMG-Q4` (`1164 MiB`, `18.72 ms`): saving **`~1.65 GiB`** of active weight traffic saved **`4.35 ms`** → effective delta bandwidth **`~400 GB/s`**.
- That means roughly **`~15–16 ms` of the `18.72 ms` `tg128` step** is **NOT** weight matmul bandwidth — it is **fixed per-step overhead**:
  1. **~225 un-graphed Level Zero kernel launches/step** (`16` layers × `~14` kernels + `7` H2D metadata `memcpy`s) without SYCL Graph / Level Zero command-list replay.
  2. **Unfused intermediate FP32↔FP16 casts & elementwise ops** (`3 × kernel_f32_to_f16` per layer = `48` extra launches, separate `kernel_rms_norm_f32`, `kernel_rope_batched_f32`, `kernel_kv_cache_write_f16`, `kernel_add_f32`).
  3. **Single-subgroup `kernel_paged_attention_f32`** (loops `k_pos = 0..q_pos` sequentially on 1 SIMD16 subgroup per head with no FlashDecoding split-K).
  4. **Prefill (`pp512`)**: `BMG-Q4` (`4,057 tok/s`, **29% of `llama.cpp` SYCL's `13,887 tok/s`**) uses chunked FP16 dequant + direct-global `8×16×16` XMX rather than native Xe2 **`M=32, N=64, K=32` XMX DPAS** or fused W4A16 XMX.
  5. **Continuous Batching Proof**: Scaling `BMG-Q4` from `BS=1` → `BS=8` only increased step time from **`18.72 ms → 29.93 ms` (+11.2 ms for 8× tokens = `267.3 tok/s`, `5.0×` aggregate gain)**, confirming decode is heavily launch/overhead bound and has massive headroom.

---

## 4. Highest-ROI Optimization Plan (v0.2 → Target: Match/Beat `llama.cpp` SYCL)

1. **Level Zero Command List / SYCL Graph Capture** for decode steps (eliminates ~225 host submissions/token — biggest immediate win on Windows).
2. **Kernel Fusion**:
   - Fuse `RMSNorm + F32→F16` (`-48` launches + `-1` roundtrip per layer).
   - Fuse `RoPE + KV cache write` into one kernel.
   - Fuse `residual add + next RMSNorm + F32→F16`.
   - Keep activations in `FP16` end-to-end across layers (halves bandwidth of every non-matmul kernel).
3. **Eliminate Duplicate `token_embd` / `lm_head` Copy** (single quantized table with direct row dequant lookup → drops `Llama-3.2-1B` VRAM from `1164 MiB` to **`~660 MiB`**, below `llama.cpp`'s `730 MiB`!).
4. **FlashDecoding / Split-K PagedAttention** + **native `M=32, N=64, K=32` XMX DPAS** + **`-DBATTLEMAGE_SYCL_AOT_BMG=ON`** (AOT compiled for BMG-G21).
5. **16-byte coalesced SOA bit-plane `BMG-Q3`** (lift Q3 GEMV from `174 GB/s` → `~500 GB/s`).

---

## 5. Exact Reproduction Commands

```cmd
call F:\ProgrammingToolsLocal\env.bat

:: Battlemage
F:\Programming\Battlemage\build-sycl\bin\battlemage-bench.exe --model F:\Programming\Battlemage\models\Llama-3.2-1B-Instruct-Q4_0.gguf --quant q4 --pp 512 --tg 128 --batch 1 --reps 3
F:\Programming\Battlemage\build-sycl\bin\battlemage-bench.exe --model F:\Programming\Battlemage\models\Llama-3.2-1B-Instruct-Q4_0.gguf --quant q4 --pp 512 --tg 128 --batch 4 --reps 3
F:\Programming\Battlemage\build-sycl\bin\battlemage-bench.exe --model F:\Programming\Battlemage\models\Llama-3.2-1B-Instruct-Q4_0.gguf --quant q4 --pp 512 --tg 128 --batch 8 --reps 3

:: llama.cpp SYCL
F:\Programming\Battlemage\build-llamacpp-sycl\bin\llama-bench.exe -m F:\Programming\Battlemage\models\Llama-3.2-1B-Instruct-Q4_0.gguf -p 512 -n 128 -ngl 99 -fa 0,1 -r 3
```
