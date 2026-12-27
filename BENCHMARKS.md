# BENCHMARKS.md — Intel Arc B580 Head-to-Head Results (v0.2)

Apples-to-apples real-model benchmarks on the **exact same Intel Arc B580 GPU** comparing **Battlemage v0.1 → Battlemage v0.2** against **`llama.cpp` SYCL** (`oneDNN`, `MKL`, `XMX DPAS`, `ESIMD`, `Level Zero`, `SYCL Graph`).

## Environment
- **GPU**: `Intel(R) Arc(TM) B580 Graphics` (`0x8086:0xe20b`, BMG-G21, Xe2-HPG, 160 CUs, 11875 MiB GDDR6, 128 KiB SLM, 456 GB/s nominal bandwidth)
- **Driver / Runtime**: `32.0.101.9261` / Level Zero V2 `1.18.40674+3`
- **Toolchain**: `F:\ProgrammingToolsLocal\` — Intel oneAPI Toolkit `2026.3.0.487` (`icx.exe`, Release), CMake `4.5.2`, Ninja `1.13.2`, Level Zero SDK `1.37.0`
- **Model**: `Llama-3.2-1B-Instruct-Q4_0.gguf` (`773 MB`, `1.24B` params, `16` layers, `embd=2048`, `GQA 32/8`, `rope_theta=500000`, `128K` ctx)
- **Protocol**: Sequential uncontended runs, `pp512` (prompt processing), `tg128` (token generation), `reps=3`

---

## 1. Scoreboard: Battlemage v0.2 vs v0.1 vs `llama.cpp` SYCL

| Metric (`BMG-Q4`, `BS=1`) | Battlemage v0.1 | **Battlemage v0.2** | `llama.cpp` SYCL (`fa=1`) | v0.2 vs v0.1 | v0.2 vs `llama.cpp` |
|---------------------------|----------------:|--------------------:|--------------------------:|-------------:|--------------------:|
| **Decode (`tg128`)** | `53.4 tok/s` | **`397.9 tok/s`** | `329.6 tok/s` | **`7.45×` faster** | **`1.21×` faster (+21%)** |
| **Step latency (`tg128`)** | `18.72 ms` | **`2.51 ms`** | `3.03 ms` | **`7.45×` lower** | **`0.52 ms` faster** |
| **Prefill (`pp512`)** | `4,057 tok/s` | **`9,544 tok/s`** | `13,887 tok/s` | **`2.35×` faster** | `0.69×` (69% of `fa=1`, **96% of `fa=0`**) |
| **Weights VRAM** | `1,164 MiB` | **`663 MiB`** | `730 MiB` | **`43%` smaller** | **`67 MiB` smaller (-9%)** |
| **Batch-8 Decode (`tg128`)** | `267.3 tok/s` | **`633.7 tok/s`** | — | **`2.37×` faster** | — |
| **Batch-8 Prefill (`pp512`)** | `4,675 tok/s` | **`10,943 tok/s`** | — | **`2.34×` faster** | — |

---

## 2. Full Matrix (`Llama-3.2-1B-Instruct-Q4_0.gguf`, `pp512`, `tg128`, `reps=3`)

| Engine / Mode | Batch | Weights VRAM | `pp512` (tok/s) | `tg128` (tok/s agg) | `tg128` (tok/s/seq) | `tg128` (ms/step) |
|---------------|------:|-------------:|----------------:|--------------------:|--------------------:|------------------:|
| **Battlemage v0.2 `BMG-Q4`** | 1 | **`663.16 MiB`** | `9,544.0` | **`397.9`** | **`397.9`** | **`2.51 ms`** |
| **Battlemage v0.2 `BMG-Q4`** | 4 | `663.16 MiB` | `10,767.7` | `548.6` | `137.1` | `7.29 ms` |
| **Battlemage v0.2 `BMG-Q4`** | 8 | `663.16 MiB` | **`10,943.3`** | **`633.7`** | `79.2` | `12.62 ms` |
| Battlemage v0.2 `BMG-Q3` | 1 | **`515.85 MiB`** | `7,288.4` | `254.0` | `254.0` | `3.94 ms` |
| Battlemage v0.2 `FP8` | 1 | `1,180.68 MiB` | `7,740.4` | `225.3` | `225.3` | `4.44 ms` |
| Battlemage v0.2 `FP16` | 1 | `2,357.26 MiB` | `9,679.3` | `149.4` | `149.4` | `6.69 ms` |
| `llama.cpp` SYCL (`fa=0`) | 1 | `729.75 MiB` | `9,952.1` | `282.0` | `282.0` | `3.55 ms` |
| `llama.cpp` SYCL (`fa=1`) | 1 | `729.75 MiB` | **`13,887.0`** | `329.6` | `329.6` | `3.03 ms` |

*Sanity: `BMG-Q4` `BS=1`, `BS=4`, and `BS=8` all emitted identical greedy tokens (`271 36748 198 36748 13 36748 13 320`).*

---

## 3. Microbenchmarks (Direct Arc B580 Hardware Kernels)

| Kernel | Shape | v0.1 | **v0.2** | Accuracy vs CPU Ref |
|--------|-------|-----:|---------:|--------------------:|
| FP16 XMX GEMM (`joint_matrix`) | `1024×1024×1024` | `23.7 TFLOPS` | **`40.83 TFLOPS` (`1.72×`)** | `max_err = 3.6e-7` |
| INT8 XMX DPAS (`joint_matrix`) | `1024×1024×1024` | `40.95 TOPS` | **`41.47 TOPS`** | **`max_diff = 0` (exact)** |
| Decode GEMV `FP16` | `M=1, 4096×4096` | `406.8 GB/s` | `406.6 GB/s` | `max_err = 6.0e-7` |
| Decode GEMV `FP8` | `M=1, 4096×4096` | `356.1 GB/s` | `358.3 GB/s` | `max_err = 4.8e-7` |
| Decode GEMV **`BMG-Q4`** | `M=1, 4096×4096` | `502.1 GB/s` | **`509.5 GB/s` (`4.46×`)** | `max_err = 4.8e-7` |
| Decode GEMV `BMG-Q3` | `M=1, 4096×4096` | `174.0 GB/s` | `174.6 GB/s` | `max_err = 2.7e-7` |

---

## 4. What Drove the v0.2 Leap

1. **FlashDecoding Split-K PagedAttention (`15.7 ms → < 0.2 ms`)**: Diagnosed via `--pp 1` vs `--pp 512` probe (`2.84 ms` → `18.52 ms`). Replaced the 1-subgroup-per-head scalar kernel with a 16-subgroup Split-K workgroup kernel specialized for `D=64/128`, coalesced `half4` loads, page-outer loops (zero integer divisions in inner loop), `native::exp2`, and direct FP16 output.
2. **Kernel Fusion + SYCL `command_graph` Replay**: Fused `wqkv` (3→1), `w_gate_up + SwiGLU → FP16` (4→1 for `BS=1` `BMG-Q4`), `RMSNorm → FP16`, `add + RMSNorm → FP16`, `RoPE + KV write`, packed all per-step metadata into 1 pinned H2D async `memcpy`, moved greedy argmax onto GPU (4 B/seq D2H instead of 513 KB), and captured the entire 16-layer decode graph via `sycl::ext::oneapi::experimental::command_graph`.
3. **Tied Embedding Deduplication (`1,164 → 663 MiB`)**: Added quantized embedding lookup kernels (`Q4`, `Q3`, `FP8`) so tied `token_embd`/`lm_head` weights are stored once on GPU.
4. **High-Intensity Prefill (`4,057 → 9,544 tok/s`)**: Upgraded XMX GEMM to `64×128` workgroup tiles (`2×4` DPAS tiles per subgroup with `grf_size<256>`), coalesced 16-byte `half8` `BMG-Q4` dequant stores, and raised `PREFILL_CHUNK_N` from `512` → `8192`.

---

## 5. Next Innovation Targets (v0.3 — Push Past `llama.cpp` on Prefill Too)

1. **Fused W4A16 / INT8-XMX Prefill (`pp512`: `9,544 → 15,000+ tok/s`)**: Eliminate FP16 staging buffer round-trips during prefill by using hardware INT8 XMX DPAS (`41.47 TOPS`) or register-resident W4A16 dequant.
2. **FlashAttention-2 XMX Prefill (`q` tiling across `M=16/32`)**: Share K/V loads across query rows in prefill.
3. **AOT Compilation (`-DBATTLEMAGE_SYCL_AOT_BMG=ON`)**: Test `ocloc -device bmg` for faster startup and tighter register scheduling.
4. **Coalesced 16-byte SOA `BMG-Q3` GEMV**: Lift `BMG-Q3` from `175 GB/s` → `~500 GB/s` (targeting **`450–500+ tok/s` decode** at `516 MiB` VRAM!).
5. **Single-model `BMG-Q4` `BS=1` push (`398 → 450+ tok/s`)**: `663 MiB / 456 GB/s` theoretical floor is `~1.45 ms` (`689 tok/s` ideal, `~500 tok/s` realistic); ESIMD/raw Level Zero V2 + W4A16 tuning closes the rest of the gap.
