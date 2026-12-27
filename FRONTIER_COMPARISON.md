# Frontier Inference Engine Comparison — Battlemage vs 10 Reference Engines

Grounded comparison of the 10 reference engines cloned under `references/` against **Battlemage** (our dedicated **Intel Arc Battlemage / Xe2-HPG** C++20 inference engine).

> **Scope**: All 10 entries reflect actual files, architectures, and backends inspected in `references/` plus **measured hardware numbers** from our Intel Arc B580 (`0x8086:0xe20b`, 160 CUs, 11875 MiB GDDR6, 128 KiB SLM, driver `32.0.101.9261`, oneAPI Toolkit `2026.3.0.487`).

---

## 1. 10-Engine Comparison Matrix

| # | Engine | Primary Target | GPU Backend(s) | Weight Quantization | KV Cache Design | Batching & Scheduling | MoE / Offload | Key Gap on Intel Arc B580 |
|---|--------|---------------|----------------|--------------------|-----------------|----------------------|---------------|--------------------------|
| 1 | **llama.cpp** | Broad CPU + dGPU | CUDA, Metal, Vulkan, **SYCL** (`oneDNN` + `syclcompat`), ROCm | GGUF `Q4_0`–`Q8_0`, `Q2_K`–`Q6_K`, `IQ1`–`IQ4` (18B–292B AOS blocks) | Contiguous ring/slot KV cache, Flash-Attn optional | Static slot batching (`n_slots`) | CPU/GPU layer split | General-purpose C abstraction; legacy AOS block reads; relies on `oneDNN` + `syclcompat` rather than direct Xe2 XMX kernels |
| 2 | **ggml** | Portable tensor lib | CUDA, Metal, Vulkan, **SYCL** (`ggml-sycl.h`), CPU | Same GGML block formats | Provided by host runtime | None (graph op library) | Backend buffer placement | Lowest-common-denominator graph IR; no Xe2-native SOA quant or paged KV |
| 3 | **Strata** | Consumer desktop MoE | Multi-vendor (NVIDIA, AMD, **Intel Arc**, Apple Silicon) | GGUF `IQ1_M`–`IQ3_S`, `Q4_K_XL`, NVFP4, Strata Compact/Balanced/Ultra packs | Slot cache + prefix spread policy | Single-user desktop serving + speculative drafters (DSpark-3 / DFlash-2 / DMTP-5) | Hot-expert VRAM pool + RAM / SSD overflow | Broad cross-vendor desktop app, not an Arc-B580-exclusive bare-metal kernel stack |
| 4 | **Basalt** | Blackwell / consumer C++ | NVIDIA-focused C++ engine | Native quantized packs | **`KvPool` + `ElasticArray`** (reserve virtual address space, map granules on demand) | **Row-tagged unified batch windows**, dynamic draft shares (`batch_confident_shares`), **bitwise solo-vs-batch conformance** | `expert_cache` + spill policy | NVIDIA-first architecture; no SYCL / Level Zero / XMX backend |
| 5 | **ExLlamaV2** | Consumer NVIDIA | CUDA (`exllamav2_ext`) | EXL2 mixed-bit (2–8 bpw) | Quantized Q-cache (`FP8` / `Q4` KV) | Deprecated basic batched example (single-user focus) | Split GPU | CUDA-only |
| 6 | **ExLlamaV3** | Consumer NVIDIA | CUDA (`exllamav3_ext`) | EXL3 trellis quantization | Quantized KV (`q_cache.cu`) | Single-user / batched translation focus | Expert offload | CUDA-only |
| 7 | **KTransformers** | CPU + NVIDIA MoE | CUDA + AMX/AVX-512 (`kt-kernel`) | GGML / Marlin / INT4–INT8 | `kvc2` GPU+host hierarchical KV cache (`balance_serve`) | Continuous / balanced serving | Extreme CPU+GPU MoE offload | CUDA + Intel CPU AMX, not Arc dGPU |
| 8 | **MLC-LLM** | Cross-platform serving | TVM-compiled CUDA, Metal, Vulkan, ROCm, WebGPU | Groupwise INT3/INT4, FP8 | **Paged KV cache + radix prefix cache** (`prefix_cache.cc`) | **Continuous batching** (`batch_prefill`, `batch_decode`, `batch_draft`) | Sharding | Heavy Python/TVM compiler stack; no dedicated Xe2-HPG Level Zero V2 XMX backend |
| 9 | **TensorRT-LLM** | Datacenter NVIDIA | CUDA + TensorRT / DeepGEMM / cuBLAS | FP8, NVFP4, INT4 AWQ/GPTQ, INT8 SmoothQuant | **Paged KV block manager**, FP8 MLA KV, prefix reuse | Production continuous batching, chunked prefill, inflight batching | Multi-node EP/TP | Strictly NVIDIA datacenter CUDA; massive codebase |
| 10 | **ik_llama.cpp** | SOTA quant CPU/GPU | CUDA + SYCL (`docs/backend/SYCL.md`) | SOTA `IQ*_K` / trellis / bit-packed CPU & GPU quants | Contiguous / Flash-Attn KV | `llama.cpp`-style slot batching | CPU/GPU hybrid | Inherits `llama.cpp`'s generic `ggml` graph & SYCL layer |
| **★** | **Battlemage v0.5** *(ours)* | **Intel Arc Battlemage (Xe2-HPG) ONLY** | **Native oneAPI 2026.3 SYCL / Level Zero V2 + direct `joint_matrix` XMX + fused zero-staging W4A16 XMX prefill + FlashAttn-2 XMX + SYCL `command_graph` + streaming `Q4_0` transcoder** | **BMG-Q4** (`654 GB/s` decode, `50.2 TFLOPS` fused W4A16 prefill), **BMG-Q3** (`481 GB/s`), **FP8**, **FP16**, **INT8 XMX** (`74.4 TOPS`) | **Contiguous GPU USM Paged KV Pool** + **FlashAttn-2 XMX & FlashDecode (`D=64/128`)** | **Unified row-tagged `forward_batch_paged` + fused `wqkv`/`gate+up+SwiGLU` (decode & prefill) + `ContinuousBatchScheduler`** | Planned post-v0.5 | **Beats `llama.cpp` SYCL on EVERY metric across 1B, 3B, AND 8B!** (`1B: 20,434/436.6` vs `13,887/329.6`; `3B: 7,038/167.5` vs `4,705/138.6`; `8B: 3,176/89.4` vs `2,952/78.1`; `Q3` writing `490 / 203 / 104 tok/s`!) — see [BENCHMARKS.md](BENCHMARKS.md) |

---

## 2. Battlemage's Measured Arc B580 Hardware Position (M3 + M4)

Measured directly on **Intel Arc B580 (`0x8086:0xe20b`, Xe2-HPG)** in `build-sycl/` (`Release`, `icx 2026.3.0`):

- **Direct-Global FP16 XMX GEMM (`1024×1024×1024`)**: `0.0323 ms` — **`66.49 TFLOPS`** (`128×128` WG tile, `4×4` DPAS/subgroup, `grf_size<256>`; `max_err = 3.6e-7`, `2.81×` faster than v0.1).
- **Direct-Global INT8 XMX DPAS (`1024×1024×1024`)**: `0.0287 ms` — **`74.85 TOPS`** (**exact `max_diff = 0`** across aligned and unaligned shapes).
- **LLM Decode GEMV (`M=1, K=4096, N=4096`)**:

| Format | Time | Effective Bandwidth | Speedup vs FP16 | Weight Size |
|--------|------|---------------------|-----------------|-------------|
| FP16 | `0.0822–0.0931 ms` | `360–408 GB/s` | `1.00×` | `32.00 MiB` |
| FP8 (E4M3FN) | `0.0466 ms` | `360.6 GB/s` | `1.76–2.00×` | `16.02 MiB` |
| **BMG-Q4** (`ROWS_PER_SG=2` + `xsum`) | **`0.0145 ms`** | **`652.3 GB/s`** | **`5.68–6.44×`** | **`9.00 MiB`** |
| **BMG-Q3** (`ROWS_PER_SG=2` + `xsum`) | **`0.0153 ms`** | **`478.9 GB/s`** | **`5.34–6.08×`** | **`7.00 MiB`** |

*BMG-Q4 exceeds the Arc B580's 456 GB/s nominal GDDR6 bandwidth on hot weights via L2 cache residency.*

---

## 3. Architecture Ideas Adopted Directly Into Battlemage

### Adopted in M5 (This Milestone)
1. **MLC-LLM / TensorRT-LLM → GPU-Resident Paged KV Pool**: Single contiguous GPU USM `Buffer` divided into ref-counted physical pages (`retain_page` / `free_page`), eliminating per-page fragmentation and enabling prefix sharing later.
2. **Basalt → Row-Tagged Unified Batch Windows + Conformance Testing**: One `forward_batch_paged` pass handles solo prefill, solo incremental decode, and mixed prefill+decode continuous batches identically; `battlemage-test-paged-kv` verifies **solo vs batched logits conformance** directly (inspired by Basalt's `batch_check.hpp`).
3. **MLC-LLM / TRT-LLM → Iteration-Level Continuous Batching**: `ContinuousBatchScheduler` admits pending requests dynamically only when enough physical KV pages are free, mixes prefill + decode in a single GPU step, and immediately reclaims KV pages upon EOS or `max_tokens`.

### Planned for M6 & Beyond
1. **M6 — Head-to-Head vs `llama.cpp` SYCL**: Benchmark real quantized GGUF models (e.g., Llama / Qwen) on the exact same Arc B580 (`prefill tok/s`, `decode tok/s`, VRAM footprint, TTFT).
2. **BMG-Q3 SOA Bit-Planes**: Replace 12-byte unaligned `3 × uint32_t` stride with 16-byte coalesced SOA bit-planes to lift Q3 decode bandwidth toward BMG-Q4 (`~500 GB/s`).
3. **Xe2-HPG Native Large XMX Shapes**: Exploit the B580's reported `M=32, N=64, K=32` and `M=1, N=64, K=32` `matrix_combinations`, plus `-DBATTLEMAGE_SYCL_AOT_BMG=ON` AOT compilation.
4. **ExLlamaV2 / V3 → Quantized KV Cache**: Store paged KV pages in FP8 E4M3 or Q4 to cut long-context VRAM by 2–4× on 12 GB Arc B580.
5. **Strata / KTransformers → Hot-Expert MoE Pool**: Enable 30B–95B MoE models on 12 GB Arc B580 via VRAM hot-expert caching + host RAM overflow.
6. **Basalt → Speculative Verify Windows**: Leverage row-tagged `forward_batch_paged` segments (multiple draft tokens per slot) for speculative decoding.
