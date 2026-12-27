# ROADMAP.md — Battlemage: Bleeding-Edge Arc B580 Inference Engine (v0.6 → v1.0)

> **Updated Master Roadmap (`v0.9.0 → v1.2.0`, Qwen4-35B-A3B focus):** See [`docs/ROADMAP_V09_V12.md`](docs/ROADMAP_V09_V12.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/MEMORY_MAP.md`](docs/MEMORY_MAP.md), and the live HQ Pages portal [`docs/index.html`](docs/index.html). Development is currently **paused mid-`v0.9.0`** — see the **Next Agent Quick-Start** in [`HANDOFF.MD`](HANDOFF.MD). The historical `v0.5 → v1.0` dense roadmap is preserved below.

## Baseline (v0.5, committed `1dc798f`)

Battlemage already sweeps `llama.cpp` SYCL on every metric across 1B, 3B, and 8B dense models on **Intel Arc B580 (Xe2-HPG, 160 CUs, 18 MiB L2, 456 GB/s GDDR6, SIMD16, XMX)**:

| Model (`Q4`) | Writing (v0.5) | Reading (v0.5) | VRAM (v0.5) |
|---|---:|---:|---:|
| **Llama 3.2 1B** | **436.6 tok/s** (+32%) | **20,434 tok/s** (+47%) | **663 MiB** |
| **Llama 3.2 3B** | **167.5 tok/s** (+21%) | **7,038 tok/s** (+50%) | **1,724 MiB** |
| **Llama 3.1 8B** | **89.4 tok/s** (+14%) | **3,176 tok/s** (+8%) | **4,309 MiB** |

Measured hardware ceilings:
- FP16 XMX GEMM: **66.5 TFLOPS**
- INT8 XMX DPAS: **74.4 TOPS** (`max_diff = 0`)
- Fused zero-staging W4A16 XMX prefill: **50.2 TFLOPS** (`max_err = 0.00`)
- 4-bit decode GEMV: **658 GB/s** effective (L2-boosted); 8B end-to-end hits **88% of 456 GB/s GDDR6 peak**

What is still missing to be a genuinely **bleeding-edge engine**:
1. Real byte-level BPE tokenizer + chat templates (currently a character-level stub)
2. Quantized KV cache (`INT8` / `Q4` + Hadamard rotation) for long context on 12 GB VRAM
3. INT4/INT8 XMX prefill (`W4A8` / `dpas.s4.s8` / `dpas.s8.s8`) and ESIMD 2D-block-load kernels
4. Speculative decoding (lossless batched verification) to break the raw memory-bandwidth ceiling
5. Mixture-of-Experts (MoE) with tiered VRAM/RAM/SSD hot-expert caching for 20B–100B+ frontier models
6. Sliding-window / linear / hybrid attention support (Llama-4, Qwen3.5/4, DeepSeek-style)
7. Prefix/radix KV cache sharing across turns and users
8. AOT `bmg-g21` binary, `.bmg` native format, and multi-client chunked-prefill serving

---

## Pillar 1 — v0.6: Real Engine Foundations (Tokenizer, Chat, Prefix Cache, AOT)

**Goal:** Make Battlemage immediately usable for natural-language chat and remove startup/JIT overhead.

1. **Native GGUF Byte-Level BPE Tokenizer (`battlemage-gguf`, `battlemage-core`)**
   - Extend `GGUFMetaKV` to retain typed arrays (`STRING`, `FLOAT32`, `INT32`, `UINT32`) instead of skipping them in `skip_value`.
   - Load `tokenizer.ggml.tokens`, `scores`/`merges`, `token_type`, `bos_token_id`, `eos_token_id`, `unknown_token_id`, and `tokenizer.chat_template` directly from GGUF.
   - Implement Llama-3 / GPT-2 byte-level UTF-8 pre-tokenization + rank-based BPE merges with special-token recognition (`<|begin_of_text|>`, `<|start_header_id|>`, `<|end_header_id|>`, `<|eot_id|>`).
   - Verify round-trip encode/decode on `models/Llama-3.2-1B-Instruct-Q4_0.gguf`, `3B`, and `8B`.
2. **Interactive Chat + Sampling Engine (`tools/main.cpp`, `battlemage-runtime`)**
   - `--chat` / `--prompt` / `--system`, Llama-3 instruct chat template, streaming token-by-token output.
   - Sampling: temperature, top-k, top-p, min-p, repeat penalty; GPU argmax fast path for greedy.
   - Auto-size KV cache pool from free VRAM and `--ctx`.
3. **AOT Battlemage Build (`-DBATTLEMAGE_SYCL_AOT_BMG=ON`)**
   - Verify `ocloc` `spir64_gen` AOT compilation for `bmg` / `bmg-g21` in `build-sycl-aot/`; measure cold-start and steady-state speedup over JIT.
4. **Radix / Prefix KV Cache Sharing (`battlemage-core`, `battlemage-runtime`)**
   - Reuse existing `KVCache::retain_page()` reference counts with a copy-on-write radix trie over token prefixes.
   - Shared system prompts and multi-turn chat skip prefill for already-cached prefixes (50–90% TTFT cut on repeated prompts).

---

## Pillar 2 — v0.7: Break Compute & Bandwidth Limits (W4A8/INT4 XMX, Quantized KV, Speculative Decode)

**Goal:** Push dense throughput far past the FP16 XMX and GDDR6 bandwidth ceilings.

1. **W4A8 / INT8 / INT4 XMX Prefill Engine**
   - Dynamic per-32-group INT8 activation quantization (`Q8` + FP16 scale) fused into RMSNorm/RoPE outputs.
   - Hardware INT8 XMX (`joint_matrix<int8>` 74.4 TOPS; ESIMD `xmx::dpas<8, 8, int32_t>` / `dpas.u8.s8`) and experimental **INT4×INT8 XMX (`dpas.s4.s8.8.8`)** unpacking `BMG-Q4` nibbles directly into integer registers — zero FP16 conversion, FP32 group rescale.
   - Target: **8B prefill `3,176 → 5,500–7,000+ tok/s`**, 3B `7,038 → 11,000+`, 1B `20,434 → 28,000+`.
2. **ESIMD 2D-Block-Load + Prefetch + `ext_intel_packed` GEMM** (inspired by Strata `xmx_dense_gemm` / `b70_xmx_esimd`)
   - Zero-SLM, zero-barrier ESIMD `load_2d` + `prefetch_2d` (2 steps ahead) + `grf_size<128>` + `xmx::dpas` with L2 panel swizzling; and `ext_intel_packed` VNNI-2 B tiles with `kSbLd=136` bank-conflict-free SLM.
   - Target: FP16 dense **75–85 TFLOPS**, fused W4A16 **65–75 TFLOPS**.
3. **Quantized Paged KV Cache (`KV-Q8` + `KV-Q4` with FWHT-256 rotation)**
   - `KV-Q8`: per-64-dim INT8 K/V + FP16 scale; fused readers inside FlashDecoding Split-K and FlashAttention-2 XMX prefill (2× less KV VRAM, 2× attention bandwidth).
   - `KV-Q4` (optional long-context tier): Q4_0 KV with orthonormal Fast Walsh-Hadamard Transform (`<Hq, Hk> == <q, k>`) to suppress quantization outliers (4× less KV VRAM).
   - Target: 8B 32K context fits in **< 5.5 GB VRAM**; 4K–32K attention decode **1.5–3× faster**.
4. **Lossless Speculative Decoding (Tree / Batch Verification)**
   - Reuse our existing multi-row W4A16 kernel (`m <= 8` reads weights once across all draft tokens) to verify `k = 4` draft tokens in one forward pass with exact rejection sampling.
   - Tier 1: Zero-weights prompt n-gram / self-speculative lookup + batched verify.
   - Tier 2: Compact 1B draft model (for 3B/8B) or MTP/DFlash-style draft head with top-k tree verification.
   - Target (lossless): 1B `437 → 800–1,100 tok/s`, 3B `168 → 300–450 tok/s`, 8B `89 → 160–240 tok/s`.
5. **Sub-4-bit `BMG-Q2` + Outlier-Protected Mixed Precision**
   - 2-bit group-32/64 weights with selective 4-bit outlier rows/channels; shrinks 8B to `~2.6 GB` VRAM and pushes dense decode past `125+ tok/s`.

---

## Pillar 3 — v0.8: Frontier Model Architectures (MoE + Modern Attention)

**Goal:** Run modern frontier architectures — MoE, SWA, linear/hybrid attention — natively on 12 GB B580.

1. **Mixture-of-Experts (MoE) Engine + Tiered Expert Cache**
   - Parse GGUF MoE metadata & tensors: `ffn_gate_inp.weight` router, 3D `ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps`, `expert_count`, `expert_used_count`.
   - GPU top-k softmax router (`kernel_moe_router_topk`) + fused grouped-expert `BMG-Q4` kernels (SIMD16 GEMV for decode, XMX for prefill).
   - **Tiered VRAM LRU Hot-Expert Cache + Host RAM / SSD async streaming** (extending our streaming GGUF reader + pinned async H2D), inspired by Basalt `expert_cache`/`expert_tier` and Strata `bmg_direct_experts`.
   - Target: 30B-A3B MoE Q4 at **40–80+ tok/s** on 12 GB Arc B580.
2. **Sliding-Window Attention (SWA) Ring Pages**
   - Per-layer window sizing (`sliding_window`) with ring-buffer KV pages for local layers + full KV for global layers (Mistral / Llama-4 / Gemma), cutting KV VRAM 4–8×.
3. **Modern Attention & RoPE Extensions**
   - Chunked Gated DeltaNet / linear-attention XMX kernels for hybrid models (Qwen3.5/4).
   - YaRN / long-context RoPE scaling (`rope_scaling`, `original_context_length`, `factor`), per-layer embeddings, and hyper-connection residual mixing hooks.

---

## Pillar 4 — v0.9: Native `.bmg` Format, LoRA, and Serving Runtime

1. **Battlemage-Native `.bmg` Format + `battlemage-convert`**
   - Pre-packed SOA + VNNI-2/2D-block tile layout, fused scale streams, precomputed RoPE tables, and kernel-plan manifest — zero runtime repack and ~2× faster cold load than GGUF.
   - Lightweight LoRA adapters applied in GEMM epilogues without reloading base VRAM weights.
2. **Multi-Client Serving + Chunked Prefill**
   - Fixed-size chunked prefill interleaved with decode steps in `ContinuousBatchScheduler` (predictable TTFT), radix prefix cache, streaming HTTP/OpenAI-compatible API server, and zero-leak admission tests.
3. **Roofline Profiler & Golden Regression Suite**
   - Per-kernel GPU profiler (`battlemage-profile`) reporting achieved vs theoretical TFLOPS/GB/s on B580.
   - Golden conformance tests for every format, quantized KV, leak-free scheduler, lossless speculative match, and MoE routing.

---

## Pillar 5 — v1.0: Hardware-Co-Designed Flagship

- **Direct INT4 XMX (`dpas.s4.s8`)** spike and deployment for both prefill and 4–8 token speculative verify batches (up to ~140 TOPS theoretical on Xe2 XMX).
- **Decode Launch-Gap Minimization**: fuse remaining inter-layer prologues/epilogues and explore persistent/workgroup-specialized mega-kernels for single-batch decode.
- **Heterogeneous CPU+GPU MoE Co-Execution**: overlap dense/attention on Arc B580 with AVX2 CPU MoE expert fallback when VRAM/RAM pressure is high.

---

## Target Scorecard (Arc B580)

| Capability / Metric | v0.5 (now) | v0.7 target | v0.8/v1.0 target |
|---|---:|---:|---:|
| 1B dense decode (`Q4`) | 436.6 tok/s | 800–1,100 tok/s *(spec)* | 1,000+ tok/s |
| 3B dense decode (`Q4`) | 167.5 tok/s | 300–450 tok/s *(spec)* | 450+ tok/s |
| 8B dense decode (`Q4`) | 89.4 tok/s | 160–240 tok/s *(spec)* | 240+ tok/s |
| 1B / 3B / 8B prefill | 20.4k / 7.0k / 3.2k | 28k / 11k / 6.0k *(INT XMX)* | 30k+ / 12k+ / 7k+ |
| 8B 32K context VRAM | ~8.5 GB (FP16 KV) | **< 5.5 GB** *(KV-Q8/Q4)* | < 4.5 GB *(SWA+KV-Q4)* |
| 30B-A3B MoE on 12 GB B580 | Not supported | Supported *(expert cache)* | 40–80+ tok/s |
| Interactive BPE chat | Stub | Native GGUF BPE + streaming | Multi-client HTTP + prefix cache |
| Startup / cold load | JIT + 0.3 s index | AOT `bmg-g21` + `.bmg` mmap | Instant load |
