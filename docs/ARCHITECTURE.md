# Battlemage Architecture Reference

> **Status:** **`v1.1`** (`experimental`, `b04326c` + Phase 6 docs). Builds on `v1.0.5` + Heretic-v3 default with **Phase 1** fused on-the-fly `BM=32 × BN=32` EXL3→XMX prefill + zero-atomic SLM `asum` (`LM4K`), **Phase 2** QSA FP16 `idx_pool` + sparse-list FlashDecode + self-token fix + adaptive prefill scratch hygiene, **Phase 3** EXL3 `W_pack` auto 32-col ESIMD (`M >= 3`) + zero-atomic SLM `asum`, **Phase 4** W4A8 top-64 Zero-D2H LM head + vectorized `half8` GDN batch, and **Phase 5** opt-in wide copy-verify (`K <= 31`, strictly 8-slot GDN ping-pong + stride-checkpoint rollback, zero extra GDN VRAM). Active flagship weights: `Qwen4-35B-A3B-Uncensored-Heretic-v3` (`UD-Q4_K_XL`, `models/qwen4-heretic-v3/`); OG Qwen4 archived at `models/archive/qwen4-og/`. See [`README.md`](../README.md), [`docs/qwen4-roadmap.md`](qwen4-roadmap.md) §17, and [`HANDOFF.MD`](../HANDOFF.MD).

Battlemage is a from-scratch C++20 LLM inference engine targeting **Intel Arc Battlemage (`bmg-g21`, Xe2-HPG)** discrete GPUs via oneAPI Level Zero / SYCL and ESIMD XMX kernels.

---

## 1. Repository & Module Map

| Module | Path | Responsibility |
|---|---|---|
| Core | [`battlemage-core/`](../battlemage-core/) | Device detection (`device_sycl.cpp`, `device.cpp`), device USM `Buffer` & paged `KVCache` (`memory.cpp`), `Tensor`, `Scheduler`, GGUF byte-level BPE tokenizer & sampling (`tokenizer.cpp`), `SYCLContext` & scratch allocator (`sycl_context.h`). |
| GGUF | [`battlemage-gguf/`](../battlemage-gguf/) | Official GGUF v3 reader (`gguf_reader.cpp`), multi-shard auto-discovery (`split.no`/`split.count`, `-0000N-of-0000M`), zero-copy mmap (`MappedShard`), raw byte range reads, metadata arrays. |
| Quant | [`battlemage-quant/`](../battlemage-quant/) | GGUF dequantizers (`Q4_0`, `Q4_1`, `Q8_0`, `Q8_1`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `F16`, `BF16`, `F32`), Battlemage SOA formats (`BMG-Q4`, `BMG-Q3`, `FP8 E4M3FN`), single-pass `transcode_gguf_to_bmg_q4()`, AVX2 `Q8_K` fused `gemv_gguf_quant()` / `dot_gguf_q8k_row()`. |
| CPU | [`battlemage-cpu/`](../battlemage-cpu/) | `Model` loader (`cpu_kernels.cpp`), `Qwen4Config` parser, complete `Qwen4CpuEngine` reference (`qwen4_cpu.cpp`: 4-stream HC, GDN, QSA indexer + top-k, PLE n-gram + dilated conv, MoE top-8 + shared expert, IMROPE). |
| Kernels | [`battlemage-kernels/`](../battlemage-kernels/) | All SYCL/ESIMD/XMX GPU kernels (`src/kernels_sycl.cpp`), CPU reference fallbacks (`src/kernels.cpp`), public declarations ([`include/kernels.h`](../battlemage-kernels/include/kernels.h)). |
| Runtime | [`battlemage-runtime/`](../battlemage-runtime/) | Dense Llama/Qwen/Gemma GPU runtime + prefix CoW cache + `SYCL command_graph` (`runtime.cpp`), `ContinuousBatchScheduler` (`batch_scheduler.cpp`), Qwen4 Arc B580 backend (`src/qwen4_gpu.h`, `src/qwen4_gpu.cpp`). |
| CLI & Bench | [`tools/`](../tools/) | `battlemage.exe` interactive CLI & ChatML streaming ([`main.cpp`](../tools/main.cpp)), `battlemage-bench.exe` benchmark harness (`bench.cpp`), optional loopback SSE API (`api_server.h`), thin in-process C-ABI DLL ([`battlemage_capi.cpp`](../tools/battlemage_capi.cpp) → `battlemage_capi.dll` for in-process harnesses). |
| Tests | [`tests/`](../tests/) | Unit & parity suites: device, memory, tokenizer, sampling, quant, `quant_sycl`, `sycl_kernels`, `gpu_inference`, `paged_kv`, `qwen4` (CPU: 8 tests; SYCL AOT: 10 tests with v0.9.0 WIP). |
| Docs | [`docs/`](../docs/) | Index ([`README.md`](README.md)), master roadmap ([`roadmap.md`](roadmap.md)), Qwen4 checklist ([`qwen4-roadmap.md`](qwen4-roadmap.md)), architecture ([`ARCHITECTURE.md`](ARCHITECTURE.md)), memory map ([`MEMORY_MAP.md`](MEMORY_MAP.md)), model seams ([`architecture-seams.md`](architecture-seams.md)), parked NemoChonk work ([`labs/nemochonk/`](../labs/nemochonk/README.md)), `ROADMAP_V09_V12.md`, and static HQ Pages portal ([`index.html`](index.html)). |

---

## 2. SYCL / ESIMD / XMX Kernel Catalog

All public kernel entry points live in [`battlemage-kernels/include/kernels.h`](../battlemage-kernels/include/kernels.h).

### 2.1 Xe2-HPG XMX GEMM & Linear
| Kernel | Description |
|---|---|
| `kernel_matmul_xmx_f16_f32` | FP16 → FP32 `joint_matrix` GEMM (`8×16×16` DPAS tiles; ESIMD `load_2d`/`prefetch_2d` fast path up to 84.25 TFLOPS standalone). |
| `kernel_linear_xmx_f16_f32` | `Y = XW^T + b` with SIMD16 GEMV for `M=1` and tiled XMX / ESIMD 2D-block-load GEMM for `M>1`. |
| `kernel_matmul_xmx_i8_i32` | Hardware Xe2 INT8 DPAS GEMM (`8×16×32` tiles, up to 74.85 TOPS standalone). |

### 2.2 Quantized Linear & W4A8 (`s4 × s8` XMX)
| Kernel | Description |
|---|---|
| `kernel_linear_q4_f16_f32` | `BMG-Q4` (group-32 SOA INT4) linear: fused SIMD16 GEMV (`M=1`, 658 GB/s effective) and W4A8 / W4A16 XMX (`M>1`). |
| `kernel_quantize_rows_q8_tile_f16` | Dynamic per-32-group INT8 activation quantization into VNNI tile layout `[ceil(M/8)][K/32][64 int32]` + FP32 scales. |
| `kernel_linear_q4_w4a8_f16_f32` | Direct ESIMD `load_2d` `s4 × s8` DPAS GEMM (`XOR 0x88888888` excess-8 → signed `s4`), up to 71.5 TOPS standalone. |
| `kernel_linear_q4_w4a8_gate_up_swiglu_f16` | Concatenated `[gate; up]` W4A8 GEMM with fused SwiGLU epilogue directly to FP16. |
| `kernel_linear_q4_gate_up_swiglu_f16` | Fused `BMG-Q4` Gate+Up+SwiGLU → FP16 (4-in-1 decode kernel for `M=1`, paired-tile XMX for `M>1`). |
| `kernel_linear_q3_f16_f32` | `BMG-Q3` (group-32 SOA INT3, 12B/group + FP16 scale) decode GEMV & dequant-to-XMX prefill. |
| `kernel_linear_fp8_f16_f32` | OCP FP8 E4M3FN + per-row FP32 scale linear. |
| `kernel_dequant_{q4,q3,fp8}_to_f16` | Standalone SOA dequantizers to IEEE FP16. |

### 2.3 Paged Attention & KV-Q8
| Kernel | Description |
|---|---|
| `kernel_rope_qkv_and_kv_write_f16` | Fused strided RoPE (NORM or NeoX + `rope_freqs`) + direct FP16 paged KV pool write. |
| `kernel_paged_attention_f32` / `kernel_paged_attention_f16_out` | Unified causal GQA PagedAttention (FlashDecode split-K for low `M`, Xe2 FlashAttention-2 XMX for prefill `D∈{64,128}`). |
| `kernel_rope_qkv_and_kv_write_q8` | Fused RoPE + symmetric per-64-dim INT8 KV quantization + FP16 group scale write. |
| `kernel_paged_attention_q8_f16_out` | Direct INT8-reading paged attention (FlashDecode split-K + scalar subgroup prefill). |
| `kernel_rope_batched_f32`, `kernel_kv_cache_write_f16` | Standalone batched RoPE and KV cache write helpers. |

### 2.4 Qwen4-35B-A3B (`qwen4exp`) Kernels
| Kernel | Description |
|---|---|
| `kernel_hc_broadcast_f32` | Broadcasts token embedding `[embd]` into 4 Hyper-Connection streams `[hc × embd]` on device. |
| `kernel_hc_xn_f32_f16` | Per-stream RMSNorm producing both FP32 (for final mix) and FP16 (for low-rank down projection). |
| `kernel_hc_down_post_f32` | Divides by `hc`, applies SiLU → FP16 for `lo`, computes `2 * sigmoid(...)` for `inject[hc]`. |
| `kernel_hc_mix_final_f32` / `_f16` | Final weighted mix across `hc` streams (optional FP32 output pointer + FP16 output). |
| `kernel_hc_combine_f32` | In-place residual combine `res_hc[s,i] += block_out[i] * inject[s]`. |
| `kernel_gdn_prep_f32` | Causal depthwise `conv1d` + SiLU + `conv_hist` shift (`reset_hist` at `pos==0`) + beta/gate + L2 Q/K norms. |
| `kernel_hc_wd_post_q4_f16` / `kernel_hc_wu_mix_q4_f16` | Lean 3-kernel HC mix (`HC3=1`, default; `ROWS_PER_SG=2` zero-SLM register reuse for `hc_lr=256`). |
| `kernel_gdn_state_update_f32` / `_f16_state` | Single-pass in-place recurrent delta-rule update (contiguous FP16 state pool default in `v0.9.5`, opt-out `BATTLEMAGE_GDN_FP32_STATE=1`). |
| `kernel_gdn_norm_gate_f16` | Per-head RMSNorm + `sigmoid(z)` gate → FP16 activation for `ssm_out`. |
| `kernel_qsa_prep_norm_f32` / `kernel_qsa_index_topk_mask_f32` | Single-WG fused QSA prep/norm & parallel packed `u64` top-k mask (`cap_tok <= 1024`). |
| `kernel_qsa_attention_step_f32` | Device-resident QSA KV append + masked causal GQA attention + `sigmoid(gate_q)` → optional FP16 output. |
| `kernel_moe_router_topk_desc` | GPU-side MoE router top-8 with single packed `u64` max reduction and sticky host miss flag. |
| `kernel_moe_bmg_q4_f16` / `_dyn_hc` | Descriptor-driven `BMG-Q4` routed expert executor (`_dyn_hc` uses `ROWS_PER_SG=2` Phase 1 & 2, FP16 `act` scratch, fused shared expert + HC combine). |
| `kernel_argmax_f32_single` | 2-stage parallel multi-WG GPU argmax (`min(64, ceil_div(vocab, 256))` WGs; opt-out `BATTLEMAGE_V095_ARGMAX=0`). |
| `kernel_moe_shexp_swiglu_f16` | Shared expert SwiGLU activation → FP16. |
| `kernel_moe_combine_share_f32` / `kernel_moe_combine_f32` | Combines routed MoE output with sigmoid-gated shared expert (null-safe for CPU-only misses). |
| `kernel_add_inplace_f32` | In-place vector add (`moe_out_dev += moe_cpu_dev` for hybrid GPU+CPU miss overlap). |

### 2.6 Stage 2 / v0.9.8 Prefill Batch Kernels
| Kernel | Description |
|---|---|
| `kernel_hc_{broadcast,xn,down_post,mix_final,combine}_batch_*` | Batched 4-stream HC projections & residual combines over `M` chunk tokens via W4A8 XMX. |
| `kernel_gdn_prep_batch_f32` / `kernel_gdn_wy_state_update_f32` | Causal conv1d + SiLU + L2 norms over `M` tokens, and chunked WY Gated DeltaNet state update. `v0.9.8` dispatches FP16-input XMX DPAS kernels (`gdn_wy_gram_xmx_kernel`, `gdn_wy_m0kq_xmx_kernel`, `gdn_wy_out_xmx_kernel`, `gdn_wy_state_xmx_kernel`; FP32 accum, stable FP32 triangular solve, `BATTLEMAGE_GDN_WY_SCALAR=1` falls back to the scalar coalesced-subgroup path). |
| `kernel_qsa_{copy_idx_raw,pool,norm_rope,index_topk_mask,attention}_batch_*` | Batched QSA indexer pooling, IMROPE, top-k mask, and attention. `kernel_qsa_attention_batch_f32` dispatches `launch_qsa_flash_xmx<ND>` (`ND ∈ {1,2,4,8,16}`): direct-global 2D-load XMX FlashAttention over a zero-extra-VRAM FP16 scratch mirror (FP32 online softmax accum, causal + `keep_mask` tile skipping, gated output; `BATTLEMAGE_QSA_XMX=0` falls back to scalar). |
| `kernel_ple_post_batch_f32` | Batched PLE gating, RMSNorm, dilated depthwise causal conv, residual add and history shift. |
| `kernel_moe_router_batch_f32` / `kernel_moe_grouped_{gate_up_swiglu,down,tail_gemv}_*` | Batched MoE top-k router, token-sorted grouped ESIMD W4A8 gate+up+SwiGLU and down kernels (paired-tile `GroupedGateUpKernel`/`GroupedDownKernel` sharing weight loads across 2×8-row tiles per 16-col tile; 16-row padded buckets) for `m_b >= 3`, and 2-launch batched GEMV tail for 1–2 token buckets. |
| `kernel_moe_{gather_pad_f16,down_reduce_f32,accum_batch_f32,shexp_init_out_f32,chunk_combine_hc_f32}` | Group token gather/pad, deterministic per-token weighted reduce (`accum_batch_f32` for Layer-Major batched touches), shared-expert init and HC residual combine. |

### 2.5 Core Utility & Embedding Kernels
`kernel_f32_to_f16`, `kernel_f16_to_f32`, `kernel_rms_norm_f32`, `kernel_rms_norm_to_f16`, `kernel_add_rms_norm_to_f16`, `kernel_swiglu_f32`, `kernel_swiglu_split_to_f16`, `kernel_split_qkv_f32`, `kernel_add_f32`, `kernel_embedding_{f32,f16,q4,q3,fp8}_to_f32`, `kernel_gather_rows_f32`, `kernel_argmax_f32`.

---

## 3. Qwen4-35B-A3B Device-Resident Dataflow

The 4-stream Hyper-Connection residual (`res_hc`) stays resident in GPU VRAM across all 40 decoder layers (30 Gated DeltaNet + 10 Qwen Sparse Attention + Per-Layer Embeddings). Host transfers use RAII `PinnedBuf<T>` (`sycl::malloc_host`) staging owned by `Qwen4GpuBackend::Impl`.

```mermaid
flowchart TD
    EMB["Token Embed (CPU mmap gather) -> begin_token_res_hc"] --> LOOP["40 Layers (res_hc stays on GPU)"]
    LOOP --> PLE{"PLE Layer?"}
    PLE -- Yes --> PSTEP["PLE: 16-row parallel mmap + 1 GPU batch (ple_key/val)"]
    PLE -- No --> ATTN
    PSTEP --> ATTN{"Recurrent?"}
    ATTN -- "GDN (30 layers)" --> GDN["gdn_hc_dev_step (0 host syncs)<br/>HC mix -> QKVZ/BA -> conv1d -> state update -> ssm_out -> HC combine"]
    ATTN -- "QSA (10 layers)" --> QSAP["qsa_hc_proj_dev_step (1 sync)<br/>HC mix -> idx_k/idx_q/Q/K/V"]
    QSAP --> QSAIDX["CPU Indexer / RMSNorm / mRoPE / top-k mask"]
    QSAIDX --> QSAO["qsa_attn_out_combine_dev_step (0 syncs)<br/>KV append -> gated attn -> attn_out -> HC combine"]
    GDN --> MOE
    QSAO --> MOE["moe_hc_dev_step<br/>HC mix -> router (1 sync, overlaps shared expert)"]
    MOE --> ROUTE["Host Top-8 Routing + LocalMaxxer Bias"]
    ROUTE --> T1["Tier 1: VRAM Arena (5,280 slots)<br/>0 extra sync"]
    ROUTE --> T2["Tier 2 (v0.9.0 WIP): Pinned Spillover -> async DMA scratch ring"]
    ROUTE --> T3["Tier 3 (v0.9.0 WIP): .bmgq4 Disk -> Spillover -> async DMA"]
    ROUTE --> T4["Tier 4: CPU AVX2 Q8_K Microbatch + bg transcode"]
    T1 --> COMB["kernel_moe_bmg_q4_f16 -> combine_share -> HC combine"]
    T2 --> COMB
    T3 --> COMB
    T4 --> COMB
    COMB --> LOOP
    LOOP --> LM["output_hc_lm_dev_step (1 sync)<br/>HC mix -> LM Head (248K vocab) -> logits"]
```

```
Token 0..N per step (v0.8.0 verified warm all-resident):
  hc        = 0.00 ms  (fused inside dev-steps)
  attn      = 3.66 - 4.19 ms  (30 GDN: 2.09 - 2.52 ms | 10 QSA: 1.57 - 1.68 ms)
  ffn (MoE) = 4.77 - 5.89 ms  (40 layers × 8 experts + shared expert)
  ple       = 0.17 - 0.83 ms  (16-row parallel mmap + 1 gpu_batch/token)
  lm head   = 0.87 - 0.91 ms
  total     = 10.52 - 11.69 ms/tok  (85.5 - 95.0 tok/s warm peak!)
```

### Expert Resolution Hierarchy (`v0.9.8` in `qwen4_gpu.cpp`)
1. **Tier 1 — VRAM Resident Arena (`raw_arena`)**: 5,280 `BMG-Q4` slots (`132/layer × 40 layers`; `v0.9.8` auto-reserves 256 MiB of budget for Layer-Major workspace). Zero copy, zero extra sync.
2. **Tier 2 — Pinned Host `BMG-Q4` Spillover Pool → VRAM Staging**: Adaptive LRU pool (`sycl::malloc_host`, `v0.9.8`: `min(5120 MB, avail - 3584 MB, 32% total)`, 3,034 slots on this host). Prefill in Layer-Major issues `q.memcpy` directly from the pinned spillover pointer into the VRAM staging buffer (no intermediate CPU copy) behind double-buffered `STAGE_SLOTS=64` (108 MiB) ping-pong staging.
3. **Tier 3 — Indexed Append-Only Disk Cache (`qwen4-experts.bmgq4`)**: Loaded into staging via Win32 64-bit `FILE_FLAG_OVERLAPPED` positional/parallel reads (with sequential fallback), then H2D to VRAM staging.
4. **Tier 4 — Cold Transcode / CPU AVX2 `Q8_K` Fallback**: Brand-new cold experts fall back to CPU/A.VX2 microbatch or parallel 3-part host transcode in prefill, then are queued to a background disk-writer thread (`append_expert_to_disk_async`) and pinned spillover promotion so NVMe write-backs do not block timed prefill waves.

---

## 4. Dense Model Pipeline (Llama / Qwen / Gemma)

Used for standard dense GGUF models (`!model->is_qwen4()`):
- Streaming layer-by-layer GGUF load (`< 500 MB` host RAM, bit-exact `Q4_0 → BMG-Q4` transcoder).
- GPU-resident contiguous paged KV pool (`KV-FP16` or `--kv-q8` symmetric INT8 + FP16 per-64 group scale, `0.52×` VRAM).
- Copy-on-write prefix KV cache reuse via `KVCache::retain_page()` / `free_page()`.
- Multi-token prefill via fused `W4A8 s4×s8` ESIMD DPAS / `W4A16` XMX + FlashAttention-2 XMX (`D∈{64,128}`).
- Decode via `PAIRS_PER_WG=8` `BMG-Q4`/`BMG-Q3` GEMVs, FlashDecode split-K, and `SYCL command_graph` replay.
- `ContinuousBatchScheduler` supports mixed prefill+decode steps with KV-page admission control and zero leaks.

---

## 5. CLI Flags & Environment Variables

### `battlemage.exe` CLI Flags ([`tools/main.cpp`](../tools/main.cpp))
| Flag | Default | Description |
|---|---|---|
| `--model <path>` | `models/example.gguf` | Path to GGUF (for sharded models, shard 1 or 2 auto-discovers the rest). Positional model path also accepted. |
| `--tokenizer <path>` | auto from GGUF | Optional external tokenizer path. |
| `--prompt <text>` | `"Hello, Battlemage!"` | Raw completion prompt. |
| `--prompt-file <path>` | — | Read raw completion prompt from a UTF-8 file. |
| `--bench-json <path>` | — | Write structured JSON benchmark metrics on exit. |
| `--chat <msg>` | off | Format with model chat template (ChatML+thinking on Qwen4, Instruct on Llama-3) and stream. |
| `--system <text>` | `"You are a helpful assistant."` | System prompt for `--chat`. |
| `--tokens <n>` | `64` | Maximum new tokens to generate. |
| `--temp <f>` | `0.0` | Sampling temperature (`0.0` = greedy). |
| `--top-p <f>` | `0.9` | Nucleus sampling threshold. |
| `--ctx <n>` | `4096` | Context length for dense paged KV pool / Qwen4 QSA KV-Q8 arena. |
| `--quant <mode>` | `q4` | Dense weight mode: `fp16 \| fp8 \| q4 \| q3`. |
| `--kv-q8` | off | Enable quantized `KV-Q8` paged KV cache (dense path). |
| `--cpu` | off | Force CPU reference backend. |
| `--info` | off | Print detected compute device info and exit. |
| `--show-tokens` | off | Print tokenized prompt IDs and exit. |
| `--serve` / `--port <n>` | off / `18080` | Optional loopback `127.0.0.1` OpenAI-compatible SSE API (the Hermes bridge loads `battlemage_capi.dll` in-process instead). |

### `battlemage_capi.dll` C-ABI (`tools/battlemage_capi.cpp`)
- Exports: `bm_capi_version`, `bm_is_loaded`, `bm_unload`, `bm_load(path, ctx, quant, kv_q8, err, err_cap)`, `bm_generate_chat`, `bm_generate_messages` (multi-turn JSON history, Qwen4 `Reasoning effort is set to high/off.` + ``/`` prefill + control-token reconstruction for ``, ``, `<tool_call>`, `</tool_call>` + native `"tool"` role), `bm_last_stats_json`.
- Auto-enables `BATTLEMAGE_EXPERT_EXL3=1`, `BATTLEMAGE_EXL3_WPACK=1`, `BATTLEMAGE_DXGI_ARENA=1`, `BATTLEMAGE_QSA_KV_Q8=1`, `BATTLEMAGE_SPEC_MODE=3`, `BATTLEMAGE_EXPERT_USAGE=0` when a Qwen4 GGUF has sibling `qwen4-experts-wpack.bmgexl3` (or `qwen4-experts.bmgexl3`).
- **Adding another model family:** add a chat-template branch in `format_messages_prompt()` instead of editing `tokenizer.cpp`.

### Command-Graph Safety Contract (`qwen4_gpu.cpp`)
- `clear_graphs()` calls `get_sycl_queue().wait()` whenever any captured graph, active recording, or `pending_pre_ple_exec` is live before resetting `graph_slots`, `verify_graphs_`, `df_draft_graphs_`, and `active_mod_graph`.
- Any `Buffer` growth (`grow_hc`, `grow_buf`, `prefill_chunk_begin`, `verify`, QSA KV pool resize) and any `ensure_sycl_scratch_capacity()` growth **must call `clear_graphs()` before reallocating or freeing**; otherwise captured graphs hold dangling USM pointers and trigger `ze_intel_gpu64.dll` `0xc0000005` during multi-turn runs.

### `BATTLEMAGE_*` Environment Variables (Qwen4 Backend)
| Variable | Default | Description |
|---|---|---|
| `BATTLEMAGE_EXPERT_CACHE_MB` | `8960` | VRAM budget in MiB for `BMG-Q4` expert arena (+ scratch ring in v0.9.0 WIP). |
| `BATTLEMAGE_PINNED_EXPERT_MB` | adaptive `<=5120` | Pinned host `BMG-Q4` spillover pool budget in MiB (`v0.9.8`: `min(5120, GlobalMemoryStatusEx avail - 3584, 32% total)`, `0` disables; 3,034 slots on this host). |
| `BATTLEMAGE_RAM_CACHE_MB` | adaptive (capped `1536` w/ spill) | Raw GGUF CPU-fallback slice cache budget in MiB. |
| `BATTLEMAGE_BMG_CACHE` | `1` (enabled) | Set `0` to disable `qwen4-resident.bmgq4` and `qwen4-experts.bmgq4` disk caches. |
| `BATTLEMAGE_EXPERT_CACHE_PATH` | `<model_dir>/qwen4-experts.bmgq4` | Override path for the append-only expert disk cache (`0` disables). |
| `BATTLEMAGE_PREFILL_CHUNK` | `512` (clamp `1..1024`) | Chunk size for chunk-major prefill / Layer-Major threshold when `LAYER_MAJOR` is unset (`tokens >= 512` auto Layer-Major). |
| `BATTLEMAGE_PREFILL_LAYER_MAJOR` | `1` for `N >= 512` | `0` = force chunk-major, `1` = force Layer-Major full-prompt prefill. |
| `BATTLEMAGE_PREFILL_STAGE_SLOTS` | `64` (Layer-Major) / `32` (chunk-major) | Non-VRAM wave staging slots (`4..128`). |
| `BATTLEMAGE_PREFILL_PROFILE` | `0` | `1` = print `[PrefillProfile ...]` stage/breakdown/unique/W0/GDN/QSA/NonVram timings. |
| `BATTLEMAGE_GDN_WY_SCALAR` | `0` | `1` = force scalar coalesced-subgroup WY GDN (bypasses XMX DPAS kernels). |
| `BATTLEMAGE_QSA_XMX` | `1` | `0` = force scalar online-softmax QSA attention (bypasses direct-global XMX FlashAttention). |
| `BATTLEMAGE_EXPERT_USAGE` | `<model_dir>/expert-usage.bin` | Usage persistence file path (`0` disables loading/saving). |
| `BATTLEMAGE_MOE_CBIAS` | `0.2` | LocalMaxxer resident-expert routing bias multiplier (`0` disables). |

#### `v1.1` Performance & Speculative Flags
| Variable | Default | Description |
|---|---|---|
| `BATTLEMAGE_EXL3_PREF_FUSED32` | `1` | Fused on-the-fly `BM=32 × BN=32` EXL3→XMX prefill (`0` = L2-strip fallback). |
| `BATTLEMAGE_EXL3_PREF_L2STRIP` | `1` | Phase 1 v2 L2-strip fallback when `FUSED32=0`. |
| `BATTLEMAGE_EXL3_PREF_BATCH_ROWS` | auto (`2048` if `N<=2048` else `8192`) | Adaptive EXL3 prefill macro-batch row cap. |
| `BATTLEMAGE_PREFILL_LM_MAX_TOKENS` | auto (`4096` if `<=32K` else `2048`) | Layer-Major prefill chunk ceiling (`512..8192`). |
| `BATTLEMAGE_EXL3_STRIP_PROF` | `0` | `1` = print `[Fused32Prof]` per-stage timings. |
| `BATTLEMAGE_QSA_SPARSE_DECODE` | `1` | Split-KV sparse-list FlashDecode (`kernel_qsa_attention_sparse_list_flash_q8`). |
| `BATTLEMAGE_QSA_IDX_FP16` | `1` | FP16 QSA indexer pool (`kernel_qsa_prep_norm_pool_f16` / `pool_batch_pool_f16`). |
| `BATTLEMAGE_QSA_TILE8_UNION` | `0` | Optional 8-query union tile sparse QSA kernel. |
| `BATTLEMAGE_EXL3_WPACK_32COL` | `1` (auto `M>=3`) | `0` = force 16-col, `1` = auto 32-col for `M_z>=3`, `2` = force 32-col. |
| `BATTLEMAGE_EXL3_KSPLIT_GU` / `_D` | auto | Override EXL3 `W_pack` K-split factors for gate+up / down. |
| `BATTLEMAGE_LM_FUSED_TOP64` | `1` | W4A8 XMX top-64 Zero-D2H LM head (`4 KiB` vs `7.78 MiB` D2H). |
| `BATTLEMAGE_HC_FUSED_M1` | `0` | Experimental `M=1` fused HC mix (default `0`; regressed AR in A/B). |
| `BATTLEMAGE_GDN_VEC_BATCH` | `1` | Vectorized `half8` (16B coalesced) GDN batch update for `S==128`. |
| `BATTLEMAGE_SPEC_COPY_WIDE` | `0` (opt-in) | `1` = enable wide copy-verify (`M=9..32`, 8-slot GDN checkpoints, zero extra GDN VRAM). |
| `BATTLEMAGE_SPEC_COPY_MAX_K` | `31` (when wide) | Max wide copy draft length (`1..31`, honors explicit `BATTLEMAGE_SPEC_COPY_K`). |
| `BATTLEMAGE_WIDE_VERIFY_FUSED32` | `1` | Use Phase 1 `fused32` EXL3 MoE across all `M` tokens in wide verify (`0` = chunk-of-8). |
| `BATTLEMAGE_MOE_CPROT` | `5` | Number of top raw-probability experts protected from residency bias. |
| `BATTLEMAGE_QWEN4_TIMING` | `0` | Set `1` for per-token timing breakdown (`hc`, `attn[gdn,qsa]`, `ffn`, `ple`, `lm`, `gpu_batch`). |
| `BATTLEMAGE_VERBOSE_LOAD` | `0` | *(v0.9.0 WIP)* Set `1` to print all 475 individual `[GPU resident]` tensor lines on load. |
