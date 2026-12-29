# Battlemage Architecture Seams: Shared Core vs. Model-Specific Modules

> **Purpose:** Define the clean parameterization seams required to run `Qwen4-35B-A3B` and `NemoChonk-Nano-95B-A7B` (and future sibling architectures) on one shared runtime without forks.

---

## 1. Model Architecture Comparison

| Feature | `Qwen4-35B-A3B` (`qwen4exp`) | `NemoChonk-Nano-95B-A7B` |
|---|---|---|
| Layers / Blocks | 40 trunk (30 GDN + 10 QSA) + 1 MTP (`blk.40`) | **40 blocks / 72 sublayers**: 32 GDP + 8 sparse MQA mixers; 28 shortcut-latent MoE + 4 dense MLP sublayers; 8 mixer-only |
| Hidden size (`d_model`) | 2,048 | 3,072 |
| Residual streams (`hc_streams`) | 4 (Hyper-Connections, `hc_lr=256`) | 3 |
| Recurrent mixer | Gated DeltaNet (`GDN`, 1-step recurrence) | 3-step GDP mixer (32 mixers) |
| Attention / Indexer | QSA: 16 Q heads, 2 KV heads, `head_dim=256`, Lightning Indexer (`idx_h=4, kpool=4, top_k=2048`), IMROPE | Sparse MQA: 1 KV head, NoPE, 2,048 keys, ~5 KiB/token KV (8 layers) |
| MoE / FFN layout | 256 routed experts (top-8) + 1 shared expert per layer, `embd=2048 ↔ ffn=512` | 28 shortcut latent MoEs squeezed `3,072 ↔ 768` (512 routed top-10 + 1 shared) + 4 dense MLPs |
| Embeddings / PLE | Token embed + 1 PLE layer (`layers=[1]`, 3-gram, 160M rows) | 262,144 vocab; no PLE |
| MTP / Drafter | Native `blk.40` MTP (31 tensors) | 1-layer sequential MoE MTP (depth 3) + compressed draft head |
| KV cache budget | 10 layers FP32 ~80 MiB @ 4K / ~2.5 GiB @ 128K → quantized `KV-Q8`/`KV-K8V4` ~640 MiB @ 128K | ~5 KiB/tok sparse MQA |

---

## 2. Shared Battlemage Subsystems (Reuse Across Models)

| Subsystem | Location | Role |
|---|---|---|
| SYCL device / queue / scratch allocator | `battlemage-core/` (`device_sycl.cpp`, `sycl_context.h`) | Single queue, `get_sycl_scratch`, memory management, `Buffer` / `PinnedBuf` |
| GGUF reader & multi-shard mmap | `battlemage-gguf/` | Zero-copy `MappedShard`, metadata, tensor lookup, safe thread-local/locked mapping init |
| Quantization formats | `battlemage-quant/` | `BMG-Q4`, `BMG-Q3`, `FP8`, GGUF dequantizers, `transcode_gguf_to_bmg_q4`, AVX2 GEMV |
| W4A8 / XMX GPU kernels | `battlemage-kernels/` | `s4×s8` DPAS GEMM, grouped paired-tile MoE, fused SwiGLU, RoPE, RMSNorm, FlashAttention XMX |
| Tiered expert storage & `.bmgq4` cache | `battlemage-runtime/` (`qwen4_gpu.cpp`) | 5,280-slot `BMG-Q4` VRAM arena, adaptive ≤5 GiB pinned spillover, `BMGE0001`/`BMGR0001` disk cache, background promoter/disk writer |
| Layer-Major prefill scheduler | `battlemage-runtime/` (`qwen4_gpu.cpp`) | Full-prompt residual stream, 512-slice attention/PLE/MoE, `dup=0` non-VRAM bucket merge, `STAGE_SLOTS=64` ping-pong staging |
| Command-graph + ping-pong state | `battlemage-runtime/` + `battlemage-core/` | `SYCL command_graph` replay, dual-bank recurrent state snapshots, lossless rollback-ready state banks |
| Sampling, tokenizer, CLI, JSON bench | `battlemage-core/`, `tools/` | GGUF BPE, ChatML, top-k/temperature, `--bench-json`, DXGI memory reporting |

---

## 3. Model-Specific Seam Interfaces (To Parameterize)

| Seam | Current Qwen4 Hardcode | Target Parameterization |
|---|---|---|
| **Residual stream** | `hc_count` = 4 (`res_hc[N, 4, embd]`), `kernel_hc_*` assumes 4 streams | `struct ResidualSpec { int streams; int low_rank; bool has_hc; }` supporting `3` and `4` streams (and standard residual as `streams=1`). |
| **Recurrent mixer** | `is_recurrent` calls `prefill_chunk_gdn` / `gdn_hc_dev_step` with `ssm_state=128`, `groups=16`, `dt=32` | `enum class MixerKind { GDN_1STEP, GDP_3STEP, NONE }` with shared recurrent state pool API (`ensure_state_pool`, `state_bytes_per_layer`). |
| **Attention + Indexer** | QSA (`n_heads=16`, `n_kv=2`, `hd=256`, IMROPE, Lightning Indexer, top-k) | `struct AttnSpec { n_heads, n_kv, head_dim, use_nope, top_k_keys, indexer_h, kpool, rope_dim }`; sparse MQA with 1 KV head / NoPE / 2,048 keys plugs into `launch_qsa_flash_xmx` (templated `ND`, `HD`) without the indexer pass. |
| **MoE / dense layout** | Fixed `embd ↔ ffn=512`, 256 experts top-8 + shared | `struct MoeSpec { n_expert, n_used, ffn_dim, shexp_dim, latent_dim (0 = direct, 768 = shortcut squeeze), block_count, dense_mlp_count }`; latent shortcut wraps `gate_squeeze [768, d_model]` + `up_squeeze [768, d_model]` + `down_expand [d_model, 768]` per block. |
| **Per-layer embedding (PLE)** | `ple_layers=[1]`, 3-gram hash, 160M rows | Optional `PleSpec` (disabled when `ple_layers.empty()`). |
| **MTP / speculative drafter** | `blk.40` not yet wired | Unified `SpecDecodeSpec { mtp_block, use_suffix_ngram, draft_max }` + low-`M` verifier. |
| **Loopback OpenAI API** | Not yet implemented (CLI only) | Minimal `127.0.0.1` HTTP server (JSON `/v1/chat/completions`, `/v1/completions`, `/v1/models`) dispatching to whichever `ModelBackend` is loaded. |

---

## 4. Target Design Rule

- **Shared engine, data-driven config:** every model-specific branch must live behind `ModelConfig`/capability flags (`ResidualSpec`, `MixerKind`, `AttnSpec`, `MoeSpec`, `PleSpec`), not `if (model->is_qwen4())` hardcoded in kernel launchers.
- **Single-file `.bmg` or GGUF manifest:** model bundles declare their specs so Phase 5/6 servers can hot-swap Qwen4, `BattleTendency`, and `Dory 2.0 4B` cleanly.
- **Loopback-only safety:** all serving binds `127.0.0.1` only; never expose unauthenticated external sockets.
