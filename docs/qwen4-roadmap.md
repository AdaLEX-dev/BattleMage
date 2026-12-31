# Qwen4-35B-A3B Roadmap & Verified State

> **Hardware:** Intel Arc B580 (12 GB VRAM, `bmg-g21`), 16.65 GiB host RAM (16 GB ceiling), 1 TB Micron 2550 NVMe, Windows 11.
> **Repo:** <https://github.com/AdaLEX-dev/Battlemage> (`experimental`) - project page: `docs/index.html`.
> **Current state:** Phase D (`v1.0.5`) + Stage 1 audit + Track A/B/D committed through `c7c1459` on `experimental`; **Track C (DFlash-2 `sagittarius-a` drafter) implemented as uncommitted WIP** (see Section 7).

---

## 1. Verified Baseline History (Arc B580)

| Version | Scope | Verified Metrics |
|---|---|---|
| `v0.8.0` | Prefill baseline | ~30 tok/s prefill |
| `v0.9.6` | Decode capstone (`3422e20`) | 123.26 tok/s warm plain AR decode median of medians (peak 128.32) |
| `v0.9.7` | Stage 2 chunked prefill (`169f50d`) | Warm 4K (`chunk=512`, 3,798 tok): 8,298 ms (**457.7 tok/s**), 9,472 non-VRAM loads (6,687 dupes, 3.40×); cold 4K (`BMG_CACHE=0`): 30,796 ms (**123.3 tok/s**) |
| `v0.9.8` | Layer-Major XMX prefill (`66e4ffc`) | See matrix below (`dup=0` everywhere) |

---

## 2. `v0.9.8` Verified Results (Arc B580, `build-sycl-aot`, `bmg-g21`)

### 2.1 Warm & Cold Needle Recall Matrix (`dup=0` everywhere)

| Run | Tokens | TTFT (ms) | Prefill (tok/s) | Peak Host RAM | Free VRAM | VRAM / Spill / Disk / CPU-miss | Unique / Total non-VRAM | Recall |
|---|---:|---:|---:|---:|---:|---|---|---|
| Warm 512 (`AMBER-GRIFFIN-5121`) | 607 | 1,446.4 | **419.7** | 5,669 MiB | 527 MiB | 184,743 / 11,084 / 631 / 22 | 2,372 / 2,372 | Exact |
| Warm 2K (`QUARTZ-FALCON-2048`) | 2,238 | 2,296.7 | **974.4** | 6,105 MiB | 296 MiB | 697,053 / 20,730 / 604 / 13 | 2,763 / 2,763 | Exact |
| Warm 4K best (`COBALT-HERON-4827`) | 3,798 | **3,208.9** | **1,183.6** | 6,089 MiB | 146 MiB | 1,188,881 / 28,066 / 647 / 6 | 2,815 / 2,815 | Exact |
| Warm 4K final 16-tok verify | 3,798 | 3,255.1 | **1,166.8** | 6,141 MiB | 236 MiB | 1,191,745 / 27,798 / 597 / 20 | 2,820 / 2,820 | Exact |
| Cold 4K (`BATTLEMAGE_BMG_CACHE=0`) | 3,798 | **17,541.7** | **216.5** | 11,714 MiB | 246 MiB | 1,189,974 / 289 / 0 / 28,297 | 2,799 / 2,799 | Exact (`1.76×` vs v0.9.7) |
| Cold 2K (`BMG_CACHE=0`) | 2,238 | 15,362.5 | **145.7** | 12,531 MiB | 333 MiB | 698,214 / 369 / 0 / 20,777 | 2,771 / 2,771 | Exact |
| Cold 512 (`BMG_CACHE=0`) | 607 | 12,229.9 | **49.6** | 12,468 MiB | 462 MiB | 185,547 / 328 / 0 / 11,565 | 2,382 / 2,382 | Exact |

### 2.2 Decode Regression Check & Sanity

- **Warm 16-tok plain AR decode** (`GRAPH=1 HC3=1 PLE_OVERLAP=1 PINGPONG=1`, 0-miss runs 5–9): `121.46, 124.41, 124.71, 122.74, 125.28` → **124.41 tok/s** median of medians, **129.23 tok/s** peak, 5,811 MiB RAM.
- **Greedy sanity:** `17 * 23 = 391` (2 prompt styles), valid `is_prime` Python, valid JSON object — pass.
- **Tests:** CPU (`-Wall -Wextra -Werror`, 0 warnings) **8/8**; SYCL AOT (`bmg-g21`) **10/10** (incl. Test 8).

### 2.3 Competitive Reference (Dec 2026)

**Local/verified cross-check:** [`docs/breakthrough-audit-200tps.md`](breakthrough-audit-200tps.md).

| Engine / Version | Hardware | Key Dec 2026 Metrics | Status vs Battlemage |
|---|---|---|---|
| **ArcAngel `v1.2.1` / `v1.3.0`** (MIT) | Arc B580, 12 GB, 96K | Q4 (4-bit KV, 86 slots): `81 / 101 / 145` (short / code / edit), prefill `1,056–1,064` (v1.2.1) / `1,348–1,436` (v1.3.0 README depth). Q2 (8-bit KV, 129 slots): `92 / 118 / 164`. Copy drafting + DFlash2 (`0.3 GB` VRAM); pinned RAM `20.4 / 12.8 GiB`; slot lending (`lend_begin`). | Prefill beaten (`1,183.6` vs `1,056–1,064`); Q4 code beaten (`148.3` med vs `101–110`); Q4 edit mean trails (`92.6` vs `145`) due to 16 GB RAM + 12 GB VRAM spill — addressed in Track B (`BMG-Q2` residency). |
| **`SergiioB/xe-serve v0.19.0`** (Apache-2.0) | Arc B580/Pro B50/B70 | `0 B` spill / `0` FP64 across `47` modules (`1,281` kernels, `94` bmg binaries); `#347` `ocloc` cache `15.45 → 0.32 s`; `G2` `0` unguarded graph sync / `G3` `0` warm allocs; `Zero-D2H` top-64 `516 B`; `LM4` PLE `9.54 GiB` (`20.12 dB` SQNR); `EXL3 3.17` B580 VRAM-cap sim (`11.2 GiB`): `94.3` serial / `122.1` MTP-K2; 4K prefill `1,452` (EXL3 4.17) / `2,950` (XeBit4.3); native B580 (`#148/#151`) EXL3 3.65 `83.0` serial / `108–120` MTP-K2/K3. | Adopting Tracks A–D: `0 B` spill/FP64 audit, `Zero-D2H` sampler, `LM4` PLE option, `k8v4` KV, `G2/G3`, DFlash/Glimpse. |
| **`Betelgeuse v0.10.1`** (MIT) | RTX 3060 12 GB + 16 GB DDR4 | Qwen4 `UD-IQ4_XS` ordinary `71.97` (genuine Pi workloads) / `63.3` coding benchmark; `sagittarius-a` DFlash2 MXFP4 (`211 MiB`): coding `195.3` peak (`~190` sustained, batched verifier), adaptive prose `104.7`, Rust thinking `98.9`; `BasinKV` 512K–1M host-backed NVFP4 KV. | Target to beat (`200–250+` sustained code/JSON with `ndiff=0`; Batched verifier in Betelgeuse is non-bitwise-identical). |
| **`tandem.cpp v0.7.3` → `v0.8.0`** (MIT) | RTX 5070 Ti 16 GB + 64 GB / RTX 5090 | Qwen4 `UD-Q4_K_XL` (36 GB) 5070 Ti: `256` conv / `223` prose / `292` code / `373` JSON, 4K prompt `0.82 s`, 16K `2.19 s`; 5090 drafts `447/376/614/701` vs no-draft `304/305/305/305`; 6 GB VRAM cap `116/108/113/124`. `--tandem-plan` dry-run; layer-major 4K+; CPU offload below 10 cores. | Prefill beat; adopting `--plan`, VMM/lend analysis, pinned H2D, RAM-parked MTP. |

Legacy `v0.9.8` ArcAngel baseline (kept for history):
| Metric | ArcAngel (`v0.9.8` baseline table) | Battlemage `v0.9.8` best | Status |
|---|---:|---:|---|
| Prefill tok/s | 1,056.0 | **1,183.6** (best) / 1,166.8 (final) | **Beaten (+12.1% / +10.5%)** |
| Code decode tok/s | 101.0 | **119.0** mean / **148.3** med (`Q4 hyb K=2`); **135.6** mean / **156.0** med (`Q3 hyb K=2`) | **Beaten (+17.8% Q4 / +34.3% Q3 mean)** |
| File-edit decode (Q4 / Q4 KV) | 145 tok/s | **92.6** mean / **112.5** med / **172.4** peak (`Q4 hyb K=4`); **182.2** peak (`Q4 ng K=4`) | Peak beaten; mean limited by 12 GB VRAM spill (`23,937` spill, `249` misses) |
| File-edit decode (Q3 / Q2 KV) | 164 tok/s | **149.7** mean / **187.6** med / **200.5** peak (`Q3 ng K=4`) | **Beaten on median (+14.4%) & peak (+22.3%)** (`0` misses) |

### 2.4 Current 4K Remaining Cost Breakdown (Warm, ~3.21–3.28 s)

| Component | Cost (ms) | Notes |
|---|---:|---|
| `moe_nonvram` | ~730 | 76 waves, `t2=2,246` direct pinned DMA, `t3=746` overlapped disk, `t4=1`, `disp 88`, `h2d_wait 230` |
| Wave-0 VRAM MoE | ~510 | `gather 57, qx 31, gateup 187, qa 12, down 115, tail 2, accum 71` |
| `gdn_wy` | ~425–432 | XMX DPAS (down from 1,777 ms) |
| `qsa` total (attn ~211–227) | ~362–458 | Direct-global XMX FlashAttention (down from 530 ms) |
| `emb` | **~177** | **Regression vs `v0.9.7`'s 30 ms** — fix/revert in Item 1 |
| `ple` | ~99 | `ple_gather ~86–93 ms` |

---

## 3. Remaining Qwen4 Checklist (Execute Sequentially, Single-Change A/B)

### Item 1 — Quick Wins & Safety Audit (Before `v1.0.0`)

- [x] **Fix/revert `emb` dedup regression**: reverted `prefill_full_begin` token dedup to parallel per-token gather (`512`-token slices) and rewrote `kernel_hc_broadcast_batch_f32` from naive 1D `%`/`/` loop to coalesced `float4` 256-thread WG per token. Measured 4K warm: `emb` **173.9–177 ms → 37–43 ms** (profile sub-breakdown: alloc 7.1 ms, gather 6.5 ms, h2d 2.9 ms, broadcast kernel 16.6 ms, total 19.5 ms without wait overhead). `ple` dedup verified: `compute_ple_rows` produces n-gram-hash row IDs; `prefill_chunk_ple` dedups on those hashed `ple_rows_all[]` row indices (not raw token ID), exact recall confirmed.
- [x] **Audit `pre_moe_stage_host[2]` double-buffer wraparound**: confirmed layer-major Layer-Major `process_one_wave` waits on previous `h2d_ev` before overwriting `pre_moe_stage_host[parity]`, reads pending writer/spill data from `pending_parity` only after `q.wait()`, and `append_expert_to_disk_async` copies synchronously into writer queue. Added `MAX_DISK_WRITER_QUEUE = 48` in-flight cap so a cold run cannot queue GiBs of write-backs in host RAM; stopped disk writer before model swap in `init()`.
- [x] **Audit thread safety of `Model::tensor_raw_ptr` and `get_ram_slice`**: added thread-safe lazy mmap init in `GGUFReader` (`mappings_mu_` + `std::atomic<bool> mappings_ready_`), and guarded `ram_cache` LRU with `ram_cache_mu` (including allocate-outside-lock path). Parallel T4 transcode pool + promoter thread safely share mmap + RAM slice cache.
- [x] **`.bmgq4` cache-hash isolation**: `compute_model_fingerprint` now mixes total split-file size (`gguf_total_size()`), `general.{name,quantized_by,file_type,size_label}`, full tensor table (name/type/size/dims for all 912 tensors), plus content samples (256 B at start/mid/end of key embedding/head/expert/MTP tensors). Verified by cache invalidation on rebuild (new fingerprint `0x6e42845fbc1342e3`).
- [x] **Cold RAM margin**: verified cold 4K peak 11,714 MiB (`BMG_CACHE=0`), cold 2K 12,531 MiB, cold 512 12,468 MiB — all within 16 GB; warm 4K 5,767–6,149 MiB. No Windows paging cliff observed.

### Item 2 — Phase C (`v1.0.0`): 96K+ Context & DXGI-Queried Tiered Arena

- [x] **Quantized packed QSA KV (`KV-Q8`)**: added `kernel_qsa_attention_batch_q8` + `kernel_qsa_attention_step_q8` (per-64-dim symmetric INT8 codes + FP16 group scales, `10,560 B/tok` vs `20,480 B/tok` FP16 / `40,960 B/tok` FP32), wired into prefill, eager step, graph replay, and `graph_can_capture`. `BATTLEMAGE_QSA_KV_Q8=0` revert toggle. Fixed 4 audited bugs (single FP32-vs-Q8 allocation, `n_kv*ceil(hd/64)` scale stride, FP16 rounded `sc_q` quantizer, and `total_tok<=8192` mirror guard + SLM-tiled zero-prob skip in step/batch attention). Added Test 9 (`hd=32/64/256`, `pos=1500` + `pos_dev`, extreme scales `0/1e-7/50`).
- [x] **Milestone 1 top-k & kernel-warmup fixes**: replaced `q.single_task` top-k cliff at `cap_tok > 1024` with parallel in-SLM bitonic (`n_pool<=1024`) + exact 4-pass 8-bit radix selection (`n_pool>1024`, deterministic lowest-index tie-break) in both step and batch QSA top-k kernels (Test 9 bit-exact at `n_pool=64/949/3000` with ties). Added `BATTLEMAGE_WARMUP_KERNELS=1` (`0` disables) in `Qwen4GpuBackend::init()` to absorb the ~126 ms Level Zero cold-module shift (`emb` `36.96→21.28 ms`, `hc(gdn)` `284.51→158.11 ms`).
- [x] **DXGI-queried headroom + optional tiered `BMG-Q3` arena:** replaced fixed 5,280 `BMG-Q4` slots with DXGI `QueryVideoMemoryInfo`-sized arena (`BATTLEMAGE_DXGI_ARENA=1`, `os_margin=768 MiB`, `ws=512 MiB` LM / `192 MiB` chunk, `gdn=96 MiB`, `1.25×` exact KV-Q8 est), fixed `5 MiB` circular `idx_raw` ring (1,024 rows), and 4K macro-window Layer-Major (`2398809`). Verified 104,383-token needle (`b96k.txt`) with exact `OBSIDIAN-LYNX-9642.`, **`568.7 MiB` free VRAM**, **`6,487.3 MiB` peak RAM** (zero paging cliff). Added optional MSE-optimized `BMG-Q3` tier (`BATTLEMAGE_EXPERT_Q3=0/1/2`, `BATTLEMAGE_EXPERT_Q4_HOT_FRAC`, separate `qwen4-experts.bmgq3` `BMG30001` cache, bit-30 slot encoding, on-GPU bit-exact Q3→Q4 prefill unpack, Test 10). Default kept at `0` pending extended reasoning/104K check in Final Verification Matrix.
- [x] **Evaluate scheduling wins** (ArcAngel / `tandem.cpp`-inspired): added reversible `BATTLEMAGE_PREFILL_WAVE_ORDER` (`0/1/2`), `BATTLEMAGE_PREFILL_ASYNC_H2D` (`0/1`, double-buffered `pre_moe_stage_dev_b` + shared-context in-order `sycl::queue`), and `BATTLEMAGE_PREFILL_CPU_TAIL` (`0/1`, tiny-bucket `<=2` CPU fallback). Swept `STAGE_SLOTS` `16/32/64/96`; results appended in Section 5 below. All 3 new flags kept at `0` default (`ASYNC_H2D=1` gives repeatable `-2.8%` opt-in at `+108 MiB` VRAM; `CPU_TAIL=1` stalls B580 by `+1.19 s`).

### Item 3 — Phase D (`v1.0.5`): Native `blk.40` MTP Speculative Decode

- [x] Verify the loaded GGUF contains Qwen's updated Dec 7, 2026 `blk.40` MTP tensors (31 tensors; commit `e45bb952` / Unsloth rev `400b9113`). — Verified shard 1 SHA-256 `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433` (Dec 7, 2026 `1207`, 30 `blk.40.*` GGUF tensors; `down+inject` & `q+gate` merged).
- [x] Reuse `v0.9.6` ping-pong GDN state rollback and dual-bank snapshots for zero-copy rejection rollback. — Added multi-snapshot out-of-place `verify_gdn_state_/hist_` + `verify_ple_hist_` respecting `im.state_bank`, exact `mtp_kv_len_` tracking, and zero-copy QSA/KV-Q8 rollback.
- [x] Load `blk.40` MTP + zero-VRAM suffix n-gram drafter, add low-`M` (`2..8`) W4A8 XMX verify kernel, implement lossless exact rejection sampling. — Added `qwen4-mtp-experts.bmgq4` (`BMGM0001`, 256 Q4 slots, 432 MiB VRAM, 235 ms load), `qwen4-mtp-res.bmgq4` (`BMGR0001`), `suffix_ngram_draft` (`min_match=3, max_n=8`), `launch_linear_q4_low_m_f16_f32<2..5>` (bit-exact `max_abs_err=0`), `kernel_moe_verify_batch_hc_f16` (`MAX_M=4/5/8`), `verify_graphs_[6][2][2]`, `launch_qsa_flash_decode_q8` (Split-KV FlashDecoding Q8, `BATTLEMAGE_QSA_FLASH_DECODE=1`), and greedy/sampled Leviathan-Chen rejection sampling.
- [x] Sweep draft length `1..4` (test `1–2` first; deeper drafts can regress on split-VRAM setups by waking cold experts). Target beating ArcAngel's 145 tok/s Q4 and 164 tok/s Q2 file-edit figures. — Full Q4/Q3 sweep across prose, code/JSON, and file-edit logged in Section 6 below.
- [x] Confirm clean behavior when `blk.40` stays stock on an abliterated Qwen4 checkpoint. — Verified `BATTLEMAGE_MTP_PERTURB_TEST=1` triggers 16-round `<15%` rolling acceptance guard (`paused=32`, coherent output) and Test 12 asserts exact greedy parity.

### Item 4 — Architecture Seam Cleanup (for Phase 5 `NemoChonk`)

- [x] **Minimal loopback OpenAI-compatible API (`127.0.0.1`) + architecture seams** (commit `c7c1459`): `tools/api_server.h` (`/v1/chat/completions` SSE, `Zero-D2H` JSON grammar bitmask, `ToolLoopGuard`, `--thinking-budget-message`, 15 s SSE keep-alive), `include/battlemage/architecture_seams.h`, Q2 chunk-prefill + full disk-cache fill.
- [ ] Complete behavioral parameterization of residual streams (`hc_streams`: 4 vs 3), recurrent mixer (GDN 1-step vs GDP 3-step), attention/indexer (QSA vs sparse MQA), MoE/dense layout (standard vs 768-dim latent shortcut), MTP head in engine loops (header + query seam landed).
- [ ] Reference: [`docs/architecture-seams.md`](architecture-seams.md).

### Item 4b — Track C: DFlash-2 (`sagittarius-a.gguf`, 395M) Speculative Drafter (WIP, uncommitted)

- [x] **Wired & compiling in `build` + `build-sycl-aot` (`BATTLEMAGE_SPEC_MODE=4`):** GGUF `MXFP4` (type 39) reader/quant support; `battlemage-kernels` DFlash-2 kernels (`dflash_gconv`, `dflash_qkv_norm_rope`, `dflash_ctx_kv_store`, `dflash_attn`, `dflash_top16`, `hc_stream_mean*`); `qwen4_gpu.cpp` 5-layer drafter loader/executor (scanning 5×2048×2048 `fc` taps, 2-tap grouped convs, GQA 16/2-head attention with 2048-token context rings, `lm_head` top-16 + 256-rank selector codebook walk); tap capture for prefill (Layer-Major & chunk-major), eager decode, and verify batch; `runtime.cpp` spec loop + `dflash_rounds`/`dflash_accepted` JSON stats.
- [x] **Two real bugs fixed during bring-up:**
  1. Tap source corrected from raw HC stream mean (`hc_stream_mean(res)`) to attention **HC-mixed input** (`hc_mixed` / `pre_hc_mixed_f32`), matching `xe-serve`/`Betelgeuse` (`embeddings_layer_inp_attn=true`).
  2. Target-layer mapping corrected to `target_layer L → layer L+1` (`[21,25,29,33,37]`) matching `xe-serve` `enable_dflash_taps` and Betelgeuse `qwen.py` (`[i + 1 for i in target_layer_ids]`).
- [ ] **Still open (blocking Track C):**
  - Greedy output has not yet achieved exact `ndiff=0` parity vs AR across long prompts (K=1..7 produce coherent completions on short prompts, but diverge from AR after ~40–80 tokens; verify-batch path and/or top-16 selector exactness suspected — `kernel_dflash_top16_f32` currently keeps only top-2 per thread before WG merge).
  - Acceptance rate currently too low for speedup (~15% before fixes on `The capital of France is`; ~37% on fib after tap-HC fix; slow 55 tok/s at K=7 because non-graph verify takes ~55–60 ms/round). Needs: verify-graph path re-enabled with DFlash, faster draft block, and exact selector/top-16.
  - Performance-not-yet-committed: keep all Track C files uncommitted/WIP until `ndiff=0` parity and net speedup are demonstrated.

### Item 5 — Final Qwen4 Verification Matrix

- [ ] CPU (`8/8`, `-Wall -Wextra -Werror`, 0 warnings) + SYCL AOT (`10/10` incl. Test 8).
- [ ] Warm & cold 512 / 2K / 4K needle recall (`dup=0`, exact recall).
- [ ] Non-repetitive real source-code dump prompt (confirm prefill wins hold outside repetitive needle text).
- [ ] 96K+ long-context stability + VRAM/RAM headroom check (no Windows GPU paging cliff).
- [ ] Greedy sanity trio (`17*23`, `is_prime`, strict JSON tool call).
- [ ] Final plain AR decode + MTP decode tok/s (structured code/JSON + varied prose).
- [ ] Log all measured numbers into this file.

---

## 4. Milestone 1 Verified Results (Step 1/2 Closeout, KV-Q8 Fixes, Parallel Top-K, Warmup)

| Run | Env / Notes | Prompt Tok | TTFT (ms) | Prefill (tok/s) | Post-4K Decode (tok/s) | Peak RAM | Free VRAM | Recall / Output |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Pre-fix 4K (`phaseC_kvq8_final_4k`) | `KV_Q8=1`, `single_task` top-k, `prof=1` | 3,798 | 3,318.9 | 1,144.3 | 3.6 mean / 4.19 med (`238 ms/tok`) | 5,767 MiB | 260 MiB | Exact `COBALT-HERON-4827` |
| Parallel top-k 4K (`s1_4k_prof1`) | `KV_Q8=1`, `WARMUP=0`, `prof=1` | 3,798 | 3,241.2 | 1,171.8 | 37.25 mean / 43.31 med (46.69 peak) | 6,142 MiB | 240 MiB | Exact `COBALT-HERON-4827` |
| Parallel top-k 4K (`s1_4k_prof0_b`) | `KV_Q8=1`, `WARMUP=0`, `prof=0` | 3,798 | 2,899.3 | **1,310.0** | 35.02 mean / 43.20 med (46.88 peak) | 6,084 MiB | 240 MiB | Exact `COBALT-HERON-4827` |
| Warmup A/B `0` (`s1_warm0_p1` / `p0`) | `KV_Q8=1`, `WARMUP=0` (`hc(gdn)=284.5 ms`) | 3,798 | 3,000.1 / 2,939.4 | 1,265.9 / 1,292.1 | 44.19 / 41.54 med | — | — | Exact `COBALT-HERON-4827` |
| Warmup A/B `1` (`s1_warm1_p1` / `p0`) | `KV_Q8=1`, `WARMUP=1` (`hc(gdn)=158.1 ms`, `emb=21.3 ms`) | 3,798 | **2,914.1 / 2,738.5** | **1,303.3 / 1,386.9** | 42.54 / 43.31 med | — | — | Exact `COBALT-HERON-4827` |

- **16-tok plain AR decode regression (`GRAPH=1 HC3=1 PLE_OVERLAP=1 PINGPONG=1`, `dec_usage.bin`):**
  - Pre-Milestone-1 check: `KV_Q8=1` median **124.14 tok/s** (peak `127.96`, 0-miss runs 2–6); `KV_Q8=0` median **124.22 tok/s** (peak `128.91`, 0-miss runs 2–5).
  - Post-Milestone-1 check (`WARMUP=1`): `KV_Q8=1` median **123.96 tok/s** (peak `128.55`, 0-miss runs 3–6: `122.05, 123.88, 124.03, 124.13`); `KV_Q8=0` median **123.15 tok/s** (peak `128.67`, runs 1–5: `123.15, 123.90, 123.69, 119.57, 118.09`). Identical output: `" is Paris, and the capital of Italy is Rome. Using the same logic,"`.
- **GGUF `blk.40` MTP revision verified:** Shard 1 SHA-256 `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433` — matches updated **Dec 7, 2026 (`1207` / `e45bb952` / Unsloth `252c8a4e`)** MTP weights (30 `blk.40.*` GGUF tensors; `down+inject` and `q+gate` merged).
- **Tests:** CPU (`-Wall -Wextra -Werror`, 0 warnings) **8/8**; SYCL AOT (`bmg-g21`) **10/10** (incl. new Test 9: KV-Q8 `cos=0.99998–0.999994` across `hd=32/64/256`, `pos=1500` + `pos_dev`, extreme scales `0/1e-7/50`, bit-exact bitonic/radix top-k at `n_pool=64/949/3000` with ties).

---

## 5. Phase C (`v1.0.0`) Verified Results (DXGI Arena, 104K Stability, `BMG-Q3` Gate, Scheduling A/B)

### 5.1 DXGI-Sized Arena, Fixed 5 MiB `idx_raw` Ring & 104K Stability (`2398809`)

| Run | Context / Slots | Prompt Tok | TTFT (ms) | Prefill (tok/s) | Post-Prefill Decode | Peak RAM | Free VRAM (DXGI) | Recall |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Warm 4K (`s2b_dxgi_4k`) | `--ctx 4096`, `5,080` Q4 slots | 3,798 | **2,873.7** | **1,321.6** | 29.55 med / 45.97 peak | 6,202.2 MiB | **244.6 MiB** (`10,718.1 / 10,962.7`) | Exact `COBALT-HERON-4827.` |
| 104K needle (`s2b_dxgi_104k`) | `--ctx 106000`, `4,240` Q4 slots (`7,168.5 MiB`) | 104,383 | 228,688.4 | 456.4 | 8.87 mean / 10.31 med | **6,487.3 MiB** | **568.7 MiB** (`10,577.1 / 11,145.8`) | Exact `OBSIDIAN-LYNX-9642.` |

*(Zero Windows GPU paging cliff at 104K. Prior `s2_dxgi_96k` profile showed `qsa=182.4 s` = 74% of 246.9 s because `kernel_qsa_attention_batch_q8` falls back to scalar SLM above `total_tok > 8192`.)*

### 5.2 Optional Tiered `BMG-Q3` Arena Quality Gate & A/B Matrix (`scratch/q3_usage.bin`)

All modes keep non-expert trunk weights (475 tensors, 1,241.9 MiB) in `BMG-Q4`, use MSE-optimized group-32 `BMG-Q3` (`1.3125 MiB`/expert) stored in separate `qwen4-experts.bmgq3` (`BMG30001`), encode VRAM Q3 with slot-table bit 30 (`0x40000000u`), and unpack Q3→Q4 bit-exactly on-GPU in prefill waves (Test 10: `max_abs_err=0.0`, `max_abs_diff=0.0` across gate/up/down).

| Mode (`BATTLEMAGE_EXPERT_Q3`) | VRAM Slots (Q4 + Q3) | Warm 512 | Warm 2K | Warm 4K `p0` / `p1` | 4K Hits (spill / disk / cpu) | Post-4K Decode | Prose Decode | 0-miss 16-tok (peak) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `0` (all Q4, default) | 5,080 (5,080 + 0) | 1,277.1 ms (475.3) | 2,114.1 ms (1,058.6) | 2,872.1 (**1,322.4**) / 2,995.0 | 33,345 / 865 / 38 | 33.7 med | 45.7 med | 122.79 (127.63) |
| `1`, `Q4_HOT_FRAC=0.50` | 5,800 (2,520 + 3,280) | 1,537.5 ms (394.8)* | 1,900.7 ms (1,177.5) | 2,741.2 (**1,385.5**) / 2,805.1 | 18,976 / 115 / 11 | 43.9 med | 74.1 med | 122.91 (127.69) |
| `1`, `Q4_HOT_FRAC=0.25` | 6,160 (1,240 + 4,920) | 993.1 ms (611.2) | 1,815.5 ms (1,232.7) | 2,664.0 (**1,425.7**) / 2,744.8 | 13,791 / 28 / 2 | 46.8 med | 85.0 med | 121.00 (124.29) |
| `2` (all routed Q3) | 6,520 (0 + 6,520) | 1,013.3 ms (599.0) | 1,763.6 ms (1,269.0) | **2,597.8 (1,462.0)** / 2,759.5 | **9,186 / 1 / 1** | **48.2 med** | **94.8 med** | **126.10 (130.54)** |

*(\* First `q3_1_50` `n512` run included cold Q3 disk warm-up; subsequent runs used warm `qwen4-experts.bmgq3`.)*

- **Quality gate across all 4 modes:**
  - Exact needle recall: `AMBER-GRIFFIN-5121` (512), `QUARTZ-FALCON-2048` (2K), `COBALT-HERON-4827` (4K) — **12/12 pass**.
  - `--chat` `17 * 23 = 391` — **4/4 pass**. *(Raw non-chat completion `q_math.txt` answered `529` in Q4 baseline and `411/401/409` in Q3.)*
  - Python `is_prime(n)`, Tokyo JSON (`"city": "Tokyo"`, `"coastal": true`, `13.96`/`37.4`), and 40-tok NVMe latency prose — **4/4 pass**.
- **Default policy:** kept `BATTLEMAGE_EXPERT_Q3=0` conservatively for Phase C pending extended multi-step reasoning and 104K recall validation in the Final Verification Matrix; `EXPERT_Q3=1`/`=2` is a validated opt-in lever.

### 5.3 Step 2.3 Scheduling A/B Matrix (Warm 4K `b4k.txt`, `EXPERT_Q3=0`, `dup=0`, exact `COBALT-HERON-4827`)

| Experiment | Flags | `prof=0` TTFT (ms) | `prof=0` (tok/s) | `prof=1` TTFT (ms) | Free VRAM (`p0`) | Peak RAM | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| Stage slots `16` | `STAGE_SLOTS=16` | 2,930.3 | 1,296.1 | — | 506.1 MiB | 5,989.3 MiB | More waves |
| Stage slots `32` | `STAGE_SLOTS=32` | **2,867.7** | **1,324.4** | — | 461.9 MiB | 5,988.5 MiB | Slightly faster than 64 |
| Stage slots `64` (default) | `STAGE_SLOTS=64` | 2,892.5 | 1,313.1 | — | 411.5 MiB | 6,207.5 MiB | Baseline |
| Stage slots `96` | `STAGE_SLOTS=96` | 2,953.4 | 1,286.0 | — | 327.2 MiB | 6,308.5 MiB | Larger staging penalty |
| Wave order `0` (baseline) | `WAVE_ORDER=0` | 2,872.8 | 1,322.0 | 3,020.6 | 430.0 MiB | 6,208.3 MiB | `nonv=625.5 ms`, `t3=178.5 ms` |
| Wave order `1` (heavy-first T2) | `WAVE_ORDER=1` | **2,857.8** | **1,329.0** | 2,969.7 | 430.0 MiB | 6,197.7 MiB | `nonv=601.9 ms`, `t3=156.2 ms` |
| Wave order `2` (reverse T3) | `WAVE_ORDER=2` | 2,880.5 | 1,318.5 | 2,998.7 | 385.1 MiB | 6,209.9 MiB | `nonv=609.5 ms`, `t3=167.3 ms` |
| Async H2D `1` (`ss=64`) | `ASYNC_H2D=1`, `ss=64` | **2,798.4 / 2,792.1** | **1,357.2 / 1,360.3** | 2,967.9 | 300.9 / 300.0 MiB | 6,209.6 MiB | **-2.8% repeatable win**, `+108 MiB` VRAM, 0 L0 errors |
| Async H2D `1` (`ss=32`) | `ASYNC_H2D=1`, `ss=32` | 2,866.3 / 2,826.5 | 1,325.0 / 1,343.7 | 2,954.7 | 361.6 / 303.3 MiB | 5,981.7 MiB | Same 108 MiB staging VRAM as `ss=64` single-buf |
| Async H2D `1` (`ss=32, wo=1`) | `ASYNC_H2D=1`, `ss=32`, `wo=1` | 2,826.8 | 1,343.6 | — | 426.3 MiB | 5,980.9 MiB | Clean overlap + headroom |
| CPU tail `1` | `CPU_TAIL=1`, `ss=64` | **4,061.6** | **935.1** | 4,120.8 | 369.0 MiB | **7,483.0 MiB** | **Confirmed Arc B580 stall (+1.19 s, +1.27 GiB RAM)** |

- **Default policy:** kept `WAVE_ORDER=0`, `ASYNC_H2D=0`, `CPU_TAIL=0`, `STAGE_SLOTS=64` as conservative defaults (`ASYNC_H2D=1` is a clean opt-in `-2.8%` lever; `CPU_TAIL=1` must stay `0` on Arc B580).
- **Tests:** CPU (`-Wall -Wextra -Werror`, 0 warnings) **8/8**; SYCL AOT (`bmg-g21`) **10/10** (incl. Test 9 KV-Q8/top-k + Test 10 mixed Q4/Q3 `dyn_hc` & bit-exact GPU Q3→Q4 unpack).

---

## 6. Phase D (`v1.0.5`) Verified Results (FlashDecoding QSA Q8, Native `blk.40` MTP, Suffix N-Gram & Hybrid Spec Decode)

### 6.1 Split-KV FlashDecoding QSA Q8 (`BATTLEMAGE_QSA_FLASH_DECODE=1`)

Replaced the 16-WG scalar `step_q8` Phase B and 2-WG `batch_q8` (`M<=8`) paths with a unified graph-safe Split-KV FlashDecoding Q8 kernel (`launch_qsa_flash_decode_q8`: GQA-shared K/V loads in SLM, coalesced `char4` loads, invariant `NSPLIT` when `pos0_dev != nullptr`, Log-Sum-Exp merge + sigmoid gate).

| Check (`q_file_edit_off.txt`, `pos=904`, `EXPERT_Q3=2`, `GRAPH=0`, 24 tok) | `FLASH_DECODE=0` | `FLASH_DECODE=1` | Speedup |
|---|---:|---:|---:|
| `QSA attn` (10 layers summed) | 4.245 ms/tok | **0.846 ms/tok** | **5.0× faster (-3.40 ms/tok)** |
| Eager AR decode throughput | 57.2 tok/s (`402.2 ms`) | **68.1 tok/s** (`337.7 ms`) | **+19.1%** |
| Warm graphed Q3 AR (`q_file_edit_off.txt`, 255 tok) | 75.8 mean / 78.8 med | **113.0 mean / 115.9 med** (`121.9` peak) | **+49.1% mean** |

### 6.2 Warm File-Edit Sweep (`q_file_edit_off.txt`, 255 greedy tok, `edit_fresh_usage.bin`, `FLASH_DECODE=1`)

| Config | Mean (tok/s) | Median (tok/s) | Peak (tok/s) | Rounds / Acc (%) | `ng` / `mtp` Acc | Free VRAM | Peak RAM | `cpu_misses` / `spill_hits` |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `Q4` AR (`SPEC_MODE=0`) | 66.3 | 95.1 | 117.3 | — | — | 788.6 MiB | 6,772 MiB | 209 / 19,262 |
| `Q4` MTP `K=1` | 76.0 | 90.9 | 131.1 | 128 / 127/128 (99.2%) | 0 / 127 | 763.7 MiB | 7,125 MiB | 251 / 22,776 |
| `Q4` MTP `K=2` | 81.3 | 92.5 | 149.1 | 86 / 169/172 (98.3%) | 0 / 169 | 792.6 MiB | 7,146 MiB | 268 / 23,295 |
| `Q4` MTP `K=3` | 72.9 | 96.0 | 155.5 | 64 / 190/192 (99.0%) | 0 / 190 | 721.9 MiB | 7,356 MiB | 498 / 23,920 |
| `Q4` MTP `K=4` | 90.7 | 101.8 | 155.9 | 52 / 203/205 (99.0%) | 0 / 203 | 794.6 MiB | 7,039 MiB | 236 / 23,546 |
| `Q4` n-gram `K=2` | 88.3 | 103.3 | 166.1 | 86 / 155/172 (90.1%) | 155 / 0 | 819.6 MiB | 6,788 MiB | 206 / 20,221 |
| `Q4` n-gram `K=4` | 87.0 | 109.2 | **182.2** | 57 / 184/227 (81.1%) | 184 / 0 | 822.8 MiB | 6,894 MiB | 263 / 20,815 |
| `Q4` hybrid `K=2` | 73.1 | 101.9 | 162.3 | 93 / 162/186 (87.1%) | 136 / 26 | 796.7 MiB | 7,385 MiB | 529 / 24,163 |
| `Q4` hybrid `K=4` | **92.6** | **112.5** | 172.4 | 55 / 200/220 (90.9%) | 184 / 16 | 798.7 MiB | 7,045 MiB | 249 / 23,937 |
| `Q3` AR (`SPEC_MODE=0`) | 113.0 | 115.9 | 121.9 | — | — | 802.7 MiB | 6,103 MiB | 0 / 7,317 |
| `Q3` MTP `K=1` | 117.3 | 132.2 | 145.4 | 128 / 127/128 (99.2%) | 0 / 127 | 759.7 MiB | 6,127 MiB | 10 / 8,946 |
| `Q3` MTP `K=2` | 131.3 | 146.3 | 157.5 | 86 / 169/172 (98.3%) | 0 / 169 | 778.6 MiB | 6,119 MiB | 8 / 8,928 |
| `Q3` MTP `K=3` | 135.7 | 157.1 | 168.8 | 66 / 189/196 (96.4%) | 0 / 189 | 748.5 MiB | 6,129 MiB | 9 / 9,225 |
| `Q3` MTP `K=4` | 128.7 | 156.7 | 166.3 | 53 / 202/211 (95.7%) | 0 / 202 | 764.6 MiB | 6,135 MiB | 14 / 9,862 |
| `Q3` n-gram `K=2` | 142.9 | 167.9 | 177.2 | 88 / 153/175 (87.4%) | 153 / 0 | 804.4 MiB | 6,108 MiB | 0 / 6,639 |
| `Q3` n-gram `K=4` | **149.7** | **187.6** | **200.5** | 56 / 185/221 (83.7%) | 185 / 0 | 790.4 MiB | 6,108 MiB | **0 / 6,789** |
| `Q3` hybrid `K=2` | 131.9 | 159.7 | 177.4 | 91 / 164/181 (90.6%) | 152 / 12 | 781.5 MiB | 6,139 MiB | 12 / 9,178 |
| `Q3` hybrid `K=4` | 139.5 | 175.9 | 196.8 | 55 / 200/217 (92.2%) | 180 / 20 | 767.5 MiB | 6,139 MiB | 13 / 9,678 |

*(Q4 peak exceeds ArcAngel's `145` mark; mean is bandwidth-limited on 12 GB VRAM by `~24K` PCIe spillover reads + `~250` CPU misses. Q3 `ng K=4` hits `0` misses and clears both `145` Q4 and `164` Q2 marks on median `187.6` and peak `200.5`.)*

### 6.3 Warm Prose (`q_prose_off.txt`, 63 tok) & Code/JSON (`q_code_json_off.txt`, 95 tok) Sweep

| Workload | Config | Mean (tok/s) | Median (tok/s) | Peak (tok/s) | Acc (%) | `cpu_misses` / `spill_hits` |
|---|---|---:|---:|---:|---|---|
| Prose | `Q4` AR | 67.6 | 76.5 | 119.1 | — | 68 / 719 |
| Prose | `Q4` MTP `K=1` / `K=2` | 84.1 / 89.9 | 120.1 / 149.6 | 144.4 / 156.3 | 80.0% / 61.8% | 34 / 547, 7 / 398 |
| Prose | `Q4` hybrid `K=2` | **108.7** | **150.2** | **175.1** | 66.0% (`2 ng + 33 mtp`) | 0 / 235 |
| Prose | `Q4` hybrid `K=4` | 43.3 | 55.4 | 166.8 | 25.6% | 69 / 964 |
| Prose | `Q3` AR | 88.9 | 121.4 | 130.2 | — | 50 / 500 |
| Prose | `Q3` MTP `K=1` / `K=2` | 97.6 / 88.0 | 132.4 / 107.4 | 152.0 / 160.9 | 72.2% / 46.2% | 5 / 91, 5 / 71 |
| Prose | `Q3` n-gram `K=4` | **116.1** | 124.3 | 128.2 | 100.0% (1 round) | 1 / 77 |
| Prose | `Q3` hybrid `K=2` / `K=4` | 92.0 / 66.9 | 104.1 / 69.6 | 189.7 / **209.9** | 45.5% / 35.0% | 2 / 105, 12 / 168 |
| Code/JSON | `Q4` AR | 53.0 | 61.5 | 116.7 | — | 239 / 1,520 |
| Code/JSON | `Q4` MTP `K=1` / `K=2` | 92.2 / 113.0 | 122.9 / 138.3 | 143.5 / 158.9 | 91.8% / 93.9% | 24 / 1,440, 13 / 1,411 |
| Code/JSON | `Q4` hybrid `K=2` | **119.0** | **148.3** | 159.4 | 89.7% (`7 ng + 54 mtp`) | 7 / 1,336 |
| Code/JSON | `Q4` hybrid `K=4` | 97.9 | 148.3 | 166.9 | 70.0% | 20 / 1,696 |
| Code/JSON | `Q3` AR | 100.7 | 121.0 | 129.3 | — | 17 / 408 |
| Code/JSON | `Q3` MTP `K=1` / `K=2` | 110.2 / 130.0 | 133.9 / 155.2 | 148.3 / 165.9 | 95.8% / 89.7% | 10 / 389, 5 / 371 |
| Code/JSON | `Q3` hybrid `K=2` | **135.6** | **156.0** | 180.7 | 83.1% (`7 ng + 52 mtp`) | 0 / 240 |
| Code/JSON | `Q3` hybrid `K=4` | 107.5 | 157.0 | **198.7** | 75.5% | 34 / 513 |

### 6.4 Parity, Perturbed-MTP Guard & `SPEC_MODE=0` Regression Checks

- **Verify graph vs eager (`FD=0`, fixed Q3 arena, `q_prose_off.txt`, 63 tok):** `verify_graph=1` and `verify_graph=0` produced **100% character-for-character identical output** (`336` chars, `acc=31/64`, `miss=1`).
- **Real 40-layer Qwen4 exact parity:** confirmed earlier with identical fixed arena (`DXGI_ARENA=0, EXPERT_CACHE_MB=7600, MOE_CBIAS=0`) on `q_prose.txt` (`eq_ar` == `eq_mtp_g` across all 63 tokens). On near-tie greedy tokens, different FP32 reduction orders (`NSPLIT=32` graph vs `4/16` eager, or 1-tok vs M-tok MoE) can flip a single near-tie logit after ~10–37 identical tokens; Test 12 enforces bit-exact greedy parity on tiny Qwen4 across all modes (`SPEC_MODE=1 K=1,2,4`, `2 K=2`, `3 K=2`, `1 K=3 PERTURB_TEST=1`) plus sampled `temp=0.8`.
- **Abliterated-trunk / stock-MTP simulation (`BATTLEMAGE_MTP_PERTURB_TEST=1`, `K=3`):** triggered 16-round `<15%` rolling acceptance guard cleanly (`paused=32`, `acc=5/72` = 6.9% / `6/72` = 8.3%, coherent prose).
- **Warm 4K needle regression (`SPEC_MODE=0, EXPERT_Q3=0, FLASH_DECODE=1`):** `2,913.3 ms` (**`1,303.7 tok/s`**), exact `COBALT-HERON-4827.`, `dup=0` (`2,950/2,950`), `free_vram=631.1 MiB`, `peak_ram=6,636 MiB`, post-4K decode `32.5` mean / `36.1` med / `73.4` peak (`426` misses).
- **5× warm 16-tok plain AR decode (`dec_usage.bin, EXPERT_Q3=0, KV_Q8=1, FLASH_DECODE=1`):** runs 2–6 medians `118.90, 121.58, 126.70, 127.38, 127.46` → **`126.70 tok/s` median of medians**, **`127.88 tok/s` peak** (+2.74 tok/s vs `123.96`).
- **Tests:** CPU (`-Wall -Wextra -Werror`, 0 warnings) **8/8** (`1.82 s`); SYCL AOT (`bmg-g21`) **10/10** (`5.73 s`, incl. Tests 9–12); `BATTLEMAGE_QSA_FLASH_DECODE=0` fallback passed `battlemage-test-qwen4`.
- **Default policy:** kept `BATTLEMAGE_SPEC_MODE=0` (opt-in `1/2/3`), `BATTLEMAGE_SPEC_DRAFT_K=2`, `BATTLEMAGE_VERIFY_GRAPH=1`, `BATTLEMAGE_VERIFY_W4A8=0`, `BATTLEMAGE_QSA_FLASH_DECODE=1`.

---

## 7. Track A / B / D Verified Results & Track C DFlash-2 WIP State (Dec 29, 2026)

### 7.1 Committed (`b785446` → `ff8a38a` → `c7c1459`)

- **Track A hygiene (`ff8a38a`):** replaced `std::getenv` with `_dupenv_s` ring (`bm_getenv_cstr`, 0 C4996 warnings); removed all FP64 from SYCL kernels (`0` `OpCapability Float64` modules in AOT audit); chunked `tQ` loads in `QsaFlashXmxKernel` (`6912 B → 2880 B` spill); `BATTLEMAGE_ZERO_D2H=1` top-64 + bitmask (`516 B` D2H); `BATTLEMAGE_QSA_FD_NSPLIT`; `--plan` / `--dry-run`, `--top-k`, `--repeat-penalty`, `--seed`.
- **Track B residency (`ff8a38a`):** native `BMG-Q2` group-32 format (2.5 bpw, `0.938 MiB`/expert, 5-point MNSE grid), `.bmgq2` (`BMG20001`) disk cache, Q2→Q4 bit-exact GPU unpack (`q4=2*q2+5`, `scale4=0.5*scale2`), Q2 paths in router/MoE dyn_hc/grouped verify kernels; `BATTLEMAGE_EXPERT_Q2`/`BATTLEMAGE_EXPERT_MODEL=q4|q3|q2`. Warm 4K Q2 (`trackB_q2_warm4k_clean.json`): **2,792.6 ms / 1,360.0 tok/s TTFT**, 0 disk hits, 523 MiB free VRAM, 5,997 MiB peak RAM, post-4K decode 98.2 tok/s median; 11 cold experts filled to `.bmgq2` (`0.98 ms` disk write-back).
- **Track D API & seams (`c7c1459`):** loopback `127.0.0.1` OpenAI SSE API (`tools/api_server.h`, `/v1/chat/completions`, JSON grammar bitmask, `ToolLoopGuard`, thinking budget, 15 s keep-alive), `include/battlemage/architecture_seams.h`, Q2 chunk-prefill + full disk-cache fill. `battlemage.exe --api` initialized cleanly on port `18080` (`api_test5.log`).

### 7.2 Track C WIP (uncommitted on top of `c7c1459`)

Files touched (uncommitted): `battlemage-gguf` (MXFP4=39), `battlemage-quant` (`dequantize_gguf_mxfp4`, transcode), `battlemage-cpu` (`cpu_kernels.cpp`, `qwen4_cpu.{h,cpp}` DFlash virtuals), `battlemage-kernels` (6 DFlash kernels + HC stream mean), `battlemage-runtime` (`qwen4_gpu.{h,cpp}`, `runtime.{h,cpp}` mode 4 + stats), `tools/main.cpp` (`spec_dflash_rounds`/`spec_dflash_accepted`).

Progress:
- Drafter loads `sagittarius-a.gguf` (5 layers, H=2048, I=6144, block=8, 5 taps) in ~340 MiB reserved VRAM; builds & runs in SYCL AOT.
- Fixed HC tap source (`hc_mixed` not `hc_stream_mean(res)`) and target-layer mapping (`L+1` → `[21,25,29,33,37]`).
- **Remaining bugs:** greedy `ndiff=0` parity vs AR not yet achieved on 48–80 token traces; low acceptance (`12–15%` initially, `~37%` after HC tap fix on fib, K=7 still slow ~55 tok/s due to non-graphed verify at ~55 ms/round). Next: exact top-16 kernel, verify-graph reuse under DFlash, and codebook/scale parity vs llama.cpp `dequantize_row_mxfp4`.

### 7.3 Track C Remaining Known Issues / Next Steps

1. Investigate divergence: compare `kernel_dflash_top16_f32` (top-2/thread limitation) and verify `dequantize_gguf_mxfp4` scale parity (`kvalues_fp4` doubled with `E8M0_TO_FP32_HALF`).
2. Enable command-graph verify for DFlash (currently `use_command_graph=false` when `spec_mode==4`, causing 15 ms×4 ~55–60 ms verify rounds).
3. Re-measure `T=0` (`ndiff=0`) and `T>0` sustained 256-token medians once parity and acceptance are fixed; only then commit Track C.

---

## 8. Track C (`DFlash-2` / `sagittarius-a.gguf`) Completed Checkpoint (Dec 29, 2026)

*Appended checkpoint on top of `c7c1459` (`experimental`). All baseline rows above are preserved unmodified.*

### 8.1 All 5 Track C Blockers Fixed & Unit-Tested

1. **`target_layers` & tap source verdict:** `sagittarius-a.gguf` stores `dflash.target_layers = [20, 24, 28, 32, 36]` already as 0-based input layer indices; the prior WIP's `+1` shift (`[21, 25, 29, 33, 37]`) was a double-shift. Added `BATTLEMAGE_DFLASH_LAYER_SHIFT` (default `0`), `BATTLEMAGE_DFLASH_TAP` (`mixed|mean`, default `mixed`), and `BATTLEMAGE_DFLASH_W4A8` (default `1`). Wired `df_capture_tap_auto` identically at all 5 capture sites.
2. **MXFP4 (`E8M0_TO_FP32_HALF`) parity + numerical guards:** `dequantize_gguf_mxfp4` switched to exact `llama.cpp` `ggml_e8m0_to_fp32_half` + doubled integer E2M1 LUT (`{0,1,2,3,4,6,8,12,...}`; zero NaNs on `e==255`). Added finite/FP16 clamp guards in `kernel_swiglu_f32_to_f16` and DFlash kernels. IEEE-754 bit parity verified in `test_quant.cpp` (`e in {0,1,2,126,127,128,254,255}`); MXFP4→BMG-Q4 matmul cosine: `0.99844` CPU / `0.99766` SYCL (mixed-exp), `0.99232` CPU / `0.99500` SYCL (same-exp).
3. **Exact per-row top-16:** replaced approximate top-2/thread kernel with 2-stage exact chunked top-16 (`CHUNKS=64`, `WG=128`, exact SLM merge of 1024→16, `-0.0f` normalized, lowest-ID tie-break). Test 13: **`EXACT bit-for-bit match (0.8 ms)`** on `rows=7, vocab=248320`.
4. **Verify-side `M=6..8` + greedy parity:** extended `launch_linear_q4_low_m_f16_f32` to `M=6,7,8` (`max_abs_err=0.0`), verified mixed `Q4+Q3+Q2` MoE `M=8` (`max_abs_err=0.0`) and `QSA FlashDecode Q8 M=8 n_tb=2` (`cos=1.0, max_abs=0.0`). On 96-tok greedy `code_json` (`BMG-Q2`), `K=1,2,4` achieved **exact `ndiff=0`** (`K=4: 84.3 tok/s, AL=3.62` vs `78.9` AR); `fib` matched AR exactly through `pos=120` (67 tok) where a razor-thin FP near-tie includes `248044`/`248046` (note: `248044` `<|endoftext|>` is not yet checked as EOS in `runtime.cpp`).
5. **SYCL command graphs + adaptive width + DXGI/warm-fill fixes:** added `df_draft_graphs_[9]`, expanded `verify_graphs_[9][2][2]` (`M=2..8`), eliminated mid-draft `.wait()` calls, enabled `BATTLEMAGE_DFLASH_ADAPTIVE=0|1` backoff (`runtime.cpp`), tightened `dflash_mb` (`340→240 MiB`), and enabled sequential disk-cache VRAM warm-fill in `warm_fill_from_usage()` when `EXPERT_USAGE=0` for Q4 and Q3 (`mode=2`). Reverted a Phase 1/2 Q2/Q3 packed weight-load hoist A/B that regressed `M=8` verify by `+0.8..+2.3 ms` due to GRF pressure.

### 8.2 `target_layers` × `tap` × `W4A8` A/B (`BMG-Q2`, `EXPERT_USAGE=0`, `K=7`, 80 tok, `T=0`)

| Workload | Config | Accept % | AL | `draft_ms` | `verify_ms` | tok/s |
|---|---|---:|---:|---:|---:|---:|
| `fib` | `shift=1, mean, w4a8=0` | 46.4% | 4.25 | — | — | 72.4 |
| `fib` | `shift=1, mixed, w4a8=0` | 35.4% | 3.43 | — | — | 62.5 |
| `fib` | `shift=0, mean, w4a8=0` | 45.5% | 4.16 | — | — | 73.1 |
| `fib` | `shift=0, mixed, w4a8=0` | 89.5% | 7.18 | — | — | 122.2 |
| `fib` | **`shift=0, mixed, w4a8=1`** | **89.5%** (68/76) | **7.18** | **4.82** | **49.22** | **124.2** |
| `prose` | `shift=1, mixed, w4a8=0` | 6.3% | 1.42 | — | — | 26.5 |
| `prose` | `shift=0, mixed, w4a8=0` | 16.7% | 2.11 | — | — | 38.7 |
| `prose` | **`shift=0, mixed, w4a8=1`** | **21.1%** (46/218) | **2.44** | **4.33** | **47.90** | **45.5** |

`BATTLEMAGE_VERIFY_W4A8=0` vs `1` (`fib K=7`): `0` wins (`122.1 tok/s, AL=7.18` vs `75.1 tok/s, AL=4.16`) — kept `VERIFY_W4A8=0`.

### 8.3 Graphed `K=1..7` & Adaptive Sweep (`BMG-Q2`, `s0_mixed_w1`, 128 tok, `T=0`)

- **`fib` (`AR=97.9 tok/s`):** `K=1: 89.5 (100%, AL=2.00, v=18.08)` | `K=2: 106.0 (97.7%, AL=2.95, v=23.88)` | `K=3: 114.4 (94.9%, AL=3.85, v=28.39)` | `K=4: 119.5 (94.6%, AL=4.79, v=33.09)` | `K=5: 75.4 (49.2%, AL=3.41, v=39.75)` | `K=6: 90.3 (60.0%, AL=4.54, v=44.62)` | **`K=7: 129.2 (93.2%, AL=7.47/8.00, d=4.23, v=50.55)`** | `adp(cap7): 125.1 (90.1%, AL=7.06)`.
- **`prose` (`AR=97.5 tok/s`):** `K=1: 75.1 (60.5%, AL=1.61, v=17.78)` | `K=2: 72.3 (49.0%, AL=1.98, v=22.67)` | `K=3: 61.6 (33.7%, AL=2.00, v=27.95)` | `K=4: 59.3 (32.7%, AL=2.31, v=32.95)` | `K=7: 42.2 (18.7%, AL=2.31, v=48.39)` | `adp(cap7): 51.5 (25.0%, AL=1.83, v=30.12)`.

### 8.4 `M=8` Verify Profile & Spill Scaling (Hoist Reverted)

- **`[vprof M=8]`** (`BMG-Q2, K=7, q_fib_off.txt, eager`):
  `tot=47.33 ms | ple=0.19 gdn_hc=2.17 gdn_p=2.96 gdn_r=5.22 qsa_hc=0.72 qsa_pa=1.90 moe_hc=2.84 moe_rt=0.73 moe_k=28.50 df=0.19 lm=1.90`
  (Range across 6 rounds: `tot=46.16–49.61 ms`, `moe_k=27.46–29.03 ms` = ~60%, `gdn_r=5.10–5.81 ms` = ~11% from 30×8×2=480 serial kernel launches.)
- **`verify_ms` vs Q2 VRAM cache (`probe_verify_ms.py`, `fib K=7`, hoist reverted):**
  `mb=5000 (5320 slots): 80.2 tok/s, v=80.25 ms` | `mb=6500 (6920 slots): 98.7, v=64.27` | `mb=8000 (8520 slots): 122.2, v=48.99` | `mb=8600 (9160 slots): 135.4, v=45.10 ms`. Linear fit: `~0.984 ms` per 1% spill (~10 ms PCIe spill + ~33 ms extrapolated at 0% spill).
- **DXGI + sequential warm-fill (`EXPERT_USAGE=0, q_fib_off.txt, 80 tok`):**
  `Q2`: 8070 MiB (8600 Q2 slots), **126.0 tok/s**, `disk=0, cpu=0, peak_ram=5902.9 MiB`.
  `Q3`: 8046 MiB (6120 Q3 slots + 3034 Q4 spill), **19.9 tok/s** (up from ~4.7), `disk=941, cpu=3451, peak_ram=8639.6 MiB`.
  `Q4`: 8046 MiB (4760 Q4 slots + 3034 Q4 spill), **10.5 tok/s** (up from ~6.5), `disk=2163, cpu=6438, peak_ram=10748.5 MiB`.

### 8.5 TRUE Cold-Shot Sustained Matrix (`EXPERT_USAGE=0`, `DXGI_ARENA=1`, unseen prompts, 319 tok / 79 post-4K)

*Note: `v/s/d/c` from `--bench-json` are full-run counters (prefill + decode); `p10 = 1000/p90_ms`. All `BMG-Q2` runs hit **`disk=0, cpu=0`**.*

| Tier | Workload | Kind | TTFT (ms) | Mean | Med | p10 | Peak | AL | `v/s/d/c` | freeV (MiB) | pkRAM (MiB) | Note |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| Q2 | `prose` | `AR-T0` | 410.5 | 98.7 | 99.5 | 94.6 | 111.6 | — | 113k/13k/0/0 | 1090 | 5861 | — |
| Q2 | `prose` | `DF-T0 (K7 adp1)` | 438.8 | 57.6 | 80.0 | 27.3 | 182.2 | 2.08 | 250k/4k/0/0 | 1062 | 5951 | diff@116 |
| Q2 | `prose` | `DF-T0.6 (n=3 med)` | 420.9 | 43.4 | 42.2 | 38.6 | 118.6 | 1.25 | 259k/4k/0/0 | 1073 | 5981 | one-hot q(dj) |
| Q2 | `code` | `AR-T0` | 440.0 | 98.5 | 99.3 | 93.1 | 111.0 | — | 122k/14k/0/0 | 1012 | 5859 | — |
| Q2 | `code` | `DF-T0 (K7 adp1)` | 470.1 | 90.7 | **151.4** | 39.0 | **166.1** | 3.47 | 181k/6k/0/0 | 1052 | 5946 | diff@108 |
| Q2 | `code` | `DF-T0.6 (n=3 med)` | 457.5 | 49.8 | 66.6 | 29.7 | 130.9 | 1.75 | 253k/6k/0/0 | 1066 | 5971 | one-hot q(dj) |
| Q2 | `json` | `AR-T0` | 467.0 | 97.0 | 98.2 | 92.3 | 110.8 | — | 129k/16k/0/0 | 1055 | 5854 | — |
| Q2 | `json` | `DF-T0 (K7 adp1)` | 491.3 | 82.6 | **127.4** | 45.8 | **155.7** | 3.62 | 204k/8k/0/0 | 1018 | 5962 | diff@171 |
| Q2 | `json` | `DF-T0.6 (n=3 med)` | 488.6 | 65.2 | 94.9 | 29.7 | 135.5 | 3.18 | 231k/8k/0/0 | 1034 | 5988 | one-hot q(dj) |
| Q2 | `math` | `AR-T0` | 458.4 | 97.7 | 98.6 | 93.2 | 112.0 | — | 124k/15k/0/0 | 1074 | 5858 | — |
| Q2 | `math` | `DF-T0 (K7 adp1)` | 456.9 | 55.4 | 46.3 | 41.2 | 164.3 | 1.61 | 235k/7k/0/0 | 1014 | 5962 | diff@287 |
| Q2 | `math` | `DF-T0.6 (n=3 med)` | 457.7 | 52.8 | 69.8 | 29.2 | 130.3 | 1.93 | 246k/7k/0/0 | 1053 | 5975 | one-hot q(dj) |
| Q2 | `file_edit` | `AR-T0` | 848.9 | 98.0 | 98.9 | 93.8 | 111.1 | — | 276k/32k/0/0 | 648 | 5999 | — |
| Q2 | `file_edit` | `DF-T0 (K7 adp1)` | 880.1 | 87.5 | **132.2** | 53.2 | **149.7** | 4.68 | 330k/34k/0/0 | 660 | 6109 | diff@36 |
| Q2 | `file_edit` | `DF-T0 (K7 adp0)` | — | **99.5** | **134.9** | — | **151.2** | **5.60** | disk=0 cpu=0 | — | — | — |
| Q2 | `file_edit` | `DF-T0.6 (n=3 med)` | 881.0 | 47.1 | 70.5 | 23.1 | 128.9 | 2.03 | 421k/34k/0/0 | 767 | 6130 | one-hot q(dj) |
| Q2 | `post4k` (3798 tok) | `AR-T0` | **2430.5** (1562.7 tok/s) | 76.3 | 77.9 | 74.8 | 83.1 | — | 1091k/150k/0/0 | 527 | 5983 | — |
| Q2 | `post4k` (3798 tok) | `DF-T0 (K7 adp1)` | 2472.9 | 76.8 | **112.9** | 42.1 | **119.8** | 4.94 | 1025k/222k/0/0 | 499 | 6073 | diff@1250 |
| Q2 | `post4k` (3798 tok) | `DF-T0.6 (n=3 med)` | 2487.9 | 49.0 | 71.8 | 31.0 | 100.4 | 3.04 | 1036k/223k/0/0 | 529 | 6105 | one-hot q(dj) |
| Q3 | `prose/code/file_edit` | `AR-T0` | 1627–2866 | 34.5–36.7 | 36.6–40.3 | 26.5–28.5 | 47.5–49.0 | — | disk=110–5843 | 846–1077 | 7042–7800 | — |
| Q3 | `prose/code/file_edit` | `DF-T0 (K7 adp1)` | 1957–2299 | 26.3–29.8 | 30.8–34.7 | 17.1–19.8 | 43.8–50.6 | 1.60–1.98 | disk=891–19545 | 832–1052 | 8289–8598 | — |
| Q4 | `prose/code/file_edit` | `AR-T0` | 2102–2513 | 18.6–19.5 | 22.3–23.4 | 11.3–12.8 | 42.5–45.7 | — | disk=2300–36282 | 754–1064 | 9328–9697 | — |
| Q4 | `prose/code/file_edit` | `DF-T0 (K7 adp1)` | 2132–2305 | 15.5–17.4 | 21.0–22.8 | 9.6–10.9 | 33.6–35.7 | 1.58–1.92 | disk=2815–41559 | 869–1110 | 9702–10023 | — |

`adp=0` spot-check (`Q2, T=0`): `K=7` `code=65.9/99.7 (AL=3.43)`, `json=54.2/83.2 (AL=2.80)`, `file_edit=99.5/134.9 (AL=5.60)`, `post4k=73.6/113.3 (AL=5.27)`; `K=4` `code=78.8/131.2 (AL=2.87)`, `json=69.4/114.5 (AL=2.55)`, `file_edit=81.6/121.1 (AL=3.29)`, `post4k=77.5/96.6 (AL=4.16)`.

**Why `DF-T0.6` drops AL sharply:** `runtime.cpp` uses one-hot `q_probs[dj]=1.0` when `used_dflash` (no drafter proposal probabilities exported), so Leviathan rejection reduces to `p(dj)` rather than `min(1, p(dj)/q(dj))`.

### 8.6 Mandatory Quality Gate (`BMG-Q4` vs `BMG-Q3` vs `BMG-Q2`, `EXPERT_USAGE=0`, `SPEC_MODE=0`, clean non-thinking `<think>\n\n</think>\n\n`)

| Check | `BMG-Q4` | `BMG-Q3` (`mode=2`) | `BMG-Q2` (`mode=2`) |
|---|---|---|---|
| `17 * 23 = 391` | echoed prompt (`17`, 24 tok; same with `KV_Q8=0`) | **PASS (`391`)** | **FAIL (`381`)** |
| `is_prime` Python (11/11) | logic bug (`n in (0,1,2): return False`; same w/ `KV_Q8=0`) | clean logic (`for i in range(3, int(n**0.5)+1, 2)`, stray fence) | **PASS (11/11)** |
| Strict JSON schema | **PASS** (after `[Helper] ` prefix) | **PASS** (after `[Helper] ` prefix) | **PASS** (note: stray refusal preamble in `--chat` thinking-on run) |
| C++20 `Cache` debug (3 bugs) | 3/3 + started C++20 struct | **3/3 (most detailed)** | 3/3 |
| 64-tok greedy agree vs Q4 (`cold_prose` / `cold_code`) | baseline | 73/346 / 9/242 chars | 12/346 / 9/242 chars |

**Quality verdict:** Keep **`BMG-Q2` opt-in (`EXPERT_Q2=2`)** — it misses `17*23` (`381`) and emitted a stray refusal preamble in thinking-on `--chat` JSON. `BMG-Q3` (`q3_2`) is the cleaner quality-safe compressed tier pending `EXL3 (mul1)` / `Glimpse v1`.

### 8.7 Long-Context (`104K`), Prefill Profile, Loopback API & Final Verification

- **`b4k.txt` `BMG-Q2` `PREFILL_PROFILE=1`:** exact `COBALT-HERON-4827.`, `wall=2451.95 ms` (`ttft=2615.4 ms / 1452.1 tok/s` w/ profiler syncs; `2430.5 ms / 1562.7 tok/s` without), `moe=1073.4 (vram=553.2, nonvram=150.8, hc=200.4, router=103.3)`, `gdn=853.1 (wy=433.7)`, `qsa=333.7 (attn=213.9, topk=40.5)`, `ple=115.6 (gather=103.7)`, `emb=23.1`, **`moe_h2d_wait_ms=0.00 ms`**, `nv_wait=0.02 ms`, `dup=0`, `disk_wb=0`.
- **`b96k.txt` (`104,383` tok, `--ctx 104000`, `Q2 + KV-Q8 + DXGI`):** **exact recall `OBSIDIAN-LYNX-9642.`**, `ttft=223,725.8 ms (466.6 tok/s)`, post-104K decode `23.8` mean / `24.1` med (31 tok), **`free_vram=626.4 MiB`** (`10,670.4 / 11,296.9 MiB`), **`peak_ram=5,979.3 MiB`**, **`disk=0, cpu=0`**, zero paging cliff.
- **Loopback `127.0.0.1` OpenAI SSE API (`--serve --port 18080`, `SPEC_MODE=4`):** `GET /v1/models` HTTP 200 ✅; `GET /v1/plan` HTTP 200 ✅; `POST /v1/chat/completions stream=true` HTTP 200 `text/event-stream` (33 chunks, `[DONE]`) ✅; **Known bug (Track D `c7c1459`):** `response_format: {"type": "json_object"}` under `SPEC_MODE=4` returned `'0000.3779999...'` (non-object JSON; `logits_hook` bypasses spec verify or `JsonGrammar` accepts digits first — fix queued for Phase 5).
- **Clean verification (debug traces guarded under `#ifdef BATTLEMAGE_DEBUG_TRACE`, `_dupenv_s` in `runtime.cpp`):**
  - CPU (`build/`, `-Wall -Wextra -Werror`): **8/8 PASS** (`1.98 s`, 0 warnings).
  - SYCL AOT (`build-sycl-aot/`, `bmg-g21`): **10/10 PASS** (`6.22 s`, incl. Test 13 exact top-16 + `M=6..8`).
  - Zero-FP64 AOT audit (`battlemage.exe`): `spirv_headers=13, spirv_fp64_cap=0, text_fp64_cap=0`, `28` obj/bin scanned, **0 FP64 hits**.

---

## 9. Phase E Mid-Stage Checkpoint & DeepSeek Continuation Handoff (Dec 29, 2026)

*Appended checkpoint on top of `eab54c6` (`experimental`). All baseline rows above are preserved unmodified.*

### 9.1 Completed & Verified in This Checkpoint

- **Step 1 Bug Fixes (4/4 verified):**
  - Fixed single-buffer wave-overwrite corruption in non-layer-major `prefill_chunk_moe` (`battlemage-runtime/src/qwen4_gpu.cpp`); repaired `qwen4-experts.bmgq4` (`1,222/10,087` poisoned slots) and `.bmgq2` (`1/10,240`). Verified repaired `BMG-Q4` passes `qg_mul=391` and clean `is_prime` (confirming `BMG-Q2` `qg_mul=381` is real scalar 2.5-bpw quantization error).
  - Replaced one-hot `q_probs[dj]=1.0` with sparse normalized DFlash proposal probabilities in `qwen4_cpu.{h,cpp}`, `qwen4_gpu.{h,cpp}`, `runtime.cpp` for lossless `T>0` Leviathan rejection sampling.
  - Fixed `tools/api_server.h` `response_format: {"type": "json_object"}` grammar (cached decoded vocab, `object_only`, RFC 8259 `num_stage`). Live `smoke_api.py` passed under both `SPEC_MODE=0` and `SPEC_MODE=4` (`{"status": "ok", "engine": "battlemage"}`).
  - Added stop token `248044` (`<|endoftext|>`) alongside `248046` in `runtime.cpp` and fixed the `K=5/6` `fib` AL dip (`K=1..7` strictly monotonic `AL: 2.00 -> 7.44`).
- **Step 2.1/2.2 (Fused GDN, Tightened DXGI, Graph UAF Fix, MoE Verify A/B):**
  - Fused batched `gdn_r` (`BATTLEMAGE_GDN_FUSED_VERIFY=1`, default `1`, `480 -> 60` launches per round) in `kernels.h`, `kernels_sycl.cpp`, `qwen4_gpu.cpp`. A/B on `BMG-Q2 q_fib_off`: `144.9 -> 150.5 mean`, `153.0 -> 157.1 med`, `178.6 -> 183.6 peak` (`-17.1 ms` over 9 rounds, identical `58` accepted). Test 13 fused GDN `M=8` rollback parity: `max_out_err=1.3e-05, max_state_err=0.0e+00`.
  - Tightened DXGI reserve (`os_margin=384`, dynamic `lm_ws`, `dflash=215`) lifted `BMG-Q2` VRAM slots to `9,400` (`8,820 MiB`, `377.5 MiB` free VRAM, `3.7%` spill on `fib`). Verified `96K` (`b96k_os384.json`, `104,383` tok, `--ctx 104000`): `ttft=218,743.3 ms (477.2 tok/s)`, decode med `23.4 tok/s`, **`free_vram=265.75 MiB`**, `peak_ram=5,974.2 MiB`, `disk=0, cpu=0`, zero paging cliff.
  - Proved scalar `BMG-Q2` cannot fit 100% in 12 GB VRAM (`EXPERT_CACHE_MB=9650` / `10,240` Q2 slots = `9,600 MiB` hit Windows GPU paging cliff at `free_vram=0.0 MiB, 2.7 tok/s`), establishing `EXL3 2.0` (`7,830 MiB`) as required for 0% spill.
  - Fixed critical `ADAPTIVE=1` graph UAF in `qwen4_gpu.cpp` (verify buffers previously sized to `mc=M` freed dangling pointers when `verify_graphs_[5]` replayed after `M` grew `5->8`): sized verify buffers for `MAX_VERIFY_M=8` + `im.clear_graphs()` on resize. Verified 4/4 identical output across `adp0/1 x gr0/1`.
  - Coalesced `half2+ctz` MoE verify (`BATTLEMAGE_MOE_VERIFY_FAST`) benchmarked and kept opt-in (`default 0`, scalar `FAST=0` won `145.4 vs 143.5` fib and `93.5 vs 86.8` file_edit; strided XMX on scalar Q2 regressed `446 -> 656 ms` and was removed).
- **Milestone 2 (`EXL3 2.0` `mul1` 100%-VRAM-resident tier — WORKING END-TO-END, UNOPTIMIZED V1):**
  - Downloaded `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB` (`models/qwen4/exl3-v3-12gb/`) and verified uniform `2.0 bpw mul1` across all `10,240` trunk routed experts (`801,792 B/expert`, `7,830.0 MiB` total). Parity vs repaired `BMG-Q4` L0E0 (`scratch/verify_exl3_l0e0.py`): `gate COS=0.941874, up COS=0.941943, down COS=0.947658`.
  - Packed all `10,240` experts into `models/qwen4/qwen4-experts.bmgexl3` (`7,830.0 MiB`, header `BMGEEXL3`) via `scratch/pack_exl3_cache.py`.
  - Implemented 5 SYCL kernels (`kernel_had_r_128_f16`, `kernel_exl3_reconstruct_f16`, `kernel_moe_exl3_batch_hc_f16`, `kernel_moe_router_topk_exl3_desc`, `kernel_moe_exl3_add_shared_q4_hc_f16`) with `0` `ocloc` spill and wired `BATTLEMAGE_EXPERT_EXL3=1` (or explicit path) into `qwen4_cpu.{h,cpp}` + `qwen4_gpu.{h,cpp}`.
  - **Test 14 (`test_exl3_mul1_parity`) PASS:** `WHT128 max_abs_err=0.0002`, `reconstruct 256x128 max_abs_err=0.001`, `MoE M=1 cos=1 max_abs_err=3e-05`, `MoE M=8 cos=1 max_abs_err=6e-05`. All SYCL Qwen4 tests (`battlemage-test-qwen4.exe`) and CPU `8/8` (`-Wall -Wextra -Werror`, 0 warnings) PASS.
  - **Live EXL3 2.0 v1 smoke (`EXPERT_USAGE=0`, `sagittarius-a`, 0 spill / 0 disk / 0 cpu misses):**
    - Load: `7,830.0 MiB (10,240/10,240 experts, 0 spill)` in `4,259.9 ms` cold / `1,908.6 ms` warm; post-load `free_vram = 1,876.9–2,016.4 MiB`, runtime `free_vram = 1,099–1,161 MiB`, **`peak_ram = 664–753 MiB`** (8× lower than `BMG-Q2`'s `5,997 MiB`!).
    - **Quality win over `BMG-Q2`:** `qg_mul` AR got **`391` PASS** (vs `BMG-Q2` `381`).
    - Unoptimized v1 speeds: `qg_mul` AR `46.3 tok/s` (`21.6 ms/tok`); `exl3_fib_k7` `mean=75.0 / med=98.7 / peak=107.6 (AL=6.12, min_ms=9.30 -> 74.4 ms/round)`; `exl3_fedit_k7` `mean=52.7 / med=73.3 / peak=103.7 (AL=4.25)`; `exl3_prose_k7` `mean=26.0 / med=34.0 / peak=76.8 (AL=2.07)`; 53-tok prefill `wall=6,423.1 ms (moe=6,345.9 ms)`.
- **Milestone 3 (`Glimpse v1`) Assets Ready on Disk:**
  - Downloaded `SergiioB/Glimpse-Qwen4-35B-A3B` (`config.json`, `dflash_vocab_map.i32` 65,536 ids, `model.safetensors` 762 MiB / 115 tensors) to `models/qwen4/glimpse-v1/`.
  - Apache-2.0 reference sources staged in scratch `glimpse_ref/` (`xedraft_contract.hpp`, `xedraft_ar32.hpp`, `xedraft_runtime.hpp`, `dspine_b16.hpp`, `qwen4_dflash2.cpp`, `qwen4_dflash2.cl`).

### 9.2 Exact Root-Cause Diagnosis & Continuation Plan for DeepSeek

1. **Step A — Optimize EXL3 Kernels & Batched EXL3 Prefill (Highest ROI: `~20×` under GDDR6 roofline today!):**
   - Roofline: `M=1` reads `251 MiB` (`~0.7 ms` @ 380 GB/s vs `18.1 ms` now); `M=8` reads `1,128 MiB` (`~3.1 ms` @ 380 GB/s vs `~55.2 ms` now).
   - **Fix 1 (`kernels_sycl.cpp` `Exl3XmxKernel` → streaming direct-FMA `Exl3StreamKernel`):**
     - Eliminate 64-bit variable shifts in `exl3_tile16x16_unpack_col`: pre-shift `(wa, wb)` and `(wb, wd)` right by `8` when `c_hi == 0` (`(c & 8) == 0`) so all 16 row shifts `k_sh in {22,20,18,16,6,4,2,0}` are compile-time 32-bit constants (`lo >> k_sh` for 10/16 rows, 32-bit funnelshift `(hi << (32-k_sh)) | (lo >> k_sh)` for 6/16 rows). Optimize `exl3_mul1_decode_h` byte-sum (`s = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu); bsum = (s + (s >> 16)) & 0x3FFu; 0x6400u | bsum`) and pair rows `(r, r+1)` into `sycl::half2` FMA.
     - Remove `sm_a`/`sm_c` SLM round-trips, the 256 `sycl::group_barrier(sg)` calls inside `for (kt = 0..KT-1)`, the `col[16]` array, and `grf_size<256>` (run at 128 GRF = 2× XVE occupancy). Compact active token IDs `tok_id[0..cnt-1]` from `mask` before the loop and specialize `cnt==1`, `cnt==2`, `cnt<=8` direct FP32-accum FMAs (since `M=1` has `cnt=1` and `M=8` averages `cnt=1.78`).
     - Fuse `gate` + `up` into ONE kernel (`2 * ne_cap * NT` SGs, `WG_SIZE=128` = 8 SGs/WG); add `KSPLIT=2` when `M <= 2` so `M=1` saturates all 160 XVEs.
     - Fix `WG_SIZE=16 -> 128` (`8` SGs/WG) on Phase 1a, Phase 1c+2a, and Phase 2c; delete the unused `buf_act[fbase+i]` write in Phase 1c+2a (`kernels_sycl.cpp:13985`).
   - **Fix 2 (`kernels_sycl.cpp:14044` `kernel_moe_router_topk_exl3_desc`):** replace `q.single_task` (1 thread running `8×256=2,048` `exp()` + sort!) with a 1-WG `128`-thread (`8` SG) kernel (1 SG per token `t=0..M-1` parallel softmax+top-k, then SG 0 dedup + parallel descriptor writes) — saves `~8–12 ms/round`.
   - **Fix 3 (`qwen4_gpu.cpp:10505-10615` `prefill_chunk_moe` EXL3 path):** replace the `for (er : eranges)` 19-launch-per-expert host loop (`~152,000` SYCL launches per 512-tok chunk, causing `6,346 ms` for 53 tok / `26.7 s` for 643 tok!) with 5 batched launches per layer across all `E_active <= 256` experts using grouped `(ex_idx, row_start, row_cnt<=8)` work descriptors feeding the same tiled `Exl3Stream` kernel (no `w_tmp16` reconstruction buffer!). Target: 53-tok TTFT `~120 ms`, 4K prefill `~1,700+ tok/s`, 0 spill, ~750 MiB RAM.
   - Verify with Test 14, `[vprof M=8]` (`BATTLEMAGE_VERIFY_PROFILE=1 BATTLEMAGE_COMMAND_GRAPH=0`), `qg_mul` AR, `exl3_{fib,prose,fedit}_k7`, `b4k.txt`, and `quality_gate_clean.py` (target: `M=1` AR `130–160+ tok/s`, `M=8` `ver_ms ~ 20–26 ms`!).

2. **Step B — Integrate & A/B `Glimpse v1` (`models/qwen4/glimpse-v1/`):**
   - Create `battlemage-runtime/src/xedraft_ar32.h` porting `XeDraftHashSuffixRing` (16K), `XeDraftAR32Weights` (`prepare_i8`), `xedraft_ar32_warm_start`, `xedraft_ar32_step`, `xedraft_fill_slot_embeddings` from `scratch/glimpse_ref/` (keep GCC/Clang & MSVC/icx warning-clean).
   - Add 3 kernel extensions in `kernels.h` + `kernels_sycl.cpp`: (a) optional `inj_src`/`inj_gate` (default `nullptr`) on `kernel_dflash_gconv_f32` (`side==1 && p>=1` adds `inj_gate[d]*inj_src[(p-1)*H+d]`, ping-ponging `h_dev`/`hh_dev` per layer); (b) optional `open_mask_dev` (default `nullptr`) on `kernel_dflash_attn_f32` (`causal_open`); (c) `kernel_dflash_top64_f32` (exact 2-stage top-64 over `65,536` compact logits, ~`0.25 ms`).
   - Auto-detect Glimpse dir in `load_dflash_gpu` (`config.json` with `"xedraft_config"`): minimal safetensors reader, quantize 5-layer GPU weights + `ar_decoder.hidden_proj [768, 2048]` to `BMG-Q4`, gather `65,536` compact LM head rows from target `output.weight` (`~67 MiB` Q4 vs `254 MiB` → ~2× faster `draft_ms`), load `slot_embed.*`, `confidence.temperature`, host-RAM `AR32` (`0 MiB` VRAM), feed committed tokens to `XeDraftHashSuffixRing` in `runtime.cpp`, wire graphed `df_draft_block` + `AR32` decode + normalized top-64 `out_q_sparse`.
   - Verify `ndiff=0` parity vs `SPEC_MODE=0` and A/B `Glimpse v1` vs `sagittarius-a` across `cold_{prose,code,json,math,file_edit}` (`T=0` and `T=0.6 n=3`).

3. **Step C — Final Phase E Verification Matrix, Docs & Push:**
   - CPU `8/8` (`-Wall -Wextra -Werror`, 0 warnings) + SYCL AOT (`10/10` + Tests 11–14+) + zero-FP64 audit + `ocloc` spill check.
   - TRUE cold-shot sustained matrix (`EXPERT_USAGE=0`, unseen `cold_{prose,code,json,math,file_edit}.txt` + `b4k.txt` post-4K, BOTH `T=0 ndiff=0` AND fixed `q_probs` `T=0.6 n=3` medians).
   - Mandatory quality gate (`quality_gate_clean.py`: repaired `BMG-Q4` vs `BMG-Q3` vs `BMG-Q2` vs `EXL3 2.0`).
   - Live `smoke_api.py 0` & `4` + `96K` (`b96k.txt --ctx 104000`) recall & VRAM headroom on `EXL3 2.0`.
   - Record final numbers in `docs/qwen4-roadmap.md`, `docs/breakthrough-audit-200tps.md`, `docs/README.md`, and push a clean checkpoint to GitHub (`origin`, `experimental`).

### 9.3 Build Commands, Local Assets & Guardrails for Next Session

- **SYCL AOT build:**
  ```powershell
  cmd /v:on /c "call ""C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"" >nul && set ""PATH=F:\ProgrammingToolsLocal\oneAPI\2026.3\bin;F:\ProgrammingToolsLocal\oneAPI\2026.3\bin\compiler;F:\ProgrammingToolsLocal\oneAPI\2026.3\bin\ocloc;!PATH!"" && set ""LIB=F:\ProgrammingToolsLocal\oneAPI\2026.3\lib;F:\ProgrammingToolsLocal\oneAPI\2026.3\lib\x64;!LIB!"" && cmake --build F:\Programming\Battlemage\build-sycl-aot -j 8"
  ```
- **CPU build & test:** `cmake --build F:\Programming\Battlemage\build -j 8; ctest --test-dir F:\Programming\Battlemage\build --output-on-failure`
- **Runtime PATH prefix:** `$env:PATH = "F:\ProgrammingToolsLocal\oneAPI\2026.3\bin;F:\ProgrammingToolsLocal\oneAPI\2026.3\bin\compiler;" + $env:PATH`
- **Local non-committed assets (gitignored under `models/`):** `models/qwen4/qwen4-experts.bmgexl3` (`7,830.0 MiB`), `models/qwen4/exl3-v3-12gb/` (`12.1 GiB`), `models/qwen4/glimpse-v1/` (`762 MiB`). Scratch scripts in conversation artifact scratch dir: `verify_exl3_l0e0.py`, `pack_exl3_cache.py`, `bench_cold_shot.py`, `quality_gate_clean.py`, `smoke_api.py`, `glimpse_ref/`.
- **Guardrails:** Do **NOT** start `BattleTendency` yet; never run concurrent `battlemage.exe` instances on Arc B580; never overwrite `models\qwen4\expert-usage.bin` or baseline rows in `docs/qwen4-roadmap.md`; push ONLY to GitHub `origin` (`experimental`, source/docs only, no binaries, never force-push).

---

## 10. Phase E Continuation Handoff — Raw-Layout `Exl3StreamKernel` v2 First (Dec 29, 2026)

*Appended handoff on top of `bbd5511` (`experimental`). All baseline rows above are preserved unmodified. Code at `bbd5511` is clean and verified (CPU `8/8`, SYCL AOT `10/10` incl. Test 14). No source edits were landed in the aborted session; the user's latest direction (quoted verbatim below) is to ship the simplest raw-layout `Exl3StreamKernel` v2 FIRST before deciding on `W_pack`, direct-global XMX A, or ESIMD.*

### 10.1 User's Exact Direction for Next Agent

> "Good math — your {30,28,14,12,22,20,6,4} shifts, 0x6400|bsum proof, and suh_g!=suh_u catch are all right. Stop brainstorming W_pack/ESIMD/dp4a intrinsics for now and ship the simplest raw-layout Exl3StreamKernel v2 FIRST:
> 1. Keep raw .bmgexl3 layout (Test 14 untouched) behind an env flag; skip W_pack repack until post-v2 [vprof M=8] proves shuffles or the 8 KiB down stride actually dominate.
> 2. In the raw unpack: use plain lo >> sh for sh<=14 (no hi shift needed) and 32-bit funnel (lo>>sh)|(hi<<(32-sh)) for sh>=20; use plain SWAR byte-sum first; and for FP32 scalar FMA use (float)bsum with C2=-3.453125f (exact) instead of 1024+bsum to reduce DC cancellation.
> 3. Also remove the unused buf_act write, parallelize kernel_moe_router_topk_exl3_desc, and batch prefill_chunk_moe.
> 4. Build, verify Test 14 + ocloc spill/FP64, and report exact before/after M=1 & [vprof M=8] ms BEFORE deciding on W_pack, XMX direct-global A, or ESIMD."

### 10.2 Verified Math & Layout Facts (Ready to Code)

- **Workload / roofline:** Qwen4 `embd=2048, ffn=512, 40 layers, 256 experts, top-8 routed + 1 shared`. EXL3 raw slot = `801,792 B` (`gu_proj = 267,264 B = 262,144 tr + 4,096 suh + 1,024 svh`, `slot = 3 * gu_proj`, `7,830.0 MiB` total). `M=1` AR loads `8 × 40 × 801,792 B = 256.6 MB` (~`0.7 ms` @ 380 GB/s; v1 was `~18 ms/tok`, `46.3 tok/s`). `M=8` verify reads `~45–57 unique experts/layer` (~`1.4–1.8 GB`, `~4–6 ms` @ 300 GB/s; v1 `moe_k ~55 ms`). Note `suh_g != suh_u`, so Phase 1a (`x_rot_g`, `x_rot_u`) is required per expert.
- **Exact raw tile unpack (`exl3_tile16x16_unpack_col`, verified in Python):**
  - Inputs per lane: `wa = tile[(i_b+15)&15]`, `wb = tile[i_b]`, `wd = tile[(i_b+1)&15]` with `i_b = (lane & 7) << 1`, `c_hi = (lane & 8) != 0`.
  - Pre-shift: if `c_hi`: `lo0=wb, hi0=wa, lo1=wd, hi1=wb`; else: `lo0=(wb>>8)|(wa<<24), hi0=wa>>8, lo1=(wd>>8)|(wb<<24), hi1=wb>>8`.
  - Rows `r=0..7` use `(lo0,hi0)`; `r=8..15` use `(lo1,hi1)`.
  - Exact row shifts: `(22: funnel(lo0,hi0,22)), (20: funnel(lo0,hi0,20)), (6: lo0>>6), (4: lo0>>4), (22/20/6/4 on lo1,hi1), (18: funnel(lo0,hi0,18)), (16: lo0>>16), (2: lo0>>2), (0: lo0), (18: funnel(lo1,hi1,18)), (16: lo1>>16), (2: lo1>>2), (0: lo1)`; mask `& 0xFFFF` where needed. All 16 rows add up to `r=0..15`; `lo >> r` masks naturally to 16 bits.
  - SWAR mul1 decode (verified vs `exl3_mul1_decode_h` over 10k random `w16`): `x = w16 * 0x83DCD12Du; s = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu); bsum = (s + (s >> 16)) & 0x3FFu;` (max 1020). With `C_h=0x1EEE (0.00676727294921875f)`, `D_h=0xC931 (-10.3828125f)`, `C2 = 1024*C_h + D_h = -3.453125f` (`0xc05d0000`, exact). So `w = (float)bsum * C_h + (-3.453125f)`.
  - Per-tile 16-column decode on raw layout: either 1 coalesced 64B load + 3 `select_from_group` or 3 L1-cached loads of `tile[i_b]` (eliminates indirect `a0.0` shuffles); test/choose. **8 KiB down gap caveat:** for down `K=512 (KT=32), N=2048 (NT=128)`, tile `(kt, nt)` is at `(kt*128 + nt)*64 B`, so stepping `kt` by 1 jumps exactly `8,192 B` (`NT*64`). Iterate `kt` in inner loop only if profiling shows it helps; Phase 1a `x_rot` pre-rotated layout is already correct.
- **v1 baseline (for exact A/B):** `qg_mul` AR `46.3 tok/s` (`21.6 ms/tok`); `exl3_fib_k7` `ttft=6553.9 ms`, `mean=75.0 / med=98.7 / peak=107.6`, `AL=6.12`, `free_vram=1160.8 MiB`, `peak_ram=731.9 MiB`; 53-tok prefill `wall=6423.1 ms (moe=6345.9 ms)`. `exl3_fib_k7.json`, `exl3_fedit_k7.json`, `exl3_prose_k7.json` in scratch `9a320ec8.../scratch/`.
- **`BATTLEMAGE_DEBUG_TRACE` note:** `[vprof M=8]` and `[df-round]` traces are currently compiled OUT unless `BATTLEMAGE_DEBUG_TRACE` is defined at compile time (not set in current `build-sycl-aot` or `build`). Rebuild `build-sycl-aot` with `/DBATTLEMAGE_DEBUG_TRACE` (or temporarily gate on env `BATTLEMAGE_VERIFY_PROFILE=1` / `BATTLEMAGE_DFLASH_DEBUG=1` without `#ifdef`, then revert before final clean commit) to capture `vprof` `moe_k`, `moe_rt`, `gdn_r`, `df`, `lm` and `draft_ms`/`verify_ms` (`-DBATTLEMAGE_DEBUG_TRACE` is the cleanest; remember to document/rebuild clean before final test if needed).
- **Baseline vprof for reference (`BMG-Q2`, `M=8`, K=7, eager):** `tot=47.33 ms | ple=0.19 gdn_hc=2.17 gdn_p=2.96 gdn_r=5.22 qsa_hc=0.72 qsa_pa=1.90 moe_hc=2.84 moe_rt=0.73 moe_k=28.50 df=0.19 lm=1.90`. Target after `Exl3Stream v2` is `moe_k` near `4–8 ms` on EXL3 `M=8` and `M=1` near `~1.5–3 ms/tok` MoE.
- **Prefill chunking:** Default `BATTLEMAGE_PREFILL_CHUNK=512` (`qwen4_cpu.cpp:786-792`, clamped `1..1024`). `prefill_chunk_moe(il, M, ...)` receives `M=chunk_tok` (up to 512). EXL3 v1 path at `qwen4_gpu.cpp:10504-10630` currently loops every `(expert)` range and launches gather + `kernel_had_r_128_f16` + `kernel_exl3_reconstruct_f16` + `kernel_matmul_xmx_f16_f32` + cast + swiglu per projection (~19 launches/expert → `6,345.9 ms` for 53 tok). Batched plan: group `n_used` `(tok,k)` per active expert (`E_active <= n_exp`), precompute `gather_rows_h` and `tok_slot_rows_h`; do 5 batched launches/layer using raw-layout stream/tiled kernels: (1) Phase 1a batched input-rotate `x[suh_g|suh_u]`, (2) fused gate+up batched kernel over `E_active` experts x `ffn/16` NT x `embd/16` KT, (3) SwiGLU + output WHT128 `*svh` + `suh_d` pre-rotate batched, (4) down batched kernel x `embd/16` NT x `ffn/16` KT, (5) output WHT128 `*svh_d` + weighted scatter/reduce + HC inject. Intermediate buffers sized for `sel_n = M*n_used` rows; `pre_moe_down_rows` and `pre_moe_tok_slot_rows` already exist; watch graph scratch if needed (prefill is eager, not graphed). Target `b4k.txt` 3,798 tok ~`1,800+ tok/s` (beat `BMG-Q2` `1,562.7`) / 53-tok TTFT `~120 ms`.
- **Router:** `kernel_moe_router_topk_exl3_desc` (`kernels_sycl.cpp:14044`) is `q.single_task` (1 thread does `8×256` exp + insertion sort of 8). Replace with 1 WG (`128` threads, 8 SGs; SG `t` for token `t<M` computes max/exp-sum/top-`n_used` in parallel, writes `sm_sel[t]`, `sm_w[t]`, `sm_wsum[t]`; SG0 dedups across tokens with deterministic ordering `(t, k)` and writes `out_desc`, `out_tok_mask`, `out_tok_w`, `out_meta` preserving exact v1 ordering/weights; for `M=1` only SG0 runs). Keep exact parity test between old & new router (bit-exact `desc`/`tok_mask`/`tok_w`/`meta`).
- **Kernel signatures & host wiring:** `kernels.h` lines `861-908`; `kernels_sycl.cpp:13634-14240`. Existing `calc` uses `WG=16` on Phase 1a/1c+2a/2c (should be `WG=128` = 8 SGs/WG), `grf_size<256>` on Exl3XmxKernel (should be `128`), dead store `buf_act[fbase+i]` (must remove). Keep v1 code intact behind `BATTLEMAGE_EXL3_STREAM=0` fallback (default `1` once A/B confirms win) so A/B is reversible and Test 14 uses v1 by default or tests both. `qwen4_gpu.cpp` call sites: AR `M=1` at `7612-7647`; verify `M=2..8` at `13816-13839`; prefill at `10504-10630`.
- **Helper asset paths (not tracked in git):** `models/qwen4/qwen4-experts.bmgexl3` (`7,830.0 MiB`), `models/qwen4/exl3-v3-12gb/` (`12.1 GiB`), `models/qwen4/glimpse-v1/` (`762 MiB`, `config.json` + `dflash_vocab_map.i32` + `model.safetensors`), `models/qwen4/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`. Previous session scratch: `C:\Users\Alex\.gemini\antigravity\brain\9a320ec8-3c01-4b7e-82eb-d17acbe33728\scratch\` (prompts `cold_{prose,code,json,math,file_edit}.txt`, `b4k.txt`, `b96k.txt`, `q_fib_off.txt`, `bench_cold_shot.py`, `quality_gate_clean.py`, `smoke_api.py`, `q2_b4k_prof.json`, `exl3_*.json`, `glimpse_ref/`), upstream reference `C:\Users\Alex\.gemini\antigravity\brain\5efc256f-bbb2-49c4-a60a-a0be1743a6bc\scratch\upstream\xe-serve\`.
- **Env flags for EXL3 runs:** `BATTLEMAGE_EXPERT_EXL3=1` (or path), `BATTLEMAGE_EXPERT_Q2=0`, `BATTLEMAGE_EXPERT_Q3=0`, `BATTLEMAGE_EXPERT_USAGE=0`, `BATTLEMAGE_DXGI_ARENA=1`, `BATTLEMAGE_QSA_KV_Q8=1`, `BATTLEMAGE_GDN_FUSED_VERIFY=1`. For Step B `Glimpse v1`: inspect `glimpse_ref/{xedraft_contract.hpp,xedraft_runtime.hpp,xedraft_ar32.hpp,dspine_b16.hpp,qwen4_dflash2.cpp,qwen4_dflash2.cl}` and `models/qwen4/glimpse-v1/model.safetensors` header directly (do not guess tensor names; config has `selector_top_k=64`, `compact_vocab_size=65536`, `layers=5`, `hidden=2048`, `ffn=6144`, `target_layer_ids=[19,23,27,31,35]`, `ar_decoder=gru_attn_v1`, `default_proj=w4a16`, `vocab_map_file=dflash_vocab_map.i32`, `target_vocab_size=248320`).


---

## 11. Phase E Step A Checkpoint — Raw-Layout `Exl3StreamKernel` v2 (Dec 29, 2026)

*Appended checkpoint on top of `41ff8cf` (`experimental`). All baseline rows above are preserved unmodified. Raw `.bmgexl3` layout and Test 14 are untouched; v1 kernels remain selectable via `BATTLEMAGE_EXL3_STREAM=0`.*

### 11.1 What Landed

- **`battlemage-kernels/src/kernels_sycl.cpp` + `kernels.h`:** new raw-layout streaming v2 kernels:
  - `kernel_moe_exl3_stream_hc_f16` (same descriptor/mask/weight signature as v1): verified raw unpack (`lo0/hi0/lo1/hi1`, 32-bit funnels for sh 22/20/18, plain shifts for 16/6/4/2/0), SWAR `0x83DCD12D` byte-sum decode (`w = (float)bsum * 0.00676727294921875f - 3.453125f`), direct FP32 FMA accumulation, **fused gate+up** kernel, `WG=128` (8 SGs/WG), 128 GRF, **no SLM/barriers in inner K loop**, `KSPLIT=4` for `M<=2` (raised from 2 after ILP tuning), compacted active token IDs with `cnt==1 / cnt==2 / generic<=8` specializations, 4-way independent accumulators + preloaded float x tiles, dead `buf_act` store removed, Phase 1a/1c+2a/2c moved to `WG=128`.
  - `kernel_moe_router_topk_exl3_desc_par`: 1-WG (128 threads / 8 SGs) parallel router with per-lane `exp` into SLM, exact sequential `sum_exp` order, single-pass scalar-register insertion top-k (`NUSE=8` fast path) reproducing v1 top-k/tie-break order, and deterministic `(t,k)` dedup. Output `desc` / `tok_mask` / `meta` are bit-exact vs v1; `tok_w` differs by at most `3e-8..6e-8` (1 ulp) on M=2/3/8 due to scalar exp codegen context (IDs/masks/descriptors exact).
  - Batched EXL3 prefill kernels: `kernel_exl3_pref_xrot_f16`, `kernel_exl3_pref_gateup_stream_f32`, `kernel_exl3_pref_swiglu_dprep_f16`, `kernel_exl3_pref_down_stream_f32`, `kernel_exl3_pref_final_hc_f32` — **5 launches/layer** over active "row blocks" (contiguous per-expert row blocks of <=8 tokens), with per-expert block descriptors and cnt 1..8 template specializations. Replaces the v1 per-expert host loop (~19 launches/expert).
- **`qwen4_gpu.cpp` wiring:** `BATTLEMAGE_EXL3_STREAM` (default `1`, `0` reverts to v1 router/MoE/prefill); AR M=1, verify M=2..8, and chunked prefill all dispatch to v2; scratch pre-sized to 16 MiB at graph capture and in verify; **AR graph capture now allowed for EXL3** (`graph_can_capture` no longer requires `raw_arena` when `exl3_active`; graph scratch pre-reserved 16 MiB), so M=1 decode replays a captured graph; added `[Qwen4Subprofile]` `moe_p1` accounting for the EXL3 AR path.
- **`tests/test_qwen4.cpp`:** new **Test 15** (`test_exl3_stream_v2`) covering router parity (M=1,2,3,8 + ties), stream-vs-v1 MoE parity (M=1/8), batched prefill-vs-stream parity (M=6), and isolated kernel timing on realistic geometry.

### 11.2 Verification

- **CPU build** (`build/`, `-Wall -Wextra -Werror`): **8/8 PASS**, 0 warnings (`1.97 s`).
- **SYCL AOT build** (`build-sycl-aot/`, `bmg-g21`): **10/10 PASS** (`5.82 s`), including Test 14 (unchanged: `WHT128 max_abs_err=0.0002`, `reconstruct 0.001`, `MoE M=1 cos=1 3e-5`, `M=8 cos=1 6e-5`) and new Test 15:
  - `[router_par M=1/2/3/8]` nu 8/15/23/56 bit-exact desc/tok_mask/meta; weight max diff `<=6e-8`.
  - `[stream vs v1] M=1 cos=1 max_abs_err=3e-5`; `M=8 cos=1 max_abs_err=4e-5`.
  - `[prefill batched M=6] cos=1 max_abs_err=3e-6`.
  - Isolated timing (eager 20/10-iter loop, includes 5 kernel dispatches/call): `stream M=1 ne=8 = 0.1005-0.1076 ms/layer`; `stream M=8 ne=45 all8 = 1.0617-1.1112 ms/layer`; `router_par M=8 = 0.0491-0.0492 ms/call`.
- **Zero-FP64 / spill audit** (extracted 14 device ELF images from `battlemage.exe` via `clang-offload-extract`, matched prior audit method): `spirv_headers=14, spirv_fp64_cap=0, text_fp64_cap=0`; `28` build `.obj/.spv/.bin` scanned, `fp64_cap_hits=0`; new EXL3 v2 kernels live in device image `dev.9` and `router_par` in `dev.13` with **no spill metadata**; only pre-existing spill is `QsaFlashXmxKernel` `spill_size: 2880` in `dev.2` (unchanged).
- **ADAPTIVE=1 graphed replay:** `BATTLEMAGE_SPEC_MODE=4 SPEC_DRAFT_K=7 DFLASH_ADAPTIVE=1` on `q_fib_off.txt` completes cleanly with default graphs (`rounds=18, accepted=86, AL=5.78`, no warnings/fallback).
- **Quality spot check:** `qg_mul.txt` AR (`EXL3 2.0`, clean chat prompt) → **`391` PASS**.
  - Clean 4-prompt quality gate (`qg_{mul,is_prime,json,cpp_debug}`, `SPEC_MODE=0`, `EXL3 2.0`): `mul` **PASS (`391`)**; `is_prime` **PASS (11/11 runtime tests)**; strict JSON schema **valid content** `{tool:"search_docs", query:"KV-Q8 cache", limit:5, filters:["qwen4","b580"]}` (prefixed with `[Helper] `, same prefix behavior as Q3/Q4 in §8.6); C++20 `Cache` debug explains/fixes all 3 bugs (return by value, canonical `mu_a`→`mu_b` lock order, `std::size_t` cast; 1,334 chars).

### 11.3 Exact A/B Results (EXL3 2.0, `EXPERT_USAGE=0`, `DXGI=1`, `SPEC_MODE` as noted, `battlemage.exe --quant q4`, `q_fib_off.txt`)

| Run | Config | TTFT (ms) | Mean (tok/s) | Median | Peak | AL / notes | free VRAM | Peak RAM |
|---|---|---:|---:|---:|---:|---|---:|---:|
| AR M=1 (v1, same binary `EXL3_STREAM=0`) | `SPEC_MODE=0`, 128 tok | 6,543.2 | 46.20 | 46.32 | 47.66 | prefill v1 loop | — | 686.5 MiB |
| **AR M=1 (v2 stream)** | `SPEC_MODE=0`, 128 tok | **339.1** | **76.35** | **78.82** | **79.68** | **+65% mean / +70% med / +67% peak; TTFT 19.3×** | 1,703.0 MiB | 685.2 MiB |
| Spec DFlash K=7 (v1 fallback `EXL3_STREAM=0`) | `SPEC_MODE=4`, adaptive=1, 128 tok | 6,553.5 | 73.44 | 84.87 | 106.57 | rounds 20 / acc 95 (AL 5.75) | 1,182.8 MiB | 765.8 MiB |
| Spec DFlash K=7 (v2 stream, debug-trace run) | same | 333.0 | 110.84 | 143.52 | 167.34 | rounds 18 / acc 86 (AL 5.78) | 1,183.4 MiB | 764.3 MiB |
| **Spec DFlash K=7 (v2 clean final build)** | same | **339.0** | **111.58** | **155.58** | **165.06** | rounds 18 / acc 86 (AL 5.78) | 1,116.8 MiB | 757.3 MiB |
| Baseline §10 v1 reference (`exl3_fib_k7.json`) | same | 6,553.9 | 75.02 | 98.65 | 107.57 | rounds 17 / acc 87 (AL 6.12) | 1,160.8 MiB | 731.9 MiB |

- **Eager `[vprof M=8]` A/B (fib K=7, `V095_GRAPH=0`, `VERIFY_PROFILE=1`, `DEBUG_TRACE` build):**
  - v1 baseline: `tot=72.88-79.28 ms | moe_k=54.58-60.95 ms | gdn_r=3.95-4.36 ms | moe_rt=0.73-0.76 ms | qsa_pa=1.88-2.10 | lm=1.89-2.35`
  - v2 stream: **`tot=44.22-46.22 ms | moe_k=26.53-28.45 ms | gdn_r=3.97-4.31 ms | moe_rt=0.73-0.75 ms | qsa_pa=1.92-2.14 | lm=1.89-2.49`**
  - `moe_k` reduced **~52%** (mid ~57 → ~27 ms); eager verify round decode improved 70.3 → ~113 tok/s. **Not yet at the 4-8 ms `moe_k` target:** decode is ALU-throughput bound at ~250 G weights/s (~10 scalar ops/weight, near B580 INT throughput for this formulation); reaching 4-8 ms requires the deferred `W_pack`/direct-global XMX/ESIMD/dp4a path per the user's direction.
- **Batched EXL3 chunked prefill:**
  - 54-tok `q_fib_off.txt`: TTFT **6,543 ms → 339 ms (19.3× faster, 159 tok/s)**. Target ~120 ms not met (scalar decode-bound).
  - `b4k.txt` 3,798 tok (`SPEC_MODE=0`, `PREFILL_PROFILE=1`): **TTFT 4,783.3 ms / 794.0 tok/s** (repeat 4,911 ms / 773 tok/s), `moe=3,378.8 ms (vram=3,074.8, nonvram=0)`, `gdn=838.3`, `qsa=328.6`, `ple=111.0`, `free_vram=1,396.9 MiB`, `peak_ram=703.6 MiB`, `dup=0`, exact recall prefix `COBALT-HERON-4` under 8-token cap. Target >1,600 tok/s not met (beats v1 loop ~19× but below BMG-Q2 1,562.7 tok/s; scalar FMA + decode op bound; XMX/W_pack follow-up needed).

### 11.4 Remaining After This Checkpoint

- **Step B — Glimpse v1 (`models/qwen4/glimpse-v1/`): not started in this checkpoint.** Assets remain on disk (`config.json`, `dflash_vocab_map.i32`, `model.safetensors`) and reference sources in scratch `glimpse_ref/`; pending `XeDraftHashSuffixRing`/`XeDraftAR32Weights` port, elementwise-gate injection, `causal_open`, exact top-64 over 65,536 compact vocab, safetensors loader + compact LM-head gather, `q_probs` export, and A/B vs `sagittarius-a`.
- **Step C — final cold-shot matrix, 4-tier quality gate, 104K recall, loopback API smoke, docs/GitHub push:** the full matrix and long-context/API re-runs are still pending; this checkpoint records only the Step A A/B numbers above.


---

## 12. Phase E Step A2 Checkpoint — `W_pack` ESIMD `dp4a` + `0x6400|bsum` + XMX `DPAS` (Dec 29, 2026)

*Appended checkpoint on top of `1c159e8` (`experimental`). All baseline rows above are preserved unmodified. Raw `qwen4-experts.bmgexl3` (`BMGEEXL3`) and Tests 14/15 remain untouched; `BATTLEMAGE_EXL3_WPACK=0` reverts to raw `stream` v2 (and `!im.exl3_stream` automatically forces `exl3_wpack_env=0`).*

### 12.1 What Landed

- **Non-destructive `W_pack` repack (`models/qwen4/qwen4-experts-wpack.bmgexl3`, `7,830.0 MiB`, magic `BMGEWP01`):**
  - Transforms trellis `[KT, NT, 16]` → `[NT, KT, 16]` and intra-tile words by `[0,2,4,6,8,10,12,14, 1,3,5,7,9,11,13,15]` (`w[0..7]=wb, w[8..15]=wd`), leaving `suh`/`svh` untouched. Packed in `14.7 s`; bit-for-bit 256/256 verified vs raw unpack (`max |f32(bsum) - raw1024_affine| = 0.0`).
  - Auto-selected when `BATTLEMAGE_EXPERT_EXL3=1` and `qwen4-experts-wpack.bmgexl3` exists; `BATTLEMAGE_EXL3_WPACK=0` forces raw `stream` v2, `=1` requires `W_pack`.
- **Dedicated pure-ESIMD TU (`battlemage-kernels/src/kernels_exl3_wpack.cpp`, `battlemage-kernels/CMakeLists.txt`):**
  - `exl3_wpack_row_raw1024` encodes `0x6400u | bsum` via `esimd_ns::dp4a(0x6400u, (w16 & 0xFFFFu) * 0x83DCD12Du, 0x01010101u)` (exact FP16 bits since `bsum <= 1020 < 1024`) with deferred FP32 affine `acc * 0.00676727294921875f + asum * -10.3828125f` (`0x1EEE`, `0xC931`) fed into `esimd_xmx::dpas<8, RC>` (`RC in {1,2,4,8}`, `grf_size<128>`).
  - Wired across all 3 paths: `M=1` AR, `M=2..8` verify (`launch_exl3_wpack_gu_esimd`, `launch_exl3_wpack_down_esimd` invoked from `kernel_moe_exl3_wpack_hc_f16`), and batched chunk prefill (`kernel_exl3_pref_gateup_wpack_f32`, `kernel_exl3_pref_down_wpack_f32`).
  - **oneAPI 2026.3 `llvm.fshl` VLD workaround:** LLVM combined `(a >> s) | (b << (32 - s))` into `llvm.fshl.vNi32`, which `llvm-spirv` lowered without `VectorComputeFunctionINTEL`, causing `ocloc` VLD to fail with *"more than one module with an entry point!"*. Replacing the 8/24-bit funnel shifts with byte-level `esimd_shrd8_u32` (`bit_cast_view<uint8_t>()`) and masking cross-boundary shifts (`& 0x3Fu`, `& 0xFu`, `& 0x3u` with `Mask16=false`) eliminated `llvm.fshl` cleanly and linked with **zero warnings/errors/spills**.
  - **Tune 1 (hoisted `asum`):** hoisted `a_sum_v[RC]` (16 GRFs on `RC=8`) out of the decode/verify ESIMD K-loop via subgroup-reduced `asum_g/u/d` in Phases 1a/1c+2a (`q.memset` + `atomic_ref::fetch_add`), applying `D * asum` once when `ks == 0`.
  - **Tune 2 (`ksplit` for `M <= 2`):** reduced `ksplit_gu=4, ksplit_d=2` → `ksplit_gu=2, ksplit_d=1` for `M <= 2`, eliminating the `M=1` AR regression and beating raw `stream` on every path.
- **`tests/test_qwen4.cpp`:** added **Test 16 (`test_exl3_wpack_esimd_parity`)** covering in-memory repack, `M=1/2/4/8` decode/verify parity, `M=6/16` batched prefill parity, and isolated per-layer timing (`wpack` vs `stream`).

### 12.2 Verification & Audit

- **CPU build** (`build/`, `-Wall -Wextra -Werror`): **8/8 PASS**, 0 warnings (`1.98 s`).
- **SYCL AOT build** (`build-sycl-aot/`, `bmg-g21`): **all 16 tests PASS** (Tests 1–16 incl. Tests 14, 15, 16); **0** spill warnings on all 4 `Exl3Wpack*` / `Exl3Pref*Wpack` kernels.
- **Zero-FP64 audit** (`clang-offload-extract` on `build-sycl-aot/bin/battlemage.exe`, **15** device modules extracted): **0** `Float64`/`double` matches across all 15 modules.
- **Test 16 parity & isolated per-layer timing (Tune 2):**
  - `wpack vs stream`: `M=1 cos=1 max_abs_err=6.97e-7`, `M=2 1.13e-6`, `M=4 2.31e-7`, `M=8 2.64e-6`; prefill `M=6 yg/yu/dn: 4.77e-6 / 4.17e-6 / 1.77e-6`, `M=16: 8.23e-6 / 9.06e-6 / 9.09e-7`.
  - `M=1 ne=8`: `0.0977 ms/layer` (`stream`) → **`0.0872 ms/layer` (`wpack`)** (was `0.1335` with `ksplit=4/2`).
  - `M=8 ne=45 cnt=2`: `0.7175 ms/layer` → **`0.4062 ms/layer` (1.77×)**.
  - `M=8 ne=45 all8`: `1.1092 ms/layer` → **`0.4805 ms/layer` (2.31×)**.

### 12.3 Exact A/B Results (`EXL3 2.0`, `EXPERT_USAGE=0`, `DXGI=1`, `0` spill / `0` disk / `0` cpu)

| Workload | Config | TTFT (ms) | Mean (tok/s) | Med (tok/s) | p10 (tok/s) | Peak (tok/s) | AL / notes | free VRAM | Peak RAM |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `q_fib_off.txt` AR (`M=1`, 64 tok) | `WPACK=0` (raw stream v2) | 354.4 | 75.21 | 77.94 | 75.79 | 79.63 | `moe_p1=6.425 ms` (1c159e8) | 1,651.2 MiB | 683.2 MiB |
| `q_fib_off.txt` AR (`M=1`, 64 tok) | `WPACK=1` v0 (`ksplit=4/2`) | 299.8 | 69.58 | 72.04 | 69.92 | 73.21 | `moe_p1=7.564 ms` | 1,651.0 MiB | 678.8 MiB |
| **`q_fib_off.txt` AR (`M=1`, 64 tok)** | **`WPACK=1` Tune 2 (`ksplit=2/1` + hoisted `asum`)** | **293.3** | **80.29** | **83.46** | **80.90** | **84.84** | **`moe_p1=5.686 ms` (-11.5%)** | — | 685.5 MiB |
| `q_fib_off.txt` DF K=7 `adp=1` (128 tok) | `WPACK=0` (raw stream v2) | 341.5 | 112.37 | 156.35 | 76.76 | 166.23 | rounds 18 / acc 86 (AL 5.778) | 1,188.2 MiB | 761.3 MiB |
| `q_fib_off.txt` DF K=7 `adp=1` (128 tok) | `WPACK=1` v0 (`ksplit=4/2`) | 300.4 | 128.55 | 166.65 | 86.42 | 198.58 | AL 5.778, `p50_ms=6.00` | 1,185.3 MiB | 771.2 MiB |
| `q_fib_off.txt` DF K=7 `adp=1` (128 tok) | `WPACK=1` Tune 1 (`ksplit=4/2` + hoisted `asum`) | 299.2 | 128.69 | 168.44 | 88.74 | **203.17** | `min_ms=4.92 ms`, 117 tok | — | 763.1 MiB |
| **`q_fib_off.txt` DF K=7 `adp=1` (128 tok)** | **`WPACK=1` Tune 2 (`ksplit=2/1` + hoisted `asum`)** | **273.2** | **128.49** | **168.58** | **85.62** | **196.35** | **`p50_ms=5.93 ms`, 103 tok** | — | 771.2 MiB |
| `b4k.txt` (3,798 tok, `PREFILL_PROFILE=1`) | `1c159e8` baseline (`stream`) | 4,783.3 | — | — | — | — | `794.0 tok/s`, `moe=3,378.8 ms` | 1,396.9 MiB | 703.6 MiB |
| **`b4k.txt` (3,798 tok, `PREFILL_PROFILE=1`)** | **`WPACK=1` Tune 2** | **3,140.7** | — | — | — | — | **`1,209.3 tok/s (+52.3%)`, `moe=1,668.3 ms` (2.03×), exact `COBALT-HERON-4827.`** | 1,310.5 MiB | 707.4 MiB |

- **Prefill breakdown (`b4k.txt` Tune 2, 3,797 tok, 8 chunks):** `wall=2990.06 emb=13.31 ple=94.25 gdn=833.88 qsa=328.40 moe=1668.26 (vram=1369.22 nonvram=0.00) sum=2938.10 ms`; `dup=0`, `disk_wb=0`.
- **128-tok `ndiff` cross-check (`q_fib_off.txt`):** `W0 AR vs W0 DF`, `W0 AR vs W1 AR`, `W0 DF vs W1 DF`, and `W1 AR vs W1 DF` all flip at char 100 between the two equivalent `fib` base cases (`'if n <= 1:'` vs `'if n == 0:'`). Both `WPACK=0` and `WPACK=1` exhibit the exact same pre-existing razor-thin logit tie (Test 16 confirms `max_abs_err <= 2.64e-6` vs `stream`).


---

## 13. Phase E Step B Checkpoint — `Glimpse v1` Integration & A/B vs `sagittarius-a` (Dec 29, 2026)

*Appended checkpoint on top of `937bb48` (`experimental`). All baseline rows above are preserved unmodified. `BATTLEMAGE_GLIMPSE=1` (or passing a directory with `config.json` containing `"xedraft_config"` + `model.safetensors` to `BATTLEMAGE_DFLASH_PATH`) selects `Glimpse v1`; default remains `sagittarius-a.gguf`.*

### 13.1 What Landed

- **Kernels (`battlemage-kernels/include/kernels.h`, `src/kernels_sycl.cpp`):**
  - `kernel_dflash_gconv_f32`: optional `inj_src` / `inj_gate` parameters implementing `side == 1 && p >= 1` elementwise-gate injection `inj_gate[c] * inj_src[(p-1)*H + c]`.
  - `kernel_dflash_top64_f32`: exact 2-stage per-row top-64 over compact vocab (`CHUNKS=32, KTOP=64, WG=128, CAND=2048, PER_THR=16`), **register-cached** fast path for both Stage 1 (`chunk_sz <= 16*WG`, covers `vocab <= 65,536`) and Stage 2 (zero global re-reads, zero `sm_v`/`sm_i` SLM arrays). Cut `rows=7, vocab=65536` latency from **`3.57 ms` → `0.2349 ms` (15.2× faster, bit-for-bit exact vs `std::partial_sort`)**.
  - `kernel_dflash_attn_f32`: optional `glimpse_window=true` matching `qwen4_dflash2.cl` (`c_lo = max(0, anchor_pos - window)`).
- **Token-observation plumbing (`qwen4_cpu.{h,cpp}`, `qwen4_gpu.{h,cpp}`, `runtime.cpp`):**
  - Added `dflash_observe_tokens` across `Qwen4LinearBackend` / `Qwen4CpuEngine` / `Qwen4GpuBackend` and wired `df_observed` in `runtime.cpp` to feed strictly committed tokens `[0 .. anchor_pos)` before `dflash_draft_tokens`.
- **`Glimpse v1` loader & graphed executor (`battlemage-runtime/src/xedraft_ar32.h`, `battlemage-runtime/src/qwen4_gpu.cpp`):**
  - Pure-CPU Apache-2.0 `xedraft_ar32.h` (`XeDraftHashSuffixRing` 16K O(1) trigram suffix-copy ring + `XeDraftAR32Weights` INT8 micro-decoder, fixed default ctor for C++20 aggregate reset).
  - On-demand `model.safetensors` header parser + loader `load_glimpse_gpu` (`target_layer_ids=[19,23,27,31,35]` → entering layers `[20,24,28,32,36]`, validates `dflash_vocab_map.i32`, gathers `65,536×2,048` `compact_lm_w` BMG-Q4 from `output.weight`, quantizes `fc.weight` + 5 layers to BMG-Q4, keeps sensitive `w_aconv_f16`/`w_fconv_f16`/`w_sel_h_f16` in FP16 via `kernel_linear_xmx_f16_f32`, defaults `use_w4a8=false` for W4A16-QAT, precomputes `slot_embed` rows `1..7`, loads 27 `ar_decoder.*` tensors + `prepare_i8(true)`).
  - Command-graph-safe ping-pong execution (`h_dev` / `h_alt_dev`, `DfDraftGraphSlot::is_glimpse`), compact `65,536`-row LM head + `top-64` + host `AR32` + normalized `out_q_sparse` for `T > 0`.
  - Reuses dynamic `query_dxgi_vram_mb` helper (no `dxgi.lib` link dependency).
- **`tests/test_qwen4.cpp`:** added **Test 17 (`test_glimpse_kernels_and_ar32`)**.

### 13.2 Verification & Audit

- **CPU build** (`build/`, `-Wall -Wextra -Werror`, incl. `xedraft_ar32.h`): **8/8 PASS**, `0` warnings (`1.97 s`).
- **SYCL AOT build** (`build-sycl-aot/`, `bmg-g21`): **all 17 tests PASS** (Tests 1–17), **`0`** spill warnings on new kernels.
- **Zero-FP64 audit** (`clang-offload-extract` on `build-sycl-aot/bin/battlemage.exe`): **`EXTRACTED_MODULES=15 FP64_MODULES=0`**.
- **Test 17 results:**
  - `[gconv inj_gate B=4 H=64] max_abs_err=0.0000`
  - `[exact top-64 rows=7 vocab=65536] EXACT bit-for-bit match (0.2349 ms)` (was `3.57 ms`)
  - `[AR32 + suffix ring] copy_tok=50 boosted (2.1157 > 0.1157)` (tie-recency + longer-match verified)
- **VRAM / RAM headroom:** `EXL3 2.0 W_pack` + `Glimpse v1` leaves **`1,032–1,368 MiB` free VRAM**, **`907–983 MiB` peak RAM**, **`0` spill / `0` disk / `0` cpu** across all 48 A/B runs.

### 13.3 Direct A/B Matrix — `sagittarius-a` (`W4A8=1`) vs `Glimpse v1` (`W4A16` + FP16 conv/sel) on `EXL3 2.0 W_pack`

*Config: `EXPERT_USAGE=0`, `DXGI=1`, `SPEC_MODE=4`, `SPEC_DRAFT_K=7`, `DFLASH_ADAPTIVE=1`, `LAYER_SHIFT=0`. `0.6m` = median of 3 seeds (`42, 43, 44`) with `--top-p 0.95 --top-k 20`. Source: `stepB_ab_results.json`.*

| Workload | Drafter | T | dtok | TTFT (ms) | Mean (tok/s) | Med (tok/s) | p10 (tok/s) | Peak (tok/s) | AL | r/a | free VRAM | Peak RAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| prose | `sag` | 0.0 | 319 | 353.2 | **62.19** | **79.95** | 30.76 | **166.70** | **2.127** | 150/169 | 1,162 | 828 |
| prose | `glimpse` | 0.0 | 319 | 325.2 | 52.24 | 66.10 | 27.85 | 128.66 | 1.969 | 162/157 | 1,368 | 960 |
| prose | `sag` | 0.6m | 319 | 313.6 | **53.88** | **70.59** | 27.87 | **139.76** | **1.981** | 161/158 | 1,452 | 848 |
| prose | `glimpse` | 0.6m | 319 | 311.0 | 46.05 | 53.77 | 23.99 | 115.89 | 1.838 | 173/145 | 1,238 | 983 |
| code | `sag` | 0.0 | 319 | 340.9 | **80.22** | 111.15 | 48.22 | 201.57 | 3.038 | 105/214 | 1,305 | 812 |
| code | `glimpse` | 0.0 | 319 | 343.2 | 74.65 | **112.97** | 38.01 | **204.78** | **3.097** | 103/216 | 1,201 | 958 |
| code | `sag` | 0.6m | 319 | 338.7 | **74.79** | **105.19** | 42.93 | **169.79** | **3.312** | 96/222 | 1,160 | 823 |
| code | `glimpse` | 0.6m | 319 | 360.5 | 65.18 | 92.77 | 37.66 | 163.88 | 3.067 | 104/215 | 1,140 | 977 |
| json | `sag` | 0.0 | 319 | 384.2 | **85.77** | **118.38** | 51.25 | **201.18** | **3.278** | 97/221 | 1,117 | 809 |
| json | `glimpse` | 0.0 | 319 | 369.2 | 74.54 | 107.52 | 42.06 | 197.73 | 3.158 | 101/218 | 1,118 | 946 |
| json | `sag` | 0.6m | 319 | 366.8 | **87.89** | **123.14** | 60.24 | 166.14 | 4.130 | 77/241 | 1,159 | 813 |
| json | `glimpse` | 0.6m | 319 | 375.2 | 85.48 | 118.48 | 43.14 | **166.42** | **4.370** | 73/246 | 1,123 | 956 |
| math | `sag` | 0.0 | 319 | 349.0 | **100.17** | **145.68** | 51.82 | 199.01 | 3.987 | 80/239 | 1,189 | 801 |
| math | `glimpse` | 0.0 | 319 | 349.4 | 92.27 | 142.84 | 47.32 | **200.38** | **4.077** | 78/240 | 1,127 | 949 |
| math | `sag` | 0.6m | 319 | 347.0 | **85.03** | **128.51** | 45.54 | 163.52 | 3.938 | 81/238 | 1,164 | 818 |
| math | `glimpse` | 0.6m | 319 | 346.8 | 83.49 | 121.78 | 43.45 | **167.66** | **4.143** | 77/242 | 1,116 | 958 |
| file_edit | `sag` | 0.0 | 319 | 787.1 | **97.44** | **131.26** | 61.76 | 183.21 | **4.253** | 75/244 | 1,129 | 821 |
| file_edit | `glimpse` | 0.0 | 319 | 791.5 | 90.85 | 122.02 | 46.39 | **204.74** | **4.253** | 75/244 | 1,113 | 961 |
| file_edit | `sag` | 0.6m | 319 | 792.9 | **86.90** | **117.89** | 46.18 | **157.41** | 4.197 | 76/243 | 1,155 | 839 |
| file_edit | `glimpse` | 0.6m | 319 | 795.6 | 80.77 | 108.08 | 50.75 | 156.59 | **4.253** | 75/244 | 1,032 | 975 |
| fib | `sag` | 0.0 | 103 | 299.6 | **129.31** | 168.45 | 87.05 | **199.28** | 5.778 | 18/86 | 1,239 | 772 |
| fib | `glimpse` | 0.0 | 103 | 299.3 | 128.09 | **181.33** | 72.86 | 195.35 | **6.118** | 17/87 | 1,125 | 907 |
| fib | `sag` | 0.6m | 103 | 295.7 | 103.91 | 142.12 | 74.70 | 160.81 | 5.200 | 20/84 | 1,226 | 785 |
| fib | `glimpse` | 0.6m | 106 | 305.7 | **113.40** | **149.98** | 78.96 | **166.16** | **5.900** | 18/89 | 1,121 | 928 |

- **Takeaway:** `Glimpse v1` beats `sagittarius-a` on **`AL` in 7/12 pairs** (notably `fib 0.6m` **`5.900 vs 5.200`**, `fib 0.0` **`6.118 vs 5.778`**, `json 0.6m` **`4.370 vs 4.130`**, `math 0.6m` **`4.143 vs 3.938`**) and peaks over **`200 tok/s`** on `code` (`204.78`), `file_edit` (`204.74`), and `math` (`200.38`). `sagittarius-a` (`W4A8=1`) still leads `prose` (`AL 2.127 vs 1.969`) and raw `mean` tok/s on most non-`fib` workloads because `Glimpse v1` runs `W4A16` + synchronous CPU `AR32` after `q.wait()` (both remain cleanly selectable via `BATTLEMAGE_GLIMPSE=0|1`).
- **Greedy parity note (`cold_code.txt` 160 tok, `cold_prose.txt` 160 tok):** `SAG vs GL` is **`EXACT MATCH` over 638 chars** on `cold_code.txt` (both flip identically vs `AR` at char 305 — same `M=1` vs `M=2..8` near-tie pattern as `q_fib_off.txt`). On `cold_prose.txt`, `AR vs GL` diverges at char 246 (`'historically 1–4'` vs `'typically 1 to 10'`), `AR vs SAG` at char 338.


---

## 14. Phase E Step C — Final Cold-Shot Matrix, 4-Tier Quality Gate, `104K` Recall, API Smoke & Readiness Verdict (Dec 29, 2026)

*Appended final Phase E verification on clean build **`023a82c`** (`experimental`, `EXL3 2.0 W_pack`, `EXPERT_USAGE=0`, `DXGI=1`, no pre-seeded `.bin`). All baseline rows in §1–§13 are preserved unmodified. CPU `8/8` (`-Wall -Wextra -Werror`, `0` warnings), SYCL AOT (`bmg-g21`) `17/17` (`0` new spill), zero-FP64 (`EXTRACTED_MODULES=15 FP64_MODULES=0`).*

### 14.1 TRUE Cold-Shot Sustained Matrix (`EXL3 2.0 W_pack`, `0` spill / `0` disk / `0` cpu / `h2d_wait=0`)

*`sag` = `sagittarius-a` (`W4A8=1`, `K=7`, `adp=1`). `glimpse` = `Glimpse v1` (`W4A16`, FP16 conv/sel, `K=7`, `adp=1`). `T=0.6` rows are medians of 3 seeds (`42, 43, 44`, `--top-p 0.95 --top-k 20`). `round_ms` = `total_decode_ms / spec_dflash_rounds` (includes adaptive width, draft, and verify). Both `post4k` (`b4k.txt`, `KV_Q8=1`) modes passed exact `COBALT-HERON-4827.` needle recall (`needle=OK`). Sources: `stepC_cold_matrix.json`, `stepB_ab_results.json`.*

| Workload | Mode | T | dtok | TTFT (ms) | Mean (tok/s) | Med (tok/s) | p10 (tok/s) | Peak (tok/s) | AL | `round_ms` | VRAM Hits | free VRAM | Peak RAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `prose` | `ar` | 0.0 | 319 | 313.9 | **81.18** | **82.10** | **78.92** | 84.98 | 1.000 | 12.32 | 24,320 | 1,601 | 703 |
| `prose` | `sag` | 0.0 | 319 | 353.2 | 62.19 | 79.95 | 30.76 | **166.70** | **2.127** | 34.20 | 260,160 | 1,162 | 828 |
| `prose` | `sag` | 0.6m | 319 | 313.6 | 53.88 | 70.59 | 27.87 | 139.76 | 1.981 | 36.77 | 263,040 | 1,452 | 848 |
| `prose` | `glimpse` | 0.0 | 319 | 325.2 | 52.24 | 66.10 | 27.85 | 128.66 | 1.969 | 37.69 | 257,280 | 1,368 | 960 |
| `prose` | `glimpse` | 0.6m | 319 | 311.0 | 46.05 | 53.77 | 23.99 | 115.89 | 1.838 | 40.04 | 266,880 | 1,238 | 983 |
| `code` | `ar` | 0.0 | 319 | 347.6 | **80.96** | 82.14 | **78.72** | 84.77 | 1.000 | 12.35 | 34,880 | 1,563 | 701 |
| `code` | `sag` | 0.0 | 319 | 340.9 | 80.22 | 111.15 | 48.22 | 201.57 | 3.038 | 37.87 | 246,080 | 1,305 | 812 |
| `code` | `sag` | 0.6m | 319 | 338.7 | 74.79 | 105.19 | 42.93 | 169.79 | **3.312** | 44.05 | 238,720 | 1,160 | 823 |
| `code` | `glimpse` | 0.0 | 319 | 343.2 | 74.65 | **112.97** | 38.01 | **204.78** | 3.097 | 41.49 | 241,280 | 1,201 | 958 |
| `code` | `glimpse` | 0.6m | 319 | 360.5 | 65.18 | 92.77 | 37.66 | 163.88 | 3.067 | 48.29 | 244,480 | 1,140 | 977 |
| `json` | `ar` | 0.0 | 319 | 365.2 | 80.01 | 80.15 | **77.08** | 84.39 | 1.000 | 12.50 | 42,560 | 1,562 | 699 |
| `json` | `sag` | 0.0 | 319 | 384.2 | 85.77 | 118.38 | 51.25 | **201.18** | 3.278 | 38.34 | 233,920 | 1,117 | 809 |
| `json` | `sag` | 0.6m | 319 | 366.8 | **87.89** | **123.14** | 60.24 | 166.14 | 4.130 | 47.13 | 222,720 | 1,159 | 813 |
| `json` | `glimpse` | 0.0 | 319 | 369.2 | 74.54 | 107.52 | 42.06 | 197.73 | 3.158 | 42.37 | 243,840 | 1,118 | 946 |
| `json` | `glimpse` | 0.6m | 319 | 375.2 | 85.48 | 118.48 | 43.14 | 166.42 | **4.370** | 50.64 | 214,080 | 1,123 | 956 |
| `math` | `ar` | 0.0 | 319 | 350.2 | 80.32 | 81.32 | **77.75** | 84.48 | 1.000 | 12.45 | 37,120 | 1,637 | 701 |
| `math` | `sag` | 0.0 | 319 | 349.0 | **100.17** | **145.68** | 51.82 | 199.01 | 3.987 | 39.81 | 212,480 | 1,189 | 801 |
| `math` | `sag` | 0.6m | 319 | 347.0 | 85.03 | 128.51 | 45.54 | 163.52 | 3.938 | 46.32 | 219,840 | 1,164 | 818 |
| `math` | `glimpse` | 0.0 | 319 | 349.4 | 92.27 | 142.84 | 47.32 | **200.38** | 4.077 | 44.32 | 214,720 | 1,127 | 949 |
| `math` | `glimpse` | 0.6m | 319 | 346.8 | 83.49 | 121.78 | 43.45 | 167.66 | **4.143** | 49.62 | 215,040 | 1,116 | 958 |
| `file_edit` | `ar` | 0.0 | 319 | 795.7 | 79.03 | 80.31 | **77.07** | 82.45 | 1.000 | 12.65 | 205,760 | 1,392 | 726 |
| `file_edit` | `sag` | 0.0 | 319 | 787.1 | **97.44** | **131.26** | 61.76 | 183.21 | **4.253** | 43.65 | 378,560 | 1,129 | 821 |
| `file_edit` | `sag` | 0.6m | 319 | 792.9 | 86.90 | 117.89 | 46.18 | 157.41 | 4.197 | 50.06 | 374,400 | 1,155 | 839 |
| `file_edit` | `glimpse` | 0.0 | 319 | 791.5 | 90.85 | 122.02 | 46.39 | **204.74** | **4.253** | 46.82 | 375,680 | 1,113 | 961 |
| `file_edit` | `glimpse` | 0.6m | 319 | 795.6 | 80.77 | 108.08 | 50.75 | 156.59 | **4.253** | 52.77 | 383,680 | 1,032 | 975 |
| `post4k` | `ar` | 0.0 | 79 | 3,077.0 | **65.90** | 67.63 | **65.96** | 68.83 | 1.000 | 15.17 | 1,215,360 | 1,340 | 709 |
| `post4k` | `sag` | 0.0 | 79 | 3,061.1 | 60.03 | **99.14** | 26.46 | 147.44 | 2.821 | 47.00 | 1,257,600 | 1,066 | 813 |
| `post4k` | `sag` | 0.6m | 79 | 3,074.4 | 39.97 | 47.74 | 20.58 | 90.19 | 1.927 | 48.21 | 1,272,960 | 1,054 | 834 |
| `post4k` | `glimpse` | 0.0 | 79 | 3,110.9 | 57.37 | 89.02 | 25.04 | **151.05** | **3.038** | 52.96 | 1,259,200 | 965 | 949 |
| `post4k` | `glimpse` | 0.6m | 79 | 3,096.0 | 39.48 | 55.67 | 17.55 | 98.22 | 2.257 | 57.17 | 1,274,240 | 903 | 975 |
| `fib` | `ar` | 0.0 | 104 | 296.3 | 81.02 | 83.47 | 80.24 | 84.86 | 1.000 | 12.34 | 17,280 | 1,680 | 688 |
| `fib` | `sag` | 0.0 | 103 | 299.6 | **129.31** | 168.45 | **87.05** | **199.28** | 5.778 | 44.25 | 57,920 | 1,239 | 772 |
| `fib` | `sag` | 0.6m | 103 | 295.7 | 103.91 | 142.12 | 74.70 | 160.81 | 5.200 | 49.80 | 62,400 | 1,226 | 785 |
| `fib` | `glimpse` | 0.0 | 103 | 299.3 | 128.09 | **181.33** | 72.86 | 195.35 | **6.118** | 47.30 | 57,920 | 1,125 | 907 |
| `fib` | `glimpse` | 0.6m | 106 | 305.7 | 113.40 | 149.98 | 78.96 | 166.16 | 5.900 | 51.92 | 59,840 | 1,121 | 928 |

- *Note on `[vprof M=8]`:* compiled behind `#ifdef BATTLEMAGE_DEBUG_TRACE` (disabled in release binary); paired baseline measurements remain in §11.3 (`moe_k` `54.6–61.0` v1 → `26.5–28.5 ms` v2) and `a2_t2_sub.log` (`M=1` `moe_p1=5.686 ms` Tune 2 vs `6.425 ms` raw stream).

### 14.2 Exact Verified Roofline Gap to `200+` Sustained Cold Prose (Arc B580, `456 GB/s`)

- **`EXL3 2.0` expert size:** `7,830.0 MiB / 10,240 = 783.0 KiB` (`0.7646 MiB/expert`).
- **`M=1` AR floor:** `40 × 8 × 783 KiB = 244.7 MiB` experts + `~968.9 MiB` dense/LM (excl. ~273 MiB embedding lookup) ≈ **`1,213.5 MiB`** → ideal `456 GB/s` **`2.79 ms` (`358 tok/s`)**, 70% BW **`3.99 ms` (`251 tok/s`)**. Measured `M=1` AR prose = **`12.32 ms` (`81.18 tok/s`, ~103 GB/s eff.)**.
- **`M=8` verify floor (`ne=45` unique experts/layer):** `40 × 45 × 783 KiB = 1,376.4 MiB` + `~968.9 MiB` dense/LM + `~210 MiB` drafter ≈ **`2,555.2 MiB`** → ideal `456 GB/s` **`5.88 ms`**, 70% BW **`8.39 ms`**. Measured `round_ms` = **`34.20–44.25 ms` (`sag`) / `37.69–47.30 ms` (`glimpse`)** — **`~4.1–5.3×` above the 70%-BW floor**.
- **Break-even & gap:** at `round_ms = 34.20 ms` vs `AR = 12.32 ms`, speculative break-even is **`AL > 2.78`**. Thus DFlash-2 wins on `code`, `json`, `math`, `file_edit`, `fib` (and peaks **`199–205 tok/s`**), while `AR` (`81.18 tok/s` sustained) leads cold `prose` (`AL = 2.127`). Reaching **`200+ tok/s` sustained cold prose** requires either `round_ms <= 10.63 ms` at `AL = 2.127` (**`3.22×` faster**, near the `8.39 ms` 70%-BW floor) or pairing a `~15–18 ms` round with `AL >= 3.0–3.6`.

### 14.3 Full 4-Tier Quality Gate (`EXPERT_USAGE=0`, `DXGI=1`, `SPEC_MODE=0`, clean non-thinking)

*Source: `quality_gate_4tier_report.json`. All 4 tiers emit the CLI `[Helper] ` prefix on stdout; JSON checks report both raw and `[Helper]`-stripped parse. All 4 tiers identified and fixed all 3 C++20 `Cache` bugs (manual inspection verified alternate phrasing like "consistent lock ordering" and "widen operands ... 64-bit arithmetic").*

| Tier | `mul` (`17*23=391`) | `is_prime` (`11/11`) | `json` (strict schema) | `cpp_debug` (3 bugs) | `prose64` vs `Q4` (LCP chars / words / pos%) |
|---|---|---|---|---|---|
| **`BMG-Q4`** | **PASS (`391`)** | **PASS (11/11)** | **PASS** (stripped `[Helper] `) | **PASS (3/3)** | ref (`390` chars / `55` words) |
| **`BMG-Q3` (`q3_2`)** | **PASS (`391`)** | **PASS (11/11)** | **PASS** (stripped `[Helper] `) | **PASS (3/3)** | `9/390` / `1/55` / `6.9%` |
| **`BMG-Q2`** | FAIL (`381`) | **PASS (11/11)** | **PASS** (stripped `[Helper] `) | **PASS (3/3)** | `12/390` / `2/55` / `9.1%` |
| **`EXL3 2.0 W_pack`** | **PASS (`391`)** | **PASS (11/11)** | **PASS** (stripped `[Helper] `) | **PASS (3/3)** | **`82/390` / `13/55` / `33.2%`** |

- **Verdict:** **`EXL3 2.0 W_pack` is the clear flagship 12 GB tier** — 100% VRAM-resident (`0` spill), **`8.6×` lower RAM** than `BMG-Q2`, passes **4/4** quality tasks (`391`, `11/11`, strict JSON, `3/3` C++20 bugs), and matches `BMG-Q4` **`3.6–4.8×` more closely** than `BMG-Q2` or `BMG-Q3` on `prose64`.

### 14.4 Non-Repetitive Real C++ Source-Code Prefill & `104K` Context Recall (`EXL3 2.0 W_pack`, `KV_Q8=1`)

*Source: `stepC_prefill_104k.json` (`PREFILL_PROFILE=1`, `SPEC_MODE=0`, `EXPERT_USAGE=0`). Both C++ dumps sliced from `battlemage-runtime/src/qwen4_gpu.cpp` and correctly answered `` `bm_getenv_cstr` `` (first function at line 46).*

| Workload | Prompt tok | TTFT (ms) | Prefill (tok/s) | Post dec (mean/med) | `moe` / `gdn` / `qsa` / `ple` (ms) | free VRAM | Peak RAM | Hits (`vram/spill/disk/cpu`) | Exact Answer / Needle |
|---|---:|---:|---:|---:|---|---:|---:|---|---|
| `src_dump_4k` | 4,547 | 4,184.9 | **1,086.5** | 52.22 / 64.16 | 2,097.5 / 1,032.4 / 479.9 / 411.2 | 1,128.9 MiB | 828.5 MiB | 1,455,040 / **0 / 0 / 0** | **PASS** (`` `bm_getenv_cstr` ``) |
| `src_dump_16k` | 18,300 | 21,410.8 | **854.7** | 42.12 / 47.53 | 8,010.0 / 3,859.3 / 8,527.8 / 662.8 | 1,282.8 MiB | 1,001.0 MiB | 5,856,000 / **0 / 0 / 0** | **PASS** (`` `bm_getenv_cstr` ``) |
| **`b96k_104k`** (`--ctx 104000`) | **104,383** | 231,071.7 | 451.7 | **25.39 / 26.01** | 43,764.3 / 21,693.8 / 163,039.6 / 975.9 | **365.8 MiB** | **693.5 MiB** | 33,402,560 / **0 / 0 / 0** | **EXACT `OBSIDIAN-LYNX-9642.`** |

- **`104K` headroom note:** `EXL3 2.0 W_pack` drops `104K` peak host RAM from `5,974.2 MiB` (`BMG-Q2`) to **`693.5 MiB` (8.6× lower)** and raises free VRAM from `265.75` to **`365.8 MiB`** (`10,984.1 / 11,349.9 MiB`), zero paging cliff. `qsa_ms = 163.0 s` (`qsa_topk = 63.2 s`, `qsa_attn = 97.9 s`) is 70.6% of `104K` prefill time due to O(L²) scaling.

### 14.5 Extended Loopback `127.0.0.1` OpenAI SSE API Smoke Test (All 3 Modes, `EXL3 2.0 W_pack`)

*Source: `smoke_api_stepC.json` (port `18080`, `EXPERT_USAGE=0`, `DXGI=1`, `QSA_KV_Q8=1`).*

| Mode | `/v1/models` | `/v1/plan` | SSE `stream=true` | `response_format: json_object` | `thinking_budget: 8` | `tool_loop_guard: 3` | Clean Exit |
|---|---|---|---|---|---|---|---|
| **`AR` (`SPEC_MODE=0`)** | 200 OK | 200 OK | 200 OK (`33` chunks, `[DONE]`) | **PASS** `{"status":"ok","engine":"battlemage"}` | **PASS** (`fr=length`) | **PASS** (`fr=tool_loop_guard`) | **PASS** |
| **`sagittarius-a` (`SPEC_MODE=4`)** | 200 OK | 200 OK | 200 OK (`33` chunks, `[DONE]`) | **PASS** `{"status":"ok","engine":"battlemage"}` | **PASS** (`fr=length`) | **PASS** (`fr=tool_loop_guard`) | **PASS** |
| **`Glimpse v1` (`GLIMPSE=1`)** | 200 OK | 200 OK | 200 OK (`33` chunks, `[DONE]`) | **PASS** `{"status":"ok","engine":"battlemage"}` | **PASS** (`fr=length`) | **PASS** (`fr=tool_loop_guard`) | **PASS** |

### 14.6 Qwen4 Readiness Verdict for the Agent Harness

- **YES — Qwen4 is cleared for the agent harness (Phase 2).** Clean `EXL3 2.0 W_pack` flagship tier: 100% VRAM-resident (`0` spill / `0` disk / `0` cpu), `<1 GiB` host RAM even at `104K`, `4/4` quality gate PASS (matching `BMG-Q4` closely), `104,383`-tok exact needle recall, `1,086.5 tok/s` real C++ dump prefill (`1,209.3 tok/s` `b4k.txt`), `129–205 tok/s` speculative structured/code decode (`81 tok/s` sustained cold AR prose), and 100% passing loopback OpenAI SSE API (`json_object`, `thinking_budget`, `tool_loop_guard`) across all 3 decode modes.



---

## 15. Stage 4–6 Excavation Integrations, Locked Before/After vs Rivals & Qwen4 v1.0 Final Sign-Off

*All runs on Intel Arc B580 (`bmg-g21`, 12 GB VRAM / 456 GB/s GDDR6), Windows 11 SYCL oneAPI 2026.3, `EXL3 2.0 W_pack`, `EXPERT_USAGE=0`, `DXGI=1`, `QSA_KV_Q8=1`, `HC_FUSED_BATCH=1`, `LM_FUSED_ARGMAX=1`, `QSA_SPARSE_PREFILL=1` (`MIN_CTX=8192`), **`0` spill / `0` disk / `0` cpu** across every row. See [`docs/excavation-audit.md`](excavation-audit.md) for full Stage 1–4 engineering receipts.*

### 15.1 Locked Cold-Shot Before (`59ac02f`) vs After vs Public B580 Rivals

| Workload | `T` | `59ac02f` AR | `59ac02f` Best Spec | **After `AR`** | **After `hyb3`** (mean / med / peak, AL) | **After `sag`** (mean / med / peak, AL) | **After `glimpse`** (mean / med / peak, AL) | **`ArcAngel`** B580 `Q4` / `Q2` | **`xe-serve`** B580 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`prose` (319)** | `0.0` | 81.18 | 62.19 (`sag`) | **82.20** | **82.52** / 83.24 / **158.59** (2.19)† | 65.91 / 79.25 / 163.87 (1.98) | 57.80 / 65.64 / 139.61 (1.98) | **81** / 92 | 83.0 serial |
| **`code` (319)** | `0.0` | 80.96 | 80.22 (`sag`) | **82.25** | **104.38** / **152.16** / 164.52 (2.68) | 86.47 / 127.14 / 208.96 (3.01) | 80.82 / 124.80 / **215.05** (3.16) | **101** / 118 | 108–120 MTP |
| **`json` (319)** | `0.0` | 80.01 | 85.77 (`sag`) | **82.09** | **122.85** / 150.62 / **236.41** (3.36) | 114.60 / **168.20** / 212.73 (**4.56**) | 111.37 / 152.21 / 216.61 (**4.56**) | — | — |
| **`math` (319)** | `0.0` | 80.32 | 100.17 (`sag`) | **82.18** | 110.33 / 153.68 / 202.08 (2.98) | **116.32** / **167.17** / 223.66 (**4.37**) | 103.68 / 153.77 / **225.97** (4.18) | — | — |
| **`file_edit` (319)** | `0.0` | 79.03 | 97.44 (`sag`) | **80.83** | **129.25** / **151.40** / **236.71** (3.67) | 99.21 / 142.01 / 199.80 (3.89) | 93.39 / 129.33 / 219.32 (**4.04**) | 145 / 164 | — |
| **`post4k` (79)** | `0.0` | 65.90 | 60.03 (`sag`) | **66.83** | **91.37** / **117.23** / **189.99** (**3.44**) | 62.74 / 94.41 / 156.53 (2.79) | 63.24 / 98.56 / 160.97 (3.16) | — | — |
| **`fib` (103–117)** | `0.0` | 81.02 | 129.31 (`sag`) | **82.64** | 131.55 / 153.31 / 163.43 (3.58) | 137.08 / 195.05 / 205.55 (5.78) | **141.63** / **201.18** / **217.26** (**6.12**) | — | — |

† *In isolated Stage 4.3 A/B (`stage4_ab_mid.json`), pure `MTP K=3` (`HC+LM` fused) reached **`87.29` mean / `113.81` med / `157.14` peak (`AL=2.34`)** on cold `prose`.*

#### Sampled `T=0.6` (`n=3` medians, seeds `42,43,44`, `--top-p 0.95 --top-k 20`)

| Workload | `hyb3` (mean / med / peak, AL) | `sag` (mean / med / peak, AL) | `glimpse` (mean / med / peak, AL) |
|---|---|---|---|
| `prose` (319) | **66.95** / **88.38** / 122.05 (**2.21**) | 61.58 / 78.93 / **146.59** (2.11) | 51.77 / 65.60 / 122.25 (1.93) |
| `code` (319) | **80.93** / **115.18** / 140.77 (2.64) | 76.28 / 106.81 / 169.42 (2.95) | 77.09 / 111.49 / **176.71** (**3.50**) |
| `json` (319) | **89.81** / 112.47 / **177.07** (3.25) | — | — |
| `math` (319) | **89.82** / 112.97 / **156.98** (3.01) | — | — |
| `file_edit` (319) | **98.64** / 114.80 / **173.20** (3.47) | 90.78 / 121.01 / 163.70 (4.18) | 86.42 / **121.57** / 165.24 (**4.31**) |
| `post4k` (79) | **58.49** / **70.17** / **125.42** (**2.47**) | — | — |
| `fib` (103–117) | **102.37** / **114.23** / **118.43** (**3.75**) | — | — |

- *Host RAM:* `AR` `690–727 MiB`, `hyb3` `697–756 MiB`, `sag` `767–835 MiB`, `glimpse` `910–965 MiB` (vs `ArcAngel`'s `32–48 GB` RAM + `11.5 GB` n-gram table!).
- *Competitive highlights (`T=0`, `<1 GiB` RAM):* Battlemage **`hyb3` beats `ArcAngel` B580 `Q4`** on **prefill (`1,133.9` real C++ / `1,258.7` `b4k` vs `1,056`)**, **short/prose (`82.52–87.29` vs `81`)**, and **code (`104.38` mean / `152.16` med vs `101`)**, and beats `ArcAngel Q4` `145` on `file_edit` **median (`151.40`) & peak (`236.71`)** (`129.25` sustained mean vs `145`). It also matches/exceeds **`xe-serve` B580 `83.0` serial** on `prose` (`82.52–87.29`) and hits `104.38–141.63` sustained / `215–236.7` peak across structured tasks.

### 15.2 Prefill Before vs After (`Stage 4.6` Compact-List Sparse QSA + `8192`-tok Crossover)

| Workload | Prompt tok | `59ac02f` TTFT (tok/s) | **After TTFT / `tok/s`** | `59ac02f` `qsa` (`topk` / `attn`) | **After `qsa` (`topk` / `attn`)** | Peak RAM | Exact Answer / Needle |
|---|---:|---:|---:|---:|---:|---:|---|
| **`src_dump_4k`** | 4,547 | 4,184.9 ms (1,086.5) | **4,010.0 ms (1,133.9)** | 479.9 ms (66.9 / 307.1) | **452.0 ms** (64.1 / 290.1) | 830.2 MiB | **PASS** |
| **`b4k`** | 3,798 | 3,140.7 ms (1,209.3) | **3,017.4 ms (1,258.7)** | — | **328.0 ms** (40.3 / 207.0) | 709.3 MiB | **EXACT `COBALT-HERON-4827.`** |
| **`src_dump_16k`** | 18,300 | 21,410.8 ms (854.7) | **18,145.8 ms (1,008.5)** | 8,527.8 ms (1,762.3 / 6,426.5) | **5,088.3 ms** (541.6 / 4,212.1) | 1,003.4 MiB | **PASS** |
| **`b96k_104k`** (`--ctx 104000`) | **104,383** | 231,071.7 ms (451.7) | **122,655.2 ms (851.0)** (**1.88×**) | 163,039.6 ms (63,219.8 / 97,932.4) | **54,753.2 ms** (**15,684.9 / 37,216.1**) | **695.8 MiB** | **EXACT `OBSIDIAN-LYNX-9642.`** |

- *Unmasked `sp=1` ablation (before `8192` crossover):* `src_dump_4k` regressed to `989.6 tok/s` (`qsa_attn=860.4 ms`), `b4k` to `1,092.4 tok/s` (`622.4 ms`), while `src_dump_16k` improved to `957.0 tok/s` (`19,123.2 ms` vs `21,663.5 ms` `sp=0`). Adding per-subtile `(spos + smc) > 8192` keeps dense XMX below 8K and switches to sparse-list INT8 FlashAttention above 8K — winning at every context length!

### 15.3 Greedy Parity Bisect Note (`stage5_parity_bisect.json`)

- Over 319-tok greedy traces, all three speculators (`hyb3`, `sag`, `glimpse`) agreed identically with each other on `prose` (char `263`) and `file_edit` (char `525`), and bisecting `BATTLEMAGE_HC_FUSED_BATCH=0` / `BATTLEMAGE_LM_FUSED_ARGMAX=0` showed the divergence vs `AR` (`file_edit` char `449` identical across `off`/`hc`/`lm`; `prose` `lcp=423` off, `286` `MSS` vs `mSS` near-tie `hc`, `338` `lm`) is pre-existing `M=1` vs `M>1` batched verify floating-point reduction order (`GDN` `1.3e-5`, `EXL3 W_pack` `2.6e-6`, plus `HC_FUSED_BATCH=1`'s FP16 SLM intermediate `0.0016–0.0047`, reversible via `BATTLEMAGE_HC_FUSED_BATCH=0`). All 4 API modes produce byte-identical outputs on short traces and all unit parity checks (Tests 1–19) pass.

### 15.4 Final 4-Tier Quality Gate (`tools/main.cpp` `[Helper]` Prefix Fixed, `helper_prefix=False`)

| Tier | `mul` (`17*23=391`) | `is_prime` (`11/11`) | `json` (**RAW, zero strip**) | `cpp_debug` (3 bugs) | `prose64` vs `Q4` (LCP chars / words / pos%) |
|---|---|---|---|---|---|
| **`BMG-Q4`** | **PASS (`391`)** | FAIL (`4→True`)† | **PASS** (`helper_prefix=False`) | **PASS (3/3)** | ref (`370` chars / `52` words) |
| **`BMG-Q3` (`q3_2`)** | **PASS (`391`)** | **PASS (11/11)** | **PASS** (`helper_prefix=False`) | **PASS (3/3)** | `0/370` / `0/52` / `4.4%` |
| **`BMG-Q2`** | FAIL (`381`) | **PASS (11/11)** | **PASS** (`helper_prefix=False`) | **PASS (3/3)** | `3/370` / `1/52` / `5.7%` |
| **`EXL3 2.0 W_pack`** | **PASS (`391`)** | **PASS (11/11)** | **PASS** (`helper_prefix=False`) | **PASS (3/3)** | **`73/370` / `12/52` / `31.1%`** |

† *`BMG-Q4` omitted `if n % 2 == 0: return False` on this run (cold/mixed-tier streaming variance); `EXL3 2.0 W_pack` is 100% VRAM-resident and deterministically passes **4/4**.*

### 15.5 Final 4-Mode Loopback `127.0.0.1` OpenAI SSE API Smoke (`smoke_api_stage6.json`)

| Mode | `/v1/models` | `/v1/plan` | SSE `stream=true` | `response_format: json_object` | `thinking_budget: 8` | `tool_loop_guard: 3` | Clean Exit |
|---|---|---|---|---|---|---|---|
| **`AR` (`SPEC_MODE=0`)** | 200 OK | 200 OK | PASS (`33` chunks, `[DONE]`) | **PASS** `{"status":"ok","engine":"battlemage"}` | **PASS** (`fr=length`) | **PASS** (`fr=tool_loop_guard`) | **PASS** |
| **`Hybrid-Copy-MTP3` (`SPEC_MODE=3`)** | 200 OK | 200 OK | PASS (`33` chunks, `[DONE]`) | **PASS** `{"status":"ok","engine":"battlemage"}` | **PASS** (`fr=length`) | **PASS** (`fr=tool_loop_guard`) | **PASS** |
| **`sagittarius-a` (`SPEC_MODE=4`)** | 200 OK | 200 OK | PASS (`33` chunks, `[DONE]`) | **PASS** `{"status":"ok","engine":"battlemage"}` | **PASS** (`fr=length`) | **PASS** (`fr=tool_loop_guard`) | **PASS** |
| **`Glimpse-v1` (`GLIMPSE=1`)** | 200 OK | 200 OK | PASS (`33` chunks, `[DONE]`) | **PASS** `{"status":"ok","engine":"battlemage"}` | **PASS** (`fr=length`) | **PASS** (`fr=tool_loop_guard`) | **PASS** |

### 15.6 Build, Test & Audit Sign-Off

- **CPU (`build/`, `-Wall -Wextra -Werror`, `0` warnings):** **8/8 PASS** (`1.95 s`, incl. Test 18a `CopySuffixDrafter`).
- **SYCL AOT (`build-sycl-aot/`, `bmg-g21`):** **Tests 1–19 ALL PASS** (`0` unused-variable warnings left in `qwen4_gpu.cpp`; `0` new `ocloc` spill warnings; only 3 Windows SDK `WINAPI` macro notices).
- **Zero-FP64 offload audit:** `clang-offload-extract` extracted **15 modules → `FP64_MODULES=0`**.
- **CLI UX:** `--raw` flag added, stray `[Helper] ` removed in non-chat mode, `--plan` / `--bench-json` expose all Stage 4 flags.
- **Final Verdict:** **Qwen4 v1.0.5 is complete and cleared for the agent harness (Phase 2).**

---

## 16. Post-v1.0.5 Ops: Qwen4 Heretic-v3 Default, BowandArrow, and Command-Graph UAF Fix

### 16.1 Qwen4 Heretic-v3 Bake & A/B vs OG (`BowandArrow`, Dec 2026)

- **Source:** `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF` (`UD-Q4_K_XL`; shard 1 `24,719,106,144` B SHA-256 `527d0266c8b935641a1b0980345493968fd27f6e965b02260b4616108912f702`, shard 2 `11,520,258,240` B SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` — bit-identical to OG shard 2). `arch=qwen4exp`, `n_tensors=911`, `blk.40` MTP = `30` tensors, `0/40` routed experts modified (`min_expert_cosine=0.996508`).
- **Baked with `F:\Programming\BowandArrow`:** fresh `8,210,350,144` B `BMGEWP01` `qwen4-experts-wpack.bmgexl3` (`22.1 s`), `qwen4-resident.bmgq4` (`1,241.9 MiB`, fingerprint `0xd1ee5e35c179ce4a` vs OG `0x6e42845fbc1342e3`), `qwen4-mtp-res.bmgq4` (`28.6 MiB`), `qwen4-mtp-experts.bmgq4` (`432.0 MiB`), `12/12` SHA-256 manifest verified.
- **A/B comparison (`ab_report.json`):** load `5,793 ms` vs `6,283 ms`; `prose_256` `91.16` vs `81.46 tok/s`; `code_256` `120.92` vs `118.87 tok/s`; `code_is_prime` `11/11` PASS (`124.88 tok/s`), `strict_json` `exact_strict` PASS (`124.32 tok/s`), `math_17x23` `391` PASS; `10,240/10,240` experts in VRAM, `0` spill/disk/cpu.
- **OG Qwen4 archived (NOT deleted):** moved intact to `models/archive/qwen4-og/` (`32` files, `109,390,157,421` B, `archive-manifest.json`) and excluded from model discovery (`discover_local_models` skips `archive/`).

### 16.2 Command-Graph UAF Fix (`qwen4_gpu.cpp`)

- Long multi-turn `battlemage_capi.dll` sessions at `ctx=16384` with `SPEC_MODE=3` + `GRAPH=1` intermittently crashed inside `ze_intel_gpu64.dll+0x39b62d` (`0xc0000005`) when buffer or scratch growth reallocated USM buffers (`Buffer` frees immediately in `sycl::free`) and called `clear_graphs()` without first waiting on the SYCL queue.
- **Fix:** `clear_graphs()` now waits on `get_sycl_queue()` whenever any graph/recording is active; all `grow_hc` / `grow_buf` / `prefill_chunk_begin` / `verify` / `ensure_sycl_scratch_capacity` reallocation sites now call `clear_graphs()` **before** allocating the replacement `Buffer`.
- **Docs & onboarding:** see [`README.md`](../README.md), [`docs/ARCHITECTURE.md`](ARCHITECTURE.md), and parked NemoChonk work under [`labs/nemochonk/`](../labs/nemochonk/README.md).

---

## 17. v1.1 Upgrade — B580 Prefill, QSA Sparse FlashDecode, W_pack 32-col, Zero-D2H Top-64 & Wide Copy-Verify (Dec 30–31, 2026)

*Target: Intel Arc B580 (`bmg-g21`, 12 GB VRAM, 456 GB/s GDDR6), Windows 11, `<1 GiB` host RAM (16 GB ceiling), `EXL3 2.0 W_pack` (`Qwen4-35B-A3B-Uncensored-Heretic-v3`), `EXPERT_USAGE=0`, `DXGI=1`, `QSA_KV_Q8=1`, `0` spill / `0` disk / `0` CPU misses. Starting baseline: `6c3a093`. All 5 phases committed cleanly on `experimental` through `b04326c`.*

### 17.1 Phase-by-Phase Engineering Summary

| Phase / Commit | What Landed | Key Verified Impact |
|---|---|---|
| **Phase 1** (`928f78a`) | Fused on-the-fly `BM=32 × BN=32` ESIMD EXL3→XMX prefill (`kernel_exl3_pref_gu_fused32_wpack_f32`, `kernel_exl3_pref_down_fused32_wpack_f32`, `grf_size<256>`, zero `w_f16` buffer), vectorized zero-atomic SLM `asum` (`kernel_exl3_pref_xrot_asum_f16`, `kernel_exl3_pref_swiglu_dprep_asum_f16`), vectorized `strip_post_f16` / `full_reduce_hc_f32`, default `lm_max_tokens=4096` (`<=32K`). Test 20 (`cos=1.0000 max_abs_err=0.0000`). | `pp_b4k`: `1,158.2 → 1,587.4 tok/s` (**+37.1%**, `moe vram: 1,791→643 ms`, **2.78×**); `pp_src16k`: `987.4 → 1,291.8 tok/s` (**+30.8%**, `moe vram: 6,104→2,059 ms`, **2.96×**). |
| **Phase 2** (`c37837c`) | QSA FP16 `idx_pool` (`kernel_qsa_prep_norm_pool_f16`, `kernel_qsa_pool_batch_pool_f16`), 2-stage graph-safe `kernel_qsa_index_topk_list_ex`, split-KV `kernel_qsa_attention_sparse_list_flash_q8`, optional `tile8_union` (`default=0`), `kernel_qsa_list_to_mask` (`<8K` dense FlashAttn), **latent self-token fix** (`\|\| c == pp`) in sparse-list kernels, adaptive `max_batch_rows` (`2048` if `N<=2048` else `8192`) + `release_exl3_prefill_scratch()`. Test 21 (`max_abs_err=0.0000`). | `topk`: `75.7 → 19.5 ms` (**3.89× faster**); post-16K decode **+27.4%** (`46.09 → 58.70 mean`); post-4K decode `57.09 → 60.41 mean`. |
| **Phase 3** (`8edeba2`) | `exl3_wpack_gemm_rows32_esimd<RC>` + `Exl3WpackGu32Kernel`/`Exl3WpackDown32Kernel` (`WG=16`, `grf_size<128>`) with auto-gate `BATTLEMAGE_EXL3_WPACK_32COL=1` (`M_z >= 3` → 32-col, `M_z <= 2` → 16-col) + zero-atomic SLM reductions in `kernel_moe_exl3_wpack_hc_f16`. Test 22 (`cos=1.0000 max_abs_err=0.0000`). | Test 16 `M=8 all8`: `0.5155 → 0.4319 ms/layer` (**−16.2%**); verify workloads **+2.4–3.5%** while preserving `M=1` AR (+2.0–2.2% vs forced 32-col). |
| **Phase 4** (`40c0d69`) | W4A8 top-64 Zero-D2H LM head (`kernel_linear_q4_w4a8_top64_f16`, `4 KiB` vs `7.78 MiB` D2H), `M=1` HC fusion flag (`BATTLEMAGE_HC_FUSED_M1=0`, regressed `M=1` AR in A/B), vectorized `half8` GDN batch kernel (`S==128`, `16B` coalesced load/store, `BATTLEMAGE_GDN_VEC_BATCH=1`). Test 23 (top-64 bit-exact, GDN `1–2 FP16 ULPs`). | `prose_hyb3_t0`: `74.28/77.16 → 80.88/114.48/164.8 peak`; `code_hyb3_t0`: `113.46/151.07 → 126.64/156.72/244.17 peak`. |
| **Phase 5** (`b04326c`) | `CopySuffixDrafter` wide clamp (`1..31`, `ctx[16+1+31]`, default `max_draft=7`), zero-extra-GDN-VRAM **8-slot ping-pong + stride-checkpoint wide copy-verify** (`cp_m = {-1, (c*M)/5-1, M-1}`, max replay gap `<=6` via graphed `M<=8`), Phase-1 `fused32` MoE across all `M` tokens (`BATTLEMAGE_WIDE_VERIFY_FUSED32=1`), chunk-of-8 fallback & LM head, `qwen4_cpu.cpp` guard raised `>8 → >32`. Test 24a/24b green. | A/B showed graphed `M<=8` (`COPY_WIDE=0`) beat eager wide verify (`file_edit T=0`: `91.02` vs `82.83`/`82.71`; clean VRAM spot-check: **`97.16` vs `88.09`**), so `BATTLEMAGE_SPEC_COPY_WIDE` is locked **opt-in (`default=0`)**. Inside wide mode, `fused32` beat `chunk8` by ~2%. |

### 17.2 Final Clean-VRAM `v1.1` Verification Matrix (`b04326c`, `budget=11,047–11,350 MiB`, `0/0/0` misses)

#### Prefill, Recall & Post-Prefill Decode
| Workload | Tokens | `6c3a093` TTFT / `tok/s` | **`v1.1` TTFT / `tok/s`** | `moe` (vram) | `qsa` (topk / attn) | Post-Prefill AR Decode (mean / med / peak) | Peak RAM | Free VRAM | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `pp_b4k` | 4,879 | `4,212.6 ms` / 1,158.2 | **`3,042.8 ms` / 1,603.4** (+38.4%) | 1,087.0 (648.8) | 456.8 (26.8 / 329.1) | **65.61 / 73.93 / 75.30** | 736.3 MiB | 1,459.3 MiB | **`COBALT-HERON-4827.`** |
| `pp_src16k` | 16,522 | `16,732.6 ms` / 987.4 | **`12,459.7 ms` / 1,326.0** (+34.3%) | 3,478.0 (2,046.0) | 4,176.7 (208.6 / 3,662.4) | **63.47 / 68.39 / 71.62** | 1,023.1 MiB | 1,351.3 MiB | **`bm_getenv_cstr`** |
| `pp_104k` (`prof=1`) | 103,809 | `125,057.5 ms` / 830.1 | **`100,544.4 ms` / 1,032.5** (+24.4%) | 22,471.7 (13,587.1) | 53,813.8 (14,869.3 / 37,092.7) | **35.15 / 37.08 / 46.83** (+43.1% med) | 737.4 MiB | 439.2 MiB | **`OBSIDIAN-LYNX-9642`** |
| `pp_104k` (`prof=0`) | 103,809 | — | **`99,115.9 ms` / 1,047.3** (+26.2%) | — | — | **36.7** (23 tok) | 737.4 MiB | — | **verbatim `OBSIDIAN-LYNX-9642`** |

#### Cold-Shot Decode Matrix (`tokens=256`, `ctx=4096`, `T=0` & 3-seed `T=0.6` medians on seeds `42, 123, 777`)
| Workload | `6c3a093` AR (`T=0`) | `6c3a093` `hyb3` (`T=0`) | **`v1.1` AR (`T=0`)** | **`v1.1` `hyb3` (`T=0`)** (mean / med / peak, `al`) | **`v1.1` `hyb3` (`T=0.6` 3-seed med)** (mean / med / peak, `al`) | Peak RAM | Free VRAM |
|---|---:|---:|---:|---|---|---:|---:|
| `prose` | 79.96 / 80.94 | 74.12 / 79.72 / 162.63 (0.324) | **81.45 / 82.22 / 83.92** | **86.10 / 122.62 / 175.96** (0.370) | **60.62 / 63.70 / 125.80** (0.316) | 702–755 MiB | 1,132–1,790 MiB |
| `code` | 82.02 / 82.71 | 116.62 / 151.11 / 206.93 (0.671) | 81.64 / 82.68 / 83.60 | **135.11 / 167.29 / 258.95** (0.699) | **99.29 / 122.88 / 187.56** (0.686) | 700–751 MiB | 1,191–1,780 MiB |
| `json` | 81.98 / 83.03 | 109.83 / 151.97 / 230.04 (0.578) | 81.87 / 82.82 / 83.67 | **110.96 / 164.62 / 257.15** (0.528) | **92.98 / 120.36 / 193.91** (0.570) | 698–772 MiB | 1,143–1,889 MiB |
| `file_edit` | 76.50 / 77.58 | 135.23 / 168.00 / 205.70 (0.776) | **80.09 / 80.51 / 82.85** | 97.16 / 122.88 / **250.80** (0.496) | **92.91 / 118.28 / 188.06** (0.611; `s777`: **112.55 / 142.23**, 0.780) | 768–839 MiB | 830–1,469 MiB |
| `file_edit` (`WIDE=1, K=15`) | — | — | — | 88.09 / 116.35 / 250.85 (0.454) | — | 799 MiB | 828 MiB |

### 17.3 Final Quality, API & Build Audit

- **CPU build** (`build-cpu/`, `-Wall -Wextra -Werror`): **8/8 PASS** (`2.15 s`, `0` warnings).
- **SYCL AOT build** (`build-sycl-aot/`, `bmg-g21`, oneAPI 2026.3): **10/10 PASS** (`7.17 s`, Tests 1–24), **`0`** new `ocloc` spill/VLD/scratch warnings.
- **FP64 offload audit** (`clang-offload-extract.exe` on `build-sycl-aot/bin/battlemage.exe`): **`EXTRACTED_IMAGES=17, FP64_MODULES=0`**.
- **Quality gate (`4/4`):** `17*23=391` PASS (`hyb3` & `AR`), `is_prime` **`11/11`** executed in Python, raw strict JSON PASS (zero markdown fences), C++20 3-bug debug PASS (dangling `string_view`, off-by-one `i <= v.size()`, non-virtual `Base` destructor / signed `int` overflow; `GDN_VEC_BATCH=1` vs `0` byte-identical).
- **Loopback OpenAI SSE API (`127.0.0.1:18080`):** `SPEC_MODE=0` & `SPEC_MODE=3` both `200 OK` (`/v1/models`, `/v1/plan`), `33` SSE chunks + `[DONE]`, byte-identical output.
- **New `v1.1` env flags (defaults):** `BATTLEMAGE_EXL3_PREF_FUSED32=1`, `BATTLEMAGE_EXL3_PREF_L2STRIP=1`, `BATTLEMAGE_EXL3_PREF_BATCH_ROWS` (auto `2048` if `N<=2048` else `8192`), `BATTLEMAGE_PREFILL_LM_MAX_TOKENS` (auto `4096` if `<=32K` else `2048`), `BATTLEMAGE_EXL3_STRIP_PROF=0`, `BATTLEMAGE_QSA_SPARSE_DECODE=1`, `BATTLEMAGE_QSA_IDX_FP16=1`, `BATTLEMAGE_QSA_TILE8_UNION=0`, `BATTLEMAGE_EXL3_WPACK_32COL=1` (`1`=auto `M>=3`, `0`=16-col, `2`=32-col), `BATTLEMAGE_EXL3_KSPLIT_GU`/`_D` (auto), `BATTLEMAGE_LM_FUSED_TOP64=1`, `BATTLEMAGE_HC_FUSED_M1=0`, `BATTLEMAGE_GDN_VEC_BATCH=1`, `BATTLEMAGE_SPEC_COPY_WIDE=0` (opt-in `1`), `BATTLEMAGE_SPEC_COPY_MAX_K=31`, `BATTLEMAGE_WIDE_VERIFY_FUSED32=1`.
