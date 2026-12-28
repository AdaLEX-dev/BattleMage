# Qwen4-35B-A3B Roadmap & Verified State

> **Hardware:** Intel Arc B580 (12 GB VRAM, `bmg-g21`), 16.65 GiB host RAM (16 GB ceiling), 1 TB Micron 2550 NVMe, Windows 11.
> **Live site:** <https://foccidant.pages.dev/sites/Battlemage/> · **Repo:** Fortress Occidant HQ (`experimental`).
> **Current state:** `v0.9.8` verified (commit `66e4ffc`, `build-sycl-aot`).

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

### 2.3 Competitive Reference (`ArcAngel` Arc B580 `UD-Q4_K_XL`)

| Metric | ArcAngel | Battlemage best | Status |
|---|---:|---:|---|
| Prefill tok/s | 1,056.0 | **1,183.6** (best) / 1,166.8 (final) | **Beaten (+12.1% / +10.5%)** |
| Code decode tok/s | 101.0 | 124.41 (plain AR) / TBD (code) | **Beaten (+23.2% on AR)** — verify structured code in Item 5 |
| File-edit decode (Q4 KV) | 145 tok/s | TBD | Target for Phase D (`v1.0.5`) |
| File-edit decode (Q2 KV) | 164 tok/s | TBD | Target for Phase D (`v1.0.5`) |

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
- [ ] **DXGI-queried headroom + optional tiered `BMG-Q3` arena:** replace fixed 5,280 `BMG-Q4` slots (8,704 MiB budget; only 146–236 MiB free VRAM warm 4K) with DXGI `QueryVideoMemoryInfo`-sized arena + optional `BMG-Q3` (`~1.31 MiB/slot` → ~6,700+ slots). Mandatory quality gate: Qwen4 is sensitive to naive uniform 3-bit (`Q3_K_XXS` drops vs GSQ-RCO `Q3_K`), so keep hot/sensitive weights in Q4, gate Q3 behind recall + sanity checks + A/B toggle.
- [ ] **Evaluate scheduling wins** (ArcAngel / `tandem.cpp`-inspired row-block / reverse-order helper prefetching on Windows). Keep any CPU-side missed-expert execution strictly behind an A/B flag (prior B580 testing showed CPU misses stalling the GPU).

### Item 3 — Phase D (`v1.0.5`): Native `blk.40` MTP Speculative Decode

- [ ] Verify the loaded GGUF contains Qwen's updated Dec 7, 2026 `blk.40` MTP tensors (31 tensors; commit `e45bb952` / Unsloth rev `400b9113`).
- [ ] Reuse `v0.9.6` ping-pong GDN state rollback and dual-bank snapshots for zero-copy rejection rollback.
- [ ] Load `blk.40` MTP + zero-VRAM suffix n-gram drafter, add low-`M` (`2..8`) W4A8 XMX verify kernel, implement lossless exact rejection sampling.
- [ ] Sweep draft length `1..4` (test `1–2` first; deeper drafts can regress on split-VRAM setups by waking cold experts). Target beating ArcAngel's 145 tok/s Q4 and 164 tok/s Q2 file-edit figures.
- [ ] Confirm clean behavior when `blk.40` stays stock on an abliterated Qwen4 checkpoint.

### Item 4 — Architecture Seam Cleanup (for Phase 5 `NemoChonk`)

- [ ] Cleanly parameterize residual streams (`hc_streams`: 4 vs 3), recurrent mixer (GDN 1-step vs GDP 3-step), attention/indexer (QSA vs sparse MQA), MoE/dense layout (standard vs 768-dim latent shortcut), MTP head.
- [ ] Expose one minimal loopback OpenAI-compatible API (`127.0.0.1`).
- [ ] Reference: [`docs/architecture-seams.md`](architecture-seams.md).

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
