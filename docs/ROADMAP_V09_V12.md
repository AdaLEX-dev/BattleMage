# Battlemage Historical Engineering Roadmap: `v0.9.0 → v1.2.0` (Qwen4-35B-A3B Focus)

> **Doc index:** [`docs/README.md`](README.md) · Current master roadmap (Phases 1–9): [`roadmap.md`](roadmap.md) · Detailed Qwen4 checklist: [`qwen4-roadmap.md`](qwen4-roadmap.md)

> **Status:** `v0.9.8` (Layer-Major XMX Prefill) is verified on Arc B580 (`experimental`), beating ArcAngel's `1,056.0 tok/s` public prefill target with **`1,158–1,184 tok/s`** (`3.21–3.28 s` TTFT, exact `COBALT-HERON-4827` needle retrieval, `6.1 GiB` peak host RAM) on 3,798-token warm 4K prompts, and `216.5 tok/s` (`17.54 s`, `11.7 GiB` peak RAM) fully cold with `BATTLEMAGE_BMG_CACHE=0`. Includes XMX GDN WY (`1,794 → 425–432 ms`), direct-global XMX QSA FlashAttention (`529 → 211–227 ms`), paired-tile grouped XMX MoE, Layer-Major dedup (`dup=0`), adaptive up-to-5,120 MiB pinned spillover + direct DMA + async overlapped disk I/O, and token/PLE dedup. Warm 16-tok decode held at `124.41 tok/s` median of medians (peak `129.23`). Stretch 1,500–2,000+ tok/s and Phase C (`v1.0.0`) remain next.

---

## 1. Hardware Roofline Math (Intel Arc B580)

- **GDDR6 Bandwidth**: `456 GB/s` peak (`~88%` achieved on 8B dense decode).
- **Qwen4-35B-A3B active weights/token**: ~3.3B active parameters (30 GDN + 10 QSA + shared + 8 routed experts + HC + LM head). At `4.5 bpw` (`BMG-Q4`), active bytes/token ≈ **1.85 GB**.
  - **Theoretical 1-token `BMG-Q4` ceiling (zero sync overhead)**: `456 / 1.85 ≈ 246 tok/s`.
  - **Current `v0.8.0` warm peak**: `85.5 – 95.0 tok/s` (`10.52 – 11.69 ms/tok`, ~35–39% of GDDR6 ceiling due to ~53 host syncs/token & single-row MoE launch overhead).
- **Breaking the GDDR6 Ceiling**:
  - `BMG-Q3` (`3.5 bpw`) shrinks active bytes/tok to ~1.44 GB (~316 tok/s ceiling).
  - **Native `blk.40` MTP speculative decoding** reads weights once to verify `k=2..4` draft tokens via XMX (`W4A8 s4×s8`) → **200–300+ tok/s lossless**.
- **PCIe 4.0 x8 Spillover Math**: One `BMG-Q4` expert (`1.6875 MiB`) transfers from pinned host RAM in **`~0.12–0.15 ms`** (~11–14 GB/s sustained DMA), versus multi-millisecond CPU `Q8_K` + mmap page faults.

---

## 2. Verified Baseline vs Competitive Landscape (`Qwen4-35B-A3B`)

| Engine / Version | Warm Decode | Cold Prompt Avg | Peak / Notes |
|---|---:|---:|---|
| **Battlemage `v0.8.0`** *(Arc B580, verified)* | **58.0 tok/s avg / 85.5–95.0 tok/s peak** | 17.4–26.1 tok/s | 5,280 VRAM slots, 475 resident, `hc=0 ms`, `gpu_batch=1/tok`, ~53 syncs/tok |
| **LocalMaxxer** *(user target benchmark)* | ~41 tok/s *(surpassed!)* | — | Usage-weighted residency bias inspired `BATTLEMAGE_MOE_CBIAS` |
| **Battlemage `v0.9.0`** *(verified, Arc B580)* | **96.2 tok/s peak / 54.2 warm 40t / 47.0 long 96t** | **10.8–33.0 tok/s** | Startup `~42 s → ~7.3–10.8 s` (cache); TTFT `12 s → 188–209 ms`; `-5 GB RAM`; 4-tier spillover + `.bmgq4` caches; 8/8 CPU & 10/10 SYCL tests |
| **Battlemage `v0.9.5`** *(verified, Arc B580)* | **113.1–113.3 tok/s warm 16t / 88.4 tok/s 40t / 67.9 tok/s chat** | **35.3 tok/s (96t, 297 misses)** | Zero-sync `SYCL command_graph`, lean HC3 (+8.8 tok/s), GPU router + `dyn_hc` `ROWS_PER_SG=2`, FP16 GDN, 2-stage GPU argmax, cached `PrefetchVirtualMemory` PLE, double-buffered warm-fill (4.50–4.77 s); 8/8 CPU & 10/10 SYCL tests |
| **Battlemage `v0.9.6`** *(verified, Arc B580)* | **123.26 tok/s warm 16t (peak 128.32)** | — | Split-graph PLE overlap (+4.24 tok/s), ping-pong dual-bank GDN/PLE state, `K_SPLITS=8` HC `wd` (-26%), JSON bench + subprofile; 8/8 CPU & 10/10 SYCL tests |
| **Battlemage `v0.9.7`** *(verified, Arc B580)* | **123+ tok/s warm 16t** | **382.3 tok/s 4K** (9.94 s TTFT) / **281.5** 2K / **194.3** 512 | Stage 2 chunked W4A8 prefill, grouped XMX MoE, WY GDN parity `< 7e-9`, 4K needle exact retrieval (`COBALT-HERON-4827.`), <= 4.45 GiB RAM; 8/8 CPU & 10/10 SYCL tests |
| **Battlemage `v0.9.8`** *(verified, Arc B580)* | **124.41 tok/s warm 16t** (peak 129.23) | **1,183.6 / 1,158.5 tok/s 4K warm** (3.21–3.28 s TTFT) / **974.4** 2K / **419.7** 512; **216.5 tok/s 4K cold** (`BMG_CACHE=0`, 17.54 s) | Layer-Major prefill (`dup=0`), XMX GDN WY (`425–432 ms`), direct-global XMX QSA (`211–227 ms`), paired-tile grouped MoE (`gateup 187 / down 115 ms`), adaptive 5,120 MiB pinned spillover + direct DMA + async disk, token/PLE dedup; exact 4K needle recall (`COBALT-HERON-4827.`), 6.1 GiB warm / 11.7 GiB cold RAM; 8/8 CPU & 10/10 SYCL tests |
| **Battlemage `v1.0.0`** *(planned)* | target **150–185 tok/s** | — | `BMG-Q3` SOA expert arena (~6,700+ VRAM slots) + entropy-aware `LocalMaxxer++` |
| **Battlemage `v1.0.5`** *(planned)* | target **200–300+ tok/s** | — | Native `blk.40` MTP + suffix n-gram + W4A8 verify |

*(Reference engines studied read-only in `references/`: `Strata` [`docs/QWEN4_35B.md`, `qwen4_bmg.hpp`], `Basalt` [`expert_dispatch.hpp`], `llama.cpp` SYCL, `ik_llama.cpp`.)*

---

## 3. Six-Phase Master Plan

### Phase 1 — `v0.9.0`: Instant Boot, Zero-Waste TTFT & Pinned Spillover *(COMPLETE & VERIFIED)*
- [x] Update `.gitignore` for `*.bmgq4`.
- [x] **Zero-waste CPU layer load** (`qwen4_cpu.h/.cpp`): skip FP32 dequant for GPU-resident 2D matrices, fix `moe_ffn_layer` shared-expert guard, clear cached layers on backend swap. *(Verified: CPU **8/8** `-Werror` pass!)*
- [x] **Parallel resident transcode + `.bmgq4` disk caches + 8-slot VRAM scratch ring + 16 GB-safe pinned spillover pool** (`qwen4_gpu.cpp`): Win32 64-bit `LargeBinaryFile`, `BMGR0001` & `BMGE0001` caches, FNV-1a fingerprint, adaptive `<=2.5 GiB` `PinnedBuf` LRU pool, 4-tier `moe_hc_dev_step`, destructor stats. Fixed latent `hc_cap_*` reallocation bug in `ensure_hc_buffers`. *(Verified: CPU **8/8**, SYCL AOT **10/10**; `test_qwen4_gpu_parity` `cos_sim=0.92424`, `reset_diff=0`; `test_qwen4_bmg_cache` `max_diff=0` exact.)*
- [x] **Real Arc B580 `Qwen4-35B-A3B-UD-Q4_K_M` benchmarks**: TTFT `11.5–15 s → 188–209 ms`; resident cache `618 ms` (10× faster); `6,170/10,240` experts cached (`10.4 GiB`); 4-tier spill hits active; 96-tok apples-to-apples `15.0 s → 545 ms` TTFT and `17.4 → 47.0 tok/s` decode; warm peak `96.2 tok/s`.
- [x] Commit & push `v0.9.0` to HQ `experimental`.

### Phase 2 — `v0.9.5`: Zero-Sync + Command-Graph Decode Pipeline *(COMPLETE & VERIFIED)*
- [x] **GPU-side MoE router + device pointer table** (`kernel_moe_router_topk_desc` with single packed `u64` max reduction + sticky miss flag; unified `kernel_moe_bmg_q4_f16_dyn_hc` with `ROWS_PER_SG=2` Phase 1 & 2 and FP16 `act` scratch).
- [x] **Fused GPU QSA prep/norm & top-k mask** (`kernel_qsa_prep_norm_f32` single-WG fusion + `kernel_qsa_index_topk_mask_f32` parallel packed `u64` top-k for `cap_tok <= 1024`).
- [x] **Lean 3-kernel HC mix (`HC3=1`)** (`kernel_hc_wd_post_q4_f16` + `kernel_hc_wu_mix_q4_f16` `ROWS_PER_SG=2` zero-SLM register reuse; +8.8 tok/s vs 5-kernel HC with graph).
- [x] **2-stage parallel multi-WG GPU argmax** (default on, opt-out `BATTLEMAGE_V095_ARGMAX=0`).
- [x] **Zero-wakeup cached PLE gather** (dynamic Win32 `PrefetchVirtualMemory` + inline `dequantize_gguf_iq4_nl`; `ple` dropped from `0.63 → 0.29–0.49 ms`).
- [x] **`SYCL command_graph` replay + adaptive miss hysteresis** (`graph_slots[2]`, `graph_cooldown_=3` running fast eager GPU-router + `dyn_hc` on misses instead of `force_safe_moe`).
- [x] **Contiguous FP16 GDN state/hist pool** (`kernel_gdn_state_update_f16_state`; opt-out `BATTLEMAGE_GDN_FP32_STATE=1`).
- [x] **Double-buffered pinned `warm_fill_from_usage()`** overlapping NVMe reads with async H2D `q.memcpy` (`~6.9 s → 4.50–4.77 s` for 6,437 experts).
- [x] **Verified on Arc B580**: **113.1–113.3 tok/s** warm 16-tok (0 misses, **+49.5%** vs `v0.9.0`'s 75.6–75.8 tok/s), **88.4 tok/s** 40-tok (8 misses), **67.9 tok/s** chat 48-tok, **35.3 tok/s** coherent 96-tok (297 misses); CPU **8/8** (`-Werror`, 0 warnings), SYCL AOT **10/10** (Test 7 graph vs eager + GPU argmax parity).

### Phase 3 — `v1.0.0`: Precision-by-Temperature Hierarchy *(Target: 150–185 tok/s)*
- [ ] Coalesced SOA **`BMG-Q3`** expert arena (~`1.31 MiB`/expert → **~6,700+ VRAM slots** in 8.9 GiB, up from 5,280!).
- [ ] 3-tier hierarchy: hottest experts in **`BMG-Q4`** VRAM, warm tail in **`BMG-Q3`** VRAM, cold spillover in **pinned `BMG-Q3`** RAM + `.bmgq3` disk.
- [ ] Entropy-aware **`LocalMaxxer++`** routing bias (relaxes residency bias automatically when router entropy is low / confident).

### Phase 4 — `v1.0.5`: Native `blk.40` MTP Speculative Decoding *(Target: 200–300+ tok/s lossless)*
All **31 native MTP tensors** were verified present inside `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`:
- `blk.40.attn_*`, `blk.40.ffn_*`, `blk.40.hc_*`, `blk.40.indexer.*`
- `blk.40.nextn.eh_proj`, `blk.40.nextn.enorm`, `blk.40.nextn.hnorm`, `blk.40.nextn.hc_head_*`

Plan:
- [ ] Load `blk.40` MTP head + optional zero-VRAM **suffix n-gram lookup** drafter.
- [ ] Multi-token **low-M (`m=2..8`) W4A8 `s4×s8` XMX verify** kernel (reads weights once across draft tokens).
- [ ] **Zero-copy GDN verify commit** (snapshot/rollback delta state on partial rejection without copying 60 MB).

### Phase 5 — `v1.1.0`: Chunked XMX Prefill & Long Context *(Target: 1,000–2,000+ tok/s pp; 128K–1M ctx)*
- [x] Chunked W4A8 XMX dense prefill pipeline + WY GDN parity (`out_err < 7e-9`, `state_err < 7e-8`), token-sorted grouped ESIMD W4A8 MoE + batched tail GEMV, 4K needle exact retrieval (`v0.9.7`).
- [x] Layer-Major full-prompt prefill (`v0.9.8`), XMX-accelerated WY GDN (`gdn_wy_*_xmx_kernel`: `1,794 → 425–432 ms`), direct-global XMX/FP16 FlashAttention QSA (`launch_qsa_flash_xmx`: `529 → 211–227 ms`), paired-tile grouped MoE, direct pinned-spillover DMA, async overlapped disk I/O + background write-back, adaptive up-to-5,120 MiB pinned spillover, token/PLE dedup (`1,183.6 / 1,158.5 tok/s` warm 4K, `216.5 tok/s` cold 4K).
- [ ] Stretch prefill (1,500–2,000+ tok/s): reduce remaining MoE non-VRAM ~730 ms, GDN WY ~425 ms, QSA ~363 ms, embedding/PLE ~250–260 ms.
- [ ] **Quantized paged QSA KV (`KV-Q8` / `KV-K8V4`)** + pinned RAM overflow for **128K VRAM / 1M RAM context**.

### Phase 6 — `v1.2.0`: Serving, `.bmg` Native Bundle & Ecosystem
- [ ] `battlemage-serve`: OpenAI-compatible HTTP/SSE streaming server with continuous batching & hybrid prefix caching.
- [ ] Native single-file **`.bmg` bundle** format (pre-packed SOA + VNNI tiles + RoPE tables + manifest).
- [ ] Dense Llama backports (speculative decode, XMX `KV-Q8` prefill attention).
- [ ] Qwen4 Vision encoder support (`mmproj-BF16.gguf`).
