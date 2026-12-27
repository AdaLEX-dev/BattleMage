# Battlemage Master Roadmap: `v0.9.0 → v1.2.0` (Qwen4-35B-A3B Focus)

> **Status:** `v0.9.0` is verified and pushed on `experimental`. Phases 2–6 (`v0.9.5 → v1.2.0`) are next.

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
| **Battlemage `v0.9.5`** *(planned)* | target **135–165 tok/s** | — | Zero-sync decode + `command_graph` + `ROWS_PER_SG=2` MoE |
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

### Phase 2 — `v0.9.5`: Zero-Sync Decode Pipeline *(Target: 135–165 tok/s warm)*
- [ ] **GPU-side MoE router + device pointer table** (eliminates **~40 host syncs/token** — the single largest remaining latency bottleneck).
- [ ] **GPU QSA indexer, RMSNorm, and mRoPE** (eliminates remaining **~10 host syncs/token**).
- [ ] **Hidden Layer-0 PLE prefetch** overlapped with previous token LM head / GPU work.
- [ ] **GPU argmax** for greedy decode (transfers 4 bytes instead of 248K floats = ~1 MB/tok).
- [ ] **`SYCL command_graph` replay** for all-resident token steps.
- [ ] **`ROWS_PER_SG=2` MoE kernel** + fused shared-expert execution + **FP16/BF16 GDN state** (halves GDN state bandwidth from 60 MB to 30 MB/tok across 30 layers).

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

### Phase 5 — `v1.1.0`: Chunked XMX Prefill & Long Context *(Target: 2,500–5,000+ tok/s pp; 128K–1M ctx)*
- [ ] **Chunked WY-representation GDN prefill** on Xe2 XMX.
- [ ] **Token-sorted grouped MoE XMX prefill** (batches all tokens routing to the same expert into one GEMM).
- [ ] **Quantized paged QSA KV (`KV-Q8` / `KV-K8V4`)** + pinned RAM overflow for **128K VRAM / 1M RAM context**.

### Phase 6 — `v1.2.0`: Serving, `.bmg` Native Bundle & Ecosystem
- [ ] `battlemage-serve`: OpenAI-compatible HTTP/SSE streaming server with continuous batching & hybrid prefix caching.
- [ ] Native single-file **`.bmg` bundle** format (pre-packed SOA + VNNI tiles + RoPE tables + manifest).
- [ ] Dense Llama backports (speculative decode, XMX `KV-Q8` prefill attention).
- [ ] Qwen4 Vision encoder support (`mmproj-BF16.gguf`).
