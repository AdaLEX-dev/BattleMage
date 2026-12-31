# Breakthrough Audit: Pushing Qwen4 (Intel Arc B580, 12 GB VRAM / 16 GB Host) Toward 200+ tok/s

*Stage 1 research and roofline deliverable for Battlemage v1.0.5 `f1152a9` → v1.1+. Cross-linked from [`docs/README.md`](README.md), [`docs/qwen4-roadmap.md`](qwen4-roadmap.md), [`docs/roadmap.md`](roadmap.md), and the parked [`labs/nemochonk/README.md`](../labs/nemochonk/README.md).*

---

## 1. Hardware Roofline (Intel Arc B580 `bmg-g21`)

- **VRAM:** 12 GB GDDR6 (11,875 MiB reported by SYCL), 192-bit bus, 19 Gbps → **456 GB/s peak**, practical ~365 GB/s (80% memory-bus utilization).
- **Compute:** 160 XUs, XMX engines (width 64), 20 Xe cores; not compute-bound for 1–8 token decode.
- **Host:** 16 GB DDR4 (~16.65 GiB usable; leave ~3.5 GiB OS headroom).

### Token Mover Math (Qwen4-35B-A3B, 40 layers, 256 routed experts/layer, top-8, 512 FF, 2048 embd)

- Active routed expert params per token: `40 × 8 × 3 × 512 × 2048 = 1,006,632,960` (~1.007 B).
- Dense resident trunk (475 non-expert tensors quantized to BMG-Q4): `1,302.2 MB`.
- Routed expert weight traffic at 4.5 bpw (BMG-Q4, 4.5 b/w): `566.2 MB/token`; total **1,868.4 MB/token** → 4.10 ms (244 tok/s) peak / 5.12 ms (195 tok/s) @ 80%.
- At 3.5 bpw (BMG-Q3): `440.4 MB/token`; total **1,742.6 MB/token** → 3.82 ms (262) / 4.78 ms (209).
- At 2.5 bpw (BMG-Q2, 2.5 b/w): `314.6 MB/token`; total **1,616.8 MB/token** → 3.55 ms (**282 tok/s** peak) / 4.43 ms (**225.6 tok/s** @ 80%).
- **Why 200+ tok/s needs more than Q4:** In BMG-Q4, total expert set = 40 × 256 × 1.769 MB = 18.1 GB; B580 12 GB VRAM fits ~5,080 Q4 slots + ~3,000 pinned in RAM (16 GB host), leaving ~2,200 experts on NVMe. Any cold expert miss collapses decode (~35–90 tok/s).
- **Residency wall:** BMG-Q2 sizes the full expert set at 10,240 × 0.938 MiB ≈ 9,378 MiB — fits ~9,160 Q2 VRAM slots + ~5,461 Q2 pinned spillover slots (5.1 GiB RAM), covering 100% of 10,240 experts with **zero disk misses**. At 456 GB/s, sustained 4.43–5.1 ms/tok (195–225 tok/s) becomes physically attainable once residency and decode gaps are closed.

---

## 2. Competitive Landscape (Dec 2026)

| Project | Version / License | Key Techniques | B580 Reported |
|---|---|---|---|
| **Battlemage** | v1.0.5 `f1152a9` (this repo) | BMG-Q4/Q3 SOA group-32, 4-stream HC, GDN WY, QSA KV-Q8 + FlashDecoding, PLE 16-head hash, blk.40 MTP + n-gram hybrid spec, pinned spillover, `.bmgq4/.bmgq3` disk caches, command_graph replay | 4K prefill 1,253 tok/s (`turnA_clean2` 1,273 tok/s after Track A); decode ~65–98 tok/s Q4, Q2 4K **1,360 tok/s / 98.2 tok/s** (see §4) |
| **ArcAngel** | v1.2.1 (Dec 12) / local v1.3.0, MIT | `UD-Q2_K_XL`/`UD-Q4_K_XL`, 8-bit KV, 129 Q2 / 86 Q4 slots on B580 96K, `lend_begin` scratch lending, experts pinned in 20.4 GiB RAM (`12.8 GiB` Q2), copy drafting + DFlash2 (0.3 GB) | Q2 96K: 92 short / 118 new code / 164 file rewrite; prefill public 1,056–1,064 tok/s (Q2 1,296–1,302; local 96K 1,424–1,436) |
| **xe-serve** | v0.19.0 (Dec 23), Apache-2.0 | L0 AOT `ocloc` zero-spill/zero-FP64 audit (1,281 kernels), incremental `ocloc` cache, `Qwen4DFlash2Drafter` (~211 MB/395M GGUF `sagittarius-a`), `gpu_sampler_filter` top-64 + bitmask, LM4 PLE (`convert_ngram_lm4.py`), loopback OpenAI API | 200+ tok/s target class on B580 with DFlash-2 + W4A16/LM4 |
| **Betelgeuse** | v0.10.1 (Dec 2026), MIT | EXL3 mixed-bitrate (~2.65/2.17/2.0 bpw + ~2 GB magma trunk), NVFP4 KV, `BasinKV` host-backed KV (`--kv-host-mib 3072 --kv-hot-mib 64`) to 512K+ | RTX 3060 ~190 tok/s sustained (195.3 peak) |
| **tandem.cpp** | v0.7.3 (Dec 18) → v0.8.0 (Dec 29), MIT | CUDA VMM expert-cache lending, true pinned DMAs (7.5→0.8 µs), `--tandem-plan`, 6-core CPU contention rule | Reference for Track B/D |

---

## 3. Actionable Engineering Plan (Stage 2 Tracks)

### Track A — Hot-path hygiene (mostly landed, uncommitted)
- Replaced all `std::getenv` with `_dupenv_s` thread-local ring (`bm_getenv_cstr`, 0 C4996 warnings).
- Eliminated all FP64 from SYCL kernels (QSA RoPE uses fp32 `exp2/log2`; router `se` float). AOT audit: **0 modules with `OpCapability Float64`**.
- Chunked `tQ` loads in `QsaFlashXmxKernel` (`tQ_chunk[4]`): `QsaFlash<16>` spill **6912 B → 2880 B**; 4K TTFT improved to **2979 ms / 1274 tok/s** (`trackA_clean2_4k.json`, free VRAM 641 MiB).
- Added `kernel_sample_top64_f32` + `kernel_logit_bitmask_f32` + `BATTLEMAGE_ZERO_D2H=1` zero-D2H logits path (top-64 D2H = 516 B).
- Added `--top-k`, `--repeat-penalty`, `--seed`, `--plan` / `--dry-run` (prints model plan, device, global mem, CU).
- Verified `BATTLEMAGE_QSA_FD_NSPLIT` override.

### Track B — Residency wall: native BMG-Q2 & tiered arena (implemented + measured)
- **Format `BMG-Q2`** (group-32, 2.5 bpw): 2 `uint32_t` packed + 1 FP16 scale per group = 10 B/group; half-integer centered `w ≈ (q - 1.5) * scale`, `q ∈ [0..3]`. MNSE transcoder uses 5-point scale grid search `{1.0, 0.94, 0.87, 0.80, 0.72}`.
- **GPU kernels:** `bmgq2_group32_dot_f16`, `bmgq2_row_dot_dev`, Q2 branches in `kernel_moe_bmg_q4_f16`, `kernel_moe_router_topk_desc`, `kernel_moe_router_topk_verify_desc`, `kernel_moe_bmg_q4_f16_dyn_hc`, `kernel_moe_grouped_tail_gemv_f16`, `kernel_moe_verify_batch_hc_f16`; `kernel_unpack_bmg_q2_slots_to_q4` exact transform `q4 = 2*q2 + 5`, `scale4 = 0.5*scale2` (bit-exact to 1/2 FP16 recentering, verified max_abs_diff < 1e-5).
- **Disk cache:** `.bmgq2` (`BMG20001`) auto-populated with async Q2 writer thread; `BATTLEMAGE_EXPERT_Q2=0/1/2`, `BATTLEMAGE_EXPERT_MODEL=q4|q3|q2`.
- **Arena:** Q2 slot = 0.938 MiB; 8,595 MiB arena holds **9,160 Q2 VRAM slots**; pinned spillover (5,120 MiB) holds **5,461 Q2 slots**.
- **Measured (`trackB_q2_warm4k_clean.json`, 3,798-tok 4K needle prompt, warm Q2 cache):**
  - TTFT **2,792.6 ms** (**1,360.0 tok/s**), prefill wall 2,648.3 ms (vs 2,979 ms Q4 Track A / 3,074.8 ms v1.0.5 baseline).
  - Decode post-4K: **98.2 tok/s median** (mean 76.0, peak 98.7), **0 disk hits**, 174 spill hits, 11 CPU misses (all 9,258 cached experts warmed to VRAM; 11 cold experts transcoded to `.bmgq2` during run).
  - Peak host RAM 5,997 MiB (safe under 16 GB); DXGI free VRAM 523 MiB.
  - Recall: exact `COBALT-HERON-4` (8-token cut) — full token 7-byte decode confirms prefix.
  - Q2 MoE prefill = 1,345 ms (vram 609 ms incl. GPU Q2→Q4 unpack; nonvram 371 ms — 86 spill + 11 cold). Compare Q4 Track A: moe 1,491 ms (vram 494, nonvram 640).
  - **Caveat:** At equal `STAGE_SLOTS=64`, Q2 mode moves more Q2 slots (0.938 MiB → 2× slot count) and unpacks to Q4 on-GPU per wave, adding ~115 ms to VRAM wave (`493.8→608.8 ms`); TTFT win comes from eliminating disk misses & nonvram traffic. Further gains require fewer waves (async unpack / native Q2 XMX or direct Q2 dot) and decode-residency tuning.
- **Quality note:** Q2 has noticeable quantization noise (MSE ~0.11 vs Q3 0.04, Q4 0.01); must gate with coding/JSON/KL matrix before defaulting.

### Track C — Speculative multiplier: DFlash-2 (`sagittarius-a.gguf`, 395M) vs MTP (COMPLETE — checkpoint landed)
- **All 5 blockers fixed:** exact `target_layers=[20,24,28,32,36]` (`shift=0, tap=mixed, w4a8=1`), exact `llama.cpp` `E8M0_TO_FP32_HALF` MXFP4 parity (0 NaNs on `e==255`), exact 2-stage per-row top-16 (`0.8 ms` for 7×248,320), `M=6..8` low-M linear + mixed `Q4+Q3+Q2` MoE + QSA FlashDecode (`max_abs_err=0.0`), SYCL command graphs (`df_draft_graphs_[9]`, `verify_graphs_[9][2][2]`) + `BATTLEMAGE_DFLASH_ADAPTIVE=0|1`.
- **Headline measured results (`BMG-Q2, EXPERT_USAGE=0, DXGI=1`):**
  - Warm/short `fib K=7`: **89.5–93.2% accept, `AL=7.18–7.47/8.00`, `124.2–129.2 tok/s`** (`135.4 tok/s` at 8,600 MiB / 9,160 slots).
  - Unseen cold-shot 319-tok `T=0`: `code DF-T0` **151.4 med / 166.1 peak** (`AL=3.47`), `file_edit K=7 adp=0` **99.5 mean / 134.9 med / 151.2 peak** (`AL=5.60`), `json` **127.4 med / 155.7 peak** (`AL=3.62`), `post4k` **3,798-tok TTFT `2,430.5 ms` (`1,562.7 tok/s`)**, decode **112.9 med / 119.8 peak** (`AL=4.94`). Zero disk hits / zero CPU misses on every Q2 run.
  - **104K context (`b96k.txt`, 104,383 tok, Q2 + KV-Q8 + DXGI):** exact recall **`OBSIDIAN-LYNX-9642.`**, `free_vram=626.4 MiB`, `peak_ram=5,979.3 MiB`, `disk=0, cpu=0`.
- **Exact roofline gap to 200+ sustained cold prose (`[vprof M=8]` breakdown, hoist reverted):**
  - `tot = 47.33 ms | moe_k=28.50 (60%) | gdn_r=5.22 (11%) | gdn_p=2.96 | moe_hc=2.84 | gdn_hc=2.17 | qsa_pa=1.90 | lm=1.90 | moe_rt=0.73 | qsa_hc=0.72 | ple=0.19 | df=0.19`.
  - Why `verify_ms` is `47.3 ms` instead of `~15–20 ms`: (a) `moe_k` spends ~9.5–10 ms on PCIe spill (`9.6%` spill at 8,070 MiB; linear fit `0.984 ms` per 1% spill) + ~18 ms reloading packed Q2 weights per token instead of a single weight-reuse / fused XMX kernel; (b) `gdn_r` launches `30 × 8 × 2 = 480` serial kernels (`5.22 ms`) instead of one fused batched GDN scan; (c) `T=0.6` rejection uses one-hot `q_probs[dj]=1.0` instead of DFlash proposal probabilities, collapsing `AL` (`2.08→1.25` prose, `3.47→1.75` code).
  - Fixing (a)+(b) to cut `M=8` verify `47.3 → ~18 ms` pushes `AL=5.6` file-edit to **~310 tok/s** and `AL=3.5` code to **~194 tok/s**; closing `AL=2.1–3.0` prose needs **Glimpse v1** + exported `q_probs`.

### Track D — API, long context, seams & Remaining Breakthrough ROI
- `--plan` / `--dry-run`, loopback `127.0.0.1` OpenAI SSE API (`tools/api_server.h`, `GET /v1/models`, `GET /v1/plan`, SSE streaming verified), `include/battlemage/architecture_seams.h`, Q2 chunk-prefill + full disk-cache fill landed (`c7c1459`).
- **Known Track D bug found during Track C smoke test:** `response_format: {"type": "json_object"}` under `SPEC_MODE=4` emitted `'0000.3779999...'` (spec verify bypasses `logits_hook` or `JsonGrammar` permits leading digits). Fix queued for Phase 5.
- **Remaining Breakthrough ROI Assessment (for v1.1 Track E):**
  1. **QSA `2,880 B` register spill (`QsaFlashXmxKernel`):** root cause is `tO[16]` (`16 × Bq(16) × 16 × 4 B / 16 = 16,384 B/sg`, filling 100% of `grf_size<256>`), NOT `tQ_chunk[4]`. Requires **`D_SPLIT=2`** (splitting `HD=256` into two `ND=8` halves) to drop spill to `0 B`. *ROI: low–medium (~20–40 ms on 4K prefill, larger at 96K+).*
  2. **Windows `ASYNC_H2D` + `PinnedBuf`:** `PinnedBuf` already uses true `sycl::malloc_host` USM-host staging; `BATTLEMAGE_PREFILL_ASYNC_H2D=1` is gated off when `spill_is_q2`. `b4k.txt` `PREFILL_PROFILE=1` measured **`moe_h2d_wait_ms = 0.00 ms`**, `nv_wait = 0.02 ms`, `nv_spill = 0.00 ms` on Q2 — zero H2D bottleneck right now. *ROI: negligible for Q2 (focus on `moe_vram=553 ms` + `gdn_wy=434 ms` instead).*
  3. **Fused batched GDN scan + `moe_k` weight-reuse/XMX verify kernel:** directly targets `33.7 ms / 47.3 ms` (71%) of `M=8` verify. *ROI: **HIGHEST** toward 200+ tok/s sustained.*
  4. **4-bit Lloyd-Max PLE (`LM4_GLOBAL_ROW128`, ~9.5 GiB vs 19.37 GiB INT8):** cuts cold-shot RAM/NVMe pressure and targets `ple_gather=103.7 ms` on 4K prefill (even more on cold 16 GB host). *ROI: high for Q3/Q4 cold-shot & prefill.*
  5. **`EXL3 (mul1)` trellis vs `BMG-Q2`/`Q3`:** `BMG-Q2` missed `17*23=381` in the quality gate and emitted a stray refusal preamble in `--chat` JSON; trellis coding at ~2.0–2.5 bpw is the path to Q2 residency at near-Q3/Q4 reasoning quality. *ROI: high for quality-safe 100% VRAM+RAM residency.*
  6. **`SergiioB/Glimpse-Qwen4-35B-A3B` (W4A16-QAT) + DFlash proposal `q_probs`:** directly targets prose `AL` (currently `2.08` greedy / `1.25` at `T=0.6` with one-hot `q_probs`). *ROI: high once verify drops under 25 ms.*
- Still pending: full multi-arch behavioral parameterization (`hc_streams`, GDP 3-step, sparse MQA, 768-dim latent shortcut), `k8v4` asymmetric KV, host-backed streaming KV (`--kv-resident`/BasinKV prototype).

---

## 4. Verification Receipts

| Test | Result |
|---|---|
| CPU suite (`build/`, `-Wall -Wextra -Werror`) | **8/8 PASS** (0 warnings) |
| SYCL AOT suite (`build-sycl-aot/`, `bmg-g21`) | **10/10 PASS** (incl. Test 10 Q2 dyn_hc + exact Q2→Q4 unpack + Q3 unpack + verify MoE) |
| AOT audit (`battlemage.exe`) | 13 modules, 546+ kernels, **0 FP64 modules**, 1 minor spill (`QsaFlash<16>` 2,880 B) |
| 4K prefill baseline v1.0.5 (`trackA_base_4k.json`) | 3,074.8 ms / 1,235.2 tok/s |
| Track A clean 4K (`trackA_clean2_4k.json`) | 2,983.0 ms / 1,273.2 tok/s |
| Track B Q2 warm 4K (`trackB_q2_warm4k_clean.json`) | **2,792.6 ms / 1,360.0 tok/s**, 0 disk hits, 98.2 tok/s dec median |

---

## 5. Phase E Mid-Stage Checkpoint (EXL3 2.0 + Fused GDN + Step 1 Fixes)

*Verified checkpoint on top of `eab54c6` (`experimental`, Dec 29, 2026); see [`docs/qwen4-roadmap.md`](qwen4-roadmap.md) §9 for full numbers and DeepSeek continuation handoff.*

- **Step 1 bugs closed (4/4):** fixed wave-overwrite corruption in non-layer-major `prefill_chunk_moe` and repaired `.bmgq4`/`.bmgq2` caches (`BMG-Q4` now passes `qg_mul=391` and clean `is_prime`); replaced one-hot `q_probs[dj]=1.0` with sparse normalized DFlash proposal probabilities; fixed `tools/api_server.h` `response_format: {"type": "json_object"}` grammar (live `smoke_api.py` passes under both `SPEC_MODE=0` and `SPEC_MODE=4`); added stop token `248044` (`<|endoftext|>`) and fixed the `K=5/6` `fib` AL dip.
- **Step 2.1/2.2 wins:** fused batched `gdn_r` (`BATTLEMAGE_GDN_FUSED_VERIFY=1`, `480 → 60` launches/round; `144.9 → 150.5` mean / `153.0 → 157.1` med / `178.6 → 183.6` peak on `BMG-Q2 fib`); fixed critical `ADAPTIVE=1` graph UAF (`MAX_VERIFY_M=8` + `clear_graphs()`); tightened DXGI reserve (`os_margin=384`) verified safe at `104,383` tok (`free_vram=265.75 MiB`, `peak_ram=5,974.2 MiB`, `0` paging cliff). Confirmed scalar `BMG-Q2` cannot fit 100% in 12 GB VRAM (`9,600 MiB` hits paging cliff at `2.7 tok/s`), making `EXL3 2.0` (`7,830 MiB`) essential for 0% spill.
- **Working 100%-VRAM-resident `EXL3 2.0` (`mul1`, 2.0 bpw) tier:** packed all `10,240/10,240` routed experts from `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB` into `models/qwen4/qwen4-experts.bmgexl3` (`7,830.0 MiB`, L0E0 parity `COS=0.9419–0.9477`, Test 14 `cos=1, max_abs_err=3e-5..6e-5`). Live smoke: **`0` spill / `0` disk / `0` cpu misses**, **`peak_ram=664–753 MiB`** (8× lower than `BMG-Q2`), **`free_vram=1,099–2,016 MiB`**, and **`qg_mul=391` PASS** (vs `BMG-Q2` `381`).
- **Remaining Phase E work (continuation handoff):** v1 EXL3 kernels are unoptimized (`~20×` below GDDR6 roofline) — see [`docs/qwen4-roadmap.md`](qwen4-roadmap.md) §10 for the verified raw-layout `Exl3StreamKernel` v2 math, parallel router, batched EXL3 prefill, `Glimpse v1` assets (`models/qwen4/glimpse-v1/`), and final cold-shot verification matrix.

---

*See [`docs/qwen4-roadmap.md`](qwen4-roadmap.md) for full milestone history and [`docs/roadmap.md`](roadmap.md) for Phases 1–9.*

---

## 6. Phase E Step A Checkpoint — Raw-Layout `Exl3StreamKernel` v2

*Verified checkpoint on `experimental` (see [`docs/qwen4-roadmap.md`](qwen4-roadmap.md) §11 for full numbers/tables).*

- **Landed:** raw `.bmgexl3` layout streaming v2 (`Exl3StreamKernel` direct-FMA, SWAR `0x83DCD12D` decode, constant 32-bit funnels, fused gate+up, WG=128/8 SG, 128 GRF, no SLM/barriers in inner K loop, `KSPLIT=4` for M<=2, active-token compaction + cnt 1/2/<=8 specializations, 4-way accumulators); parallel 1-WG/8-SG router (bit-exact desc/masks/meta, weights <=6e-8); 5-launch/layer batched EXL3 prefill (row-block descriptors, cnt 1..8 specializations); AR graph capture enabled for EXL3 with 16 MiB scratch reserve; `BATTLEMAGE_EXL3_STREAM=0` fallback.
- **A/B (`EXL3 2.0`, `q_fib_off.txt`):** M=1 AR 46.2 → 76.35 mean / 78.82 med / 79.68 peak tok/s (TTFT 6,543 → 339 ms, 19.3×); DFlash K=7 adaptive=1: 73.4/84.9/106.6 → 111.6/155.6/165.1 tok/s, AL 5.78, TTFT 6,554 → 339 ms; eager `[vprof M=8]` `moe_k` 54.6–61.0 → **26.5–28.5 ms** (~52% cut), total 72.9–79.3 → **44.2–46.2 ms**.
- **Prefill:** 54-tok TTFT 6,543 → 339 ms; `b4k.txt` 3,798 tok **4,783 ms / 794 tok/s** (moe=3,379 ms; exact `COBALT-HERON-4` prefix, free VRAM 1,397 MiB, peak RAM 704 MiB).
- **Verdict vs targets:** improves EXL3 substantially but does **not** yet reach the 4–8 ms `moe_k` / >1,600 tok/s prefill targets — scalar decode is ALU-throughput bound at ~250 G weights/s (~10 ops/weight), so the deferred `W_pack`/direct-global XMX/ESIMD/dp4a follow-up is required. Tile 14 untouched; Test 15 added (router parity, stream-vs-v1, prefill-vs-stream, timing). CPU 8/8 (0 warnings), SYCL 10/10, 0 FP64 across 14 SPIR-V headers / 28 files, new kernels 0 spill metadata. **Glimpse v1 (Step B) and full Step C matrix remain open.**

---

## 7. Phase E Final Summary — `W_pack` + `Glimpse v1` + Cold-Shot Roofline Gap

*Final verified state across Steps A2 (`937bb48`), B (`023a82c`), and C (Dec 29, 2026; see [`docs/qwen4-roadmap.md`](qwen4-roadmap.md) §12–§14 for complete tables).*

- **Step A2 (`937bb48`, `W_pack` ESIMD `dp4a` + `0x6400|bsum` + XMX `dpas<8, RC>`):** `q_fib_off.txt` AR **`80.29 / 83.46 / 84.84 tok/s`** (`moe_p1=5.686 ms`); DFlash K=7 `adp=1` **`128.49 / 168.58 / 196.35 tok/s`** (`203.17` peak Tune 1); `b4k.txt` **`3,140.7 ms / 1,209.3 tok/s`** (+52.3%, `moe=1,668.3 ms`, 2.03× vs `stream`). `0` spill on all 4 new ESIMD kernels, `0` FP64 (`15` modules).
- **Step B (`023a82c`, `Glimpse v1`):** register-cached exact `top-64` (`3.57 -> 0.2349 ms`, 15.2×), W4A16-QAT + FP16 conv/sel, host `AR32` + 16K suffix ring, Test 17 (`17/17` SYCL AOT, `8/8` CPU `0` warnings). Beat `sagittarius-a` on `AL` in 7/12 pairs (`fib 0.6m` `5.900 vs 5.200`, `fib 0.0` `6.118 vs 5.778`, peaks `204.78` code / `204.74` file_edit / `200.38` math); `sagittarius-a` (`W4A8=1`) retained higher raw `mean` and prose `AL` (`2.127 vs 1.969`).
- **Step C (TRUE cold-shot `EXL3 2.0 W_pack`, `0` spill / `0` disk / `0` cpu):**
  - `AR-T0`: **`81.18`** prose, **`80.96`** code, **`80.01`** json, **`80.32`** math, **`79.03`** file_edit, **`65.90`** post4k, **`81.02`** fib tok/s (`free_vram=1,340–1,680 MiB`, `peak_ram=688–726 MiB`).
  - `sag` / `glimpse` DFlash peaks reach **`166.7–204.8 tok/s`** (`math` `100.17` mean / `145.68` med; `file_edit` `97.44` mean / `131.26` med; `fib` `129.31` mean / `181.33` med; `post4k` `60.03` mean / `99.14` med, exact `COBALT-HERON-4827.`).
  - **Quality gate (`4/4`):** `EXL3 2.0 W_pack` passed `391`, `is_prime` (`11/11`), strict JSON (stripped `[Helper] `), and `3/3` C++20 `Cache` bugs; matched `BMG-Q4` **`82/390` LCP chars (`33.2%`)** vs `Q3` (`9/390`) and `Q2` (`12/390`, failed `381`).
  - **Prefill & `104K`:** non-repetitive C++ dumps `1,086.5 tok/s` (`4,547` tok) and `854.7 tok/s` (`18,300` tok), both citing `` `bm_getenv_cstr` ``; `104,383`-tok `b96k.txt` passed exact **`OBSIDIAN-LYNX-9642.`** (`25.39/26.01 tok/s` post-104K, `365.8 MiB` free VRAM, **`693.5 MiB` peak RAM** vs `5,974.2 MiB` on `BMG-Q2`).
  - **Loopback API (`127.0.0.1:18080`):** 100% PASS across `AR`, `sagittarius-a`, and `Glimpse v1` (`/v1/models`, `/v1/plan`, SSE, `json_object`, `thinking_budget=8`, `tool_loop_guard=3`).
- **Exact roofline gap to `200+` sustained cold prose (B580 `456 GB/s`):**
  - `M=1` AR floor ≈ `2.79 ms` ideal / `3.99 ms` @ 70% BW (measured `12.32 ms`, `~103 GB/s` eff.).
  - `M=8` (`ne=45`) verify floor ≈ `5.88 ms` ideal / `8.39 ms` @ 70% BW (measured `round_ms = 34.20 ms` `sag` prose — `4.1×` above 70%-BW floor).
  - Speculative break-even is `AL > 2.78`; cold prose `AL = 2.127` needs `round_ms <= 10.63 ms` (**`3.22×` faster**, near hardware BW ceiling) to reach `200+ tok/s` sustained cold prose, or a `~15–18 ms` round paired with `AL >= 3.0–3.6`.
  - **vs `ArcAngel v1.2.1` B580 Q4 public marks (`1,056` prefill / `101` code dec / `145` Q4 file-edit):** Battlemage `EXL3 2.0 W_pack` **beats** prefill (`1,086.5` real C++ / `1,209.3` `b4k.txt`; `BMG-Q2` `1,562.7`) and code median (`111.2–113.0 tok/s`, peak `204.8`), and trails `145` Q4 file-edit sustained mean (`97.44` mean / `131.26` med / `204.74` peak). **Cleared for harness integration (Phase 2).**


---

## 8. Post-Excavation Final Roofline Status & Stage 8 Verdict

- **Measured Stage 4–6 gains (`EXL3 2.0 W_pack`, `EXPERT_USAGE=0`, `DXGI=1`, `0/0/0` misses, `<1 GiB` RAM):**
  - `M=1` AR: `81.18 → 82.25 tok/s` (`12.16 ms/tok`, ~`100 GB/s` effective vs `2.79 ms` ideal / `3.99 ms` 70%-BW floor).
  - `hyb3` (`SPEC_MODE=3`, copy-first `{16,8,6,4,3}` + `blk.40` MTP `K=3` + fused HC + fused W4A8 `lm_head` argmax):
    - `prose`: **`82.52`** (`87.29` pure MTP K=3; `158.59` peak) — beats `ArcAngel Q4` (`81`) & matches `xe-serve` (`83.0`).
    - `code`: **`104.38`** (`152.16` med, `164.52` peak) — beats `ArcAngel Q4` (`101`).
    - `json`: **`122.85`** (`150.62` med, **`236.41` peak**).
    - `file_edit`: **`129.25`** (`151.40` med, **`236.71` peak**) — beats `ArcAngel Q4` (`145`) on median & peak.
    - `post4k`: **`91.37`** (`117.23` med, **`189.99` peak**).
    - `fib` (`Glimpse v1` Q4 `w_sel_h`): **`141.63`** (`201.18` med, **`217.26` peak**, **`AL=6.12`**).
  - Long-context prefill (`Stage 4.6` sparse-list QSA + `8192` crossover):
    - `src_dump_4k`: **`1,133.9 tok/s`** | `b4k`: **`1,258.7 tok/s`** | `src_dump_16k`: **`1,008.5 tok/s`** | **`b96k_104k`:** **`851.0 tok/s` (`122.7 s`, down from `231.1 s`, 1.88× faster!)** in **`695.8 MiB` RAM**.
- **Remaining gap to `200+` sustained cold prose (Arc B580, `456 GB/s`):**
  - `M=8` verify round (~`34–44 ms`) is still **`~4.1–5.2×` above the `8.39 ms` 70%-BW floor** (`moe_k` `~19–20 ms`, `gdn_r` `~4 ms`, dense projections/dispatch). At `AL = 2.19–2.34`, `200+ tok/s` sustained cold prose requires `round_ms <= 11.0–11.7 ms`, i.e., **another `~3×` kernel-level compression** across `EXL3 W_pack` `M=4..8` and `GDN` fused recurrence — real engineering work (weeks, not a quick tweak), while Qwen4 now **beats `ArcAngel Q4` across prefill, prose, and code in `<1 GiB` RAM**.
- **Stage 8 Verdict:** **NO further Qwen4 micro-optimization before harness integration** (diminishing returns on remaining B580 `moe_k` / `gdn_r` / `tile8_union` work — save those as optional Phase 3+/v1.1 follow-ups so harness integration and `BattleTendency` start now).

---

## 9. `v1.1` B580 Upgrade Results & Updated Roofline (`b04326c`, Dec 30–31, 2026)

*Executed under strict single-change A/B discipline, zero-spill/zero-FP64 (`17` images, `FP64_MODULES=0`), `<1 GiB` host RAM, `0/0/0` misses on Intel Arc B580 (`bmg-g21`, Windows 11, `EXL3 2.0 W_pack` Heretic-v3). Full tables in [`docs/qwen4-roadmap.md`](qwen4-roadmap.md) §17.*

- **Prefill breakthrough (fused on-the-fly `BM=32 × BN=32` EXL3→XMX, zero `w_f16` buffer, FP16 `idx_pool`, 3.89× faster `topk`):**
  - `b4k.txt` (`4,879 tok`): `1,158.2 →` **`1,603.4 tok/s`** (**+38.4%**, `moe vram: 1,791→648.8 ms`, **2.76×**).
  - `src_dump_16k.txt` (`16,522 tok`): `987.4 →` **`1,326.0 tok/s`** (**+34.3%**, `moe vram: 6,104→2,046.0 ms`, **2.98×**).
  - `b96k_104k.txt` (`103,809 tok`): `830.1 →` **`1,032.5 tok/s` (`prof=1`) / `1,047.3 tok/s` (`prof=0`, `99.1 s`)** (**+24.4–26.2%**, **`>1K tok/s` at 104K context** in `737.4 MiB` RAM, `439.2 MiB` free VRAM, exact `OBSIDIAN-LYNX-9642`!).
- **Decode & long-context decode breakthrough (QSA sparse FlashDecode + self-token fix, W_pack auto 32-col for `M>=3`, SLM `asum`, W4A8 top-64 Zero-D2H LM head, `half8` GDN batch):**
  - Post-4K AR: `64.4 →` **`73.93 tok/s` med** (+14.8%); Post-16K AR: `48.2 →` **`68.39 tok/s` med** (+41.9%); Post-104K AR: `25.91 →` **`37.08 tok/s` med / `46.83` peak** (**+43.1% med / +63.5% peak**!).
  - Cold `prose` `hyb3` (`T=0`): `74.12/79.72 →` **`86.10 mean / 122.62 med / 175.96 peak`** (`al=0.370`, **+16.2% mean / +53.8% med**).
  - Cold `code` `hyb3` (`T=0`): `116.62/151.11 →` **`135.11 mean / 167.29 med / 258.95 peak`** (`al=0.699`, **+15.9% mean / +25.1% peak**).
  - Cold `json` `hyb3` (`T=0`): `109.83/151.97 →` **`110.96 mean / 164.62 med / 257.15 peak`** (**+8.3% med / +11.8% peak**).
  - Cold `file_edit` `hyb3`: `T=0` peak **`250.80`** (`97.16/122.88`, `al=0.496`); `T=0.6` 3-seed median **`92.91/118.28/188.06`** (`s777` `112.55/142.23`, `al=0.780`).
- **Key `v1.1` B580 architectural lessons:**
  1. Dequantizing EXL3 weights to an intermediate FP16 `w_f16` buffer stalled on 64.4 GB write+read traffic; fusing on-the-fly `BM=32 × BN=32` EXL3→XMX (`grf_size<256>`) slashed MoE VRAM compute **2.76–2.98×**.
  2. `16-col` ESIMD beats `32-col` at `M<=2` (+2.0–2.2% AR via WG occupancy), whereas `32-col` beats `16-col` at `M>=3` (+2.4–3.5% verify, −16.2% Test 16 `M=8 all8`); auto-gating at `M_z >= 3` captures both wins.
  3. Eager wide copy-verify (`M=9..32`, 8-slot GDN checkpoints, zero extra GDN VRAM) lost to graphed `M<=8` (`97.16` vs `88.09` clean VRAM on `file_edit`) due to eager launch overhead and mid-way draft misses — shipped opt-in behind `BATTLEMAGE_SPEC_COPY_WIDE=1` (`default=0`).
  4. `oneAPI 2026.3` `ocloc` folds masked 32-bit shifts/ORs into `@llvm.fshl` and fails VLD with multiple entry points; keep `esimd_shrd8_u32` byte-strided.
- **Remaining gap to `200+` sustained cold prose:** `code`/`json`/`file_edit` now **burst `251–259 tok/s`** and `prose` hits **`122.62 med / 175.96 peak`**, while sustained cold prose (`86.10 mean`) still needs either a graph-captured wide/fused `M=8` MoE+GDN pass or a higher-`AL` prose drafter (`AL >= 3.0–3.6`) to stay above `200 tok/s` continuously.
