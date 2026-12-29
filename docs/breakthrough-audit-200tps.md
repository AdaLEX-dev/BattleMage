# Breakthrough Audit: Pushing Qwen4 (Intel Arc B580, 12 GB VRAM / 16 GB Host) Toward 200+ tok/s

*Stage 1 research and roofline deliverable for Battlemage v1.0.5 `f1152a9` → v1.1+. Cross-linked from [`docs/README.md`](README.md), [`docs/qwen4-roadmap.md`](qwen4-roadmap.md), [`docs/roadmap.md`](roadmap.md), and [`docs/battletendency-bake.md`](battletendency-bake.md).*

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

### Track C — Speculative multiplier: DFlash-2 (`sagittarius-a.gguf`, 395M) vs MTP
- `scratch/upstream/sagittarius-a.gguf` parsed: `dflash` 5-layer drafter (arch `dflash`, `block_count=5`, `embd=2048`, `ffn=6144`, `heads=16`, `kv_heads=2`, `head_dim=128`, `block_size=8`, `conv_kernel=2`, `conv_group=16`, `selector_rank=256`, `selector_top_k=16`, `target_layers=[20,24,28,32,36]`, `sliding_window=2048`, `mask_token_id=248077`, 81 tensors, type 39 MXFP4 + F32 norms/convs, ~221 MB). Note: `enc.output_norm` is F32 scalar/dummy in GGUF header (`dims=(2048,)`); norm math in GGUF transformer path applies `enc.output_norm` only when MB-dim or dedicated encoder exists — actual reference math (from `xe-serve/nc_dflash.hpp`): capture `fc.weight (2048×10240)` over the 5 target-layer taps, RMSNorm, 5 conv+attn+FFN blocks (2-tap grouped conv with `attn_conv_base/proj`, `ffn_conv_base/proj`), final `output_norm`, `selector_hidden (256×2048)` projection, `selector_predecessor/successor (248320×256)` codebook top-16 selector, `q4df_topk16` candidate logits from target LM head. Implementing the full 395M GGUF executor in Battlemage (MXFP4 transcode + conv blocks + KV ring + selector) requires substantial new kernel plumbing (estimated 2.5–4k lines); pending Track C stage.

### Track D — API, long context, seams
- `--plan` / `--dry-run` implemented and verified.
- Planned: loopback `127.0.0.1` OpenAI SSE server (`/v1/chat/completions`, `/v1/models`, `/health`), JSON grammar bitmask using existing `kernel_logit_bitmask_f32`, `ToolLoopGuard`, `--thinking-budget-message`, `k8v4` KV / BF16 GDN state (`30→15 MiB/slot`, `BATTLEMAGE_GDN_FP32_STATE` exists), host-backed streaming KV prototype, and minimal architecture seams (`hc_streams`, recurrent mixer, QSA/indexer, MoE layout, MTP head).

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

*See [`docs/qwen4-roadmap.md`](qwen4-roadmap.md) for full milestone history and [`docs/roadmap.md`](roadmap.md) for Phases 1–9.*
