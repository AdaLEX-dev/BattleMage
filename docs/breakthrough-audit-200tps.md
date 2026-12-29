# Deep Architecture Audit & Breakthrough Research (v0.9.8 → 200+ tok/s)

> **Scope:** Audited at `v1.0.5` (`f1152a9`, Phase D) on Intel Arc B580 (`bmg-g21`, 12 GB VRAM / 11,875 MiB allocatable, 456 GB/s GDDR6, 16.65 GiB host RAM, Ryzen 5 5600, Windows 11, Micron 2550 NVMe). Sources inspected directly from local `references/` clones and scratch clones (`xe-serve`, `tandem.cpp`, `Betelgeuse`, `ArcAngel`) plus official Hugging Face model cards/APIs (`Glimpse`, `sagittarius-a`, `toriset EXL3 2.0 v2`, `SergiioB PLE`). Licenses preserved: **Apache-2.0** for `xe-serve` / `Glimpse-Qwen4-35B-A3B` / `sagittarius-a` / `BasinKV`, **MIT** for `tandem.cpp` / `Betelgeuse` / `ArcAngel` / `SoloSpec` base, **MIT/Apache-2.0** for `ExLlamaV3` / `Basalt`.

> **Related docs:** [`docs/README.md`](README.md) · [`docs/roadmap.md`](roadmap.md) · [`docs/qwen4-roadmap.md`](qwen4-roadmap.md) · [`docs/battletendency-bake.md`](battletendency-bake.md) · [`docs/MEMORY_MAP.md`](MEMORY_MAP.md).

> **Environment audit notes (no guesses):**
> - `references/` contains local clones for `Basalt`, `ExLlamaV2`, `ExLlamaV3`, `ggml`, `ik_llama.cpp`, `KTransformers`, `llama.cpp`, `MLC-LLM`, `Strata`, `TensorRT-LLM`.
> - No local clones existed for `xe-serve`, `tandem.cpp`, `Betelgeuse`, `ArcAngel`; they were shallow-cloned into the conversation scratch dir (`upstream/xe-serve`, `upstream/tandem.cpp`, `upstream/Betelgeuse`, `upstream/ArcAngel`).
> - `SergiioB/Glimpse-Qwen4-35B-A3B` and `Betelgeuse-AI/sagittarius-a` are Hugging Face model repos (GitHub 404); their READMEs, `config.json`, `TRAINING-GUIDE.md`, and file trees were fetched via the official HF API.
> - `NVlabs/SoloSpec` is public on GitHub; `sagittarius-a` (applied to RTX 3060) is a checkpoint; `SharkQuant/Qwen4-35B-A3B-SoloSpec` (`520 MB` adapter) is experimental with no claimed speedup yet.
> - **Local runtime lock:** Intel Arc B580 driver is `32.0.101.9261` (Nov 2026) with Level Zero runtime `1.34.0`; oneAPI 2026.3 (`icpx`/`ocloc`). Session is **non-administrator** (`IsAdmin: False`), so OS/driver updates, PawnIO E-SMBus fan control (`open_hr=0x80070005`), and machine-wide software installs are unavailable without operator approval; no fan profile was modified.

---

## 1. B580 Hardware Roofline Math & Gap to 200+ tok/s Sustained

### 1.1 Active Weight Traffic per Decode Token

Qwen4-35B-A3B (`40` trunk layers, `256` experts/layer, top-8, `ff=512`, `embd=2048`, 475 non-expert tensors = `1,241.86 MiB` BMG-Q4 resident):

- Routed expert weights per active expert: `3 × 512 × 2048 = 3,145,728` params.
- Active routed params/token: `40 × 8 × 3,145,728 = 1,006,632,960` params (`1.0066 B`).
- Dense resident trunk (HC, GDN, QSA, routers, shared experts, PLE projections, LM head): `1,302.2 MB` (at `4.5 bpw` BMG-Q4); magma hybrid trunk assumption: `~2,000 MB`.
- Practical B580 GDDR6 sustained bandwidth: `~80%` of `456 GB/s` = `365 GB/s` (dense STREAM/L2 efficiency; `xe-serve` measures `80.7%` end-to-end dense decode on B70).

| Format | bpw | Routed active MB/tok | Dense trunk MB/tok | Total active MB/tok | Peak theoretical (`456 GB/s`) | 80% MBU (`365 GB/s`) | 10,240 experts total (MiB) | Fits 11.87 GiB VRAM? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **BMG-Q4** (`q4` group-32) | 4.50 | 566.23 | 1,302.18 | **1,868.4** | 4.10 ms (**244.1 tok/s**) | 5.12 ms (**195.2 tok/s**) | 17,280 | No (5,080 slots ≈ 49.6%) |
| **BMG-Q3** (`q3` group-32) | 3.50 | 440.40 | 1,302.18 | **1,742.6** | 3.82 ms (**261.7 tok/s**) | 4.78 ms (**209.3 tok/s**) | 13,440 | No (~6,520 slots ≈ 63.7%) |
| **BMG-Q2** (`q2` group-32) | 2.50 | 314.57 | 1,302.18 | **1,616.8** | 3.55 ms (**282.0 tok/s**) | 4.43 ms (**225.6 tok/s**) | ~9,600 | Near-fit (9,112 slots w/ 768M margin; 100% w/ spill) |
| **EXL3 2.65** (`2.65bpw_h4_ng8`) | 2.65 | 333.45 | 2,000.0 | **2,333.4** | 5.12 ms (195.4 tok/s) | 6.40 ms (156.3 tok/s) | 15.8 GiB (all) | No (experts ~9.8 GiB + trunk) |
| **EXL3 2.17** (`2.17bpw_h3_ng8`) | 2.17 | 273.05 | 2,000.0 | **2,273.1** | 4.98 ms (200.6 tok/s) | 6.23 ms (160.5 tok/s) | 10.91 GB text | No (experts ~10.2 GiB + trunk) |
| **EXL3 2.00** (`v2`) | 2.00 | 251.66 | 2,000.0 | **2,251.7** | 4.94 ms (202.5 tok/s) | 6.17 ms (162.0 tok/s) | 11.57 GB text | No (experts ~9.7 GiB + trunk) |

**Key finding:** On 12 GB B580, the two factors blocking 200+ tok/s sustained from 1 cold shot are:

1. **Residency wall:** `BMG-Q4` only holds 5,080/10,240 experts in VRAM (49.6%) and ~2,830 in pinned RAM (27.6%) → 22.8% (2,330 experts) miss to disk/CPU. Every non-VRAM expert adds PCIe DMA / NVMe / CPU-miss latency **and** extra bytes over a 14 GB/s PCIe 4.0 x8 link. Moving cold output to **Q2** (`0.9375 MiB`/expert → up to 9,112 VRAM slots + 2,830 pinned = 100% VRAM+RAM coverage, `0` disk hits) removes the entire miss tax while also dropping active routed traffic by `251.7 MB/tok` (`-0.55 ms/tok` at 456 GB/s).
2. **Arithmetic intensity & speculative multiplier:** Even a 100%-resident `BMG-Q4` decode is physically capped at `4.10 ms/tok` (`244 tok/s` peak, `195 tok/s` at 80% MBU) before KV, GDN, dispatch, and sampling. `BMG-Q3` at 80% MBU hits `209 tok/s`; `BMG-Q2` hits `225 tok/s`. Reaching `200–250+` sustained **with real `T>0` sampling** and `ndiff = 0` requires either a high-acceptance drafter (`DFlash-2`/`Glimpse v1`/`sagittarius-a` at `3–6+` accepted tokens per verify step) to amortize each weight read over 2–4+ emitted tokens, or aggressive Q3/Q2 residency + low-overhead graph replay.

### 1.2 Exact Gap Breakdown to 200+ tok/s Sustained Cold Prose

For a 1-token serial decode step on `BMG-Q4` at our current `v1.0.5` (`f1152a9`):
- Warm 16-tok plain AR decode: **~126.7 tok/s** = `7.89 ms/tok`.
- Roofline target at `200 tok/s`: `5.00 ms/tok` (we are **`+2.89 ms/tok` above target**).
- At `BMG-Q4` 80% MBU weight read alone = `5.12 ms/tok` → even zero overhead cannot clear `200 tok/s` plain serial on Q4. With spec multiplier 2.5× (2.5 emitted tokens/verify), effective output reaches `~300–400 tok/s`.

| Cost bucket | Current `BMG-Q4` AR (`ms/tok`) | Roofline (`ms/tok`) | Gap (`ms/tok`) | Primary cause & attack in Tracks A–D |
|---|---:|---:|---:|---|
| **Weight read (VRAM + dense)** | ~4.0–4.5 | 3.55–4.10 | 0.2–0.5 | Kernel MBU ~80–90%; `Q2`/`Q3` cuts routed MB by `-0.30 to -0.46 GB/tok` |
| **Non-VRAM miss penalty (spill/DMA/disk/CPU)** | **~1.2–1.8** | 0.00 | **+1.2–1.8** | Only 49.6% VRAM slots; ~1,300–2,000 spill hits/16 tok even in 0-miss runs; **Track B Q2/100%-resident + VMM/lend** |
| **KV / QSA / GDN state reads** | ~0.6–0.9 | ~0.30 | +0.3–0.6 | GDN state `30 MiB` FP16 read+write; QSA top-k at 96K; QSA Python/PyTorch? No—our SYCL; `k8v4`/L2/host-KV in **Track D** |
| **Dispatch / graph / sync / staging** | ~0.6–1.0 | ~0.15 | +0.45–0.85 | `G2` (`0` unguarded sync), `G3` (`0` warm heap allocs), true pinned USM staging in **Track A** |
| **D2H readback / sampling / grammar** | ~0.25–0.45 | ~0.02 | +0.23–0.43 | Full `248,320`-float (`993 KiB`) logits copied + host sampling; `Zero-D2H` top-64 `516 B` in **Track A** |
| **Cold-shot miss penalty** | +0.5–2.0 (first tokens) | 0.0 | +0.5–2.0 | Uncached/evicted routes hit `.bmgq4`/NVMe; fixed by higher residency + async NVMe prefetch |
| **Speculative acceptance multiplier** | **1.0×** (`0` drafts default) | **2.0–3.0×** | — | `SPEC_MODE=0` default; integrating `DFlash-2`/`Glimpse v1`/`sagittarius-a` + adaptive `n=1..7` + batched verify in **Track C** |

---

## 2. Reference Project Audits

### 2.1 `SergiioB/xe-serve` (`v0.19.0`, Dec 23, 2026, Apache-2.0)

Inspected `CHANGELOG.md`, `docs/AGENT-UPGRADE-v0.19.0.md`, `docs/QUANTIZATION-TIERS.md`, `docs/QUANTIZATION-ROOFLINE.md`, `docs/DRAFTING-ARCHITECTURE.md`, `docs/GLIMPSE-TRAINING-GUIDE.md`, `src/qwen4_ngram.hpp`, `src/gpu_sampler_filter.hpp`, `src/qwen4_dflash2_config.hpp`, `src/qwen4_solospec.hpp`, `kernels/build_all.sh`.

- **0 B spill + zero-FP64 AOT audit:** `v0.19.0` pack has `47` modules (`38` required + `9` optional), `141` files (`47` `bmg_g21` + `47` `bmg_g31` binaries = **94 bmg binaries**, plus `47` `.spv`), **`1,281` unique kernels**, `0 B` spill on both `bmg_g21` and `bmg_g31`, and `0/47` `.spv` declaring `OpCapability Float64`. Their `build_all.sh` parses `.ze_info` and hard-fails if any kernel has `spill_size > 0` or `Float64`.
- **Incremental `ocloc` caching (`#347`):** `15.45 s → 0.32 s` (`48.75×`). Battlemage needs the same verification script (`ocloc` `.ze_info` spill + Float64 scan) across our AOT kernels and cache unchanged module hashes.
- **Static hot-path gates `G2` / `G3`:** `G2` = `0` unguarded `sync()` inside recorded decode graphs; `G3` = `0` warm-step heap allocations. `CHANGELOG.md` tracks monotonic ratchets for `explicit_barrier_calls`, `host_visible_event_flags`, `ze_event_host_reset_calls`, `ze_queue_sync_calls`.
- **`Zero-D2H` GPU sampler & grammar bitmask:** `xe2_logit_sparse_penalties_f32`, `xe2_logit_bitmask_f32`, `xe2_sample_top64_draw` (`XeSamplerOutDev` 64 B/row). Moves penalties, `logit_bias` (`-100` hard veto), and grammar filtering on-GPU, cutting logit readback from `~600 KB` (full 248K float logits) to **~516 B** top-64 + metadata (`0 ULP` parity vs host filter).
- **3-tier `LM4` PLE (`ngram_lm4_row128.bin`, `9.54 GiB` vs `19.37 GiB` INT8 / `38.15 GiB` BF16):** Format `3` (`LM4_GLOBAL_ROW128`, `64 B/row` packed nibbles, `160,003,584` rows for Qwen4 = `9.54 GiB`), global **16-centroid FP32 Lloyd-Max codebook** stored in header `reserved[0..7]` (64 B), L1 BF16 LUT decode, zero Hadamard folding, **`20.12 dB` SQNR** in `qwen4_ngram.hpp:11` (`~20.1 dB`), unbuffered/`O_DIRECT` fast NVMe reads. Local `SergiioB/Qwen4-35B-A3B-PLE` files verified on HF: `ngram_lm4_row128.bin` = `10,240,233,472 B`, `ngram_int8_row128.bin` = `20,800,470,016 B`, `qwen4_mtp_1207_xebit4.safetensors` = `462,319,472 B`.
- **Memory & KV:** `ZC` shared-prefix KV (`XE_KV_ZEROCOPY_PREFIX=1`, `-89.4%` KV @ C=8, `9.45×` lower), `k8v4` asymmetric KV (`INT8 K`, `INT4 V`, `~2.6×`), `--kv-resident`, `XE_GDN_SSTATE=bf16` (`60 → 30 MiB/slot`, `+5.1%` decode at 65K), batched all-layer GDN `commit_verify` (`#346`), `C-RHT-2b` 4M QSA index (`340 MiB` vs `2.50 GiB`, `7.53×`), `--moe-kv-lend` (`#380`), Layer-Major prefill + post-Slab-Loan re-warm (`#387/#386/#332`), Union 3-tier residency `#400` (`XE_MOE_UNION=1`; `11.2 GiB` B580 sim: `1.16×–1.48×` decode / `2.20×–6.85×` prefill, `ndiff = 0`).
- **Driver / runtime VRAM budget:** Intel Compute Runtime `26.44.40734.8` pinned in `xe-serve` gave `+0.95 GiB` usable VRAM on B70 (`AGENT-UPGRADE-v0.19.0.md`). Our B580 runs driver `32.0.101.9261` (`1.18.40674+3` reported by SYCL). Track A will query DXGI `QueryVideoMemoryInfo` budget directly and log usable dedicated VRAM before/after model load.
- **Pure Level Zero escape-hatch spike:** `xe-serve` uses raw L0 in-order command lists + deferred commits (`optimization_playbook.md`), no SYCL. Before deciding whether pure L0 is worth pursuing, Track A measures Battlemage's actual SYCL command-graph submission cost per decode step (`us/tok`) vs raw Level Zero (ArcAngel's `PERF.md` shows ~3 µs/launch on B580, host submission off critical path on dense/MoE streaming — adding a 20 µs spin × 375 launches only cost ~0.5 ms/tok).
- **Skipped (single-card scope):** multi-GPU (`--tp 2`, `--ep 2`, `--pp auto`) and `bmg_g31`/Pro B70-only `L2-Strip`.

### 2.2 `ExLlamaV3` / `EXL3` + `magma` Hybrid + `DFly2.1`

- **27-checkpoint Pareto study (xecores/xe-serve `QUANTIZATION-TIERS.md`):** All 11 Pareto-frontier checkpoints (`10.2–25.05 GiB`) are trellis formats; no XeBit checkpoint appears. `EXL3` reaches `23.67–23.70 dB` at `4.07–4.09 bpw` vs `XeBit` `22.17–22.22 dB` at `4.27–4.31 bpw` (`~0.45 bpw` net advantage, `0.41 dB` below Shannon bound). `EXL3 4.17` is `1.08 GiB` smaller than `XeBit4.9`.
- **Public 2-bit-class Qwen4 EXL3 checkpoints (verified via HF API + README):**
  - `turboderp/Qwen4-35B-A3B-exl3` `2.17 bpw`: `10.91 GB` text, macro KL `0.1185`, top-1 `90.53%`, 4-seed tasks `19.5±3.3` (greedy 20/27), `2,825` tok/solved, 37% shorter thinking than v1.
  - `toriset/Qwen4-35B-A3B-EXL3-2.0bpw-v2`: `11.57 GB` text (`11,570,455,498 B`), macro KL `0.0948`, top-1 `91.93%`, 8-seed tasks `18.8±2.6` (greedy 20/27), `1,889` tok/solved, arithmetic exact match `48.8% → 73.6%` (BF16 `79.1%`), `-37%` reasoning tokens vs v1; beats `UD-IQ2_XXS` (KL `0.0987`, top-1 `91.29%`), `Mia-AiLab` 2.0bpw (KL `0.1097`, top-1 `91.12%`), and `GSQ-RCO IQ2_S` (KL `0.1143`, top-1 `90.87%`).
  - `Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw`: `11.36 GB` text, macro KL `0.1097`, top-1 `91.12%`.
- **`magma` hybrid recipe (Dec 28, 2026):** `EXL3` routed experts (`~8.1 GB`) + higher-precision GGUF non-expert trunk (`~2 GB`) + disk/RAM PLE. Slashes trunk to ~2 GB while keeping EXL3's trellis efficiency for experts.
- **`DFly2.1` (`ExLlamaV3 v1.7.6`):** zero-extra-KV drafter design reusing target KV + sparse indices, constant draft cost across `96K+`. Local `references/ExLlamaV3/exllamav3/architecture/dflash2.py` and `references/Basalt/src/models/qwen4exp/decode/dflash2.cpp` provide reference block-input (`[anchor, mask × (block_size-1)]`), selector walk with top-k candidates (`selector_rank`, `selector_top_k`, `qmap="target_hidden"`, `target_layer_ids`), and window bounds.
- **`BattleTendency` (`NemoChonk-Nano-95B` `3.12 bpw`):** `xe-serve` `#399` reports `EXL3 3.12` faster and cooler than MXFP4 (`132.4` vs `116.6 tok/s`, `-57 W`, `2.93` vs `3.83 J/tok` on 2×B70); `#302/#399/#406/#402` confirm mixed-bitrate EXL3 is the intended path for Phase 4.

### 2.3 Breakthrough Speculative Drafters (Main Multiplier to 200+)

- **`SergiioB/Glimpse-Qwen4-35B-A3B` (`v1`, Apache-2.0, initialized from `RadixArk/Qwen4-35B-A3B-Dflash2`):**
  - 5-layer parallel block drafter (`H=2048, I=6144, Hq=16, Hkv=2, head_dim=128, block_size=8 / K=7, window=2048`), `default_proj: "w4a16"` (g128 QAT, ~60% smaller than BF16/INT8), `target_layer_ids = [19, 23, 27, 31, 35]`, `causal_open` + `slot_pos_embed` + `inj_gate`.
  - Host-RAM `AR32` causal micro-decoder (`gru_attn_v1`, `ar_dim=256, ar_ffn=384, 4 heads`, `selector_top_k=64`, 16K O(1) suffix-copy ring) captures intra-block token dependencies at zero VRAM cost. `compact_vocab_size=65536` (16-row aligned `dflash_vocab_map.i32` 262,144 B, 4,096 blocks + 4,096 dynamic ring; CJK coverage `<58% → 84.5–85.2%`). Hardware-adaptive LM head: `compact-int8-inplace` on ≥22 GiB, `target-exl3` (0 extra VRAM) on 10–16 GB cards like B580.
  - Verified `1× B70` real sampling (`T=1.0, top_p=0.95, top_k=20`) vs stock DFlash-2: prose `184.65`, code `264.07` (+27.4%), refactor `258.81`, math `335.63`, think `257.12`, code_edit `329.42`, json_tools `301.94` → **EN avg `275.95`** (`2.18×` plain, `+8.7%` over stock DFlash2); 7-lang ML avg `196.98`; B580 VRAM-cap sim (`11.2 GiB`): `151.6 tok/s` (`1.60×` plain). `ndiff = 0` lossless greedy parity verified at `C=1,4,2×B70`. File `model.safetensors` = `798,977,512 B`.
- **`Betelgeuse-AI/sagittarius-a` (`Qwen4-35B-A3B-DFlash2-MXFP4.gguf`):**
  - File size verified `221,253,280 B` (**211 MiB**; 210,301,952 tensor bytes), 5 blocks, 81 tensors, MXFP4 (GGUF type 15), BF16 draft KV at runtime.
  - RTX 3060 12 GB + 16 GB DDR4 (i5-12400, `UD-IQ4_XS`): coding batched verifier `63.3 → 195.3 tok/s` peak (~190 sustained, 110/112 accepted); adaptive prose `104.7`; Rust thinking chat `98.9` (393/559 accepted). Recommended flags: `--spec-verify batched --spec-draft-adaptive --spec-draft-n-max 7 --spec-draft-n-min 1 --spec-draft-n-ubatch 64`.
  - **Caveat:** Betelgeuse documents batched verification as "not bitwise-identical to sequential verification on every prompt". Battlemage's contract requires `ndiff = 0` lossless rejection sampling (`verify_batch` already implements exact Leviathan-Chen); our drafter adapter must preserve that.
- **`NVlabs/SoloSpec` (Dec 14, 2026, MIT):**
  - One-pass verify-while-draft schedule (drafting next block shares the current verification forward pass) + LiteTree candidate ranking. `SharkQuant/Qwen4-35B-A3B-SoloSpec` `520 MB` LoRA is experimental; steal the *scheduling algorithm* / LiteTree candidate structure, not the unbaked adapter. `xe-serve`'s `src/solospec.hpp` / `src/qwen4_solospec.hpp` implements a zero-VRAM host-RAM 6-order echo memory (`{8,6,4,3,2,1}`, `12 MiB/req`) + Jacobi carry + adaptive backoff — Battlemage's suffix n-gram drafter (`SPEC_MODE=3`) already seeds this direction and can add adaptive depth + carry.

### 2.4 `tandem.cpp` (`v0.7.3` Dec 18 → `v0.8.0` Dec 29, MIT) & `Betelgeuse` (`v0.10.1`/`0.10.2`, MIT)

- **VMM expert-cache VRAM lending during prompt/prefill:** `tandem.cpp` uses CUDA VMM sub-allocations; `ArcAngel/src/qwen4.cpp:2332–2489` implements `lend_begin` (`Q4_NO_LEND=1` to disable): with a 4,096-token chunk, the last `V` slots of each layer's cache double as prompt scratch + staging (`S_total` cache slots, `V` lent, `S1 = S_total - V` kept) while non-VRAM experts stream through. ArcAngel B580 96K Q4 fits **86/87 slots** with lending vs ~? without. Battlemage already has Layer-Major 4K macro-window and `DXGI_ARENA`; Track B tests lending compact scratch/staging against VRAM slot count.
- **Pinned / USM-host staging audit:** `tandem.cpp` AMD port cut per-queue H2D overhead `7.5 µs → 0.8–0.9 µs` with true pinned host buffers/128 KiB queues. Battlemage's `pre_moe_stage_host[2]` is declared `PinnedBuf<uint8_t>` (needs confirmation that `PinnedBuf` uses `sycl::malloc_host` on B580 and never falls back to pageable `std::vector`). `h2d_wait` in our Phase C profile was only `0.05 ms`, while `disp` was `369.7 ms` across 71 waves (73 waves × `STAGE_SLOTS=64`); `ASYNC_H2D=1` is implemented with `pre_moe_stage_dev_b` and gave `-2.8%` opt-in (`+108 MiB` VRAM).
- **`--plan` / `--dry-run` placement & calibration printout:** `tandem.cpp` `--tandem-plan` prints exact VRAM/RAM/slots, MTP head, and equivalent flags before loading. Track D adds Battlemage `--plan` printing DXGI free VRAM, expert slots (Q4/Q3/Q2), pinned spillover, `.bmgq4/.bmgq3/.bmgq2` cache coverage, LM4 PLE option, Dec 7 `blk.40` MTP hash/status, active env defaults.
- **Separate Dec 7 MTP head vs built-in layer:** `SergiioB/Qwen4-35B-A3B-PLE` ships `qwen4_mtp_1207_xebit4.safetensors` (441 MiB, `462,319,472 B`); `xe-serve` uses `--mtp-weights` plus `--mtp-k 2/3`. Battlemage's built-in GGUF `blk.40` (`qwen4-mtp-experts.bmgq4` 432 MiB VRAM) is already loaded in VRAM; on tight cards Track B tests parking MTP experts in RAM (`MTP_EXPERT_SLOTS` already exists).
- **6-core CPU contention rule:** `tandem.cpp` disables EAGLE3 below 10 cores; our B580 already saw `BATTLEMAGE_PREFILL_CPU_TAIL=1` stall prefill by `+1.19 s`. Keep CPU off decode critical path; Ryzen 5 5600 (6C/12T) must not do CPU expert compute during GPU decode.
- **`BasinKV` (Betelgeuse, Apache-2.0, pin `b57cbb9e...`):** pinned host-backed quantized KV (NVFP4 KV `--kv-host-mib 3072 --kv-hot-mib 64`) for `256K–512K+`; `docs/betelgeuse-512k.md` shows 512K exact recall and 1,048,576-token extension with 4,050 MiB free RAM. Track D prototypes host-backed quantized KV + cold-shot OS/NVMe prefetch for 128K–256K+ on 12 GB.

### 2.5 `ArcAngel` (`v1.2.1` Dec 12 / local clone `v1.3.0` Dec 20, MIT)

From `cards-qwen4.tsv`, `README.md`, `PERF.md`, `src/qwen4.cpp`:

- **Arc B580 96K recipes:** `Q2` (`UD-Q2_K_XL`, 8-bit KV, `129` slots) = short `92` / new code `118` / file rewrite `164`; `Q4` (`UD-Q4_K_XL`, 4-bit KV, `86` slots) = `81 / 101 / 145`; prefill reading `4k/30k/90k` Q4 = `1,348 / 1,424 / 1,436` (`v1.2.1` public prefill `1,056–1,064`; `Q2` prefill `1,296–1,302`). Experts always live in pinned RAM (`Q2: 12.8 GiB`, `Q4: 20.4 GiB`), hot cache in VRAM (`52 MB`/slot Q2, `82 MB`/slot Q4; 256 slots = full set). With `lend_begin`, prompt scratch/staging are lent from the last cache slots.
- **Copy drafting + DFlash2 (`0.3 GB` VRAM):** greedy GPU `argmax` verification (32-row head tiles, up to 511 tokens/check), partial-keep long-reply replay of recurrent layers only (`64/128` kept = `36 ms` vs `380 ms` full rerun), adaptive check size (16→511 after full hit, 4× growth after partial break). Fresh-text check cost: 1→30 ms, 2→45, 4→69, 8→120, 16→202, 32→319, 64→513, 128→824 ms.
- **Repacked K-quants:** Battlemage's `BMG-Q4`/`BMG-Q3` SOA group-32 is already a repacked format with fast XMX decode/prefill kernels; adding `BMG-Q2` (2.5 bpw group-32) is the direct path to 100% VRAM+RAM residency on 12 GB.
- **Why our Q4 file-edit mean (`92.6`) trailed ArcAngel's `145`:** On 12 GB B580, our Q4 `5,080/10,240` VRAM slots (49.6%) + 2,830 pinned (27.6%) left **2,330 cold experts** on NVMe/CPU; the file-edit workload hit `249` CPU misses and `23,937` spill hits during 255 tokens (each miss runs CPU Q4 fallback and each spill goes PCIe). ArcAngel held all experts in 20.4 GiB pinned RAM and ran AVX2 CPU kernels beside the GPU, closing misses at CPU speed instead of NVMe. On our 16 GB PC we cannot hold 20.4 GiB pinned; **Track B's `BMG-Q2` (100% VRAM+RAM coverage at ~9.6 GiB total) eliminates disk misses and cuts PCIe spill hits, and `BMG-Q3` + spillover puts 91%+ in VRAM**. Track C DFlash-2/Glimpse adds the multiplier bottom-line.

---

## 3. Actionable Engineering Plan (Stage 2 Tracks)

- **Track A — Hot-path hygiene & `Zero-D2H`:** `_dupenv_s` warning cleanup (`tools/main.cpp`, `qwen4_gpu.cpp`), `BATTLEMAGE_QSA_FD_NSPLIT` fixed split parity (`ndiff = 0`), `ocloc` 0 B spill + 0 Float64 AOT scan across hot kernels, `G2` `G3` audit, pinned H2D verification + `ASYNC_H2D=1` default optional, `Zero-D2H` GPU top-64 sampler + grammar bitmask (`BATTLEMAGE_ZERO_D2H=1`), optional 4-bit Lloyd-Max PLE (`.bmgple`) generator/loader.
- **Track B — Residency wall:** Native `BMG-Q2` (2.5 bpw group-32, `BMG20001`/slot bit 29?) + `EXPERT_Q2=0/1/2` (hot Q3/Q4 + cold Q2) + GPU Q2→Q4 prefill unpack + Q2 decode dot; test `q3_0`, `q3_1_25`, `q3_2`, `q2_0`, `q2_1`, `q2_2` on KL divergence, greedy coding/JSON/math, cold-shot miss counts, VRAM/RAM headroom. Evaluate EXL3 `mul1` prototype only if BMG-Q2 fails quality gate or `mul1` beats it on spill/MBU. Test VMM/slot-lending scratch during prefill.
- **Track C — Speculative multiplier:** Lightweight DFlash-2 / Glimpse `v1` block-diffusion drafter backend (`BATTLEMAGE_DFLASH_DIR=<dir>`, `BATTLEMAGE_DFLASH_K=1..7`, `BATTLEMAGE_DFLASH_ADAPTIVE=1`) reusing our existing `verify_batch` (`MAX_M=8`), `kv_q8`, `verify_graphs_`, and exact Leviathan-Chen rejection sampling (`ndiff = 0`). Test with `Glimpse` (`model.safetensors` 799 MB, W4A16 g128) or `sagittarius-a` (`221 MB` MXFP4 GGUF) — whichever parses cleanly and fits our 12 GB / 16 GB budget. Pair with adaptive draft depth (`n_min=1..n_max=7`) and miss-aware width guard. Also prototype one-pass verify-while-draft / LiteTree candidate ranking if needed.
- **Track D — API, `--plan`, extreme context:** Finish `docs/architecture-seams.md`, add `--plan` / `--dry-run` output, ship loopback-only (`127.0.0.1`) OpenAI-compatible HTTP SSE API (`/v1/chat/completions`) with `Zero-D2H` grammar/JSON bitmask, `ToolLoopGuard`, `--thinking-budget-message` + exact reasoning-budget truncation, 15 s SSE keep-alive. Prototype `k8v4` (`INT8 K + INT4 V`), `BF16` GDN `S_state`, host-backed streaming KV for 128K–256K+.

---

## 4. Verified Reference Links & Clones

- Local scratch clones (not committed): `xe-serve` (Apache-2.0), `tandem.cpp` (MIT), `Betelgeuse` (MIT), `ArcAngel` (MIT).
- Hugging Face model cards audited via API: `SergiioB/Glimpse-Qwen4-35B-A3B`, `Betelgeuse-AI/sagittarius-a`, `turboderp/Qwen4-35B-A3B-exl3`, `toriset/Qwen4-35B-A3B-EXL3-2.0bpw-v2`, `SergiioB/Qwen4-35B-A3B-PLE`.
- Local repo references: `references/ExLlamaV3/exllamav3/architecture/dflash2.py`, `references/Basalt/src/models/qwen4exp/decode/dflash2.cpp`, `references/Basalt/docs/precision/exl3.md`.
