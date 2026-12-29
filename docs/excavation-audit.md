# Battlemage Qwen4-35B-A3B Excavation & Roofline Audit (`59ac02f`)

*Stage 1–3 evidence dossier for closing Battlemage's Arc B580 (`bmg-g21`, 12 GB VRAM / 456 GB/s GDDR6, 16 GB DDR4) roofline gap and beating `itstxl/arcangel` + `SergiioB/xe-serve`. Clean baseline checkpoint: **`59ac02f`** (`experimental`, `EXL3 2.0 W_pack`, `EXPERT_USAGE=0`, `DXGI=1`, `0` spill / `0` disk / `0` cpu).*

---

## 1. Stage 1 — Deep Internal Profiling (`59ac02f`)

### 1.1 `M=1` AR Breakdown (`cold_prose.txt`, `BATTLEMAGE_QWEN4_SUBPROFILE=1`, `DEBUG_TRACE`)

*Note: eager subprofile runs at `58.5 tok/s` (`17.10 ms/tok` due to per-phase `q.wait()`); graphed `M=1` AR runs at **`81.18 tok/s` (`12.32 ms/tok`)**.*

| Subsystem | Sub-phase | Eager ms/tok | Share of `12.32 ms` (scaled) / Note |
|---|---|---:|---|
| **PLE (1L)** | `prefetch=0.281 dequant=0.019 h2d_f16=0.026 kv_lin=0.045 post=0.039` | **0.410 ms** | host prefetch dominates |
| **FFN (40L)** | `moe_p1=5.632` (`W_pack` EXL3 2.0) | **5.632 ms** | ~45.7% — #1 single kernel family |
| **FFN (40L)** | `hc=1.724` (`xn=0.522 wd=0.606 wu=0.587`) | **1.724 ms** | `xn + wd + wu` unfused across 40L |
| **GDN (30L)** | `hc=0.789 proj=1.531 prep=0.416 state=0.711 norm_gate=0.300 out_comb=0.728` | **4.475 ms** | `hc` + `proj` + `state` + `out_comb` |
| **QSA (10L)** | `hc=0.257 proj_idx=0.188 proj_qkv=0.434 prep_norm=0.193 idx_topk=0.105 attn=0.426 wo_comb=0.258` | **1.861 ms** | dense QSA |
| **LM+SNAP** | `hc=0.025 head=0.646 argmax=0.024` | **0.695 ms** | 248,320-row `output.weight` |
| **Total `HC` (81 sites)** | `1.724 (FFN) + 0.789 (GDN) + 0.257 (QSA) + 0.025 (LM)` | **2.795 ms** | **Unfused HC is ~18.9% of total eager time** |

### 1.2 Eager `[vprof M=8]` & `[vprof M=4]` Breakdown (`cold_prose.txt`, `q_fib_off.txt`, `EXL3 2.0 W_pack`)

| Mode / Workload | `M` | `tot` | `ple` | `gdn_hc` | `gdn_p` | `gdn_r` | `qsa_hc` | `qsa_pa` | `moe_hc` | `moe_rt` | `moe_k` | `df` | `lm` | **`sum_hc`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sag` prose | 8 | **37.39–38.81** | 0.18 | 2.15–2.54 | 2.98–3.18 | 3.98–4.45 | 0.72–0.78 | 1.90–2.03 | 2.80–3.03 | 0.74–0.81 | **19.33–21.13** | 0.17 | 1.89–1.90 | **5.67–6.35** |
| `glimpse` W4A16 prose | 8 | **36.92–38.77** | 0.19 | 2.14–2.18 | 2.99–3.31 | 3.97–4.31 | 0.71–0.74 | 1.90–1.97 | 2.79–2.91 | 0.74–0.76 | **19.36–20.86** | 0.17 | 1.89–2.32 | **5.64–5.83** |
| `sag` fib | 8 | **37.35–38.27** | 0.19 | 2.13–2.21 | 2.99–3.00 | 3.98–4.77 | 0.70–0.72 | 1.83–1.85 | 2.80–2.81 | 0.74 | **19.90–19.94** | 0.17 | 1.89 | **5.63–5.74** |
| `glimpse` W4A16 fib | 8 | **36.65–38.18** | 0.18 | 2.14–2.55 | 2.99–3.22 | 3.97–5.02 | 0.71 | 1.84–1.94 | 2.80–2.81 | 0.75 | **18.69–19.47** | 0.17 | 1.89 | **5.65–6.07** |
| `glimpse` W4A8 fib | 8 | **36.80–38.40** | 0.18 | 2.20–2.55 | 3.00 | 3.99–4.79 | 0.71–0.73 | 1.84–1.85 | 2.82–2.93 | 0.77 | **18.78–19.88** | 0.17 | 1.89–1.99 | **5.73–6.21** |
| **`MTP K=3` prose** | **4** | **26.30–27.88** | 0.11 | 2.40–2.44 | 1.90–1.91 | 2.41–2.53 | 0.80–0.82 | 1.27–1.40 | 3.21–3.52 | 0.59–0.61 | **12.32–13.73** | 0.00 | 1.26–1.27 | **6.41–6.78** |
| `MTP K=3` prose | 3 | **24.13** | 0.09 | 2.44 | 1.72 | 2.07 | 0.80 | 1.17 | 3.33 | 0.57 | **10.78** | 0.00 | 1.16 | **6.57** |

- **Key finding #1:** `sum_hc = gdn_hc + qsa_hc + moe_hc` is **`5.64–6.35 ms` at `M=8` (15–16%)** and **`6.41–6.78 ms` at `M=4` (23–25%!!)** — almost identical in cost to `M=1` unfused `HC`, meaning `HC` is **heavily launch- and bandwidth-bound** and wastes ~3–4 ms/round!
- **Key finding #2:** `moe_k` (`W_pack`) is **`19.3–20.9 ms` at `M=8`** (~52%) and **`12.3–13.7 ms` at `M=4`** (~48%), vs the B580 `456 GB/s` 70%-BW floor of `~5.0–8.4 ms` (`ne=45` unique experts/layer).
- **Key finding #3:** `lm_head` jumps `0.65 ms (M=1) -> 1.27 ms (M=4) -> 1.90 ms (M=8)` (almost 3× linear scaling on a matrix whose 456 GB/s single-read floor is `~0.8 ms`!).

### 1.3 `[dfprof]` Draft Breakdown & Root Cause of `Glimpse v1`'s `+3.5–6.0 ms/round` Tax

| Drafter | Mode | `K` | `gpu` (ms) | `5L` | `lm` | `tk` | `sel` | `host` (ms) | `tot` (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sagittarius-a` (`W4A8=1`) | eager | 7 | 3.21–3.26 | 1.36–1.44 | 0.91–0.94 | 0.83 | **0.07** | 0.20–1.70 | 3.45–4.96 |
| `sagittarius-a` (`W4A8=1`) | **graph** | 7 | **2.99–3.05** | — | — | — | — | 0.68–3.11 | **3.71–4.70** |
| `Glimpse v1` (`W4A16`) | eager | 7 | 3.17–3.35 | 1.59–1.77 | 0.38–0.39 | **0.24** | **0.96** | 0.23–0.34 | 3.44–3.64 |
| `Glimpse v1` (`W4A16`) | **graph** | 7 | **3.08–3.10** | — | — | — | — | **0.21–0.28** | **3.32–3.33** |
| **`Glimpse v1` (`W4A8=1`)** | **eager** | 7 | **2.78–2.95** | **1.28–1.31** | **0.28** | **0.23** | **0.98** | **0.27** | **3.05–3.22** |
| **`Glimpse v1` (`W4A8=1`)** | **graph** | 7 | **2.78–2.90** | — | — | — | — | **0.21–0.34** | **3.00–3.24** |

- **Two concrete bugs exposed:**
  1. **`w_sel_h_f16` XMX costs `0.96 ms` per draft round** (vs **`0.07 ms`** for Q4 W4A8 on `sagittarius-a` — a **13.7× slowdown on one `[K, 2048] x [2048, 256]` matmul!**).
  2. **`Glimpse v1` `W4A8=1` cuts `5L` `1.60 -> 1.28 ms` and `lm` `0.38 -> 0.28 ms` (`gpu 3.09 -> 2.78 ms`)** — paired with fixing `w_sel_h` (`-0.89 ms`), `Glimpse v1` draft GPU drops to **`~1.9 ms` (`tot ~2.1 ms`)**!
  3. *Bonus:* First-time graph capture per `K` (`K=2..7`) spikes `8.3–14.7 ms` once on cold runs (`prose_gl_w4a8_graph`: `K=7` `14.70 ms`, `K=4` `11.34 ms`, `K=3` `9.85 ms`, `K=2` `8.29 ms`), and `Glimpse v1` on `prose` had `avgK=3.49` vs `sag`'s `3.91`.

### 1.4 Native `blk.40` MTP (`SPEC_MODE=1`) & Hybrid (`SPEC_MODE=3`) Baseline on `59ac02f`

*Measured on `EXL3 2.0 W_pack`, `EXPERT_USAGE=0`, `DXGI=1`, `0` spill / `0` disk / `0` cpu, `peak_ram=698–734 MiB` (`stage1_mtp_baseline.json`):*

| Workload | `AR` mean | `sag` K=7 mean | `glimpse` K=7 mean | **`MTP K=2`** mean (AL) | **`MTP K=3`** mean / med (AL) | **`Hybrid K=3`** mean / med / peak (AL) |
|---|---:|---:|---:|---:|---:|---:|
| **`prose` (319)** | **81.18** | 62.19 | 52.24 | 74.49 (1.963) | **74.60 / 97.08** (2.242) | 70.09 / 96.85 / 137.41 (2.127) |
| **`code` (319)** | 80.96 | 80.22 | 74.65 | **93.81** (2.492) | **93.36 / 134.23** (2.750) | 91.56 / 133.45 / 155.77 (2.658) |
| **`file_edit` (319)** | 79.03 | 97.44 | 90.85 | 107.40 (2.798) | 112.27 / 133.39 (3.358) | **114.39 / 133.60 / 162.32** (3.323) |
| **`post4k` (79)** | 65.90 | 60.03 | 57.37 | 74.67 (2.469) | 80.76 / 108.38 (3.038) | **82.14 / 110.83 / 129.26** (3.000) |

- **Major discovery:** Without ANY further tuning, native **`blk.40` MTP `K=3` / Hybrid `K=3`** ALREADY beats both `sagittarius-a` and `Glimpse v1` on sustained mean across all 4 workloads (`+12.4` prose, `+13.6` code, `+17.0` file_edit, `+22.1` post4k!) while using **100–250 MiB less RAM** and **zero external drafter weights**!

### 1.5 Long-Context Prefill Breakdown (`stepC_prefill_104k.json`, `EXL3 2.0 W_pack`, `KV_Q8=1`)

| Workload | Prompt tok | `wall_ms` (tok/s) | `moe_ms` | `gdn_ms` (`wy`) | `ple_ms` (`gather`) | `qsa_ms` | **`qsa_topk`** | **`qsa_attn`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `src_dump_4k` | 4,547 | 4,117.4 (1,086.5) | 2,097.5 | 1,032.4 (526.9) | 411.2 (397.6) | 479.9 | 66.9 | 307.1 |
| `src_dump_16k` | 18,300 | 21,350.2 (854.7) | 8,010.0 | 3,859.3 (2,016.2) | 662.8 (620.4) | **8,527.8** | **1,762.3** | **6,426.5** |
| **`b96k_104k`** | **104,383** | **230,986.5 (451.7)** | 43,764.3 | 21,693.8 (11,370.0) | 975.9 (763.7) | **163,039.6 (70.6%)** | **63,219.8 (27.4%)** | **97,932.4 (42.4%)** |

---

## 2. Stage 2 — Locked Stock Comparison Scoreboard (`59ac02f` vs Public B580 Engines)

| Engine / Config | GPU & Host RAM | Quant | Mode / `T` | Prefill 4K | Short / Prose | Code | File-Edit | Post-4K |
|---|---|---|---|---:|---:|---:|---:|---:|
| **Battlemage `59ac02f`** (AR) | B580, **0.7 GiB** RAM | EXL3 2.0 | AR, `T=0` | 1,086–1,209 | **81.18** | 80.96 | 79.03 | 65.90 |
| **Battlemage `59ac02f`** (DFlash `sag`) | B580, **0.8 GiB** RAM | EXL3 2.0 | DFlash K=7, `T=0` / `0.6` | 1,209 | 62.19 / 53.88 | 80.22 / 74.79 | 97.44 / 86.90 | 60.03 / 39.97 |
| **Battlemage `59ac02f`** (MTP K=3 / Hyb) | B580, **0.7 GiB** RAM | EXL3 2.0 | MTP/Hyb K=3, `T=0` | 1,209 | 74.60 | 93.81 (K=2) | **114.39** (Hyb) | **82.14** (Hyb) |
| **`itstxl/arcangel`** (MIT) | B580, **32–48 GB** RAM + 11.5 GB PLE | UD-Q2_K_XL 8-bit KV | `96K` server, copy+MTP | 1,056 | 92 | 118 | 164 | — |
| **`itstxl/arcangel`** (MIT) | B580, **32–48 GB** RAM + 11.5 GB PLE | UD-Q4_K_XL 4-bit KV | `96K` server, copy+MTP | 1,056 | 81 | 101 | 145 | — |
| **`SergiioB/xe-serve`** (Apache-2.0) | B580, 16+ GB RAM | EXL3 3.65 | serial / MTP-K2/K3, `T=1.0` | — | 83.0 serial | 108–120 MTP | — | — |
| **`SergiioB/xe-serve`** (Apache-2.0) | B580, 16+ GB RAM | XeBit 4.3 | serial / MTP-K2, `T=1.0` | — | 85.2 serial | 114.2 MTP | — | — |

- *Caveats:* Battlemage numbers are cold-shot (`EXPERT_USAGE=0`), `0` spill, **`<1 GiB` host RAM** (fits comfortably in 16 GB Windows 11 systems). `arcangel` uses `32–48 GB` RAM + `11.5 GB` mmap n-gram table and server-side copy+MTP (`PromptLookupDrafter` ramp up to 511 tokens). `xe-serve` native B580 receipts use `T=1.0, P=0.95, K=20` with `EXL3 3.65` / `XeBit 4.3`.

---

## 3. Stage 3 — Code-Level Excavation Findings (5 Reference Repos)

All 5 repositories shallow-cloned outside the repo (`scratch/refs/`):
- `SergiioB/xe-serve` (**Apache-2.0**)
- `itstxl/arcangel` (**MIT**)
- `sybil-solutions/exl3xpu` (**MIT**)
- `sybil-solutions/trellis-serve` (**MIT**)
- `ewhacc/tandem.cpp` (**MIT**)

### 3.1 Exact Upstream Techniques Mapped to Our Stage 1 Bottlenecks

1. **ArcAngel Copy-First Speculation with Dynamic Ramp (`16 → 511`) + MTP Fallback**
   - *Source:* `arcangel/server/inkling_server.py:698-733, 1280-1375` (`PromptLookupDrafter`), `arcangel/PERF.md:70-82` (MIT).
   - *How it hits `145/164` on `file_edit`:* indexes prompt + accepted tokens with `(16, 8)` n-grams (min match 8). Copy-first takes priority over MTP; on a full match it ramps `copy_cur` **`16 → 64 → 256 → 511`** (4× growth after any break, reset to 16 if `<50%` accepted). A file rewrite finishes in ~2–4 verify passes instead of 75 rounds!
   - *Pair with:* `xe-serve/src/qwen4_solospec.hpp` (Apache-2.0) — zero-allocation open-addressed multi-order `{8,6,4,3,2,1}` suffix/echo table + Jacobi carry + `SpecAdaptiveBackoff`.

2. **Fused Hyper-Connection (`HC`) Mixing (`5.64–6.78 ms` at `M=4/8`, `2.80 ms` at `M=1`!)**
   - *Source:* `xe-serve/kernels/qwen4_ops.cl:3090-3290` (`qwen4_hc_down_silu_inj_bf16`, `qwen4_hc_up_mix_fused_bf16`) and `qwen4_ops.cl:5662+` (`qwen4_hc_down_i8_vnni_dec`) (Apache-2.0).
   - *Why we bleed `~3–4 ms/round`:* our `hc_mix` runs 3+ separate unfused launches × 80 sites (`240+` launches/step!). `qwen4_hc_down_silu_inj_bf16` fuses down-proj + SiLU + inject sigmoid in 1 launch (pure GRF registers, no dynamic indexing); `qwen4_hc_up_mix_fused_bf16` caches `Y_lr` in SLM and fuses up-proj + sigmoid gate + 4-stream mix into 1 launch (zero intermediate `[M, 4*H]` global round-trip!).

3. **`EXL3` `W_pack` Micro-Architecture (`EXL3_MUL16` + Single-Load `load_words` + 128-GRF Occupancy Split)**
   - *Source:* `exl3xpu/csrc/exl3_esimd.h:42-60, 145-165` (MIT), `xe-serve/docs/reference/intel-xpu-inference-optimisation/references/kernels-xe2.md §3.1` (Apache-2.0).
   - *Concrete tricks:*
     - `EXL3_MUL16`: since `st < 2^16`, `st * 0x83DCD12D mod 2^32 == st*0xD12D + ((st*0x83DC) mod 2^16) << 16` — two **full-rate** `16×16` multiplies instead of one reduced-rate `32×32` multiply (bit-exact!).
     - Single-load `load_words`: replace the redundant second `block_load(p - 1)` with a 1-dword register shift + lane-0 patch (`M=1 32.5 -> 29.2 ms, M=64 76.8 -> 67.7 ms` on B70).
     - `128 GRF` decode vs `256 GRF` prefill split (eliminates 4-vs-8 threads/EU occupancy halving).
     - `qwen4_router_gemv_topk8_m1` (`qwen4_ops.cl:11674`, 64-WG folded shared gate + Sign×FWHT-128).

4. **`QSA` Long-Context Prefill (`163.0 s` out of `231.0 s` at `104K`, `8.5 s` at `16K`!)**
   - *Source:* `xe-serve/src/qwen4_qsa_topk.hpp` + `xe-serve/kernels/qwen4_ops.cl:1078-1230` (`qwen4_qsa_topk512_hist`, `_collect`, `_select`), `qwen4_ops.cl:3292-3400` (`qwen4_qsa_tile8_union`), `qwen4_ops.cl:4186-4270` (`qwen4_qsa_indexer_score_xmx_bf16_nb4`), `qwen4_ops.cl:6178+` (FlashAttention v3 2-D-half double-buffered XMX) (Apache-2.0).
   - *Impact:* replaces O(L log L) sort (**`63.2 s`** at `104K`!) with **O(L) 11+10+10 radix histogram select** (whole row in SLM for `<=4096` groups; 32-slice multi-WG `_hist`/`_collect` above), and replaces per-query sparse KV reads (**`97.9 s`** at `104K`!) with **8-query tile-union dedup** (16 KiB SLM striped bitmask → **~6.5× less KV traffic**, works to unlimited context!).

5. **`Glimpse v1` `w_sel_h` & `W4A8` Fix + L2 Shortlist Head**
   - *Source:* Stage 1 `[dfprof]` + `xe-serve/kernels/qwen4_dflash2.cl:2185-2310` (`q4df_i8_dpas_m8_*`) + `xe-serve/kernels/xedraft_v2_l2_head.cl` (Apache-2.0).
   - *Impact:* switching `w_sel_h` off `kernel_linear_xmx_f16_f32` (`0.96 ms`) to Q4 W4A8 (`0.07 ms`) saves **`-0.89 ms/round`**, and flipping `Glimpse v1` default `use_w4a8=1` (subject to greedy/AL parity gate!) saves another **`-0.31 ms/round`** → total draft drops **`3.32 -> ~2.1 ms/round`** (nearly **2× faster** than `sagittarius-a`'s `3.71–4.70 ms`!).

6. **Fused `lm_head` + Per-WG Argmax (`1.90 ms` at `M=8`, `1.27 ms` at `M=4`, `0.65 ms` at `M=1`)**
   - *Source:* `xe-serve/kernels/qwen4_ops.cl:6114-6175` (`qwen4_lm_head_i8_vnni_dpas`) (Apache-2.0).
   - *Impact:* fuses INT8 VNNI DPAS matmul + per-WG argmax (`wg_max_val`/`wg_max_idx`), eliminating full `M × 248,320 × 4 B` (`8 MiB`) logit write + separate argmax pass on greedy decode/verify!

7. **Closed Dead Ends NOT to Repeat (`xe-serve/.../12-dead-ends.md`)**
   - Per-tile EXL3 dense prefill re-dequant (`1.97×` slower).
   - Scattered in-place 32K `lm_head` reads on Xe2 DPAS (`6.8×` read amp without 16-row alignment).
   - Forcing 128-GRF on wide pointer-table XMX attention (`7,296 B` spill).
   - `StripInt4` default ON for sparse MoE prefill (`8,521 vs 9,617 tok/s`).
   - Host-USM direct PCIe GPU reads for cold MoE experts (`-31%` vs BCS copy).

### 3.2 Ranked Implementation Table (`Expected Gain ÷ Risk`)

| Rank | Candidate | Target Bottleneck | Est. Gain | Risk | License / Origin |
|---:|---|---|---|---|---|
| **1** | **CLI `[Helper]` prefix cleanup + default `SPEC_MODE=3` (Hybrid MTP+ngram) ergonomics** | Raw JSON output + `file_edit`/`code`/`post4k` defaults | **`+13..+22 tok/s`** over DFlash immediately; fixes raw JSON | Very Low | Own codebase |
| **2** | **Copy-first `PromptLookupDrafter` (dynamic `16→511` ramp) + MTP fallback (`SPEC_MODE=5` or upgraded `SPEC_MODE=3`)** | `file_edit` (`114` vs ArcAngel `145/164`) | **`+25..+55 tok/s`** on `file_edit`/rewrites (`ndiff=0`) | Low-Med | MIT (`arcangel`) / Apache-2.0 (`xe-serve`) |
| **3** | **Fix `Glimpse v1` `w_sel_h` (`0.96 → 0.07 ms`) + A/B `W4A8=1` (`-0.31 ms`)** | `Glimpse v1` draft (`3.32 → ~2.1 ms`) | **`-1.2 ms/round`** (+`2–5%` on Glimpse) | Low | Own / Stage 1 `[dfprof]` |
| **4** | **Fused `HC` mixing (`down+silu+inj` & `up+sigmoid+mix`)** | `sum_hc`: `2.80 ms` (`M=1`), `6.5 ms` (`M=4`), `5.7 ms` (`M=8`) | **`-1.5..-3.5 ms/step`** across AR, MTP & DFlash! | Medium | Apache-2.0 (`xe-serve`) |
| **5** | **`EXL3_MUL16` + single-load `load_words` in `kernels_exl3_wpack.cpp`** | `moe_p1=5.63 ms`, `M=4=13 ms`, `M=8=20 ms` | **`-0.5..-2.0 ms/step`** (both `M=1` & `M=8`) | Low-Med | MIT (`exl3xpu`) |
| **6** | **Fused `lm_head` + per-WG argmax (skip `8 MiB` logits write on greedy)** | `lm=1.90 ms (M=8) / 1.27 (M=4) / 0.65 (M=1)` | **`-0.4..-1.0 ms/step`** | Low-Med | Apache-2.0 (`xe-serve`) |
| **7** | **O(L) Radix QSA Top-512 (`_hist`/`_collect`/`_select`)** | `qsa_topk`: **`63.2 s`** @ `104K`, **`1.76 s`** @ `16K` | **`-45..-58 s`** @ `104K` (~`1.3–1.4×` total 104K TTFT!) | Medium | Apache-2.0 (`xe-serve`) |
| **8** | **QSA `tile8_union` Sparse Prefill FlashAttention (16 KiB SLM bitmask)** | `qsa_attn`: **`97.9 s`** @ `104K`, **`6.43 s`** @ `16K` | **`-50..-75 s`** @ `104K` (~`2.5–3.5×` total 104K TTFT!) | Med-High | Apache-2.0 (`xe-serve`) |
| **9** | **Pipelined 8-tok SLM `gdn_r` + `Glimpse v1` `q4df` W8A8 DPAS** | `gdn_r=4.0 ms (M=8)` / `2.4 ms (M=4)` | **`-0.8..-1.5 ms/round`** | Medium | Apache-2.0 (`xe-serve`) |


---

## 4. Stage 4 Measured Integration Receipts (4.1–4.6)

| Step | Change / Env Flag | Key Test / Verification | Measured A/B Impact (`EXL3 2.0 W_pack`, `EXPERT_USAGE=0`, `DXGI=1`, `0/0/0` misses) |
|---|---|---|---|
| **4.1** | `EXL3_MUL16` (`uint16_t` split mul) | Reverted | Triggered Intel oneAPI 2026.3 `ocloc` VLD multi-entry-point bug; reverted with explanatory comment in `kernels_exl3_wpack.cpp`. |
| **4.2** | Batched fused Hyper-Connections (`BATTLEMAGE_HC_FUSED_BATCH=1`, default `1`) | Test 18b (`M=2/4/8`: `max_mix_err=0.0015..0.0016`, `max_inj_err=0.0029..0.0047`) | `prose MTP K=3`: `75.86` → **`79.02`** mean (`155.06` peak). Eliminates intermediate `[M, 260]` / `[M, 8192]` round-trips. |
| **4.3** | Fused W4A8 greedy `lm_head` + per-tile argmax (`BATTLEMAGE_LM_FUSED_ARGMAX=1`, default `1`) | Test 18b (**EXACT** `1/1`, `4/4`, `8/8`) | `prose MTP K=3` (+4.2): `79.02` → **`87.29`** mean / **`113.81`** med / **`157.14`** peak (`+15.1%` vs off/off). Skips `M × 248,320 × 4 B` (`8 MiB`) logit write + re-read. |
| **4.4** | `Glimpse v1` Q4 `w_sel_h` (`BATTLEMAGE_GLIMPSE_F16_SEL=0`, default `0`) | Live `[dfprof]` + `fib` | Switched `hidden_proj` `0.96 ms` FP16 XMX → **`0.07 ms`** Q4 W4A8 (**13.7× faster**); `fib`: `128.09` → **`141.63`** mean / **`201.18`** med / **`217.26`** peak (`AL=6.12`). `W4A8=1` dropped `code` AL `3.127 → 2.927` so `use_w4a8=false` remains default. |
| **4.5** | `CopySuffixDrafter` copy-first multi-order `{16,8,6,4,3}` + MTP fallback (`SPEC_MODE=3`, `BATTLEMAGE_SPEC_COPY_K=7`, `MIN=4`, `BACKOFF=1`) | Test 18a (CPU ramp `4→7`, shrink, exact continuation) | `T=0`: `code` **`104.38`** (`152.16` med), `json` **`122.85`** (`236.41` peak), `file_edit` **`129.25`** (`151.40` med, **`236.71` peak**), `post4k` **`91.37`** (`189.99` peak), `prose` **`82.52`** (`158.59` peak). |
| **4.6** | Compact-list vectorized QSA top-k + 8-head GQA-shared sparse Q8 attention (`BATTLEMAGE_QSA_SPARSE_PREFILL=1`, `BATTLEMAGE_QSA_SPARSE_MIN_CTX=8192`) | Test 19 (`pos0=4096` & `20480` `max_abs_err=0.0002`, `0` new `ocloc` spill) | `b96k_104k`: `231,071.7 ms` (`451.7 tok/s`) → **`122,655.2 ms` (`851.0 tok/s`, 1.88× faster!)**, exact `OBSIDIAN-LYNX-9642.` recall, **`695.8 MiB` peak RAM**. With `8192` per-subtile crossover: `src_dump_4k` **`1,133.9 tok/s`** (`+4.4%`), `b4k` **`1,258.7 tok/s`**, `src_dump_16k` **`1,008.5 tok/s`** (`+18.0%`, `qsa 8.53 s → 5.09 s`). |
