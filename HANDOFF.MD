# HANDOFF DOCUMENT: Battlemage Engine (`v1.1` Verified — Intel Arc B580)

This document is a complete, standalone handoff for any model picking up this project. Read it from top to bottom before touching code.

> **Current state (`v1.1`, `b04326c` + Phase 6 docs sync, `experimental`):** All 5 `v1.1` upgrade phases landed and verified on Intel Arc B580 (`12 GB`, Windows 11, `EXL3 2.0 W_pack` Heretic-v3, `<1 GiB` RAM, `0/0/0` misses): **`pp_b4k` `1,603.4 tok/s`** (+38.4%), **`pp_src16k` `1,326.0 tok/s`** (+34.3%), **`pp_104k` `1,032.5–1,047.3 tok/s`** (+24.4–26.2%, post-104K **`35.15/37.08/46.83 tok/s`**), cold `prose` `hyb3` **`86.10/122.62/175.96`**, `code` `hyb3` **`135.11/167.29/258.95`**, `json` `hyb3` **`110.96/164.62/257.15`**, `file_edit` peak **`250.80`**, CPU `8/8` (`0` warnings), SYCL AOT `10/10` (Tests 1–24), `FP64_MODULES=0` (`17` images), `4/4` quality gate & OpenAI SSE PASS. See §12 below and [`docs/qwen4-roadmap.md`](docs/qwen4-roadmap.md) §17 for complete tables and env flags.

---

## 0. Documentation Index (Start Here)
- [`docs/README.md`](docs/README.md) — Full documentation index and current active stage.
- [`docs/roadmap.md`](docs/roadmap.md) — Master roadmap (Qwen4 frozen baseline, agent-harness integration, parked model work).
- [`docs/qwen4-roadmap.md`](docs/qwen4-roadmap.md) — Qwen4 verified state and sequential remaining checklist (Item 1 quick wins/safety, Phase C v1.0.0, Phase D v1.0.5, seams, verification).
- [`docs/architecture-seams.md`](docs/architecture-seams.md) — Shared core vs. model-specific seams.
- [`labs/nemochonk/README.md`](labs/nemochonk/README.md) — Parked NemoChonk / BattleTendency work.

---

## 1. What This Project Is

Battlemage is a from-scratch C++20 LLM inference engine built specifically for Intel Arc Battlemage discrete GPUs (Xe2-HPG, Arc B580, `bmg-g21`, 12 GB VRAM). It is NOT a fork of llama.cpp. It studies reference engines for ideas and implements its own SYCL / ESIMD / XMX kernels, memory management, KV caching, quantization formats, and hybrid model pipelines.

Primary model focused on right now: Qwen4-35B-A3B (`qwen4exp` architecture, hybrid Gated DeltaNet + Qwen Sparse Attention / QSA + 4-stream Hyper-Connections + Per-Layer Embeddings / PLE + 256-expert top-8 MoE + 1 MTP layer `blk.40`).

Model file on disk:
- `F:\Programming\Battlemage\models\qwen4\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`
- `F:\Programming\Battlemage\models\qwen4\Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf`
- Converted caches alongside it: `qwen4-resident.bmgq4` (475 tensors, 1241.86 MiB), `qwen4-experts.bmgq4` (>9,500 of 10,240 experts cached, ~16.8 GiB) and `expert-usage.bin`.
- Architecture facts confirmed from GGUF metadata: 40 trunk layers (30 GDN, 10 QSA), 1 MTP block (`blk.40`), `embd=2048`, `heads=16`, `kv_heads=2`, `head_dim=256`, `n_expert=256`, `n_used=8`, `ffn=512`, `shared_ffn=512`, `hc=4` streams / `hc_lr=256`, `ssm_state=128`, `ssm_groups=16`, `ssm_dt=32`, `QSA idx_h=4, idx_d=128, kpool=4, top_k=2048`, `PLE layers=[1]` (single PLE layer, at layer index 1), `PLE ngram=3, heads=16, head_dim=128, conv_kernel=4, table rows=160,003,584`, `rope_theta=1e7, rope_dim=64`.

---

## 2. Target Hardware and Host Environment

- GPU: Intel Arc B580 (`bmg-g21`, PCI `0x8086:0xe20b`), 160 Xe2 CUs, 11875 MiB allocatable VRAM (global mem 12,452,507,648 bytes), 131,072 bytes local SLM per WG, SIMD16 subgroup size, XMX matrix engine yes (width 64), 456 GB/s GDDR6 peak bandwidth, ~18 MiB L2.
- Host OS: Windows 11, PowerShell 5.1 (not pwsh 7).
- Host RAM: 16.65 GiB physical / 15.88 GB reported, ~9.6 GB free at idle. Hard ceiling: stay strictly within 16 GB total RAM. Pinned host USM spillover pool is bounded adaptively in `v0.9.8` via Win32 `GlobalMemoryStatusEx`: `min(5120 MB, avail - 3584 MB, 32% total)` (0 when `avail <= 3072 MB`); yields 5,120 MiB / 3,034 pinned slots on this 16.65 GiB machine. Override with `BATTLEMAGE_PINNED_EXPERT_MB`.
- Disk: NVMe on `F:`, ~3.07 GB/s raw sequential read measured on large files; ~408 GB free.
- Tools path: `F:\ProgrammingToolsLocal\`
  - CMake 4.5.2: `F:\ProgrammingToolsLocal\cmake-4.5.2-windows-x86_64\bin\cmake.exe`
  - Ninja 1.13.2: `F:\ProgrammingToolsLocal\ninja\ninja.exe`
  - Clang 23.1.8 (LLVM-MinGW UCRT, CPU build): `F:\ProgrammingToolsLocal\llvm-mingw-20261215-ucrt-x86_64\bin\clang++.exe`
  - Intel oneAPI 2026.3 `icx` (SYCL AOT, GPU build): activate with `call F:\ProgrammingToolsLocal\oneAPI\2026.3\oneapi-vars.bat`

---

## 3. Hard Rules and Operational Constraints

Read these carefully; violating them breaks the workflow:

1. GitHub is the remote. Push milestones to `origin` (`https://github.com/AdaLEX-dev/Battlemage`, branch `experimental`). Keep `.git/config` credential-free; authenticate with Git Credential Manager / `gh`.
2. All code, builds, and caches live on the `F:` drive only. Scratch/debug logs live in the conversation artifact scratch directory.
3. PowerShell 5.1 has no `&&` or `||` command chaining. Use `;` with `if ($LASTEXITCODE -eq 0)` or invoke `cmd.exe /c "..."` for chained SYCL commands because `oneapi-vars.bat` is a batch script. Note: `oneapi-vars.bat` returns exit code 1 at its end under `&&`, so use `&` inside `cmd.exe /c` and run `cmake --build` directly (`icx.exe` is already on PATH or called via full path by CMake).
4. SYCL AOT build command pattern:
   `cmd.exe /c "call F:\ProgrammingToolsLocal\oneAPI\2026.3\oneapi-vars.bat >nul 2>&1 & cmake --build F:\Programming\Battlemage\build-sycl-aot -j"`
   and test: `ctest --test-dir F:\Programming\Battlemage\build-sycl-aot --output-on-failure`
5. CPU test command pattern:
   `cmake --build F:\Programming\Battlemage\build -j; if ($LASTEXITCODE -eq 0) { ctest --test-dir F:\Programming\Battlemage\build --output-on-failure }`
6. CPU build uses `-Wall -Wextra -Werror`. It must remain 0 warnings and 8/8 tests passing. SYCL AOT build emits harmless oneAPI header deprecation warnings; it must pass 10/10 tests.
7. One optimization change per A/B measurement. Never bundle 5 to 7 kernel edits at once. Revert any change that regresses median throughput or parity.
8. Emit a structured JSON benchmark log per run using `--bench-json <path>` (fields: `git_sha`, `mode: "ar"`, `model`, `prompt_tokens`, `decode_tokens`, `ttft_ms`, `prefill_tok_s`, `peak_host_ram_mb`, `total_decode_ms`, `mean_tok_s`, `median_tok_s`, `p10_tok_s`, `peak_tok_s`, `p50_ms`, `p90_ms`, `min_ms`, `per_token_ms`, `free_vram_mb`, `vram_usage_mb`, `vram_budget_mb`, `vram_hits`, `spill_hits`, `disk_hits`, `cpu_misses`, `promotes`, `swaps`, `env_flags`, `per_phase_ms`). Never mix plain AR decode numbers with MTP/lookup decode numbers.
9. For pinned host USM buffers (`PinnedBuf<T>`), never make them `static`; keep them as members of `Qwen4GpuBackend::Impl` so they are destroyed before `SYCLContext` teardown.
10. Never fabricate metrics. Separate verified measurements from targets.
11. Never commit secrets, tokens, credentials, or large binaries (`*.exe`, `*.dll`, `*.gguf`, `*.bmgq4`).
12. Never commit binaries, `.bmgq4`, `.gguf`, logs, or credentials. Keep commits/pushes source + docs only.
13. Never run multiple `battlemage.exe` instances concurrently (12 GB VRAM / 16 GB RAM shared across the single machine; concurrent runs exhaust VRAM and corrupt `qwen4-experts.bmgq4`). Run benchmarks sequentially.

---

## 4. Current Git and Repository State (`v0.9.8` Layer-Major XMX Prefill)

- Active branch: `experimental`
- Previous committed baseline: `169f50d` (`v0.9.7` Stage 2 chunked prefill).
- `v0.9.8` is complete and verified (beats ArcAngel's 1,056.0 tok/s public prefill target on warm 4K; see Section 6.5 for verified numbers):
  - **Layer-Major full-prompt prefill** (`prefill_full_begin/set_slice/layer_moe/end` in `qwen4_gpu.cpp`, scheduled from `qwen4_cpu.cpp` when `tokens >= 512` or `BATTLEMAGE_PREFILL_LAYER_MAJOR=1`; `0` disables): holds the prompt residual `[N, 4, 2048]` (118.7 MiB at 3,798 tokens) so each layer processes all tokens, tiling attention/PLE/MoE activations in 512-token slices while merging expert buckets across the full prompt → unique non-VRAM experts loaded once per layer (`dup=0` vs 6,476 duplicate reloads / 3.33× in `v0.9.7` chunk-major).
  - **XMX GDN WY** (`gdn_wy_gram_xmx_kernel`, `gdn_wy_m0kq_xmx_kernel`, `gdn_wy_out_xmx_kernel`, `gdn_wy_state_xmx_kernel` in `kernels_sycl.cpp`; FP16 inputs, FP32 accumulation, stable FP32 triangular solve): `gdn_wy` 1,794 → **425–432 ms** (4.2×). `BATTLEMAGE_GDN_WY_SCALAR=1` falls back to the scalar coalesced-subgroup path.
  - **Direct-global XMX QSA FlashAttention** (`launch_qsa_flash_xmx<ND>`, ND ∈ {1,2,4,8,16} in `kernels_sycl.cpp`): converts Q/K/V into a zero-extra-VRAM FP16 scratch mirror (reusing `get_sycl_scratch`), 2D `joint_matrix_load` + causal/`keep_mask` tile skipping + FP32 online softmax + gated FP16 output; `qsa_attn` 529 → **211–227 ms** (2.4×). `BATTLEMAGE_QSA_XMX=0` falls back to scalar.
  - **Paired-tile grouped XMX MoE** (`GroupedGateUpKernel` / `GroupedDownKernel`): each work-item processes 1 column tile (16 cols) × 2 row tiles sharing weight loads, with 16-row padded buckets; Wave-0 `gateup` 638 → **187 ms**, `down` 352 → **115 ms** (combined W0 VRAM MoE ~510 ms at 4K).
  - **Adaptive pinned spillover + copy-free Tier-2 DMA + overlapped async disk I/O**: adaptive pool raised to 5,120 MiB / 3,034 slots (`spill_hits` ~28k at warm 4K, `disk_hits` ~600); Layer-Major issues `q.memcpy` directly from pinned spillover pointers into VRAM staging (no CPU copy); Tier-3 disk hits use parallel Win32 `FILE_FLAG_OVERLAPPED` positional reads (`LargeBinaryFile::read_at_overlapped`), T4 cold transcodes fan out 3 parts × experts across `ExpertPool`, and disk write-backs run on a background writer thread (`append_expert_to_disk_async`). `STAGE_SLOTS` default raised to **64** in Layer-Major (`BATTLEMAGE_PREFILL_STAGE_SLOTS` 4..128) with double-buffered pinned host staging.
  - **Token embedding and PLE row dedup**: unique token ids dequantized once in `prefill_full_begin`; repeated PLE n-gram rows dequantized once in `prefill_chunk_ple`.
  - **Auto VRAM reserve**: when Layer-Major is enabled, `expert_cache_mb` is reduced by 256 MiB (`BATTLEMAGE_EXPERT_CACHE_MB` still overrides) to fit the Layer-Major residual/workspace while retaining all 5,280 VRAM expert slots.
  - **Bug fixes**: T4 3-part transcode memset race (zero only each part's own range); parallel T3 disk read double-read (`disk_slots.clear()` on success); pinned H2D `.wait()` in `prefill_full_begin`, `prefill_chunk_begin`, `prefill_chunk_ple`, and `pre_moe_grp_desc` to prevent host-buffer reuse races.
  - **Diagnostics & JSON**: `unique_non_vram_experts`, `total_non_vram_loads`, `disk_writeback_ms`, `disk_writeback_count` in `--bench-json` and `[PrefillProfile Unique]`; `[PrefillProfile W0]` breakdown under `BATTLEMAGE_PREFILL_PROFILE=1`; `BATTLEMAGE_EXPERT_CACHE_PATH` override; banner bumped to `v0.9.8`.
  - **Tests**: CPU build `-Wall -Wextra -Werror`: 0 warnings, **8/8** passed. SYCL AOT `build-sycl-aot`: **10/10** passed (incl. Test 8 GDN WY oracle + Tiny/Medium E2E + prefill→graph decode parity).

## 5. Mission and Competitive Targets

Current mission: decisively beat ArcAngel public Intel Arc B580 Qwen4-35B-A3B benchmarks in every category while staying within 16 GB host RAM.

Exact ArcAngel targets on Arc B580 12 GB measured at 96K context:
- Q4 (4-bit KV, 86 slots, recommends 48 GB RAM): 81 tok/s short, 101 tok/s code, 145 tok/s edit
- Q2 (8-bit KV, 129 slots, recommends 32 GB RAM): 92 tok/s short, 118 tok/s code, 164 tok/s edit
- Prefill: 1,056.0 tok/s (Q4_K_XL)

Strategic stages:
- Stage 1 (COMPLETE): Phase A decode capstone (`v0.9.6` commit `3422e20`): 123.26 tok/s median of medians warm 16-tok.
- Stage 2 (COMPLETE & VERIFIED, `v0.9.8`, beats ArcAngel `1,056.0 tok/s`): Layer-Major XMX prefill achieved **1,183.6 tok/s** best / **1,158.5 tok/s** verification run on warm 4K needle (`3.21–3.28 s` TTFT, exact `COBALT-HERON-4827`, 6.1 GiB RAM); **216.5 tok/s** cold 4K (`17.54 s`, 11.7 GiB RAM, `BATTLEMAGE_BMG_CACHE=0`). Stretch goal 1,500–2,000+ tok/s remains open.
- Later stages (not started yet): Phase C (96K context, quantized QSA KV `KV-Q8`/`KV-K8V4`, tiered BMG-Q3 expert arena with DXGI VRAM query, unmapped expert safety — also shrinks the remaining non-VRAM prefill tail), Phase D (suffix n-gram drafter, native `blk.40` MTP in VRAM, low-M W4A8 verify with lossless rejection sampling and rollback, draft length sweep 1 to 4, `--thinking` control), Phase E (apples-to-apples proof table, docs, GitHub push, shutdown when explicitly requested).

---

## 6. Verified Benchmark History (Real Arc B580 Numbers)

### 6.1 v0.9.0 baseline (historic)
- Warm 16-tok decode: 75.6–75.8 tok/s; TTFT 188–209 ms; 96-tok cold: 47.0 tok/s; warm-fill startup ~6.9 s.

### 6.2 v0.9.5 baseline at commit `f4134b5` (verified)
- 5 runs warm 16-tok (`"The capital of France"`, `GRAPH=1`, `HC3=1`, 0 misses): median of medians 113.41 tok/s, peak 116.49 tok/s.
- 40-tok: 99.90 mean / 113.15 median tok/s. ChatML 48-tok: 67.9 tok/s. 96-tok cold: 35.3 tok/s. Warm-fill: 4.50–4.77 s for 6,437 experts.

### 6.3 v0.9.6 Phase A at commit `3422e20` (verified, pushed to GitHub)
- Structured JSON benchmark logger (`--bench-json`), DXGI `QueryVideoMemoryInfo`, `BATTLEMAGE_QWEN4_SUBPROFILE=1`.
- Split-graph PLE overlap (`BATTLEMAGE_V095_PLE_OVERLAP=1`): +4.24 tok/s (112.71 → 116.95 isolated A/B).
- Ping-pong dual-bank GDN/PLE state (`BATTLEMAGE_V095_PINGPONG=1`): eliminates 0.232 ms/tok snapshot copy and makes miss rollback zero-copy.
- `K_SPLITS=8` intra-WG split-K in `kernel_hc_wd_post_q4_f16`: cut `ffn_hc_wd` 0.799 → 0.576–0.590 ms (-26%).
- Verified 5-run warm 16-tok: medians 124.58, 122.90, 123.26, 120.72, 123.69 tok/s; median of medians **123.26 tok/s**, median of means 123.35 tok/s, best peak **128.32 tok/s**, p10 121.04–121.66.

### 6.4 v0.9.7 Stage 2 Chunked Prefill — Verified Numbers (Arc B580, `build-sycl-aot`, default chunk=512 unless noted)
- **GDN WY oracle parity (`Test 8a`, real Qwen4 dims n_v=32, n_k=16, S=128)**: max abs error `out_err` 2.3e-10 to 6.1e-9, `state_err` 0 to 6.7e-8, `hist_err = 0` across M=1, 7, 64, 130+19, 150, 17 (rst=0).
- **End-to-end TinyDims & MediumDims parity (`Test 8b`)**: `tiny` cos_sim=0.999914, kl=1.24e-5, argmax 12 vs 12, reset_diff=0, prefill→graph decode exact match; `medium_w4a8` cos_sim=0.999338, kl=2.05e-4, argmax 45 vs 45, reset_diff=0, prefill→graph decode exact match (`match=1`).
- **4K Needle-in-Haystack (`b4k.txt`, 3,798 prompt tokens, varied astronomy prose + hidden password `COBALT-HERON-4827`, chunk=1024)**:
  - Greedy output: ` COBALT-HERON-4827.` (**exact retrieval!**)
  - TTFT **9,935.8 ms** (**382.3 tok/s** prefill), peak host RAM **4,449.0 MiB**, `vram_hits=1,177,544`, `spill_hits=30,122`, `disk_hits=11,012`, `cpu_misses=202`.
  - Stage profile (chunk=512, 3,797 tokens): `emb=28.4 ms`, `ple=109.0 ms`, `gdn=2,278.0 ms` (`proj=309.1, prep=59.6, wy=1,817.5, out=91.8`), `qsa=756.1 ms` (`proj_idx=16.4, proj_qkv=32.6, norm_rope=15.1, topk=41.1, attn=539.9, wo=23.6`), `moe=4,904.1 ms` (`vram=59.8, nonvram=4,467.3`, 458 waves: `t2=617 ms / 5,589`, `t3=2,351 ms / 4,144`, `t4=0`).
- **2K cold varied (`b2k.txt`, 2,186 prompt tokens, default chunk=512)**:
  - TTFT **7,766.6 ms** (**281.5 tok/s** prefill), peak host RAM **4,102.2 MiB**, `vram_hits=660,856`, `spill_hits=26,821`, `disk_hits=12,670`, `cpu_misses=133`.
- **512 cold varied (`b512.txt`, 554 prompt tokens, default chunk=512)**:
  - TTFT **2,850.8 ms** (**194.3 tok/s** prefill), peak host RAM **3,461.8 MiB**, `vram_hits=160,676`, `spill_hits=11,483`, `disk_hits=6,075`, `cpu_misses=6`.
- **Standalone W4A8 XMX prefill (`battlemage-test-quant-sycl.exe`)**:
  - 512×4096×4096: 0.260 ms, **66.10 TOPS**; 512×4096×14336: 1.041 ms, 57.78 TOPS; 512×28672×4096: 1.564 ms, **76.91 TOPS**.
  - Fused W4A16 XMX: 41.8–45.9 TFLOPS. Decode GEMV BMG-Q4: 653.2 GB/s; BMG-Q3: 477.6 GB/s.

### 6.5 v0.9.8 Layer-Major XMX Prefill — Verified Numbers (Arc B580, `build-sycl-aot`)

#### Warm needle matrix (default env: disk cache on, adaptive 5,120 MiB / 3,034-slot pinned spillover, Layer-Major auto ≥512 tok)
| Prompt | Tokens | TTFT (ms) | Prefill (tok/s) | Peak RAM (MiB) | Free VRAM (MiB) | VRAM / Spill / Disk / CPU-miss | Unique / Total non-VRAM | Recall |
|---|---:|---:|---:|---:|---:|---|---|---|
| `b512n.txt` (`AMBER-GRIFFIN-5121`) | 607 | 1,446.4 | **419.7** | 5,669.4 | 527.1 | 184,743 / 11,084 / 631 / 22 | 2,372 / 2,372 (`dup=0`) | exact `AMBER-GRIFFIN-5121` |
| `b2kn.txt` (`QUARTZ-FALCON-2048`) | 2,238 | 2,296.7 | **974.4** | 6,104.5 | 296.2 | 697,053 / 20,730 / 604 / 13 | 2,763 / 2,763 (`dup=0`) | exact `QUARTZ-FALCON-2048` |
| `b4k.txt` (`COBALT-HERON-4827`) | 3,798 | **3,208.9** | **1,183.6** | 6,089.1 | 146.0 | 1,188,881 / 28,066 / 647 / 6 | 2,815 / 2,815 (`dup=0`) | exact `COBALT-HERON-4827` |
| `b4k.txt` final-binary verification | 3,798 | 3,255.1 | **1,166.8** | 6,140.8 | 236.2 | 1,191,745 / 27,798 / 597 / 20 | 2,820 / 2,820 (`dup=0`) | exact `COBALT-HERON-4827` (16-tok run) |
| `b4k.txt` 8-tok smoke (post-banner) | 3,798 | 3,278.3 | **1,158.5** | 6,081.7 | 176.2 | 1,189,125 / 27,850 / 620 / 5 | 2,810 / 2,810 (`dup=0`) | `COBALT-HERON-4` (stopped at 7 gen tokens) |

#### Cold needle matrix (`BATTLEMAGE_BMG_CACHE=0`, adaptive pinned spillover active — fair apples-to-apples cold)
| Prompt | Tokens | TTFT (ms) | Prefill (tok/s) | Peak RAM (MiB) | Free VRAM (MiB) | VRAM / Spill / Disk / CPU-miss | Unique / Total non-VRAM | Recall |
|---|---:|---:|---:|---:|---:|---|---|---|
| `b512n.txt` | 607 | 12,229.9 | **49.6** | 12,467.8 | 462.3 | 185,547 / 328 / 0 / 11,565 | 2,382 / 2,382 (`dup=0`) | exact `AMBER-GRIFFIN-5121` |
| `b2kn.txt` | 2,238 | 15,362.5 | **145.7** | 12,530.9 | 333.0 | 698,214 / 369 / 0 / 20,777 | 2,771 / 2,771 (`dup=0`) | exact `QUARTZ-FALCON-2048` |
| `b4k.txt` | 3,798 | 17,541.7 | **216.5** | 11,713.9 | 245.9 | 1,189,974 / 289 / 0 / 28,297 | 2,799 / 2,799 (`dup=0`) | exact `COBALT-HERON-4827` |
| `b4k.txt` v0.9.7 baseline (`169f50d`, same env) | 3,798 | 30,796.3 | 123.3 | 9,506.9 | 153.8 | 1,183,807 / 12,912 / 0 / 22,161 | 2,773 / 9,200 (`dup=6,427`) | — |

*(Also tested cold with `BATTLEMAGE_PINNED_EXPERT_MB=0 BATTLEMAGE_BMG_CACHE=0` as a pure-no-cache floor: 4K 30,615.7 ms / 124.1 tok/s, 2K 29,686.4 ms / 75.4 tok/s, 512 27,142.6 ms / 22.4 tok/s — not apples-to-apples since spillover is disabled; report `BATTLEMAGE_BMG_CACHE=0` for fair cold numbers.)*

#### 4K stage profile evolution (ms, `BATTLEMAGE_PREFILL_PROFILE=1`)
| Stage | v0.9.7 chunk=512 (`diag_4k_c512`) | v0.9.8 Layer-Major + spill 4096 (`ab_2_3`) | Paired-tile (`ab_4_3`) | Delta v0.9.7 → v0.9.8 |
|---|---:|---:|---:|---:|
| `wall_ms` | 7,995.7 | 6,466.6 | 3,262.2 | **-59%** |
| `emb_ms` | 30.2 | 123.6 | 176.7 | +146 (unique-embed gather/dedup path; still small) |
| `ple_ms` | 109.8 | 95.1 | 98.8 | -10% (`ple_gather ~86–89 ms`, dedup included) |
| `gdn_ms` | 2,192.8 | 2,184.5 | 864.6 | -61% (**`wy` 1,776.8 → 431.6**, -76%) |
| `qsa_ms` | 701.8 | 682.6 | 458.0 | -35% (**`attn` 529.6 → 227.2**, -57%) |
| `moe_ms` | 4,907.9 | 3,328.2 | 1,610.7 | -67% (**`nonvram` 4,372.5 → 729.8**, -83%; `vram` 58.0 → 510.7) |
| `h2d_wait` | 1,128.8 | 1,015.3 | 230.1 | -80% |
| `nv_waves` | 454 | 324 | 76 | -83% |
| `nv_t2_n / t3_n / t4_n` | 5,618 / 3,854 / 0 | 7,579 / 1,293 / 4 | 2,246 / 746 / 1 | spillover + Layer-Major dedup |
| `unique / total nonvram` | 2,785 / 9,472 (`dup=6,687`) | 2,746 / 8,876 (`dup=6,130`) | 2,993 / 2,993 (`dup=0`) | **0 duplicate reloads** |

#### Warm 16-token decode regression check (separate `BATTLEMAGE_EXPERT_USAGE` file; `GRAPH=1 HC3=1 PLE_OVERLAP=1 PINGPONG=1`)
- Steady-state 0-miss runs (runs 5–9): medians `121.46, 124.41, 124.71, 122.74, 125.28` tok/s → **median of medians 124.41 tok/s**, peak **129.23 tok/s**, peak host RAM ~5,811 MiB. No decode regression vs `v0.9.6` (123.26 tok/s).
- Note: sharing the 4K prefill `expert-usage.bin` with decode causes 12–14 misses and ~85 tok/s during the 16-tok run; use a dedicated usage file for decode A/B checks.

#### Greedy sanity checks (all pass)
- Arithmetic: `17 * 23 = 391` with `Question: What is 17 * 23? Answer: 17 * 23 =` (two prompt styles).
- Python `is_prime`: exact correct Python function output.
- JSON: valid JSON `{"name": "Sonic", "version": 2.1, "features": ["Fast","Blue","Cool"]}`.

#### Reverted / Abandoned Experiments (Do Not Repeat Blindly)
1. 1-subgroup zero-barrier register `kernel_moe_router_topk_desc`: regressed to 100.23 tok/s (private-memory spills).
2. 1-subgroup SLM router variant: regressed to 115.88 tok/s.
3. 256-thread hybrid 16-SG router (3 WG barriers): noisy 118.74 tok/s vs 0.60 ms baseline.
4. `HCFUSE=1` 2-kernel SLM HC mix: 92.9 tok/s.
5. `ROWS_PER_SG=1` in MoE Phase 1: regressed `ffn` by +0.78 ms; keep `ROWS_PER_SG=2`.
6. `force_safe_moe = true` on graph miss rollback: 36–60 tok/s cliff; replaced by `graph_cooldown_ = 3` fast eager GPU-router + `dyn_hc`.
7. Splitting `kernel_gdn_wy_state_update_f32` K/Q/A/W into separate SLM then back to global scratch: SLM-cached K/Q + global A/W inside WG=256 kernel was fastest (1,817 ms at WG=256 vs 5,054 ms at WG=128).
8. SLM-staged XMX QSA FlashAttention (converting FP32 K/V to FP16 into SLM inside every WG with barriers per 16 keys at 128 threads/WG): regressed `qsa_attn` to **811 ms** (vs 540 ms scalar) — abandoned and replaced by direct-global `launch_qsa_flash_xmx<ND>` over the FP16 scratch mirror (**211–227 ms**).
9. Disabling pinned spillover (`BATTLEMAGE_PINNED_EXPERT_MB=0`) as a "cold" benchmark: unfair vs default env (27–31 s on 512–4K); use `BATTLEMAGE_BMG_CACHE=0` with default adaptive spillover instead.

---

## 7. From 1,184 tok/s Toward 1,500–2,000+ tok/s Prefill & Phase C/D Readiness

Remaining 4K warm breakdown (from `ab_4_3_paired4k`, total `3.21–3.28 s`, `3,798 tok`):
1. **MoE (`~1,610 ms`)**: Wave 0 VRAM `~510 ms` (`gather 57, qx 31, gateup 187, qa 12, down 115, tail 2, accum 71`) + non-VRAM `~730 ms` (76 waves, `t2=2,246` direct pinned DMA, `t3=746` overlapped disk, `t4=1`, `disp 88 ms`, `h2d_wait 230 ms`) + `router ~106`, `bucket ~18`, `epilogue ~36`, `hc ~202`. Next wins: overlap host wave-N+1 prep with GPU wave-N compute (true double-buffered device staging or split staging ring), further cut `t3` / `h2d_wait`, larger XMX batching across experts, and Phase C `BMG-Q3` tier to store ~6,700+ slots in VRAM (shrinking non-VRAM unique count).
2. **GDN (`~850–865 ms`)**: `wy ~425–432 ms` (XMX DPAS), `hc ~164–170`, `proj ~107`, `prep ~59`, `out ~90`. Next: fuse `hc + proj` / overlap prep, and investigate WY `gdn_wy_gram/m0kq/out/state` XMX occupancy & precision-preserving bf16/fp16 tiling.
3. **QSA (`~362–458 ms`)**: `attn ~211–227 ms` (direct-global XMX), `hc ~51`, `proj_idx ~15`, `proj_qkv ~32`, `norm_rope ~15`, `topk ~41`, `wo ~23`. Next: fuse indexer/QKV paths and optimize top-k / `qsa_hc`.
4. **Emb + PLE (`~250–276 ms` in `ab_4_3`; lower in earlier `ab_2_4` at ~260 combined)**: `emb` rose from ~30 ms to ~150–177 ms after token dedup path (worth revisiting — why is dedup slower than direct gather?), `ple_gather ~86–93 ms`. Both hold easy ~150–200 ms.
5. **Phase C (v1.0.0)** readiness: quantized QSA KV (`KV-Q8` / `KV-K8V4`) for 96K+ context and DXGI-sized tiered `BMG-Q4` / `BMG-Q3` expert arena (also reduces non-VRAM tail).
6. **Phase D (v1.0.5)** readiness: suffix n-gram lookup + native `blk.40` MTP speculative decode to push decode toward ArcAngel's 145/164 tok/s edit score and 200–300+ tok/s lossless.

## 8. Module Map & Key Environment Variables

- `battlemage-core/`: `device_sycl.cpp` (SYCL queue in-order, `get_sycl_scratch`, `ensure_sycl_scratch_capacity`, bump allocator), `memory.cpp` (`Buffer`, `KVCache`), `tokenizer.cpp`, `scheduler.cpp`, `tensor.cpp`.
- `battlemage-gguf/`: GGUF v3 reader, multi-shard mmap (`tensor_raw_ptr`), metadata, tokenizers.
- `battlemage-quant/`: GGUF dequantizers, `transcode_gguf_to_bmg_q4`, `dequantize_matrix_bmg_q4`, `quantize_matrix_bmg_q4`, AVX2 fused GEMV.
- `battlemage-cpu/`: `cpu_kernels.cpp` (`Model`, `load_tensor_f32_rows`), `qwen4_cpu.cpp` (`Qwen4CpuEngine` reference + GPU backend dispatch + graph replay + `forward_prefill_chunked`).
- `battlemage-kernels/`: `include/kernels.h`, `src/kernels.cpp` (CPU stubs), `src/kernels_sycl.cpp` (all SYCL/ESIMD/XMX kernels including Stage 2 batch kernels).
- `battlemage-runtime/`: `runtime.cpp`, `include/runtime.h`, `src/qwen4_gpu.cpp`, `src/qwen4_gpu.h` (`Qwen4GpuBackend`: resident BMG-Q4 map, 5,280-slot expert arena + 8 scratch slots, pinned spillover pool, `LargeBinaryFile` `.bmgq4` caches, promoter thread, dual-bank GDN/PLE state pools, `command_graph` replay, Stage 2 chunked prefill).
- `tools/main.cpp`: CLI (`--model`, `--prompt`, `--prompt-file`, `--chat`, `--system`, `--tokens`, `--temp`, `--top-p`, `--ctx`, `--info`, `--cpu`, `--show-tokens`, `--kv-q8`, `--quant`, `--bench-json`). Banner: `v0.9.8`.
- `tests/test_qwen4.cpp`: Tests 1–4 CPU; Tests 5–7 SYCL; Test 8 SYCL chunked prefill parity (GDN WY oracle + TinyDims/MediumDims E2E + prefill→graph decode).

Key environment variables:
- `BATTLEMAGE_V095_PREFILL` (default 1): enables chunked prefill for prompts >= 4 tokens.
- `BATTLEMAGE_PREFILL_CHUNK` (default 512, clamp 1..1024): prefill chunk size.
- `BATTLEMAGE_PREFILL_PROFILE=1`: prints `[PrefillProfile ...]` stage breakdowns (emb, ple, gdn, qsa, moe, nonvram waves).
- `BATTLEMAGE_V095_GRAPH=1`, `BATTLEMAGE_V095_HC3=1`, `BATTLEMAGE_V095_PLE_OVERLAP=1`, `BATTLEMAGE_V095_PINGPONG=1`, `BATTLEMAGE_V095_ARGMAX=1`.
- `BATTLEMAGE_PREFILL_LAYER_MAJOR` (auto ≥512 tok; `0` = chunk-major, `1` = force Layer-Major), `BATTLEMAGE_PREFILL_STAGE_SLOTS` (default 64 Layer-Major / 32 chunk-major, clamp 4..128), `BATTLEMAGE_EXPERT_CACHE_PATH` (override `qwen4-experts.bmgq4`; `0` disables), `BATTLEMAGE_GDN_WY_SCALAR=1` (fallback to scalar GDN WY), `BATTLEMAGE_QSA_XMX=0` (fallback to scalar QSA attention).
- `BATTLEMAGE_GDN_FP32_STATE=1`, `BATTLEMAGE_MOE_CBIAS`, `BATTLEMAGE_MOE_CPROT`, `BATTLEMAGE_EXPERT_CACHE_MB`, `BATTLEMAGE_PINNED_EXPERT_MB`, `BATTLEMAGE_RAM_CACHE_MB`, `BATTLEMAGE_BMG_CACHE`, `BATTLEMAGE_EXPERT_USAGE`.

---

## 9. Recommended Path Forward (Priority Order)

1. **Phase C (`v1.0.0`)**:
   - Quantized QSA KV (`KV-Q8` / `KV-K8V4`) for 96K+ context (shrinks 10-layer FP32 QSA KV cache ~4×).
   - DXGI-sized tiered `BMG-Q4` / `BMG-Q3` expert arena (`~6,700+` VRAM slots) with unmapped expert safety — also reduces remaining prefill non-VRAM loads.
   - Further prefill stretch toward 1,500–2,000+ tok/s: fix `emb` dedup regression (~30 → ~177 ms), overlap MoE host staging with GPU compute, tighten GDN WY / QSA.
2. **Phase D (`v1.0.5`)**:
   - Suffix n-gram lookup drafter + native `blk.40` MTP in VRAM + low-M W4A8 verify with lossless rejection sampling and zero-copy GDN rollback; draft length sweep 1–4; `--thinking` control; target 200–300+ tok/s decode and 145/164 tok/s edit score.
3. **Phase E**:
   - Apples-to-apples proof table vs ArcAngel (separating plain AR decode, warm/cold prefill, and MTP decode), docs sync, GitHub push, shutdown only when explicitly requested.

## 10. Quick Commands

Build CPU and run tests:
```powershell
cmake --build F:\Programming\Battlemage\build -j; if ($LASTEXITCODE -eq 0) { ctest --test-dir F:\Programming\Battlemage\build --output-on-failure }
```

Build SYCL AOT and run tests:
```powershell
cmd.exe /c "call F:\ProgrammingToolsLocal\oneAPI\2026.3\oneapi-vars.bat >nul 2>&1 & cmake --build F:\Programming\Battlemage\build-sycl-aot -j"
ctest --test-dir F:\Programming\Battlemage\build-sycl-aot --output-on-failure
```

Run a real Qwen4 benchmark with JSON log (PowerShell, sequential!):
```powershell
$env:BATTLEMAGE_GIT_SHA="v0.9.8"
& "F:\Programming\Battlemage\build-sycl-aot\bin\battlemage.exe" --model "F:\Programming\Battlemage\models\qwen4\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" --prompt-file <file.txt> --tokens 12 --bench-json <out.json>
```

Run with stage sub-profile:
```powershell
$env:BATTLEMAGE_PREFILL_PROFILE="1"
& "F:\Programming\Battlemage\build-sycl-aot\bin\battlemage.exe" --model "F:\Programming\Battlemage\models\qwen4\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" --prompt-file <file.txt> --tokens 3
```

---

## 11. Final Safety and Reporting Notes

- Before pushing anything to GitHub, verify `git status` contains only source/doc changes, no binaries, no `.bmgq4`, no `.gguf`, no logs, no credentials.
- When mentioning files in responses, use clickable `file:///` markdown links with forward slashes.
- Keep final reports concise and include only real measured numbers.
- The user asked earlier to shut down the computer once the whole job is completely done. Only shut down if the user explicitly confirms the entire multi-stage mission is finished and requests shutdown.

---

## 12. `v1.1` Upgrade Complete (`experimental`, `b04326c` + Phase 6 Docs)

- **Commits on `experimental`:**
  - `928f78a` — Phase 1: fused `BM=32 × BN=32` EXL3→XMX prefill + zero-atomic SLM `asum` + `LM4K` (Test 20)
  - `c37837c` — Phase 2: QSA FP16 `idx_pool`, sparse-list FlashDecode, self-token fix (`|| c == pp`), adaptive scratch hygiene (Test 21)
  - `8edeba2` — Phase 3: EXL3 `W_pack` auto 32-col ESIMD (`M >= 3`) + zero-atomic SLM `asum` (Test 22)
  - `40c0d69` — Phase 4: W4A8 top-64 Zero-D2H LM head, `M=1` HC flag (`default=0`), vectorized `half8` GDN batch (Test 23)
  - `b04326c` — Phase 5: opt-in wide copy-verify (`K <= 31`, 8-slot GDN checkpoints, zero extra GDN VRAM, Phase-1 `fused32` MoE; `BATTLEMAGE_SPEC_COPY_WIDE=0` default after A/B) (Test 24a/24b)
- **Final `v1.1` numbers (`EXL3 2.0 W_pack` Heretic-v3, `0/0/0` misses, clean VRAM `11.0–11.3 GiB` budget):**
  - `pp_b4k` (`4,879 tok`): **`3,042.8 ms` / `1,603.4 tok/s`** (`COBALT-HERON-4827.`, `736.3 MiB` RAM, post dec `65.61/73.93`)
  - `pp_src16k` (`16,522 tok`): **`12,459.7 ms` / `1,326.0 tok/s`** (`bm_getenv_cstr`, `1,023.1 MiB` RAM, post dec `63.47/68.39`)
  - `pp_104k` (`103,809 tok`): **`100,544.4 ms` / `1,032.5 tok/s`** (`prof=0`: **`99.1 s` / `1,047.3 tok/s`**, verbatim `OBSIDIAN-LYNX-9642`, `737.4 MiB` RAM, `439.2 MiB` free VRAM, post dec **`35.15/37.08/46.83`**)
  - Cold `T=0` (`hyb3`): `prose` **`86.10/122.62/175.96`**, `code` **`135.11/167.29/258.95`**, `json` **`110.96/164.62/257.15`**, `file_edit` `97.16/122.88/`**`250.80`**
  - Cold `T=0.6` 3-seed median (`hyb3`): `prose` **`60.62/63.70`**, `code` **`99.29/122.88`**, `json` **`92.98/120.36`**, `file_edit` **`92.91/118.28`**
- **Checks:** CPU `8/8` (`0` warnings), SYCL AOT `10/10` (Tests 1–24, `0` new `ocloc` spill/VLD/scratch warnings), `17` images / `FP64_MODULES=0`, `4/4` quality gate, OpenAI SSE loopback (`SPEC_MODE=0 & 3`). Full table & env flags: [`docs/qwen4-roadmap.md`](docs/qwen4-roadmap.md) §17 and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) §5.
