# HANDOFF DOCUMENT: Battlemage Engine (v0.9.7 Stage 2 Chunked Prefill Verified)

This document is a complete, standalone handoff for any model picking up this project. Read it from top to bottom before touching code.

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
- Host RAM: 16.65 GiB physical / 15.88 GB reported, ~9.6 GB free at idle. Hard ceiling: stay strictly within 16 GB total RAM. Pinned host USM spillover pool is bounded adaptively at <= 2.5 GiB (2560 MiB max, 30 percent of available or 20 percent of total).
- Disk: NVMe on `F:`, ~3.07 GB/s raw sequential read measured on large files; ~408 GB free.
- Tools path: `F:\ProgrammingToolsLocal\`
  - CMake 4.5.2: `F:\ProgrammingToolsLocal\cmake-4.5.2-windows-x86_64\bin\cmake.exe`
  - Ninja 1.13.2: `F:\ProgrammingToolsLocal\ninja\ninja.exe`
  - Clang 23.1.8 (LLVM-MinGW UCRT, CPU build): `F:\ProgrammingToolsLocal\llvm-mingw-20261215-ucrt-x86_64\bin\clang++.exe`
  - Intel oneAPI 2026.3 `icx` (SYCL AOT, GPU build): activate with `call F:\ProgrammingToolsLocal\oneAPI\2026.3\oneapi-vars.bat`
  - HQ CLI: `F:\ProgrammingToolsLocal\hq.py`

---

## 3. Hard Rules and Operational Constraints

Read these carefully; violating them breaks the workflow:

1. HQ-only remote. Never use GitHub (`origin`). The sole valid remote is Fortress Occidant HQ (`hq`, URL `https://foccidant.pages.dev/git/Battlemage.git`). Never print `hq.py git-url` output and never embed credentials in `.git/config`.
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
11. Custom `User-Agent` header is required for Python `urllib` requests to `foccidant.pages.dev` (default Python-urllib gets HTTP 403).
12. Never commit binaries, `.bmgq4`, `.gguf`, logs, or credentials. Git push packs must stay under 8 MB (Cloudflare Pages limit).
13. Never run multiple `battlemage.exe` instances concurrently (12 GB VRAM / 16 GB RAM shared across the single machine; concurrent runs exhaust VRAM and corrupt `qwen4-experts.bmgq4`). Run benchmarks sequentially.

---

## 4. Current Git and Repository State (`v0.9.7` Stage 2 Chunked Prefill)

- Active branch: `experimental`
- Latest baseline commit (HQ): `3422e20` (`v0.9.6 Phase A`), followed by docs `5070bb1` (`hq-server 3.9.11`).
- Stage 2 (`v0.9.7`) chunked W4A8 XMX prefill is **complete and verified**:
  - Fixed `kernel_gdn_prep_batch_f32` conv window indexing (`pos * qkv_stride + ch`).
  - Optimized `kernel_gdn_wy_state_update_f32` to coalesced subgroup Gram matrix (`KK/QK`), 16 subgroups/WG (256 threads), SLM-cached `K/Q` per group (no redundant L1/L2 misses, unrolled `u=0..7` with `sycl::min` clamped lane indices).
  - Parallelized `prefill_chunk_begin` (token embedding gather), `prefill_chunk_ple` (PrefetchVirtualMemory + thread pool for `ple_table_base` IQ4_NL gather), and `prefill_chunk_end` (copies last-token `res_hc` on final chunk).
  - Replaced per-bucket dynamic `Buffer` allocations in `prefill_chunk_moe` with grow-only reusable workspace buffers and token-sorted grouped XMX MoE (`GroupedGateUpKernel` / `GroupedDownKernel` ESIMD W4A8 for `m_b >= 3` and dims `>= 128`; batched `kernel_moe_grouped_tail_gemv_f16` for 1–2 token tail experts), with Wave 0 VRAM experts overlapped against non-VRAM (pin/disk) waves (`STAGE_SLOTS = 32`), disk cache write-back for newly transcoded experts, and fixed H2D DMA overlap (waits on previous wave's H2D event before refilling `pre_stage_host`).
  - Fixed QSA KV capacity growth to 1.5× + 512-token slack + 512 alignment, preventing 4096→8192 jumps from OOMing 12 GB VRAM at 4K context.
  - Unrolled and specialized `kernel_qsa_attention_batch_f32` (`Bq=8` for GQA=8, `native::exp2`, unrolled `u=0..15` loads) and `kernel_gdn_wy_state_update_f32`.
  - Added sub-profiling for GDN/QSA stages under `BATTLEMAGE_PREFILL_PROFILE=1`.
  - Added Test 8 (`test_qwen4_chunked_prefill_parity`) in `tests/test_qwen4.cpp`: verifies GDN WY oracle parity (`out_err < 1e-4`, `state_err < 1e-4`, `hist_err < 1e-6` for `M=1, 7, 64, 130+19, 150, 17 rst=0`), end-to-end TinyDims + MediumDims W4A8 chunked prefill parity vs eager single-token (`cos_sim > 0.9993`, `argmax` match, `reset_diff = 0`), and prefill → graph decode continuation exact match (`match=1`).
  - `BATTLEMAGE_PREFILL_CHUNK` default = `512` (clamped `1..1024`); `BATTLEMAGE_PREFILL_PROFILE=1` prints stage timings; `BATTLEMAGE_V095_PREFILL=0` disables chunked prefill.
  - `battlemage-test-quant-sycl`: added non-multiple-of-16 `N` W4A8 shapes (`{7,260,128}`, `{11,260,256}`, `{25,260,128}`, `{31,64,128}`, `{16,64,32}`, `{16,64,64}`), all passing.
  - CPU build `-Wall -Wextra -Werror`: 0 warnings, 8/8 passed (~1.84 s). SYCL AOT `build-sycl-aot`: 10/10 passed (~5.5 s).

---

## 5. Mission and Competitive Targets

Current mission: decisively beat ArcAngel public Intel Arc B580 Qwen4-35B-A3B benchmarks in every category while staying within 16 GB host RAM.

Exact ArcAngel targets on Arc B580 12 GB measured at 96K context:
- Q4 (4-bit KV, 86 slots, recommends 48 GB RAM): 81 tok/s short, 101 tok/s code, 145 tok/s edit
- Q2 (8-bit KV, 129 slots, recommends 32 GB RAM): 92 tok/s short, 118 tok/s code, 164 tok/s edit
- Prefill: 1,056.0 tok/s (Q4_K_XL)

Strategic stages:
- Stage 1 (COMPLETE): Phase A decode capstone (`v0.9.6` commit `3422e20`): 123.26 tok/s median of medians warm 16-tok.
- Stage 2 (IMPLEMENTED, TUNING CONTINUES): chunked W4A8 XMX prefill. Current verified results below; target >= 1,056 tok/s (stretch >= 2,000 tok/s cold 4K prefill) still requires XMX GDN WY + XMX FP16 QSA FlashAttention + reduced MoE staging waves.
- Later stages (not started yet): Phase C (96K context, quantized QSA KV `KV-Q8`/`KV-K8V4`, tiered BMG-Q3 expert arena with DXGI VRAM query, unmapped expert safety), Phase D (suffix n-gram drafter, native `blk.40` MTP in VRAM, low-M W4A8 verify with lossless rejection sampling and rollback, draft length sweep 1 to 4, `--thinking` control), Phase E (apples-to-apples proof table, docs, HQ push, shutdown when explicitly requested).

---

## 6. Verified Benchmark History (Real Arc B580 Numbers)

### 6.1 v0.9.0 baseline (historic)
- Warm 16-tok decode: 75.6–75.8 tok/s; TTFT 188–209 ms; 96-tok cold: 47.0 tok/s; warm-fill startup ~6.9 s.

### 6.2 v0.9.5 baseline at commit `f4134b5` (verified)
- 5 runs warm 16-tok (`"The capital of France"`, `GRAPH=1`, `HC3=1`, 0 misses): median of medians 113.41 tok/s, peak 116.49 tok/s.
- 40-tok: 99.90 mean / 113.15 median tok/s. ChatML 48-tok: 67.9 tok/s. 96-tok cold: 35.3 tok/s. Warm-fill: 4.50–4.77 s for 6,437 experts.

### 6.3 v0.9.6 Phase A at commit `3422e20` (verified, pushed to HQ)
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

### 6.5 Reverted / Abandoned Experiments (Do Not Repeat Blindly)
1. 1-subgroup zero-barrier register `kernel_moe_router_topk_desc`: regressed to 100.23 tok/s (private-memory spills).
2. 1-subgroup SLM router variant: regressed to 115.88 tok/s.
3. 256-thread hybrid 16-SG router (3 WG barriers): noisy 118.74 tok/s vs 0.60 ms baseline.
4. `HCFUSE=1` 2-kernel SLM HC mix: 92.9 tok/s.
5. `ROWS_PER_SG=1` in MoE Phase 1: regressed `ffn` by +0.78 ms; keep `ROWS_PER_SG=2`.
6. `force_safe_moe = true` on graph miss rollback: 36–60 tok/s cliff; replaced by `graph_cooldown_ = 3` fast eager GPU-router + `dyn_hc`.
7. Splitting `kernel_gdn_wy_state_update_f32` K/Q/A/W into separate SLM then back to global scratch: SLM-cached K/Q + global A/W inside WG=256 kernel was fastest (1,817 ms at WG=256 vs 5,054 ms at WG=128).

---

## 7. What Remains to Reach 1,000+ tok/s Prefill (Prioritized)

Profile of 3,798-token 4K prefill (8.5 s at chunk=512, 9.94 s cold at chunk=1024):
1. **GDN WY (`1.82 s` = 22%)**: currently scalar SYCL inner loops (`KK/QK` Gram + `M0K/M0Q` + `U = (I+A)^{-1} RHS` forward solve + `O = W U` + `M += U^T K`). Moving the chunk matmuls (`K K^T`, `Q K^T`, `K M`, `Q M`, `W U`, `U^T K`) to Xe2 XMX DPAS (FP16/BF16 or W4A8/INT8 with FP32 accumulation) will cut this ~8–10× (target ~200 ms).
2. **QSA Attention (`0.54 s` = 6%)**: currently scalar SYCL online-softmax over FP32 K/V cache (`[max_tok, n_kv, hd]`). Replace with XMX FlashAttention-2 (like `FlashAttn2XMXKernel` for dense models) over FP16 or `KV-Q8` K/V and gated epilogue; FP16 KV also halves QSA cache VRAM (5.1 GB → 2.5 GB at 32K).
3. **MoE Non-VRAM Staging (`4.47 s` = 55%)**: at 3,798 tokens, 458 waves of up to 32 experts stream 557 MB of cold/pinned experts from disk/pinned RAM per 512-token chunk. Note this is mostly genuine NVMe/pinned-DMA bandwidth (557 MB / 2.35 s = 237 MB/s across random-shard mmap + disk), but:
   - Avoid `memcpy(dst, sp, slot_size)` double-copy: enqueue `q.memcpy(stage_dev, sp, ...)` directly from pinned spillover slot into `stage_dev` (eliminates 617 ms of CPU memcpy in `t2`).
   - Overlap host fill of wave N+1 with GPU compute of wave N (already partially done via `h2d_ev`, but CPU still copies into `stage_host` synchronously before waiting on GPU).
   - Reuse/hoist `kernel_quantize_rows_q8_tile_f16` across gate+up (already once) and consider `launch_w4a8`/XMX direct grouped kernel with larger `bm` per expert.
   - Warm/cold distinction: in a fully cold run (fresh `qwen4-experts.bmgq4` or `BATTLEMAGE_BMG_CACHE=0`), `t4` transcoding dominates; with warm disk cache (`>9,500` experts cached), `t3` disk reads dominate.

---

## 8. Module Map & Key Environment Variables

- `battlemage-core/`: `device_sycl.cpp` (SYCL queue in-order, `get_sycl_scratch`, `ensure_sycl_scratch_capacity`, bump allocator), `memory.cpp` (`Buffer`, `KVCache`), `tokenizer.cpp`, `scheduler.cpp`, `tensor.cpp`.
- `battlemage-gguf/`: GGUF v3 reader, multi-shard mmap (`tensor_raw_ptr`), metadata, tokenizers.
- `battlemage-quant/`: GGUF dequantizers, `transcode_gguf_to_bmg_q4`, `dequantize_matrix_bmg_q4`, `quantize_matrix_bmg_q4`, AVX2 fused GEMV.
- `battlemage-cpu/`: `cpu_kernels.cpp` (`Model`, `load_tensor_f32_rows`), `qwen4_cpu.cpp` (`Qwen4CpuEngine` reference + GPU backend dispatch + graph replay + `forward_prefill_chunked`).
- `battlemage-kernels/`: `include/kernels.h`, `src/kernels.cpp` (CPU stubs), `src/kernels_sycl.cpp` (all SYCL/ESIMD/XMX kernels including Stage 2 batch kernels).
- `battlemage-runtime/`: `runtime.cpp`, `include/runtime.h`, `src/qwen4_gpu.cpp`, `src/qwen4_gpu.h` (`Qwen4GpuBackend`: resident BMG-Q4 map, 5,280-slot expert arena + 8 scratch slots, pinned spillover pool, `LargeBinaryFile` `.bmgq4` caches, promoter thread, dual-bank GDN/PLE state pools, `command_graph` replay, Stage 2 chunked prefill).
- `tools/main.cpp`: CLI (`--model`, `--prompt`, `--prompt-file`, `--chat`, `--system`, `--tokens`, `--temp`, `--top-p`, `--ctx`, `--info`, `--cpu`, `--show-tokens`, `--kv-q8`, `--quant`, `--bench-json`). Banner: `v0.9.7`.
- `tests/test_qwen4.cpp`: Tests 1–4 CPU; Tests 5–7 SYCL; Test 8 SYCL chunked prefill parity (GDN WY oracle + TinyDims/MediumDims E2E + prefill→graph decode).

Key environment variables:
- `BATTLEMAGE_V095_PREFILL` (default 1): enables chunked prefill for prompts >= 4 tokens.
- `BATTLEMAGE_PREFILL_CHUNK` (default 512, clamp 1..1024): prefill chunk size.
- `BATTLEMAGE_PREFILL_PROFILE=1`: prints `[PrefillProfile ...]` stage breakdowns (emb, ple, gdn, qsa, moe, nonvram waves).
- `BATTLEMAGE_V095_GRAPH=1`, `BATTLEMAGE_V095_HC3=1`, `BATTLEMAGE_V095_PLE_OVERLAP=1`, `BATTLEMAGE_V095_PINGPONG=1`, `BATTLEMAGE_V095_ARGMAX=1`.
- `BATTLEMAGE_GDN_FP32_STATE=1`, `BATTLEMAGE_MOE_CBIAS`, `BATTLEMAGE_MOE_CPROT`, `BATTLEMAGE_EXPERT_CACHE_MB`, `BATTLEMAGE_PINNED_EXPERT_MB`, `BATTLEMAGE_RAM_CACHE_MB`, `BATTLEMAGE_BMG_CACHE`, `BATTLEMAGE_EXPERT_USAGE`.

---

## 9. Recommended Path Forward (Priority Order)

1. **Stage 2 completion (Phase B target >= 1,056 / stretch >= 2,000 tok/s cold 4K)**:
   - Copy-free spillover DMA in `prefill_chunk_moe`: enqueue `q.memcpy(stage_dev + si * slot_size, sp, slot_size)` directly from pinned `sp` instead of `memcpy` to `stage_host` then `q.memcpy`. Saves ~600 ms per 4K chunk.
   - XMX-accelerated WY GDN prefill (replace scalar `KK`, `QK`, `M0K/M0Q`, `W U`, `U^T K` with XMX DPAS blocks; keep FP32 accumulation; verify with Test 8a `1e-4` tolerance).
   - XMX/FP16 FlashAttention for `kernel_qsa_attention_batch_f32` (using FP16 or `KV-Q8` QSA KV cache) + fused `gate_q` epilogue.
   - Re-run cold 512, 2K, 4K needle + arithmetic/code/JSON greedy sanity checks, update docs & JSON logs.
2. **Phase C**: 96K context, quantized QSA KV (`KV-Q8` / `KV-K8V4`), tiered `BMG-Q3` expert arena using DXGI `QueryVideoMemoryInfo`, unmapped expert safety.
3. **Phase D**: suffix n-gram drafter, native `blk.40` MTP in VRAM, low-M W4A8 verify with lossless rejection sampling and rollback, draft length sweep 1–4, `--thinking` control.
4. **Phase E**: apples-to-apples benchmark table vs ArcAngel (plain AR and MTP/lookup separated), docs, HQ push.

---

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
$env:BATTLEMAGE_GIT_SHA="v0.9.7"
& "F:\Programming\Battlemage\build-sycl-aot\bin\battlemage.exe" --model "F:\Programming\Battlemage\models\qwen4\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" --prompt-file <file.txt> --tokens 12 --bench-json <out.json>
```

Run with stage sub-profile:
```powershell
$env:BATTLEMAGE_PREFILL_PROFILE="1"
& "F:\Programming\Battlemage\build-sycl-aot\bin\battlemage.exe" --model "F:\Programming\Battlemage\models\qwen4\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" --prompt-file <file.txt> --tokens 3
```

---

## 11. Final Safety and Reporting Notes

- Before pushing anything to HQ, verify `git status` contains only source/doc changes, no binaries, no `.bmgq4`, no `.gguf`, no logs, no credentials.
- Use `python` (not `python3` on Windows) for `hq.py`.
- When mentioning files in responses, use clickable `file:///` markdown links with forward slashes.
- Keep final reports concise and include only real measured numbers.
- The user asked earlier to shut down the computer once the whole job is completely done. Only shut down if the user explicitly confirms the entire multi-stage mission is finished and requests shutdown.
