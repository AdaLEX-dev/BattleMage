# Battlemage Memory Map & Binary Formats

> **Doc index:** [`docs/README.md`](README.md) · Master roadmap: [`roadmap.md`](roadmap.md) · Qwen4 checklist: [`qwen4-roadmap.md`](qwen4-roadmap.md)

> **Status:** Verified Phase C (`v1.0.0`) Arc B580 measurements: DXGI-queried dynamic expert arena (`BATTLEMAGE_DXGI_ARENA=1`), `KV-Q8` packed QSA cache (`10,560 B/tok`), fixed `5 MiB` circular `idx_raw` ring (1,024 rows), optional tiered `BMG-Q3` arena (`BATTLEMAGE_EXPERT_Q3=0/1/2`, up to `6,520` slots), contiguous FP16 GDN state pool (30.0 MiB), dual-bank ping-pong state/snapshot pools, adaptive 16 GB-safe pinned host spillover pool (up to 5,120 MiB / 3,034 slots), and 4K macro-window Layer-Major prefill (peak host RAM `6.2 GiB` warm 4K, `6.5 GiB` at 104K, `11.7 GiB` fully cold 4K).

---

## 1. Target Hardware Profile

| Component | Spec |
|---|---|
| GPU | **Intel Arc B580 (`bmg-g21`, PCI `0x8086:0xe20b`)**, Xe2-HPG |
| Compute | 20 Xe2 cores / 160 XMX engines (`160 CUs` in Level Zero), SIMD16, 128 KiB SLM/WG |
| Cache / VRAM | 18 MiB L2, **12 GB GDDR6** (**11,875 MiB allocatable**), **456 GB/s** peak bandwidth |
| Host Link | PCIe 4.0 x8 (~14 GB/s unidirectional practical DMA) |
| Host RAM | **16.65 GiB** physical RAM (Windows 11; ~9.8 GiB free at idle before engine launch) |
| Storage | NVMe on `F:` (~408 GB free) |

---

## 2. Qwen4-35B-A3B Arc B580 VRAM Map (11,875 MiB Allocatable)

Model: `Qwen4-35B-A3B-UD-Q4_K_M` (2 shards, 35.2 GB on disk: 40 trunk layers = 30 GDN + 10 QSA + 1 MTP layer `blk.40` + 20B PLE n-gram table).

| Region | Size (MiB) | Notes |
|---|---:|---|
| 475 non-expert resident weights (`BMG-Q4`) | **1,241.9 – 1,242.5** | HC mixers, GDN/QSA projections, routers, shared experts, PLE key/value, LM head (`output.weight`). |
| Routed expert VRAM arena (`raw_arena`) | **DXGI-sized** (~7,168 – 8,704) | Phase C `BATTLEMAGE_DXGI_ARENA=1` queries DXGI `QueryVideoMemoryInfo` after loading residents: `budget = free_mb - (768 os_margin + 512 lm_ws [192 chunk] + 96 gdn_misc + 1.25 × kv_est_mb)`. Yields **`5,080` Q4 slots** at 4K (`244.6 MiB` free VRAM) and **`4,240` Q4 slots** at 104K (`568.7 MiB` free VRAM). Optional `BATTLEMAGE_EXPERT_Q3=1/2` fits **`5,800`–`6,520` slots** in the same arena (`1.3125 MiB`/Q3 slot vs `1.6875 MiB`/Q4 slot). |
| VRAM scratch ring (`v0.9.0`) | **13.5** | `8` slots × `1.6875 MiB` appended inside `raw_arena`. Fits inside the 50 MiB budget slack — **0 resident slots lost** (`8,923.5 MiB` total arena). |
| GDN recurrent state (30 layers, FP16 pool `v0.9.5`) | **30.0** | Contiguous `gdn_state_pool` (`30 × 32 heads × 128 × 128 × 2 B`; halved from 60.0 MiB FP32, opt-out `BATTLEMAGE_GDN_FP32_STATE=1`). |
| GDN `conv1d` history (30 layers, FP32) | **~0.7** | `(d_conv - 1) × conv_channels × 4 B` per recurrent layer. |
| QSA KV cache (10 layers, `KV-Q8` default) | **5 – 1,320** | Exact `10,560 B/tok` (INT8 codes + FP16 per-64-dim scales across 10 QSA layers). `BATTLEMAGE_QSA_KV_Q8=0` reverts to FP32 (`40,960 B/tok`). Fixed **`5 MiB`** circular `idx_raw` ring (1,024 rows across 10 layers vs ~500 MiB @ 96K). |
| HC / GDN / QSA / MoE / LM staging + descriptors | **~40** | Reusable device buffers, `hc_norm_dev`, `gdn_static`, `moe_desc`, `pre_moe_stage_dev` (+ optional `pre_moe_stage_dev_b` if `ASYNC_H2D=1`). |
| **Driver / OS / Display Headroom** | **245 – 569** | Verified DXGI free VRAM: `244.6 MiB` @ 4K, **`568.7 MiB` @ 104K** (`BATTLEMAGE_VRAM_RESERVE_MB` overrides 768 MiB margin). |

### QSA 10-Layer KV Cache Scaling (Verified Exact `KV-Q8` vs `FP32`)
| Context | FP32 (`40,960 B/tok`) | **`KV-Q8` (`10,560 B/tok`, Phase C default)** | `idx_raw` Circular Ring |
|---:|---:|---:|---:|
| 512 tok | ~20 MiB | **~5.2 MiB** | 5.0 MiB (fixed) |
| 4,096 tok | ~160 MiB | **~41 MiB** | 5.0 MiB (fixed) |
| 32,768 tok | ~1,280 MiB | **~330 MiB** | 5.0 MiB (fixed) |
| 98,304 tok (96K) | ~3,840 MiB | **~990 MiB** | 5.0 MiB (fixed) |
| 131,072 tok (128K) | ~5,120 MiB | **~1,320 MiB** | 5.0 MiB (fixed) |

*(Exact per-token `KV-Q8` cost = `10 layers × 2 (K,V) × [n_kv_heads × head_dim × 1 B codes + n_kv_heads × ceil(head_dim/64) × 2 B FP16 scales]` = `10,560 B/tok` for Qwen4-35B-A3B. `keep_mask_dev` adds `10 B/tok`.)*

---

## 3. 16 GiB Windows 11 Host RAM Budget

| Region | `v0.8.0` (verified) | `v0.9.0` (verified) |
|---|---:|---:|
| CPU FP32 copies of GPU-resident weights | **~5.0 GiB** *(wasted on token 0!)* | **~0 GiB** *(skipped via `need_mat` in `load_layer`)* |
| Pinned `BMG-Q4` spillover pool (`sycl::malloc_host`) | `0` | Adaptive **`<= 5.0 GiB`** (`v0.9.8`: `min(5120 MB, avail - 3584 MB, 32% total)`, `0` if `avail <= 3072 MB`; 3,034 slots on this 16.65 GiB host; `BATTLEMAGE_PINNED_EXPERT_MB` overrides) |
| Raw GGUF CPU-fallback slice cache | Up to 10 GiB (adaptive) | Capped **`<= 1.5 GiB`** when spillover pool active (verified cold 4K peak host RAM **11,714 MiB** with `BATTLEMAGE_BMG_CACHE=0`) |
| OS + driver + GGUF mmap working set | ~4–6 GiB | ~4–6 GiB *(leaves generous headroom; avoids WDDM paging)* |

> **Critical constraint:** On 16 GB Windows 11, never pin 8+ GiB via `sycl::malloc_host`. WDDM caps pinned system memory near ~50% of RAM and exceeding it triggers severe thrashing. The `v0.9.8` adaptive formula queries Win32 `GlobalMemoryStatusEx` at runtime and keeps a 3.5 GiB OS/desktop reserve plus a 32% total-RAM cap; if free RAM drops below 3 GiB it disables pinned spillover (`0`).

---

## 4. Per-Expert `BMG-Q4` VRAM Slot Byte Layout

Each `Qwen4-35B-A3B` routed expert has `gate [n_ff, embd]`, `up [n_ff, embd]`, and `down [embd, n_ff]`, quantized to group-32 symmetric INT4 (`BMG-Q4`: zero-point 8, 4 × `uint32_t` = 16 B packed nibbles + 1 × `uint16_t` = 2 B FP16 scale = **18 B per 32 weights = 4.5 bpw**).

Every sub-buffer is 256-byte aligned:

| Offset (bytes) | Field | Size (bytes) | Layout |
|---:|---|---:|---|
| `0` | `gate` packed + 256B pad + scales | `589,824` | `[n_ff × (embd/32) × 4]` u32 + `[n_ff × (embd/32)]` f16 |
| `589,824` | `up` packed + 256B pad + scales | `589,824` | `[n_ff × (embd/32) × 4]` u32 + `[n_ff × (embd/32)]` f16 |
| `1,179,648` | `down` packed + 256B pad + scales | `589,824` | `[embd × (n_ff/32) × 4]` u32 + `[embd × (n_ff/32)]` f16 |
| **Total** | **`L.slot_size`** | **`1,769,472 B` (`1.6875 MiB`)** | All 40 layers uniform; 10,240 total experts = **17.3 GiB** full model. Prefill staging defaults to `STAGE_SLOTS=64` in Layer-Major (108 MiB per ping-pong pinned host buffer × 2 = 216 MiB + 108 MiB VRAM staging; 32 in chunk-major fallback); `BATTLEMAGE_PREFILL_STAGE_SLOTS` overrides 4..128. |

*(Optional `BMG-Q3` tier in Phase C `v1.0.0`: 3 × `uint32_t` = 12 B + 2 B FP16 scale = 14 B per 32 weights = 3.5 bpw → **`1.3125 MiB`/expert** (`qwen4-experts.bmgq3`, magic `BMG30001`, slot-table bit 30 `0x40000000u`) → up to **`6,520` VRAM slots** on B580 via `BATTLEMAGE_EXPERT_Q3=2`, or hybrid Q4-hot + Q3-tail via `BATTLEMAGE_EXPERT_Q3=1` + `BATTLEMAGE_EXPERT_Q4_HOT_FRAC`.)*

### MoE Kernel Descriptor Format (`kernel_moe_bmg_q4_f16`)
Each selected expert occupies `16 × uint32_t` (64 bytes) in `desc_dev`, referencing byte offsets inside `raw_arena` (identical for both VRAM resident slots and VRAM scratch slots):
- `[0..1]` `gate_packed` u64 offset · `[2..3]` `gate_scales` u64 offset
- `[4..5]` `up_packed` u64 offset · `[6..7]` `up_scales` u64 offset
- `[8..9]` `down_packed` u64 offset · `[10..11]` `down_scales` u64 offset
- `[12]` expert index (`u32`) · `[13]` router weight (`f32` bits) · `[14..15]` padding

---

## 5. `.bmgq4` Disk Cache Binary Specs (`v0.9.0`)

Both files live alongside the GGUF model directory (gitignored via `*.bmgq4`) and are validated against a deterministic 64-bit FNV-1a `model_fingerprint` hashing layout version `0x5157343000000001`, Qwen4 dims, tensor count, GGUF file size, and key tensor shapes/types. On Windows, I/O uses a custom Win32 `LargeBinaryFile` (`CreateFileA` + `SetFilePointerEx`) to handle files **> 4 GiB** safely.

### 5.1 `qwen4-resident.bmgq4` (`BMGR0001`)
Written atomically via `.tmp` + rename.
- **32-byte header**: `char magic[8] = "BMGR0001"`, `u64 fingerprint`, `u32 count`, `u32 reserved`, `u64 total_payload_bytes`.
- **Repeated `count` times**: `u32 name_len`, `char name[name_len]`, `u64 rows`, `u64 cols`, `u64 packed_bytes`, `u64 scales_bytes`, `u8 packed[packed_bytes]`, `u8 scales[scales_bytes]`.
- Expected size for Qwen4-35B-A3B: **~1.21 GiB** (475 tensors).

### 5.2 `qwen4-experts.bmgq4` (`BMGE0001`)
Indexed append-only store; survives eviction of experts from VRAM/spillover.
- **32-byte header**: `char magic[8] = "BMGE0001"`, `u64 fingerprint`, `u32 n_layers`, `u32 n_experts`, `u64 slot_size_0`.
- **Index table** (`n_layers × n_experts × 16 B`; for `40×256` = **163,840 B = 160 KiB**):
  - `u64 file_offset` (`0` = not cached), `u32 byte_size`, `u32 flags`.
- **Payloads**: contiguous append-only `L.slot_size` blobs starting at byte `163,872`. Sorted by `file_offset` during startup warm-fill for sequential NVMe bandwidth.
- Grows from **~8.9 GiB** (warm 5,280 experts) up to **~17.3 GiB** (all 10,240 experts cached).

---

## 6. Dense Model VRAM Footprints (Verified `v0.7` AOT `bmg-g21`)

| Model | `BMG-Q4` VRAM | `BMG-Q3` VRAM | `llama.cpp` SYCL | KV Cache (`KV-FP16 → KV-Q8`, 512 tok) |
|---|---:|---:|---:|---|
| Llama 3.2 1B (`Q4_0`) | **663.16 MiB** | **516 MiB** | 729.75 MiB | `21.00 → 10.83 MiB` (`0.52×`) |
| Llama 3.2 3B (`Q4_0`) | **1,724.03 MiB** | **1,341 MiB** | 1,823 MiB | — |
| Llama 3.1 8B (`Q4_K_M`) | **4,308.64 MiB** | **3,351 MiB** | 4,685 MiB | `76.00 → 39.19 MiB` (`0.52×`) |
