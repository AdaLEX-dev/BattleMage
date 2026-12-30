# Supported models & model preparation

Battlemage is a from-scratch C++20 / SYCL-XMX LLM inference engine for **Intel Arc Battlemage (B580, 12 GB VRAM)**.
This page is the honest support matrix for the `v1.0.5` / `experimental` era.

## Quick matrix

| Model family | Status | How to run | Model preparation needed? |
|---|---|---|---|
| **Qwen4-35B-A3B** (`qwen4exp`, incl. Heretic-v3) | **Primary, verified flagship** | `battlemage.exe`, `battlemage_capi.dll`, OpenCode bridge | **Yes** — GGUF package + Qwen4 caches / EXL3 experts via `BowandArrow/bowandarrow.py bake` |
| **Llama 3.x dense** (e.g. Llama-3.2-1B/3B Q4_0, Llama-3.1-8B Instruct Q4_K_M) | Dense pipeline present and exercised locally | `battlemage.exe --model <gguf>` / `--chat` | **No** — point Battlemage straight at the GGUF |
| Other dense GGUF architectures (Qwen dense, Gemma, …) | Dense GGUF pipeline is generic Llama/Qwen/Gemma-style, but **only Llama 3.x is exercised today** | Try `battlemage.exe --model <gguf>` | No BowandArrow step; expect to verify tokenizer/chat-template/ops per model |
| **Muse-Glimmer 1.5 30B** (`Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-2.5bpw` + assistant `3.0bpw`) | **Next flagship target — planning only (MG-0..MG-4)** | Not implemented yet; see [`docs/muse-glimmer-plan.md`](muse-glimmer-plan.md) | Planned EXL3 SC + DFlash-2 pack pipeline |
| **Mistral Neo — NemoChonk (`NemoChonk-Nano-95B-A7B`, BattleTendency)** | **Parked** | Not supported; archived under [`labs/nemochonk/`](../labs/nemochonk/README.md) | Parked — do not expect it to run |

## Qwen4-35B-A3B (`qwen4exp`) — the flagship

Qwen4-35B-A3B needs a prepared Battlemage package because it uses a hybrid stack that is not a plain GGUF run:
40 trunk layers (30 Gated DeltaNet + 10 Qwen Sparse Attention), 4-stream Hyper-Connections, Per-Layer Embeddings
(PLE), 256-expert top-8 MoE, and a native `blk.40` MTP layer.

Typical package directory (`models/<name>/`):

| File | Role |
|---|---|
| `Qwen4-...-00001-of-00002.gguf` + `00002-of-00002.gguf` (or `-00001-of-N`) | GGUF weights/tokenizer (e.g. `UD-Q4_K_XL`, `UD-Q4_K_M`) |
| `qwen4-resident.bmgq4` | Clean resident tensors cache (`BMGR0001`) |
| `qwen4-mtp-res.bmgq4`, `qwen4-mtp-experts.bmgq4` | MTP layer `blk.40` caches |
| `qwen4-experts-wpack.bmgexl3` (optional `q2`/`q3`/`q4` tier instead) | Routed experts: `EXL3 2.0` `mul1` 2-bit experts in Battlemage `BMGEWP01` W_pack arena (`8,210,350,144` bytes) |
| `sagittarius-a.gguf`, `glimpse-v1/` (optional drafters) | Copy-first/MTP drafters (`SPEC_MODE=3`) |
| `battlemage-manifest.json` | SHA-256 manifest + resident fingerprint + tier/arch metadata |

### Preparing Qwen4 with BowandArrow

`BowandArrow` inside this repo is the **Qwen4 model equipper**:

```powershell
# 1. Inspect a candidate GGUF (and optionally verify routed experts match the OG Qwen4 base)
python BowandArrow/bowandarrow.py inspect <model.gguf> --diff-experts <og_shard1.gguf>

# 2. Bake a package (EXL3 W_pack experts + resident/MTP caches + drafters + SHA-256 manifest)
python BowandArrow/bowandarrow.py bake <model.gguf> `
  --out-dir models/<name> `
  --tier exl3-wpack --exl3-dir <exl3-experts-dir> `
  --copy-drafters <drafter-source-dir> `
  --verify-unchanged-experts-vs <og_shard1.gguf>

# 3. Verify hashes/headers and smoke-load live through battlemage_capi.dll
python BowandArrow/bowandarrow.py verify models/<name> --skip-large
```

- `--tier q2 | q3 | q4` uses Battlemage's own expert/cache compilation path instead of EXL3 `W_pack`.
- `exl3-wpack` expects an EXL3 `mul1` 2-bit experts source compatible with Qwen4-35B-A3B (e.g. the community
  `Qwen4-35B-A3B-EXL3-v3-12GB` expert package) and verifies that the routed experts in the new GGUF match the OG
  base (`--verify-unchanged-experts-vs`) before pairing them.
- `verify` checks every manifest hash, the `BMGEWP01` header/size, and loads the model live via the C ABI.
- Example flagship package: `qwen4-heretic-v3` (`Qwen4-35B-A3B-Uncensored-Heretic-v3`, `UD-Q4_K_XL` shards +
  `qwen4-experts-wpack.bmgexl3` + resident/MTP caches + drafters).

**BowandArrow is not a generic model converter.** `pack-exl3` and `bake --tier exl3-wpack` are Qwen4-specific;
`inspect` parses any GGUF v3 header, but there is no arbitrary-architecture conversion pipeline yet. Dense models
do **not** need BowandArrow — Battlemage consumes their GGUF directly.

## Dense GGUF models (no equipping needed)

The dense pipeline (`!model->is_qwen4()`) streams a standard GGUF layer-by-layer and runs on GPU with paged
KV cache, W4A8/W4A16 XMX prefill, FlashDecode, and optional `--kv-q8`. The repository has been exercised with
Llama-3.2-1B-Instruct-Q4_0, Llama-3.2-3B-Instruct-Q4_0 and Meta-Llama-3.1-8B-Instruct-Q4_K_M.

```powershell
battlemage.exe --model path\to\model.gguf --chat "Hello" --tokens 128 --ctx 4096 --temp 0.6
battlemage.exe --model path\to\model.gguf --serve --port 18080
```

Caveats: chat-template selection covers Qwen4 (`ChatML + reasoning effort`) and Llama-3 Instruct; other dense
architectures (Gemma, Qwen dense, etc.) may load through the generic dense path but are **not** part of the
verified support matrix yet.

## Next flagship target — Muse-Glimmer 1.5 30B (planning)

The next target is **Muse-Glimmer 1.5 30B** `(muse_glimmer_text)`, a 52-layer dense hybrid-attention
model (39 sliding-window-2048 + 13 full NoPE layers, GQA 32Q/2KV) with an official `DFlash-2`
(`block_size=16`) drafter:

- Primary checkpoint: `Honkware/Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-2.5bpw` (mixed EXL3 SC
  1.5–4 bpw text + 5-bit head; 8.273 GiB text layers + `lm_head` excluding BF16 embedding) and
  `Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw` (1.293 GiB).
- Target hardware: Arc B580 12 GB (456 GB/s) — 100% VRAM-resident text-only, split KV_Q8
  (39 fixed 2048 rings + 13 growing full-attention layers), `~1.6 GiB` headroom target.
- **Status:** planning only; no engine code yet. Full frozen spec, verified checkpoint facts,
  EXL3 multi-bpw kernel design and MG-0..MG-4 milestones: [`docs/muse-glimmer-plan.md`](muse-glimmer-plan.md).
- **Parked:** Mistral Neo / NemoChonk (`BattleTendency`) lives under
  [`labs/nemochonk/`](../labs/nemochonk/README.md) and is not built by the root CMake tree.

## Other integration

- **OpenCode**: `OpenCodeBattlemage/` provides the loopback OpenAI-compatible bridge over `battlemage_capi.dll`
  and a Desktop plugin (`⚡ Load Battlemage`, `/battlemage`, hosted base prompt) used with
  `battlemage/qwen4-heretic-v3`.
- **CLI / C ABI**: `battlemage.exe` and `battlemage_capi.dll`; the in-process C ABI exposes
  `bm_load`, `bm_generate_messages`, `bm_generate_chat`, `bm_last_stats_json`, `bm_unload`.
