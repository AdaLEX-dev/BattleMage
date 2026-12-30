# BowandArrow

Model equipper for **Battlemage**. It prepares, verifies, A/B-compares and safely archives **Qwen4-35B-A3B**
Battlemage packages (`qwen4exp`, `blk.40` MTP, routed experts, EXL3 `W_pack`).

> BowandArrow lives inside the Battlemage repository as `BowandArrow/` (and also runs standalone beside a
> `Battlemage` checkout). Serving a prepared model to **OpenCode** lives in `OpenCodeBattlemage/`.

## Scope — what BowandArrow can and cannot equip

- **Qwen4-35B-A3B (`qwen4exp`)**: supported end-to-end — EXL3 `W_pack` packing (`BMGEWP01`), GGUF staging,
  `battlemage.exe` resident/MTP cache compilation, manifest SHA-256 verification, live C-API load smoke test,
  A/B comparison, safe archiving.
- **Dense GGUF models (Llama-3.x etc.)**: BowandArrow is **not** a converter for them — Battlemage loads dense
  GGUF directly. `inspect` works on any GGUF v3 header, but `pack-exl3` / `bake --tier exl3-wpack` are Qwen4-only.
- **Next target (planning)**: Muse-Glimmer 1.5 30B EXL3 SC-2.5 + DFlash-2 — see `docs/muse-glimmer-plan.md`.
- **Parked**: Mistral Neo (NemoChonk) / BattleTendency — archived under `labs/nemochonk/`, not built.

## Subcommands

- `inspect <gguf> [--diff-experts <og.gguf>]` — parse GGUF v3 header, verify supported GGML types, count `blk.40.*` MTP tensors, and optionally verify routed-expert dequantized cosine equivalence against an OG checkpoint.
- `pack-exl3 (--exl3-dir <dir> | --repack-from <raw.bmgexl3>) --out <file>` — pack EXL3 `mul1` 2-bit routed experts into Battlemage's `BMGEWP01` (`W_pack`) 128-K supertile arena (`8,210,350,144` bytes).
- `bake <src.gguf> --out-dir <dir> --tier exl3-wpack|q2|q3|q4 [...]` — stage shards, pack experts, invoke `battlemage.exe` to compile resident + MTP caches, copy drafters, and emit `battlemage-manifest.json` with SHA-256 hashes.
- `verify <model_dir> [--skip-large] [--skip-gpu]` — verify every SHA-256 in `battlemage-manifest.json`, validate headers, and smoke-load live through `battlemage_capi.dll` (zero HTTP server).
- `compare <og.gguf> <new.gguf> --out <report.json>` — isolated A/B comparison covering integrity, fingerprints, load/TTFT/tok/s performance, reasoning trio (`17*23=391`, `is_prime`, strict JSON), and an 8-prompt lawful dual-use refusal battery.
- `archive <src_dir> --archive-root <dir> --name <name>` — move a model directory intact into `<archive_root>/<name>/` with a verified `archive-manifest.json` (**zero deletion**).

Battlemage paths default to the repository root when BowandArrow is inside the Battlemage repo, or to the
sibling `../Battlemage` checkout when standalone. `BATTLEMAGE_ROOT`, `BATTLEMAGE_EXE` and
`BATTLEMAGE_CAPI_DLL` override them.

## Example: Qwen4 Heretic-v3

```powershell
# From the Battlemage repo root
python BowandArrow\bowandarrow.py inspect models\qwen4-heretic-v3\Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf `
  --diff-experts models\archive\qwen4-og\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf

python BowandArrow\bowandarrow.py bake <new.gguf> `
  --out-dir models\qwen4-heretic-v3 `
  --tier exl3-wpack --exl3-dir <exl3-dir> `
  --copy-drafters <drafter_source_dir> `
  --verify-unchanged-experts-vs <og_shard1.gguf>

python BowandArrow\bowandarrow.py verify models\qwen4-heretic-v3 --skip-large
python BowandArrow\bowandarrow.py archive models\qwen4 `
  --archive-root models\archive --name qwen4-og
```

## Tests

```powershell
python -m unittest discover -s BowandArrow/tests
```
