# BattleTendency Baking Recipe (`NemoChonk-Nano-95B-A7B`)

> **Status:** Planned for Phase 4. **Do not start implementation** until Phase 3 transcripts exist. Model: Mistral 5 Nano / `NemoChonk-Nano-95B-A7B-Preview` custom `.bmg` build.
> **Full implementation plan + verified upstream architecture:** [`battletendency-plan.md`](battletendency-plan.md).

---

## 1. Chosen Path: Path B (Dense Trunk + Calibrated Low-Bit Experts)

- **Base architecture (verified against upstream `params.json`):** `NemoChonk-Nano-95B-A7B` - 40 blocks / 72 sublayers (`hybrid_layer_pattern`), `d_model=3,072`, 3-stream wide residual, 32 GDP-3 linear-attention mixers, 8 sparse MQA + DSA layers, 28 shortcut latent MoEs (`3,072 -> 768` squeeze, 512 routed top-10 + 1 shared, latent RMSNorm, routed scale 3.16) + 4 dense clamped-ReLU2 MLPs + 8 mixer-only blocks, 262,144 vocab (tekken), 1-layer sequential MoE MTP (depth 3, compressed drafter). See `battletendency-plan.md`.
- **Target size on disk:** ~**35 GB**.

### 1.1 Exact Patched Dense Trunk (`CreeJee Arm H4`)

- Combine **`Heretic-Uncensored`** + orthogonal **`Concise v2`** into the exact patched dense trunk: all **312 exact patched dense trunk matrices** from `CreeJee Arm H4`.
- **Critical freeze rule:** Keep `w_decay` and `w_beta` **frozen on all 32 `w_gdp_in` tensors**.
- Use the **full trunk weights** (not just the rank-64 LoRA).
- Reference for pure **72-writer abliteration**: `OpenUncensored` `abliteration_edit.safetensors`.

### 1.2 Routed-Expert Calibration & Mixed-Precision

- Calibrate routed-expert importance using **Phase 3 transcripts** (coding, Rust/SYCL, JSON tool calling, RE).
- Keep **hot code experts in Q4**; quantize **cold experts to `GSQ-RCO` / low-bit**.
- **Mixed-bitrate `EXL3` roadmap:** See [`docs/breakthrough-audit-200tps.md`](breakthrough-audit-200tps.md) §2.2 — `xe-serve` `#399` measured `EXL3 3.12 bpw` at `132.4` vs MXFP4 `116.6 tok/s` (`-57 W`, `2.93` vs `3.83 J/tok` on `2× B70`); mixed-bitrate `EXL3`/`BMG` is the target path for `NemoChonk-Nano-95B`.
- **Vision encoder:** Skip Pixtral vision encoder (text/code deployment only).
- **MTP drafter:** Prefer **compressed 1.08–1.80 GB** MTP drafter over the 3.53 GB `Q8_0` variant.
- **Mandatory verification gates:**
  1. Re-verify activation drift on 2-bit experts against FP16/reference baseline.
  2. Verify MTP draft acceptance rate and lossless exactness.
  3. Verify `--effort low|high|max` behavior.

### 1.3 Optional Path A Cross-Check

- Only if useful: run a parser/sanity check on **`Enpora` Seraph `Hybrid 179` (34.9 GiB)** to validate the `.bmg` conversion/parser before committing Path B.
