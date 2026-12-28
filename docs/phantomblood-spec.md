# PhantomBlood Design Contract & Harness Guardrails

> **Status:** Design spec only. **Do not start implementation** until Qwen4 roadmap items are complete. Language: **Anomaly's Blood** (`anomalyco/blood`, NOT `jkindrix/blood`; v0.0.26 pre-alpha as of Dec 2026; Windows 10/11 experimental). Consult `skills/blood/SKILL.md` and `blood guide` offline docs before coding.

---

## 1. Core Harness Architecture (`PhantomBlood`)

- **Runtime:** Blood modular agent harness; sidecars loaded as configurable plugins/services behind clean interfaces so tools/models can be added/swapped without rewrites.
- **Safety posture:** Loopback-only (`127.0.0.1`); no unaudited TLS termination, no unrestricted FFI, explicit allowlists for filesystem/exec tools.

### 1.1 Modular Sidecars

| Sidecar | Source | Role & Contract |
|---|---|---|
| **`MemKernel`** | `flufy3d/MemKernel` | Fixed **128 KB** store; **`U > T > A` trust ring** for untrusted binary strings; CPU **AVX2** execution to preserve GPU VRAM; prefetch **~35–60 ms ahead** of inference needs. |
| **`Zword`** | `sai2fast/zword` | `zword-mcp` over stdio **or** loopback HTTP `127.0.0.1:8765/mcp`. |
| **`REA`** | `morluto/rea` / `rea-agents` (**npm only**) | Reverse-engineering toolset (~139 tools, ~2 MB total schemas). **Lazy / family-scoped tool loading** instead of dumping all schemas into the prompt at once. |

---

## 2. Qwen4 Harness Guardrails (for Phase 3 Testing & Transcript Collection)

- **Reasoning mode:**
  - `preserve_thinking: true`
  - `reasoning_effort: "high"`
  - Echo `reasoning_content` back across turns cleanly.
  - Separate `` token budget kept **below** generous `max_tokens` so completion never truncates mid-answer.
- **Sampling profiles:**
  - **Thinking mode:** `temp=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`
  - **Non-thinking mode:** `temp=0.7, top_p=0.80, presence_penalty=1.5`
- **Reliability:** Repeated-poll circuit breaker to prevent infinite tool-wait loops.
- **Battlemage endpoint:** Loopback OpenAI-compatible server on `127.0.0.1` (Phase 5).

---

## 3. Future `BattleTendency` Harness Profile (Phase 7)

- **Sampling:** `temp=1.0, top_p=1.0, min_p=0.005`
- **Reasoning control:** `--effort low|high|max`
- **Budget:** `max_tokens >= 4096`
- Per-model configs selected by model ID in `PhantomBlood` so Qwen4 and `BattleTendency` profiles switch automatically.

---

## 4. Phase 3 Transcript Outputs (Calibration Data)

Save real transcripts for Phase 4 expert-routing calibration:
- Coding tasks (C++/Python/JSON)
- Rust / SYCL kernel tasks
- Strict JSON tool-calling (`Zword`, `REA` family-scoped calls)
- Reverse-engineering (RE) workflows
- Capture per-layer expert selection histograms / routing weights alongside task category so hot code/RE experts can be kept in Q4 while cold experts go to `GSQ-RCO` / low-bit.
