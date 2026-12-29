# OpenCodeBattlemage

Serves **Battlemage** models (equipped by `BowandArrow/`) to **OpenCode**.
Part of the Battlemage repository (`OpenCodeBattlemage/`), and also runnable standalone beside a `Battlemage`
checkout (set `BATTLEMAGE_ROOT` if the checkout is elsewhere):

- a loopback OpenAI-compatible bridge over `battlemage_capi.dll` (in-process engine, model switching, hosted base prompt, Qwen4 tool-call translation, SSE streaming),
- an **OpenCode Desktop GUI plugin** with a `⚡ Load Battlemage` title-bar button, a **Battlemage** side panel, and `/battlemage` / `battlemage.panel` / `battlemage.unload` commands,
- `base_prompt.md`, injected ahead of OpenCode's system prompt on every request (toggleable from the panel or `/admin/prompt`).

BowandArrow remains the model equipper (`inspect`, `pack-exl3`, `bake`, `verify`, `compare`, `archive`); Battlemage is the engine; this project is the OpenCode adapter.

## Layout

```text
OpenCodeBattlemage/
├── opencode_battlemage.py        CLI: models | serve | register
├── opencode_battlemage.cmd       cmd wrapper
├── base_prompt.md                hosted base prompt
├── bridge/                       common.py engine.py protocol.py server.py opencode_config.py
├── battlemage/                   OpenCode Desktop GUI plugin (plugin.toml, init.js, icons/)
└── tests/                        unittest suite
```

## Quick start

```powershell
# from the Battlemage repo root (or `cd OpenCodeBattlemage` first)
python OpenCodeBattlemage/opencode_battlemage.py models
python OpenCodeBattlemage/opencode_battlemage.py register --model qwen4-heretic-v3 --port 8091 --ctx 64000
python OpenCodeBattlemage/opencode_battlemage.py serve --model qwen4-heretic-v3 --port 8091 --ctx 64000
```

`register` merges into `~/.config/opencode/opencode.json` (one-time backup `opencode.json.bak-battlemage`):

- provider `battlemage` (`@opencode/ai/providers/openai-compatible`, `baseURL: http://127.0.0.1:8091/v1`, `apiKey: sk-local`) with model `qwen4-heretic-v3` (`tools: true`, `context: 64000`, `output: 16384`),
- plugin entry `<resolved path>/OpenCodeBattlemage/battlemage` with `options: {port, ctx, model, python, cli, projectDir}`.

Port **8091** is the default (kept distinct from common local-llama.cpp ports such as 8090).

## Launching from OpenCode Desktop

- **Title bar:** `⚡ Load Battlemage` — if the bridge is offline it spawns
  `python opencode_battlemage.py serve --port 8091 --ctx 64000 --model <target>` detached, waits for
  `/health`, and loads the model into VRAM; if the bridge is already up it calls `POST /admin/load`.
  When loaded it shows `⚡ qwen4-heretic-v3` and clicking opens the panel.
- **Battlemage panel** (session side region, launcher **Battlemage**): bridge/model status, every discovered
  Battlemage model with **Load / Reload**, **Unload**, and a **Hosted base prompt** on/off toggle.
- **Commands / palette:** `Battlemage: Load model` (slash `/battlemage`), `Battlemage: Open panel`,
  `Battlemage: Unload model`.
- The plugin requests capabilities `network` and `process`. OpenCode Desktop asks once to enable a plugin
  (`Settings > Extensions > Plugins`); changes to plugin files re-ask because approval hashes the folder.

`register` can instead set the default model with `--set-default` (not done by default).

## Bridge API

Loopback only: `http://127.0.0.1:8091`

- `GET /health` — bridge/engine status (`status`, `loaded`, `model`, `load_ms`, `error`, `ctx`, `base_prompt`).
- `GET /v1/models` — discovered models (id/name/tier/size/context/path); `POST /api/show`.
- `POST /v1/chat/completions` — non-streaming + SSE streaming, native Qwen4 tool calling: the OpenAI
  `tools[]` array is rendered into the Qwen4 prompt template and `<tool_call>` output is parsed into OpenAI
  `tool_calls` (`finish_reason: "tool_calls"`). JSON-style tool calls are accepted too.
- `GET /api/tags`, `GET /v1/logs`.
- `POST /admin/load {"model": "<id>"}` / `POST /admin/unload`.
- `GET /admin/prompt` → `{text, path, inject}`; `POST /admin/prompt {"text"?: "...", "inject"?: bool}`
  (writing `text` saves `base_prompt.md`).
- `POST /admin/shutdown` — stops the bridge (the plugin leaves the launched bridge running between sessions).

Only one Battlemage model may be loaded at a time (single Arc B580 / 12 GB VRAM). Context default is 64,000
tokens (`qwen4-heretic-v3` loads in ~5.4 s with the EXL3 W_pack). Base prompt injection prepends
`base_prompt.md` ahead of the OpenCode system prompt and tool preamble.

## Verification (2026-12-29, live)

- `python -m unittest discover -s tests`: 16/16 OK (protocol, discovery/register merge, bridge HTTP/SSE/tool/admin).
- Real engine: `serve --model qwen4-heretic-v3 --ctx 64000` → loaded in **5384 ms** (`EXL3 2.0 W_pack`, 0 spill).
- `POST /v1/chat/completions` non-stream → `BM_OPENCODE_OK` (1104p/3c, 3.2 s); stream → `Hello there friend.` (1.0 s);
  tool call → `shell {"command":"echo BM_TOOL_OK"}` (`finish_reason: tool_calls`, 1.5 s).
- OpenCode CLI end-to-end: `opencode run --standalone --model battlemage/qwen4-heretic-v3 "Reply with exactly: OC_BRIDGE_OK"`
  → `OC_BRIDGE_OK` (11 OpenCode tools, 6903p/3c, 12.3 s).
- OpenCode config lists `battlemage/qwen4-heretic-v3`; `/api/plugin` reports local GUI plugin `battlemage` active.
- Plugin `init.js` exercised against the live bridge with a stubbed Desktop API (render panel, title-bar label,
  base prompt toggle, open-panel action).

## Tests

```powershell
python -m unittest discover -s tests
```
