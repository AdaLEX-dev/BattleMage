#!/usr/bin/env python3
"""OpenCodeBattlemage CLI — serve Battlemage models to OpenCode and register the provider/plugin."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from bridge.common import (
    DEFAULT_BASE_PROMPT_PATH,
    DEFAULT_CTX,
    DEFAULT_MAX_TOKENS,
    DEFAULT_PLUGIN_DIR,
    DEFAULT_PORT,
    DEFAULT_PROVIDER_ID,
    DEFAULT_TEMPERATURE,
    battlemage_root,
    capi_dll_path,
    discover_models,
    models_dir,
    opencode_config_path,
    resolve_model,
)
from bridge.opencode_config import register_opencode


def _load_prompt(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def cmd_models(_args: argparse.Namespace) -> int:
    models = discover_models()
    print(json.dumps({
        "battlemage_root": str(battlemage_root()),
        "capi_dll": str(capi_dll_path()),
        "models_dir": str(models_dir()),
        "base_prompt": str(DEFAULT_BASE_PROMPT_PATH),
        "plugin_dir": str(DEFAULT_PLUGIN_DIR),
        "opencode_config": str(opencode_config_path()),
        "models": [
            {"id": m.id, "name": m.name, "path": str(m.path), "size_bytes": m.size_bytes,
             "tier": m.tier, "has_wpack": m.has_wpack}
            for m in models
        ],
    }, indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    models = discover_models()
    m = resolve_model(models, args.model)
    if m is None:
        print("ERROR: no Battlemage model found. Run `python opencode_battlemage.py models` to list models.",
              file=sys.stderr)
        return 2
    from bridge.engine import BattlemageEngine
    from bridge.server import BridgeServer, BridgeState

    engine = BattlemageEngine()
    prompt_path = Path(args.base_prompt) if args.base_prompt else DEFAULT_BASE_PROMPT_PATH
    base_prompt = _load_prompt(prompt_path)
    state = BridgeState(
        engine=engine,
        models=models,
        model_id=m.id,
        model_name=m.name,
        base_prompt=base_prompt,
        base_prompt_path=prompt_path,
        inject_base=not args.no_base_prompt,
        thinking=args.thinking,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        ctx=args.ctx,
        port=args.port,
    )
    server = BridgeServer(state, host="127.0.0.1", port=args.port).start()
    print(f"[battlemage-bridge] listening on {state.base_url}  (model={m.id}, ctx={args.ctx})", flush=True)
    if not args.no_base_prompt:
        print(f"[battlemage-bridge] hosted base prompt: {prompt_path}", flush=True)
    state.status = "loading"
    state.log(f"loading {m.name} ({m.id}) ctx={args.ctx} ...")
    t0 = time.time()
    ok, err = engine.load(m.path, args.ctx)
    if not ok:
        state.status = "error"
        state.last_error = err or "model load failed"
        state.log(f"model load FAILED: {state.last_error}")
        print(f"[battlemage-bridge] model load FAILED: {state.last_error}", file=sys.stderr, flush=True)
    else:
        state.loaded_model = m
        state.load_ms = int((time.time() - t0) * 1000)
        state.status = "ready"
        state.last_error = ""
        state.log(f"loaded {m.name} ({m.id}) ctx={args.ctx} in {state.load_ms} ms")
        print(f"[battlemage-bridge] model loaded: {m.name} in {state.load_ms} ms", flush=True)
    try:
        while not state.shutdown_event.is_set():
            time.sleep(0.3)
    except KeyboardInterrupt:
        print("\n[battlemage-bridge] shutting down", flush=True)
    finally:
        try:
            engine.unload()
        finally:
            server.stop()
    return 0 if ok else 1


def cmd_register(args: argparse.Namespace) -> int:
    models = discover_models()
    resolved = resolve_model(models, args.model) if args.model else (models[0] if models else None)
    model_id = resolved.id if resolved is not None else (args.model or "")
    if not model_id:
        print("ERROR: no Battlemage model found and no --model given.", file=sys.stderr)
        return 2
    try:
        res = register_opencode(
            model_id,
            model_name=resolved.name if resolved is not None else None,
            port=args.port,
            ctx=args.ctx,
            config_path=args.config,
            plugin_dir=args.plugin_dir,
            cli_path=args.cli,
            python_exe=args.python,
            set_default=args.set_default,
            install_plugin=not args.no_plugin,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(res, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        prog="opencode-battlemage",
        description="Battlemage <-> OpenCode bridge: loopback OpenAI-compatible server, OpenCode provider/plugin installer",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_m = sub.add_parser("models", help="List Battlemage models and bridge/OpenCode paths")
    p_m.set_defaults(func=cmd_models)

    p_s = sub.add_parser("serve", help="Run the loopback OpenAI-compatible Battlemage bridge")
    p_s.add_argument("--model", default=None, help="Model id (see models) or path (default: first discovered)")
    p_s.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_s.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    p_s.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    p_s.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p_s.add_argument("--thinking", dest="thinking", action="store_true", default=True,
                     help="Enable model thinking (default: on)")
    p_s.add_argument("--no-thinking", dest="thinking", action="store_false",
                     help="Disable model thinking")
    p_s.add_argument("--no-base-prompt", action="store_true")
    p_s.add_argument("--base-prompt", default=None, help="Path to hosted base prompt markdown")
    p_s.set_defaults(func=cmd_serve)

    p_r = sub.add_parser("register", help="Register the Battlemage provider/model and GUI plugin in OpenCode")
    p_r.add_argument("--model", default=None, help="Model id to expose (default: first discovered, e.g. qwen4-heretic-v3)")
    p_r.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_r.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    p_r.add_argument("--config", default=None, help="opencode.json path (default: ~/.config/opencode/opencode.json)")
    p_r.add_argument("--plugin-dir", default=None, help="OpenCode GUI plugin folder (default: ./plugin)")
    p_r.add_argument("--cli", default=None, help="Path to opencode_battlemage.py for the plugin to launch")
    p_r.add_argument("--python", default=None, help="Python executable the plugin should spawn")
    p_r.add_argument("--no-plugin", action="store_true", help="Do not add the GUI plugin entry")
    p_r.add_argument("--set-default", action="store_true", help="Also set OpenCode's default model")
    p_r.set_defaults(func=cmd_register)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
