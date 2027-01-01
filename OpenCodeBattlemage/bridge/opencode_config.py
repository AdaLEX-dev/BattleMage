"""Register the Battlemage provider + OpenCode Desktop plugin in opencode.json."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from .common import (
    DEFAULT_CLI_PATH,
    DEFAULT_CTX,
    DEFAULT_PLUGIN_DIR,
    DEFAULT_PORT,
    DEFAULT_PROVIDER_ID,
    PROJECT_ROOT,
    opencode_config_path,
)


def _plugin_dir_key(path: Path) -> str:
    try:
        return str(path.resolve()).replace("\\", "/").lower()
    except OSError:
        return str(path).replace("\\", "/").lower()


def _model_display_name(model_id: str) -> str:
    low = model_id.lower()
    if "qwen4" in low and "heretic" in low:
        return "Qwen4 35B-A3B Heretic-v3 (Battlemage EXL3 W_pack)"
    if "qwen4" in low:
        return "Qwen4 35B-A3B (Battlemage)"
    return model_id


def register_opencode(
    model_id: str,
    *,
    model_name: str | None = None,
    port: int = DEFAULT_PORT,
    ctx: int = DEFAULT_CTX,
    output_tokens: int = 16384,
    config_path: Path | str | None = None,
    plugin_dir: Path | str | None = None,
    cli_path: Path | str | None = None,
    python_exe: str | None = None,
    set_default: bool = False,
    install_plugin: bool = True,
) -> dict[str, Any]:
    """Merge the Battlemage provider, model and GUI plugin into opencode.json.

    Unrelated configuration is preserved. Writes a one-time backup next to the config.
    """
    cfg_path = Path(config_path) if config_path is not None else opencode_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    log: list[str] = []
    if cfg_path.is_file():
        raw = cfg_path.read_text(encoding="utf-8")
        try:
            config = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as exc:
            raise ValueError(f"Existing config is not valid JSON: {cfg_path}: {exc}") from exc
        if not isinstance(config, dict):
            raise ValueError(f"Existing config must be a JSON object: {cfg_path}")
    else:
        config = {}
    if not config:
        config = {"$schema": "https://opencode.ai/config.json"}

    backup = cfg_path.with_name(cfg_path.name + ".bak-battlemage")
    if cfg_path.is_file() and not backup.exists():
        backup.write_bytes(cfg_path.read_bytes())
        log.append(f"backup: {backup}")

    prov_id = DEFAULT_PROVIDER_ID
    providers = config.setdefault("providers", {})
    if not isinstance(providers, dict):
        raise ValueError("'providers' in config must be an object")
    entry = providers.get(prov_id)
    if not isinstance(entry, dict):
        entry = {}
    entry["name"] = "Battlemage (Intel Arc B580)"
    entry["package"] = "@opencode/ai/providers/openai-compatible"
    settings = entry.get("settings")
    if not isinstance(settings, dict):
        settings = {}
    settings["baseURL"] = f"http://127.0.0.1:{int(port)}/v1"
    settings["apiKey"] = "sk-local"
    entry["settings"] = settings
    models = entry.get("models")
    if not isinstance(models, dict):
        models = {}
    models[model_id] = {
        "name": model_name or _model_display_name(model_id),
        "capabilities": {
            "tools": True,
            "input": ["text"],
            "output": ["text"],
            "reasoning": {
                "supported": True,
                "effort": ["low", "high"],
                "toggle": True,
            },
        },
        "limit": {
            "context": int(ctx),
            "output": int(output_tokens),
        },
        "compatibility": {
            "reasoningField": "reasoning_content",
            "maxTokensField": "max_tokens",
        },
    }
    entry["models"] = models
    providers[prov_id] = entry
    log.append(f"providers.{prov_id} -> {settings['baseURL']}  model={model_id} ctx={int(ctx)}")

    if install_plugin:
        pdir = Path(plugin_dir) if plugin_dir is not None else DEFAULT_PLUGIN_DIR
        cpath = Path(cli_path) if cli_path is not None else DEFAULT_CLI_PATH
        plugins = config.get("plugins")
        if not isinstance(plugins, list):
            plugins = []
        options = {
            "port": int(port),
            "ctx": int(ctx),
            "model": model_id,
            "python": python_exe or sys.executable,
            "cli": str(cpath.resolve()).replace("\\", "/"),
            "projectDir": str(PROJECT_ROOT.resolve()).replace("\\", "/"),
        }
        key = _plugin_dir_key(pdir)
        new_entry = {"package": str(pdir.resolve()).replace("\\", "/"), "options": options}
        replaced = False
        for i, item in enumerate(plugins):
            pkg = item if isinstance(item, str) else (item.get("package") if isinstance(item, dict) else None)
            if isinstance(pkg, str) and _plugin_dir_key(Path(pkg)) == key:
                plugins[i] = new_entry
                replaced = True
                break
        if not replaced:
            plugins.append(new_entry)
        config["plugins"] = plugins
        log.append(f"plugins += {new_entry['package']} (port={int(port)}, model={model_id})")

    if set_default:
        config["model"] = f"{prov_id}/{model_id}"
        log.append(f"model = {config['model']}")

    tmp = cfg_path.with_name(cfg_path.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, cfg_path)
    log.append(f"wrote {cfg_path}")
    return {
        "ok": True,
        "config": str(cfg_path),
        "provider_id": prov_id,
        "model_id": model_id,
        "base_url": f"http://127.0.0.1:{int(port)}/v1",
        "plugin": str(DEFAULT_PLUGIN_DIR.resolve()).replace("\\", "/") if install_plugin else "",
        "set_default": bool(set_default),
        "log": log,
        "updated_unix": int(time.time()),
    }
