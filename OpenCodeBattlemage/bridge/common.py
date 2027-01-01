"""Paths and Battlemage model discovery for the OpenCode bridge."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PROVIDER_ID = "battlemage"
DEFAULT_PORT = 8091  # 8090 is used by the local-gsq llama.cpp provider
DEFAULT_CTX = 64000
DEFAULT_TEMPERATURE = 0.6
DEFAULT_MAX_TOKENS = 8192

_HERE = Path(__file__).resolve()
PROJECT_ROOT = _HERE.parents[1]  # .../OpenCodeBattlemage
_AIDEVVING_ROOT = PROJECT_ROOT.parent
DEFAULT_BASE_PROMPT_PATH = PROJECT_ROOT / "base_prompt.md"
DEFAULT_PLUGIN_DIR = PROJECT_ROOT / "battlemage"
DEFAULT_CLI_PATH = PROJECT_ROOT / "opencode_battlemage.py"


def _env_path(name: str) -> Path | None:
    raw = os.environ.get(name, "").strip()
    return Path(raw) if raw else None


def battlemage_root() -> Path:
    """Battlemage checkout root (env BATTLEMAGE_ROOT overrides).

    Supports both layouts: OpenCodeBattlemage inside the Battlemage monorepo
    (``<Battlemage>/OpenCodeBattlemage/bridge/common.py``) and a sibling
    checkout beside ``Battlemage``.
    """
    env = _env_path("BATTLEMAGE_ROOT")
    if env is not None:
        return env
    outer = _AIDEVVING_ROOT
    if (outer / "CMakeLists.txt").is_file() and (outer / "tools" / "battlemage_capi.cpp").is_file():
        return outer
    sibling = outer / "Battlemage"
    if sibling.is_dir():
        return sibling
    return Path(r"F:\Programming\AIDevving\Battlemage")


def capi_dll_path() -> Path:
    env = _env_path("BATTLEMAGE_CAPI_DLL")
    if env is not None:
        return env
    return battlemage_root() / "build-sycl-aot" / "bin" / "battlemage_capi.dll"


def oneapi_bin_candidates() -> list[Path]:
    """Directories that may hold sycl9.dll / svml_dispmd.dll / libmmd.dll."""
    out: list[Path] = []
    env = _env_path("ONEAPI_BIN")
    if env is not None:
        out.append(env)
    tools_root = Path("F:/ProgrammingToolsLocal/oneAPI")
    if tools_root.is_dir():
        for ver in sorted(tools_root.iterdir(), reverse=True):
            b = ver / "bin"
            if (b / "sycl9.dll").is_file():
                out.append(b)
    for cand in (Path(r"F:\ProgrammingToolsLocal\oneAPI\2026.3\bin"),):
        if (cand / "sycl9.dll").is_file() and cand not in out:
            out.append(cand)
    return out


def models_dir() -> Path:
    env = _env_path("BATTLEMAGE_MODELS_DIR")
    if env is not None:
        return env
    return battlemage_root() / "models"


def base_prompt_path() -> Path:
    env = _env_path("BATTLEMAGE_BASE_PROMPT")
    if env is not None:
        return env
    return DEFAULT_BASE_PROMPT_PATH


def opencode_config_dir() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "opencode"


def opencode_config_path() -> Path:
    return opencode_config_dir() / "opencode.json"


# ---------------------------------------------------------------- models

@dataclass
class ModelInfo:
    id: str
    name: str
    path: Path
    size_bytes: int
    has_wpack: bool
    directory: Path

    @property
    def tier(self) -> str:
        if self.has_wpack:
            return "EXL3 2.0 W_pack"
        low = self.name.lower()
        if "qwen4" in low:
            return "GGUF (Qwen4)"
        return "GGUF"


_DRAFTER_WORDS = ("sagittarius", "glimpse", "dflash", "mmproj", "drafter", "mtp")


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "model"


def _friendly_name(directory: Path, stem: str, has_wpack: bool) -> str:
    low = (directory.name + " " + stem).lower()
    if "qwen4" in low and "heretic" in low:
        return "Qwen4-35B-A3B Heretic-v3" + ("" if has_wpack else " (GGUF)")
    if "qwen4" in low:
        return "Qwen4-35B-A3B" + ("" if has_wpack else " (GGUF)")
    return stem


def _part_base(name: str) -> tuple[str, bool]:
    """Return (base_stem, is_first_part). Filter out secondary shards."""
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", name, re.I)
    if m:
        return name[: m.start()], m.group(1) == "00001"
    return name[:-5] if name.lower().endswith(".gguf") else name, True


def _shard_bytes(directory: Path, base: str) -> int:
    total = 0
    for f in directory.glob(base + "*.gguf"):
        if f.is_file():
            total += f.stat().st_size
    return total


def discover_models(root: Path | None = None) -> list[ModelInfo]:
    """Scan Battlemage models/ for runnable GGUF models (skips archive/, drafters, extra shards)."""
    md = Path(root) if root is not None else models_dir()
    if not md.is_dir():
        return []
    skip_dirs = {"archive", "references", "scratch", ".git", "__pycache__", "build", "build-sycl", "build-sycl-aot"}
    found: dict[str, ModelInfo] = {}
    for dirpath, dirnames, filenames in os.walk(md):
        dirnames[:] = [
            d for d in dirnames
            if d.lower() not in skip_dirs and not d.lower().startswith("glimpse")
        ]
        d = Path(dirpath)
        for fn in filenames:
            if not fn.lower().endswith(".gguf"):
                continue
            low = fn.lower()
            if any(w in low for w in _DRAFTER_WORDS):
                continue
            base, is_first = _part_base(fn)
            if not is_first:
                continue
            has_wpack = any(d.glob("*-wpack.bmgexl3")) if d != md else False
            model_id = _slug(d.name) if d != md else _slug(base)
            if model_id in found:
                continue
            size = _shard_bytes(d, base) or (d / fn).stat().st_size
            found[model_id] = ModelInfo(
                id=model_id,
                name=_friendly_name(d, base, has_wpack),
                path=d / fn,
                size_bytes=size,
                has_wpack=has_wpack,
                directory=d,
            )
    def rank(m: ModelInfo):
        return (0 if "qwen4" in m.id else 1, -m.size_bytes, m.id)
    return sorted(found.values(), key=rank)


def resolve_model(models: list[ModelInfo], key: str | None) -> ModelInfo | None:
    if not models:
        return None
    if not key:
        return models[0]
    k = key.strip().lower()
    for m in models:
        if m.id == k or str(m.path).lower() == k or m.name.lower() == k:
            return m
    for m in models:
        if k in m.id or k in m.name.lower():
            return m
    p = Path(key)
    if p.is_file():
        return ModelInfo(id=_slug(p.stem), name=p.stem, path=p, size_bytes=p.stat().st_size,
                         has_wpack=False, directory=p.parent)
    return None
