"""BowandArrow baker: builds a Battlemage-compatible tuned model package."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

from .exl3_pack import pack_exl3_safetensors_to_wpack, repack_raw_bmgexl3_to_wpack
from .gguf_inspect import (
    compare_routed_experts,
    parse_gguf,
    read_bmg_resident_fingerprint,
    sha256_file,
)


def battlemage_root() -> Path:
    """Battlemage checkout root (BATTLEMAGE_ROOT overrides).

    Supports both layouts: BowandArrow inside the Battlemage monorepo
    (``<Battlemage>/BowandArrow/bowandarrow/baker.py``) and a sibling checkout
    (``.../BowandArrow`` beside ``.../Battlemage``).
    """
    env = os.environ.get("BATTLEMAGE_ROOT", "").strip()
    if env:
        return Path(env)
    repo_root = Path(__file__).resolve().parents[1]
    outer = repo_root.parent
    if (outer / "CMakeLists.txt").is_file() and (outer / "tools" / "battlemage_capi.cpp").is_file():
        return outer
    sibling = outer / "Battlemage"
    if sibling.is_dir():
        return sibling
    return Path(r"F:\Programming\AIDevving\Battlemage")


def default_battlemage_exe() -> str:
    env = os.environ.get("BATTLEMAGE_EXE", "").strip()
    if env:
        return env
    return str(battlemage_root() / "build-sycl-aot" / "bin" / "battlemage.exe")


DEFAULT_BATTLEMAGE_EXE = default_battlemage_exe()
MANIFEST_NAME = "battlemage-manifest.json"


def _find_companion_shards(gguf_path: str) -> List[str]:
    base = os.path.basename(gguf_path)
    d = os.path.dirname(os.path.abspath(gguf_path))
    if "-00001-of-" not in base:
        return [os.path.abspath(gguf_path)]
    prefix = base.split("-00001-of-")[0]
    suffix = base.split("-00001-of-")[1]
    out = []
    for name in sorted(os.listdir(d)):
        if name.startswith(prefix + "-") and name.endswith("-of-" + suffix):
            out.append(os.path.join(d, name))
    return out


def build_manifest(model_dir: str, extra: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    files = {}
    for root, dirs, fnames in os.walk(model_dir):
        # Skip raw source safetensors caches from manifest hashing if huge/unmodified
        dirs[:] = [d for d in sorted(dirs) if d not in (".cache", "__pycache__")]
        for fn in sorted(fnames):
            if fn in (MANIFEST_NAME, "expert-usage.bin") or fn.endswith(".tmp"):
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, model_dir).replace("\\", "/")
            print(f"  hashing {rel} ({os.path.getsize(full) / (1024*1024):.1f} MiB)...")
            files[rel] = {
                "size": os.path.getsize(full),
                "sha256": sha256_file(full),
            }
    res_fp = read_bmg_resident_fingerprint(os.path.join(model_dir, "qwen4-resident.bmgq4"))
    manifest: Dict[str, object] = {
        "schema": "bowandarrow.battlemage.v1",
        "created_unix": int(time.time()),
        "resident_fingerprint": res_fp,
        "files": files,
    }
    if extra:
        manifest.update(extra)
    out = os.path.join(model_dir, MANIFEST_NAME)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def bake_model(
    src_gguf: str,
    out_dir: str,
    tier: str = "exl3-wpack",
    exl3_dir: Optional[str] = None,
    repack_from: Optional[str] = None,
    copy_drafters_from: Optional[str] = None,
    verify_unchanged_experts_vs: Optional[str] = None,
    battlemage_exe: Optional[str] = None,
) -> Dict[str, object]:
    battlemage_exe = battlemage_exe or default_battlemage_exe()
    src_gguf = os.path.abspath(src_gguf)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    print(f"[BowandArrow] 1/5 Inspecting GGUF: {src_gguf}")
    info = parse_gguf(src_gguf)
    if info.unsupported_types:
        raise ValueError(f"Unsupported GGML types found: {info.unsupported_types}")
    print(f"  arch={info.architecture} tensors={info.n_tensors} mtp_blk40={info.mtp_tensor_count}")

    expert_diff_report = None
    if verify_unchanged_experts_vs:
        print(f"[BowandArrow]     Checking routed experts vs {verify_unchanged_experts_vs}")
        expert_diff_report = compare_routed_experts(verify_unchanged_experts_vs, src_gguf)
        print(f"  min_expert_cosine={expert_diff_report['min_expert_cosine']} unchanged_ok={expert_diff_report['routed_experts_unchanged_ok']}")
        if not expert_diff_report["routed_experts_unchanged_ok"]:
            raise RuntimeError("Routed experts diverged from OG — refusing to pair external base EXL3 experts!")

    print(f"[BowandArrow] 2/5 Staging GGUF shards -> {out_dir}")
    shards = _find_companion_shards(src_gguf)
    staged_main = os.path.join(out_dir, os.path.basename(src_gguf))
    for sp in shards:
        dst = os.path.join(out_dir, os.path.basename(sp))
        if os.path.abspath(sp) != os.path.abspath(dst):
            print(f"  copying {os.path.basename(sp)}...")
            shutil.copy2(sp, dst)

    print(f"[BowandArrow] 3/5 Preparing routed expert tier: {tier}")
    env = os.environ.copy()
    env["BATTLEMAGE_DXGI_ARENA"] = "1"
    env["BATTLEMAGE_MTP_LOAD"] = "1"
    env["BATTLEMAGE_EXPERT_USAGE"] = "0"
    if tier == "exl3-wpack":
        wpack_dst = os.path.join(out_dir, "qwen4-experts-wpack.bmgexl3")
        if os.path.isfile(wpack_dst) and os.path.getsize(wpack_dst) == 8210350144:
            print(f"  existing qwen4-experts-wpack.bmgexl3 found ({os.path.getsize(wpack_dst)} B), reusing.")
        elif repack_from:
            print(f"  repacking raw BMGEEXL3 -> {wpack_dst}")
            repack_raw_bmgexl3_to_wpack(repack_from, wpack_dst)
        elif exl3_dir:
            print(f"  packing EXL3 safetensors from {exl3_dir} -> {wpack_dst}")
            pack_exl3_safetensors_to_wpack(exl3_dir, wpack_dst, wpack=True)
        else:
            raise ValueError("--tier exl3-wpack requires --exl3-dir or --repack-from")
        env["BATTLEMAGE_EXPERT_EXL3"] = "1"
        env["BATTLEMAGE_EXL3_WPACK"] = "1"
    elif tier == "q2":
        env["BATTLEMAGE_EXPERT_Q2"] = "2"
    elif tier == "q3":
        env["BATTLEMAGE_EXPERT_Q3"] = "2"
    elif tier == "q4":
        pass
    else:
        raise ValueError(f"Unknown tier: {tier}")

    if copy_drafters_from:
        for item in ("sagittarius-a.gguf", "glimpse-v1"):
            s = os.path.join(copy_drafters_from, item)
            d = os.path.join(out_dir, item)
            if os.path.abspath(s) == os.path.abspath(d):
                continue
            if os.path.isfile(s) and not os.path.isfile(d):
                print(f"  copying drafter {item}...")
                shutil.copy2(s, d)
            elif os.path.isdir(s) and not os.path.isdir(d):
                print(f"  copying drafter dir {item}...")
                shutil.copytree(s, d)

    print(f"[BowandArrow] 4/5 Compiling resident + MTP caches via {battlemage_exe}")
    cmd = [
        battlemage_exe,
        "--model", staged_main,
        "--prompt", "Hi",
        "--tokens", "4",
        "--ctx", "4096",
        "--temp", "0",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    log_path = os.path.join(out_dir, "bowandarrow-bake.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("=== STDOUT ===\n" + proc.stdout + "\n=== STDERR ===\n" + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"battlemage.exe bake failed (rc={proc.returncode}); see {log_path}")
    print(f"  resident + MTP bake succeeded (log: {log_path})")

    print(f"[BowandArrow] 5/5 Writing {MANIFEST_NAME} with SHA-256 hashes")
    manifest = build_manifest(
        out_dir,
        extra={
            "tier": tier,
            "architecture": info.architecture,
            "n_tensors": info.n_tensors,
            "mtp_tensor_count": info.mtp_tensor_count,
            "main_gguf": os.path.basename(staged_main),
            "expert_diff_check": expert_diff_report,
        },
    )
    print(f"[BowandArrow] Done! fingerprint={manifest['resident_fingerprint']}")
    return manifest
