"""BowandArrow safe archiver: moves a model directory intact without deleting bytes."""
from __future__ import annotations

import json
import os
import shutil
import time
from typing import Dict


def archive_model_dir(src_dir: str, archive_root: str, name: str) -> Dict[str, object]:
    src = os.path.abspath(src_dir)
    if not os.path.isdir(src):
        raise FileNotFoundError(f"Source directory not found: {src}")
    os.makedirs(archive_root, exist_ok=True)
    dst = os.path.abspath(os.path.join(archive_root, name))
    if os.path.exists(dst):
        raise FileExistsError(f"Archive destination already exists: {dst}")

    # Snapshot file count and sizes before moving (zero deletion, zero byte loss!)
    inventory = {}
    total_bytes = 0
    for root, _, fnames in os.walk(src):
        for fn in sorted(fnames):
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, src).replace("\\", "/")
            sz = os.path.getsize(full)
            inventory[rel] = sz
            total_bytes += sz

    shutil.move(src, dst)

    # Verify every single file arrived with exact byte size
    verified_bytes = 0
    for rel, sz in inventory.items():
        p = os.path.join(dst, rel.replace("/", os.sep))
        if not os.path.isfile(p):
            raise RuntimeError(f"Archive verification failed: missing {rel} in {dst}")
        got = os.path.getsize(p)
        if got != sz:
            raise RuntimeError(f"Archive verification failed: size mismatch for {rel}: {got} != {sz}")
        verified_bytes += got

    manifest = {
        "schema": "bowandarrow.archive.v1",
        "archived_unix": int(time.time()),
        "source_path": src,
        "archive_path": dst,
        "file_count": len(inventory),
        "total_bytes": total_bytes,
        "verified_bytes": verified_bytes,
        "files": inventory,
    }
    mpath = os.path.join(dst, "archive-manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest
