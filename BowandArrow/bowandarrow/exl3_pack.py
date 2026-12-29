"""EXL3 (mul1, 2-bit) safetensors & BMGEEXL3 -> BMGEWP01 W_pack packer."""
from __future__ import annotations

import json
import os
import struct
import time
from typing import Dict, Tuple

import numpy as np

MAGIC_RAW = b"BMGEEXL3"
MAGIC_WPACK = b"BMGEWP01"
WPACK_PERM = np.array([0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15], dtype=np.intp)
EXPECTED_MUL1 = 2212286765


def make_header(
    magic: bytes,
    n_layers: int = 40,
    n_experts: int = 256,
    embd: int = 2048,
    ffn: int = 512,
    bits: int = 2,
) -> bytes:
    tr_bytes = (embd // 16) * (ffn // 16) * 64
    proj_bytes = tr_bytes + (embd + ffn) * 2
    slot_bytes = 3 * proj_bytes
    return struct.pack(
        "<8s7I28s",
        magic,
        1,
        bits,
        n_layers,
        n_experts,
        embd,
        ffn,
        slot_bytes,
        b"\x00" * 28,
    )


def parse_header(hdr: bytes) -> Dict[str, object]:
    if len(hdr) < 64:
        raise ValueError("EXL3 header shorter than 64 bytes")
    magic, ver, bits, nl, ne, embd, ffn, slot_bytes, _ = struct.unpack("<8s7I28s", hdr[:64])
    return {
        "magic": magic.decode("ascii", errors="replace"),
        "version": ver,
        "bits": bits,
        "n_layers": nl,
        "n_experts": ne,
        "embd": embd,
        "ffn": ffn,
        "slot_bytes": slot_bytes,
    }


def repack_tile_u32(raw_bytes: bytes, k_dim: int, n_dim: int) -> bytes:
    """Apply Battlemage W_pack permutation: (KT, NT, 16) -> (NT, KT, 16)[:, :, WPACK_PERM]."""
    kt = k_dim // 16
    nt = n_dim // 16
    arr = np.frombuffer(raw_bytes, dtype=np.uint32)
    expected = kt * nt * 16
    if arr.size != expected:
        raise ValueError(f"Expected {expected} uint32 words for K={k_dim},N={n_dim}, got {arr.size}")
    out = arr.reshape(kt, nt, 16).transpose(1, 0, 2)[:, :, WPACK_PERM]
    return np.ascontiguousarray(out).tobytes()


def repack_raw_bmgexl3_to_wpack(raw_path: str, out_path: str, verbose: bool = True) -> Dict[str, object]:
    """Repack an existing BMGEEXL3 file into BMGEWP01 W_pack layout."""
    t0 = time.time()
    with open(raw_path, "rb") as fin:
        hdr_raw = fin.read(64)
        h = parse_header(hdr_raw)
        if h["magic"] != "BMGEEXL3":
            raise ValueError(f"Expected BMGEEXL3, got {h['magic']}")
        nl = int(h["n_layers"])
        ne = int(h["n_experts"])
        embd = int(h["embd"])
        ffn = int(h["ffn"])
        slot_bytes = int(h["slot_bytes"])
        tr_bytes = (embd // 16) * (ffn // 16) * 64
        sv_bytes = (embd + ffn) * 2
        proj_bytes = tr_bytes + sv_bytes
        if slot_bytes != 3 * proj_bytes:
            raise ValueError(f"Unexpected slot_bytes={slot_bytes} != {3 * proj_bytes}")

        tmp_path = out_path + ".tmp"
        with open(tmp_path, "wb") as fout:
            fout.write(make_header(MAGIC_WPACK, nl, ne, embd, ffn, 2))
            total = nl * ne
            for idx in range(total):
                slot = fin.read(slot_bytes)
                if len(slot) != slot_bytes:
                    raise IOError(f"Short read at expert {idx}/{total}")
                # Exact projection order: gate_proj, up_proj, down_proj
                g_tr = repack_tile_u32(slot[0:tr_bytes], embd, ffn)
                g_sv = slot[tr_bytes:proj_bytes]
                u_off = proj_bytes
                u_tr = repack_tile_u32(slot[u_off:u_off + tr_bytes], embd, ffn)
                u_sv = slot[u_off + tr_bytes:u_off + proj_bytes]
                d_off = 2 * proj_bytes
                d_tr = repack_tile_u32(slot[d_off:d_off + tr_bytes], ffn, embd)
                d_sv = slot[d_off + tr_bytes:d_off + proj_bytes]
                fout.write(g_tr + g_sv + u_tr + u_sv + d_tr + d_sv)
                if verbose and (idx + 1) % 2048 == 0:
                    print(f"  repacked {idx + 1}/{total} experts ({time.time() - t0:.1f}s)")
    os.replace(tmp_path, out_path)
    return {
        "out_path": out_path,
        "bytes": os.path.getsize(out_path),
        "elapsed_s": round(time.time() - t0, 2),
        "n_experts_total": nl * ne,
    }


def _read_safetensors_header(path: str) -> Tuple[int, Dict[str, dict]]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hjson = json.loads(f.read(hlen).decode("utf-8"))
    return 8 + hlen, hjson


def pack_exl3_safetensors_to_wpack(
    exl3_dir: str,
    out_path: str,
    wpack: bool = True,
    n_layers: int = 40,
    n_experts: int = 256,
    embd: int = 2048,
    ffn: int = 512,
    verbose: bool = True,
) -> Dict[str, object]:
    """Pack EXL3 mul1 2-bit safetensors shards directly into BMGEWP01 (or BMGEEXL3)."""
    t0 = time.time()
    qcfg_path = os.path.join(exl3_dir, "quantization_config.json")
    idx_path = os.path.join(exl3_dir, "model.safetensors.index.json")
    if not os.path.isfile(qcfg_path) or not os.path.isfile(idx_path):
        raise FileNotFoundError(f"Missing quantization_config.json or model.safetensors.index.json in {exl3_dir}")

    with open(qcfg_path, "r", encoding="utf-8") as f:
        qcfg = json.load(f)
    if qcfg.get("quant_method") != "exl3" or qcfg.get("codebook") != "mul1":
        raise ValueError(f"Unsupported EXL3 config: method={qcfg.get('quant_method')}, codebook={qcfg.get('codebook')}")

    # Validate expert 0 format
    sample_key = "model.language_model.layers.0.mlp.experts.0.gate_proj"
    sample_entry = qcfg.get("tensor_storage", {}).get(sample_key)
    if not sample_entry:
        raise ValueError(f"Missing sample expert key {sample_key} in quantization_config.json")
    if sample_entry.get("bits_per_weight") != 2:
        raise ValueError(f"Expected 2-bit routed experts, got {sample_entry.get('bits_per_weight')}")
    if sample_entry.get("mul1_multiplier") != EXPECTED_MUL1:
        raise ValueError(f"Unexpected mul1_multiplier: {sample_entry.get('mul1_multiplier')}")

    with open(idx_path, "r", encoding="utf-8") as f:
        weight_map: Dict[str, str] = json.load(f)["weight_map"]

    # Open all referenced shard files and cache their safetensors headers.
    shard_headers: Dict[str, Tuple[int, Dict[str, dict]]] = {}
    shard_files: Dict[str, object] = {}
    magic = MAGIC_WPACK if wpack else MAGIC_RAW
    tmp_path = out_path + ".tmp"

    def read_tensor_bytes(tname: str) -> bytes:
        shard_name = weight_map[tname]
        if shard_name not in shard_headers:
            spath = os.path.join(exl3_dir, shard_name)
            shard_headers[shard_name] = _read_safetensors_header(spath)
            shard_files[shard_name] = open(spath, "rb")
        data_off, hdr = shard_headers[shard_name]
        meta = hdr[tname]
        start, end = meta["data_offsets"]
        sf = shard_files[shard_name]
        sf.seek(data_off + start)
        raw = sf.read(end - start)
        if len(raw) != (end - start):
            raise IOError(f"Short read on tensor {tname}")
        return raw

    try:
        with open(tmp_path, "wb") as fout:
            fout.write(make_header(magic, n_layers, n_experts, embd, ffn, 2))
            for layer in range(n_layers):
                for exp in range(n_experts):
                    prefix = f"model.language_model.layers.{layer}.mlp.experts.{exp}."
                    for proj, k_dim, n_dim in (
                        ("gate_proj", embd, ffn),
                        ("up_proj", embd, ffn),
                        ("down_proj", ffn, embd),
                    ):
                        tr = read_tensor_bytes(prefix + proj + ".trellis")
                        suh = read_tensor_bytes(prefix + proj + ".suh")
                        svh = read_tensor_bytes(prefix + proj + ".svh")
                        if wpack:
                            tr = repack_tile_u32(tr, k_dim, n_dim)
                        fout.write(tr)
                        fout.write(suh)
                        fout.write(svh)
                if verbose and (layer + 1) % 8 == 0:
                    print(f"  packed layer {layer + 1}/{n_layers} ({time.time() - t0:.1f}s)")
    finally:
        for sf in shard_files.values():
            sf.close()

    os.replace(tmp_path, out_path)
    return {
        "out_path": out_path,
        "magic": magic.decode("ascii"),
        "bytes": os.path.getsize(out_path),
        "elapsed_s": round(time.time() - t0, 2),
        "n_experts_total": n_layers * n_experts,
    }
