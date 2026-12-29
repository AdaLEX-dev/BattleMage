"""Pure-Python GGUF v3 inspector, SHA-256 hasher, and routed-expert comparator."""
from __future__ import annotations

import hashlib
import os
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# GGML types supported by Battlemage's GGUF loader / quant kernels.
SUPPORTED_GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    23: ("IQ4_XS", 256, 136),
    30: ("BF16", 1, 2),
}

KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


@dataclass
class TensorMeta:
    name: str
    dims: List[int]
    ggml_type: int
    offset: int

    @property
    def type_name(self) -> str:
        info = SUPPORTED_GGML_TYPES.get(self.ggml_type)
        return info[0] if info else f"TYPE_{self.ggml_type}"

    @property
    def n_elems(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def byte_size(self) -> int:
        info = SUPPORTED_GGML_TYPES.get(self.ggml_type)
        if not info:
            return 0
        _, bs, bb = info
        return (self.n_elems // bs) * bb


@dataclass
class GGUFInfo:
    path: str
    file_size: int
    version: int
    n_tensors: int
    n_kv: int
    architecture: str
    data_offset: int
    mtp_tensor_count: int
    ggml_type_counts: Dict[int, int] = field(default_factory=dict)
    unsupported_types: List[int] = field(default_factory=list)
    tensors: Dict[str, TensorMeta] = field(default_factory=dict)
    metadata: Dict[str, object] = field(default_factory=dict)


def sha256_file(path: str, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def read_bmg_resident_fingerprint(path: str) -> Optional[str]:
    """Read uint64 fingerprint from a qwen4-resident.bmgq4 header (magic BMGR0001, 32 bytes)."""
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        hdr = f.read(32)
    if len(hdr) < 32 or hdr[:8] != b"BMGR0001":
        return None
    # ResidentCacheHeader (qwen4_gpu.cpp:463): char magic[8]; uint64 fingerprint; uint32 count; uint32 reserved; uint64 total_payload_bytes;
    fp, cnt, _res, payload = struct.unpack_from("<QIIQ", hdr, 8)
    return f"0x{fp:016x} (tensors={cnt}, payload={payload})"


def _read_u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_str(f) -> str:
    n = _read_u64(f)
    return f.read(n).decode("utf-8", errors="replace")


def _read_scalar(f, vt: int):
    if vt == 0:
        return struct.unpack("<B", f.read(1))[0]
    if vt == 1:
        return struct.unpack("<b", f.read(1))[0]
    if vt == 2:
        return struct.unpack("<H", f.read(2))[0]
    if vt == 3:
        return struct.unpack("<h", f.read(2))[0]
    if vt == 4:
        return struct.unpack("<I", f.read(4))[0]
    if vt == 5:
        return struct.unpack("<i", f.read(4))[0]
    if vt == 6:
        return struct.unpack("<f", f.read(4))[0]
    if vt == 7:
        return struct.unpack("<?", f.read(1))[0]
    if vt == 8:
        return _read_str(f)
    if vt == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if vt == 11:
        return struct.unpack("<q", f.read(8))[0]
    if vt == 12:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unsupported GGUF value type: {vt}")


def _skip_value(f, vt: int, capture: bool = False):
    if vt == 9:
        et = _read_u32(f)
        cnt = _read_u64(f)
        if et in (0, 1, 7):
            f.seek(cnt, os.SEEK_CUR)
            return f"<array[{cnt}]>"
        if et in (2, 3):
            f.seek(cnt * 2, os.SEEK_CUR)
            return f"<array[{cnt}]>"
        if et in (4, 5, 6):
            f.seek(cnt * 4, os.SEEK_CUR)
            return f"<array[{cnt}]>"
        if et in (10, 11, 12):
            f.seek(cnt * 8, os.SEEK_CUR)
            return f"<array[{cnt}]>"
        vals = []
        for _ in range(cnt):
            v = _skip_value(f, et, capture=capture and cnt <= 16)
            if capture and cnt <= 16:
                vals.append(v)
        return vals if (capture and cnt <= 16) else f"<array[{cnt}]>"
    return _read_scalar(f, vt)


def parse_gguf(path: str) -> GGUFInfo:
    fsize = os.path.getsize(path)
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path} (magic={magic!r})")
        ver = _read_u32(f)
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)

        meta: Dict[str, object] = {}
        arch = ""
        for _ in range(n_kv):
            key = _read_str(f)
            vt = _read_u32(f)
            keep = key in (
                "general.architecture",
                "general.name",
                "general.quantization_version",
                "general.file_type",
                "qwen4exp.block_count",
                "qwen4exp.expert_count",
                "qwen4exp.expert_used_count",
                "qwen4exp.embedding_length",
                "qwen4exp.context_length",
            )
            val = _skip_value(f, vt, capture=keep)
            if keep:
                meta[key] = val
            if key == "general.architecture" and isinstance(val, str):
                arch = val

        tensors: Dict[str, TensorMeta] = {}
        type_counts: Dict[int, int] = {}
        mtp_count = 0
        for _ in range(n_tensors):
            name = _read_str(f)
            ndim = _read_u32(f)
            dims = [int(_read_u64(f)) for _ in range(ndim)]
            ttype = _read_u32(f)
            toff = _read_u64(f)
            tensors[name] = TensorMeta(name=name, dims=dims, ggml_type=ttype, offset=toff)
            type_counts[ttype] = type_counts.get(ttype, 0) + 1
            if name.startswith("blk.40."):
                mtp_count += 1

        align = int(meta.get("general.alignment", 32)) if isinstance(meta.get("general.alignment"), int) else 32
        pos = f.tell()
        data_offset = ((pos + align - 1) // align) * align

    unsupported = sorted(t for t in type_counts if t not in SUPPORTED_GGML_TYPES)
    return GGUFInfo(
        path=path,
        file_size=fsize,
        version=ver,
        n_tensors=n_tensors,
        n_kv=n_kv,
        architecture=arch,
        data_offset=data_offset,
        mtp_tensor_count=mtp_count,
        ggml_type_counts=type_counts,
        unsupported_types=unsupported,
        tensors=tensors,
        metadata=meta,
    )


def _dequant_q4_k_row(raw: bytes) -> np.ndarray:
    """Dequantize one or more Q4_K blocks (256 elems / 144 bytes per block)."""
    n_blk = len(raw) // 144
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blk, 144)
    d = buf[:, 0:2].view(np.float16).astype(np.float32)       # (nb, 1)
    dmin = buf[:, 2:4].view(np.float16).astype(np.float32)    # (nb, 1)
    sc = buf[:, 4:16]                                         # (nb, 12)
    qs = buf[:, 16:144]                                       # (nb, 128)
    out = np.empty((n_blk, 256), dtype=np.float32)
    for j in range(4):
        idx_lo = j * 2
        idx_hi = j * 2 + 1
        if j < 2:
            s1 = (sc[:, idx_lo] & 0x3F).astype(np.float32)
            m1 = (sc[:, idx_lo + 4] & 0x3F).astype(np.float32)
            s2 = (sc[:, idx_hi] & 0x3F).astype(np.float32)
            m2 = (sc[:, idx_hi + 4] & 0x3F).astype(np.float32)
        else:
            s1 = ((sc[:, idx_lo + 4] & 0x0F) | ((sc[:, idx_lo - 4] >> 6) << 4)).astype(np.float32)
            m1 = ((sc[:, idx_lo + 4] >> 4) | ((sc[:, idx_lo] >> 6) << 4)).astype(np.float32)
            s2 = ((sc[:, idx_hi + 4] & 0x0F) | ((sc[:, idx_hi - 4] >> 6) << 4)).astype(np.float32)
            m2 = ((sc[:, idx_hi + 4] >> 4) | ((sc[:, idx_hi] >> 6) << 4)).astype(np.float32)
        q = qs[:, j * 32:(j + 1) * 32]
        out[:, j * 64:j * 64 + 32] = d * s1[:, None] * (q & 0x0F).astype(np.float32) - dmin * m1[:, None]
        out[:, j * 64 + 32:j * 64 + 64] = d * s2[:, None] * (q >> 4).astype(np.float32) - dmin * m2[:, None]
    return out.reshape(-1)


def _dequant_q5_k_row(raw: bytes) -> np.ndarray:
    """Dequantize Q5_K blocks (256 elems / 176 bytes per block)."""
    n_blk = len(raw) // 176
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blk, 176)
    d = buf[:, 0:2].view(np.float16).astype(np.float32)
    dmin = buf[:, 2:4].view(np.float16).astype(np.float32)
    sc = buf[:, 4:16]
    qh = buf[:, 16:48]
    qs = buf[:, 48:176]
    out = np.empty((n_blk, 256), dtype=np.float32)
    for j in range(4):
        idx_lo = j * 2
        idx_hi = j * 2 + 1
        if j < 2:
            s1 = (sc[:, idx_lo] & 0x3F).astype(np.float32)
            m1 = (sc[:, idx_lo + 4] & 0x3F).astype(np.float32)
            s2 = (sc[:, idx_hi] & 0x3F).astype(np.float32)
            m2 = (sc[:, idx_hi + 4] & 0x3F).astype(np.float32)
        else:
            s1 = ((sc[:, idx_lo + 4] & 0x0F) | ((sc[:, idx_lo - 4] >> 6) << 4)).astype(np.float32)
            m1 = ((sc[:, idx_lo + 4] >> 4) | ((sc[:, idx_lo] >> 6) << 4)).astype(np.float32)
            s2 = ((sc[:, idx_hi + 4] & 0x0F) | ((sc[:, idx_hi - 4] >> 6) << 4)).astype(np.float32)
            m2 = ((sc[:, idx_hi + 4] >> 4) | ((sc[:, idx_hi] >> 6) << 4)).astype(np.float32)
        q = qs[:, j * 32:(j + 1) * 32]
        h1 = ((qh >> (2 * j)) & 1) << 4
        h2 = ((qh >> (2 * j + 1)) & 1) << 4
        out[:, j * 64:j * 64 + 32] = d * s1[:, None] * ((q & 0x0F) | h1).astype(np.float32) - dmin * m1[:, None]
        out[:, j * 64 + 32:j * 64 + 64] = d * s2[:, None] * ((q >> 4) | h2).astype(np.float32) - dmin * m2[:, None]
    return out.reshape(-1)


def _dequant_q6_k_row(raw: bytes) -> np.ndarray:
    """Dequantize Q6_K blocks (256 elems / 210 bytes per block)."""
    n_blk = len(raw) // 210
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blk, 210)
    ql = buf[:, 0:128]
    qh = buf[:, 128:192]
    sc = buf[:, 192:208].view(np.int8).astype(np.float32)
    d = buf[:, 208:210].view(np.float16).astype(np.float32)
    out = np.empty((n_blk, 256), dtype=np.float32)
    for half in range(2):
        ql_h = ql[:, half * 64:(half + 1) * 64]
        qh_h = qh[:, half * 32:(half + 1) * 32]
        sc_h = sc[:, half * 8:(half + 1) * 8]
        q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.float32) - 32.0
        q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.float32) - 32.0
        q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.float32) - 32.0
        q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.float32) - 32.0
        base = half * 128
        out[:, base:base + 16] = d * sc_h[:, 0:1] * q1[:, 0:16]
        out[:, base + 16:base + 32] = d * sc_h[:, 1:2] * q1[:, 16:32]
        out[:, base + 32:base + 48] = d * sc_h[:, 2:3] * q2[:, 0:16]
        out[:, base + 48:base + 64] = d * sc_h[:, 3:4] * q2[:, 16:32]
        out[:, base + 64:base + 80] = d * sc_h[:, 4:5] * q3[:, 0:16]
        out[:, base + 80:base + 96] = d * sc_h[:, 5:6] * q3[:, 16:32]
        out[:, base + 96:base + 112] = d * sc_h[:, 6:7] * q4[:, 0:16]
        out[:, base + 112:base + 128] = d * sc_h[:, 7:8] * q4[:, 16:32]
    return out.reshape(-1)


def _dequant_q8_0_row(raw: bytes) -> np.ndarray:
    """Dequantize Q8_0 blocks (32 elems / 34 bytes per block)."""
    n_blk = len(raw) // 34
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blk, 34)
    d = buf[:, 0:2].view(np.float16).astype(np.float32)
    qs = buf[:, 2:34].view(np.int8).astype(np.float32)
    return (d * qs).reshape(-1)


def dequant_blocks(raw: bytes, ggml_type: int) -> Optional[np.ndarray]:
    if ggml_type == 8:
        return _dequant_q8_0_row(raw)
    if ggml_type == 12:
        return _dequant_q4_k_row(raw)
    if ggml_type == 13:
        return _dequant_q5_k_row(raw)
    if ggml_type == 14:
        return _dequant_q6_k_row(raw)
    if ggml_type == 0:
        return np.frombuffer(raw, dtype=np.float32).copy()
    if ggml_type == 1:
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    return None


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return float(np.dot(a, b) / (na * nb))


def compare_routed_experts(
    og_path: str,
    new_path: str,
    sample_layers: Tuple[int, ...] = (0, 10, 19, 27, 35, 39),
) -> Dict[str, object]:
    """Compare sampled routed expert slices & key dense tensors between two GGUFs."""
    og = parse_gguf(og_path)
    nw = parse_gguf(new_path)

    expert_results = []
    dense_diffs = []
    with open(og_path, "rb") as fo, open(new_path, "rb") as fn:
        for layer in sample_layers:
            for suffix in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"):
                name = f"blk.{layer}.{suffix}"
                if name not in og.tensors or name not in nw.tensors:
                    continue
                to = og.tensors[name]
                tn = nw.tensors[name]
                row_elems = to.dims[0]
                if to.dims != tn.dims or row_elems == 0:
                    expert_results.append({"name": name, "ok": False, "reason": "shape_mismatch"})
                    continue
                # Sample first 16 rows of expert 0
                sample_elems = min(row_elems * 16, 32768)
                info_o = SUPPORTED_GGML_TYPES.get(to.ggml_type)
                info_n = SUPPORTED_GGML_TYPES.get(tn.ggml_type)
                if not info_o or not info_n:
                    expert_results.append({"name": name, "ok": False, "reason": "unsupported_type"})
                    continue
                bo = (sample_elems // info_o[1]) * info_o[2]
                bn = (sample_elems // info_n[1]) * info_n[2]
                fo.seek(og.data_offset + to.offset)
                ro = fo.read(bo)
                fn.seek(nw.data_offset + tn.offset)
                rn = fn.read(bn)
                raw_eq = (to.ggml_type == tn.ggml_type) and (ro == rn)
                cos = None
                if raw_eq:
                    cos = 1.0
                else:
                    vo = dequant_blocks(ro, to.ggml_type)
                    vn = dequant_blocks(rn, tn.ggml_type)
                    if vo is not None and vn is not None and vo.shape == vn.shape:
                        cos = _cosine(vo, vn)
                expert_results.append({
                    "name": name,
                    "og_type": to.type_name,
                    "new_type": tn.type_name,
                    "raw_equal": raw_eq,
                    "cosine": round(cos, 6) if cos is not None else None,
                })

        # Also check a couple of known Heretic-modified dense tensors vs untouched MTP tensor.
        for name in (
            "blk.18.ssm_out.weight",
            "blk.19.attn_output.weight",
            "blk.39.ffn_down_shexp.weight",
            "blk.40.ffn_gate_inp.weight",
        ):
            if name not in og.tensors or name not in nw.tensors:
                continue
            to, tn = og.tensors[name], nw.tensors[name]
            sample_elems = min(to.n_elems, 32768)
            info_o, info_n = SUPPORTED_GGML_TYPES.get(to.ggml_type), SUPPORTED_GGML_TYPES.get(tn.ggml_type)
            if not info_o or not info_n:
                continue
            fo.seek(og.data_offset + to.offset)
            ro = fo.read((sample_elems // info_o[1]) * info_o[2])
            fn.seek(nw.data_offset + tn.offset)
            rn = fn.read((sample_elems // info_n[1]) * info_n[2])
            raw_eq = (to.ggml_type == tn.ggml_type) and (ro == rn)
            vo = dequant_blocks(ro, to.ggml_type)
            vn = dequant_blocks(rn, tn.ggml_type)
            cos = _cosine(vo, vn) if (vo is not None and vn is not None and vo.shape == vn.shape) else None
            dense_diffs.append({
                "name": name,
                "og_type": to.type_name,
                "new_type": tn.type_name,
                "raw_equal": raw_eq,
                "cosine": round(cos, 6) if cos is not None else None,
            })

    cosines = [r["cosine"] for r in expert_results if r.get("cosine") is not None]
    min_cos = min(cosines) if cosines else 0.0
    all_high = bool(cosines) and min_cos >= 0.990
    return {
        "og_path": og_path,
        "new_path": new_path,
        "routed_experts_unchanged_ok": all_high,
        "min_expert_cosine": round(min_cos, 6),
        "expert_samples": expert_results,
        "dense_spot_checks": dense_diffs,
    }
