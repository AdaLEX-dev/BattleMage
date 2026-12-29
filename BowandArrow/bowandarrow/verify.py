"""BowandArrow verifier: manifest SHA-256 checks + live battlemage_capi.dll GPU load."""
from __future__ import annotations

import ctypes
import json
import os
import time
from typing import Dict

from .baker import MANIFEST_NAME, battlemage_root
from .exl3_pack import parse_header
from .gguf_inspect import parse_gguf, read_bmg_resident_fingerprint, sha256_file


def default_capi_dll() -> str:
    env = os.environ.get("BATTLEMAGE_CAPI_DLL", "").strip()
    if env:
        return env
    return str(battlemage_root() / "build-sycl-aot" / "bin" / "battlemage_capi.dll")


DEFAULT_CAPI_DLL = default_capi_dll()

BM_TOK_CB = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p)
BM_CANCEL_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)


def load_capi_lib(dll_path: str = DEFAULT_CAPI_DLL):
    dll_dir = os.path.dirname(os.path.abspath(dll_path))
    if hasattr(os, "add_dll_directory"):
        for d in (
            dll_dir,
            r"F:\ProgrammingToolsLocal\oneAPI\2026.3\bin",
            r"F:\ProgrammingToolsLocal\oneAPI\2026.3\bin\compiler",
            r"F:\ProgrammingToolsLocal\oneAPI\2026.3\redist\intel64",
        ):
            if os.path.isdir(d):
                os.add_dll_directory(d)
    lib = ctypes.CDLL(dll_path)
    lib.bm_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    lib.bm_load.restype = ctypes.c_int
    lib.bm_unload.argtypes = []
    lib.bm_unload.restype = ctypes.c_int
    lib.bm_generate_messages.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        BM_TOK_CB,
        BM_CANCEL_CB,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.bm_generate_messages.restype = ctypes.c_int
    lib.bm_last_stats_json.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
    lib.bm_last_stats_json.restype = ctypes.c_int
    return lib


def verify_manifest_hashes(model_dir: str, skip_large: bool = False) -> Dict[str, object]:
    mpath = os.path.join(model_dir, MANIFEST_NAME)
    if not os.path.isfile(mpath):
        return {"ok": False, "error": f"Missing {MANIFEST_NAME} in {model_dir}"}
    with open(mpath, "r", encoding="utf-8") as f:
        m = json.load(f)
    checked = []
    bad = []
    for rel, meta in m.get("files", {}).items():
        full = os.path.join(model_dir, rel.replace("/", os.sep))
        if not os.path.isfile(full):
            bad.append({"file": rel, "error": "missing"})
            continue
        sz = os.path.getsize(full)
        if sz != meta["size"]:
            bad.append({"file": rel, "error": f"size mismatch {sz} != {meta['size']}"})
            continue
        if skip_large and sz > 2 * 1024 * 1024 * 1024:
            checked.append({"file": rel, "size": sz, "sha256": "skipped_large"})
            continue
        h = sha256_file(full)
        if h != meta["sha256"]:
            bad.append({"file": rel, "error": f"sha256 mismatch {h} != {meta['sha256']}"})
            continue
        checked.append({"file": rel, "size": sz, "sha256": h})
    return {
        "ok": len(bad) == 0,
        "checked_count": len(checked),
        "bad": bad,
        "resident_fingerprint": read_bmg_resident_fingerprint(os.path.join(model_dir, "qwen4-resident.bmgq4")),
    }


def smoke_load_capi(gguf_path: str, dll_path: str | None = None, prompt: str = "What is 17 * 23? Answer with just the number.") -> Dict[str, object]:
    """Load model directly in-process via battlemage_capi.dll (zero HTTP server)."""
    dll_path = dll_path or default_capi_dll()
    os.environ["BATTLEMAGE_DXGI_ARENA"] = "1"
    os.environ["BATTLEMAGE_EXPERT_USAGE"] = "0"
    os.environ["BATTLEMAGE_QSA_KV_Q8"] = "1"
    d = os.path.dirname(os.path.abspath(gguf_path))
    if os.path.isfile(os.path.join(d, "qwen4-experts-wpack.bmgexl3")):
        os.environ["BATTLEMAGE_EXPERT_EXL3"] = "1"
        os.environ["BATTLEMAGE_EXL3_WPACK"] = "1"

    lib = load_capi_lib(dll_path)
    err = ctypes.create_string_buffer(1024)
    t0 = time.time()
    rc = lib.bm_load(os.path.abspath(gguf_path).encode("utf-8"), 4096, 2, 1, err, len(err))
    load_ms = round((time.time() - t0) * 1000.0, 1)
    if rc != 0:
        return {"ok": False, "rc": rc, "error": err.value.decode("utf-8", errors="replace"), "load_ms": load_ms}

    try:
        chunks = []

        @BM_TOK_CB
        def on_tok(ptr, n, _u):
            if ptr and n > 0:
                chunks.append(ctypes.string_at(ptr, n).decode("utf-8", errors="replace"))

        @BM_CANCEL_CB
        def on_cancel(_u):
            return 0

        msgs = json.dumps([{"role": "user", "content": prompt}]).encode("utf-8")
        grc = lib.bm_generate_messages(
            b"You are a concise assistant.",
            msgs,
            32,
            0.0,
            0,
            on_tok,
            on_cancel,
            None,
            err,
            len(err),
        )
        sbuf = ctypes.create_string_buffer(4096)
        slen = ctypes.c_size_t(0)
        lib.bm_last_stats_json(sbuf, len(sbuf), ctypes.byref(slen))
        stats = json.loads(sbuf.value.decode("utf-8", errors="replace")) if slen.value > 0 else {}
        ans = "".join(chunks).strip()
        return {
            "ok": grc == 0 and bool(stats.get("loaded", False)) and len(ans) > 0,
            "load_ms": load_ms,
            "gen_rc": grc,
            "answer": ans,
            "stats": stats,
            "error": err.value.decode("utf-8", errors="replace"),
        }
    finally:
        lib.bm_unload()


def verify_model_dir(model_dir: str, skip_large: bool = False, skip_gpu: bool = False, dll_path: str | None = None) -> Dict[str, object]:
    report: Dict[str, object] = {"model_dir": model_dir}
    mcheck = verify_manifest_hashes(model_dir, skip_large=skip_large)
    report["manifest"] = mcheck

    wpack = os.path.join(model_dir, "qwen4-experts-wpack.bmgexl3")
    if os.path.isfile(wpack):
        with open(wpack, "rb") as f:
            hdr = parse_header(f.read(64))
        report["exl3_wpack"] = {
            "header": hdr,
            "size": os.path.getsize(wpack),
            "ok": hdr["magic"] == "BMGEWP01" and os.path.getsize(wpack) == 8210350144,
        }

    ggufs = [
        fn for fn in sorted(os.listdir(model_dir))
        if fn.lower().endswith(".gguf")
        and "-00002-of-" not in fn.lower()
        and "sagittarius" not in fn.lower()
        and "dflash" not in fn.lower()
        and "glimpse" not in fn.lower()
    ]
    if not ggufs:
        report["ok"] = False
        report["error"] = "No primary GGUF shard found"
        return report
    main_gguf = os.path.join(model_dir, ggufs[0])
    ginfo = parse_gguf(main_gguf)
    report["gguf"] = {
        "file": ggufs[0],
        "architecture": ginfo.architecture,
        "n_tensors": ginfo.n_tensors,
        "mtp_tensor_count": ginfo.mtp_tensor_count,
        "unsupported_types": ginfo.unsupported_types,
    }
    if not skip_gpu:
        report["gpu_load"] = smoke_load_capi(main_gguf, dll_path=dll_path)

    report["ok"] = (
        bool(mcheck.get("ok"))
        and len(ginfo.unsupported_types) == 0
        and (skip_gpu or bool(report.get("gpu_load", {}).get("ok")))
        and (not os.path.isfile(wpack) or bool(report.get("exl3_wpack", {}).get("ok")))
    )
    return report
