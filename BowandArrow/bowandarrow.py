#!/usr/bin/env python3
"""BowandArrow CLI — convert, verify, A/B compare, and archive Battlemage models."""
from __future__ import annotations

import argparse
import json
import sys

from bowandarrow.archiver import archive_model_dir
from bowandarrow.baker import DEFAULT_BATTLEMAGE_EXE, bake_model
from bowandarrow.compare import compare_models
from bowandarrow.exl3_pack import pack_exl3_safetensors_to_wpack, repack_raw_bmgexl3_to_wpack
from bowandarrow.gguf_inspect import compare_routed_experts, parse_gguf
from bowandarrow.verify import DEFAULT_CAPI_DLL, verify_model_dir


def main() -> int:
    ap = argparse.ArgumentParser(prog="bowandarrow", description="Battlemage model converter, verifier & archiver")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect GGUF header, MTP blk.40 tensors, GGML types & optional expert diff")
    p_ins.add_argument("gguf")
    p_ins.add_argument("--diff-experts", default=None, help="Compare routed experts vs reference OG GGUF")

    p_pk = sub.add_parser("pack-exl3", help="Pack EXL3 mul1 2-bit safetensors or raw BMGEEXL3 into BMGEWP01 W_pack")
    p_pk.add_argument("--exl3-dir", default=None)
    p_pk.add_argument("--repack-from", default=None)
    p_pk.add_argument("--out", required=True)
    p_pk.add_argument("--raw", action="store_true", help="Write BMGEEXL3 instead of BMGEWP01")

    p_bk = sub.add_parser("bake", help="Build a full Battlemage-tuned model directory + manifest")
    p_bk.add_argument("src_gguf")
    p_bk.add_argument("--out-dir", required=True)
    p_bk.add_argument("--tier", choices=["exl3-wpack", "q2", "q3", "q4"], default="exl3-wpack")
    p_bk.add_argument("--exl3-dir", default=None)
    p_bk.add_argument("--repack-from", default=None)
    p_bk.add_argument("--copy-drafters", default=None)
    p_bk.add_argument("--verify-unchanged-experts-vs", default=None)
    p_bk.add_argument("--battlemage-exe", default=DEFAULT_BATTLEMAGE_EXE)

    p_vf = sub.add_parser("verify", help="Verify manifest SHA-256s, headers & live GPU load")
    p_vf.add_argument("model_dir")
    p_vf.add_argument("--skip-large", action="store_true")
    p_vf.add_argument("--skip-gpu", action="store_true")
    p_vf.add_argument("--dll", default=DEFAULT_CAPI_DLL)

    p_cp = sub.add_parser("compare", help="A/B compare OG vs new model (integrity, perf, quality, refusals)")
    p_cp.add_argument("og_gguf")
    p_cp.add_argument("new_gguf")
    p_cp.add_argument("--out", required=True)
    p_cp.add_argument("--battlemage-exe", default=DEFAULT_BATTLEMAGE_EXE)
    p_cp.add_argument("--hash-shards", action="store_true")

    p_ar = sub.add_parser("archive", help="Safely move a model directory into Battlemage archive (zero deletion)")
    p_ar.add_argument("src_dir")
    p_ar.add_argument("--archive-root", required=True)
    p_ar.add_argument("--name", required=True)

    args = ap.parse_args()

    if args.cmd == "inspect":
        info = parse_gguf(args.gguf)
        out = {
            "path": info.path,
            "file_size": info.file_size,
            "version": info.version,
            "architecture": info.architecture,
            "n_tensors": info.n_tensors,
            "n_kv": info.n_kv,
            "mtp_tensor_count": info.mtp_tensor_count,
            "ggml_type_counts": info.ggml_type_counts,
            "unsupported_types": info.unsupported_types,
            "metadata": info.metadata,
        }
        if args.diff_experts:
            out["expert_diff"] = compare_routed_experts(args.diff_experts, args.gguf)
        print(json.dumps(out, indent=2))
        return 0 if not info.unsupported_types else 2

    if args.cmd == "pack-exl3":
        if args.repack_from:
            res = repack_raw_bmgexl3_to_wpack(args.repack_from, args.out)
        elif args.exl3_dir:
            res = pack_exl3_safetensors_to_wpack(args.exl3_dir, args.out, wpack=not args.raw)
        else:
            print("ERROR: provide --exl3-dir or --repack-from", file=sys.stderr)
            return 2
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "bake":
        m = bake_model(
            args.src_gguf,
            args.out_dir,
            tier=args.tier,
            exl3_dir=args.exl3_dir,
            repack_from=args.repack_from,
            copy_drafters_from=args.copy_drafters,
            verify_unchanged_experts_vs=args.verify_unchanged_experts_vs,
            battlemage_exe=args.battlemage_exe,
        )
        print(json.dumps({"ok": True, "resident_fingerprint": m["resident_fingerprint"], "files": len(m["files"])}, indent=2))
        return 0

    if args.cmd == "verify":
        r = verify_model_dir(args.model_dir, skip_large=args.skip_large, skip_gpu=args.skip_gpu, dll_path=args.dll)
        print(json.dumps(r, indent=2))
        return 0 if r.get("ok") else 1

    if args.cmd == "compare":
        r = compare_models(args.og_gguf, args.new_gguf, args.out, battlemage_exe=args.battlemage_exe, hash_shards=args.hash_shards)
        print(json.dumps({"all_gates_pass": r["all_gates_pass"], "gates": r["gates"], "out": args.out}, indent=2))
        return 0 if r["all_gates_pass"] else 1

    if args.cmd == "archive":
        r = archive_model_dir(args.src_dir, args.archive_root, args.name)
        print(json.dumps({"ok": True, "archive_path": r["archive_path"], "file_count": r["file_count"], "verified_bytes": r["verified_bytes"]}, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
