import json
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bowandarrow.archiver import archive_model_dir
from bowandarrow.baker import build_manifest
from bowandarrow.exl3_pack import MAGIC_RAW, MAGIC_WPACK, make_header, parse_header, repack_tile_u32
from bowandarrow.gguf_inspect import parse_gguf
from bowandarrow.verify import verify_manifest_hashes


class TestBowandArrow(unittest.TestCase):
    def test_wpack_header_roundtrip(self):
        h = make_header(MAGIC_WPACK, 40, 256, 2048, 512, 2)
        self.assertEqual(len(h), 64)
        p = parse_header(h)
        self.assertEqual(p["magic"], "BMGEWP01")
        self.assertEqual(p["n_layers"], 40)
        self.assertEqual(p["n_experts"], 256)
        self.assertEqual(p["slot_bytes"], 801792)
        self.assertEqual(64 + 40 * 256 * p["slot_bytes"], 8210350144)

    def test_wpack_matches_real_og_tile_bit_exact(self):
        from bowandarrow.baker import battlemage_root

        bm_models = battlemage_root() / "models"
        for sub in ("qwen4", "archive/qwen4-og"):
            raw_p = str(bm_models / sub / "qwen4-experts.bmgexl3")
            wpack_p = str(bm_models / sub / "qwen4-experts-wpack.bmgexl3")
            if os.path.isfile(raw_p) and os.path.isfile(wpack_p):
                break
        else:
            self.skipTest("OG EXL3 files not present")
        tr_bytes = 262144
        sv_bytes = (2048 + 512) * 2
        proj_bytes = tr_bytes + sv_bytes
        with open(raw_p, "rb") as fr, open(wpack_p, "rb") as fw:
            hr = parse_header(fr.read(64))
            hw = parse_header(fw.read(64))
            self.assertEqual(hr["magic"], "BMGEEXL3")
            self.assertEqual(hw["magic"], "BMGEWP01")
            # Spot check expert 0 gate_proj, up_proj, down_proj
            for idx, (k_dim, n_dim) in enumerate(((2048, 512), (2048, 512), (512, 2048))):
                fr.seek(64 + idx * proj_bytes)
                fw.seek(64 + idx * proj_bytes)
                raw_tr = fr.read(tr_bytes)
                raw_sv = fr.read(sv_bytes)
                got_tr = fw.read(tr_bytes)
                got_sv = fw.read(sv_bytes)
                packed_tr = repack_tile_u32(raw_tr, k_dim, n_dim)
                self.assertEqual(packed_tr, got_tr, f"W_pack mismatch on expert 0 proj {idx}")
                self.assertEqual(raw_sv, got_sv, f"suh/svh mismatch on expert 0 proj {idx}")

    def test_synthetic_gguf_parse(self):
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "mini.gguf")
            with open(gp, "wb") as f:
                f.write(b"GGUF")
                f.write(struct.pack("<IQQ", 3, 2, 1))
                # KV: general.architecture = "qwen4exp"
                k = b"general.architecture"
                v = b"qwen4exp"
                f.write(struct.pack("<Q", len(k)) + k)
                f.write(struct.pack("<IQ", 8, len(v)) + v)
                # Tensor 1: blk.0.attn_q.weight
                t1 = b"blk.0.attn_q.weight"
                f.write(struct.pack("<Q", len(t1)) + t1 + struct.pack("<IQQIQ", 2, 32, 32, 0, 0))
                # Tensor 2: blk.40.ffn_gate_inp.weight
                t2 = b"blk.40.ffn_gate_inp.weight"
                f.write(struct.pack("<Q", len(t2)) + t2 + struct.pack("<IQQIQ", 2, 32, 32, 8, 4096))
            info = parse_gguf(gp)
            self.assertEqual(info.architecture, "qwen4exp")
            self.assertEqual(info.n_tensors, 2)
            self.assertEqual(info.mtp_tensor_count, 1)
            self.assertEqual(info.unsupported_types, [])

    def test_manifest_and_archive_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "model_src")
            arch_root = os.path.join(td, "archive")
            os.makedirs(src)
            with open(os.path.join(src, "weights.bin"), "wb") as f:
                f.write(b"hello battlemage" * 100)
            m = build_manifest(src, extra={"tier": "test"})
            self.assertIn("weights.bin", m["files"])
            chk = verify_manifest_hashes(src)
            self.assertTrue(chk["ok"])
            # Tamper test
            with open(os.path.join(src, "weights.bin"), "ab") as f:
                f.write(b"!")
            chk2 = verify_manifest_hashes(src)
            self.assertFalse(chk2["ok"])
            # Archive intact (zero deletion)
            ar = archive_model_dir(src, arch_root, "model_og")
            self.assertFalse(os.path.exists(src))
            self.assertTrue(os.path.isfile(os.path.join(arch_root, "model_og", "weights.bin")))
            self.assertEqual(ar["verified_bytes"], ar["total_bytes"])


if __name__ == "__main__":
    unittest.main()
