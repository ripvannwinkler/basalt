"""Synthetic round-trip tests for tools/convert/nemosand_pack.py."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "convert"))

import model_file  # noqa: E402
import nemosand_pack  # noqa: E402


def _write_gguf_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf += struct.pack("<Q", len(b)) + b


def _make_synthetic_q6k_gguf(path: Path, rows: int, payload: bytes) -> None:
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 1, 1)
    _write_gguf_str(buf, "general.alignment")
    buf += struct.pack("<II", 4, 32)
    _write_gguf_str(buf, "blk.1.engram_embd.weight")
    buf += struct.pack("<IQQ", 2, 256, rows)
    buf += struct.pack("<IQ", 14, 0)  # Q6_K = 14
    pad = ((len(buf) + 31) // 32) * 32 - len(buf)
    buf += b"\0" * pad
    buf += payload
    path.write_bytes(buf)


class TestNemoSandPack(unittest.TestCase):
    def test_build_and_verify_synthetic_q6k_pack(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            n_embd = 16
            n_streams = 3
            row_values = 256
            n_cols = 24
            row_dim = n_cols * row_values
            kv_rows = n_embd * (n_streams + 1)

            # Synthetic base mistral5 pack
            base_path = d / "base.basalt"
            bw = model_file.ModelWriter(str(base_path))
            bw.add_bytes("tokenizer/vocab.json", b'{"a":0}')
            bw.add_bytes("tokenizer/merges.txt", b"")
            bw.add_bytes("tokenizer/token_type.json", b"[1]")
            bw.add_bytes("tokenizer/tokenizer.json", b"{}")
            bw.add_bytes("experts", b"\x11" * 64)
            bw.add_bytes("experts.layout", b"# layout\n")
            bw.add_bytes("gguf", b"\x22" * 64)
            base_meta = {
                "format": "basalt",
                "version": 2,
                "name": "Synthetic-Mistral5",
                "arch": "mistral5",
                "gguf_kv": {
                    "general.architecture": "mistral5",
                    "general.name": "Synthetic-Mistral5",
                    "mistral5.embedding_length": n_embd,
                    "mistral5.residual.stream_count": n_streams,
                },
            }
            bw.add_bytes("meta", json.dumps(base_meta).encode())
            bw.close()
            base_before = base_path.read_bytes()

            # Synthetic donor deepseek41 pack
            donor_path = d / "donor.basalt"
            primes = [3] * 24 + [5] * 24
            offsets = [i * 3 for i in range(24)] + [72 + i * 5 for i in range(24)]
            slot0_rows = 72
            tmap = list(range(64))
            dw = model_file.ModelWriter(str(donor_path))
            dw.add_bytes("tokenizer/vocab.json", b'{"x":0}')
            dw.add_bytes("tokenizer/merges.txt", b"a b\n")
            dw.add_bytes("tokenizer/token_type.json", b"[1]")
            dw.add_bytes("tokenizer/tokenizer.json", b"{}")
            dw.add_bytes("engram", b"\x33" * (slot0_rows * 144))
            donor_meta = {
                "format": "basalt",
                "version": 2,
                "name": "Synthetic-DS41",
                "arch": "deepseek41",
                "engram": {
                    "section": "engram",
                    "type": "IQ4_NL",
                    "type_id": 20,
                    "rows": slot0_rows + 120,
                    "row_values": row_values,
                    "row_bytes": 144,
                    "ple.ngram_size": 4,
                    "ple.heads_per_ngram": 8,
                    "ple.layer_multipliers": [11, 22, 33, 44, 55, 66, 77, 88],
                    "ple.head_offsets": offsets,
                    "ple.head_vocab_sizes": primes,
                    "engram.pad_token_id": 2,
                },
                "gguf_kv": {
                    "deepseek41.engram.token_map": tmap,
                },
            }
            dw.add_bytes("meta", json.dumps(donor_meta).encode())
            dw.close()

            # Synthetic Q6_K GGUF shard for Slot 0
            q6k_payload = bytes((i * 7) & 0xFF for i in range(slot0_rows * 210))
            gguf_path = d / "shard4.gguf"
            _make_synthetic_q6k_gguf(gguf_path, slot0_rows, q6k_payload)

            # Synthetic adapter binaries
            ad = d / "adapter"
            ad.mkdir()
            kv_f16 = (np.linspace(-0.25, 0.25, kv_rows * row_dim, dtype=np.float32)).astype("<f2")
            kv_f16.tofile(ad / "adapter_m4mx_slot0_kv_f16.bin")
            gate_f32 = np.linspace(-1.0, 1.0, n_streams * n_embd, dtype="<f4")
            gate_f32.tofile(ad / "adapter_m4mx_slot0_gate_f32.bin")

            out_path = d / "merged.basalt"
            nemosand_pack.build_nemosand_pack(
                base_pack=base_path,
                donor_pack=donor_path,
                adapter_dir=ad,
                out_pack=out_path,
                engram_gguf=gguf_path,
                verify=True,
            )

            # Base pack untouched
            self.assertEqual(base_path.read_bytes(), base_before)

            # Merged pack structure & contents
            mf = model_file.ModelFile(str(out_path))
            meta = json.loads(mf.read("meta"))
            self.assertEqual(meta["arch"], "mistral5")
            eg = meta["engram_graft"]
            self.assertEqual(eg["type"], "Q6_K")
            self.assertEqual(eg["type_id"], 14)
            self.assertEqual(eg["rows"], slot0_rows)
            self.assertEqual(eg["row_bytes"], 210)
            self.assertEqual(eg["insert_block"], 2)
            self.assertEqual(mf.read("engram"), q6k_payload)
            self.assertEqual(mf.read("engram/donor_tokenizer/vocab.json"), b'{"x":0}')
            self.assertEqual(np.frombuffer(mf.read("engram/token_map"), dtype="<i8").tolist(), tmap)
            self.assertEqual(len(mf.read("engram/kv")), kv_rows * row_dim * 2)
            self.assertEqual(len(mf.read("engram/gate")), n_streams * n_embd * 4)


if __name__ == "__main__":
    unittest.main()
