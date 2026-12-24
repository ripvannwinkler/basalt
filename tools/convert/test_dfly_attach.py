"""--dfly --into: a synthetic safetensors drafter joins a synthetic hy4flash pack; the record, the offsets, roll-back."""
import json
import random
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert  # noqa: E402
import dfly_attach  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

CONFIG = {"text_config": {"dfly_num_hidden_layers": 2, "dfly_mask_token_id": 7, "dfly_target_kv_layers": [3, 5],
                          "dfly_target_index_layer": [3, 5], "dfly_target_index_topk": 2048,
                          "dfly_context_local_window": None, "dfly_mtp_fusion": "slot0",
                          "dfly_enable_hidden_correction": True}}

DFLY21 = {"text_config": {"dfly_num_hidden_layers": 2, "dfly_mask_token_id": 7, "dfly_target_kv_layers": [3, 5],
                         "dfly_target_index_layer": [3, 5], "dfly_target_index_topk": 2048,
                         "dfly_context_local_window": None, "dfly_mtp_fusion": "fuse012",
                         "dfly_enable_hidden_correction": False, "dfly_enable_logit_correction": True,
                         "dfly_logit_correction_rank": 64, "dfly_logit_correction_intermediate_size": 96,
                         "dfly_logit_correction_num_slots": 7, "dfly_sample_from_anchor": True, "dfly_block_size": 8,
                         "dfly_enable_confidence_head": True, "dfly_confidence_head_with_lc": True,
                         "hidden_size": 128, "vocab_size": 300}}


def bf16(n, seed):
    r = random.Random(seed)
    return b"".join(struct.pack("<f", r.gauss(0, 1))[2:] for _ in range(n))


def write_safetensors(path, names, extra=(), dtype="BF16"):
    head, data = {}, b""
    for i, n in enumerate(list(names) + list(extra)):
        raw = bf16(6, i)
        head[n] = {"dtype": dtype, "shape": [2, 3], "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    h = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + data)


class DflyAttachTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.pack = self.t / "p.basalt"
        w = ModelWriter(str(self.pack))
        w.add_bytes("dense", b"d" * 100)
        w.add_bytes("meta", json.dumps({"arch": "hy4flash", "hf_config": CONFIG, "sources": []}).encode())
        w.close()
        self.names = [dfly_attach.PREFIX + n for n in sorted(dfly_attach.wanted(2))]
        self.st = self.t / "dfly.safetensors"

    def args(self, **kw):
        d = dict(into=str(self.pack), dfly=str(self.st), undo_dir=str(self.t / "undo"), roll_back=False)
        d.update(kw)
        return type("A", (), d)()

    def test_the_file_is_stored_whole_and_each_tensor_is_found_by_its_offset(self):
        write_safetensors(self.st, self.names, extra=["model.layers.0.other"])
        before = ModelFile(str(self.pack))
        dense = before.read("dense")
        dfly_attach.add_dfly(self.args(), convert.source_record)
        m = ModelFile(str(self.pack))
        self.assertTrue(m.verify("dfly"))
        self.assertEqual(m.read("dense"), dense)
        self.assertEqual(m.read("dfly"), self.st.read_bytes())
        meta = json.loads(m.read("meta"))
        rec = meta["dfly2"]
        self.assertEqual((rec["layers"], rec["mask_token_id"], rec["target_kv_layers"]), (2, 7, [3, 5]))
        self.assertEqual(len(rec["tensors"]), len(self.names))
        self.assertNotIn("other", " ".join(rec["tensors"]))
        sec = m.read("dfly")
        for name, t in rec["tensors"].items():
            self.assertEqual(sec[t["offset"]:t["offset"] + t["bytes"]], bf16(6, self.names.index(dfly_attach.PREFIX + name)))
        convert.add_dspark(type("A", (), dict(into=str(self.pack), dspark=None, undo_dir=str(self.t / "undo"), roll_back=True))())
        self.assertEqual(sorted(ModelFile(str(self.pack)).names()), sorted(before.names()))

    def test_the_released_config_keeps_the_dfly_keys_at_its_top_level(self):
        write_safetensors(self.st, self.names)
        rec = dfly_attach.dfly_record(self.st, {"text_config": {}, **CONFIG["text_config"]})
        self.assertEqual((rec["layers"], rec["mask_token_id"], rec["target_index_layers"]), (2, 7, [3, 5]))

    def test_a_missing_tensor_a_wrong_dtype_and_a_second_drafter_are_refused(self):
        write_safetensors(self.st, self.names[:-1])
        with self.assertRaises(SystemExit):
            dfly_attach.add_dfly(self.args())
        write_safetensors(self.st, self.names, dtype="F32")
        with self.assertRaises(SystemExit):
            dfly_attach.add_dfly(self.args())
        self.assertFalse((self.t / "undo").exists())
        write_safetensors(self.st, self.names)
        dfly_attach.add_dfly(self.args())
        with self.assertRaises(SystemExit):
            dfly_attach.add_dfly(self.args(undo_dir=str(self.t / "undo2")))

    def test_a_dfly21_drafter_records_block_fusion_logit_correction_and_confidence(self):
        names21 = sorted(dfly_attach.wanted(2, fusion="fuse012", hidden_correction=False, logit_correction=True))
        self.assertIn("mtp_fusion.gate1", names21)
        self.assertIn("logit_correction.slot_scale", names21)
        self.assertNotIn("hidden_correction.gate_proj.weight", names21)
        st21 = self.t / "dfly21.safetensors"
        write_safetensors(st21, [dfly_attach.PREFIX + n for n in names21])
        rec = dfly_attach.dfly_record(st21, DFLY21)
        self.assertEqual((rec["block_size"], rec["mtp_fusion"], rec["sample_from_anchor"]), (8, "fuse012", True))
        self.assertEqual((rec["enable_hidden_correction"], rec["enable_logit_correction"]), (False, True))
        self.assertEqual((rec["logit_correction_rank"], rec["logit_correction_intermediate_size"],
                          rec["logit_correction_num_slots"]), (64, 96, 7))
        self.assertEqual((rec["enable_confidence_head"], rec["confidence_head_with_lc"]), (True, True))
        self.assertEqual(len(rec["tensors"]), len(names21))
        self.assertNotIn("hidden_correction.gate_proj.weight", rec["tensors"])
        self.assertIn("logit_correction.out_proj.weight", rec["tensors"])
        # a DFly2 config keeps the DFly2 defaults
        write_safetensors(self.st, self.names)
        old = dfly_attach.dfly_record(self.st, CONFIG)
        self.assertEqual((old["block_size"], old["mtp_fusion"], old["sample_from_anchor"], old["enable_hidden_correction"],
                          old["enable_logit_correction"], old["confidence_head_with_lc"]),
                         (6, "slot0", False, True, False, False))
        # confidence_head_with_lc is inferred from the head's width when the config omits it
        no_key = {"text_config": {k: v for k, v in DFLY21["text_config"].items() if k != "dfly_confidence_head_with_lc"}}
        head, data = {}, b""
        for i, n in enumerate(sorted(dfly_attach.wanted(2, fusion="fuse012", hidden_correction=False, logit_correction=True))):
            conf = n == "confidence_head.proj.weight"
            raw = b"\0" * (192 * 2) if conf else bf16(6, i)
            shape = [1, 192] if conf else [2, 3]
            full = dfly_attach.PREFIX + n
            head[full] = {"dtype": "BF16", "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
            data += raw
        h = json.dumps(head).encode()
        st = self.t / "dfly21infer.safetensors"
        st.write_bytes(struct.pack("<Q", len(h)) + h + data)
        self.assertTrue(dfly_attach.dfly_record(st, no_key)["confidence_head_with_lc"])
        # contradictory or out-of-range settings are refused
        both = {"text_config": {**DFLY21["text_config"], "dfly_enable_hidden_correction": True}}
        with self.assertRaises(SystemExit):
            dfly_attach.dfly_record(st21, both)
        bad_block = {"text_config": {**DFLY21["text_config"], "dfly_block_size": 9}}
        with self.assertRaises(SystemExit):
            dfly_attach.dfly_record(st21, bad_block)
        lc_without = {"text_config": {**DFLY21["text_config"], "dfly_enable_logit_correction": False}}
        with self.assertRaises(SystemExit):
            dfly_attach.dfly_record(st21, lc_without)

    def test_truncated_safetensors_and_size_mismatch_are_refused(self):
        write_safetensors(self.st, self.names)
        full = self.st.read_bytes()
        # Truncated tensor payload (1 byte missing)
        self.st.write_bytes(full[:-1])
        with self.assertRaises(SystemExit):
            dfly_attach.add_dfly(self.args())
        # Truncated inside header
        self.st.write_bytes(full[:20])
        with self.assertRaises(SystemExit):
            dfly_attach.add_dfly(self.args())
        # Mismatched shape vs data_offsets byte count
        head, data = {}, b""
        for i, n in enumerate(self.names):
            raw = bf16(6, i)
            shape = [2, 4] if i == 0 else [2, 3]
            head[n] = {"dtype": "BF16", "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
            data += raw
        h = json.dumps(head).encode()
        self.st.write_bytes(struct.pack("<Q", len(h)) + h + data)
        with self.assertRaises(SystemExit):
            dfly_attach.add_dfly(self.args())
        self.assertFalse((self.t / "undo").exists())


if __name__ == "__main__":
    unittest.main()
