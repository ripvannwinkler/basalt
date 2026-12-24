"""Build hybrid Muse Glimmer 1.5 .basalt packs from:
  - GSQ-RCO GGUF text weights (all 13 ggml quant types + BF16 token_embd + F32 norms, copied byte-for-byte)
  - Meta's native NVFP4 DFlash 2 drafter (-NVFP4-assistant, via checkpoint_museglimmer_drafter.py)
  - Optional Meta native MXFP8/NVFP4 vision tower (shard 5 of -NVFP4, via checkpoint_museglimmer_vision.py)
  - Tokenizer, chat template, and config metadata from the -NVFP4 directory

Emits a pack without vision (--no-vision) or with vision (default).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint as C  # noqa: E402
import checkpoint_museglimmer as M  # noqa: E402
import checkpoint_museglimmer_drafter as D  # noqa: E402
import checkpoint_museglimmer_vision as V  # noqa: E402
import gguf_reader as gr  # noqa: E402
import model_sections as S  # noqa: E402
import tokenizer  # noqa: E402
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

TYPE_ID = {v: k for k, v in gr.GGML_TYPES.items()}
TYPE_ID["NVFP4_PLANES"] = 45
TYPE_ID["MXFP8"] = V.MXFP8
COPY_CHUNK = 64 << 20


class PartialCheckpoint(M.Checkpoint):
    """Like M.Checkpoint, but loads only shard files that are present on disk (e.g., shard 5 for vision)."""

    def __init__(self, d: pathlib.Path, single: bool = False):
        self.dir = pathlib.Path(d)
        self.config = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        self.text = self.config.get("text_config", self.config)
        self.t: dict[str, tuple] = {}
        self.shards: list[pathlib.Path] = []
        if single:
            p = self.dir / "model.safetensors"
            self.shards = [p]
            self._read_shard(p)
        else:
            idx = json.loads((self.dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            names = sorted(set(idx["weight_map"].values()))
            for n in names:
                p = self.dir / n
                if p.is_file():
                    self.shards.append(p)
                    self._read_shard(p)
            if not self.shards:
                raise S.ConvertError(f"{self.dir}: no safetensors shards found")

    def _read_shard(self, p: pathlib.Path):
        import struct
        with open(p, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        for k, info in header.items():
            if k == "__metadata__":
                continue
            dt = info["dtype"]
            sh = list(info["shape"])
            off0, off1 = info["data_offsets"]
            self.t[k] = (p, base + off0, dt, sh, off1 - off0)


class TextGeometry:
    """Geometry from vision-meta/config.json without requiring NVFP4 text quantization metadata."""

    def __init__(self, ck: PartialCheckpoint):
        c = ck.config
        tc = c["text_config"]
        self.n_layers = int(tc["num_hidden_layers"])
        self.h = int(tc["hidden_size"])
        self.ff = int(tc["intermediate_size"])
        self.n_vocab = int(tc["vocab_size"])
        self.n_head = int(tc["num_attention_heads"])
        self.n_kv = int(tc["num_key_value_heads"])
        self.hd = int(tc["head_dim"])
        self.window = int(tc["sliding_window"])
        self.kinds = list(tc["layer_types"])
        self.eps = float(tc["rms_norm_eps"])
        self.post_eps = float(tc["post_norm_eps"])
        self.q_scale = float(tc["qk_scale_factor"])
        self.theta = float(tc.get("rope_theta") or tc["rope_parameters"]["rope_theta"])
        self.out_mult = float(tc["output_multiplier"])
        self.softcap = float(tc["final_logit_softcapping"])
        self.context = int(tc["max_position_embeddings"])
        self.mx8 = False   # M.model_kv / M.tower expect the Geometry field


def read_gguf_bytes(gguf_path: pathlib.Path, offset: int, nbytes: int):
    with open(gguf_path, "rb") as f:
        f.seek(offset)
        rem = nbytes
        while rem > 0:
            buf = f.read(min(COPY_CHUNK, rem))
            if not buf:
                raise S.ConvertError(f"unexpected EOF reading {gguf_path} at offset {offset}")
            yield buf
            rem -= len(buf)


def read_gguf_rope_neox(gguf_path: pathlib.Path, offset: int, nbytes: int, n_heads: int, hd: int = 128):
    """Unpermute llama.cpp NORM interleaved RoPE rows [2d, 2d+1] -> Basalt NEOX half-split [d, d+hd/2] per head.
    Each row is quantized independently along K, so reordering whole rows is completely lossless."""
    n_rows = n_heads * hd
    if nbytes % n_rows != 0:
        raise S.ConvertError(f"rope unpermute: {nbytes} bytes not divisible by {n_rows} rows")
    rb = nbytes // n_rows
    with open(gguf_path, "rb") as f:
        f.seek(offset)
        raw = np.frombuffer(f.read(nbytes), dtype=np.uint8).reshape(n_heads, hd, rb)
    half = hd // 2
    perm = [2 * d for d in range(half)] + [2 * d + 1 for d in range(half)]
    yield np.ascontiguousarray(raw[:, perm, :]).tobytes()


def check_const_f32(gguf_path: pathlib.Path, data_start: int, t: gr.TensorInfo, expected: float, tol: float = 1e-3):
    n = t.expected_bytes()
    with open(gguf_path, "rb") as f:
        f.seek(data_start + t.offset)
        arr = np.frombuffer(f.read(n), dtype="<f4")
    lo, hi = float(arr.min()), float(arr.max())
    if abs(lo - expected) > tol or abs(hi - expected) > tol:
        raise S.ConvertError(f"{t.name}: expected constant {expected} (+/-{tol}), got [{lo}, {hi}]")


class HybridPlan:
    def __init__(self, gguf: gr.GGUFFile, ck: PartialCheckpoint, g: TextGeometry, dck: PartialCheckpoint, include_vision: bool):
        self.ck, self.g = ck, g
        self.gguf = gguf
        self.items: list[tuple] = []
        self.byte_sizes: dict[str, int] = {}

        # Verify GGUF metadata matches config.json geometry.
        md = gguf.metadata
        if md.get("general.architecture") != "muse-glimmer":
            raise S.ConvertError(f"GGUF architecture is {md.get('general.architecture')!r}, expected 'muse-glimmer'")
        assert int(md["muse-glimmer.block_count"]) == g.n_layers
        assert int(md["muse-glimmer.embedding_length"]) == g.h
        assert int(md["muse-glimmer.feed_forward_length"]) == g.ff
        assert int(md["muse-glimmer.attention.head_count"]) == g.n_head
        assert int(md["muse-glimmer.attention.head_count_kv"]) == g.n_kv
        assert int(md["muse-glimmer.attention.key_length"]) == g.hd
        assert int(md["muse-glimmer.attention.sliding_window"]) == g.window

        # Text tensors from GGUF (byte-for-byte). Omit constant attn_q_norm / attn_k_norm after verifying.
        omitted = 0
        for t in gguf.tensors:
            nb = t.expected_bytes()
            if nb is None:
                raise S.ConvertError(f"GGUF tensor {t.name}: unknown/unaligned block geometry for {t.type_name} {t.shape}")
            if t.name.endswith(".attn_q_norm.weight"):
                check_const_f32(gguf.path, gguf._data_start, t, g.q_scale)
                omitted += 1
                continue
            if t.name.endswith(".attn_k_norm.weight"):
                check_const_f32(gguf.path, gguf._data_start, t, 1.0)
                omitted += 1
                continue
            shape = [int(x) for x in t.shape[:2]] if len(t.shape) > 2 else [int(x) for x in t.shape]
            if len(t.shape) > 2 and any(d != 1 for d in t.shape[2:]):
                raise S.ConvertError(f"GGUF tensor {t.name}: unexpected shape {t.shape}")
            self.byte_sizes[t.name] = nb
            is_q = t.name.endswith(".attn_q.weight")
            is_k = t.name.endswith(".attn_k.weight")
            swa_layer = False
            if (is_q or is_k) and t.name.startswith("blk."):
                li = int(t.name.split(".")[1])
                swa_layer = g.kinds[li] == "sliding_attention"
            if swa_layer:
                nh = g.n_head if is_q else g.n_kv
                reader = lambda p=gguf.path, off=gguf._data_start + t.offset, n=nb, nh=nh, hd=g.hd: read_gguf_rope_neox(p, off, n, nh, hd)
                how = "gguf_rope_neox"
            else:
                reader = lambda p=gguf.path, off=gguf._data_start + t.offset, n=nb: read_gguf_bytes(p, off, n)
                how = "gguf_as_stored"
            self.items.append((t.name, t.type_name, shape, reader, how, [t.name]))
        print(f"GGUF text: {len(self.items)} tensors kept, {omitted} constant q/k norms verified & omitted", flush=True)

        # Native NVFP4 DFlash 2 drafter.
        self.dg = None
        D.add(self, dck)

        # Optional native MXFP8/NVFP4 vision tower.
        self.has_vision = include_vision
        if include_vision:
            V.add(self, self.ck)

    def add(self, name, type_name, ne, fn, how, srcs):
        self.items.append((name, type_name, ne, fn, how, srcs))

    def fp4(self, name, bases, K, rows=None, ck=None):
        # Reuse M.Plan.fp4 directly.
        return M.Plan.fp4(self, name, bases, K, rows=rows, ck=ck)

    def type_bytes(self, name, type_name, ne):
        if name in self.byte_sizes:
            return self.byte_sizes[name]
        return M.Plan.type_bytes(type_name, ne)

    def tensor_bytes(self, item):
        name, type_name, ne, fn, how, _ = item
        n = self.type_bytes(name, type_name, ne)
        if how in ("gguf_as_stored", "gguf_rope_neox"):
            return Stream(n, fn())
        if type_name in ("NVFP4_PLANES", "MXFP8"):
            return Stream(n, fn())
        b = fn()
        if len(b) != n:
            raise S.ConvertError(f"{name}: {len(b)} bytes, expected {n}")
        return b


def build_pack(gguf_path: pathlib.Path, vision_dir: pathlib.Path, assistant_dir: pathlib.Path,
               out: pathlib.Path, include_vision: bool, force: bool):
    if out.exists() and not force:
        raise S.ConvertError(f"{out} exists (use --force to overwrite)")
    gguf = gr.GGUFFile(gguf_path)
    ck = PartialCheckpoint(vision_dir)
    g = TextGeometry(ck)
    dck = PartialCheckpoint(assistant_dir, single=True)
    plan = HybridPlan(gguf, ck, g, dck, include_vision)

    import re
    m = re.search(r'-(IQ[0-9A-Za-z_]+)\.gguf$', gguf_path.name)
    quant = m.group(1) if m else 'IQ3_XXS'
    name = f"Muse Glimmer 1.5 30B GSQ-RCO {quant}{' Vision' if include_vision else ''}"
    kv = M.model_kv(ck, g, name, plan.dg)
    if not include_vision:
        kv = {k: v for k, v in kv.items() if not k.startswith(("museglimmer.vision.", "clip."))}
    kv["general.file_type"] = int(gguf.metadata.get("general.file_type", 23))

    out.parent.mkdir(parents=True, exist_ok=True)
    partial, w = S.stage_pack(out)
    t0 = time.time()
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            n_sec = 0
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                data = p.read_bytes()
                w.add_bytes(f"tokenizer/{p.name}", data)
                n_sec += 1
            print(f"writing {out.name}: {len(plan.items)} tensors into gguf section...", flush=True)
            t1 = time.time()
            offs = w.add_parts("gguf", [plan.tensor_bytes(it) for it in plan.items], TENSOR_ALIGN)
            print(f"  gguf section: {w.entries[-1][2] / (1 << 30):.3f} GiB in {time.time() - t1:.1f}s", flush=True)
            tens = {}
            for (name_, type_name, ne, _, how, _), off in zip(plan.items, offs):
                tid = TYPE_ID.get(type_name)
                if tid is None:
                    raise S.ConvertError(f"unknown type_id for {type_name} ({name_})")
                tens[name_] = {
                    "type": type_name, "type_id": tid,
                    "shape": [int(x) for x in ne],
                    "bytes": plan.type_bytes(name_, type_name, ne),
                    "offset": off, "how": how,
                }
            meta = {
                "format": "basalt",
                "version": 2,
                "name": name,
                "arch": M.ARCH,
                "converter": {"tool": "tools/convert/museglimmer_gguf_pack.py"},
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": "Apache-2.0"},
                "hybrid_gguf": {
                    "text_gguf": gguf_path.name,
                    "text_quant": f"ISTA-DASLab GSQ-RCO {quant} (mixed 13 types, token_embd BF16 host RAM)",
                    "drafter": "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant (native NVFP4_PLANES)",
                    "vision": "meta-models/Muse-Glimmer-1.5-30B-NVFP4 shard 5 (native MXFP8/NVFP4_PLANES)" if include_vision else "omitted",
                    "norms": "F32 with 1+w baked in (centered=false); constant attn_q_norm/attn_k_norm verified and omitted",
                },
            }
            w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, force)
    print(f"DONE: {out} ({out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=pathlib.Path, required=True)
    ap.add_argument("--vision-dir", type=pathlib.Path, required=True)
    ap.add_argument("--assistant-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    build_pack(a.gguf, a.vision_dir, a.assistant_dir, a.out, not a.no_vision, a.force)


if __name__ == "__main__":
    main()
