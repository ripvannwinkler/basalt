#!/usr/bin/env python3
"""Build a self-contained Mistral 5 + DeepSeek-V4.1 Engram (NemoSand) .basalt pack.

Copies every section of an existing `mistral5` .basalt pack untouched and adds:
  - `engram`                    Slot-0 Engram table (Q6_K from a GGUF shard or IQ4_NL/Q6_K/etc. from a DeepSeek .basalt pack)
  - `engram/kv`                 BF16 [12288, 6144] folded KV adapter projection (converted from FP16 RNE)
  - `engram/gate`               F32  [3, 3072]     sentinel gate weights
  - `engram/token_map`          I64  [129280]      canonical donor Engram token map
  - `engram/donor_tokenizer/*`  donor tokenizer tables copied from the DeepSeek .basalt pack
  - `meta["engram_graft"]`      hash constants, geometry, section refs, and default gating parameters

Source files are only read; none are modified.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import model_file  # noqa: E402

GGML_TYPES: dict[int, tuple[str, int, int]] = {
    8: ("Q8_0", 32, 34),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    20: ("IQ4_NL", 32, 18),
    39: ("MXFP4", 32, 17),
    43: ("MXFP8", 32, 33),
}

DONOR_TOK_SECTIONS = (
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/token_type.json",
    "tokenizer/tokenizer.json",
)


def _gguf_read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def _gguf_skip_val(f, t: int):
    if t in (0, 1, 7):
        return f.read(1)
    if t in (2, 3):
        return f.read(2)
    if t in (4, 5, 6):
        return f.read(4)
    if t in (10, 11, 12):
        return f.read(8)
    if t == 8:
        return _gguf_read_str(f)
    if t == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        for _ in range(cnt):
            _gguf_skip_val(f, et)
        return None
    raise ValueError(f"unsupported GGUF metadata type {t}")


def inspect_gguf_engram(path: Path, tensor_name: str = "blk.1.engram_embd.weight") -> dict:
    """Locate `tensor_name` inside a standalone GGUF shard and return its offset, shape, type, and byte length."""
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        align = 32
        for _ in range(n_kv):
            k = _gguf_read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            v = _gguf_skip_val(f, t)
            if k == "general.alignment" and v is not None:
                align = struct.unpack("<I", v)[0]
        found = None
        for _ in range(n_tensors):
            name = _gguf_read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            if name == tensor_name:
                found = (dims, ttype, off)
        data_base = ((f.tell() + align - 1) // align) * align
    if found is None:
        raise ValueError(f"{path}: tensor {tensor_name!r} not found")
    dims, ttype, rel_off = found
    if len(dims) != 2 or dims[0] != 256:
        raise ValueError(f"{path}: unexpected shape {dims} for {tensor_name}")
    if ttype not in GGML_TYPES:
        raise ValueError(f"{path}: unsupported Engram ggml type_id {ttype}")
    type_name, blk_vals, blk_bytes = GGML_TYPES[ttype]
    row_values = int(dims[0])
    rows = int(dims[1])
    row_bytes = (row_values // blk_vals) * blk_bytes
    total_bytes = rows * row_bytes
    abs_offset = data_base + int(rel_off)
    fsize = path.stat().st_size
    if abs_offset + total_bytes > fsize:
        raise ValueError(f"{path}: tensor extends past EOF ({abs_offset + total_bytes} > {fsize})")
    return {
        "src_path": str(path),
        "offset": abs_offset,
        "bytes": total_bytes,
        "rows": rows,
        "row_values": row_values,
        "row_bytes": row_bytes,
        "type_id": ttype,
        "type": type_name,
    }


def fp16_to_bf16_bytes(fp16_path: Path, expected_rows: int = 12288, expected_cols: int = 6144) -> bytes:
    """Convert raw little-endian FP16 [rows, cols] matrix to BF16 using IEEE-754 round-to-nearest-even."""
    expected_bytes = expected_rows * expected_cols * 2
    raw_size = fp16_path.stat().st_size
    if raw_size != expected_bytes:
        raise ValueError(f"{fp16_path}: expected {expected_bytes} bytes, got {raw_size}")
    w_f32 = np.fromfile(fp16_path, dtype="<f2").astype(np.float32)
    if not np.all(np.isfinite(w_f32)):
        raise ValueError(f"{fp16_path}: contains non-finite values")
    u32 = w_f32.view(np.uint32)
    u32 = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = (u32 >> np.uint32(16)).astype("<u2")
    return bf16.tobytes()


def build_nemosand_pack(
    *,
    base_pack: Path,
    donor_pack: Path,
    adapter_dir: Path,
    out_pack: Path,
    engram_gguf: Path | None = None,
    engram_tensor: str = "blk.1.engram_embd.weight",
    name: str | None = None,
    alpha: float = 0.80,
    tau: float = 0.05,
    stream_mask: tuple[float, float, float] = (0.0, 0.0, 1.0),
    window_tokens: int = 8,
    insert_block: int = 2,
    verify: bool = False,
) -> Path:
    base_mf = model_file.ModelFile(str(base_pack))
    base_meta = json.loads(base_mf.read("meta"))
    if base_meta.get("arch") != "mistral5":
        raise ValueError(f"{base_pack}: expected arch 'mistral5', got {base_meta.get('arch')!r}")
    if "engram_graft" in base_meta or "engram" in base_mf.sections:
        raise ValueError(f"{base_pack}: already has an Engram graft")

    donor_mf = model_file.ModelFile(str(donor_pack))
    donor_meta = json.loads(donor_mf.read("meta"))
    if donor_meta.get("arch") != "deepseek41":
        raise ValueError(f"{donor_pack}: expected donor arch 'deepseek41', got {donor_meta.get('arch')!r}")
    donor_en = donor_meta["engram"]
    donor_kv = donor_meta["gguf_kv"]

    # Slot-0 hash parameters: first 4 multipliers, first 24 heads
    n_gram = int(donor_en["ple.ngram_size"])
    heads_per = int(donor_en["ple.heads_per_ngram"])
    n_cols = (n_gram - 1) * heads_per
    if n_gram != 4 or heads_per != 8 or n_cols != 24:
        raise ValueError(f"unsupported Engram n_gram={n_gram}, heads_per={heads_per}")
    mult0 = [int(x) for x in donor_en["ple.layer_multipliers"][:n_gram]]
    offsets0 = [int(x) for x in donor_en["ple.head_offsets"][:n_cols]]
    primes0 = [int(x) for x in donor_en["ple.head_vocab_sizes"][:n_cols]]
    slot0_rows = offsets0[-1] + primes0[-1]
    pad_token_id = int(donor_en["engram.pad_token_id"])

    # Token map from donor pack, cross-checked against adapter bundle if present
    tmap_arr = np.asarray(donor_kv["deepseek41.engram.token_map"], dtype="<i8")
    tmap_bin = adapter_dir / "ds41_token_map.bin"
    if tmap_bin.is_file():
        ref_tmap = np.fromfile(tmap_bin, dtype="<i8")
        if not np.array_equal(tmap_arr, ref_tmap):
            raise ValueError(f"token_map mismatch between {donor_pack} and {tmap_bin}")

    meta_json = adapter_dir / "ds41_engram_meta.json"
    if meta_json.is_file():
        ref_meta = json.loads(meta_json.read_text(encoding="utf-8"))
        if [int(x) for x in ref_meta["layer_multipliers"][:n_gram]] != mult0:
            raise ValueError("layer_multipliers mismatch vs adapter ds41_engram_meta.json")
        if ref_meta["head_offsets"][:n_cols] != offsets0 or ref_meta["head_vocab_sizes"][:n_cols] != primes0:
            raise ValueError("head_offsets/head_vocab_sizes mismatch vs adapter ds41_engram_meta.json")

    # Resolve Engram table source (standalone Q6_K GGUF shard or donor .basalt pack)
    if engram_gguf is not None:
        eng_src = inspect_gguf_engram(engram_gguf, tensor_name=engram_tensor)
        if eng_src["rows"] != slot0_rows:
            raise ValueError(f"{engram_gguf}: expected {slot0_rows} Slot-0 rows, got {eng_src['rows']}")
    else:
        eng_file, eng_off, eng_sz = donor_mf.at(donor_en["section"])
        row_bytes = int(donor_en["row_bytes"])
        need_bytes = slot0_rows * row_bytes
        if need_bytes > eng_sz:
            raise ValueError(f"{donor_pack}: engram section too small ({eng_sz} < {need_bytes})")
        eng_src = {
            "src_path": eng_file,
            "offset": eng_off,
            "bytes": need_bytes,
            "rows": slot0_rows,
            "row_values": int(donor_en["row_values"]),
            "row_bytes": row_bytes,
            "type_id": int(donor_en["type_id"]),
            "type": str(donor_en["type"]),
        }

    # Load and validate NemoSand Slot-0 adapter weights
    kv_path = adapter_dir / "adapter_m4mx_slot0_kv_f16.bin"
    gate_path = adapter_dir / "adapter_m4mx_slot0_gate_f32.bin"
    n_embd = int(base_meta["gguf_kv"]["mistral5.embedding_length"])
    n_streams = int(base_meta["gguf_kv"]["mistral5.residual.stream_count"])
    row_dim = n_cols * eng_src["row_values"]
    kv_rows = n_embd * (n_streams + 1)
    kv_bf16 = fp16_to_bf16_bytes(kv_path, expected_rows=kv_rows, expected_cols=row_dim)
    gate_f32 = np.fromfile(gate_path, dtype="<f4")
    if gate_f32.size != n_streams * n_embd or not np.all(np.isfinite(gate_f32)):
        raise ValueError(f"{gate_path}: expected {n_streams * n_embd} finite float32 values")
    gate_bytes = gate_f32.tobytes()

    # Build new metadata
    new_meta = copy.deepcopy(base_meta)
    pack_name = name or f"{base_meta.get('name', 'Mistral-5-Nano')} + NemoSand ({eng_src['type']})"
    new_meta["name"] = pack_name
    new_meta["gguf_kv"]["general.name"] = pack_name
    new_meta["engram_graft"] = {
        "version": 1,
        "donor": donor_meta.get("name", "DeepSeek-V4.1-Flash-1214"),
        "adapter": adapter_dir.name,
        "section": "engram",
        "type": eng_src["type"],
        "type_id": eng_src["type_id"],
        "rows": eng_src["rows"],
        "row_values": eng_src["row_values"],
        "row_bytes": eng_src["row_bytes"],
        "bytes": eng_src["bytes"],
        "insert_block": int(insert_block),
        "n_gram": n_gram,
        "heads_per_ngram": heads_per,
        "layer_multipliers": mult0,
        "head_offsets": offsets0,
        "head_vocab_sizes": primes0,
        "pad_token_id": pad_token_id,
        "token_map_section": "engram/token_map",
        "token_map_count": int(tmap_arr.size),
        "donor_tokenizer_prefix": "engram/donor_tokenizer/",
        "donor_pretokenizer": "joyai-llm",
        "kv_section": "engram/kv",
        "kv_type_id": 30,
        "kv_shape": [row_dim, kv_rows],
        "gate_section": "engram/gate",
        "gate_type_id": 0,
        "gate_shape": [n_embd, n_streams],
        "alpha": float(alpha),
        "tau": float(tau),
        "stream_mask": [float(x) for x in stream_mask],
        "window_tokens": int(window_tokens),
        "control_token_cutoff": 1000,
    }

    tmp_out = out_pack.with_suffix(out_pack.suffix + ".tmp")
    out_pack.parent.mkdir(parents=True, exist_ok=True)
    if tmp_out.exists():
        tmp_out.unlink()

    print(f"Writing {out_pack} ...", flush=True)
    w = model_file.ModelWriter(str(tmp_out))
    try:
        # 1. Copy every base mistral5 section except meta (meta goes last)
        for sec_name in base_mf.names():
            if sec_name == "meta":
                continue
            src_f, src_off, src_sz = base_mf.at(sec_name)
            print(f"  copy base {sec_name:28s} {src_sz / (1 << 30):7.3f} GiB", flush=True)
            w.add_file(sec_name, src_f, offset=src_off, size=src_sz)

        # 2. Copy donor tokenizer sections under engram/donor_tokenizer/
        for sec_name in DONOR_TOK_SECTIONS:
            if sec_name not in donor_mf.sections:
                raise ValueError(f"{donor_pack}: missing section {sec_name}")
            dst_name = "engram/donor_" + sec_name
            data = donor_mf.read(sec_name)
            print(f"  add  {dst_name:33s} {len(data) / (1 << 20):7.3f} MiB", flush=True)
            w.add_bytes(dst_name, data)

        # 3. Add token_map and adapter weights
        print(f"  add  {'engram/token_map':33s} {tmap_arr.nbytes / (1 << 20):7.3f} MiB", flush=True)
        w.add_bytes("engram/token_map", tmap_arr.tobytes())
        print(f"  add  {'engram/kv (BF16)':33s} {len(kv_bf16) / (1 << 20):7.3f} MiB", flush=True)
        w.add_bytes("engram/kv", kv_bf16)
        print(f"  add  {'engram/gate (F32)':33s} {len(gate_bytes) / (1 << 10):7.3f} KiB", flush=True)
        w.add_bytes("engram/gate", gate_bytes)

        # 4. Stream-copy Slot-0 Engram table (2 MiB aligned)
        print(
            f"  copy {'engram (' + eng_src['type'] + ')':33s} {eng_src['bytes'] / (1 << 30):7.3f} GiB"
            f" from {os.path.basename(eng_src['src_path'])}",
            flush=True,
        )
        w.add_file("engram", eng_src["src_path"], offset=eng_src["offset"], size=eng_src["bytes"])

        # 5. Write meta
        meta_bytes = json.dumps(new_meta, separators=(",", ":")).encode("utf-8")
        print(f"  add  {'meta':33s} {len(meta_bytes) / (1 << 20):7.3f} MiB", flush=True)
        w.add_bytes("meta", meta_bytes)
        w.close()
    except BaseException:
        try:
            w.f.close()
        except Exception:
            pass
        if tmp_out.exists():
            tmp_out.unlink()
        raise

    tmp_out.replace(out_pack)
    print(f"Wrote {out_pack} ({out_pack.stat().st_size / (1 << 30):.3f} GiB)", flush=True)

    if verify:
        print("Verifying every section SHA-256...", flush=True)
        out_mf = model_file.ModelFile(str(out_pack))
        for sec_name in out_mf.names():
            if not out_mf.verify(sec_name):
                raise RuntimeError(f"{out_pack}: SHA-256 verification failed for section {sec_name}")
        print("All section SHA-256 checksums verified OK.", flush=True)

    return out_pack


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build a merged Mistral-5 + DeepSeek-V4.1 Engram (NemoSand) .basalt pack.")
    ap.add_argument("--base", type=Path, required=True, help="Input mistral5 .basalt pack (read-only)")
    ap.add_argument("--donor", type=Path, required=True, help="Input deepseek41 .basalt pack for donor tokenizer/meta (and optional Engram)")
    ap.add_argument("--engram-gguf", type=Path, default=None, help="Optional standalone GGUF shard holding Slot-0 Engram (e.g. Q6_K shard 4)")
    ap.add_argument("--engram-tensor", default="blk.1.engram_embd.weight", help="Tensor name inside --engram-gguf")
    ap.add_argument("--adapter-dir", type=Path, required=True, help="Directory with NemoSand adapter_m4mx_slot0_{kv_f16,gate_f32}.bin")
    ap.add_argument("--out", type=Path, required=True, help="Output merged .basalt pack path")
    ap.add_argument("--name", default=None, help="Override display name in pack metadata")
    ap.add_argument("--alpha", type=float, default=0.80, help="Default injection scale alpha (default: 0.80)")
    ap.add_argument("--tau", type=float, default=0.05, help="Default post-sigmoid sparse threshold tau (default: 0.05)")
    ap.add_argument("--window", type=int, default=8, help="Causal UTF-8 suffix window tokens (default: 8)")
    ap.add_argument("--verify", action="store_true", help="Verify SHA-256 of every section after writing")
    args = ap.parse_args(argv)
    build_nemosand_pack(
        base_pack=args.base,
        donor_pack=args.donor,
        adapter_dir=args.adapter_dir,
        out_pack=args.out,
        engram_gguf=args.engram_gguf,
        engram_tensor=args.engram_tensor,
        name=args.name,
        alpha=args.alpha,
        tau=args.tau,
        window_tokens=args.window,
        verify=args.verify,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
