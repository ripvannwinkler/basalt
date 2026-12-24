"""--dfly FILE --into PACK.basalt: the DFly2 or DFly2.1 drafter joins a hy4flash pack as the `dfly` section.

FILE is a safetensors file holding the drafter's tensors (`model.dfly_layers.*`, 87 BF16 tensors, 1.69 GB for Hy4-flash; 91
for Hy4.1-flash's DFly2.1): the last shard of tencent/Hy4-flash or tencent/Hy4.1-flash, or the side file extracted from the
checkpoint. It is stored whole; meta.dfly2 records where each tensor lies (offsets from the start of the section), the
drafter's settings from the pack's own meta.hf_config (config.json `dfly_*` keys, including the DFly2.1 block size, fusion,
sample_from_anchor, logit correction and confidence head) and the shapes the engine checks. Tensors of the file that are not
the drafter's are left unread. Like --dspark: no other section moves, and --roll-back restores the pack bit for bit.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

PREFIX = "model.dfly_layers."
SECTION = "dfly"


def die(msg: str):
    raise SystemExit(f"convert: {msg}")


def read_header(path: Path) -> tuple[dict, int]:
    """The safetensors header (without __metadata__) and the file offset where the tensor data starts."""
    size = path.stat().st_size
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            die(f"{path}: not a safetensors file")
        (n,) = struct.unpack("<Q", raw)
        if n > 64 << 20 or 8 + n > size:
            die(f"{path}: truncated or not a safetensors file")
        try:
            head = json.loads(f.read(n))
        except ValueError:
            die(f"{path}: not a safetensors file")
    if not isinstance(head, dict):
        die(f"{path}: not a safetensors file")
    head.pop("__metadata__", None)
    end = 0
    for k, v in head.items():
        if not isinstance(v, dict) or "data_offsets" not in v or len(v["data_offsets"]) != 2:
            die(f"{path}: {k} has a bad safetensors header entry")
        lo, hi = v["data_offsets"]
        if not isinstance(lo, int) or not isinstance(hi, int) or not 0 <= lo <= hi:
            die(f"{path}: {k} has bad data offsets {lo}..{hi}")
        end = max(end, hi)
    if 8 + n + end > size:
        die(f"{path}: truncated, its header covers {8 + n + end} bytes but the file has {size}")
    return head, 8 + n


def wanted(layers: int, *, fusion: str = "slot0", hidden_correction: bool = True, logit_correction: bool = False,
           confidence_head: bool = True) -> set[str]:
    """The drafter's tensor names, without the model.dfly_layers. prefix (the defaults are DFly2's set)."""
    names = {f"{i}.{s}" for i in range(layers) for s in (
        "input_layernorm.weight", "post_attention_layernorm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
        "mlp.down_proj.weight", "self_attn.q_a_proj.weight", "self_attn.q_a_layernorm.weight", "self_attn.q_b_proj.weight",
        "self_attn.kv_a_proj_with_mqa.weight", "self_attn.kv_a_layernorm.weight", "self_attn.kv_b_proj.weight",
        "self_attn.linear_gate.weight", "self_attn.o_proj.weight", "self_attn.post_proj_norm.weight",
        "self_attn.learnable_sink_param")}
    names |= {"final_norm.weight", "mtp_fusion.eh_proj.weight", "mtp_fusion.enorm.weight", "mtp_fusion.hnorm.weight",
              "mtp_fusion.gate"}
    if fusion == "fuse012":
        names |= {"mtp_fusion.gate1", "mtp_fusion.gate2"}
    if hidden_correction:
        names |= {"hidden_correction.gate_proj.weight", "hidden_correction.up_proj.weight",
                  "hidden_correction.down_proj.weight", "hidden_correction.hidden_norm.weight",
                  "hidden_correction.embed_norm.weight"}
    if logit_correction:
        names |= {"logit_correction.gate_proj.weight", "logit_correction.up_proj.weight",
                  "logit_correction.down_proj.weight", "logit_correction.out_proj.weight",
                  "logit_correction.hidden_norm.weight", "logit_correction.embed_norm.weight",
                  "logit_correction.slot_scale"}
    if confidence_head:
        names |= {"confidence_head.proj.weight", "confidence_head.proj.bias"}
    return names


def dfly_record(path: Path, hf_config: dict | None) -> dict:
    """meta.dfly2 for the file: what the engine loads by, from the file's header and the checkpoint's config."""
    cfg = hf_config or {}
    text = {**cfg.get("text_config", {}), **cfg}      # the released config.json keeps the dfly_* keys at its top level
    for k in ("dfly_num_hidden_layers", "dfly_mask_token_id", "dfly_target_kv_layers", "dfly_target_index_layer"):
        if text.get(k) is None:
            die(f"the pack's meta.hf_config has no {k}: the pack was made without --hf-dir, or not from Hy4-flash/Hy4.1-flash")
    layers = int(text["dfly_num_hidden_layers"])
    fusion = text.get("dfly_mtp_fusion") or ("fuse012" if text.get("dfly_use_mtp_fuse012") else "slot0")
    if fusion not in ("slot0", "fuse012"):
        die(f"dfly_mtp_fusion {fusion!r} is neither slot0 nor fuse012")
    for flag in ("dfly_enable_logit_correction", "dfly_enable_hidden_correction", "dfly_sample_from_anchor",
                 "dfly_enable_confidence_head"):
        if text.get(flag) is not None and type(text.get(flag)) is not bool:
            die(f"{flag} must be boolean")
    enable_lc = bool(text.get("dfly_enable_logit_correction", False))
    hc_raw = text.get("dfly_enable_hidden_correction")
    enable_hc = (not enable_lc) if hc_raw is None else hc_raw
    if enable_hc and enable_lc:
        die("DFly enable_hidden_correction and enable_logit_correction cannot both be set")
    enable_conf = bool(text.get("dfly_enable_confidence_head", True))
    if not enable_conf:
        die("dfly_enable_confidence_head=false is not supported: the engine reads the confidence head")
    sample_from_anchor = bool(text.get("dfly_sample_from_anchor", False))
    block_size = text.get("dfly_block_size", 6)
    if type(block_size) is not int or not 2 <= block_size <= 8:
        die(f"dfly_block_size {block_size!r} is outside [2, 8]")
    lc_rank = lc_ffn = lc_slots = None
    if enable_lc:
        lc_rank = text.get("dfly_logit_correction_rank")
        lc_ffn = text.get("dfly_logit_correction_intermediate_size")
        if lc_ffn is None:
            lc_ffn = text.get("hidden_size")
        lc_slots = text.get("dfly_logit_correction_num_slots")
        for name, v in (("dfly_logit_correction_rank", lc_rank), ("dfly_logit_correction_intermediate_size", lc_ffn),
                        ("dfly_logit_correction_num_slots", lc_slots)):
            if type(v) is not int or v < 1:
                die(f"{name} must be a positive integer for the logit correction")
    head, base = read_header(path)
    tensors = {}
    for name, t in head.items():
        if not name.startswith(PREFIX):
            continue
        if t["dtype"] != "BF16":
            die(f"{path}: {name} is {t['dtype']}; the engine reads the drafter's BF16 tensors")
        lo, hi = t["data_offsets"]
        shape = t["shape"]
        if hi - lo != math.prod(shape) * 2:
            die(f"{path}: {name} has {hi - lo} bytes, expected {math.prod(shape) * 2} for BF16 {shape}")
        tensors[name[len(PREFIX):]] = {"dtype": "BF16", "shape": shape, "offset": base + lo, "bytes": hi - lo}
    if not tensors:
        die(f"{path} holds no {PREFIX}* tensors")
    want = wanted(layers, fusion=fusion, hidden_correction=enable_hc, logit_correction=enable_lc,
                  confidence_head=enable_conf)
    if missing := sorted(want - tensors.keys()):
        die(f"{path} lacks drafter tensors: {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}")
    conf_with_lc = text.get("dfly_confidence_head_with_lc")
    if conf_with_lc is not None and type(conf_with_lc) is not bool:
        die("dfly_confidence_head_with_lc must be boolean")
    if conf_with_lc is None:
        conf_with_lc = False
        if enable_conf and enable_lc:
            shp = tensors.get("confidence_head.proj.weight", {}).get("shape", [])
            hidden = int(text.get("hidden_size") or 0)
            conf_with_lc = bool(shp and hidden and shp[-1] == hidden + lc_rank)
    if conf_with_lc and not enable_lc:
        die("dfly_confidence_head_with_lc needs the logit correction")
    window = text.get("dfly_context_local_window")
    index_layers = text["dfly_target_index_layer"]
    if isinstance(index_layers, int):
        index_layers = [index_layers] * layers
    rec = {
        "section": SECTION, "format": "safetensors", "bytes": path.stat().st_size, "layers": layers,
        "mask_token_id": int(text["dfly_mask_token_id"]),
        "target_kv_layers": [int(x) for x in text["dfly_target_kv_layers"]],
        "target_index_layers": [int(x) for x in index_layers],
        "target_index_topk": int(text.get("dfly_target_index_topk") or 2048),
        "context_local_window": int(window) if window else 0,
        "block_size": block_size,
        "mtp_fusion": fusion,
        "sample_from_anchor": sample_from_anchor,
        "enable_hidden_correction": enable_hc,
        "enable_logit_correction": enable_lc,
        "enable_confidence_head": enable_conf,
        "confidence_head_with_lc": conf_with_lc,
        "tensors": {k: v for k, v in tensors.items() if k in want},
    }
    if enable_lc:
        rec.update(logit_correction_rank=lc_rank, logit_correction_intermediate_size=lc_ffn,
                   logit_correction_num_slots=lc_slots)
    return rec


def add_dfly(a, source_record=None) -> None:
    """--dfly with --into: the drafter joins a pack that exists, whose other sections stay where and as they are."""
    from model_file import ModelFile, append_section
    pack = Path(a.into)
    if not pack.is_file():
        die(f"missing input: {pack}")
    src = Path(a.dfly)
    if not src.is_file():
        die(f"missing input: {src}")
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    if meta.get("arch") != "hy4flash":
        die(f"{pack} is no hy4flash pack")
    if SECTION in m.names() or meta.get("dfly2"):
        die(f"{pack} has a drafter already")
    meta["dfly2"] = dfly_record(src, meta.get("hf_config"))
    if source_record is not None:
        meta.setdefault("sources", []).append(source_record(src))
    try:
        append_section(str(pack), SECTION, str(src), json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), a.undo_dir)
    except (ValueError, FileExistsError) as e:
        die(str(e))
    m = ModelFile(str(pack))
    if not m.verify(SECTION) or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections")
