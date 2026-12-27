"""
100% Bit-Exact `.dicernn` Binary Exporter for Dice-Zero (FP16 & Per-Channel Symmetric INT8).
Matches include/dicernn/format.h, src/model.cpp::load(), and src/tokenizer.cpp::load_from_blob()
byte-for-byte so any exported model loads directly in dicernn-cli.exe and dicernn-server.exe!
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from training_zero.model import DeepSeekSparseMoE, DiceZeroModel

DICERNN_MAGIC = b"DRNN0001"
DICERNN_FORMAT_VER = 1
DICERNN_ALIGN = 64

DICERNN_CELL_GENDELTA_VFIRST = 1
DICERNN_GATE_LONG_STABLE = 1

DICERNN_LOOP_NONE = 0
DICERNN_LOOP_GATED = 1
DICERNN_LOOP_ADAPTER = 2
DICERNN_LOOP_RESIDUAL = 3

DICERNN_CHAT_CHATML = 1
DICERNN_PRETOK_SMOLLM2 = 2
DICERNN_PRETOK_QWEN25 = 1
DICERNN_PRETOK_GPT2 = 0

DICERNN_DTYPE_F32 = 0
DICERNN_DTYPE_F16 = 1
DICERNN_DTYPE_I8 = 2
DICERNN_DTYPE_I32 = 3

DICERNN_FLAG_TIE_WEIGHTS = 1 << 0
DICERNN_FLAG_QKV_BIAS = 1 << 1
DICERNN_FLAG_STABLE_GATES = 1 << 2
DICERNN_FLAG_PER_CHANNEL = 1 << 3
DICERNN_FLAG_QARC_CALIB = 1 << 4
DICERNN_FLAG_MODEL_WSP = 1 << 5
DICERNN_FLAG_SIGMOID_GATE = 1 << 6


def _align64(x: int) -> int:
    return (x + 63) & ~63


def build_dtok_blob_from_hf_json(tokenizer_json_path: str | Path, pretok_kind: int = DICERNN_PRETOK_SMOLLM2) -> bytes:
    """Build exact DTOK binary blob matching src/tokenizer.cpp::load_from_blob()."""
    data = json.loads(Path(tokenizer_json_path).read_text(encoding="utf-8"))
    vocab_map: dict[str, int] = data["model"]["vocab"]
    added_tokens: list[dict] = data.get("added_tokens", [])

    max_id = max(vocab_map.values())
    for t in added_tokens:
        if int(t["id"]) > max_id:
            max_id = int(t["id"])
    n_vocab = max_id + 1

    id_to_piece = [""] * n_vocab
    for piece, tid in vocab_map.items():
        id_to_piece[int(tid)] = piece
    for t in added_tokens:
        id_to_piece[int(t["id"])] = t["content"]

    piece_to_id = {p: i for i, p in enumerate(id_to_piece) if p != ""}

    raw_merges = data["model"].get("merges", [])
    merge_triples: list[tuple[int, int, int]] = []
    for m in raw_merges:
        if isinstance(m, list):
            a_str, b_str = m[0], m[1]
        else:
            a_str, b_str = m.split(" ", 1)
        merged_str = a_str + b_str
        a_id = piece_to_id.get(a_str, -1)
        b_id = piece_to_id.get(b_str, -1)
        m_id = piece_to_id.get(merged_str, -1)
        if a_id >= 0 and b_id >= 0 and m_id >= 0:
            merge_triples.append((a_id, b_id, m_id))

    specials = [(int(t["id"]), t["content"]) for t in added_tokens if t.get("special", True)]

    buf = bytearray()
    # DiceRnnTokHeader: magic="DTOK"(0x4B4F5444), pretok_kind, n_vocab, n_merges, n_special, reserved
    buf += struct.pack("<6I", 0x4B4F5444, pretok_kind, n_vocab, len(merge_triples), len(specials), 0)

    for piece in id_to_piece:
        b = piece.encode("utf-8")
        buf += struct.pack("<H", len(b))
        buf += b

    for a_id, b_id, m_id in merge_triples:
        buf += struct.pack("<3I", a_id, b_id, m_id)

    for tid, content in specials:
        b = content.encode("utf-8")
        buf += struct.pack("<IH", tid, len(b))
        buf += b

    return bytes(buf)


def _quantize_per_channel_i8(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact per-channel symmetric INT8 quantization matching src/train_cpu.cpp::save_dicernn."""
    assert w_f32.ndim == 2
    amax = np.max(np.abs(w_f32), axis=1)
    scale = np.where(amax > 1e-8, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w_f32 / scale[:, None]), -127, 127).astype(np.int8)
    rowsum = q.astype(np.int32).sum(axis=1).astype(np.int32)
    return q, scale, rowsum


def export_dice_zero_to_dicernn(
    model: DiceZeroModel,
    out_path: str | Path,
    tokenizer_json_path: str | Path,
    quantize_int8: bool = True,
    pretok_kind: int = DICERNN_PRETOK_SMOLLM2,
    calc_expert_layer: int = -1,
    calc_digits: int = 24,
    extra_f32_tensors: Optional[dict[str, torch.Tensor]] = None,
    extra_flags: int = 0,
    quantize_overrides: Optional[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> Path:
    """Export DiceZeroModel to a native zero-copy mmap .dicernn file (atomic write)."""
    cfg = model.cfg
    dtok_blob = build_dtok_blob_from_hf_json(tokenizer_json_path, pretok_kind=pretok_kind)

    tensors: list[tuple[str, int, tuple[int, ...], bytes]] = []

    def add_f32(name: str, t: torch.Tensor) -> None:
        arr = np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype=np.float32)
        tensors.append((name, DICERNN_DTYPE_F32, tuple(arr.shape), arr.tobytes()))

    def add_f16(name: str, t: torch.Tensor) -> None:
        arr = np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype=np.float16)
        tensors.append((name, DICERNN_DTYPE_F16, tuple(arr.shape), arr.tobytes()))

    def add_linear(prefix: str, weight: torch.Tensor, bias: Optional[torch.Tensor] = None, allow_i8: bool = True) -> None:
        w = np.ascontiguousarray(weight.detach().cpu().float().numpy(), dtype=np.float32)
        if quantize_int8 and allow_i8:
            if quantize_overrides is not None and prefix in quantize_overrides:
                q, sc, rs = quantize_overrides[prefix]
                q = np.ascontiguousarray(q, dtype=np.int8)
                sc = np.ascontiguousarray(sc, dtype=np.float32)
                rs = np.ascontiguousarray(rs, dtype=np.int32)
            else:
                q, sc, rs = _quantize_per_channel_i8(w)
            tensors.append((prefix + ".qweight", DICERNN_DTYPE_I8, tuple(q.shape), q.tobytes()))
            tensors.append((prefix + ".qscale", DICERNN_DTYPE_F32, tuple(sc.shape), sc.tobytes()))
            tensors.append((prefix + ".qrowsum", DICERNN_DTYPE_I32, tuple(rs.shape), rs.tobytes()))
        else:
            add_f16(prefix + ".weight", weight)
        if bias is not None:
            add_f32(prefix + ".bias", bias)

    # 1. Embeddings & final norm
    add_f16("tok_emb.weight", model.tok_emb.weight)
    add_f32("norm_f.weight", model.norm_f.weight)
    if not cfg.tie_weights and model.lm_head is not None:
        add_linear("lm_head", model.lm_head.weight, None, allow_i8=quantize_int8)

    # 2. Looped depth tensors (if looped)
    if model.is_looped:
        add_f32("loop_step_emb.weight", model.loop_step_emb.weight)
        add_f32("loop_state_norm.weight", model.loop_state_norm.weight)
        add_f32("loop_pre_norm.weight", model.loop_pre_norm.weight)
        if model.loop_inject_gate is not None:
            add_linear("loop_inject_gate", model.loop_inject_gate.weight, model.loop_inject_gate.bias, allow_i8=False)
        if model.loop_adapter is not None:
            add_linear("loop_adapter", model.loop_adapter.weight, None, allow_i8=quantize_int8)

    # 3. All physical blocks
    for i, blk in enumerate(model.blocks):
        bp = f"blocks.{i}"
        add_f32(f"{bp}.norm1.weight", blk.norm1.weight)
        add_f32(f"{bp}.norm2.weight", blk.norm2.weight)

        cp = f"{bp}.cell"
        c = blk.cell
        add_linear(f"{cp}.q_proj", c.q_proj.weight, c.q_proj.bias)
        add_linear(f"{cp}.k_proj", c.k_proj.weight, c.k_proj.bias)
        add_linear(f"{cp}.a_proj", c.a_proj.weight, c.a_proj.bias)
        add_linear(f"{cp}.v_proj", c.v_proj.weight, c.v_proj.bias)
        add_linear(f"{cp}.g_proj", c.g_proj.weight, c.g_proj.bias)
        add_linear(f"{cp}.o_proj", c.o_proj.weight, c.o_proj.bias)

        for cname, conv in [("conv_q", c.conv_q), ("conv_k", c.conv_k), ("conv_a", c.conv_a), ("conv_v", c.conv_v)]:
            add_f32(f"{cp}.{cname}.weight", conv.weight.squeeze(1))  # [D, K]
            add_f32(f"{cp}.{cname}.bias", conv.bias)

        add_f32(f"{cp}.a_scale", c.a_scale)
        if getattr(c, "r_k", None) is not None:
            add_f32(f"{cp}.r_k", c.r_k.reshape(-1))
        if c.vres_gate is not None:
            add_linear(f"{cp}.vres_gate", c.vres_gate.weight, c.vres_gate.bias)

        add_linear(f"{cp}.gamma_down", c.gamma_down.weight, c.gamma_down.bias, allow_i8=False)
        add_linear(f"{cp}.gamma_up", c.gamma_up.weight, c.gamma_up.bias, allow_i8=False)
        add_linear(f"{cp}.beta_e_proj", c.beta_e_proj.weight, c.beta_e_proj.bias, allow_i8=False)
        add_linear(f"{cp}.beta_w_proj", c.beta_w_proj.weight, c.beta_w_proj.bias, allow_i8=False)
        add_f32(f"{cp}.head_norm.weight", c.head_norm.weight)

        # FFN (DeepSeek-V3 SparseMoE or Dense SwiGLU)
        if isinstance(blk.ffn, DeepSeekSparseMoE):
            moe = blk.ffn
            add_linear(f"{bp}.ffn.router", moe.router.weight, None, allow_i8=False)
            add_f32(f"{bp}.ffn.router_bias", moe.router_bias)
            add_linear(f"{bp}.ffn.shared_expert.w_gate_up", moe.shared_expert.w_gate_up.weight)
            add_linear(f"{bp}.ffn.shared_expert.w_down", moe.shared_expert.w_down.weight)
            for e in range(moe.n_experts):
                add_linear(f"{bp}.ffn.experts.{e}.w_gate_up", moe.routed_w_gate_up[e])
                add_linear(f"{bp}.ffn.experts.{e}.w_down", moe.routed_w_down[e])
        else:
            add_linear(f"{bp}.ffn.w_gate_up", blk.ffn.w_gate_up.weight)
            add_linear(f"{bp}.ffn.w_down", blk.ffn.w_down.weight)

    # 4. Optional Stage-5 CalcExpert / WSP F32 extra tensors
    if extra_f32_tensors:
        for tname, tval in extra_f32_tensors.items():
            add_f32(tname, tval)

    # Build 256-byte DiceRnnHeader matching include/dicernn/format.h exactly!
    flags = DICERNN_FLAG_STABLE_GATES | int(extra_flags)
    if cfg.tie_weights:
        flags |= DICERNN_FLAG_TIE_WEIGHTS
    if cfg.qkv_bias:
        flags |= DICERNN_FLAG_QKV_BIAS
    if quantize_int8:
        flags |= DICERNN_FLAG_PER_CHANNEL
    if getattr(cfg, "out_gate", "silu") == "sigmoid":
        flags |= DICERNN_FLAG_SIGMOID_GATE

    loop_mode_map = {
        "none": DICERNN_LOOP_NONE,
        "gated": DICERNN_LOOP_GATED,
        "adapter": DICERNN_LOOP_ADAPTER,
        "residual": DICERNN_LOOP_RESIDUAL,
    }
    if model.is_looped and cfg.loop_inject_mode not in loop_mode_map:
        raise ValueError(f"Unsupported loop_inject_mode for .dicernn export: {cfg.loop_inject_mode!r}")
    loop_inject_code = loop_mode_map[cfg.loop_inject_mode] if model.is_looped else DICERNN_LOOP_NONE

    tok_offset = _align64(256)
    cur = _align64(tok_offset + len(dtok_blob))

    dir_entries = []
    for name, dtype, shape, raw_bytes in tensors:
        sh4 = [shape[k] if k < len(shape) else 0 for k in range(4)]
        name_b = name.encode("utf-8")[:71]
        name_b = name_b + b"\x00" * (72 - len(name_b))
        # DiceRnnTensorEntry: 72s + 6I + 2Q + 16s = 72 + 24 + 16 + 16 = 128 bytes
        entry = struct.pack(
            "<72s6I2Q16s",
            name_b,
            dtype,
            len(shape),
            sh4[0], sh4[1], sh4[2], sh4[3],
            cur,
            len(raw_bytes),
            b"\x00" * 16,
        )
        assert len(entry) == 128
        dir_entries.append((cur, raw_bytes, entry))
        cur = _align64(cur + len(raw_bytes))

    dir_offset = cur
    stop_ids = [cfg.eos_id, cfg.im_end_id, 0, 0, 0, 0, 0, 0]
    n_stop_ids = 2 if cfg.im_end_id >= 0 and cfg.im_end_id != cfg.eos_id else 1
    total_params = model.param_counts(1)["total"]

    # Exact DiceRnnHeader pack check:
    # 8s + 12I + 5i + 11I + f + Q + I + 8i + 2Q + 2I + Q + 48s
    # Verify exact field order from include/dicernn/format.h lines 70-121:
    #   magic[8], version, flags, vocab, d_model, n_layers, n_heads, d_ff, conv_kernel,
    #   cell_kind, gate_mode, ttt_chunk_size, ttt_mlp_mult,
    #   eos_id, im_start_id, im_end_id, calc_expert_layer, vm_expert_layer,
    #   calc_digits, vm_max_cycles,
    #   loop_iters, loop_prelude_layers, loop_coda_layers, loop_inject_mode, loop_max_iters,
    #   moe_num_experts, moe_top_k, moe_shared_d_ff, moe_routed_d_ff,
    #   chat_format, pretok_kind, rms_norm_eps,
    #   total_params, n_stop_ids, stop_ids[8],
    #   tok_offset, tok_bytes, n_tensors, reserved0, dir_offset, pad[48]
    hdr = struct.pack(
        "<8s12I5i13IfQI8i2Q2IQ48s",
        DICERNN_MAGIC,
        DICERNN_FORMAT_VER,
        flags,
        cfg.vocab_size,
        cfg.d_model,
        cfg.n_layers,
        cfg.n_heads,
        cfg.d_ff if cfg.moe_num_experts < 2 else cfg.moe_shared_d_ff,
        cfg.conv_kernel,
        DICERNN_CELL_GENDELTA_VFIRST,
        DICERNN_GATE_LONG_STABLE,
        0,   # ttt_chunk_size
        0,   # ttt_mlp_mult
        cfg.eos_id,
        cfg.im_start_id,
        cfg.im_end_id,
        int(calc_expert_layer),  # calc_expert_layer (-1 if disabled, attached in Stage 5)
        -1,                      # vm_expert_layer
        int(calc_digits),        # calc_digits
        64,                      # vm_max_cycles
        cfg.loop_iters if model.is_looped else 1,
        cfg.loop_prelude_layers if model.is_looped else 0,
        cfg.loop_coda_layers if model.is_looped else 0,
        loop_inject_code,
        cfg.loop_max_iters if model.is_looped else 1,
        cfg.moe_num_experts if cfg.moe_num_experts >= 2 else 0,
        cfg.moe_top_k if cfg.moe_num_experts >= 2 else 0,
        cfg.moe_shared_d_ff if cfg.moe_num_experts >= 2 else 0,
        cfg.moe_routed_d_ff if cfg.moe_num_experts >= 2 else 0,
        DICERNN_CHAT_CHATML,
        pretok_kind,
        float(cfg.rms_norm_eps),
        total_params,
        n_stop_ids,
        *stop_ids,
        tok_offset,
        len(dtok_blob),
        len(tensors),
        0,
        dir_offset,
        b"\x00" * 48,
    )
    assert len(hdr) == 256, f"Header size mismatch: {len(hdr)} != 256"

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp_p, "wb") as f:
        f.write(hdr)
        f.write(b"\x00" * (tok_offset - f.tell()))
        f.write(dtok_blob)
        for off, raw_bytes, _ in dir_entries:
            pad = off - f.tell()
            if pad > 0:
                f.write(b"\x00" * pad)
            f.write(raw_bytes)
        pad = dir_offset - f.tell()
        if pad > 0:
            f.write(b"\x00" * pad)
        for _, _, entry in dir_entries:
            f.write(entry)
    os.replace(tmp_p, out_p)

    return out_p
