"""
Dice-Zero Stage 5: Frozen-Backbone Coda Layer-k 24-Digit `CalcExpert` + QARC v2 + `.dicernn` Export!

100% Bit-Exact Match with Native C++20 `src/alu_expert.cpp`, `include/dicernn/alu_expert.hpp`,
`src/model.cpp` (lines 503-523, 1626-1642), and `include/dicernn/format.h`:
  1. `Base10LinearALU`: Exact 42,030-weight pure `nn.Linear + F.relu` 24-digit signed Base-10 ALU
     (`+`, `-`, `*`, `/`, `%`, 10's complement, base-10 shifts, readout pointer).
  2. `CalcRouter`: Fused MoE-style instruction router reading `h = norm2(x)` + `ctx[39]` ->
     `LayerNorm(SiLU(w_h(h) + w_c(ctx)))` -> `inst_proj[89]` split into
     `(13 modes, 10 digits, 5 ops, 16 s1, 16 s2, 12 dst, 9 stack_ops incl. SOP_CLEAR, 8 word_ops)`.
  3. `CalcExpert`: Unified 16-slot 24-digit register/Shunting-Yard stack + English word-number
     primitives + re-entrant mid-sentence digit readout (`SYM_DONE` returns to prose) +
     exact RMS-equivariant injection (`clamp(rms(x + ffn_delta) / 3.2, 1.0, 8.0)`).
  4. Frozen-Backbone Coda Layer-k Training (`0.0000` language/reasoning drift!):
       - Attaches at Coda layer `k` (runs ONCE per token across `R=1, 2, 3`!)
       - Freezes 100% of backbone weights (`0.0000` drift verified by bit-exact weight hash!)
       - `wd=0.0`, `5x` LR on `read_out_proj` / `ctx_out_proj`, 50/50 ChatML + prose `MODE_NOP`
         negatives (incl. floats & `sqrt`), `SOP_CLEAR` metacognitive self-normalizing traces,
         and `rt_loss <= 0.04` convergence gate!
  5. QARC v2 (Quantization-Aware Per-Channel INT8 Router & Readout Calibration):
       - Simulates exact `.dicernn` Per-Channel Symmetric INT8 backbone weights (0.0000 chat drift),
         harvests exact `step()` Layer-k activations, calibrates L2-anchored `router` + `read_out_proj`
         for crisp INT8 digit margins & 0 spurious triggers, and sets `DICERNN_FLAG_QARC_CALIB`!
  6. Standalone `.dicernn` Attachment (`export_dice_zero_with_calc_to_dicernn` / `attach_calc_expert_to_dicernn`):
       - Writes exact 9 FP32 CalcExpert tensors (`blocks.{k}.calc_expert.*`) and patches the 256-byte
         `DiceRnnHeader` (`calc_expert_layer`, `calc_digits=24`, `DICERNN_FLAG_QARC_CALIB`) without
         touching `export_dicernn.py`!
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer as HFTokenizer

from training_zero.export_dicernn import (
    DICERNN_DTYPE_F32,
    DICERNN_PRETOK_SMOLLM2,
    _align64,
    _quantize_per_channel_i8,
    export_dice_zero_to_dicernn,
)
from training_zero.gendelta_ops import _is_native_bf16, precompute_fla_cu_seqlens, resolve_backend
from training_zero.model import DeepSeekSparseMoE, DiceZeroConfig, DiceZeroModel, _precompute_conv_masks


# ---------------------------------------------------------------------------
# 1. Exact C++ `include/dicernn/alu_expert.hpp` & `format.h` Constants
# ---------------------------------------------------------------------------

DICERNN_FLAG_QARC_CALIB = 1 << 4
_DICERNN_HDR_FMT = "<8s12I5i13IfQI8i2Q2IQ48s"
_DICERNN_ENTRY_FMT = "<72s6I2Q16s"

MODE_NOP = 0
MODE_PUSH_NEW = 1
MODE_PUSH_SAME = 2
MODE_EXEC_SILENT = 3
MODE_EXEC_READ = 4
MODE_READ_NEXT = 5
MODE_STACK_DIG_NEW = 6
MODE_STACK_DIG_SAME = 7
MODE_STACK_OP = 8
MODE_WORD_REG_NEW = 9
MODE_WORD_REG_CONT = 10
MODE_WORD_STACK_NEW = 11
MODE_WORD_STACK_CONT = 12
NUM_MODES = 13

OP_ADD = 0
OP_SUB = 1
OP_MUL = 2
OP_DIV = 3
OP_MOD = 4
NUM_OPS = 5

SOP_ADD = 0
SOP_SUB = 1
SOP_MUL = 2
SOP_DIV = 3
SOP_MOD = 4
SOP_LPAREN = 5
SOP_RPAREN = 6
SOP_FLUSH_READ = 7
SOP_CLEAR = 8
NUM_STACK_OPS = 9

WOP_UNIT = 0
WOP_TEEN = 1
WOP_TEN = 2
WOP_PROMOTE_TEN = 3
WOP_HUNDRED = 4
WOP_THOUSAND = 5
WOP_MILLION = 6
WOP_BILLION = 7
NUM_WORD_OPS = 8

NUM_SLOTS = 16
NUM_IN_REGS = 8
NUM_WRITABLE_REGS = 12
REG_CONST_1 = 12
REG_CONST_2 = 13
REG_CONST_3 = 14
REG_CONST_100 = 15
STACK_DEPTH = 16

SYM_POS_SPACE = 10
SYM_NEG_MINUS = 11
SYM_DONE = 12
NUM_READ_SYMS = 13

CTX_DIM = 39
CALC_MAX_DIG = 24

_INST_SPLITS = (NUM_MODES, 10, NUM_OPS, NUM_SLOTS, NUM_SLOTS, NUM_WRITABLE_REGS, NUM_STACK_OPS, NUM_WORD_OPS)
_INST_TOTAL = sum(_INST_SPLITS)  # Exact 89!
assert _INST_TOTAL == 89


# ---------------------------------------------------------------------------
# 2. Exact 42,030-Weight Compiled Pure Linear+ReLU 24-Digit `Base10LinearALU`
# ---------------------------------------------------------------------------


def _compile_triangle_bumps_1d(
    in_dim: int,
    weights_1d: torch.Tensor,
    bias_offset: float,
    values: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    k = len(values)
    w1 = torch.zeros(3 * k, in_dim, dtype=torch.float32)
    b1 = torch.zeros(3 * k, dtype=torch.float32)
    for idx, m in enumerate(values):
        base = 3 * idx
        w1[base + 0] = weights_1d
        b1[base + 0] = bias_offset - (m - 1)
        w1[base + 1] = weights_1d
        b1[base + 1] = bias_offset - m
        w1[base + 2] = weights_1d
        b1[base + 2] = bias_offset - (m + 1)
    return w1, b1


class Base10LinearALU(nn.Module):
    """
    100% Pure `nn.Linear + F.relu` Weight-Space 24-Digit Base-10 ALU (exact 42,030 integer weights).
    Matches `src/alu_expert.cpp::Base10LinearALU` bit-for-bit!
    """

    def __init__(self, n_digits: int = 24):
        super().__init__()
        self.n_digits = n_digits

        self.add_fc1 = nn.Linear(22, 60)
        self.add_fc2 = nn.Linear(60, 12, bias=False)

        self.sub_fc1 = nn.Linear(22, 60)
        self.sub_fc2 = nn.Linear(60, 12, bias=False)

        self.mul_and = nn.Linear(20, 100)
        self.mul_fc1 = nn.Linear(110, 270)
        self.mul_fc2 = nn.Linear(270, 20, bias=False)

        self.oh10_fc1 = nn.Linear(1, 30)
        self.oh10_fc2 = nn.Linear(30, 10, bias=False)

        w_shift_l = torch.zeros(n_digits, n_digits, dtype=torch.float32)
        for i in range(1, n_digits):
            w_shift_l[i, i - 1] = 1.0
        self.register_buffer("W_shift_l", w_shift_l)
        self.register_buffer("W_shift_r", w_shift_l.t().contiguous())
        self.register_buffer("W_flip_sign", torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float32))
        self.register_buffer("POS_S", torch.tensor([1.0, 0.0], dtype=torch.float32))
        self.register_buffer("NEG_S", torch.tensor([0.0, 1.0], dtype=torch.float32))
        zero_d = torch.zeros(n_digits, 10, dtype=torch.float32)
        zero_d[:, 0] = 1.0
        self.register_buffer("ZERO_D", zero_d)
        self.register_buffer("OP_PREC", torch.tensor([1.0, 1.0, 2.0, 2.0, 2.0, 0.0], dtype=torch.float32))

        self._compile_exact_weights()

    def weight_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def _compile_exact_weights(self) -> None:
        w_add = torch.zeros(22, dtype=torch.float32)
        for d in range(10):
            w_add[d] = float(d)
            w_add[10 + d] = float(d)
        w_add[21] = 1.0
        wa1, ba1 = _compile_triangle_bumps_1d(22, w_add, 0.0, list(range(20)))
        wa2 = torch.zeros(12, 60, dtype=torch.float32)
        for m in range(20):
            base = 3 * m
            c_out, s_dig = divmod(m, 10)
            wa2[s_dig, base : base + 3] = torch.tensor([1.0, -2.0, 1.0])
            wa2[10 + c_out, base : base + 3] = torch.tensor([1.0, -2.0, 1.0])
        self.add_fc1.weight.copy_(wa1)
        self.add_fc1.bias.copy_(ba1)
        self.add_fc2.weight.copy_(wa2)

        w_sub = torch.zeros(22, dtype=torch.float32)
        for d in range(10):
            w_sub[d] = float(d)
            w_sub[10 + d] = -float(d)
        w_sub[21] = -1.0
        ws1, bs1 = _compile_triangle_bumps_1d(22, w_sub, 10.0, list(range(20)))
        ws2 = torch.zeros(12, 60, dtype=torch.float32)
        for idx, m in enumerate(range(20)):
            base = 3 * idx
            val = m - 10
            br_out = 1 if val < 0 else 0
            d_dig = val + 10 if val < 0 else val
            ws2[d_dig, base : base + 3] = torch.tensor([1.0, -2.0, 1.0])
            ws2[10 + br_out, base : base + 3] = torch.tensor([1.0, -2.0, 1.0])
        self.sub_fc1.weight.copy_(ws1)
        self.sub_fc1.bias.copy_(bs1)
        self.sub_fc2.weight.copy_(ws2)

        wa = torch.zeros(100, 20, dtype=torch.float32)
        ba = torch.full((100,), -1.0, dtype=torch.float32)
        w_mul = torch.zeros(110, dtype=torch.float32)
        for da in range(10):
            for db in range(10):
                k = 10 * da + db
                wa[k, da] = 1.0
                wa[k, 10 + db] = 1.0
                w_mul[k] = float(da * db)
        for c in range(10):
            w_mul[100 + c] = float(c)
        wm1, bm1 = _compile_triangle_bumps_1d(110, w_mul, 0.0, list(range(90)))
        wm2 = torch.zeros(20, 270, dtype=torch.float32)
        for m in range(90):
            base = 3 * m
            c_out, p_dig = divmod(m, 10)
            wm2[p_dig, base : base + 3] = torch.tensor([1.0, -2.0, 1.0])
            wm2[10 + c_out, base : base + 3] = torch.tensor([1.0, -2.0, 1.0])
        self.mul_and.weight.copy_(wa)
        self.mul_and.bias.copy_(ba)
        self.mul_fc1.weight.copy_(wm1)
        self.mul_fc1.bias.copy_(bm1)
        self.mul_fc2.weight.copy_(wm2)

        wo1, bo1 = _compile_triangle_bumps_1d(1, torch.ones(1, dtype=torch.float32), 0.0, list(range(10)))
        wo2 = torch.zeros(10, 30, dtype=torch.float32)
        for m in range(10):
            base = 3 * m
            wo2[m, base : base + 3] = torch.tensor([1.0, -2.0, 1.0])
        self.oh10_fc1.weight.copy_(wo1)
        self.oh10_fc1.bias.copy_(bo1)
        self.oh10_fc2.weight.copy_(wo2)

        for p in self.parameters():
            p.requires_grad_(False)

    def _zero_reg(self, B: int, dtype: torch.dtype) -> torch.Tensor:
        return self.ZERO_D.to(dtype=dtype).unsqueeze(0).expand(B, -1, -1).clone()

    def _is_zero_mag(self, D: torch.Tensor) -> torch.Tensor:
        return D[:, :, 0].prod(dim=-1, keepdim=True)

    def _sanitize_zero_sign(self, D: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        iz = self._is_zero_mag(D)
        pos = self.POS_S.to(dtype=S.dtype).unsqueeze(0).expand_as(S)
        return iz * pos + (1.0 - iz) * S

    def shift_left_push(self, D: torch.Tensor, digit_oh: torch.Tensor) -> torch.Tensor:
        shifted = torch.einsum("ij,bjk->bik", self.W_shift_l.to(dtype=D.dtype), D)
        out = shifted.clone()
        out[:, 0, :] = digit_oh.to(dtype=D.dtype)
        return out

    def shift_left_k(self, D: torch.Tensor, k: int) -> torch.Tensor:
        out = D
        zero_dig = self.ZERO_D[0].to(dtype=D.dtype).unsqueeze(0).expand(D.size(0), -1)
        for _ in range(k):
            out = self.shift_left_push(out, zero_dig)
        return out

    def ripple_add(self, Da: torch.Tensor, Db: torch.Tensor) -> torch.Tensor:
        B, L, _ = Da.shape
        dt = Da.dtype
        c = torch.zeros(B, 2, device=Da.device, dtype=dt)
        c[:, 0] = 1.0
        outs = []
        for i in range(L):
            y = self.add_fc2(F.relu(self.add_fc1(torch.cat([Da[:, i, :], Db[:, i, :], c], dim=-1))))
            outs.append(y[:, :10])
            c = y[:, 10:]
        return torch.stack(outs, dim=1)

    def ripple_sub(self, Da: torch.Tensor, Db: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = Da.shape
        dt = Da.dtype
        br = torch.zeros(B, 2, device=Da.device, dtype=dt)
        br[:, 0] = 1.0
        outs = []
        for i in range(L):
            y = self.sub_fc2(F.relu(self.sub_fc1(torch.cat([Da[:, i, :], Db[:, i, :], br], dim=-1))))
            outs.append(y[:, :10])
            br = y[:, 10:]
        return torch.stack(outs, dim=1), br[:, 1:2]

    def add_signed(self, Da: torch.Tensor, Sa: torch.Tensor, Db: torch.Tensor, Sb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = Da.size(0)
        same_sign = (Sa * Sb).sum(dim=-1, keepdim=True)
        mag_sum = self.ripple_add(Da, Db)
        raw_diff, br_out = self.ripple_sub(Da, Db)
        comp_diff, _ = self.ripple_sub(self._zero_reg(B, Da.dtype), raw_diff)

        br3 = br_out.unsqueeze(-1)
        mag_diff = (1.0 - br3) * raw_diff + br3 * comp_diff
        s3 = same_sign.unsqueeze(-1)
        D_out = s3 * mag_sum + (1.0 - s3) * mag_diff

        diff_sign = (1.0 - br_out) * Sa + br_out * Sb
        S_out = same_sign * Sa + (1.0 - same_sign) * diff_sign
        return D_out, self._sanitize_zero_sign(D_out, S_out)

    def sub_signed(self, Da: torch.Tensor, Sa: torch.Tensor, Db: torch.Tensor, Sb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.add_signed(Da, Sa, Db, Sb @ self.W_flip_sign.to(dtype=Sb.dtype))

    def mul_signed(self, Da: torch.Tensor, Sa: torch.Tensor, Db: torch.Tensor, Sb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = Da.shape
        dt = Da.dtype
        acc = self._zero_reg(B, dt)
        nz_b = (1.0 - Db[:, :, 0]).max(dim=0).values > 0.5
        nz_idx = torch.nonzero(nz_b, as_tuple=False)
        max_j = int(nz_idx[-1].item()) + 1 if nz_idx.numel() > 0 else 1

        for j in range(max_j):
            bj = Db[:, j, :]
            c = torch.zeros(B, 10, device=Da.device, dtype=dt)
            c[:, 0] = 1.0
            part = self._zero_reg(B, dt)
            for i in range(L - j):
                and_h = F.relu(self.mul_and(torch.cat([Da[:, i, :], bj], dim=-1)))
                y = self.mul_fc2(F.relu(self.mul_fc1(torch.cat([and_h, c], dim=-1))))
                part[:, i + j, :] = y[:, :10]
                c = y[:, 10:]
            acc = self.ripple_add(acc, part)

        same_sign = (Sa * Sb).sum(dim=-1, keepdim=True)
        pos = self.POS_S.to(dtype=dt).unsqueeze(0).expand(B, -1)
        neg = self.NEG_S.to(dtype=dt).unsqueeze(0).expand(B, -1)
        return acc, self._sanitize_zero_sign(acc, same_sign * pos + (1.0 - same_sign) * neg)

    def divmod_signed(
        self, Da: torch.Tensor, Sa: torch.Tensor, Db: torch.Tensor, Sb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, _ = Da.shape
        dt = Da.dtype
        b_is_zero = self._is_zero_mag(Db)
        one_d = self._zero_reg(B, dt)
        one_d[:, 0, 0] = 0.0
        one_d[:, 0, 1] = 1.0
        Db_safe = b_is_zero.unsqueeze(-1) * one_d + (1.0 - b_is_zero.unsqueeze(-1)) * Db

        rem = self._zero_reg(B, dt)
        quot = self._zero_reg(B, dt)
        nz_a = (1.0 - Da[:, :, 0]).max(dim=0).values > 0.5
        nz_idx = torch.nonzero(nz_a, as_tuple=False)
        top_pos = int(nz_idx[-1].item()) if nz_idx.numel() > 0 else 0

        for pos in range(top_pos, -1, -1):
            rem = self.shift_left_push(rem, Da[:, pos, :])
            q_cnt = torch.zeros(B, 1, device=Da.device, dtype=dt)
            for _ in range(9):
                diff, br_out = self.ripple_sub(rem, Db_safe)
                can_sub = 1.0 - br_out
                c3 = can_sub.unsqueeze(-1)
                rem = c3 * diff + (1.0 - c3) * rem
                q_cnt = q_cnt + can_sub
            quot[:, pos, :] = self.oh10_fc2(F.relu(self.oh10_fc1(q_cnt)))

        z3 = b_is_zero.unsqueeze(-1)
        zero_all = self._zero_reg(B, dt)
        quot = z3 * zero_all + (1.0 - z3) * quot
        rem = z3 * zero_all + (1.0 - z3) * rem

        same_sign = (Sa * Sb).sum(dim=-1, keepdim=True)
        pos_s = self.POS_S.to(dtype=dt).unsqueeze(0).expand(B, -1)
        neg_s = self.NEG_S.to(dtype=dt).unsqueeze(0).expand(B, -1)
        Sq = self._sanitize_zero_sign(quot, same_sign * pos_s + (1.0 - same_sign) * neg_s)
        Sr = self._sanitize_zero_sign(rem, Sa)
        return quot, Sq, rem, Sr

    def execute_batch(
        self,
        op_ids: torch.Tensor,
        Da: torch.Tensor,
        Sa: torch.Tensor,
        Db: torch.Tensor,
        Sb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        M = op_ids.size(0)
        dt = Da.dtype
        D_out = self._zero_reg(M, dt)
        S_out = self.POS_S.to(dtype=dt).unsqueeze(0).expand(M, -1).clone()
        if M == 0:
            return D_out, S_out

        Da_f, Sa_f, Db_f, Sb_f = Da.float(), Sa.float(), Db.float(), Sb.float()
        D_res = self._zero_reg(M, torch.float32)
        S_res = self.POS_S.unsqueeze(0).expand(M, -1).clone()

        for op_k in range(NUM_OPS):
            idx = torch.nonzero(op_ids == op_k, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            da_k, sa_k = Da_f.index_select(0, idx), Sa_f.index_select(0, idx)
            db_k, sb_k = Db_f.index_select(0, idx), Sb_f.index_select(0, idx)
            if op_k == OP_ADD:
                dk, sk = self.add_signed(da_k, sa_k, db_k, sb_k)
            elif op_k == OP_SUB:
                dk, sk = self.sub_signed(da_k, sa_k, db_k, sb_k)
            elif op_k == OP_MUL:
                dk, sk = self.mul_signed(da_k, sa_k, db_k, sb_k)
            elif op_k == OP_DIV:
                dk, sk, _, _ = self.divmod_signed(da_k, sa_k, db_k, sb_k)
            else:
                _, _, dk, sk = self.divmod_signed(da_k, sa_k, db_k, sb_k)
            D_res.index_copy_(0, idx, dk)
            S_res.index_copy_(0, idx, sk)

        return D_res.to(dtype=dt), S_res.to(dtype=dt)

    def prime_readout_ptr(self, D: torch.Tensor) -> torch.Tensor:
        B, L, _ = D.shape
        nz = (1.0 - D[:, :, 0]) > 0.5
        nz[:, 0] = True
        rev_idx = torch.arange(L, device=D.device).unsqueeze(0).expand(B, -1)
        msd = torch.where(nz, rev_idx, torch.full_like(rev_idx, -1)).max(dim=-1).values
        return F.one_hot(msd, num_classes=L).to(dtype=D.dtype)


def int_to_reg_tensors(
    val: int,
    n_digits: int = 24,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    d = torch.zeros(n_digits, 10, dtype=torch.float32, device=device)
    d[:, 0] = 1.0
    s = torch.tensor([0.0, 1.0] if val < 0 else [1.0, 0.0], dtype=torch.float32, device=device)
    rem = abs(val)
    for i in range(n_digits):
        if rem == 0:
            break
        rem, dig = divmod(rem, 10)
        d[i, 0] = 0.0
        d[i, dig] = 1.0
    return d, s


def reg_tensors_to_int(D: torch.Tensor, S: torch.Tensor) -> int:
    digs = D.argmax(dim=-1).tolist()
    val = 0
    for dig in reversed(digs):
        val = val * 10 + dig
    return -val if int(S.argmax(dim=-1).item()) == 1 else val


# ---------------------------------------------------------------------------
# 3. `CalcRouter` & `CalcExpert` (100% Bit-Exact to `src/alu_expert.cpp`)
# ---------------------------------------------------------------------------


class CalcRouter(nn.Module):
    """Matches `src/alu_expert.cpp::CalcExpert::step` router equations bit-for-bit."""

    def __init__(self, d_model: int, router_dim: int = 256):
        super().__init__()
        self.w_h = nn.Linear(d_model, router_dim)
        self.w_c = nn.Linear(CTX_DIM, router_dim, bias=False)
        self.norm = nn.LayerNorm(router_dim, eps=1e-5)
        self.inst_proj = nn.Linear(router_dim, _INST_TOTAL)
        with torch.no_grad():
            nn.init.normal_(self.inst_proj.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.inst_proj.bias)
            self.inst_proj.bias[MODE_NOP] = 4.0  # Starts cleanly gated off (NOP) at step 0!

    def forward(self, h: torch.Tensor, ctx: torch.Tensor) -> tuple[torch.Tensor, ...]:
        rh = self.norm(F.silu(self.w_h(h) + self.w_c(ctx.to(dtype=h.dtype))))
        return torch.split(self.inst_proj(rh), _INST_SPLITS, dim=-1)


class CalcExpert(nn.Module):
    """Weight-Space 24-Digit Calculator Expert matching `src/alu_expert.cpp::CalcExpert` 100% bit-exact."""

    def __init__(self, d_model: int, n_digits: int = 24, router_dim: int = 256):
        super().__init__()
        self.d_model = d_model
        self.n_digits = n_digits
        self.router_dim = router_dim
        self.alu = Base10LinearALU(n_digits=n_digits)
        self.router = CalcRouter(d_model=d_model, router_dim=router_dim)

        init_d = torch.zeros(NUM_SLOTS, n_digits, 10, dtype=torch.float32)
        init_d[:, :, 0] = 1.0
        init_s = torch.zeros(NUM_SLOTS, 2, dtype=torch.float32)
        init_s[:, 0] = 1.0
        for r_idx, c_val in [(REG_CONST_1, 1), (REG_CONST_2, 2), (REG_CONST_3, 3), (REG_CONST_100, 100)]:
            cd, cs = int_to_reg_tensors(c_val, n_digits=n_digits)
            init_d[r_idx], init_s[r_idx] = cd, cs
        self.register_buffer("INIT_MEM_D", init_d)
        self.register_buffer("INIT_MEM_S", init_s)

        w_push = torch.zeros(STACK_DEPTH, STACK_DEPTH, dtype=torch.float32)
        for i in range(1, STACK_DEPTH):
            w_push[i, i - 1] = 1.0
        self.register_buffer("W_stack_push", w_push)
        self.register_buffer("W_stack_pop", w_push.t().contiguous())

        w_p8 = torch.zeros(8, 8, dtype=torch.float32)
        for i in range(1, 8):
            w_p8[i, i - 1] = 1.0
        w_p8[7, 7] = 1.0
        self.register_buffer("W_shift_8", w_p8)

        w_delta = torch.zeros(4, 10, n_digits, 10, dtype=torch.float32)
        for d_val in range(10):
            w_delta[WOP_UNIT, d_val] = int_to_reg_tensors(d_val, n_digits=n_digits)[0]
            w_delta[WOP_TEEN, d_val] = int_to_reg_tensors(10 + d_val, n_digits=n_digits)[0]
            w_delta[WOP_TEN, d_val] = int_to_reg_tensors(10 * d_val, n_digits=n_digits)[0]
            w_delta[WOP_PROMOTE_TEN, d_val] = int_to_reg_tensors(9 * d_val, n_digits=n_digits)[0]
        self.register_buffer("WORD_DELTA_TABLE", w_delta)
        self.register_buffer("ONE_D", int_to_reg_tensors(1, n_digits=n_digits)[0])

        self.ctx_out_proj = nn.Linear(CTX_DIM, d_model, bias=False)
        self.read_out_proj = nn.Linear(NUM_READ_SYMS, d_model, bias=False)
        with torch.no_grad():
            nn.init.zeros_(self.ctx_out_proj.weight)
            nn.init.zeros_(self.read_out_proj.weight)

    def init_state(self, B: int, device: torch.device) -> dict[str, torch.Tensor]:
        mem_d = self.INIT_MEM_D.to(device=device).unsqueeze(0).expand(B, -1, -1, -1).clone()
        mem_s = self.INIT_MEM_S.to(device=device).unsqueeze(0).expand(B, -1, -1).clone()
        op_st = torch.zeros(B, STACK_DEPTH, 6, device=device, dtype=torch.float32)
        word_hi = self.alu.ZERO_D.to(device=device).unsqueeze(0).expand(B, -1, -1).clone()
        word_lo = self.alu.ZERO_D.to(device=device).unsqueeze(0).expand(B, -1, -1).clone()
        read_d = self.alu.ZERO_D.to(device=device).unsqueeze(0).expand(B, -1, -1).clone()
        read_s = self.alu.POS_S.to(device=device).unsqueeze(0).expand(B, -1).clone()
        read_phase = torch.zeros(B, 3, device=device, dtype=torch.float32)
        read_phase[:, 0] = 1.0
        return {
            "mem_d": mem_d,
            "mem_s": mem_s,
            "val_depth": torch.zeros(B, 1, device=device, dtype=torch.long),
            "op_st": op_st,
            "op_depth": torch.zeros(B, 1, device=device, dtype=torch.long),
            "word_hi": word_hi,
            "word_lo": word_lo,
            "in_ptr": torch.zeros(B, NUM_IN_REGS, device=device, dtype=torch.float32),
            "exec_step": torch.zeros(B, 8, device=device, dtype=torch.float32),
            "last_op": torch.zeros(B, NUM_OPS, device=device, dtype=torch.float32),
            "last_dst": torch.zeros(B, NUM_WRITABLE_REGS, device=device, dtype=torch.float32),
            "read_d": read_d,
            "read_s": read_s,
            "read_ptr": torch.zeros(B, self.n_digits, device=device, dtype=torch.float32),
            "read_phase": read_phase,
            "read_done": torch.zeros(B, 1, device=device, dtype=torch.float32),
            "stack_active": torch.zeros(B, 1, device=device, dtype=torch.float32),
            "word_active": torch.zeros(B, 1, device=device, dtype=torch.float32),
        }

    def _reset_state_rows(self, st: dict[str, torch.Tensor], reset_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        if not reset_mask.any():
            return st
        B = reset_mask.size(0)
        fresh = self.init_state(B, reset_mask.device)
        return {k: torch.where(reset_mask.view(B, *([1] * (v.ndim - 1))), fresh[k], v) for k, v in st.items()}

    @staticmethod
    def _extract_ctx(st: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat(
            [
                st["in_ptr"], st["exec_step"], st["last_op"], st["last_dst"],
                st["read_phase"], st["read_done"], st["stack_active"], st["word_active"],
            ],
            dim=-1,
        )

    def _stack_reduce_rows(
        self,
        idx_red: torch.Tensor,
        mem_d: torch.Tensor,
        mem_s: torch.Tensor,
        val_depth: torch.Tensor,
        op_st: torch.Tensor,
        op_depth: torch.Tensor,
    ) -> None:
        if idx_red.numel() == 0:
            return
        ok_m = (val_depth[idx_red, 0] >= 2) & (op_depth[idx_red, 0] >= 1)
        idx_ok = idx_red[ok_m]
        if idx_ok.numel() == 0:
            return
        op_top = op_st[idx_ok, 0].argmax(dim=-1)
        is_bin = op_top < NUM_OPS
        idx_bin = idx_ok[is_bin]
        if idx_bin.numel() == 0:
            return
        D_res, S_res = self.alu.execute_batch(
            op_top[is_bin], mem_d[idx_bin, 1], mem_s[idx_bin, 1], mem_d[idx_bin, 0], mem_s[idx_bin, 0]
        )
        vd_pop = torch.einsum("ij,bjlk->bilk", self.W_stack_pop, mem_d.index_select(0, idx_bin))
        vs_pop = torch.einsum("ij,bjk->bik", self.W_stack_pop, mem_s.index_select(0, idx_bin))
        vd_pop[:, 0], vs_pop[:, 0] = D_res, S_res
        mem_d.index_copy_(0, idx_bin, vd_pop)
        mem_s.index_copy_(0, idx_bin, vs_pop)
        val_depth[idx_bin, 0] -= 1

        ost_pop = torch.einsum("ij,bjk->bik", self.W_stack_pop, op_st.index_select(0, idx_bin))
        op_st.index_copy_(0, idx_bin, ost_pop)
        op_depth[idx_bin, 0] -= 1

    def _apply_word_primitive(
        self, hi: torch.Tensor, lo: torch.Tensor, wop_ids: torch.Tensor, dig_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        new_hi, new_lo = hi.clone(), lo.clone()
        idx_add = torch.nonzero(wop_ids < 4, as_tuple=False).squeeze(-1)
        if idx_add.numel() > 0:
            delta = self.WORD_DELTA_TABLE[wop_ids[idx_add], dig_ids[idx_add].clamp(0, 9)]
            new_lo.index_copy_(0, idx_add, self.alu.ripple_add(new_lo.index_select(0, idx_add), delta))

        idx_h = torch.nonzero(wop_ids == WOP_HUNDRED, as_tuple=False).squeeze(-1)
        if idx_h.numel() > 0:
            lo_h = new_lo.index_select(0, idx_h)
            iz = self.alu._is_zero_mag(lo_h).unsqueeze(-1)
            base_h = iz * self.ONE_D.unsqueeze(0).expand_as(lo_h) + (1.0 - iz) * lo_h
            new_lo.index_copy_(0, idx_h, self.alu.shift_left_k(base_h, 2))

        for w_code, k_shift in ((WOP_THOUSAND, 3), (WOP_MILLION, 6), (WOP_BILLION, 9)):
            idx_s = torch.nonzero(wop_ids == w_code, as_tuple=False).squeeze(-1)
            if idx_s.numel() > 0:
                lo_s, hi_s = new_lo.index_select(0, idx_s), new_hi.index_select(0, idx_s)
                iz = self.alu._is_zero_mag(lo_s).unsqueeze(-1)
                base_s = iz * self.ONE_D.unsqueeze(0).expand_as(lo_s) + (1.0 - iz) * lo_s
                new_hi.index_copy_(0, idx_s, self.alu.ripple_add(hi_s, self.alu.shift_left_k(base_s, k_shift)))
                new_lo.index_copy_(0, idx_s, self.alu._zero_reg(idx_s.numel(), torch.float32))

        return new_hi, new_lo, self.alu.ripple_add(new_hi, new_lo)

    @torch.amp.autocast("cuda", enabled=False)
    def _apply_micro_ops(
        self,
        st: dict[str, torch.Tensor],
        mode: torch.Tensor,
        digit: torch.Tensor,
        op: torch.Tensor,
        src1: torch.Tensor,
        src2: torch.Tensor,
        dst: torch.Tensor,
        sop: torch.Tensor,
        wop: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        B = mode.size(0)
        dev = mode.device
        if wop is None:
            wop = torch.zeros_like(mode)
        mem_d, mem_s = st["mem_d"].clone(), st["mem_s"].clone()
        val_depth, op_st, op_depth = st["val_depth"].clone(), st["op_st"].clone(), st["op_depth"].clone()
        word_hi, word_lo = st["word_hi"].clone(), st["word_lo"].clone()
        in_ptr, exec_step = st["in_ptr"].clone(), st["exec_step"].clone()
        last_op, last_dst = st["last_op"].clone(), st["last_dst"].clone()
        read_d, read_s, read_ptr = st["read_d"].clone(), st["read_s"].clone(), st["read_ptr"].clone()
        read_phase, read_done = st["read_phase"].clone(), st["read_done"].clone()
        stack_active, word_active = st["stack_active"].clone(), st["word_active"].clone()
        read_sym = torch.zeros(B, NUM_READ_SYMS, device=dev, dtype=torch.float32)

        def _advance_in_ptr(idx_rows: torch.Tensor) -> torch.Tensor:
            cur_p = in_ptr.index_select(0, idx_rows)
            has_any = cur_p.sum(dim=-1, keepdim=True) > 0.5
            r0 = torch.zeros_like(cur_p)
            r0[:, 0] = 1.0
            nxt_p = torch.where(has_any, cur_p @ self.W_shift_8.t(), r0)
            in_ptr.index_copy_(0, idx_rows, nxt_p)
            return nxt_p.argmax(dim=-1)

        def _prime_read(idx_rows: torch.Tensor, rd: torch.Tensor, rs: torch.Tensor) -> None:
            read_d.index_copy_(0, idx_rows, rd)
            read_s.index_copy_(0, idx_rows, rs)
            read_ptr.index_copy_(0, idx_rows, self.alu.prime_readout_ptr(rd))
            ph2 = torch.zeros(idx_rows.numel(), 3, device=dev, dtype=torch.float32)
            ph2[:, 2] = 1.0
            read_phase.index_copy_(0, idx_rows, ph2)
            read_done[idx_rows] = 0.0
            sym_r = torch.zeros(idx_rows.numel(), NUM_READ_SYMS, device=dev, dtype=torch.float32)
            sym_r[:, SYM_POS_SPACE] = rs[:, 0]
            sym_r[:, SYM_NEG_MINUS] = rs[:, 1]
            read_sym.index_copy_(0, idx_rows, sym_r)

        idx_pn = torch.nonzero(mode == MODE_PUSH_NEW, as_tuple=False).squeeze(-1)
        if idx_pn.numel() > 0:
            r_slot = _advance_in_ptr(idx_pn)
            dig_oh = F.one_hot(digit.index_select(0, idx_pn).clamp(0, 9), num_classes=10).float()
            fresh_d = self.alu._zero_reg(idx_pn.numel(), torch.float32)
            fresh_d[:, 0, :] = dig_oh
            mem_d[idx_pn, r_slot] = fresh_d
            mem_s[idx_pn, r_slot] = self.alu.POS_S.unsqueeze(0).expand(idx_pn.numel(), -1)
            word_active[idx_pn, 0] = 0.0

        idx_ps = torch.nonzero(mode == MODE_PUSH_SAME, as_tuple=False).squeeze(-1)
        if idx_ps.numel() > 0:
            r_slot = in_ptr.index_select(0, idx_ps).argmax(dim=-1)
            dig_oh = F.one_hot(digit.index_select(0, idx_ps).clamp(0, 9), num_classes=10).float()
            mem_d[idx_ps, r_slot] = self.alu.shift_left_push(mem_d[idx_ps, r_slot], dig_oh)

        idx_ex = torch.nonzero((mode == MODE_EXEC_SILENT) | (mode == MODE_EXEC_READ), as_tuple=False).squeeze(-1)
        if idx_ex.numel() > 0:
            op_k = op.index_select(0, idx_ex).clamp(0, NUM_OPS - 1)
            s1_k = src1.index_select(0, idx_ex).clamp(0, NUM_SLOTS - 1)
            s2_k = src2.index_select(0, idx_ex).clamp(0, NUM_SLOTS - 1)
            ds_k = dst.index_select(0, idx_ex).clamp(0, NUM_WRITABLE_REGS - 1)
            D_res, S_res = self.alu.execute_batch(
                op_k, mem_d[idx_ex, s1_k], mem_s[idx_ex, s1_k], mem_d[idx_ex, s2_k], mem_s[idx_ex, s2_k]
            )
            mem_d[idx_ex, ds_k], mem_s[idx_ex, ds_k] = D_res, S_res
            word_active[idx_ex, 0] = 0.0

            cur_es = exec_step.index_select(0, idx_ex)
            has_es = cur_es.sum(dim=-1, keepdim=True) > 0.5
            e0 = torch.zeros_like(cur_es)
            e0[:, 0] = 1.0
            exec_step.index_copy_(0, idx_ex, torch.where(has_es, cur_es @ self.W_shift_8.t(), e0))
            last_op.index_copy_(0, idx_ex, F.one_hot(op_k, num_classes=NUM_OPS).float())
            last_dst.index_copy_(0, idx_ex, F.one_hot(ds_k, num_classes=NUM_WRITABLE_REGS).float())

            idx_er = torch.nonzero(mode == MODE_EXEC_READ, as_tuple=False).squeeze(-1)
            if idx_er.numel() > 0:
                er_dst = dst.index_select(0, idx_er).clamp(0, NUM_WRITABLE_REGS - 1)
                _prime_read(idx_er, mem_d[idx_er, er_dst], mem_s[idx_er, er_dst])

        idx_sn = torch.nonzero(mode == MODE_STACK_DIG_NEW, as_tuple=False).squeeze(-1)
        if idx_sn.numel() > 0:
            vd_sh = torch.einsum("ij,bjlk->bilk", self.W_stack_push, mem_d.index_select(0, idx_sn))
            vs_sh = torch.einsum("ij,bjk->bik", self.W_stack_push, mem_s.index_select(0, idx_sn))
            dig_oh = F.one_hot(digit.index_select(0, idx_sn).clamp(0, 9), num_classes=10).float()
            fresh_d = self.alu._zero_reg(idx_sn.numel(), torch.float32)
            fresh_d[:, 0, :] = dig_oh
            vd_sh[:, 0], vs_sh[:, 0] = fresh_d, self.alu.POS_S.unsqueeze(0).expand(idx_sn.numel(), -1)
            mem_d.index_copy_(0, idx_sn, vd_sh)
            mem_s.index_copy_(0, idx_sn, vs_sh)
            val_depth[idx_sn, 0] = (val_depth[idx_sn, 0] + 1).clamp(max=STACK_DEPTH)
            stack_active[idx_sn, 0] = 1.0
            word_active[idx_sn, 0] = 0.0

        idx_ss = torch.nonzero(mode == MODE_STACK_DIG_SAME, as_tuple=False).squeeze(-1)
        if idx_ss.numel() > 0:
            dig_oh = F.one_hot(digit.index_select(0, idx_ss).clamp(0, 9), num_classes=10).float()
            mem_d[idx_ss, 0] = self.alu.shift_left_push(mem_d[idx_ss, 0], dig_oh)
            stack_active[idx_ss, 0] = 1.0

        idx_so = torch.nonzero(mode == MODE_STACK_OP, as_tuple=False).squeeze(-1)
        if idx_so.numel() > 0:
            sop_k = sop.index_select(0, idx_so).clamp(0, NUM_STACK_OPS - 1)
            word_active[idx_so, 0] = 0.0

            idx_lp = idx_so[sop_k == SOP_LPAREN]
            if idx_lp.numel() > 0:
                ost_sh = torch.einsum("ij,bjk->bik", self.W_stack_push, op_st.index_select(0, idx_lp))
                ost_sh[:, 0] = 0.0
                ost_sh[:, 0, SOP_LPAREN] = 1.0
                op_st.index_copy_(0, idx_lp, ost_sh)
                op_depth[idx_lp, 0] = (op_depth[idx_lp, 0] + 1).clamp(max=STACK_DEPTH)
                stack_active[idx_lp, 0] = 1.0

            is_bin_s = sop_k < NUM_OPS
            idx_bo = idx_so[is_bin_s]
            if idx_bo.numel() > 0:
                bo_ids = sop_k[is_bin_s]
                in_prec = self.alu.OP_PREC.index_select(0, bo_ids)
                for _ in range(STACK_DEPTH):
                    top_prec = (op_st[idx_bo, 0] * self.alu.OP_PREC).sum(dim=-1)
                    need_red = (
                        (op_depth[idx_bo, 0] > 0)
                        & (val_depth[idx_bo, 0] >= 2)
                        & (top_prec >= in_prec - 0.1)
                        & (top_prec > 0.5)
                    )
                    if not need_red.any():
                        break
                    self._stack_reduce_rows(idx_bo[need_red], mem_d, mem_s, val_depth, op_st, op_depth)
                ost_sh = torch.einsum("ij,bjk->bik", self.W_stack_push, op_st.index_select(0, idx_bo))
                ost_sh[:, 0] = F.one_hot(bo_ids, num_classes=6).float()
                op_st.index_copy_(0, idx_bo, ost_sh)
                op_depth[idx_bo, 0] = (op_depth[idx_bo, 0] + 1).clamp(max=STACK_DEPTH)

            idx_rp = idx_so[sop_k == SOP_RPAREN]
            if idx_rp.numel() > 0:
                for _ in range(STACK_DEPTH):
                    is_top_lp = op_st[idx_rp, 0, SOP_LPAREN] > 0.5
                    need_red = (op_depth[idx_rp, 0] > 0) & (val_depth[idx_rp, 0] >= 2) & (~is_top_lp)
                    if not need_red.any():
                        break
                    self._stack_reduce_rows(idx_rp[need_red], mem_d, mem_s, val_depth, op_st, op_depth)
                idx_pop_lp = idx_rp[(op_depth[idx_rp, 0] > 0) & (op_st[idx_rp, 0, SOP_LPAREN] > 0.5)]
                if idx_pop_lp.numel() > 0:
                    op_st.index_copy_(0, idx_pop_lp, torch.einsum("ij,bjk->bik", self.W_stack_pop, op_st.index_select(0, idx_pop_lp)))
                    op_depth[idx_pop_lp, 0] -= 1

            idx_fl = idx_so[(sop_k == SOP_FLUSH_READ) & (val_depth[idx_so, 0] > 0)]
            if idx_fl.numel() > 0:
                for _ in range(STACK_DEPTH):
                    has_op = (op_depth[idx_fl, 0] > 0) & (val_depth[idx_fl, 0] >= 2)
                    if not has_op.any():
                        break
                    is_lp = has_op & (op_st[idx_fl, 0, SOP_LPAREN] > 0.5)
                    if is_lp.any():
                        ilp = idx_fl[is_lp]
                        op_st.index_copy_(0, ilp, torch.einsum("ij,bjk->bik", self.W_stack_pop, op_st.index_select(0, ilp)))
                        op_depth[ilp, 0] -= 1
                    red_m = has_op & (~is_lp)
                    if red_m.any():
                        self._stack_reduce_rows(idx_fl[red_m], mem_d, mem_s, val_depth, op_st, op_depth)
                _prime_read(idx_fl, mem_d[idx_fl, 0], mem_s[idx_fl, 0])

            idx_cl = idx_so[sop_k == SOP_CLEAR]
            if idx_cl.numel() > 0:
                val_depth[idx_cl, 0] = 0
                op_depth[idx_cl, 0] = 0
                stack_active[idx_cl, 0] = 0.0
                word_active[idx_cl, 0] = 0.0
                word_hi.index_copy_(0, idx_cl, self.alu._zero_reg(idx_cl.numel(), torch.float32))
                word_lo.index_copy_(0, idx_cl, self.alu._zero_reg(idx_cl.numel(), torch.float32))

        for wm, is_stack, is_new in (
            (MODE_WORD_REG_NEW, False, True),
            (MODE_WORD_REG_CONT, False, False),
            (MODE_WORD_STACK_NEW, True, True),
            (MODE_WORD_STACK_CONT, True, False),
        ):
            idx_w = torch.nonzero(mode == wm, as_tuple=False).squeeze(-1)
            if idx_w.numel() == 0:
                continue
            hi_in = self.alu._zero_reg(idx_w.numel(), torch.float32) if is_new else word_hi.index_select(0, idx_w)
            lo_in = self.alu._zero_reg(idx_w.numel(), torch.float32) if is_new else word_lo.index_select(0, idx_w)
            nh, nl, vd = self._apply_word_primitive(
                hi_in,
                lo_in,
                wop.index_select(0, idx_w).clamp(0, NUM_WORD_OPS - 1),
                digit.index_select(0, idx_w).clamp(0, 9),
            )
            word_hi.index_copy_(0, idx_w, nh)
            word_lo.index_copy_(0, idx_w, nl)
            pos_s = self.alu.POS_S.unsqueeze(0).expand(idx_w.numel(), -1)
            if is_stack:
                if is_new:
                    vd_sh = torch.einsum("ij,bjlk->bilk", self.W_stack_push, mem_d.index_select(0, idx_w))
                    vs_sh = torch.einsum("ij,bjk->bik", self.W_stack_push, mem_s.index_select(0, idx_w))
                    vd_sh[:, 0], vs_sh[:, 0] = vd, pos_s
                    mem_d.index_copy_(0, idx_w, vd_sh)
                    mem_s.index_copy_(0, idx_w, vs_sh)
                    val_depth[idx_w, 0] = (val_depth[idx_w, 0] + 1).clamp(max=STACK_DEPTH)
                else:
                    mem_d[idx_w, 0], mem_s[idx_w, 0] = vd, pos_s
                stack_active[idx_w, 0] = 1.0
            else:
                r_slot = _advance_in_ptr(idx_w) if is_new else in_ptr.index_select(0, idx_w).argmax(dim=-1)
                mem_d[idx_w, r_slot], mem_s[idx_w, r_slot] = vd, pos_s
            word_active[idx_w, 0] = 1.0

        idx_rn = torch.nonzero(mode == MODE_READ_NEXT, as_tuple=False).squeeze(-1)
        if idx_rn.numel() > 0:
            rp, rd = read_ptr.index_select(0, idx_rn), read_d.index_select(0, idx_rn)
            active = rp.sum(dim=-1, keepdim=True) > 0.5
            dig_vec = torch.einsum("bl,blk->bk", rp, rd)
            sym_rn = torch.zeros(idx_rn.numel(), NUM_READ_SYMS, device=dev, dtype=torch.float32)
            sym_rn[:, :10] = dig_vec * active.float()
            sym_rn[:, SYM_DONE] = (~active).float().squeeze(-1)
            read_sym.index_copy_(0, idx_rn, sym_rn)

            nxt_rp = rp @ self.alu.W_shift_r.t()
            read_ptr.index_copy_(0, idx_rn, nxt_rp)
            now_done = (nxt_rp.sum(dim=-1, keepdim=True) < 0.5) & active
            already_done = ~active
            read_done[idx_rn] = (now_done | already_done).float()
            ph_cur = read_phase.index_select(0, idx_rn)
            ph_idle = torch.zeros_like(ph_cur)
            ph_idle[:, 0] = 1.0
            read_phase.index_copy_(0, idx_rn, torch.where(already_done, ph_idle, ph_cur))

        new_st = {
            "mem_d": mem_d, "mem_s": mem_s, "val_depth": val_depth, "op_st": op_st, "op_depth": op_depth,
            "word_hi": word_hi, "word_lo": word_lo, "in_ptr": in_ptr, "exec_step": exec_step,
            "last_op": last_op, "last_dst": last_dst, "read_d": read_d, "read_s": read_s,
            "read_ptr": read_ptr, "read_phase": read_phase, "read_done": read_done,
            "stack_active": stack_active, "word_active": word_active,
        }
        return new_st, read_sym

    def _project_output(
        self,
        mode_lg: torch.Tensor,
        sop_lg: torch.Tensor,
        ctx_after: torch.Tensor,
        read_sym: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Exact MoE gating matching `src/alu_expert.cpp` lines 713-728."""
        p_m = torch.softmax(mode_lg.float(), dim=-1)
        p_fl = torch.softmax(sop_lg.float(), dim=-1)[..., SOP_FLUSH_READ]
        g_read = (p_m[..., MODE_EXEC_READ] + p_m[..., MODE_READ_NEXT] + p_m[..., MODE_STACK_OP] * p_fl).unsqueeze(-1)
        state_active = (ctx_after[..., :8].sum(dim=-1) + ctx_after[..., 37] + ctx_after[..., 35]).clamp(0.0, 1.0).unsqueeze(-1)
        g_ctx = torch.maximum(state_active, (1.0 - p_m[..., MODE_NOP]).unsqueeze(-1))
        return (
            g_ctx.to(dtype=dtype) * self.ctx_out_proj(ctx_after.to(dtype=dtype))
            + g_read.to(dtype=dtype) * self.read_out_proj(read_sym.to(dtype=dtype))
        )

    def forward_train(
        self,
        h: torch.Tensor,
        reset_mask: torch.Tensor | None,
        calc_targets: dict[str, torch.Tensor],
        detach_router: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev, dt = h.device, h.dtype
        t_mode, t_dig = calc_targets["mode"], calc_targets["digit"]
        t_op, t_s1, t_s2, t_ds = calc_targets["op"], calc_targets["src1"], calc_targets["src2"], calc_targets["dst"]
        t_sop, t_wop = calc_targets["sop"], calc_targets["wop"]
        ctx_before, ctx_after, read_sym = calc_targets["ctx_before"], calc_targets["ctx_after"], calc_targets["read_sym"]

        h_r = h.detach() if detach_router else h
        mode_lg, dig_lg, op_lg, s1_lg, s2_lg, ds_lg, sop_lg, wop_lg = self.router(h_r, ctx_before)

        l_mode = F.cross_entropy(mode_lg.float().reshape(-1, NUM_MODES), t_mode.reshape(-1), ignore_index=-100)
        l_dig = F.cross_entropy(dig_lg.float().reshape(-1, 10), t_dig.reshape(-1), ignore_index=-100) if (t_dig >= 0).any() else torch.zeros((), device=dev)
        l_sop = F.cross_entropy(sop_lg.float().reshape(-1, NUM_STACK_OPS), t_sop.reshape(-1), ignore_index=-100) if (t_sop >= 0).any() else torch.zeros((), device=dev)
        l_wop = F.cross_entropy(wop_lg.float().reshape(-1, NUM_WORD_OPS), t_wop.reshape(-1), ignore_index=-100) if (t_wop >= 0).any() else torch.zeros((), device=dev)
        if (t_op >= 0).any():
            l_op = F.cross_entropy(op_lg.float().reshape(-1, NUM_OPS), t_op.reshape(-1), ignore_index=-100)
            l_s1 = F.cross_entropy(s1_lg.float().reshape(-1, NUM_SLOTS), t_s1.reshape(-1), ignore_index=-100)
            l_s2 = F.cross_entropy(s2_lg.float().reshape(-1, NUM_SLOTS), t_s2.reshape(-1), ignore_index=-100)
            l_ds = F.cross_entropy(ds_lg.float().reshape(-1, NUM_WRITABLE_REGS), t_ds.reshape(-1), ignore_index=-100)
        else:
            l_op = l_s1 = l_s2 = l_ds = torch.zeros((), device=dev)

        aux_loss = l_mode + 0.70 * l_dig + l_sop + l_wop + l_op + l_s1 + l_s2 + 0.70 * l_ds
        delta = self._project_output(mode_lg, sop_lg, ctx_after, read_sym, dt)
        return delta, aux_loss

    @torch.no_grad()
    def step(
        self,
        h_t: torch.Tensor,
        calc_state: dict[str, torch.Tensor] | None,
        reset_mask: torch.Tensor | None = None,
        trace_log: list[dict[str, Any]] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B = h_t.size(0)
        dev, dt = h_t.device, h_t.dtype
        st = self.init_state(B, dev) if calc_state is None else calc_state
        if reset_mask is not None and reset_mask.any():
            st = self._reset_state_rows(st, reset_mask)

        ctx_before = self._extract_ctx(st)
        mode_lg, dig_lg, op_lg, s1_lg, s2_lg, ds_lg, sop_lg, wop_lg = self.router(h_t, ctx_before)

        mode_p = mode_lg.argmax(dim=-1)
        sop_p = sop_lg.argmax(dim=-1)
        empty_flush = (mode_p == MODE_STACK_OP) & (sop_p == SOP_FLUSH_READ) & (st["val_depth"][:, 0] <= 0)
        eff_mode_p = torch.where(empty_flush, torch.full_like(mode_p, MODE_NOP), mode_p)

        if (eff_mode_p != MODE_NOP).any():
            dig_p, op_p = dig_lg.argmax(dim=-1), op_lg.argmax(dim=-1)
            s1_p, s2_p, ds_p = s1_lg.argmax(dim=-1), s2_lg.argmax(dim=-1), ds_lg.argmax(dim=-1)
            wop_p = wop_lg.argmax(dim=-1)
            st, sym_t = self._apply_micro_ops(st, eff_mode_p, dig_p, op_p, s1_p, s2_p, ds_p, sop_p, wop_p)
            if trace_log is not None and B == 1:
                m0 = int(eff_mode_p[0].item())
                op_names = ["+", "-", "*", "/", "%"]
                if m0 in (MODE_EXEC_SILENT, MODE_EXEC_READ):
                    dst_r = int(ds_p[0].item())
                    val = reg_tensors_to_int(st["mem_d"][0, dst_r], st["mem_s"][0, dst_r])
                    trace_log.append({
                        "mode": "EXEC_READ" if m0 == MODE_EXEC_READ else "EXEC_SILENT",
                        "expr": f"M{dst_r} = M{int(s1_p[0].item())} {op_names[int(op_p[0].item())]} M{int(s2_p[0].item())}",
                        "val": val,
                    })
                elif m0 == MODE_STACK_OP and int(sop_p[0].item()) == SOP_FLUSH_READ:
                    val = reg_tensors_to_int(st["mem_d"][0, 0], st["mem_s"][0, 0])
                    trace_log.append({"mode": "STACK_FLUSH", "expr": "M[0] (Shunting-Yard)", "val": val})
        else:
            sym_t = torch.zeros(B, NUM_READ_SYMS, device=dev, dtype=torch.float32)

        ctx_after = self._extract_ctx(st)
        delta = self._project_output(mode_lg, sop_lg, ctx_after, sym_t, dt)
        if empty_flush.any():
            delta = torch.where(empty_flush.unsqueeze(-1), torch.zeros_like(delta), delta)
        return delta, st


def rms_match_expert_out(base_x: torch.Tensor, exp_out: torch.Tensor) -> torch.Tensor:
    """Exact RMS-equivariant injection matching `src/model.cpp` lines 1630-1636."""
    x_rms = base_x.float().pow(2).mean(dim=-1, keepdim=True).sqrt()
    scale = (x_rms / 3.2).clamp(min=1.0, max=8.0).to(dtype=exp_out.dtype)
    return exp_out * scale


def default_calc_layer(cfg: DiceZeroConfig) -> int:
    """Canonical Coda Layer-k for CalcExpert (runs ONCE per token regardless of R=1,2,3!)."""
    if cfg.loop_iters > 1 and cfg.loop_coda_layers >= 1:
        # First Coda layer `c_start` (when coda >= 2, gives trailing Coda block(s) after CalcExpert!)
        return cfg.n_layers - cfg.loop_coda_layers
    return max(0, cfg.n_layers - 2)


# ---------------------------------------------------------------------------
# 4. Frozen-Backbone Wrapper (`DiceZeroWithCalcExpert`) — Zero `model.py` Edits!
# ---------------------------------------------------------------------------


class DiceZeroWithCalcExpert(nn.Module):
    """Wraps a frozen `DiceZeroModel` with a Coda Layer-k `CalcExpert` matching `src/model.cpp` bit-exact."""

    def __init__(self, backbone: DiceZeroModel, calc_expert: CalcExpert, calc_layer: int):
        super().__init__()
        self.backbone = backbone
        self.calc_expert = calc_expert
        self.calc_layer = int(calc_layer)
        assert 0 <= self.calc_layer < backbone.cfg.n_layers
        if backbone.is_looped:
            assert self.calc_layer >= backbone.c_start, (
                f"Looped Dice-Zero requires CalcExpert in Coda layer >= {backbone.c_start}, got {self.calc_layer}"
            )

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        for n, p in self.calc_expert.named_parameters():
            p.requires_grad_(".alu." not in n and not n.startswith("alu."))

    def forward_frozen_backbone_train(
        self,
        x_ids: torch.Tensor,
        calc_targets: dict[str, torch.Tensor],
        y_lm: torch.Tensor,
        num_loops: int = 0,
        amp_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        10x-Fast Frozen-Backbone Forward:
          - Prelude + R x Core + Coda[..k-1] + Block[k].cell/norm2/ffn run under `torch.no_grad()`
          - ONLY Layer-k `CalcExpert` + remaining Coda[k+1..] activations + sparse `lm_head` build autograd graph!
          - Guarantees literal 0.0000 backbone weight drift!
        """
        m = self.backbone
        cfg = m.cfg
        if m._resolved_backend is None:
            m._resolved_backend = resolve_backend(cfg.kernel_backend)
        bk = m._resolved_backend
        doc_ids, reset_mask = m._compute_doc_masks(x_ids, isolate_docs=True)
        conv_masks = _precompute_conv_masks(doc_ids, cfg.conv_kernel)
        cu_seqlens = precompute_fla_cu_seqlens(reset_mask) if bk == "fla_dplr" else None
        blk_reset = None if bk == "fla_dplr" else reset_mask
        R = num_loops if num_loops > 0 else cfg.loop_iters
        use_amp = x_ids.is_cuda

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                h = m.tok_emb(x_ids)
                v_first: torch.Tensor | None = None
                if m.is_looped:
                    for i in range(m.p_end):
                        h, v_first = m.blocks[i](
                            h, doc_ids=doc_ids, reset_mask=blk_reset, v_first=v_first,
                            backend=bk, conv_masks=conv_masks, cu_seqlens=cu_seqlens,
                        )
                    x_pre_norm = m.loop_pre_norm(h) if cfg.loop_inject_mode != "none" else None
                    for r in range(R):
                        h = m._apply_loop_inject(h, x_pre_norm, r)
                        for i in range(m.p_end, m.c_start):
                            h, v_first = m.blocks[i](
                                h, doc_ids=doc_ids, reset_mask=blk_reset, v_first=v_first,
                                backend=bk, conv_masks=conv_masks, cu_seqlens=cu_seqlens,
                            )
                    for i in range(m.c_start, self.calc_layer):
                        h, v_first = m.blocks[i](
                            h, doc_ids=doc_ids, reset_mask=blk_reset, v_first=v_first,
                            backend=bk, conv_masks=conv_masks, cu_seqlens=cu_seqlens,
                        )
                else:
                    for i in range(self.calc_layer):
                        h, v_first = m.blocks[i](
                            h, doc_ids=doc_ids, reset_mask=blk_reset, v_first=v_first,
                            backend=bk, conv_masks=conv_masks, cu_seqlens=cu_seqlens,
                        )

                blk_k = m.blocks[self.calc_layer]
                rec_out, v_first = blk_k.cell(
                    blk_k.norm1(h), doc_ids=doc_ids, reset_mask=blk_reset, v_first=v_first,
                    backend=bk, conv_masks=conv_masks, cu_seqlens=cu_seqlens,
                )
                h_pre_ffn = (h + rec_out).detach()
                h_ffn = blk_k.norm2(h_pre_ffn).detach()
                ffn_delta = blk_k.ffn(h_ffn).detach()
                base_x = (h_pre_ffn + ffn_delta).detach()
                vf_det = v_first.detach() if v_first is not None else None

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            calc_out, router_loss = self.calc_expert.forward_train(
                h_ffn, reset_mask, calc_targets, detach_router=True
            )
            cur = base_x + rms_match_expert_out(base_x, calc_out)
            vf = vf_det
            for i in range(self.calc_layer + 1, cfg.n_layers):
                cur, vf = m.blocks[i](
                    cur, doc_ids=doc_ids, reset_mask=blk_reset, v_first=vf,
                    backend=bk, conv_masks=conv_masks, cu_seqlens=cu_seqlens,
                )
            cur_n = m.norm_f(cur)
            sup_mask = y_lm != -100
            if sup_mask.any():
                logits_sup = F.linear(cur_n[sup_mask], m.lm_head_weight().to(cur_n.dtype)).float()
                lm_loss = F.cross_entropy(logits_sup, y_lm[sup_mask])
            else:
                lm_loss = cur_n.sum() * 0.0

        return lm_loss, router_loss

    @torch.no_grad()
    def init_state(self, batch_size: int, device: torch.device, num_loops: int = 0) -> dict[str, Any]:
        st = self.backbone.init_state(batch_size, device, num_loops=num_loops)
        st["calc"] = self.calc_expert.init_state(batch_size, device)
        return st

    @torch.no_grad()
    def step(
        self,
        token_ids: torch.Tensor,
        state: dict[str, Any],
        isolate_docs: bool = True,
        num_loops: int = 0,
        trace_log: list[dict[str, Any]] | None = None,
        capture_hook: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Exact `B`-batched token step matching `src/model.cpp::step` + `block_step` bit-for-bit."""
        m = self.backbone
        cfg = m.cfg
        reset = state["prev_eos"] if isolate_docs else None
        x = m.tok_emb(token_ids)
        v_first: torch.Tensor | None = None
        layers = state["layers"]

        def _step_blk(blk_idx: int, slot: int, cur_x: torch.Tensor, cur_vf: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
            blk = m.blocks[blk_idx]
            if blk_idx != self.calc_layer:
                return blk.step(cur_x, layers[slot], reset, cur_vf)
            h1 = blk.norm1(cur_x)
            rec_out, vf_out = blk.cell.step(h1, layers[slot], reset, cur_vf)
            cur_x = cur_x + rec_out
            h2 = blk.norm2(cur_x)
            ffn_delta = blk.ffn(h2)
            base_x = cur_x + ffn_delta
            if capture_hook is not None:
                capture_hook["h2"] = h2.detach()
                capture_hook["base_x"] = base_x.detach()
                capture_hook["v_first"] = vf_out.detach() if vf_out is not None else None
            ed, state["calc"] = self.calc_expert.step(h2, state["calc"], reset_mask=reset, trace_log=trace_log)
            cur_x = base_x + rms_match_expert_out(base_x, ed)
            return cur_x, vf_out

        if not m.is_looped:
            for i in range(cfg.n_layers):
                x, v_first = _step_blk(i, i, x, v_first)
        else:
            R = num_loops if num_loops > 0 else state.get("num_loops", cfg.loop_iters)
            slot = 0
            for i in range(m.p_end):
                x, v_first = _step_blk(i, slot, x, v_first)
                slot += 1
            x_pre_norm = m.loop_pre_norm(x) if cfg.loop_inject_mode != "none" else None
            for r in range(R):
                x = m._apply_loop_inject(x.unsqueeze(1), None if x_pre_norm is None else x_pre_norm.unsqueeze(1), r).squeeze(1)
                for i in range(m.p_end, m.c_start):
                    x, v_first = _step_blk(i, slot, x, v_first)
                    slot += 1
            for i in range(m.c_start, cfg.n_layers):
                x, v_first = _step_blk(i, slot, x, v_first)
                slot += 1

        state["prev_eos"] = token_ids == cfg.eos_id
        h = m.norm_f(x)
        return F.linear(h, m.lm_head_weight().to(h.dtype))


# ---------------------------------------------------------------------------
# 5. Self-Contained Causal Micro-Op Trace Compiler & SOP_CLEAR Data Packer
# ---------------------------------------------------------------------------

_DIGIT_CHARS = set("0123456789")
_SOP_MAP = {"+": SOP_ADD, "-": SOP_SUB, "*": SOP_MUL, "/": SOP_DIV, "%": SOP_MOD, "(": SOP_LPAREN, ")": SOP_RPAREN}
_PREC = {SOP_ADD: 1, SOP_SUB: 1, SOP_MUL: 2, SOP_DIV: 2, SOP_MOD: 2, SOP_LPAREN: 0}

_SIMPLE_WORD_MAP: dict[str, tuple[int, int]] = {
    "zero": (WOP_UNIT, 0), "one": (WOP_UNIT, 1), "two": (WOP_UNIT, 2), "three": (WOP_UNIT, 3),
    "four": (WOP_UNIT, 4), "five": (WOP_UNIT, 5), "six": (WOP_UNIT, 6), "seven": (WOP_UNIT, 7),
    "eight": (WOP_UNIT, 8), "nine": (WOP_UNIT, 9), "ten": (WOP_TEEN, 0), "eleven": (WOP_TEEN, 1),
    "twelve": (WOP_TEEN, 2), "thirteen": (WOP_TEEN, 3), "fifteen": (WOP_TEEN, 5), "seventeen": (WOP_TEEN, 7),
    "nineteen": (WOP_TEEN, 9), "twenty": (WOP_TEN, 2), "thirty": (WOP_TEN, 3), "forty": (WOP_TEN, 4),
    "fifty": (WOP_TEN, 5), "seventy": (WOP_TEN, 7), "ninety": (WOP_TEN, 9),
    "hundred": (WOP_HUNDRED, -100), "thousand": (WOP_THOUSAND, -100),
    "million": (WOP_MILLION, -100), "billion": (WOP_BILLION, -100),
}
_CAUSAL_SPLIT_WORD_MAP: dict[str, tuple[int, tuple[int, int], tuple[int, int]]] = {
    "fourteen": (4, (WOP_UNIT, 4), (WOP_TEEN, 0)),
    "sixteen": (3, (WOP_UNIT, 6), (WOP_TEEN, 0)),
    "sixty": (3, (WOP_UNIT, 6), (WOP_PROMOTE_TEN, 6)),
    "eighteen": (5, (WOP_UNIT, 8), (WOP_TEEN, 0)),
    "eighty": (5, (WOP_UNIT, 8), (WOP_PROMOTE_TEN, 8)),
}
_CAUSAL_WHOLE_FALLBACK: dict[str, tuple[int, int]] = {
    "fourteen": (WOP_TEEN, 4), "sixteen": (WOP_TEEN, 6), "sixty": (WOP_TEN, 6),
    "eighteen": (WOP_TEEN, 8), "eighty": (WOP_TEN, 8),
}
_ALL_NUM_WORDS = sorted(set(_SIMPLE_WORD_MAP) | set(_CAUSAL_SPLIT_WORD_MAP), key=len, reverse=True)
_WORD_OP_PATTERNS: list[tuple[str, int]] = [
    (r"\bmultiplied\s+by\b", SOP_MUL),
    (r"\bdivided\s+by\b", SOP_DIV),
    (r"\badded\s+to\b", SOP_ADD),
    (r"\btake\s+away\b", SOP_SUB),
    (r"\bmodulo\b", SOP_MOD),
    (r"\btimes\b", SOP_MUL),
    (r"\bminus\b", SOP_SUB),
    (r"\bplus\b", SOP_ADD),
    (r"\bmod\b", SOP_MOD),
]
_STACK_TOKEN_RE = re.compile(
    r"(?P<num>\d+)"
    r"|(?P<wop>" + "|".join(p for p, _ in _WORD_OP_PATTERNS) + r")"
    r"|(?P<wnum>\b(?:" + "|".join(_ALL_NUM_WORDS) + r")\b)"
    r"|(?P<sym>[+\-*/%()])",
    re.IGNORECASE,
)

_CHAT_NOP_NEGATIVES: list[str] = [
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\nHey! What are we working on today?<|im_end|>",
    "<|im_start|>system\nReasoning: low<|im_end|>\n<|im_start|>user\nWho are you?<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\nI'm Dice-Zero, a 100% pure-RNN reasoning model with constant O(1) memory.<|im_end|>",
    "<|im_start|>system\nReasoning: medium<|im_end|>\n<|im_start|>user\nWhat is a black hole?<|im_end|>\n<|im_start|>assistant\n<think>\nDefine black hole clearly.\n</think>\nA black hole is a region of spacetime where gravity is so strong that nothing, not even light, can escape.<|im_end|>",
    "<|im_start|>user\nExplain photosynthesis simply.<|im_end|>\n<|im_start|>assistant\nPhotosynthesis is how plants turn sunlight, water, and carbon dioxide into glucose and oxygen.<|im_end|>",
    "<|im_start|>user\nWhat happened in 1969?<|im_end|>\n<|im_start|>assistant\nIn July 1969, Apollo 11 landed the first humans on the Moon.<|im_end|>",
    "<|im_start|>user\nGive me 3 healthy snack ideas.<|im_end|>\n<|im_start|>assistant\n1. Apple slices with peanut butter. 2. Greek yogurt with berries. 3. A handful of almonds.<|im_end|>",
    "<|im_start|>user\nHow many continents are there?<|im_end|>\n<|im_start|>assistant\nThere are 7 continents on Earth: Africa, Antarctica, Asia, Europe, North America, Australia, and South America.<|im_end|>",
    # Non-integer / sqrt / float negatives -> keep CalcExpert strictly MODE_NOP!
    "<|im_start|>user\nwhats the sqrt of 17<|im_end|>\n<|im_start|>assistant\nSince 4 * 4 = 16 and 5 * 5 = 25, the square root of 17 is about 4.123.<|im_end|>",
    "<|im_start|>user\nwhat is the square root of 50?<|im_end|>\n<|im_start|>assistant\nThe square root of 50 is roughly 7.071.<|im_end|>",
    "<|im_start|>user\nwhat is pi to 4 decimal places?<|im_end|>\n<|im_start|>assistant\nPi to four decimal places is 3.1416.<|im_end|>",
    "<|im_start|>user\nwhats 3.14 times 2?<|im_end|>\n<|im_start|>assistant\n3.14 times 2 is 6.28.<|im_end|>",
    "<|im_start|>user\nwhat is sin of 90 degrees?<|im_end|>\n<|im_start|>assistant\nThe sine of 90 degrees is 1.<|im_end|>",
]

_PROSE_NOP_NEGATIVES: list[str] = [
    "Once upon a time, a little girl named Lily lived in a cozy house with her two playful cats. Every morning at seven o'clock, she walked down the sunny path to the park and fed three ducks by the pond.",
    "One bright afternoon, Sam found a shiny red ball under the big oak tree. He threw it five times to his puppy Max, who barked happily and brought it back every single time.",
    "Long ago in a quiet green valley, an old baker woke up at five in the morning to bake fresh bread. Four children stopped by his shop on their way to school, smelling the warm cinnamon rolls.",
    "Mia loved to paint pictures of the ocean with her blue and yellow watercolors. On Saturday she painted six little boats sailing across gentle waves while her brother read a book beside her.",
    "In a small village near the mountains, three friends built a wooden treehouse over the summer. They hung a lantern inside and told funny stories whenever the rain tapped softly on the roof.",
    "The brown squirrel gathered ten acorns near the garden fence and hid them carefully for winter. Soon the autumn leaves began to fall, covering the lawn in bright orange and gold.",
    "Tom and his sister Anna went to the beach with a blue bucket and a small shovel. They spent three hours building a grand sandcastle with four tall towers before the tide rolled in.",
    "In 1969, astronauts traveled across space to visit the Moon for the first time in human history. Millions of people watched on television as they took their first steps on the dusty lunar surface.",
    "Chapter 4 discusses how 12 regional stations reported 88 percent humidity during the autumn storm of 1994, prompting engineers to reinforce two coastal levees.",
    "Every Sunday, Noah helped his grandfather water the tomato plants and count the ripe red tomatoes. After an hour in the sunshine, they sat on the porch drinking cold lemonade.",
]

_CASUAL_PREFIXES = ("whats ", "what's ", "What's ", "What\u2019s ", "what is ", "What is ", "calculate ", "compute ", "")
_CONV_LEADS = ("That would be", "The answer is", "That's", "That equals", "It's", "The result is")


def _hf_encode(tok: HFTokenizer, text: str) -> list[int]:
    return list(tok.encode(text).ids)


def _hf_decode_one(tok: HFTokenizer, tid: int) -> str:
    return tok.decode([tid], skip_special_tokens=False)


def _get_special_ids(tok: HFTokenizer) -> tuple[int, int, int]:
    eos = tok.token_to_id("<|endoftext|>")
    ims = tok.token_to_id("<|im_start|>")
    ime = tok.token_to_id("<|im_end|>")
    return (
        int(eos) if eos is not None else 0,
        int(ims) if ims is not None else 1,
        int(ime) if ime is not None else 2,
    )


def _get_readout_tids(tok: HFTokenizer) -> tuple[int, int, list[int]]:
    sp = _hf_encode(tok, " ")
    ng = _hf_encode(tok, " -")
    assert len(sp) == 1, f"Expected single token for ' ', got {sp}"
    assert len(ng) == 1, f"Expected single token for ' -', got {ng}"
    digs: list[int] = []
    for d in range(10):
        di = _hf_encode(tok, str(d))
        assert len(di) == 1, f"Expected single token for digit {d}, got {di}"
        digs.append(di[0])
    return sp[0], ng[0], digs


def _apply_bin_int(op_id: int, a: int, b: int) -> int:
    if op_id == OP_ADD:
        return a + b
    if op_id == OP_SUB:
        return a - b
    if op_id == OP_MUL:
        return a * b
    if op_id == OP_DIV:
        return 0 if b == 0 else (abs(a) // abs(b)) * (-1 if (a < 0) ^ (b < 0) else 1)
    return 0 if b == 0 else (abs(a) % abs(b)) * (-1 if a < 0 else 1)


def _apply_word_int(hi: int, lo: int, wop: int, d: int) -> tuple[int, int, int]:
    if wop == WOP_UNIT:
        lo += d
    elif wop == WOP_TEEN:
        lo += 10 + d
    elif wop == WOP_TEN:
        lo += 10 * d
    elif wop == WOP_PROMOTE_TEN:
        lo += 9 * d
    elif wop == WOP_HUNDRED:
        lo = (1 if lo == 0 else lo) * 100
    elif wop == WOP_THOUSAND:
        hi += (1 if lo == 0 else lo) * 1000
        lo = 0
    elif wop == WOP_MILLION:
        hi += (1 if lo == 0 else lo) * 1_000_000
        lo = 0
    elif wop == WOP_BILLION:
        hi += (1 if lo == 0 else lo) * 1_000_000_000
        lo = 0
    return hi, lo, hi + lo


def _build_ctx_and_sym_arrays(
    ids: list[int],
    mode: list[int],
    op_arr: list[int],
    ds_arr: list[int],
    sop_arr: list[int],
    read_vals: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bit-exact precomputation of `(ctx_before, ctx_after, read_sym)` matching `CalcExpert._apply_micro_ops`."""
    T = len(ids)
    ctx_b = np.zeros((T, CTX_DIM), dtype=np.float32)
    ctx_a = np.zeros((T, CTX_DIM), dtype=np.float32)
    r_sym = np.zeros((T, NUM_READ_SYMS), dtype=np.float32)

    in_ptr_idx = -1
    exec_step_idx = -1
    last_op_idx = -1
    last_dst_idx = -1
    read_phase = 0
    read_done = 0.0
    stack_active = 0.0
    word_active = 0.0
    read_digs_msd: list[int] = []
    read_cursor = 0

    def _fill(arr: np.ndarray, row: int) -> None:
        if 0 <= in_ptr_idx < 8:
            arr[row, in_ptr_idx] = 1.0
        if 0 <= exec_step_idx < 8:
            arr[row, 8 + exec_step_idx] = 1.0
        if 0 <= last_op_idx < 5:
            arr[row, 16 + last_op_idx] = 1.0
        if 0 <= last_dst_idx < 12:
            arr[row, 21 + last_dst_idx] = 1.0
        arr[row, 33 + read_phase] = 1.0
        arr[row, 36] = read_done
        arr[row, 37] = stack_active
        arr[row, 38] = word_active

    for t in range(T):
        _fill(ctx_b, t)
        m = mode[t]
        if m == MODE_PUSH_NEW:
            in_ptr_idx = 0 if in_ptr_idx < 0 else min(7, in_ptr_idx + 1)
            word_active = 0.0
        elif m in (MODE_EXEC_SILENT, MODE_EXEC_READ):
            exec_step_idx = 0 if exec_step_idx < 0 else min(7, exec_step_idx + 1)
            last_op_idx = op_arr[t]
            last_dst_idx = ds_arr[t]
            word_active = 0.0
            if m == MODE_EXEC_READ:
                rv = read_vals[t]
                read_phase = 2
                read_done = 0.0
                r_sym[t, SYM_POS_SPACE if rv >= 0 else SYM_NEG_MINUS] = 1.0
                read_digs_msd = [int(ch) for ch in str(abs(rv))]
                read_cursor = 0
        elif m == MODE_STACK_DIG_NEW:
            stack_active = 1.0
            word_active = 0.0
        elif m == MODE_STACK_DIG_SAME:
            stack_active = 1.0
        elif m == MODE_STACK_OP:
            if sop_arr[t] == SOP_CLEAR:
                stack_active = 0.0
                word_active = 0.0
            else:
                stack_active = 1.0
                word_active = 0.0
                if sop_arr[t] == SOP_FLUSH_READ:
                    rv = read_vals[t]
                    read_phase = 2
                    read_done = 0.0
                    r_sym[t, SYM_POS_SPACE if rv >= 0 else SYM_NEG_MINUS] = 1.0
                    read_digs_msd = [int(ch) for ch in str(abs(rv))]
                    read_cursor = 0
        elif m == MODE_WORD_REG_NEW:
            in_ptr_idx = 0 if in_ptr_idx < 0 else min(7, in_ptr_idx + 1)
            word_active = 1.0
        elif m == MODE_WORD_REG_CONT:
            word_active = 1.0
        elif m in (MODE_WORD_STACK_NEW, MODE_WORD_STACK_CONT):
            stack_active = 1.0
            word_active = 1.0
        elif m == MODE_READ_NEXT:
            if read_cursor < len(read_digs_msd):
                r_sym[t, read_digs_msd[read_cursor]] = 1.0
                read_cursor += 1
                if read_cursor >= len(read_digs_msd):
                    read_done = 1.0
            else:
                r_sym[t, SYM_DONE] = 1.0
                read_done = 1.0
                read_phase = 0
        _fill(ctx_a, t)

    return ctx_b, ctx_a, r_sym


def compile_nalu_stack_example(
    tok: HFTokenizer,
    prompt: str,
    lead_text: str = "\nThe answer is",
    tail_text: str = ".",
    prompt_lead_in: bool = False,
) -> dict[str, Any]:
    """Compile a causal Shunting-Yard + word-number CalcExpert trace with 0.00e+00 ALU parity."""
    eos_id, _, _ = _get_special_ids(tok)
    sp_tid, neg_tid, dig_map = _get_readout_tids(tok)

    p_ids = _hf_encode(tok, prompt)
    p_pieces = [_hf_decode_one(tok, tid) for tid in p_ids]
    p_len = len(p_ids)

    spans: list[tuple[int, int]] = []
    end_to_tok: dict[int, int] = {}
    pos = 0
    for idx, pc in enumerate(p_pieces):
        spans.append((pos, pos + len(pc)))
        end_to_tok[pos + len(pc)] = idx
        pos += len(pc)

    def _tok_cov(ch_end: int) -> int:
        target = max(0, ch_end - 1)
        for ti, (s, e) in enumerate(spans):
            if s <= target < e:
                return ti
        return len(spans) - 1

    p_modes = [MODE_NOP] * p_len
    p_digs = [-100] * p_len
    p_sops = [-100] * p_len
    p_wops = [-100] * p_len

    vals: list[int] = []
    ops_s: list[int] = []

    def _reduce_one() -> None:
        op_k = ops_s.pop()
        b = vals.pop()
        a = vals.pop()
        vals.append(_apply_bin_int(op_k, a, b))

    def _push_sop(sop: int) -> None:
        if sop == SOP_LPAREN:
            ops_s.append(SOP_LPAREN)
        elif sop == SOP_RPAREN:
            while ops_s and ops_s[-1] != SOP_LPAREN:
                _reduce_one()
            if ops_s and ops_s[-1] == SOP_LPAREN:
                ops_s.pop()
        else:
            while ops_s and ops_s[-1] != SOP_LPAREN and _PREC[ops_s[-1]] >= _PREC[sop]:
                _reduce_one()
            ops_s.append(sop)

    body = prompt.split("\n", 1)[0]
    in_word_num = False
    prev_wnum_end = -1
    word_hi = 0
    word_lo = 0

    for m in _STACK_TOKEN_RE.finditer(body):
        s_ch, e_ch = m.start(), m.end()
        if m.group("num") is not None:
            in_word_num = False
            first_d = True
            for ti, (ts, te) in enumerate(spans):
                if te <= s_ch:
                    continue
                if ts >= e_ch:
                    break
                pc = p_pieces[ti]
                if len(pc) == 1 and pc in _DIGIT_CHARS:
                    d = int(pc)
                    if first_d:
                        p_modes[ti] = MODE_STACK_DIG_NEW
                        vals.append(d)
                        first_d = False
                    else:
                        p_modes[ti] = MODE_STACK_DIG_SAME
                        vals[-1] = vals[-1] * 10 + d
                    p_digs[ti] = d
                else:
                    raise ValueError(f"Non-single-digit token piece {pc!r} in {prompt!r}")
        elif m.group("wnum") is not None:
            wl = m.group("wnum").lower()
            is_cont = False
            if in_word_num:
                gap = body[prev_wnum_end:s_ch]
                if re.fullmatch(r"[\s,\-]+|[\s,]+and[\s,]+", gap, re.IGNORECASE):
                    is_cont = True
            end_ti = end_to_tok.get(e_ch, _tok_cov(e_ch))
            if wl in _CAUSAL_SPLIT_WORD_MAP:
                pref_len, (pw, pd), (ew, ed) = _CAUSAL_SPLIT_WORD_MAP[wl]
                mid_ch = s_ch + pref_len
                if mid_ch in end_to_tok:
                    events = [(end_to_tok[mid_ch], pw, pd), (end_ti, ew, ed)]
                else:
                    w0, d0 = _CAUSAL_WHOLE_FALLBACK[wl]
                    events = [(end_ti, w0, d0)]
            else:
                w0, d0 = _SIMPLE_WORD_MAP[wl]
                events = [(end_ti, w0, d0)]
            for ev_k, (ti, wop_id, dig_v) in enumerate(events):
                use_cont = is_cont or (ev_k > 0)
                if not use_cont:
                    word_hi, word_lo = 0, 0
                    p_modes[ti] = MODE_WORD_STACK_NEW
                    word_hi, word_lo, val_now = _apply_word_int(word_hi, word_lo, wop_id, max(0, dig_v))
                    vals.append(val_now)
                else:
                    p_modes[ti] = MODE_WORD_STACK_CONT
                    word_hi, word_lo, val_now = _apply_word_int(word_hi, word_lo, wop_id, max(0, dig_v))
                    vals[-1] = val_now
                p_wops[ti] = wop_id
                if dig_v >= 0:
                    p_digs[ti] = dig_v
            in_word_num = True
            prev_wnum_end = e_ch
        elif m.group("wop") is not None:
            in_word_num = False
            tl = m.group("wop").lower()
            sop = next(sp for pat, sp in _WORD_OP_PATTERNS if re.fullmatch(pat, tl))
            ti = end_to_tok.get(e_ch, _tok_cov(e_ch))
            p_modes[ti] = MODE_STACK_OP
            p_sops[ti] = sop
            _push_sop(sop)
        elif m.group("sym") is not None:
            in_word_num = False
            sop = _SOP_MAP[m.group("sym")]
            ti = end_to_tok.get(e_ch, _tok_cov(e_ch))
            p_modes[ti] = MODE_STACK_OP
            p_sops[ti] = sop
            _push_sop(sop)

    while ops_s:
        if ops_s[-1] == SOP_LPAREN:
            ops_s.pop()
        else:
            _reduce_one()
    assert len(vals) == 1, f"Expression failed to reduce to 1 value: {prompt!r} -> {vals}"
    ans_val = vals[0]

    # Build lead + flushed readout digits + tail + EOS
    lead_ids = _hf_encode(tok, lead_text)
    assert len(lead_ids) >= 1
    sign_tid = sp_tid if ans_val >= 0 else neg_tid
    dig_tids = [dig_map[int(ch)] for ch in str(abs(ans_val))]
    num_toks = [sign_tid] + dig_tids
    tail_ids = _hf_encode(tok, tail_text) if tail_text else []

    ids = p_ids + lead_ids + num_toks + tail_ids + [eos_id]
    T = len(ids)

    lm_sup = [0] * p_len + ([0] if prompt_lead_in else [1]) * len(lead_ids) + [1] * len(num_toks) + [1] * len(tail_ids) + [1]
    mode = p_modes + [MODE_NOP] * len(lead_ids) + [MODE_READ_NEXT] * len(num_toks) + [MODE_NOP] * (len(tail_ids) + 1)
    sop_arr = p_sops + [-100] * (T - p_len)
    dig_arr = p_digs + [-100] * (T - p_len)
    wop_arr = p_wops + [-100] * (T - p_len)
    op_arr = [-100] * T
    s1_arr = [-100] * T
    s2_arr = [-100] * T
    ds_arr = [-100] * T

    trig_abs = p_len + len(lead_ids) - 1
    mode[trig_abs] = MODE_STACK_OP
    sop_arr[trig_abs] = SOP_FLUSH_READ
    # Note: the token right after the last digit receives MODE_READ_NEXT -> emits SYM_DONE to return to prose!
    done_pos = trig_abs + 1 + len(num_toks)
    if tail_ids:
        # Readout finishes cleanly on first tail token (emits SYM_DONE on last digit's next step? Wait:
        # Check _build_ctx_and_sym_arrays! num_toks has length 1 + len(digs):
        #   - trig_abs (FLUSH): emits sign_tid prediction (SYM_POS_SPACE/SYM_NEG_MINUS), read_cursor=0
        #   - trig_abs+1 (sign_tid): MODE_READ_NEXT -> emits dig[0], read_cursor=1
        #   ...
        #   - trig_abs+len(digs) (dig[-2]): MODE_READ_NEXT -> emits dig[-1], read_cursor=len(digs), read_done=1
        #   - trig_abs+1+len(digs) (dig[-1]): MODE_READ_NEXT -> read_cursor==len(digs) -> emits SYM_DONE, read_phase=0!
        # That's EXACTLY len(num_toks) MODE_READ_NEXT tokens!
        pass

    read_vals = {trig_abs: ans_val}
    ctx_b, ctx_a, r_sym = _build_ctx_and_sym_arrays(ids, mode, op_arr, ds_arr, sop_arr, read_vals)
    return {
        "ids": ids,
        "lm_sup": lm_sup,
        "mode": mode,
        "digit": dig_arr,
        "op": op_arr,
        "src1": s1_arr,
        "src2": s2_arr,
        "dst": ds_arr,
        "sop": sop_arr,
        "wop": wop_arr,
        "ctx_before": ctx_b,
        "ctx_after": ctx_a,
        "read_sym": r_sym,
        "ans": str(ans_val),
        "read_vals": read_vals,
    }


def _simulate_dirty_user_ops(tok: HFTokenizer, user_ids: list[int]) -> tuple[list[int], list[int], list[int]]:
    n = len(user_ids)
    modes = [MODE_NOP] * n
    digs = [-100] * n
    sops = [-100] * n
    in_num = False
    op_map = {"+": SOP_ADD, "-": SOP_SUB, "*": SOP_MUL, "/": SOP_DIV}
    for i, tid in enumerate(user_ids):
        pc = _hf_decode_one(tok, tid)
        if len(pc) == 1 and pc in _DIGIT_CHARS:
            modes[i] = MODE_STACK_DIG_SAME if in_num else MODE_STACK_DIG_NEW
            digs[i] = int(pc)
            in_num = True
        else:
            in_num = False
            sc = pc.strip()
            if sc in op_map:
                modes[i] = MODE_STACK_OP
                sops[i] = op_map[sc]
    return modes, digs, sops


def compile_self_norm_calc_example(
    tok: HFTokenizer,
    user_q: str,
    asst_lead: str,
    clean_expr: str,
    expected_ans: int,
    tail_text: str = ".",
    reasoning_effort: str | None = None,
    simulate_dirty_user: bool = True,
) -> dict[str, Any] | None:
    """
    Compile a 100% causal metacognitive `SOP_CLEAR` self-normalizing CalcExpert trace:
      User     : messy real-world query (`25*25k`, `15% of 400`, `17 squared`, `$1,250 * 48`, etc.)
      Assistant: `[<think>\\n</think>\\n]<asst_lead>` (ends with `SOP_CLEAR` wiping any dirty user stack!)
                 + ` <clean_expr> =` (`CalcExpert` parses assistant's clean expression!)
                 + ` <exact_ans><tail_text><|im_end|><|endoftext|>`
    """
    eos_id, im_start_id, im_end_id = _get_special_ids(tok)
    nl_ids = _hf_encode(tok, "\n")
    if len(nl_ids) != 1:
        return None
    try:
        core = compile_nalu_stack_example(tok, f" {clean_expr}", lead_text=" =", tail_text=tail_text, prompt_lead_in=False)
    except Exception:
        return None
    if core["ans"] != str(expected_ans):
        return None

    core_n = len(core["ids"]) - (1 if (core["ids"] and core["ids"][-1] == eos_id) else 0)
    user_ids = _hf_encode(tok, user_q)
    think_prefix = "<think>\n</think>\n" if reasoning_effort is not None else ""
    lead_ids = _hf_encode(tok, think_prefix + asst_lead)
    if not user_ids or not lead_ids:
        return None

    sys_ids = (
        _hf_encode(tok, f"<|im_start|>system\nReasoning: {reasoning_effort}<|im_end|>\n")
        if reasoning_effort is not None
        else []
    )
    pre_u = sys_ids + [im_start_id] + _hf_encode(tok, "user\n")
    mid = [im_end_id, nl_ids[0], im_start_id] + _hf_encode(tok, "assistant\n")
    tail = [im_end_id, eos_id]
    tail_sup = [1, 0]

    if simulate_dirty_user:
        u_modes, u_digs, u_sops = _simulate_dirty_user_ops(tok, user_ids)
    else:
        u_modes = [MODE_NOP] * len(user_ids)
        u_digs = [-100] * len(user_ids)
        u_sops = [-100] * len(user_ids)

    lead_modes = [MODE_NOP] * len(lead_ids)
    lead_digs = [-100] * len(lead_ids)
    lead_sops = [-100] * len(lead_ids)
    lead_modes[-1] = MODE_STACK_OP
    lead_sops[-1] = SOP_CLEAR

    prefix_len = len(pre_u) + len(user_ids) + len(mid) + len(lead_ids)
    ids = pre_u + user_ids + mid + lead_ids + list(core["ids"][:core_n]) + tail
    asst_offset = len(pre_u) + len(user_ids) + len(mid)
    lm_sup = [0] * asst_offset + [1] * (len(lead_ids) + core_n) + tail_sup

    mode = [MODE_NOP] * len(pre_u) + u_modes + [MODE_NOP] * len(mid) + lead_modes + list(core["mode"][:core_n]) + [MODE_NOP] * len(tail)
    digit = [-100] * len(pre_u) + u_digs + [-100] * len(mid) + lead_digs + list(core["digit"][:core_n]) + [-100] * len(tail)
    sop = [-100] * len(pre_u) + u_sops + [-100] * len(mid) + lead_sops + list(core["sop"][:core_n]) + [-100] * len(tail)
    op_arr = [-100] * prefix_len + list(core["op"][:core_n]) + [-100] * len(tail)
    s1_arr = [-100] * prefix_len + list(core["src1"][:core_n]) + [-100] * len(tail)
    s2_arr = [-100] * prefix_len + list(core["src2"][:core_n]) + [-100] * len(tail)
    ds_arr = [-100] * prefix_len + list(core["dst"][:core_n]) + [-100] * len(tail)
    wop_arr = [-100] * prefix_len + list(core["wop"][:core_n]) + [-100] * len(tail)

    read_vals = {prefix_len + k: v for k, v in core["read_vals"].items() if k < core_n}
    ctx_b, ctx_a, r_sym = _build_ctx_and_sym_arrays(ids, mode, op_arr, ds_arr, sop, read_vals)
    return {
        "ids": ids,
        "lm_sup": lm_sup,
        "mode": mode,
        "digit": digit,
        "op": op_arr,
        "src1": s1_arr,
        "src2": s2_arr,
        "dst": ds_arr,
        "sop": sop,
        "wop": wop_arr,
        "ctx_before": ctx_b,
        "ctx_after": ctx_a,
        "read_sym": r_sym,
        "ans": str(expected_ans),
        "read_vals": read_vals,
    }


def sample_self_normalizing_calc_example(
    tok: HFTokenizer,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    fam = int(rng.choice([0, 1, 2, 3, 4]))
    pref = str(rng.choice(_CASUAL_PREFIXES))
    qmark = "?" if (pref and rng.random() < 0.40) else ""
    sp = "" if rng.random() < 0.55 else " "
    dirty = bool(rng.random() < 0.65)
    effort = str(rng.choice(["low", "medium", "high"])) if rng.random() < 0.55 else None

    if fam == 0:
        a = int(rng.integers(2, 950))
        b = int(rng.integers(2, 500))
        op = str(rng.choice(["*", "+", "-"], p=[0.55, 0.30, 0.15]))
        b_exp = b * 1000
        if op == "-" and a < b_exp:
            uq, lead, clean, ans = f"{pref}{b}k{sp}-{sp}{a}{qmark}", f"{b}k is {b_exp}, so", f"{b_exp} - {a}", b_exp - a
        else:
            uq, lead, clean = f"{pref}{a}{sp}{op}{sp}{b}k{qmark}", f"{b}k is {b_exp}, so", f"{a} {op} {b_exp}"
            ans = a * b_exp if op == "*" else (a + b_exp if op == "+" else a - b_exp)
        return compile_self_norm_calc_example(tok, uq, lead, clean, ans, ".", effort, dirty)
    if fam == 1:
        p = int(rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 75]))
        n = int(rng.integers(1, 500)) * 20
        return compile_self_norm_calc_example(tok, f"{pref}{p}% of {n}{qmark}", f"{p}% of {n} is", f"{n} * {p} / 100", (n * p) // 100, ".", effort, dirty)
    if fam == 2:
        a = int(rng.integers(3, 999))
        fmt = f"{a} squared" if rng.random() < 0.5 else f"{a}^2"
        return compile_self_norm_calc_example(tok, f"{pref}{fmt}{qmark}", f"{a} squared is", f"{a} * {a}", a * a, ".", effort, dirty)
    if fam == 3:
        a = int(rng.integers(1000, 99999))
        b = int(rng.integers(2, 500))
        return compile_self_norm_calc_example(tok, f"{pref}${a:,}{sp}*{sp}{b}{qmark}", "Without formatting, that's", f"{a} * {b}", a * b, ".", effort, dirty)
    n = int(rng.integers(2, 200))
    return compile_self_norm_calc_example(tok, f"how many seconds in {n} hours{qmark}", "There are 3600 seconds in an hour, so", f"{n} * 3600", n * 3600, " seconds.", effort, dirty)


def sample_casual_chat_calc_example(
    tok: HFTokenizer,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    """Direct ChatML arithmetic trace (`whats 784219*306` -> `That would be 239971014.`) with exact ALU parity."""
    eos_id, im_start_id, im_end_id = _get_special_ids(tok)
    nl_ids = _hf_encode(tok, "\n")
    if len(nl_ids) != 1:
        return None
    op = str(rng.choice(["+", "-", "*", "/", "%"], p=[0.28, 0.22, 0.35, 0.10, 0.05]))
    if op == "*":
        d1, d2 = int(rng.integers(1, 7)), int(rng.integers(1, 5))
    elif op in ("/", "%"):
        d1, d2 = int(rng.integers(2, 7)), int(rng.integers(1, 4))
    else:
        d1, d2 = int(rng.integers(1, 10)), int(rng.integers(1, 10))
    a = int(rng.integers(10 ** (d1 - 1) if d1 > 1 else 0, 10 ** d1))
    b = int(rng.integers(10 ** (d2 - 1) if d2 > 1 else 1, 10 ** d2))
    if op in ("/", "%") and b == 0:
        b = 1
    sp = "" if rng.random() < 0.55 else " "
    pref = str(rng.choice(_CASUAL_PREFIXES))
    qmark = "?" if (pref and rng.random() < 0.45) else ""
    raw_q = f"{pref}{a}{sp}{op}{sp}{b}{qmark}"
    expected = _apply_bin_int({"+" : OP_ADD, "-": OP_SUB, "*": OP_MUL, "/": OP_DIV, "%": OP_MOD}[op], a, b)

    effort = str(rng.choice(["low", "medium", "high"])) if rng.random() < 0.55 else None
    lead_phrase = str(rng.choice(_CONV_LEADS))
    asst_lead = (f"<think>\n</think>\n{lead_phrase}" if effort is not None else lead_phrase)

    try:
        core = compile_nalu_stack_example(tok, raw_q, lead_text=asst_lead, tail_text=".", prompt_lead_in=False)
    except Exception:
        return None
    if core["ans"] != str(expected):
        return None

    # Wrap cleanly in ChatML (with optional Reasoning system header)
    q_len = len(_hf_encode(tok, raw_q))
    core_n = len(core["ids"]) - (1 if core["ids"][-1] == eos_id else 0)
    asst_start = q_len
    if asst_start >= core_n:
        return None

    sys_ids = (
        _hf_encode(tok, f"<|im_start|>system\nReasoning: {effort}<|im_end|>\n")
        if effort is not None
        else []
    )
    pre = sys_ids + [im_start_id] + _hf_encode(tok, "user\n")
    mid = [im_end_id, nl_ids[0], im_start_id] + _hf_encode(tok, "assistant\n")
    tail = [im_end_id, eos_id]

    pre_n, mid_n, end_n = len(pre), len(mid), len(tail)
    ids = pre + list(core["ids"][:q_len]) + mid + list(core["ids"][asst_start:core_n]) + tail
    lm_sup = [0] * (pre_n + q_len + mid_n) + [1] * (core_n - asst_start) + [1, 0]
    mode = [MODE_NOP] * pre_n + list(core["mode"][:q_len]) + [MODE_NOP] * mid_n + list(core["mode"][asst_start:core_n]) + [MODE_NOP] * end_n
    out: dict[str, Any] = {"ids": ids, "lm_sup": lm_sup, "mode": mode, "ans": str(expected)}
    for k in ("digit", "op", "src1", "src2", "dst", "sop", "wop"):
        out[k] = [-100] * pre_n + list(core[k][:q_len]) + [-100] * mid_n + list(core[k][asst_start:core_n]) + [-100] * end_n

    shift = pre_n + mid_n
    read_vals = {k + shift: v for k, v in core["read_vals"].items() if asst_start <= k < core_n}
    ctx_b, ctx_a, r_sym = _build_ctx_and_sym_arrays(ids, mode, out["op"], out["dst"], out["sop"], read_vals)
    out["ctx_before"] = ctx_b
    out["ctx_after"] = ctx_a
    out["read_sym"] = r_sym
    out["read_vals"] = read_vals
    return out


def make_nop_targets(batch_size: int, seq_len: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Build exact all-`MODE_NOP` target dict for ChatML / narrative prose negative sequences."""
    ctx = torch.zeros((batch_size, seq_len, CTX_DIM), dtype=torch.float32, device=device)
    ctx[:, :, 33] = 1.0  # read_phase[0] = 1.0 (idle)
    neg = torch.full((batch_size, seq_len), -100, dtype=torch.long, device=device)
    return {
        "mode": torch.zeros((batch_size, seq_len), dtype=torch.long, device=device),
        "digit": neg.clone(),
        "op": neg.clone(),
        "src1": neg.clone(),
        "src2": neg.clone(),
        "dst": neg.clone(),
        "sop": neg.clone(),
        "wop": neg.clone(),
        "ctx_before": ctx,
        "ctx_after": ctx.clone(),
        "read_sym": torch.zeros((batch_size, seq_len, NUM_READ_SYMS), dtype=torch.float32, device=device),
    }


class ChatAwareCalcPacker:
    """Zero-drop packer mixing self-normalizing `SOP_CLEAR`, casual ChatML arithmetic, and raw stack traces."""

    def __init__(self, tok: HFTokenizer, seq_len: int, rng: np.random.Generator):
        self.tok = tok
        self.seq_len = seq_len
        self.rng = rng
        self.eos_id, _, _ = _get_special_ids(tok)
        self.pending: deque[dict[str, Any]] = deque()

    def _next_item(self) -> dict[str, Any]:
        if self.pending:
            return self.pending.popleft()
        while True:
            r = float(self.rng.random())
            ex: dict[str, Any] | None = None
            if r < 0.35:
                ex = sample_self_normalizing_calc_example(self.tok, self.rng)
            elif r < 0.75:
                ex = sample_casual_chat_calc_example(self.tok, self.rng)
            else:
                a = int(self.rng.integers(10, 999999))
                b = int(self.rng.integers(2, 999))
                op = str(self.rng.choice(["+", "-", "*"]))
                ex = compile_nalu_stack_example(self.tok, f"What is {a} {op} {b}?", lead_text="\nThe answer is", tail_text=".")
            if ex is not None and len(ex["ids"]) <= self.seq_len + 1:
                return ex

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        S = self.seq_len
        x = np.full((batch_size, S), self.eos_id, dtype=np.int64)
        y = np.full((batch_size, S), -100, dtype=np.int64)
        c_mode = np.full((batch_size, S), -100, dtype=np.int64)
        c_dig = np.full((batch_size, S), -100, dtype=np.int64)
        c_op = np.full((batch_size, S), -100, dtype=np.int64)
        c_s1 = np.full((batch_size, S), -100, dtype=np.int64)
        c_s2 = np.full((batch_size, S), -100, dtype=np.int64)
        c_ds = np.full((batch_size, S), -100, dtype=np.int64)
        c_sop = np.full((batch_size, S), -100, dtype=np.int64)
        c_wop = np.full((batch_size, S), -100, dtype=np.int64)
        c_cb = np.zeros((batch_size, S, CTX_DIM), dtype=np.float32)
        c_ca = np.zeros((batch_size, S, CTX_DIM), dtype=np.float32)
        c_rs = np.zeros((batch_size, S, NUM_READ_SYMS), dtype=np.float32)
        c_cb[:, :, 33] = 1.0
        c_ca[:, :, 33] = 1.0

        for b in range(batch_size):
            buf_ids, buf_sup, buf_m, buf_d, buf_op = [], [], [], [], []
            buf_s1, buf_s2, buf_ds, buf_sop, buf_wop = [], [], [], [], []
            buf_cb, buf_ca, buf_rs = [], [], []
            while len(buf_ids) < S + 1:
                ex = self._next_item()
                if buf_ids and len(buf_ids) + len(ex["ids"]) > S + 1:
                    self.pending.appendleft(ex)
                    break
                buf_ids.extend(ex["ids"])
                buf_sup.extend(ex["lm_sup"])
                buf_m.extend(ex["mode"])
                buf_d.extend(ex["digit"])
                buf_op.extend(ex["op"])
                buf_s1.extend(ex["src1"])
                buf_s2.extend(ex["src2"])
                buf_ds.extend(ex["dst"])
                buf_sop.extend(ex["sop"])
                buf_wop.extend(ex["wop"])
                buf_cb.append(ex["ctx_before"])
                buf_ca.append(ex["ctx_after"])
                buf_rs.append(ex["read_sym"])
            L = min(S, len(buf_ids) - 1)
            x[b, :L] = buf_ids[:L]
            c_mode[b, :L] = buf_m[:L]
            c_dig[b, :L] = buf_d[:L]
            c_op[b, :L] = buf_op[:L]
            c_s1[b, :L] = buf_s1[:L]
            c_s2[b, :L] = buf_s2[:L]
            c_ds[b, :L] = buf_ds[:L]
            c_sop[b, :L] = buf_sop[:L]
            c_wop[b, :L] = buf_wop[:L]
            c_cb[b, :L] = np.concatenate(buf_cb, axis=0)[:L]
            c_ca[b, :L] = np.concatenate(buf_ca, axis=0)[:L]
            c_rs[b, :L] = np.concatenate(buf_rs, axis=0)[:L]
            for t in range(L):
                if buf_sup[t + 1] == 1:
                    y[b, t] = buf_ids[t + 1]

        calc_t = {
            "mode": torch.from_numpy(c_mode).to(device),
            "digit": torch.from_numpy(c_dig).to(device),
            "op": torch.from_numpy(c_op).to(device),
            "src1": torch.from_numpy(c_s1).to(device),
            "src2": torch.from_numpy(c_s2).to(device),
            "dst": torch.from_numpy(c_ds).to(device),
            "sop": torch.from_numpy(c_sop).to(device),
            "wop": torch.from_numpy(c_wop).to(device),
            "ctx_before": torch.from_numpy(c_cb).to(device),
            "ctx_after": torch.from_numpy(c_ca).to(device),
            "read_sym": torch.from_numpy(c_rs).to(device),
        }
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device), calc_t


def build_balanced_nop_pool(tok: HFTokenizer) -> tuple[list[list[int]], list[list[int]]]:
    """Return exact 50/50 ChatML (incl. sqrt/floats) and narrative prose `MODE_NOP` sequences."""
    eos_id, _, _ = _get_special_ids(tok)
    chat_seqs = [_hf_encode(tok, s) + [eos_id] for s in _CHAT_NOP_NEGATIVES]
    prose_seqs = [_hf_encode(tok, s) + [eos_id] for s in _PROSE_NOP_NEGATIVES]
    return chat_seqs, prose_seqs


def sample_balanced_nop_batch(
    chat_seqs: list[list[int]],
    prose_seqs: list[list[int]],
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
    eos_id: int = 0,
) -> torch.Tensor:
    """Strictly 50% ChatML negatives + 50% narrative prose negatives per batch!"""
    x = np.full((batch_size, seq_len), eos_id, dtype=np.int64)
    for b in range(batch_size):
        pool = chat_seqs if (b % 2 == 0) else prose_seqs
        buf: list[int] = []
        while len(buf) < seq_len:
            s = pool[int(rng.integers(0, len(pool)))]
            buf.extend(s)
        x[b] = buf[:seq_len]
    return torch.from_numpy(x).to(device)


# ---------------------------------------------------------------------------
# 6. Frozen-Backbone Layer-k Training Loop (`rt_loss <= 0.04` Gate, 0.0000 Drift!)
# ---------------------------------------------------------------------------


def train_calc_expert_frozen(
    wrapper: DiceZeroWithCalcExpert,
    tok: HFTokenizer,
    device: torch.device,
    max_steps: int = 1200,
    batch_size: int = 12,
    seq_len: int = 256,
    lr: float = 1.5e-3,
    target_rt: float = 0.04,
    seed: int = 42,
    log_every: int = 100,
) -> dict[str, Any]:
    """
    Frozen-Backbone Coda Layer-k `CalcExpert` Training:
      - 0.0000 backbone drift (all backbone params frozen with `requires_grad=False`)
      - `wd = 0.0`, `5x` LR on `read_out_proj` & `ctx_out_proj`
      - 50/50 ChatML + prose `MODE_NOP` negatives
      - Cycles `R in (1, 2, 3)` when looped so Coda Layer-k CalcExpert works across ALL reasoning levels!
      - Early-stops cleanly once `rt_loss <= target_rt` (default `0.04`)!
    """
    wrapper.freeze_backbone()
    wrapper.backbone.eval()
    wrapper.calc_expert.train()

    router_params: list[nn.Parameter] = []
    outproj_params: list[nn.Parameter] = []
    for n, p in wrapper.calc_expert.named_parameters():
        if not p.requires_grad:
            continue
        if "read_out_proj" in n or "ctx_out_proj" in n:
            outproj_params.append(p)
        else:
            router_params.append(p)
    exp_params = router_params + outproj_params

    # Exact spec: wd=0.0, 5x LR on read_out_proj (and ctx_out_proj)
    opt = torch.optim.AdamW(
        [
            {"params": router_params, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0},
            {"params": outproj_params, "lr": lr * 5.0, "weight_decay": 0.0, "lr_mult": 5.0},
        ],
        betas=(0.9, 0.95),
    )

    bf16_ok = (device.type == "cuda") and _is_native_bf16()
    amp_dtype = torch.bfloat16 if bf16_ok else (torch.float16 if device.type == "cuda" else torch.float32)
    use_scaler = (device.type == "cuda") and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler, init_scale=4096.0)

    rng_c = np.random.default_rng(seed + 11)
    rng_n = np.random.default_rng(seed + 22)
    packer = ChatAwareCalcPacker(tok, seq_len=seq_len, rng=rng_c)
    chat_nops, prose_nops = build_balanced_nop_pool(tok)
    eos_id, _, _ = _get_special_ids(tok)

    n_calc = max(2, int(round(batch_size * 0.65)))
    n_nop = max(2, batch_size - n_calc)
    loop_choices = (1, 2, 3) if wrapper.backbone.is_looped else (1,)

    t0 = time.perf_counter()
    rt_ema = 1.0
    history: list[dict[str, float]] = []
    ran_steps = 0

    for step in range(1, max_steps + 1):
        ran_steps = step
        warmup = max(10, int(0.05 * max_steps))
        if step <= warmup:
            cur_lr = lr * float(step) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, max_steps - warmup))
            cur_lr = lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg["lr_mult"]

        xc, yc, calc_act = packer.sample_batch(n_calc, device)
        xn = sample_balanced_nop_batch(chat_nops, prose_nops, n_nop, seq_len, rng_n, device, eos_id=eos_id)
        yn = torch.full((n_nop, seq_len), -100, dtype=torch.long, device=device)
        c_nop = make_nop_targets(n_nop, seq_len, device)

        x = torch.cat([xc, xn], dim=0)
        y = torch.cat([yc, yn], dim=0)
        calc_t = {k: torch.cat([calc_act[k], c_nop[k]], dim=0) for k in calc_act}

        R_loop = loop_choices[step % len(loop_choices)]
        opt.zero_grad(set_to_none=True)
        lm_loss, rt_loss = wrapper.forward_frozen_backbone_train(
            x, calc_t, y, num_loops=R_loop, amp_dtype=amp_dtype
        )
        loss = 0.75 * lm_loss + 1.00 * rt_loss

        if torch.isfinite(loss):
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gn = float(torch.nn.utils.clip_grad_norm_(exp_params, 1.0).item())
                if math.isfinite(gn):
                    scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(exp_params, 1.0).item())
                if math.isfinite(gn):
                    opt.step()

            rt_v = float(rt_loss.item())
            lm_v = float(lm_loss.item())
            rt_ema = rt_v if step == 1 else (0.90 * rt_ema + 0.10 * rt_v)
            history.append({"step": float(step), "lm_loss": lm_v, "rt_loss": rt_v, "rt_ema": rt_ema})

            if log_every > 0 and (step % log_every == 0 or step == max_steps):
                el = (time.perf_counter() - t0) / 60.0
                print(
                    f"  [CalcAttach step {step:4d}/{max_steps} | {el:4.1f}m | R={R_loop}] "
                    f"lm={lm_v:.4f} rt={rt_v:.4f} rt_ema={rt_ema:.4f} gn={gn:.2f}",
                    flush=True,
                )

            if step >= min(300, max_steps) and rt_ema <= target_rt:
                print(f"  [CalcAttach] Convergence gate reached at step {step}: rt_ema={rt_ema:.4f} <= {target_rt}", flush=True)
                break

    wrapper.calc_expert.eval()
    return {
        "ran_steps": ran_steps,
        "final_lm_loss": history[-1]["lm_loss"] if history else 0.0,
        "final_rt_loss": history[-1]["rt_loss"] if history else 0.0,
        "final_rt_ema": rt_ema,
        "converged": rt_ema <= target_rt,
        "history": history,
    }


# ---------------------------------------------------------------------------
# 7. QARC v2: Per-Channel Symmetric INT8 Router & Readout Calibration
# ---------------------------------------------------------------------------


def _fake_quant_per_channel_i8_tensor(w: torch.Tensor) -> torch.Tensor:
    """Exact dequantized Per-Channel Symmetric INT8 matching `export_dicernn.py::_quantize_per_channel_i8`."""
    arr = w.detach().cpu().float().numpy()
    if arr.ndim == 2:
        q, sc, _ = _quantize_per_channel_i8(arr)
        deq = q.astype(np.float32) * sc[:, None]
        return torch.from_numpy(deq).to(device=w.device, dtype=w.dtype)
    if arr.ndim == 3:
        out = np.empty_like(arr, dtype=np.float32)
        for e in range(arr.shape[0]):
            q, sc, _ = _quantize_per_channel_i8(arr[e])
            out[e] = q.astype(np.float32) * sc[:, None]
        return torch.from_numpy(out).to(device=w.device, dtype=w.dtype)
    return w.clone()


@torch.no_grad()
def make_int8_simulated_backbone(model: DiceZeroModel) -> DiceZeroModel:
    """
    Create a cloned `DiceZeroModel` whose weights are quantized-and-dequantized with the EXACT
    Per-Channel INT8 / FP16 / FP32 precision map of `export_dice_zero_to_dicernn(..., quantize_int8=True)`.
    """
    sim = copy.deepcopy(model).eval()
    for p in sim.parameters():
        p.requires_grad_(False)
    # Embeddings & non-INT8 linear weights stored FP16 in .dicernn (`allow_i8=False` -> add_f16)
    sim.tok_emb.weight.copy_(sim.tok_emb.weight.half().float())
    if not sim.cfg.tie_weights and sim.lm_head is not None:
        sim.lm_head.weight.copy_(_fake_quant_per_channel_i8_tensor(sim.lm_head.weight))
    if sim.is_looped and sim.loop_inject_gate is not None:
        sim.loop_inject_gate.weight.copy_(sim.loop_inject_gate.weight.half().float())
    if sim.is_looped and sim.loop_adapter is not None:
        sim.loop_adapter.weight.copy_(_fake_quant_per_channel_i8_tensor(sim.loop_adapter.weight))
    for blk in sim.blocks:
        c = blk.cell
        for lin in (c.q_proj, c.k_proj, c.a_proj, c.v_proj, c.g_proj, c.o_proj):
            lin.weight.copy_(_fake_quant_per_channel_i8_tensor(lin.weight))
        if c.vres_gate is not None:
            c.vres_gate.weight.copy_(_fake_quant_per_channel_i8_tensor(c.vres_gate.weight))
        for fp16_lin in (c.gamma_down, c.gamma_up, c.beta_e_proj, c.beta_w_proj):
            fp16_lin.weight.copy_(fp16_lin.weight.half().float())
        if isinstance(blk.ffn, DeepSeekSparseMoE):
            blk.ffn.router.weight.copy_(blk.ffn.router.weight.half().float())
            blk.ffn.shared_expert.w_gate_up.weight.copy_(_fake_quant_per_channel_i8_tensor(blk.ffn.shared_expert.w_gate_up.weight))
            blk.ffn.shared_expert.w_down.weight.copy_(_fake_quant_per_channel_i8_tensor(blk.ffn.shared_expert.w_down.weight))
            blk.ffn.routed_w_gate_up.copy_(_fake_quant_per_channel_i8_tensor(blk.ffn.routed_w_gate_up))
            blk.ffn.routed_w_down.copy_(_fake_quant_per_channel_i8_tensor(blk.ffn.routed_w_down))
        else:
            blk.ffn.w_gate_up.weight.copy_(_fake_quant_per_channel_i8_tensor(blk.ffn.w_gate_up.weight))
            blk.ffn.w_down.weight.copy_(_fake_quant_per_channel_i8_tensor(blk.ffn.w_down.weight))
    return sim


def qarc_v2_calibrate(
    backbone: DiceZeroModel,
    calc_expert: CalcExpert,
    calc_layer: int,
    tok: HFTokenizer,
    device: torch.device,
    n_calib_examples: int = 24,
    calib_steps: int = 80,
    lr: float = 1.5e-3,
    l2_anchor: float = 1e-2,
    seed: int = 99,
) -> dict[str, Any]:
    """
    QARC v2 (Quantization-Aware Per-Channel INT8 Router & Readout Calibration):
      - Clones & INT8-simulates the backbone (NEVER modifies `backbone` -> literal 0.0000 chat drift!)
      - Harvests exact `B=1` `step()` Layer-k `(h2, base_x)` activations across math traces + ChatML/prose NOPs
      - Calibrates ONLY FP32 `calc_expert.router` (L2-anchored) + `calc_expert.read_out_proj` (`bias=False`)
        for crisp INT8 digit margins and zero spurious triggers!
    """
    sim_bb = make_int8_simulated_backbone(backbone).to(device)
    sim_wrap = DiceZeroWithCalcExpert(sim_bb, calc_expert, calc_layer)
    rng = np.random.default_rng(seed)
    eos_id, _, _ = _get_special_ids(tok)
    sp_tid, neg_tid, dig_tids = _get_readout_tids(tok)
    chat_nops, prose_nops = build_balanced_nop_pool(tok)

    # 1. Harvest exact B=1 INT8 step() Layer-k per-sequence activations (so trailing Coda blocks run faithfully!)
    calib_seqs: list[dict[str, Any]] = []
    n_math = max(4, n_calib_examples // 2)
    n_nop = max(4, n_calib_examples - n_math)
    loop_choices = (1, 2, 3) if sim_bb.is_looped else (1,)
    total_calib_tokens = 0

    with torch.no_grad():
        for i in range(n_math):
            ex = sample_self_normalizing_calc_example(tok, rng) if (i % 2 == 0) else sample_casual_chat_calc_example(tok, rng)
            if ex is None:
                continue
            R_loop = loop_choices[i % len(loop_choices)]
            st = sim_wrap.init_state(1, device, num_loops=R_loop)
            ids = ex["ids"]
            T_s = len(ids) - 1
            h2_s, bx_s, vf_s = [], [], []
            for t in range(T_s):
                cap: dict[str, Any] = {}
                sim_wrap.step(torch.tensor([ids[t]], device=device), st, isolate_docs=True, num_loops=R_loop, capture_hook=cap)
                h2_s.append(cap["h2"][0].float())
                bx_s.append(cap["base_x"][0].float())
                vf_s.append(cap["v_first"][0].float() if cap["v_first"] is not None else None)
            x_seq = torch.tensor([ids[:T_s]], device=device, dtype=torch.long)
            doc_ids_s, reset_s = sim_bb._compute_doc_masks(x_seq, isolate_docs=True)
            t_next = [int(ids[t + 1]) if ex["lm_sup"][t + 1] == 1 else -100 for t in range(T_s)]
            is_read = [bool(ex["read_sym"][t, :12].sum() > 0.5) for t in range(T_s)]
            calib_seqs.append({
                "h2": torch.stack(h2_s, dim=0).unsqueeze(0).to(device),
                "bx": torch.stack(bx_s, dim=0).unsqueeze(0).to(device),
                "vf": torch.stack(vf_s, dim=0).unsqueeze(0).to(device) if vf_s[0] is not None else None,
                "doc_ids": doc_ids_s,
                "reset_mask": reset_s,
                "cb": torch.from_numpy(ex["ctx_before"][:T_s]).unsqueeze(0).to(device),
                "ca": torch.from_numpy(ex["ctx_after"][:T_s]).unsqueeze(0).to(device),
                "rs": torch.from_numpy(ex["read_sym"][:T_s]).unsqueeze(0).to(device),
                "t_mode": torch.tensor(ex["mode"][:T_s], device=device, dtype=torch.long),
                "t_dig": torch.tensor(ex["digit"][:T_s], device=device, dtype=torch.long),
                "t_sop": torch.tensor(ex["sop"][:T_s], device=device, dtype=torch.long),
                "t_next": torch.tensor(t_next, device=device, dtype=torch.long),
                "is_read": torch.tensor(is_read, device=device, dtype=torch.bool),
                "is_nop": False,
            })
            total_calib_tokens += T_s

        for i in range(n_nop):
            seq = (chat_nops[i % len(chat_nops)] if (i % 2 == 0) else prose_nops[i % len(prose_nops)])[:48]
            R_loop = loop_choices[i % len(loop_choices)]
            st = sim_wrap.init_state(1, device, num_loops=R_loop)
            T_s = len(seq)
            h2_s, bx_s = [], []
            for t in range(T_s):
                cap = {}
                sim_wrap.step(torch.tensor([seq[t]], device=device), st, isolate_docs=True, num_loops=R_loop, capture_hook=cap)
                h2_s.append(cap["h2"][0].float())
                bx_s.append(cap["base_x"][0].float())
            idle_ctx = np.zeros((1, T_s, CTX_DIM), dtype=np.float32)
            idle_ctx[:, :, 33] = 1.0
            calib_seqs.append({
                "h2": torch.stack(h2_s, dim=0).unsqueeze(0).to(device),
                "bx": torch.stack(bx_s, dim=0).unsqueeze(0).to(device),
                "vf": None,
                "doc_ids": None,
                "reset_mask": None,
                "cb": torch.from_numpy(idle_ctx).to(device),
                "ca": torch.from_numpy(idle_ctx).to(device),
                "rs": torch.zeros((1, T_s, NUM_READ_SYMS), device=device, dtype=torch.float32),
                "t_mode": torch.full((T_s,), MODE_NOP, device=device, dtype=torch.long),
                "t_dig": torch.full((T_s,), -100, device=device, dtype=torch.long),
                "t_sop": torch.full((T_s,), -100, device=device, dtype=torch.long),
                "t_next": torch.full((T_s,), -100, device=device, dtype=torch.long),
                "is_read": torch.zeros((T_s,), device=device, dtype=torch.bool),
                "is_nop": True,
            })
            total_calib_tokens += T_s

    read_vocab_tids = torch.tensor(dig_tids + [sp_tid, neg_tid], device=device, dtype=torch.long)
    if sim_bb._resolved_backend is None:
        sim_bb._resolved_backend = resolve_backend(sim_bb.cfg.kernel_backend)
    bk = sim_bb._resolved_backend
    for item in calib_seqs:
        item["conv_masks"] = _precompute_conv_masks(item["doc_ids"], sim_bb.cfg.conv_kernel)
        item["cu_seqlens"] = precompute_fla_cu_seqlens(item["reset_mask"]) if (bk == "fla_dplr" and item["reset_mask"] is not None) else None
        item["blk_reset"] = None if bk == "fla_dplr" else item["reset_mask"]

    def _run_coda_tail_logits(item: dict[str, Any], ml: torch.Tensor, sl: torch.Tensor) -> torch.Tensor:
        delta_r = calc_expert._project_output(ml, sl, item["ca"], item["rs"], item["bx"].dtype)
        cur = item["bx"] + rms_match_expert_out(item["bx"], delta_r)
        vf = item["vf"]
        for li in range(calc_layer + 1, sim_bb.cfg.n_layers):
            cur, vf = sim_bb.blocks[li](
                cur, doc_ids=item["doc_ids"], reset_mask=item["blk_reset"], v_first=vf,
                backend=bk, conv_masks=item["conv_masks"], cu_seqlens=item["cu_seqlens"],
            )
        return F.linear(sim_bb.norm_f(cur), sim_bb.lm_head_weight().float())[0]

    def _eval_qarc_metrics() -> dict[str, float]:
        with torch.no_grad():
            rt_ok = rt_tot = nop_spur = nop_tot = 0
            margins_all: list[float] = []
            for item in calib_seqs:
                ml, _, _, _, _, _, sl, _ = calc_expert.router(item["h2"], item["cb"])
                pred_m = ml[0].argmax(dim=-1)
                rt_ok += int((pred_m == item["t_mode"]).sum().item())
                rt_tot += int(item["t_mode"].numel())
                if item["is_nop"]:
                    nop_spur += int((pred_m != MODE_NOP).sum().item())
                    nop_tot += int(pred_m.numel())
                elif item["is_read"].any():
                    valid_r = item["is_read"] & (item["t_next"] >= 0)
                    if valid_r.any():
                        lg = _run_coda_tail_logits(item, ml, sl)[valid_r]
                        yv = item["t_next"][valid_r]
                        tgt_l = lg.gather(-1, yv.unsqueeze(-1)).squeeze(-1)
                        comp_l = lg[:, read_vocab_tids]
                        is_tgt = read_vocab_tids.unsqueeze(0) == yv.unsqueeze(1)
                        comp_l = comp_l.masked_fill(is_tgt, -1e9)
                        margins_all.extend((tgt_l - comp_l.max(dim=-1).values).tolist())
            return {
                "router_acc": rt_ok / max(1, rt_tot),
                "nop_spurious_rate": nop_spur / max(1, nop_tot),
                "min_digit_margin": float(min(margins_all)) if margins_all else 0.0,
            }

    pre_m = _eval_qarc_metrics()

    # Snapshot pre-QARC router weights for L2 anchor
    router_anchor = {n: p.detach().clone() for n, p in calc_expert.router.named_parameters()}
    cal_params = list(calc_expert.router.parameters()) + [calc_expert.read_out_proj.weight]
    for p in calc_expert.parameters():
        p.requires_grad_(False)
    for p in cal_params:
        p.requires_grad_(True)

    opt = torch.optim.AdamW(
        [
            {"params": list(calc_expert.router.parameters()), "lr": lr, "weight_decay": 0.0},
            {"params": [calc_expert.read_out_proj.weight], "lr": lr * 5.0, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    calc_expert.train()
    for _ in range(calib_steps):
        opt.zero_grad(set_to_none=True)
        rt_losses: list[torch.Tensor] = []
        rd_losses: list[torch.Tensor] = []
        for item in calib_seqs:
            ml, dl, _, _, _, _, sl, _ = calc_expert.router(item["h2"], item["cb"])
            l_m = F.cross_entropy(ml[0].float(), item["t_mode"])
            l_d = F.cross_entropy(dl[0].float(), item["t_dig"], ignore_index=-100) if (item["t_dig"] >= 0).any() else torch.zeros((), device=device)
            l_s = F.cross_entropy(sl[0].float(), item["t_sop"], ignore_index=-100) if (item["t_sop"] >= 0).any() else torch.zeros((), device=device)
            rt_losses.append(l_m + 0.70 * l_d + l_s)

            if (not item["is_nop"]) and item["is_read"].any():
                valid_r = item["is_read"] & (item["t_next"] >= 0)
                if valid_r.any():
                    lg = _run_coda_tail_logits(item, ml, sl)[valid_r]
                    rd_losses.append(F.cross_entropy(lg, item["t_next"][valid_r]))

        l_rt = torch.stack(rt_losses).mean()
        l_read = torch.stack(rd_losses).mean() if rd_losses else torch.zeros((), device=device)
        l_anchor = torch.stack([(p - router_anchor[n]).pow(2).mean() for n, p in calc_expert.router.named_parameters()]).sum()

        loss = l_rt + 0.75 * l_read + l2_anchor * l_anchor
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cal_params, 1.0)
            opt.step()

    calc_expert.eval()
    post_m = _eval_qarc_metrics()
    del sim_bb, sim_wrap
    return {"pre_qarc": pre_m, "post_qarc": post_m, "calib_tokens": int(total_calib_tokens), "calib_steps": calib_steps}


# ---------------------------------------------------------------------------
# 8. Bit-Exact `.dicernn` CalcExpert Attachment (Zero `export_dicernn.py` Edits!)
# ---------------------------------------------------------------------------


def calc_expert_dicernn_tensors(
    calc_expert: CalcExpert,
    calc_layer: int,
) -> list[tuple[str, int, tuple[int, ...], bytes]]:
    """Return the exact 9 FP32 tensors expected by `src/model.cpp` lines 503-523."""
    ep = f"blocks.{calc_layer}.calc_expert"
    raw_items = [
        (f"{ep}.router.w_h.weight", calc_expert.router.w_h.weight),
        (f"{ep}.router.w_h.bias", calc_expert.router.w_h.bias),
        (f"{ep}.router.w_c.weight", calc_expert.router.w_c.weight),
        (f"{ep}.router.norm.weight", calc_expert.router.norm.weight),
        (f"{ep}.router.norm.bias", calc_expert.router.norm.bias),
        (f"{ep}.router.inst_proj.weight", calc_expert.router.inst_proj.weight),
        (f"{ep}.router.inst_proj.bias", calc_expert.router.inst_proj.bias),
        (f"{ep}.ctx_out_proj.weight", calc_expert.ctx_out_proj.weight),
        (f"{ep}.read_out_proj.weight", calc_expert.read_out_proj.weight),
    ]
    out: list[tuple[str, int, tuple[int, ...], bytes]] = []
    for name, tensor in raw_items:
        arr = np.ascontiguousarray(tensor.detach().cpu().float().numpy(), dtype=np.float32)
        out.append((name, DICERNN_DTYPE_F32, tuple(arr.shape), arr.tobytes()))
    return out


def attach_calc_expert_to_dicernn(
    src_dicernn: str | Path,
    calc_expert: CalcExpert,
    calc_layer: int,
    out_dicernn: str | Path,
    qarc_calibrated: bool = False,
) -> Path:
    """
    Append the exact 9 FP32 `CalcExpert` tensors to a `.dicernn` binary and patch its 256-byte
    `DiceRnnHeader` (`calc_expert_layer`, `calc_digits=24`, `DICERNN_FLAG_QARC_CALIB`, `total_params`,
    `n_tensors`, `dir_offset`) with strict 64-byte alignment matching `include/dicernn/format.h`!
    """
    raw = Path(src_dicernn).read_bytes()
    assert len(raw) >= 256, "Invalid .dicernn file (< 256 bytes)"
    hdr_fields = list(struct.unpack(_DICERNN_HDR_FMT, raw[:256]))
    assert hdr_fields[0] == b"DRNN0001", f"Bad magic: {hdr_fields[0]!r}"

    n_layers = int(hdr_fields[5])
    assert int(hdr_fields[16]) < 0, f"Source .dicernn already has calc_expert_layer={hdr_fields[16]}"
    assert 0 <= calc_layer < n_layers, f"calc_layer {calc_layer} out of range [0, {n_layers})"

    old_n_tensors = int(hdr_fields[44])
    old_dir_offset = int(hdr_fields[46])
    old_dir_bytes = raw[old_dir_offset : old_dir_offset + old_n_tensors * 128]
    assert len(old_dir_bytes) == old_n_tensors * 128, "Corrupt .dicernn directory table"

    new_tensors = calc_expert_dicernn_tensors(calc_expert, calc_layer)
    body_prefix = raw[:old_dir_offset]
    cur = _align64(old_dir_offset)

    new_chunks: list[tuple[int, bytes, bytes]] = []
    for name, dtype, shape, payload in new_tensors:
        sh4 = [shape[k] if k < len(shape) else 0 for k in range(4)]
        name_b = name.encode("utf-8")[:71]
        name_b = name_b + b"\x00" * (72 - len(name_b))
        entry = struct.pack(
            _DICERNN_ENTRY_FMT,
            name_b,
            dtype,
            len(shape),
            sh4[0], sh4[1], sh4[2], sh4[3],
            cur,
            len(payload),
            b"\x00" * 16,
        )
        assert len(entry) == 128
        new_chunks.append((cur, payload, entry))
        cur = _align64(cur + len(payload))

    new_dir_offset = cur
    calc_param_add = sum(p.numel() for p in calc_expert.parameters())  # router + out_projs + 42,030 ALU weights

    # Patch exact DiceRnnHeader fields
    if qarc_calibrated:
        hdr_fields[2] = int(hdr_fields[2]) | DICERNN_FLAG_QARC_CALIB
    hdr_fields[16] = int(calc_layer)                 # calc_expert_layer
    hdr_fields[18] = int(calc_expert.n_digits)       # calc_digits (24)
    hdr_fields[32] = int(hdr_fields[32]) + int(calc_param_add)  # total_params
    hdr_fields[44] = old_n_tensors + len(new_tensors)           # n_tensors
    hdr_fields[46] = int(new_dir_offset)                        # dir_offset

    new_hdr = struct.pack(_DICERNN_HDR_FMT, *hdr_fields)
    assert len(new_hdr) == 256

    out_p = Path(out_dicernn)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(out_p.name + ".tmp")
    with open(tmp_p, "wb") as f:
        f.write(new_hdr)
        f.write(body_prefix[256:])
        for off, payload, _ in new_chunks:
            pad = off - f.tell()
            if pad > 0:
                f.write(b"\x00" * pad)
            f.write(payload)
        pad = new_dir_offset - f.tell()
        if pad > 0:
            f.write(b"\x00" * pad)
        f.write(old_dir_bytes)
        for _, _, entry in new_chunks:
            f.write(entry)
    os.replace(tmp_p, out_p)

    return out_p


def export_dice_zero_with_calc_to_dicernn(
    backbone: DiceZeroModel,
    calc_expert: CalcExpert,
    calc_layer: int,
    out_path: str | Path,
    tokenizer_json_path: str | Path,
    quantize_int8: bool = True,
    qarc_calibrated: bool = False,
    pretok_kind: int = DICERNN_PRETOK_SMOLLM2,
) -> Path:
    """Export `DiceZeroModel` + Coda Layer-k `CalcExpert` into a native C++ `.dicernn` binary."""
    with tempfile.TemporaryDirectory(prefix="dz_calc_exp_") as td:
        base_path = Path(td) / "base.dicernn"
        export_dice_zero_to_dicernn(
            backbone, base_path, tokenizer_json_path, quantize_int8=quantize_int8, pretok_kind=pretok_kind
        )
        return attach_calc_expert_to_dicernn(
            base_path, calc_expert, calc_layer, out_path, qarc_calibrated=qarc_calibrated
        )


def main() -> None:
    ap = argparse.ArgumentParser("Dice-Zero Stage 5 Frozen-Backbone Layer-k CalcExpert + QARC v2")
    ap.add_argument("--init-ckpt", required=True, help="Stage 3/4 Dice-Zero checkpoint (.pt)")
    ap.add_argument("--tok-json", default="results_gpu/smollm2_tokenizer.json")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--kernel-backend", default="auto", help="CUDA recurrence backend (auto, cuda_sram, ref_fp32)")
    ap.add_argument("--calc-layer", type=int, default=-1, help="Coda layer index (-1 = auto c_start)")
    ap.add_argument("--router-dim", type=int, default=256)
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--target-rt", type=float, default=0.04)
    ap.add_argument("--qarc-steps", type=int, default=100)
    ap.add_argument("--qarc-examples", type=int, default=32)
    ap.add_argument("--skip-qarc", action="store_true")
    ap.add_argument("--work-dir", default="/content/dice_zero_calc")
    ap.add_argument("--backup-dir", default="")
    ap.add_argument("--seed", type=int, default=303)
    args = ap.parse_args()

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        assert torch.cuda.is_available(), "--device cuda requested but CUDA is not available"
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = HFTokenizer.from_file(args.tok_json)

    ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = DiceZeroConfig(**ck["cfg"])
    cfg.kernel_backend = args.kernel_backend if device.type == "cuda" else "ref_fp32"
    cfg.use_mtp = False
    cfg.grad_checkpointing = False
    backbone = DiceZeroModel(cfg).to(device)
    sd_clean = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in ck["model"].items()}
    backbone.load_state_dict(sd_clean, strict=False)
    del ck
    gc.collect()

    calc_layer = args.calc_layer if args.calc_layer >= 0 else default_calc_layer(cfg)
    calc_expert = CalcExpert(d_model=cfg.d_model, n_digits=24, router_dim=args.router_dim).to(device)
    wrapper = DiceZeroWithCalcExpert(backbone, calc_expert, calc_layer)

    print(
        f"[Stage 5 CalcAttach] Layer={calc_layer}/{cfg.n_layers} | ALU={calc_expert.alu.weight_count():,} exact weights | "
        f"trainable={sum(p.numel() for n, p in calc_expert.named_parameters() if '.alu.' not in n and not n.startswith('alu.')):,}",
        flush=True,
    )

    train_res = train_calc_expert_frozen(
        wrapper,
        tok,
        device=device,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        target_rt=args.target_rt,
        seed=args.seed,
    )

    qarc_res: dict[str, Any] = {}
    qarc_done = False
    if not args.skip_qarc and args.qarc_steps > 0:
        # Offload frozen FP32 backbone during QARC v2 on 15GB T4 so INT8-simulated clone never OOMs!
        if device.type == "cuda":
            backbone.cpu()
            torch.cuda.empty_cache()
        qarc_res = qarc_v2_calibrate(
            backbone,
            calc_expert,
            calc_layer,
            tok,
            device=device,
            n_calib_examples=args.qarc_examples,
            calib_steps=args.qarc_steps,
            seed=args.seed + 5,
        )
        qarc_done = True
        print(f"[QARC v2] {json.dumps(qarc_res)}", flush=True)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None

    out_pt = work_dir / "ckpt_calc_latest.pt"
    tmp_pt = out_pt.with_suffix(".pt.tmp")
    torch.save(
        {
            "cfg": cfg.to_dict(),
            "model": {k: v.detach().cpu() for k, v in backbone.state_dict().items()},
            "calc_expert": {k: v.detach().cpu() for k, v in calc_expert.state_dict().items()},
            "calc_layer": calc_layer,
            "router_dim": args.router_dim,
            "train_metrics": {k: v for k, v in train_res.items() if k != "history"},
            "qarc_metrics": qarc_res,
        },
        tmp_pt,
    )
    os.replace(tmp_pt, out_pt)

    out_dicernn = work_dir / "dice_zero_calc_qarc_int8.dicernn"
    export_dice_zero_with_calc_to_dicernn(
        backbone,
        calc_expert,
        calc_layer,
        out_dicernn,
        args.tok_json,
        quantize_int8=True,
        qarc_calibrated=qarc_done,
    )
    if backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_pt, backup_dir / out_pt.name)
        shutil.copy2(out_dicernn, backup_dir / out_dicernn.name)
    print(f"[Stage 5 Done] Exported {out_dicernn} ({out_dicernn.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
