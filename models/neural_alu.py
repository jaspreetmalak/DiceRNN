"""
Frontier-Clean 100% Weight-Space Calculator Expert (`CalcExpert`, V4)
embedded directly inside `FrontierPureBlock` (DeepSeek-V3 style: Shared SwiGLU FFN + Routed CalcExpert!).

Zero external tools, zero Python `eval`/`ast`/`Fraction`, zero `x_emb` side-channels, zero tailpiece hacks!

Clean 3-Module Architecture:
  1. `Base10LinearALU` (42,030 exact compiled integer `nn.Linear + F.relu` 24-digit base-10 ALU weights):
       - Exact signed 24-digit `+`, `-`, `*`, `/`, `%`, base-10 shifts `W_shift_l^k`, and readout pointer.
  2. `CalcRouter` (single fused MoE-style router reading ONLY `h = norm2(x)` + `ctx`):
       - One `Linear(router_dim, INST_DIM)` instruction head sliced into `(mode, dig, op, s1, s2, dst, sop, wop)`.
  3. `CalcExpert` (ONE unified 16-slot 24-digit `mem_d/mem_s` bank serving BOTH stack & register ops +
       compositional English number-word primitives + re-entrant mid-sentence multi-readout!).
       - Sits inside Layer 5 alongside `SwiGLUFFN`: `x = x + ffn(h) + calc_expert(h, state)`.
       - Layers 6..7 sit AFTER `CalcExpert`, reading its residual output and weaving exact calculated
         numbers naturally into fluent English (`"It's 4."`, `"That would be 6."`, `"Maya has 8 apples."`,
         `"Lina has 26 teacups, so together they have 44 teacups."`)!
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
# Ensure repository root is importable when executed directly
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)


from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# Router modes (13 unified micro-ops)
MODE_NOP = 0
MODE_PUSH_NEW = 1         # Register mode: advance in_ptr -> mem[0..7], write 1st digit
MODE_PUSH_SAME = 2        # Register mode: shift mem[in_ptr] left, write digit
MODE_EXEC_SILENT = 3      # Register mode: mem[dst] = ALU(op, mem[s1], mem[s2]), dst in 0..11
MODE_EXEC_READ = 4        # Register mode: mem[dst] = ALU(op, mem[s1], mem[s2]), prime readout & emit ' '/' -'
MODE_READ_NEXT = 5        # Shared readout: emit next digit of read_d (or SYM_DONE -> return to idle prose!)
MODE_STACK_DIG_NEW = 6    # Stack mode: push 0 onto mem[0], write 1st digit
MODE_STACK_DIG_SAME = 7   # Stack mode: shift mem[0] left, write digit
MODE_STACK_OP = 8         # Stack mode: apply stack op in {+,-,*,/,%, (, ), FLUSH_READ}
MODE_WORD_REG_NEW = 9     # Register mode: advance in_ptr, reset (word_hi, word_lo), apply wop+dig -> mem[in_ptr]
MODE_WORD_REG_CONT = 10   # Register mode: continue (word_hi, word_lo) with wop+dig -> mem[in_ptr]
MODE_WORD_STACK_NEW = 11  # Stack mode: push mem[0], reset (word_hi, word_lo), apply wop+dig -> mem[0]
MODE_WORD_STACK_CONT = 12 # Stack mode: continue (word_hi, word_lo) with wop+dig -> mem[0]
NUM_MODES = 13

# Binary ALU op IDs
OP_ADD = 0
OP_SUB = 1
OP_MUL = 2
OP_DIV = 3
OP_MOD = 4
NUM_OPS = 5

# Stack op IDs (extends OP_ADD..OP_MOD with LPAREN, RPAREN, FLUSH_READ, CLEAR)
SOP_ADD = 0
SOP_SUB = 1
SOP_MUL = 2
SOP_DIV = 3
SOP_MOD = 4
SOP_LPAREN = 5
SOP_RPAREN = 6
SOP_FLUSH_READ = 7
SOP_CLEAR = 8       # Metacognitive stack wipe: clears partial/messy user stack before canonical rewrite!
NUM_STACK_OPS = 9

# Compositional Base-10 English Word-Number Primitives (100% causal, zero lookahead!)
WOP_UNIT = 0         # lo += d (0..9)
WOP_TEEN = 1         # lo += 10 + d (10..19; d=0 is +10 causal refinement for fourteen/sixteen/eighteen)
WOP_TEN = 2          # lo += 10 * d (20, 30, 40, 50, 70, 90)
WOP_PROMOTE_TEN = 3  # lo += 9 * d (causal refinement: sixty d=6 -> +54; eighty d=8 -> +72)
WOP_HUNDRED = 4      # lo = (1 if lo == 0 else lo) * 100
WOP_THOUSAND = 5     # hi += (1 if lo == 0 else lo) * 10^3; lo = 0
WOP_MILLION = 6      # hi += (1 if lo == 0 else lo) * 10^6; lo = 0
WOP_BILLION = 7      # hi += (1 if lo == 0 else lo) * 10^9; lo = 0
NUM_WORD_OPS = 8

# Unified 16-slot Memory Bank layout:
#   - Register mode: slots 0..7 inputs, 8..11 scratchpads, 12..15 constants {1, 2, 3, 100}
#   - Stack mode   : slots 0..15 Shunting-Yard value stack (mem[0] = top)
NUM_SLOTS = 16
NUM_REGS = NUM_SLOTS
NUM_IN_REGS = 8
NUM_WRITABLE_REGS = 12
SCRATCH_BASE = 8
REG_CONST_1 = 12
REG_CONST_2 = 13
REG_CONST_3 = 14
REG_CONST_100 = 15
STACK_DEPTH = NUM_SLOTS

SYM_POS_SPACE = 10   # ' ' (token 221)
SYM_NEG_MINUS = 11   # ' -' (token 1819)
SYM_DONE = 12        # Number finished -> return cleanly to language generation!
NUM_READ_SYMS = 13

# Context summary vector dimension:
# in_ptr(8) + exec_step(8) + last_op(5) + last_dst(12) + read_phase(3) + read_done(1) + stack_active(1) + word_active(1) = 39
CTX_DIM = 39


def _compile_triangle_bumps_1d(in_dim: int, weights_1d: torch.Tensor, bias_offset: float, values: list[int]):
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


# ---------------------------------------------------------------------------
# Module 1: Compiled Exact 24-Digit Base-10 Linear+ReLU ALU (42,030 Weights)
# ---------------------------------------------------------------------------

class Base10LinearALU(nn.Module):
    """
    100% Pure `nn.Linear + F.relu` Weight-Space 24-Digit Base-10 ALU (42,030 exact integer weights).
    Every arithmetic operation (`+`, `-`, 10's complement, `*`, `/`, `%`) runs strictly via
    `F.linear`, `F.relu`, and `torch.einsum` over `state_dict` weights.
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

    def divmod_signed(self, Da: torch.Tensor, Sa: torch.Tensor, Db: torch.Tensor, Sb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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


def int_to_reg_tensors(val: int, n_digits: int = 24, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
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
# Module 2: Clean Single-Trunk MoE Router (Reads ONLY `h = norm2(x)` + `ctx`!)
# ---------------------------------------------------------------------------

_INST_SPLITS = (NUM_MODES, 10, NUM_OPS, NUM_SLOTS, NUM_SLOTS, NUM_WRITABLE_REGS, NUM_STACK_OPS, NUM_WORD_OPS)
_INST_TOTAL = sum(_INST_SPLITS)


class CalcRouter(nn.Module):
    """Fused MoE-style instruction router reading ONLY the layer's normalized hidden state `h` + `ctx`."""

    def __init__(self, d_model: int, router_dim: int = 256):
        super().__init__()
        self.w_h = nn.Linear(d_model, router_dim)
        self.w_c = nn.Linear(CTX_DIM, router_dim, bias=False)
        self.norm = nn.LayerNorm(router_dim)
        self.inst_proj = nn.Linear(router_dim, _INST_TOTAL)
        with torch.no_grad():
            nn.init.normal_(self.inst_proj.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.inst_proj.bias)
            self.inst_proj.bias[MODE_NOP] = 4.0  # Starts cleanly gated off (NOP) at step 0!

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        # 100% backward-compatible upgrade: auto-insert zero row for SOP_CLEAR when loading legacy 8-sop checkpoints!
        w_key = prefix + "inst_proj.weight"
        b_key = prefix + "inst_proj.bias"
        sop_clear_idx = sum(_INST_SPLITS[:6]) + SOP_CLEAR  # index 80 (right after SOP_FLUSH_READ)
        if w_key in state_dict and state_dict[w_key].shape[0] == _INST_TOTAL - 1:
            old_w = state_dict[w_key]
            z_w = torch.zeros((1, old_w.shape[1]), dtype=old_w.dtype, device=old_w.device)
            state_dict[w_key] = torch.cat([old_w[:sop_clear_idx], z_w, old_w[sop_clear_idx:]], dim=0)
        if b_key in state_dict and state_dict[b_key].shape[0] == _INST_TOTAL - 1:
            old_b = state_dict[b_key]
            z_b = torch.full((1,), -2.0, dtype=old_b.dtype, device=old_b.device)
            state_dict[b_key] = torch.cat([old_b[:sop_clear_idx], z_b, old_b[sop_clear_idx:]], dim=0)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, h: torch.Tensor, ctx: torch.Tensor) -> tuple[torch.Tensor, ...]:
        rh = self.norm(F.silu(self.w_h(h) + self.w_c(ctx.to(dtype=h.dtype))))
        return torch.split(self.inst_proj(rh), _INST_SPLITS, dim=-1)


# ---------------------------------------------------------------------------
# Module 3: Unified Frontier-Clean `CalcExpert` (16-Slot Memory + Linear ALU)
# ---------------------------------------------------------------------------

class CalcExpert(nn.Module):
    """
    DeepSeek-V3-style Weight-Space Calculator Expert embedded inside `FrontierPureBlock`:
        h = norm2(x)
        x = x + ffn(h) + calc_expert(h, state)

    Unifies stack & register slots into ONE 16-slot 24-digit `mem_d/mem_s` bank, driven by
    `CalcRouter` + compiled `Base10LinearALU`. Zero `x_emb` side-channels, zero external tools,
    and re-entrant mid-sentence multi-readout (`SYM_DONE` returns cleanly to prose!).
    """

    def __init__(self, d_model: int, n_digits: int = 24, router_dim: int = 256):
        super().__init__()
        self.d_model = d_model
        self.n_digits = n_digits
        self.alu = Base10LinearALU(n_digits=n_digits)
        self.router = CalcRouter(d_model=d_model, router_dim=router_dim)

        # Unified 16-slot initial memory (slots 12..15 hold exact constants {1, 2, 3, 100})
        init_d = torch.zeros(NUM_SLOTS, n_digits, 10, dtype=torch.float32)
        init_d[:, :, 0] = 1.0
        init_s = torch.zeros(NUM_SLOTS, 2, dtype=torch.float32)
        init_s[:, 0] = 1.0
        for r_idx, c_val in [(REG_CONST_1, 1), (REG_CONST_2, 2), (REG_CONST_3, 3), (REG_CONST_100, 100)]:
            cd, cs = int_to_reg_tensors(c_val, n_digits=n_digits)
            init_d[r_idx], init_s[r_idx] = cd, cs
        self.register_buffer("INIT_MEM_D", init_d)
        self.register_buffer("INIT_MEM_S", init_s)

        # Pure matrix shift buffers for stack push/pop and input pointer advance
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

        # Base-10 compositional English word-number delta table: (4, 10, n_digits, 10)
        w_delta = torch.zeros(4, 10, n_digits, 10, dtype=torch.float32)
        for d_val in range(10):
            w_delta[WOP_UNIT, d_val] = int_to_reg_tensors(d_val, n_digits=n_digits)[0]
            w_delta[WOP_TEEN, d_val] = int_to_reg_tensors(10 + d_val, n_digits=n_digits)[0]
            w_delta[WOP_TEN, d_val] = int_to_reg_tensors(10 * d_val, n_digits=n_digits)[0]
            w_delta[WOP_PROMOTE_TEN, d_val] = int_to_reg_tensors(9 * d_val, n_digits=n_digits)[0]
        self.register_buffer("WORD_DELTA_TABLE", w_delta)
        self.register_buffer("ONE_D", int_to_reg_tensors(1, n_digits=n_digits)[0])

        # Output projections back into the block's residual stream (zero-init -> exact step-0 identity!)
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

        # --- Register Operations on Unified `mem_d[0..15]` ---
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
            D_res, S_res = self.alu.execute_batch(op_k, mem_d[idx_ex, s1_k], mem_s[idx_ex, s1_k], mem_d[idx_ex, s2_k], mem_s[idx_ex, s2_k])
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

        # --- Stack Operations on Unified `mem_d[0..15]` ---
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
            stack_active[idx_so, 0] = 1.0
            word_active[idx_so, 0] = 0.0

            idx_lp = idx_so[sop_k == SOP_LPAREN]
            if idx_lp.numel() > 0:
                ost_sh = torch.einsum("ij,bjk->bik", self.W_stack_push, op_st.index_select(0, idx_lp))
                ost_sh[:, 0] = 0.0
                ost_sh[:, 0, SOP_LPAREN] = 1.0
                op_st.index_copy_(0, idx_lp, ost_sh)
                op_depth[idx_lp, 0] = (op_depth[idx_lp, 0] + 1).clamp(max=STACK_DEPTH)

            is_bin_s = sop_k < NUM_OPS
            idx_bo = idx_so[is_bin_s]
            if idx_bo.numel() > 0:
                bo_ids = sop_k[is_bin_s]
                in_prec = self.alu.OP_PREC.index_select(0, bo_ids)
                for _ in range(STACK_DEPTH):
                    top_prec = (op_st[idx_bo, 0] * self.alu.OP_PREC).sum(dim=-1)
                    need_red = (op_depth[idx_bo, 0] > 0) & (val_depth[idx_bo, 0] >= 2) & (top_prec >= in_prec - 0.1) & (top_prec > 0.5)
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

        # --- Unified Compositional Word-Number Operations ---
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
                hi_in, lo_in,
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

        # --- Re-Entrant Digit Readout (`SYM_DONE` resets `read_phase` -> idle prose!) ---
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
        """MoE-gated residual contribution: exact zero on idle TinyStories (`state_active == 0`)."""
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
        calc_targets: dict[str, torch.Tensor] | None = None,
        detach_router: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = h.shape
        dev, dt = h.device, h.dtype

        if calc_targets is None:
            st0 = self.init_state(B, dev)
            ctx0 = self._extract_ctx(st0).unsqueeze(1).expand(B, T, -1)
            mode_lg0 = self.router(h.detach() if detach_router else h, ctx0)[0]
            if (mode_lg0.argmax(dim=-1) == MODE_NOP).all():
                return torch.zeros_like(h), torch.zeros((), device=dev, dtype=torch.float32)
            st = st0
            outs = []
            for t in range(T):
                rm = None if reset_mask is None else reset_mask[:, t]
                out_t, st = self.step(h[:, t], st, rm)
                outs.append(out_t)
            return torch.stack(outs, dim=1), torch.zeros((), device=dev, dtype=torch.float32)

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
        # Ironclad empty-stack guard: a flush misfire when val_depth == 0 is treated as a pure MODE_NOP
        # (never injects ctx/read bias into the residual stream and never logs a fake `CalcExpert = 0`!).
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


# Clean backward-compatible aliases
NeuralBase10ALU = Base10LinearALU
NeuralCalcSpace = CalcExpert
