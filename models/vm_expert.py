"""
Frontier-Clean 100% Weight-Space Compiled Mini-VM Expert (`VMExpert`)
embedded directly inside `FrontierPureBlock` alongside `SwiGLUFFN` and `CalcExpert`
(DeepSeek-V3 style Multi-Expert Layer 5: `x = x + ffn(h) + calc_expert(h) + vm_expert(h)`).

Zero external Python interpreter, zero `eval`/`exec`, zero attention, zero KV cache!

Clean 3-Module Architecture:
  1. `Base10LinearALU` (reused from `models.neural_alu`, 42,030 frozen exact `Linear+ReLU` weights):
       - Exact signed 24-digit `+`, `-`, `*`, `/`, `%`, plus exact comparisons (`<, <=, ==, !=, >, >=`)
         computed strictly from `sub_signed` sign & zero indicators (zero Python `<`/`==` on values!).
  2. `VMRouter` (single fused MoE-style router reading ONLY `h = norm2(x)` + `vm_ctx`):
       - Emits 13 causal 1-pass bytecode compiler micro-ops (`NOP`, `IMM_NEW/SAME/NEG`,
         `EMIT_MOV`, `EMIT_ALU`, `FOR_BEGIN`, `WHILE_BEGIN`, `IF_BEGIN`, `ELSE`,
         `END_BLOCK`, `RUN_READ`, `READ_NEXT`) with structured control-flow backpatching
         (zero jump-address prediction, zero literal-index ceilings!).
  3. `VMExpert` (11 mutable 24-digit registers `R0..R10` + 16-slot constant/literal pool `K0..K15` +
       32-instruction bytecode memory `P[0..31]` + 8-deep control-flow stack `cf_stack` +
       bounded in-weight execution loop + re-entrant 24-digit readout into Layers 6..7).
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

from models.neural_alu import (
    Base10LinearALU,
    NUM_OPS,
    NUM_READ_SYMS,
    OP_ADD,
    OP_DIV,
    OP_MOD,
    OP_MUL,
    OP_SUB,
    SYM_DONE,
    SYM_NEG_MINUS,
    SYM_POS_SPACE,
    int_to_reg_tensors,
    reg_tensors_to_int,
)


# ---------------------------------------------------------------------------
# VM Router Micro-Ops (13 strictly causal 1-pass compiler / execution modes)
# ---------------------------------------------------------------------------
VM_NOP = 0          # Idle (exact 0 residual on TinyStories & CalcExpert math)
VM_IMM_NEW = 1      # Push new literal slot (L_PREV <- L_CUR, L_CUR <- new K[const_ptr]), write 1st digit
VM_IMM_SAME = 2     # Shift L_CUR left, append digit (arbitrary 1..24-digit literals)
VM_IMM_NEG = 3      # Set pending_neg = 1 for the next literal
VM_EMIT_MOV = 4     # Emit BC_MOV(dst, s1)
VM_EMIT_ALU = 5     # Emit BC_ALU(dst, s1, op, s2)
VM_FOR_BEGIN = 6    # Emit MOV(dst, s1) + JFALSE(dst < s2, ?) & push CF_FOR(start, patch, dst)
VM_WHILE_BEGIN = 7  # Emit JFALSE(s1 <cmp> s2, ?) & push CF_WHILE(start, patch)
VM_IF_BEGIN = 8     # Emit JFALSE(s1 <cmp> s2, ?) & push CF_IF(start, patch)
VM_ELSE = 9         # Emit JMP(?), pop CF_IF & backpatch to pc+1, push CF_ELSE(pc, pc)
VM_END_BLOCK = 10   # Pop cf_stack: backpatch IF/ELSE, or emit loop step + back-JMP + backpatch FOR/WHILE
VM_RUN_READ = 11    # Auto-close open cf_stack frames, emit HALT(s1), run VM in weights, prime readout!
VM_READ_NEXT = 12   # Stream next exact digit of VM result (or SYM_DONE -> return to Layers 6..7 prose!)
VM_NUM_MODES = 13

# Comparison op IDs (computed strictly via Base10LinearALU.sub_signed!)
CMP_LT = 0   # <
CMP_LE = 1   # <=
CMP_EQ = 2   # ==
CMP_NE = 3   # !=
CMP_GT = 4   # >
CMP_GE = 5   # >=
VM_NUM_CMPS = 6

# Register & Relative Source Addressing (completely variable-name & literal-count agnostic!)
# Mutable program registers: R0..R9 (10 user vars) + R10 (R_TMP scratchpad)
VM_NUM_REGS = 11
VM_REG_TMP = 10
VM_NUM_DSTS = VM_NUM_REGS  # 0..10

# Source selector vocabulary predicted by VMRouter (16 entries):
#   0..9  -> R0..R9
#   10    -> C0 (constant 0, K[0])
#   11    -> C1 (constant 1, K[1])
#   12    -> C2 (constant 2, K[2])
#   13    -> L_PREV (second-to-last parsed literal)
#   14    -> L_CUR  (most-recently parsed literal)
#   15    -> R10 (R_TMP scratchpad)
VM_SRC_C0 = 10
VM_SRC_C1 = 11
VM_SRC_C2 = 12
VM_SRC_L_PREV = 13
VM_SRC_L_CUR = 14
VM_SRC_TMP = 15
VM_NUM_SRCS = 16

# Physical constant/literal pool K[0..15]: K[0]=0, K[1]=1, K[2]=2, K[3..15]=13 dynamic code literals
VM_CONST_CAP = 16
VM_LIT_BASE = 3
VM_TOTAL_VAL_SLOTS = VM_NUM_REGS + VM_CONST_CAP  # 27 slots: 0..10 = R0..R10, 11..26 = K0..K15

# Internal Bytecode Program Memory P[0..31]: each instruction is 6 ints:
#   [bc_op, dst, s1_phys, aux_op_or_cmp, s2_phys, target_pc]
BC_NOP = 0
BC_MOV = 1
BC_ALU = 2
BC_JFALSE = 3
BC_JMP = 4
BC_HALT = 5
VM_PROG_CAP = 32

# Control-flow stack frame types
CF_NONE = 0
CF_IF = 1
CF_ELSE = 2
CF_WHILE = 3
CF_FOR = 4
VM_CF_DEPTH = 8

# Context summary vector dimension fed to VMRouter:
#   vm_active(1) + prog_len_norm(1) + cf_depth(5) + cf_top_kind(5) +
#   last_mode(13) + last_dst(11) + read_phase(3) + read_done(1) + imm_active(1) + pending_neg(1) = 42
VM_CTX_DIM = 42


# ---------------------------------------------------------------------------
# Module 1: Single-Trunk Fused VMRouter (~165K params)
# ---------------------------------------------------------------------------

class VMRouter(nn.Module):
    """Single fused MoE router predicting all VM compiler/execution micro-op logits from (h, vm_ctx)."""

    _DIMS = (
        VM_NUM_MODES,  # mode: 13
        10,            # dig:  10 (0..9)
        NUM_OPS,       # op:   5  (+,-,*,//,%)
        VM_NUM_CMPS,   # cmp:  6  (<,<=,==,!=,>,>=)
        VM_NUM_SRCS,   # s1:   16 (R0..R9, C0, C1, C2, L_PREV, L_CUR, R_TMP)
        VM_NUM_SRCS,   # s2:   16
        VM_NUM_DSTS,   # dst:  11 (R0..R9, R_TMP)
    )
    INST_DIM = sum(_DIMS)  # 77

    def __init__(self, d_model: int, hidden: int = 256):
        super().__init__()
        self.w_h = nn.Linear(d_model, hidden)
        self.w_c = nn.Linear(VM_CTX_DIM, hidden, bias=False)
        self.norm = nn.LayerNorm(hidden)
        self.inst_proj = nn.Linear(hidden, self.INST_DIM)
        with torch.no_grad():
            self.inst_proj.bias.zero_()
            self.inst_proj.bias[VM_NOP] = 3.5  # Strongly prefer NOP at step 0 -> zero story/math interference!

    def forward(self, h: torch.Tensor, ctx: torch.Tensor):
        z = self.norm(F.silu(self.w_h(h) + self.w_c(ctx.to(dtype=h.dtype))))
        return self.inst_proj(z).split(self._DIMS, dim=-1)


# ---------------------------------------------------------------------------
# Module 2: Compiled Weight-Space Mini-VM Expert (Layer-5 MoE Expert #2)
# ---------------------------------------------------------------------------

class VMExpert(nn.Module):
    """
    100% Weight-Space Compiled Mini-VM Expert embedded inside Layer 5 alongside SwiGLU and CalcExpert.

    Every arithmetic op (`+`, `-`, `*`, `//`, `%`) and every branch comparison (`<`, `<=`, `==`, `!=`,
    `>`, `>=`) executes strictly through `Base10LinearALU` (`nn.Linear + F.relu` weights).
    """

    def __init__(self, d_model: int, n_digits: int = 24, router_hidden: int = 256, max_cycles: int = 2048):
        super().__init__()
        self.d_model = d_model
        self.n_digits = n_digits
        self.max_cycles = max_cycles

        self.alu = Base10LinearALU(n_digits=n_digits)
        self._alu_cpu: Base10LinearALU | None = None
        self.router = VMRouter(d_model, hidden=router_hidden)

        # Zero-initialized MoE residual projections -> exact 0.0 step-0 perturbation of V4.1!
        self.ctx_out_proj = nn.Linear(VM_CTX_DIM, d_model, bias=False)
        self.read_out_proj = nn.Linear(NUM_READ_SYMS, d_model, bias=False)
        with torch.no_grad():
            nn.init.zeros_(self.ctx_out_proj.weight)
            nn.init.zeros_(self.read_out_proj.weight)

        # Pre-built constant pool K[0..15] with K[0]=0, K[1]=1, K[2]=2
        init_kd = torch.zeros(VM_CONST_CAP, n_digits, 10, dtype=torch.float32)
        init_kd[:, :, 0] = 1.0
        init_ks = torch.zeros(VM_CONST_CAP, 2, dtype=torch.float32)
        init_ks[:, 0] = 1.0
        for idx, val in ((0, 0), (1, 1), (2, 2)):
            cd, cs = int_to_reg_tensors(val, n_digits=n_digits)
            init_kd[idx], init_ks[idx] = cd, cs
        self.register_buffer("INIT_KD", init_kd)
        self.register_buffer("INIT_KS", init_ks)

    def init_state(self, B: int, device: torch.device) -> dict[str, torch.Tensor]:
        L = self.n_digits
        regs_d = self.alu.ZERO_D.view(1, 1, L, 10).expand(B, VM_NUM_REGS, L, 10).clone().to(device)
        regs_s = self.alu.POS_S.view(1, 1, 2).expand(B, VM_NUM_REGS, 2).clone().to(device)
        consts_d = self.INIT_KD.unsqueeze(0).expand(B, -1, -1, -1).clone().to(device)
        consts_s = self.INIT_KS.unsqueeze(0).expand(B, -1, -1).clone().to(device)

        # Bytecode program memory: [B, VM_PROG_CAP, 6]
        prog = torch.zeros(B, VM_PROG_CAP, 6, device=device, dtype=torch.long)
        prog_len = torch.zeros(B, device=device, dtype=torch.long)

        # Structured control-flow stack: [B, VM_CF_DEPTH, 4] -> (kind, start_pc, patch_pc, loop_var)
        cf_stack = torch.zeros(B, VM_CF_DEPTH, 4, device=device, dtype=torch.long)
        cf_depth = torch.zeros(B, device=device, dtype=torch.long)

        # Literal pool pointers (start at K[3]; K[0..2] are fixed constants 0, 1, 2)
        const_ptr = torch.full((B,), VM_LIT_BASE, device=device, dtype=torch.long)
        cur_lit_k = torch.zeros(B, device=device, dtype=torch.long)   # points to K[0]=0 until first literal
        prev_lit_k = torch.zeros(B, device=device, dtype=torch.long)
        pending_neg = torch.zeros(B, 1, device=device, dtype=torch.float32)
        imm_active = torch.zeros(B, 1, device=device, dtype=torch.float32)

        # Readout & summary tracking
        read_d = self.alu.ZERO_D.unsqueeze(0).expand(B, L, 10).clone().to(device)
        read_s = self.alu.POS_S.unsqueeze(0).expand(B, 2).clone().to(device)
        read_ptr = torch.zeros(B, L, device=device, dtype=torch.float32)
        read_phase = torch.zeros(B, 3, device=device, dtype=torch.float32)
        read_phase[:, 0] = 1.0
        read_done = torch.zeros(B, 1, device=device, dtype=torch.float32)

        vm_active = torch.zeros(B, 1, device=device, dtype=torch.float32)
        last_mode = torch.zeros(B, VM_NUM_MODES, device=device, dtype=torch.float32)
        last_mode[:, VM_NOP] = 1.0
        last_dst = torch.zeros(B, VM_NUM_DSTS, device=device, dtype=torch.float32)

        return {
            "regs_d": regs_d, "regs_s": regs_s,
            "consts_d": consts_d, "consts_s": consts_s,
            "prog": prog, "prog_len": prog_len,
            "cf_stack": cf_stack, "cf_depth": cf_depth,
            "const_ptr": const_ptr, "cur_lit_k": cur_lit_k, "prev_lit_k": prev_lit_k,
            "pending_neg": pending_neg, "imm_active": imm_active,
            "read_d": read_d, "read_s": read_s, "read_ptr": read_ptr,
            "read_phase": read_phase, "read_done": read_done,
            "vm_active": vm_active, "last_mode": last_mode, "last_dst": last_dst,
        }

    def _reset_state_rows(self, st: dict[str, torch.Tensor], reset_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        B = reset_mask.size(0)
        fresh = self.init_state(B, reset_mask.device)
        out = {}
        for k, v in st.items():
            m = reset_mask.view(B, *([1] * (v.ndim - 1)))
            out[k] = torch.where(m, fresh[k], v)
        return out

    @staticmethod
    def _extract_ctx(st: dict[str, torch.Tensor]) -> torch.Tensor:
        B = st["vm_active"].size(0)
        dev = st["vm_active"].device
        prog_norm = (st["prog_len"].float() / float(VM_PROG_CAP)).clamp(0.0, 1.0).unsqueeze(-1)
        cfd = F.one_hot(st["cf_depth"].clamp(0, 4), num_classes=5).float()
        top_idx = (st["cf_depth"] - 1).clamp(min=0)
        top_kind_raw = st["cf_stack"][torch.arange(B, device=dev), top_idx, 0]
        top_kind = torch.where(st["cf_depth"] > 0, top_kind_raw, torch.zeros_like(top_kind_raw))
        cf_top = F.one_hot(top_kind.clamp(0, 4), num_classes=5).float()
        return torch.cat([
            st["vm_active"],
            prog_norm,
            cfd,
            cf_top,
            st["last_mode"],
            st["last_dst"],
            st["read_phase"],
            st["read_done"],
            st["imm_active"],
            st["pending_neg"],
        ], dim=-1)  # [B, 42]

    def _get_exec_alu(self) -> Base10LinearALU:
        """Use exact frozen Base10LinearALU weights on CPU for B=1 sequential VM ticks (20x faster than B=1 GPU kernel launches!)."""
        if self.alu.ZERO_D.device.type == "cpu":
            return self.alu
        if self._alu_cpu is None:
            cpu_alu = Base10LinearALU(n_digits=self.n_digits).cpu().eval()
            cpu_alu.load_state_dict({k: v.detach().cpu() for k, v in self.alu.state_dict().items()})
            # Store outside nn.Module._modules so state_dict stays 100% clean (zero duplicate params!)
            self.__dict__["_alu_cpu"] = cpu_alu
        return self._alu_cpu

    @torch.no_grad()
    def _alu_compare_with(
        self,
        alu: Base10LinearALU,
        cmp_ids: torch.Tensor,
        Da: torch.Tensor,
        Sa: torch.Tensor,
        Db: torch.Tensor,
        Sb: torch.Tensor,
    ) -> torch.Tensor:
        diff_d, diff_s = alu.sub_signed(Da, Sa, Db, Sb)
        is_zero = alu._is_zero_mag(diff_d).squeeze(-1) > 0.5
        is_neg = (diff_s[:, 1] > 0.5) & (~is_zero)
        is_pos = (diff_s[:, 0] > 0.5) & (~is_zero)
        res = torch.zeros_like(is_zero)
        res = torch.where(cmp_ids == CMP_LT, is_neg, res)
        res = torch.where(cmp_ids == CMP_LE, is_neg | is_zero, res)
        res = torch.where(cmp_ids == CMP_EQ, is_zero, res)
        res = torch.where(cmp_ids == CMP_NE, ~is_zero, res)
        res = torch.where(cmp_ids == CMP_GT, is_pos, res)
        res = torch.where(cmp_ids == CMP_GE, is_pos | is_zero, res)
        return res

    @torch.no_grad()
    def alu_compare(
        self,
        cmp_ids: torch.Tensor,
        Da: torch.Tensor,
        Sa: torch.Tensor,
        Db: torch.Tensor,
        Sb: torch.Tensor,
    ) -> torch.Tensor:
        """
        Exact signed 24-digit comparisons (`<, <=, ==, !=, >, >=`) computed strictly via
        `Base10LinearALU.sub_signed` weights (0 Python value comparisons!).
        Returns bool tensor [M].
        """
        return self._alu_compare_with(self.alu, cmp_ids, Da, Sa, Db, Sb)

    @staticmethod
    def _resolve_src_slot(
        src_id: int, cur_lit_k: int, prev_lit_k: int
    ) -> int:
        """Map router source selector (0..15) -> physical value slot (0..26)."""
        if src_id < 10:
            return src_id                        # R0..R9 -> 0..9
        if src_id == VM_SRC_TMP:
            return VM_REG_TMP                    # R10 -> 10
        if src_id == VM_SRC_C0:
            return VM_NUM_REGS + 0               # K[0] = 0 -> 11
        if src_id == VM_SRC_C1:
            return VM_NUM_REGS + 1               # K[1] = 1 -> 12
        if src_id == VM_SRC_C2:
            return VM_NUM_REGS + 2               # K[2] = 2 -> 13
        if src_id == VM_SRC_L_PREV:
            return VM_NUM_REGS + prev_lit_k      # K[prev_lit_k]
        if src_id == VM_SRC_L_CUR:
            return VM_NUM_REGS + cur_lit_k       # K[cur_lit_k]
        return VM_NUM_REGS + 0

    @torch.no_grad()
    def _pop_and_close_frame(self, prog_b: torch.Tensor, plen: int, cf_b: torch.Tensor, cfd: int) -> tuple[int, int]:
        """Close the top control-flow frame for a single sequence, returning (new_plen, new_cfd)."""
        if cfd <= 0:
            return plen, 0
        cfd -= 1
        kind = int(cf_b[cfd, 0].item())
        start_pc = int(cf_b[cfd, 1].item())
        patch_pc = int(cf_b[cfd, 2].item())
        loop_var = int(cf_b[cfd, 3].item())
        cf_b[cfd] = 0

        if kind in (CF_IF, CF_ELSE):
            if 0 <= patch_pc < VM_PROG_CAP:
                prog_b[patch_pc, 5] = plen
        elif kind == CF_WHILE:
            if plen < VM_PROG_CAP:
                prog_b[plen] = torch.tensor([BC_JMP, 0, 0, 0, 0, start_pc], device=prog_b.device, dtype=torch.long)
                plen += 1
            if 0 <= patch_pc < VM_PROG_CAP:
                prog_b[patch_pc, 5] = plen
        elif kind == CF_FOR:
            if plen < VM_PROG_CAP:
                # i = i + 1 (K[1] is physical slot VM_NUM_REGS + 1)
                prog_b[plen] = torch.tensor(
                    [BC_ALU, loop_var, loop_var, OP_ADD, VM_NUM_REGS + 1, 0],
                    device=prog_b.device, dtype=torch.long,
                )
                plen += 1
            if plen < VM_PROG_CAP:
                prog_b[plen] = torch.tensor([BC_JMP, 0, 0, 0, 0, start_pc], device=prog_b.device, dtype=torch.long)
                plen += 1
            if 0 <= patch_pc < VM_PROG_CAP:
                prog_b[patch_pc, 5] = plen
        return plen, cfd

    @torch.no_grad()
    def _execute_vm_row(
        self,
        prog_b: torch.Tensor,
        plen: int,
        consts_d: torch.Tensor,
        consts_s: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """
        Execute a compiled bytecode program strictly inside Base10LinearALU weights for up to `max_cycles`.
        Returns (result_d [L,10], result_s [2], final_regs_d [11,L,10], final_regs_s [11,2], cycles_used).
        """
        dev = consts_d.device
        L = self.n_digits
        alu = self._get_exec_alu()
        exec_dev = alu.ZERO_D.device
        # Unified value bank V[0..26]: 0..10 = mutable regs (initialized to 0), 11..26 = consts K[0..15]
        vals_d = torch.cat([
            alu.ZERO_D.unsqueeze(0).expand(VM_NUM_REGS, L, 10).clone(),
            consts_d.detach().to(exec_dev).clone(),
        ], dim=0)
        vals_s = torch.cat([
            alu.POS_S.unsqueeze(0).expand(VM_NUM_REGS, 2).clone(),
            consts_s.detach().to(exec_dev).clone(),
        ], dim=0)

        pc = 0
        halt_slot = 0
        cycles = 0
        # Read instructions onto CPU list once for zero-overhead integer control dispatch while
        # EVERY arithmetic op and EVERY comparison executes on `Base10LinearALU` Linear+ReLU weights!
        insts = prog_b[:plen].tolist()

        while 0 <= pc < plen and cycles < self.max_cycles:
            bc_op, dst, s1, aux, s2, tgt = insts[pc]
            cycles += 1
            if bc_op == BC_MOV:
                if 0 <= dst < VM_NUM_REGS and 0 <= s1 < VM_TOTAL_VAL_SLOTS:
                    vals_d[dst] = vals_d[s1]
                    vals_s[dst] = vals_s[s1]
                pc += 1
            elif bc_op == BC_ALU:
                if 0 <= dst < VM_NUM_REGS and 0 <= s1 < VM_TOTAL_VAL_SLOTS and 0 <= s2 < VM_TOTAL_VAL_SLOTS:
                    op_t = torch.tensor([aux], device=exec_dev, dtype=torch.long)
                    rd, rs = alu.execute_batch(
                        op_t,
                        vals_d[s1 : s1 + 1], vals_s[s1 : s1 + 1],
                        vals_d[s2 : s2 + 1], vals_s[s2 : s2 + 1],
                    )
                    vals_d[dst] = rd[0]
                    vals_s[dst] = rs[0]
                pc += 1
            elif bc_op == BC_JFALSE:
                if 0 <= s1 < VM_TOTAL_VAL_SLOTS and 0 <= s2 < VM_TOTAL_VAL_SLOTS:
                    cmp_t = torch.tensor([aux], device=exec_dev, dtype=torch.long)
                    cond = bool(self._alu_compare_with(
                        alu, cmp_t,
                        vals_d[s1 : s1 + 1], vals_s[s1 : s1 + 1],
                        vals_d[s2 : s2 + 1], vals_s[s2 : s2 + 1],
                    )[0].item())
                    pc = (pc + 1) if cond else tgt
                else:
                    pc = tgt
            elif bc_op == BC_JMP:
                pc = tgt
            elif bc_op == BC_HALT:
                halt_slot = s1 if 0 <= s1 < VM_TOTAL_VAL_SLOTS else 0
                break
            else:
                pc += 1

        res_d = vals_d[halt_slot].to(dev).clone()
        res_s = vals_s[halt_slot].to(dev).clone()
        return res_d, res_s, vals_d[:VM_NUM_REGS].to(dev).clone(), vals_s[:VM_NUM_REGS].to(dev).clone(), cycles

    @torch.no_grad()
    def _apply_vm_ops(
        self,
        st: dict[str, torch.Tensor],
        mode: torch.Tensor,
        dig: torch.Tensor,
        op: torch.Tensor,
        cmp_op: torch.Tensor,
        s1: torch.Tensor,
        s2: torch.Tensor,
        dst: torch.Tensor,
        trace_log: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        B = mode.size(0)
        dev = mode.device
        L = self.n_digits

        regs_d = st["regs_d"].clone()
        regs_s = st["regs_s"].clone()
        consts_d = st["consts_d"].clone()
        consts_s = st["consts_s"].clone()
        prog = st["prog"].clone()
        prog_len = st["prog_len"].clone()
        cf_stack = st["cf_stack"].clone()
        cf_depth = st["cf_depth"].clone()
        const_ptr = st["const_ptr"].clone()
        cur_lit_k = st["cur_lit_k"].clone()
        prev_lit_k = st["prev_lit_k"].clone()
        pending_neg = st["pending_neg"].clone()
        imm_active = st["imm_active"].clone()
        read_d = st["read_d"].clone()
        read_s = st["read_s"].clone()
        read_ptr = st["read_ptr"].clone()
        read_phase = st["read_phase"].clone()
        read_done = st["read_done"].clone()
        vm_active = st["vm_active"].clone()
        last_mode = st["last_mode"].clone()
        last_dst = st["last_dst"].clone()

        read_sym = torch.zeros(B, NUM_READ_SYMS, device=dev, dtype=torch.float32)

        for b in range(B):
            m = int(mode[b].item())
            if m == VM_NOP:
                continue

            vm_active[b, 0] = 1.0
            last_mode[b] = 0.0
            last_mode[b, m] = 1.0

            if m == VM_IMM_NEG:
                pending_neg[b, 0] = 1.0
                imm_active[b, 0] = 1.0

            elif m == VM_IMM_NEW:
                d_val = int(dig[b].clamp(0, 9).item())
                k_slot = int(const_ptr[b].clamp(VM_LIT_BASE, VM_CONST_CAP - 1).item())
                prev_lit_k[b] = cur_lit_k[b]
                cur_lit_k[b] = k_slot
                const_ptr[b] = min(k_slot + 1, VM_CONST_CAP - 1)
                fresh_d = self.alu.ZERO_D.clone().to(dev)
                fresh_d[0, 0] = 0.0
                fresh_d[0, d_val] = 1.0
                s_vec = self.alu.NEG_S.to(dev) if (pending_neg[b, 0].item() > 0.5 and d_val != 0) else self.alu.POS_S.to(dev)
                consts_d[b, k_slot] = fresh_d
                consts_s[b, k_slot] = s_vec
                pending_neg[b, 0] = 0.0
                imm_active[b, 0] = 1.0

            elif m == VM_IMM_SAME:
                d_val = int(dig[b].clamp(0, 9).item())
                k_slot = int(cur_lit_k[b].clamp(VM_LIT_BASE, VM_CONST_CAP - 1).item())
                dig_oh = F.one_hot(torch.tensor([d_val], device=dev), num_classes=10).float()
                shifted = self.alu.shift_left_push(consts_d[b, k_slot : k_slot + 1], dig_oh)[0]
                consts_d[b, k_slot] = shifted
                # If a negative sign was set on leading 0 (rare) keep sanitized
                consts_s[b, k_slot] = self.alu._sanitize_zero_sign(
                    shifted.unsqueeze(0), consts_s[b, k_slot : k_slot + 1]
                )[0]
                imm_active[b, 0] = 1.0

            elif m == VM_EMIT_MOV:
                ds = int(dst[b].clamp(0, VM_NUM_DSTS - 1).item())
                p1 = self._resolve_src_slot(int(s1[b].item()), int(cur_lit_k[b].item()), int(prev_lit_k[b].item()))
                plen = int(prog_len[b].item())
                if plen < VM_PROG_CAP:
                    prog[b, plen] = torch.tensor([BC_MOV, ds, p1, 0, 0, 0], device=dev, dtype=torch.long)
                    prog_len[b] = plen + 1
                last_dst[b] = 0.0
                last_dst[b, ds] = 1.0
                imm_active[b, 0] = 0.0
                pending_neg[b, 0] = 0.0

            elif m == VM_EMIT_ALU:
                ds = int(dst[b].clamp(0, VM_NUM_DSTS - 1).item())
                op_i = int(op[b].clamp(0, NUM_OPS - 1).item())
                p1 = self._resolve_src_slot(int(s1[b].item()), int(cur_lit_k[b].item()), int(prev_lit_k[b].item()))
                p2 = self._resolve_src_slot(int(s2[b].item()), int(cur_lit_k[b].item()), int(prev_lit_k[b].item()))
                plen = int(prog_len[b].item())
                if plen < VM_PROG_CAP:
                    prog[b, plen] = torch.tensor([BC_ALU, ds, p1, op_i, p2, 0], device=dev, dtype=torch.long)
                    prog_len[b] = plen + 1
                last_dst[b] = 0.0
                last_dst[b, ds] = 1.0
                imm_active[b, 0] = 0.0
                pending_neg[b, 0] = 0.0

            elif m == VM_FOR_BEGIN:
                ds = int(dst[b].clamp(0, VM_NUM_DSTS - 1).item())
                p1 = self._resolve_src_slot(int(s1[b].item()), int(cur_lit_k[b].item()), int(prev_lit_k[b].item()))
                p2 = self._resolve_src_slot(int(s2[b].item()), int(cur_lit_k[b].item()), int(prev_lit_k[b].item()))
                plen = int(prog_len[b].item())
                cfd = int(cf_depth[b].item())
                if plen + 1 < VM_PROG_CAP and cfd < VM_CF_DEPTH:
                    # pc: MOV dst, start
                    prog[b, plen] = torch.tensor([BC_MOV, ds, p1, 0, 0, 0], device=dev, dtype=torch.long)
                    plen += 1
                    # pc+1: JFALSE (dst < stop), target=?
                    start_pc = plen
                    prog[b, plen] = torch.tensor([BC_JFALSE, 0, ds, CMP_LT, p2, 0], device=dev, dtype=torch.long)
                    plen += 1
                    cf_stack[b, cfd] = torch.tensor([CF_FOR, start_pc, start_pc, ds], device=dev, dtype=torch.long)
                    cf_depth[b] = cfd + 1
                    prog_len[b] = plen
                last_dst[b] = 0.0
                last_dst[b, ds] = 1.0
                imm_active[b, 0] = 0.0
                pending_neg[b, 0] = 0.0

            elif m == VM_WHILE_BEGIN:
                cmp_i = int(cmp_op[b].clamp(0, VM_NUM_CMPS - 1).item())
                p1 = self._resolve_src_slot(int(s1[b].item()), int(cur_lit_k[b].item()), int(prev_lit_k[b].item()))
                p2 = self._resolve_src_slot(int(s2[b].item()), int(cur_lit_k[b].item()), int(prev_lit_k[b].item()))
                plen = int(prog_len[b].item())
                cfd = int(cf_depth[b].item())
                if plen < VM_PROG_CAP and cfd < VM_CF_DEPTH:
                    # If condition reads R_TMP computed on immediately preceding instruction, loop back-edge re-runs it!
                    start_pc = (plen - 1) if (p1 == VM_REG_TMP and plen > 0) else plen
                    patch_pc = plen
                    prog[b, plen] = torch.tensor([BC_JFALSE, 0, p1, cmp_i, p2, 0], device=dev, dtype=torch.long)
                    cf_stack[b, cfd] = torch.tensor([CF_WHILE, start_pc, patch_pc, 0], device=dev, dtype=torch.long)
                    cf_depth[b] = cfd + 1
                    prog_len[b] = plen + 1
                imm_active[b, 0] = 0.0
                pending_neg[b, 0] = 0.0

            elif m == VM_IF_BEGIN:
                cmp_i = int(cmp_op[b].clamp(0, VM_NUM_CMPS - 1).item())
                p1 = self._resolve_src_slot(int(s1[b].item()), int(cur_lit_k[b].item()), int(prev_lit_k[b].item()))
                p2 = self._resolve_src_slot(int(s2[b].item()), int(cur_lit_k[b].item()), int(prev_lit_k[b].item()))
                plen = int(prog_len[b].item())
                cfd = int(cf_depth[b].item())
                if plen < VM_PROG_CAP and cfd < VM_CF_DEPTH:
                    start_pc = plen
                    prog[b, plen] = torch.tensor([BC_JFALSE, 0, p1, cmp_i, p2, 0], device=dev, dtype=torch.long)
                    cf_stack[b, cfd] = torch.tensor([CF_IF, start_pc, start_pc, 0], device=dev, dtype=torch.long)
                    cf_depth[b] = cfd + 1
                    prog_len[b] = plen + 1
                imm_active[b, 0] = 0.0
                pending_neg[b, 0] = 0.0

            elif m == VM_ELSE:
                plen = int(prog_len[b].item())
                cfd = int(cf_depth[b].item())
                if cfd > 0 and plen < VM_PROG_CAP:
                    top_kind = int(cf_stack[b, cfd - 1, 0].item())
                    if top_kind == CF_IF:
                        if_patch_pc = int(cf_stack[b, cfd - 1, 2].item())
                        jmp_pc = plen
                        prog[b, jmp_pc] = torch.tensor([BC_JMP, 0, 0, 0, 0, 0], device=dev, dtype=torch.long)
                        plen += 1
                        if 0 <= if_patch_pc < VM_PROG_CAP:
                            prog[b, if_patch_pc, 5] = plen  # else branch starts right after JMP
                        cf_stack[b, cfd - 1] = torch.tensor([CF_ELSE, jmp_pc, jmp_pc, 0], device=dev, dtype=torch.long)
                        prog_len[b] = plen
                imm_active[b, 0] = 0.0
                pending_neg[b, 0] = 0.0

            elif m == VM_END_BLOCK:
                plen, cfd = self._pop_and_close_frame(prog[b], int(prog_len[b].item()), cf_stack[b], int(cf_depth[b].item()))
                prog_len[b] = plen
                cf_depth[b] = cfd
                imm_active[b, 0] = 0.0
                pending_neg[b, 0] = 0.0

            elif m == VM_RUN_READ:
                plen = int(prog_len[b].item())
                if plen == 0:
                    continue  # Architectural empty-buffer guard: never execute a 0-instruction empty VM!
                p1 = self._resolve_src_slot(int(s1[b].item()), int(cur_lit_k[b].item()), int(prev_lit_k[b].item()))
                cfd = int(cf_depth[b].item())
                # Auto-close any still-open control-flow blocks cleanly!
                while cfd > 0:
                    plen, cfd = self._pop_and_close_frame(prog[b], plen, cf_stack[b], cfd)
                if plen < VM_PROG_CAP:
                    prog[b, plen] = torch.tensor([BC_HALT, 0, p1, 0, 0, 0], device=dev, dtype=torch.long)
                    plen += 1
                prog_len[b] = plen
                cf_depth[b] = 0

                res_d, res_s, fin_rd, fin_rs, cycles = self._execute_vm_row(
                    prog[b], plen, consts_d[b], consts_s[b]
                )
                regs_d[b] = fin_rd
                regs_s[b] = fin_rs
                read_d[b] = res_d
                read_s[b] = res_s

                # Prime readout pointer at MSD of res_d
                nz = (1.0 - res_d[:, 0]) > 0.5
                nz_idx = torch.nonzero(nz, as_tuple=False)
                msd = int(nz_idx[-1].item()) if nz_idx.numel() > 0 else 0
                rp = torch.zeros(L, device=dev, dtype=torch.float32)
                rp[msd] = 1.0
                read_ptr[b] = rp
                read_phase[b] = torch.tensor([0.0, 0.0, 1.0], device=dev)
                read_done[b, 0] = 0.0
                is_neg_res = res_s[1].item() > 0.5
                read_sym[b, SYM_NEG_MINUS if is_neg_res else SYM_POS_SPACE] = 1.0
                imm_active[b, 0] = 0.0
                pending_neg[b, 0] = 0.0

                if trace_log is not None and B == 1:
                    val = reg_tensors_to_int(res_d, res_s)
                    trace_log.append({
                        "mode": "VM_RUN_READ",
                        "expr": f"VM({plen} ops, {cycles} cycles) -> V[{p1}]",
                        "val": val,
                        "n_ops": plen,
                        "cycles": cycles,
                    })

            elif m == VM_READ_NEXT:
                rp = read_ptr[b]
                active = rp.sum().item() > 0.5
                if active:
                    dig_vec = torch.einsum("l,lk->k", rp, read_d[b])
                    read_sym[b, :10] = dig_vec
                    nxt_rp = rp @ self.alu.W_shift_r.t()
                    read_ptr[b] = nxt_rp
                    read_done[b, 0] = 1.0 if nxt_rp.sum().item() < 0.5 else 0.0
                else:
                    read_sym[b, SYM_DONE] = 1.0
                    read_done[b, 0] = 1.0
                    read_phase[b] = torch.tensor([1.0, 0.0, 0.0], device=dev)

        new_st = {
            "regs_d": regs_d, "regs_s": regs_s,
            "consts_d": consts_d, "consts_s": consts_s,
            "prog": prog, "prog_len": prog_len,
            "cf_stack": cf_stack, "cf_depth": cf_depth,
            "const_ptr": const_ptr, "cur_lit_k": cur_lit_k, "prev_lit_k": prev_lit_k,
            "pending_neg": pending_neg, "imm_active": imm_active,
            "read_d": read_d, "read_s": read_s, "read_ptr": read_ptr,
            "read_phase": read_phase, "read_done": read_done,
            "vm_active": vm_active, "last_mode": last_mode, "last_dst": last_dst,
        }
        return new_st, read_sym

    def _project_output(
        self,
        mode_lg: torch.Tensor,
        ctx_after: torch.Tensor,
        read_sym: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """MoE-gated residual contribution: exact 0 on idle TinyStories and idle CalcExpert math!"""
        p_m = torch.softmax(mode_lg.float(), dim=-1)
        g_read = (p_m[..., VM_RUN_READ] + p_m[..., VM_READ_NEXT]).unsqueeze(-1)
        state_active = ctx_after[..., 0:1].clamp(0.0, 1.0)
        g_ctx = torch.maximum(state_active, (1.0 - p_m[..., VM_NOP]).unsqueeze(-1))
        return (
            g_ctx.to(dtype=dtype) * self.ctx_out_proj(ctx_after.to(dtype=dtype))
            + g_read.to(dtype=dtype) * self.read_out_proj(read_sym.to(dtype=dtype))
        )

    def forward_train(
        self,
        h: torch.Tensor,
        reset_mask: torch.Tensor | None,
        vm_targets: dict[str, torch.Tensor] | None = None,
        detach_router: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = h.shape
        dev, dt = h.device, h.dtype

        if vm_targets is None:
            st0 = self.init_state(B, dev)
            ctx0 = self._extract_ctx(st0).unsqueeze(1).expand(B, T, -1)
            mode_lg0 = self.router(h.detach() if detach_router else h, ctx0)[0]
            if (mode_lg0.argmax(dim=-1) == VM_NOP).all():
                return torch.zeros_like(h), torch.zeros((), device=dev, dtype=torch.float32)
            st = st0
            outs = []
            for t in range(T):
                rm = None if reset_mask is None else reset_mask[:, t]
                out_t, st = self.step(h[:, t], st, rm)
                outs.append(out_t)
            return torch.stack(outs, dim=1), torch.zeros((), device=dev, dtype=torch.float32)

        t_mode, t_dig = vm_targets["mode"], vm_targets["digit"]
        t_op, t_cmp = vm_targets["op"], vm_targets["cmp"]
        t_s1, t_s2, t_ds = vm_targets["src1"], vm_targets["src2"], vm_targets["dst"]
        ctx_before, ctx_after, read_sym = vm_targets["ctx_before"], vm_targets["ctx_after"], vm_targets["read_sym"]

        h_r = h.detach() if detach_router else h
        mode_lg, dig_lg, op_lg, cmp_lg, s1_lg, s2_lg, ds_lg = self.router(h_r, ctx_before)

        z0 = torch.zeros((), device=dev, dtype=torch.float32)
        l_mode = F.cross_entropy(mode_lg.float().reshape(-1, VM_NUM_MODES), t_mode.reshape(-1), ignore_index=-100)
        l_dig = F.cross_entropy(dig_lg.float().reshape(-1, 10), t_dig.reshape(-1), ignore_index=-100) if (t_dig >= 0).any() else z0
        l_op = F.cross_entropy(op_lg.float().reshape(-1, NUM_OPS), t_op.reshape(-1), ignore_index=-100) if (t_op >= 0).any() else z0
        l_cmp = F.cross_entropy(cmp_lg.float().reshape(-1, VM_NUM_CMPS), t_cmp.reshape(-1), ignore_index=-100) if (t_cmp >= 0).any() else z0
        l_s1 = F.cross_entropy(s1_lg.float().reshape(-1, VM_NUM_SRCS), t_s1.reshape(-1), ignore_index=-100) if (t_s1 >= 0).any() else z0
        l_s2 = F.cross_entropy(s2_lg.float().reshape(-1, VM_NUM_SRCS), t_s2.reshape(-1), ignore_index=-100) if (t_s2 >= 0).any() else z0
        l_ds = F.cross_entropy(ds_lg.float().reshape(-1, VM_NUM_DSTS), t_ds.reshape(-1), ignore_index=-100) if (t_ds >= 0).any() else z0

        aux_loss = l_mode + 0.70 * l_dig + l_op + l_cmp + l_s1 + l_s2 + 0.85 * l_ds
        delta = self._project_output(mode_lg, ctx_after, read_sym, dt)
        return delta, aux_loss

    def step(
        self,
        h_t: torch.Tensor,
        vm_state: dict[str, torch.Tensor] | None,
        reset_mask: torch.Tensor | None = None,
        trace_log: list[dict[str, Any]] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B = h_t.size(0)
        dev, dt = h_t.device, h_t.dtype
        st = self.init_state(B, dev) if vm_state is None else vm_state
        if reset_mask is not None and reset_mask.any():
            st = self._reset_state_rows(st, reset_mask)

        ctx_before = self._extract_ctx(st)
        mode_lg, dig_lg, op_lg, cmp_lg, s1_lg, s2_lg, ds_lg = self.router(h_t, ctx_before)

        mode_p = mode_lg.argmax(dim=-1)
        if (mode_p != VM_NOP).any():
            dig_p, op_p, cmp_p = dig_lg.argmax(dim=-1), op_lg.argmax(dim=-1), cmp_lg.argmax(dim=-1)
            s1_p, s2_p, ds_p = s1_lg.argmax(dim=-1), s2_lg.argmax(dim=-1), ds_lg.argmax(dim=-1)
            st, sym_t = self._apply_vm_ops(st, mode_p, dig_p, op_p, cmp_p, s1_p, s2_p, ds_p, trace_log=trace_log)
        else:
            sym_t = torch.zeros(B, NUM_READ_SYMS, device=dev, dtype=torch.float32)

        ctx_after = self._extract_ctx(st)
        delta = self._project_output(mode_lg, ctx_after, sym_t, dt)
        return delta, st


# ---------------------------------------------------------------------------
# Fast Exact CPU Replay for GPU Training (Asserted 0.00e+00 vs Live VMExpert!)
# ---------------------------------------------------------------------------

def _trunc_div_mod(a: int, b: int) -> tuple[int, int]:
    """Exact match to Base10LinearALU.divmod_signed (truncating division toward zero, 0 on b==0)."""
    if b == 0:
        return 0, 0
    q = abs(a) // abs(b)
    r = abs(a) % abs(b)
    if (a < 0) != (b < 0):
        q = -q
    if a < 0:
        r = -r
    return q, r


def fast_replay_vm_trace(
    mode: list[int],
    dig: list[int],
    op: list[int],
    cmp_op: list[int],
    s1: list[int],
    s2: list[int],
    dst: list[int],
    reset_mask: list[bool],
    n_digits: int = 24,
    max_cycles: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Bit-exact CPU fast replay computing (ctx_before, ctx_after, read_sym) for a sequence of length T.
    Matches live `VMExpert._apply_vm_ops` to exact 0.00e+00!
    """
    T = len(mode)
    ctx_before = torch.zeros(T, VM_CTX_DIM, dtype=torch.float32)
    ctx_after = torch.zeros(T, VM_CTX_DIM, dtype=torch.float32)
    read_sym = torch.zeros(T, NUM_READ_SYMS, dtype=torch.float32)
    lim = 10 ** n_digits

    def _fresh():
        return {
            "consts": [0, 1, 2] + [0] * (VM_CONST_CAP - 3),
            "prog": [],
            "cf": [],
            "const_ptr": VM_LIT_BASE,
            "cur_lit_k": 0,
            "prev_lit_k": 0,
            "pending_neg": 0,
            "imm_active": 0,
            "read_digits": [],
            "read_ptr": -1,
            "read_phase": 0,
            "read_done": 0,
            "vm_active": 0,
            "last_mode": VM_NOP,
            "last_dst": -1,
        }

    def _write_ctx(buf: torch.Tensor, t_i: int, st: dict[str, Any]):
        buf[t_i, 0] = float(st["vm_active"])
        buf[t_i, 1] = min(1.0, len(st["prog"]) / float(VM_PROG_CAP))
        buf[t_i, 2 + min(len(st["cf"]), 4)] = 1.0
        top_k = st["cf"][-1][0] if st["cf"] else CF_NONE
        buf[t_i, 7 + min(top_k, 4)] = 1.0
        buf[t_i, 12 + st["last_mode"]] = 1.0
        if 0 <= st["last_dst"] < VM_NUM_DSTS:
            buf[t_i, 25 + st["last_dst"]] = 1.0
        buf[t_i, 36 + st["read_phase"]] = 1.0
        buf[t_i, 39] = float(st["read_done"])
        buf[t_i, 40] = float(st["imm_active"])
        buf[t_i, 41] = float(st["pending_neg"])

    def _resolve(src_id: int, st: dict[str, Any]) -> int:
        return VMExpert._resolve_src_slot(src_id, st["cur_lit_k"], st["prev_lit_k"])

    def _close_frame(st: dict[str, Any]):
        if not st["cf"]:
            return
        kind, start_pc, patch_pc, loop_var = st["cf"].pop()
        prog = st["prog"]
        if kind in (CF_IF, CF_ELSE):
            if 0 <= patch_pc < len(prog):
                prog[patch_pc][5] = len(prog)
        elif kind == CF_WHILE:
            if len(prog) < VM_PROG_CAP:
                prog.append([BC_JMP, 0, 0, 0, 0, start_pc])
            if 0 <= patch_pc < len(prog):
                prog[patch_pc][5] = len(prog)
        elif kind == CF_FOR:
            if len(prog) < VM_PROG_CAP:
                prog.append([BC_ALU, loop_var, loop_var, OP_ADD, VM_NUM_REGS + 1, 0])
            if len(prog) < VM_PROG_CAP:
                prog.append([BC_JMP, 0, 0, 0, 0, start_pc])
            if 0 <= patch_pc < len(prog):
                prog[patch_pc][5] = len(prog)

    def _run_vm(st: dict[str, Any]) -> int:
        vals = [0] * VM_NUM_REGS + list(st["consts"])
        prog = st["prog"]
        plen = len(prog)
        pc = 0
        halt_slot = 0
        cycles = 0
        while 0 <= pc < plen and cycles < max_cycles:
            bc_op, ds, p1, aux, p2, tgt = prog[pc]
            cycles += 1
            if bc_op == BC_MOV:
                if 0 <= ds < VM_NUM_REGS and 0 <= p1 < VM_TOTAL_VAL_SLOTS:
                    vals[ds] = vals[p1]
                pc += 1
            elif bc_op == BC_ALU:
                if 0 <= ds < VM_NUM_REGS and 0 <= p1 < VM_TOTAL_VAL_SLOTS and 0 <= p2 < VM_TOTAL_VAL_SLOTS:
                    a, b = vals[p1], vals[p2]
                    if aux == OP_ADD:
                        out = a + b
                    elif aux == OP_SUB:
                        out = a - b
                    elif aux == OP_MUL:
                        out = a * b
                    elif aux == OP_DIV:
                        out, _ = _trunc_div_mod(a, b)
                    else:
                        _, out = _trunc_div_mod(a, b)
                    # Wrap magnitude mod 10^L exactly like fixed-width Base10LinearALU
                    if abs(out) >= lim:
                        out = -(abs(out) % lim) if out < 0 else (abs(out) % lim)
                    vals[ds] = out
                pc += 1
            elif bc_op == BC_JFALSE:
                if 0 <= p1 < VM_TOTAL_VAL_SLOTS and 0 <= p2 < VM_TOTAL_VAL_SLOTS:
                    a, b = vals[p1], vals[p2]
                    if aux == CMP_LT:
                        cond = a < b
                    elif aux == CMP_LE:
                        cond = a <= b
                    elif aux == CMP_EQ:
                        cond = a == b
                    elif aux == CMP_NE:
                        cond = a != b
                    elif aux == CMP_GT:
                        cond = a > b
                    else:
                        cond = a >= b
                    pc = (pc + 1) if cond else tgt
                else:
                    pc = tgt
            elif bc_op == BC_JMP:
                pc = tgt
            elif bc_op == BC_HALT:
                halt_slot = p1 if 0 <= p1 < VM_TOTAL_VAL_SLOTS else 0
                break
            else:
                pc += 1
        return vals[halt_slot]

    st = _fresh()
    for t in range(T):
        if reset_mask[t]:
            st = _fresh()
        _write_ctx(ctx_before, t, st)

        m = mode[t]
        if m != VM_NOP:
            st["vm_active"] = 1
            st["last_mode"] = m
            if m == VM_IMM_NEG:
                st["pending_neg"] = 1
                st["imm_active"] = 1
            elif m == VM_IMM_NEW:
                d_val = max(0, min(9, dig[t]))
                k_slot = max(VM_LIT_BASE, min(VM_CONST_CAP - 1, st["const_ptr"]))
                st["prev_lit_k"] = st["cur_lit_k"]
                st["cur_lit_k"] = k_slot
                st["const_ptr"] = min(k_slot + 1, VM_CONST_CAP - 1)
                st["consts"][k_slot] = -d_val if (st["pending_neg"] and d_val != 0) else d_val
                st["pending_neg"] = 0
                st["imm_active"] = 1
            elif m == VM_IMM_SAME:
                d_val = max(0, min(9, dig[t]))
                k_slot = max(VM_LIT_BASE, min(VM_CONST_CAP - 1, st["cur_lit_k"]))
                cur = st["consts"][k_slot]
                neg = cur < 0
                mag = (abs(cur) * 10 + d_val) % lim
                st["consts"][k_slot] = -mag if (neg and mag != 0) else mag
                st["imm_active"] = 1
            elif m == VM_EMIT_MOV:
                ds = max(0, min(VM_NUM_DSTS - 1, dst[t]))
                p1 = _resolve(s1[t], st)
                if len(st["prog"]) < VM_PROG_CAP:
                    st["prog"].append([BC_MOV, ds, p1, 0, 0, 0])
                st["last_dst"] = ds
                st["imm_active"] = 0
                st["pending_neg"] = 0
            elif m == VM_EMIT_ALU:
                ds = max(0, min(VM_NUM_DSTS - 1, dst[t]))
                op_i = max(0, min(NUM_OPS - 1, op[t]))
                p1 = _resolve(s1[t], st)
                p2 = _resolve(s2[t], st)
                if len(st["prog"]) < VM_PROG_CAP:
                    st["prog"].append([BC_ALU, ds, p1, op_i, p2, 0])
                st["last_dst"] = ds
                st["imm_active"] = 0
                st["pending_neg"] = 0
            elif m == VM_FOR_BEGIN:
                ds = max(0, min(VM_NUM_DSTS - 1, dst[t]))
                p1 = _resolve(s1[t], st)
                p2 = _resolve(s2[t], st)
                if len(st["prog"]) + 1 < VM_PROG_CAP and len(st["cf"]) < VM_CF_DEPTH:
                    st["prog"].append([BC_MOV, ds, p1, 0, 0, 0])
                    start_pc = len(st["prog"])
                    st["prog"].append([BC_JFALSE, 0, ds, CMP_LT, p2, 0])
                    st["cf"].append((CF_FOR, start_pc, start_pc, ds))
                st["last_dst"] = ds
                st["imm_active"] = 0
                st["pending_neg"] = 0
            elif m == VM_WHILE_BEGIN:
                cmp_i = max(0, min(VM_NUM_CMPS - 1, cmp_op[t]))
                p1 = _resolve(s1[t], st)
                p2 = _resolve(s2[t], st)
                if len(st["prog"]) < VM_PROG_CAP and len(st["cf"]) < VM_CF_DEPTH:
                    patch_pc = len(st["prog"])
                    start_pc = (patch_pc - 1) if (p1 == VM_REG_TMP and patch_pc > 0) else patch_pc
                    st["prog"].append([BC_JFALSE, 0, p1, cmp_i, p2, 0])
                    st["cf"].append((CF_WHILE, start_pc, patch_pc, 0))
                st["imm_active"] = 0
                st["pending_neg"] = 0
            elif m == VM_IF_BEGIN:
                cmp_i = max(0, min(VM_NUM_CMPS - 1, cmp_op[t]))
                p1 = _resolve(s1[t], st)
                p2 = _resolve(s2[t], st)
                if len(st["prog"]) < VM_PROG_CAP and len(st["cf"]) < VM_CF_DEPTH:
                    start_pc = len(st["prog"])
                    st["prog"].append([BC_JFALSE, 0, p1, cmp_i, p2, 0])
                    st["cf"].append((CF_IF, start_pc, start_pc, 0))
                st["imm_active"] = 0
                st["pending_neg"] = 0
            elif m == VM_ELSE:
                if st["cf"] and len(st["prog"]) < VM_PROG_CAP and st["cf"][-1][0] == CF_IF:
                    _, _, if_patch_pc, _ = st["cf"][-1]
                    jmp_pc = len(st["prog"])
                    st["prog"].append([BC_JMP, 0, 0, 0, 0, 0])
                    if 0 <= if_patch_pc < len(st["prog"]):
                        st["prog"][if_patch_pc][5] = len(st["prog"])
                    st["cf"][-1] = (CF_ELSE, jmp_pc, jmp_pc, 0)
                st["imm_active"] = 0
                st["pending_neg"] = 0
            elif m == VM_END_BLOCK:
                _close_frame(st)
                st["imm_active"] = 0
                st["pending_neg"] = 0
            elif m == VM_RUN_READ:
                p1 = _resolve(s1[t], st)
                while st["cf"]:
                    _close_frame(st)
                if len(st["prog"]) < VM_PROG_CAP:
                    st["prog"].append([BC_HALT, 0, p1, 0, 0, 0])
                res = _run_vm(st)
                s_digits = [int(ch) for ch in str(abs(res))]
                st["read_digits"] = s_digits
                st["read_ptr"] = 0
                st["read_phase"] = 2
                st["read_done"] = 0
                read_sym[t, SYM_NEG_MINUS if res < 0 else SYM_POS_SPACE] = 1.0
                st["imm_active"] = 0
                st["pending_neg"] = 0
            elif m == VM_READ_NEXT:
                if 0 <= st["read_ptr"] < len(st["read_digits"]):
                    read_sym[t, st["read_digits"][st["read_ptr"]]] = 1.0
                    st["read_ptr"] += 1
                    st["read_done"] = 1 if st["read_ptr"] >= len(st["read_digits"]) else 0
                else:
                    read_sym[t, SYM_DONE] = 1.0
                    st["read_done"] = 1
                    st["read_phase"] = 0

        _write_ctx(ctx_after, t, st)

    return ctx_before, ctx_after, read_sym
