"""
Frontier Pure-RNN Architecture Family (100% Pure Recurrence: 0 Attention Layers, 0 KV Cache).

All four architectures share the exact same Pre-Norm (`FusedRMSNormHIP`) residual stream,
SwiGLU FFN, document-isolated `Conv1d(k=4)` (`fused_conv4_silu_hip`), and tied softmax output head,
varying ONLY the recurrent memory cell so every architectural innovation is cleanly isolated:

  1. `kda`             : Coupled Vector-Decay DeltaNet (`kda_deltanet_hip`) — our strong baseline.
  2. `gendelta_vfirst` : RWKV-7-style Decoupled Erase/Write Delta Rule (`gendelta_hip`)
                         + Cross-Layer Value Residual (`v_first` skip from layer 0).
  3. `titans_momentum` : Titans-style 2nd-Order Surprise Momentum Matrix Memory (S_t, M_t)
                         (`titans_momentum_hip`) + Cross-Layer Value Residual (`v_first`).
  4. `ttt_mlp`         : Nonlinear 2-Layer SiLU MLP Neural Memory (W1, W2, M1, M2) updated online
                         via chunked Test-Time Training gradient descent with learned meta-init
                         (W1_0, W2_0) + Cross-Layer Value Residual (`v_first`).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
# Ensure repository root is importable when executed directly
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)


import contextlib
import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from hip_kernels import (
    FusedRMSNormHIP,
    fused_conv4_silu_hip,
    gendelta_hip,
    has_native_gpu_kernels,
    kda_deltanet_hip,
    titans_momentum_hip,
    ttt_mlp_hip,
)
from models.chunked_gendelta import chunked_gendelta_wy
from models.pure_rnn import DocIsolatedCausalConv1d, SwiGLUFFN, sample_logits
from models.sparse_moe import SparseMoEFFN
from models.neural_alu import CalcExpert
from models.vm_expert import VMExpert


PureCellKind = Literal["kda", "gendelta_vfirst", "titans_momentum", "ttt_mlp", "titans_ttt_mlp"]


@dataclass
class FrontierPureConfig:
    vocab_size: int = 4096
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6          # head_dim = 64 -> RDNA 4 2-Wave32 HIP kernels (or 32 for small algo)
    d_ff: int = 1024
    cell_kind: PureCellKind = "gendelta_vfirst"
    conv_kernel: int = 4
    ttt_chunk_size: int = 16  # Chunk size for online TTT-MLP neural memory updates
    ttt_mlp_mult: int = 1     # Hidden width multiplier for memory MLP (d_m = mult * head_dim)
    eos_id: int = 0
    dropout: float = 0.0
    tie_weights: bool = True
    calc_expert_layer: int = -1   # DeepSeek-V3 style MoE CalcExpert inside Block `k` (e.g. 5); -1 = off
    vm_expert_layer: int = -1     # DeepSeek-V3 style MoE VMExpert (Expert #2) inside Block `k` (e.g. 5); -1 = off
    calc_digits: int = 24
    vm_max_cycles: int = 2048
    use_calc_space: bool = False       # Legacy flag (unused when calc_expert_layer >= 0)
    stable_gates: bool = False         # True => FP32 recurrence/headnorm (bounds controlled by gate_mode)
    gate_mode: str = "legacy"          # "legacy" (0.985 if stable_gates else 1.0) | "long_stable" (fg<=0.9985, wd<=0.99)
    detach_router_input: bool = False  # Detach Layer-5 hidden state h entering CalcRouter/VMRouter (0 language gradient interference!)
    rms_norm_eps: float = 1e-6         # Matches Llama/SmolLM2 (1e-5) cleanly for MOHAWK/RADLADS weight transfer!
    # --- Design A: Looped Pure-RNN (2D Recurrence: Time x Depth, Shared Weights + Per-Loop States S[r, l]) ---
    # Default loop_iters=1 keeps 100% bit-exact backward compatibility with all existing unlooped checkpoints!
    loop_iters: int = 1                # Number of recurrent depth passes R over core blocks (1 = unlooped)
    loop_prelude_layers: int = 0       # Prelude layers before looped core (run once per token, sets v_first anchor)
    loop_coda_layers: int = 0          # Coda layers after looped core (run once per token; canonical Calc/VM home)
    loop_bptt_iters: int = 0           # Truncated BPTT across depth loops (0 = full BPTT; k>0 = grads on last k loops)
    loop_inject_mode: str = "gated"    # "gated" (bounded norm + prelude anchor) | "adapter" (Huginn concat) | "none"
    loop_max_iters: int = 0            # Step-embedding capacity (0 => max(loop_iters, 8)) for test-time loop scaling
    # --- Tensor-Core Chunked WY GenDelta ---
    use_chunked_wy: bool = False       # True => batched Tensor-Core Chunked WY scan (exact parity to gendelta_hip!)
    wy_chunk_size: int = 16            # Chunk size C for chunked_gendelta_wy (16 or 32)
    # --- DeepSeek-V3 Fine-Grained Sparse MoE FFN (0 = standard dense SwiGLUFFN) ---
    moe_num_experts: int = 0           # Routed SwiGLU experts per block (e.g. 8); 0 disables MoE
    moe_top_k: int = 2                 # Active routed experts per token
    moe_shared_d_ff: int = 0           # Shared expert width (0 => auto ~40% of d_ff, rounded to 32)
    moe_routed_d_ff: int = 0           # Per-routed-expert width (0 => auto iso-FLOP (d_ff - shared)//top_k)
    # --- Optional Q/K/A/V biases (matches Qwen2.5 self_attn biases for lossless MOHAWK transplant!) ---
    qkv_bias: bool = False


def _l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).sum(dim=-1, keepdim=True) + eps)


# ---------------------------------------------------------------------------
# Cell 1: Coupled KDA-DeltaNet Baseline
# ---------------------------------------------------------------------------

class KDACell(nn.Module):
    def __init__(self, d_model: int, n_heads: int, conv_kernel: int = 4, dropout: float = 0.0):
        super().__init__()
        self.d_model, self.n_heads, self.head_dim = d_model, n_heads, d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.conv_q = DocIsolatedCausalConv1d(d_model, conv_kernel)
        self.conv_k = DocIsolatedCausalConv1d(d_model, conv_kernel)
        self.conv_v = DocIsolatedCausalConv1d(d_model, conv_kernel)

        rank = max(24, d_model // 4)
        self.gamma_down = nn.Linear(d_model, rank, bias=False)
        self.gamma_up = nn.Linear(rank, d_model, bias=True)
        with torch.no_grad():
            hs = torch.linspace(0.8, 4.5, n_heads).unsqueeze(1)
            cj = torch.linspace(-0.25, 0.25, self.head_dim).unsqueeze(0)
            self.gamma_up.bias.copy_((hs + cj).reshape(-1))
            nn.init.normal_(self.gamma_up.weight, std=0.02)

        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        with torch.no_grad():
            self.beta_proj.bias.copy_(torch.linspace(-0.5, 0.5, n_heads))
            nn.init.normal_(self.beta_proj.weight, std=0.02)

        self.head_norm = FusedRMSNormHIP(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def _conv_silu(self, conv, proj, x, doc_ids):
        z = proj(x)
        if x.is_cuda and has_native_gpu_kernels() and conv.kernel_size == 4:
            return fused_conv4_silu_hip(z, conv.weight, conv.bias, doc_ids)
        return F.silu(conv(z, doc_ids))

    def forward(self, x, doc_ids=None, reset_mask=None, v_first=None):
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        q = _l2_norm(self._conv_silu(self.conv_q, self.q_proj, x, doc_ids).view(B, T, H, Dh).transpose(1, 2))
        k = _l2_norm(self._conv_silu(self.conv_k, self.k_proj, x, doc_ids).view(B, T, H, Dh).transpose(1, 2))
        v = self._conv_silu(self.conv_v, self.v_proj, x, doc_ids).view(B, T, H, Dh).transpose(1, 2)
        g = F.silu(self.g_proj(x))
        gamma = torch.sigmoid(self.gamma_up(F.silu(self.gamma_down(x)))).view(B, T, H, Dh).transpose(1, 2)
        beta = (2.0 * torch.sigmoid(self.beta_proj(x))).transpose(1, 2)

        if x.is_cuda and has_native_gpu_kernels():
            y = kda_deltanet_hip(q, k, v, gamma, beta, reset_mask)
        else:
            S = torch.zeros(B, H, Dh, Dh, device=x.device, dtype=torch.float32)
            ys = []
            for t in range(T):
                if reset_mask is not None:
                    S = S * (~reset_mask[:, t]).to(torch.float32).view(B, 1, 1, 1)
                Sd = gamma[:, :, t].float().unsqueeze(-1) * S
                pr = torch.einsum("bhk,bhkv->bhv", k[:, :, t].float(), Sd)
                dl = beta[:, :, t].float().unsqueeze(-1) * (v[:, :, t].float() - pr)
                S = Sd + torch.einsum("bhk,bhv->bhkv", k[:, :, t].float(), dl)
                ys.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t].float(), S).to(x.dtype))
            y = torch.stack(ys, dim=2)

        y = self.head_norm(y).transpose(1, 2).contiguous().view(B, T, D)
        return self.dropout(self.o_proj(g * y)), v_first

    def step(self, x_t, state, reset_mask=None, v_first=None):
        B, D = x_t.shape
        H, Dh = self.n_heads, self.head_dim
        q_c, cq = self.conv_q.step(self.q_proj(x_t), None if state is None else state["cq"], reset_mask)
        k_c, ck = self.conv_k.step(self.k_proj(x_t), None if state is None else state["ck"], reset_mask)
        v_c, cv = self.conv_v.step(self.v_proj(x_t), None if state is None else state["cv"], reset_mask)
        q, k, v = _l2_norm(F.silu(q_c).view(B, H, Dh)).float(), _l2_norm(F.silu(k_c).view(B, H, Dh)).float(), F.silu(v_c).view(B, H, Dh).float()
        g = F.silu(self.g_proj(x_t))
        gamma = torch.sigmoid(self.gamma_up(F.silu(self.gamma_down(x_t)))).view(B, H, Dh).float()
        beta = (2.0 * torch.sigmoid(self.beta_proj(x_t))).float()

        S = torch.zeros(B, H, Dh, Dh, device=x_t.device, dtype=torch.float32) if state is None else state["S"]
        if reset_mask is not None and reset_mask.any():
            S = S * (~reset_mask).to(torch.float32).view(B, 1, 1, 1)
        Sd = gamma.unsqueeze(-1) * S
        pr = torch.einsum("bhk,bhkv->bhv", k, Sd)
        dl = beta.unsqueeze(-1) * (v - pr)
        Sn = Sd + torch.einsum("bhk,bhv->bhkv", k, dl)
        y = self.head_norm(torch.einsum("bhk,bhkv->bhv", q, Sn).to(x_t.dtype)).reshape(B, D)
        return self.o_proj(g * y), {"cq": cq, "ck": ck, "cv": cv, "S": Sn}, v_first


# ---------------------------------------------------------------------------
# Cell 2: Decoupled Erase/Write GenDelta + v_first Cross-Layer Value Residual
# ---------------------------------------------------------------------------

class GenDeltaVFirstCell(nn.Module):
    """
    Generalized Decoupled Delta-Rule Cell (RWKV-7 lineage) accelerated by `gendelta_hip`:
      - Separate erase direction `a_t` (with rate `beta_e` in (0, 2)) & write key `k_t` (`beta_w` in (0, 2))
      - Cross-layer value residual (`v_first`) from Layer 0 for lossless deep token fidelity
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        layer_idx: int,
        conv_kernel: int = 4,
        dropout: float = 0.0,
        use_chunked_wy: bool = False,
        wy_chunk_size: int = 16,
        qkv_bias: bool = False,
    ):
        super().__init__()
        self.d_model, self.n_heads, self.head_dim = d_model, n_heads, d_model // n_heads
        self.layer_idx = layer_idx
        self.use_chunked_wy = bool(use_chunked_wy)
        self.wy_chunk_size = int(wy_chunk_size)

        self.q_proj = nn.Linear(d_model, d_model, bias=qkv_bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=qkv_bias)
        self.a_proj = nn.Linear(d_model, d_model, bias=qkv_bias)  # Dedicated erase-key projection!
        self.v_proj = nn.Linear(d_model, d_model, bias=qkv_bias)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)

        self.conv_q = DocIsolatedCausalConv1d(d_model, conv_kernel)
        self.conv_k = DocIsolatedCausalConv1d(d_model, conv_kernel)
        self.conv_a = DocIsolatedCausalConv1d(d_model, conv_kernel)
        self.conv_v = DocIsolatedCausalConv1d(d_model, conv_kernel)
        # Residual-decoupled erase direction: a = L2Norm(k_raw + a_scale * a_delta)
        # Starts on the exact DeltaNet manifold (a ~= k) at step 0, then decouples freely!
        self.a_scale = nn.Parameter(torch.full((d_model,), 0.05))

        # Cross-layer value residual gate (active on layers >= 1)
        if layer_idx > 0:
            self.vres_gate = nn.Linear(d_model, d_model, bias=True)
            with torch.no_grad():
                self.vres_gate.bias.fill_(-1.5)  # Start gentle (~18% blend with layer-0 v_first)
                nn.init.normal_(self.vres_gate.weight, std=0.02)

        rank = max(24, d_model // 4)
        self.gamma_down = nn.Linear(d_model, rank, bias=False)
        self.gamma_up = nn.Linear(rank, d_model, bias=True)
        with torch.no_grad():
            hs = torch.linspace(0.8, 4.5, n_heads).unsqueeze(1)
            cj = torch.linspace(-0.25, 0.25, self.head_dim).unsqueeze(0)
            self.gamma_up.bias.copy_((hs + cj).reshape(-1))
            nn.init.normal_(self.gamma_up.weight, std=0.02)

        self.beta_e_proj = nn.Linear(d_model, n_heads, bias=True)
        self.beta_w_proj = nn.Linear(d_model, n_heads, bias=True)
        with torch.no_grad():
            self.beta_e_proj.bias.copy_(torch.linspace(-0.5, 0.5, n_heads))
            self.beta_w_proj.bias.copy_(torch.linspace(-0.5, 0.5, n_heads))
            nn.init.normal_(self.beta_e_proj.weight, std=0.02)
            nn.init.normal_(self.beta_w_proj.weight, std=0.02)

        self.head_norm = FusedRMSNormHIP(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def _conv_silu_z(self, conv, z, doc_ids):
        is_compiling = bool(getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)())
        if z.is_cuda and has_native_gpu_kernels() and conv.kernel_size == 4 and (not is_compiling):
            return fused_conv4_silu_hip(z, conv.weight, conv.bias, doc_ids)
        return F.silu(conv(z, doc_ids))

    def _conv_silu(self, conv, proj, x, doc_ids):
        return self._conv_silu_z(conv, proj(x), doc_ids)

    def forward(self, x, doc_ids=None, reset_mask=None, v_first=None):
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        # Fuse Q/K/A/V/G into ONE single Tensor-Core GEMM (5x less input-x read traffic, zero state_dict change!)
        if type(self.q_proj) is nn.Linear and type(self.g_proj) is nn.Linear:
            w_qkavg = torch.cat(
                [self.q_proj.weight, self.k_proj.weight, self.a_proj.weight, self.v_proj.weight, self.g_proj.weight],
                dim=0,
            )
            if self.q_proj.bias is not None:
                b_qkavg = torch.cat(
                    [
                        self.q_proj.bias,
                        self.k_proj.bias,
                        self.a_proj.bias,
                        self.v_proj.bias,
                        torch.zeros_like(self.q_proj.bias),
                    ],
                    dim=0,
                )
            else:
                b_qkavg = None
            zq, zk, za, zv, zg = F.linear(x, w_qkavg, b_qkavg).chunk(5, dim=-1)
            q = _l2_norm(self._conv_silu_z(self.conv_q, zq, doc_ids).view(B, T, H, Dh).transpose(1, 2))
            k_raw = self._conv_silu_z(self.conv_k, zk, doc_ids)
            a_delta = self._conv_silu_z(self.conv_a, za, doc_ids)
            v_raw = self._conv_silu_z(self.conv_v, zv, doc_ids)
            g = F.silu(zg)
        else:
            q = _l2_norm(self._conv_silu(self.conv_q, self.q_proj, x, doc_ids).view(B, T, H, Dh).transpose(1, 2))
            k_raw = self._conv_silu(self.conv_k, self.k_proj, x, doc_ids)
            a_delta = self._conv_silu(self.conv_a, self.a_proj, x, doc_ids)
            v_raw = self._conv_silu(self.conv_v, self.v_proj, x, doc_ids)
            g = F.silu(self.g_proj(x))
        k = _l2_norm(k_raw.view(B, T, H, Dh).transpose(1, 2))
        a = _l2_norm((k_raw + self.a_scale * a_delta).view(B, T, H, Dh).transpose(1, 2))
        if self.layer_idx == 0:
            v_first = v_raw
            v_flat = v_raw
        else:
            alpha = torch.sigmoid(self.vres_gate(x))
            v_flat = v_raw + alpha * (v_first - v_raw)
        v = v_flat.view(B, T, H, Dh).transpose(1, 2)

        gamma = torch.sigmoid(self.gamma_up(F.silu(self.gamma_down(x)))).view(B, T, H, Dh).transpose(1, 2)
        be = (2.0 * torch.sigmoid(self.beta_e_proj(x))).transpose(1, 2)
        bw = (2.0 * torch.sigmoid(self.beta_w_proj(x))).transpose(1, 2)

        if self.use_chunked_wy:
            y = chunked_gendelta_wy(q, k, a, v, gamma, be, bw, reset_mask, chunk_size=self.wy_chunk_size)
        elif x.is_cuda and has_native_gpu_kernels():
            y = gendelta_hip(q, k, a, v, gamma, be, bw, reset_mask)
        else:
            S = torch.zeros(B, H, Dh, Dh, device=x.device, dtype=torch.float32)
            ys = []
            for t in range(T):
                if reset_mask is not None:
                    S = S * (~reset_mask[:, t]).to(torch.float32).view(B, 1, 1, 1)
                Sd = gamma[:, :, t].float().unsqueeze(-1) * S
                pr = torch.einsum("bhk,bhkv->bhv", a[:, :, t].float(), Sd)
                S = (
                    Sd
                    - be[:, :, t].float().view(B, H, 1, 1) * torch.einsum("bhk,bhv->bhkv", a[:, :, t].float(), pr)
                    + bw[:, :, t].float().view(B, H, 1, 1) * torch.einsum("bhk,bhv->bhkv", k[:, :, t].float(), v[:, :, t].float())
                )
                ys.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t].float(), S).to(x.dtype))
            y = torch.stack(ys, dim=2)

        y = self.head_norm(y).transpose(1, 2).contiguous().view(B, T, D)
        return self.dropout(self.o_proj(g * y)), v_first

    def step(self, x_t, state, reset_mask=None, v_first=None):
        B, D = x_t.shape
        H, Dh = self.n_heads, self.head_dim
        q_c, cq = self.conv_q.step(self.q_proj(x_t), None if state is None else state["cq"], reset_mask)
        k_c, ck = self.conv_k.step(self.k_proj(x_t), None if state is None else state["ck"], reset_mask)
        a_c, ca = self.conv_a.step(self.a_proj(x_t), None if state is None else state["ca"], reset_mask)
        v_c, cv = self.conv_v.step(self.v_proj(x_t), None if state is None else state["cv"], reset_mask)

        v_raw = F.silu(v_c)
        if self.layer_idx == 0:
            v_first = v_raw
            v_flat = v_raw
        else:
            alpha = torch.sigmoid(self.vres_gate(x_t))
            v_flat = v_raw + alpha * (v_first - v_raw)

        q = _l2_norm(F.silu(q_c).view(B, H, Dh)).float()
        k_raw = F.silu(k_c)
        a_delta = F.silu(a_c)
        k = _l2_norm(k_raw.view(B, H, Dh)).float()
        a = _l2_norm((k_raw + self.a_scale * a_delta).view(B, H, Dh)).float()
        v = v_flat.view(B, H, Dh).float()
        g = F.silu(self.g_proj(x_t))
        gamma = torch.sigmoid(self.gamma_up(F.silu(self.gamma_down(x_t)))).view(B, H, Dh).float()
        be = (2.0 * torch.sigmoid(self.beta_e_proj(x_t))).float()
        bw = (2.0 * torch.sigmoid(self.beta_w_proj(x_t))).float()

        S = torch.zeros(B, H, Dh, Dh, device=x_t.device, dtype=torch.float32) if state is None else state["S"]
        if reset_mask is not None and reset_mask.any():
            S = S * (~reset_mask).to(torch.float32).view(B, 1, 1, 1)
        Sd = gamma.unsqueeze(-1) * S
        pr = torch.einsum("bhk,bhkv->bhv", a, Sd)
        Sn = (
            Sd
            - be.view(B, H, 1, 1) * torch.einsum("bhk,bhv->bhkv", a, pr)
            + bw.view(B, H, 1, 1) * torch.einsum("bhk,bhv->bhkv", k, v)
        )
        y = self.head_norm(torch.einsum("bhk,bhkv->bhv", q, Sn).to(x_t.dtype)).reshape(B, D)
        return self.o_proj(g * y), {"cq": cq, "ck": ck, "ca": ca, "cv": cv, "S": Sn}, v_first


# ---------------------------------------------------------------------------
# Cell 3: Titans 2nd-Order Surprise Momentum Memory + v_first
# ---------------------------------------------------------------------------

class TitansMomentumCell(nn.Module):
    """
    Titans-Style 2nd-Order Momentum Neural Memory Cell accelerated by `titans_momentum_hip`:
      M_t = eta_t * M_{t-1} + beta_t * k_t (v_t - k_t^T Diag(gamma_t) S_{t-1})^T
      S_t = Diag(gamma_t) S_{t-1} + M_t
      y_t = q_t^T S_t
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        layer_idx: int,
        conv_kernel: int = 4,
        dropout: float = 0.0,
        use_chunked_wy: bool = False,
        wy_chunk_size: int = 16,
    ):
        super().__init__()
        self.d_model, self.n_heads, self.head_dim = d_model, n_heads, d_model // n_heads
        self.layer_idx = layer_idx
        self.use_chunked_wy = bool(use_chunked_wy)
        self.wy_chunk_size = int(wy_chunk_size)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.conv_q = DocIsolatedCausalConv1d(d_model, conv_kernel)
        self.conv_k = DocIsolatedCausalConv1d(d_model, conv_kernel)
        self.conv_v = DocIsolatedCausalConv1d(d_model, conv_kernel)

        if layer_idx > 0:
            self.vres_gate = nn.Linear(d_model, d_model, bias=True)
            with torch.no_grad():
                self.vres_gate.bias.fill_(-1.5)
                nn.init.normal_(self.vres_gate.weight, std=0.02)

        rank = max(24, d_model // 4)
        self.gamma_down = nn.Linear(d_model, rank, bias=False)
        self.gamma_up = nn.Linear(rank, d_model, bias=True)
        with torch.no_grad():
            hs = torch.linspace(0.8, 4.5, n_heads).unsqueeze(1)
            cj = torch.linspace(-0.25, 0.25, self.head_dim).unsqueeze(0)
            self.gamma_up.bias.copy_((hs + cj).reshape(-1))
            nn.init.normal_(self.gamma_up.weight, std=0.02)

        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        self.eta_proj = nn.Linear(d_model, n_heads, bias=True)  # Surprise momentum decay in (0, 1)
        with torch.no_grad():
            self.beta_proj.bias.copy_(torch.linspace(-0.6, 0.4, n_heads))
            self.eta_proj.bias.copy_(torch.linspace(-2.5, -0.5, n_heads))  # Gentle initial momentum (~0.08..0.38)
            nn.init.normal_(self.beta_proj.weight, std=0.02)
            nn.init.normal_(self.eta_proj.weight, std=0.02)

        self.head_norm = FusedRMSNormHIP(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def _conv_silu(self, conv, proj, x, doc_ids):
        z = proj(x)
        if x.is_cuda and has_native_gpu_kernels() and conv.kernel_size == 4:
            return fused_conv4_silu_hip(z, conv.weight, conv.bias, doc_ids)
        return F.silu(conv(z, doc_ids))

    def forward(self, x, doc_ids=None, reset_mask=None, v_first=None):
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        q = _l2_norm(self._conv_silu(self.conv_q, self.q_proj, x, doc_ids).view(B, T, H, Dh).transpose(1, 2))
        k = _l2_norm(self._conv_silu(self.conv_k, self.k_proj, x, doc_ids).view(B, T, H, Dh).transpose(1, 2))
        v_raw = self._conv_silu(self.conv_v, self.v_proj, x, doc_ids)
        if self.layer_idx == 0:
            v_first = v_raw
            v_flat = v_raw
        else:
            v_flat = v_raw + torch.sigmoid(self.vres_gate(x)) * (v_first - v_raw)
        v = v_flat.view(B, T, H, Dh).transpose(1, 2)
        g = F.silu(self.g_proj(x))

        gamma = torch.sigmoid(self.gamma_up(F.silu(self.gamma_down(x)))).view(B, T, H, Dh).transpose(1, 2)
        beta = (2.0 * torch.sigmoid(self.beta_proj(x))).transpose(1, 2)
        # Cap momentum <= 0.85 so 2nd-order dynamics stay strictly damped and stable
        eta = (0.85 * torch.sigmoid(self.eta_proj(x))).transpose(1, 2)

        if x.is_cuda and has_native_gpu_kernels():
            y = titans_momentum_hip(q, k, v, gamma, beta, eta, reset_mask)
        else:
            S = torch.zeros(B, H, Dh, Dh, device=x.device, dtype=torch.float32)
            M = torch.zeros_like(S)
            ys = []
            for t in range(T):
                if reset_mask is not None:
                    kp = (~reset_mask[:, t]).to(torch.float32).view(B, 1, 1, 1)
                    S, M = S * kp, M * kp
                Sd = gamma[:, :, t].float().unsqueeze(-1) * S
                pr = torch.einsum("bhk,bhkv->bhv", k[:, :, t].float(), Sd)
                dl = beta[:, :, t].float().unsqueeze(-1) * (v[:, :, t].float() - pr)
                M = eta[:, :, t].float().view(B, H, 1, 1) * M + torch.einsum("bhk,bhv->bhkv", k[:, :, t].float(), dl)
                S = Sd + M
                ys.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t].float(), S).to(x.dtype))
            y = torch.stack(ys, dim=2)

        y = self.head_norm(y).transpose(1, 2).contiguous().view(B, T, D)
        return self.dropout(self.o_proj(g * y)), v_first

    def step(self, x_t, state, reset_mask=None, v_first=None):
        B, D = x_t.shape
        H, Dh = self.n_heads, self.head_dim
        q_c, cq = self.conv_q.step(self.q_proj(x_t), None if state is None else state["cq"], reset_mask)
        k_c, ck = self.conv_k.step(self.k_proj(x_t), None if state is None else state["ck"], reset_mask)
        v_c, cv = self.conv_v.step(self.v_proj(x_t), None if state is None else state["cv"], reset_mask)

        v_raw = F.silu(v_c)
        if self.layer_idx == 0:
            v_first = v_raw
            v_flat = v_raw
        else:
            v_flat = v_raw + torch.sigmoid(self.vres_gate(x_t)) * (v_first - v_raw)

        q, k = _l2_norm(F.silu(q_c).view(B, H, Dh)).float(), _l2_norm(F.silu(k_c).view(B, H, Dh)).float()
        v = v_flat.view(B, H, Dh).float()
        g = F.silu(self.g_proj(x_t))
        gamma = torch.sigmoid(self.gamma_up(F.silu(self.gamma_down(x_t)))).view(B, H, Dh).float()
        beta = (2.0 * torch.sigmoid(self.beta_proj(x_t))).float()
        eta = (0.85 * torch.sigmoid(self.eta_proj(x_t))).float()

        S = torch.zeros(B, H, Dh, Dh, device=x_t.device, dtype=torch.float32) if state is None else state["S"]
        M = torch.zeros_like(S) if state is None else state["M"]
        if reset_mask is not None and reset_mask.any():
            kp = (~reset_mask).to(torch.float32).view(B, 1, 1, 1)
            S, M = S * kp, M * kp
        Sd = gamma.unsqueeze(-1) * S
        pr = torch.einsum("bhk,bhkv->bhv", k, Sd)
        dl = beta.unsqueeze(-1) * (v - pr)
        Mn = eta.view(B, H, 1, 1) * M + torch.einsum("bhk,bhv->bhkv", k, dl)
        Sn = Sd + Mn
        y = self.head_norm(torch.einsum("bhk,bhkv->bhv", q, Sn).to(x_t.dtype)).reshape(B, D)
        return self.o_proj(g * y), {"cq": cq, "ck": ck, "cv": cv, "S": Sn, "M": Mn}, v_first


# ---------------------------------------------------------------------------
# Cell 4: Nonlinear 2-Layer MLP Neural Memory (TTT-MLP + Titans Momentum + Residual!)
# ---------------------------------------------------------------------------

class TTTMLPMemoryCell(nn.Module):
    """
    Nonlinear 2-Layer SiLU MLP Neural Memory RNN (Titans / TTT-MLP lineage, 100% Pure O(1) RNN!):
      Hidden state per head is a 2-layer residual neural network:
          f_W(u) = u + W2^T @ SiLU(W1^T @ u)     where W1 in R^{Dh x Dm}, W2 in R^{Dm x Dh}
      Initialized from learned meta-parameters (W1_0, W2_0) — outer backprop meta-learns
      the optimal memory network initialization!
      At each chunk (size C=16), updates (W1, W2) online via momentum gradient descent on
      the associative surprise loss L = 0.5 * ||f_W(k) - v||^2 using RDNA 4 Tensor Core GEMMs,
      plus a fast causal linear delta intra-chunk branch so tokens within a chunk also interact
      causally with zero future leakage!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        layer_idx: int,
        chunk_size: int = 16,
        mlp_mult: int = 1,
        conv_kernel: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model, self.n_heads, self.head_dim = d_model, n_heads, d_model // n_heads
        self.d_mem = self.head_dim * mlp_mult
        self.layer_idx = layer_idx
        self.chunk_size = chunk_size

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.conv_q = DocIsolatedCausalConv1d(d_model, conv_kernel)
        self.conv_k = DocIsolatedCausalConv1d(d_model, conv_kernel)
        self.conv_v = DocIsolatedCausalConv1d(d_model, conv_kernel)

        if layer_idx > 0:
            self.vres_gate = nn.Linear(d_model, d_model, bias=True)
            with torch.no_grad():
                self.vres_gate.bias.fill_(-1.5)
                nn.init.normal_(self.vres_gate.weight, std=0.02)

        # Learned meta-initial weights for the 2-layer nonlinear memory MLP (per head!)
        self.W1_init = nn.Parameter(torch.randn(1, n_heads, self.head_dim, self.d_mem) * (1.0 / math.sqrt(self.head_dim)))
        self.W2_init = nn.Parameter(torch.zeros(1, n_heads, self.d_mem, self.head_dim))

        # Per-head online test-time optimizer hyperparameters (lr, weight decay, momentum)
        self.lr_proj = nn.Linear(d_model, n_heads, bias=True)
        self.wd_proj = nn.Linear(d_model, n_heads, bias=True)
        self.mom_proj = nn.Linear(d_model, n_heads, bias=True)
        # Fast intra-chunk causal linear branch (runs via our custom RDNA 4 HIP kernel!)
        rank = max(24, d_model // 4)
        self.fast_gamma_down = nn.Linear(d_model, rank, bias=False)
        self.fast_gamma_up = nn.Linear(rank, d_model, bias=True)
        self.fast_beta_proj = nn.Linear(d_model, n_heads, bias=True)
        self.mem_mix = nn.Parameter(torch.zeros(1, n_heads, 1, 1))  # Learned blend of fast delta + deep MLP memory

        with torch.no_grad():
            self.lr_proj.bias.fill_(-1.5)
            self.wd_proj.bias.copy_(torch.linspace(1.5, 4.5, n_heads))
            self.mom_proj.bias.fill_(-1.0)
            hs = torch.linspace(0.5, 3.5, n_heads).unsqueeze(1)
            self.fast_gamma_up.bias.copy_(hs.expand(n_heads, self.head_dim).reshape(-1))
            self.fast_beta_proj.bias.copy_(torch.linspace(-0.5, 0.5, n_heads))
            for l in (self.lr_proj, self.wd_proj, self.mom_proj, self.fast_gamma_up, self.fast_beta_proj):
                nn.init.normal_(l.weight, std=0.02)

        self.head_norm = FusedRMSNormHIP(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def _conv_silu(self, conv, proj, x, doc_ids):
        z = proj(x)
        if x.is_cuda and has_native_gpu_kernels() and conv.kernel_size == 4:
            return fused_conv4_silu_hip(z, conv.weight, conv.bias, doc_ids)
        return F.silu(conv(z, doc_ids))

    @staticmethod
    def _mlp_read(q_c: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor) -> torch.Tensor:
        # Residual nonlinear memory MLP: f_W(q) = q + SiLU(q @ W1) @ W2
        z1 = torch.matmul(q_c, W1)
        return q_c + torch.matmul(F.silu(z1), W2)

    @staticmethod
    def _mlp_update(
        k_c: torch.Tensor,    # (B, H, C, Dh)
        v_c: torch.Tensor,    # (B, H, C, Dh)
        lr_c: torch.Tensor,   # (B, H, C, 1)
        wd_c: torch.Tensor,   # (B, H, 1, 1)
        mom_c: torch.Tensor,  # (B, H, 1, 1)
        W1: torch.Tensor,     # (B, H, Dh, Dm)
        W2: torch.Tensor,     # (B, H, Dm, Dh)
        M1: torch.Tensor,
        M2: torch.Tensor,
        W1_0: torch.Tensor,
        W2_0: torch.Tensor,
        has_reset: torch.Tensor | None,  # (B,) bool
    ):
        # Analytical backprop through L = 0.5 * ||(k + SiLU(k @ W1) @ W2) - v||^2 (pure Tensor Core GEMMs!)
        z1 = torch.matmul(k_c, W1)               # (B, H, C, Dm)
        sig = torch.sigmoid(z1)
        h1 = z1 * sig                            # SiLU(z1)
        pred = k_c + torch.matmul(h1, W2)        # (B, H, C, Dh)
        err = (pred - v_c) * lr_c                # Scaled prediction surprise (B, H, C, Dh)

        # Gradients normalized by chunk size for stable step magnitudes
        inv_c = 1.0 / math.sqrt(k_c.size(2))
        gW2 = torch.matmul(h1.transpose(-1, -2), err) * inv_c       # (B, H, Dm, Dh)
        dh1 = torch.matmul(err, W2.transpose(-1, -2))               # (B, H, C, Dm)
        dz1 = dh1 * (sig * (1.0 + z1 * (1.0 - sig)))                # Exact SiLU'(z1)
        gW1 = torch.matmul(k_c.transpose(-1, -2), dz1) * inv_c      # (B, H, Dh, Dm)

        # Clip surprise gradients per head for guaranteed stability over long horizons
        gW1 = gW1.clamp(-2.0, 2.0)
        gW2 = gW2.clamp(-2.0, 2.0)

        M1_new = mom_c * M1 - gW1
        M2_new = mom_c * M2 - gW2
        # Decay smoothly back toward meta-init (W1_0, W2_0) rather than zero!
        W1_new = W1_0 + wd_c * (W1 - W1_0) + M1_new
        W2_new = W2_0 + wd_c * (W2 - W2_0) + M2_new

        if has_reset is not None and has_reset.any():
            rst = has_reset.view(-1, 1, 1, 1)
            W1_new = torch.where(rst, W1_0.expand_as(W1_new), W1_new)
            W2_new = torch.where(rst, W2_0.expand_as(W2_new), W2_new)
            M1_new = torch.where(rst, torch.zeros_like(M1_new), M1_new)
            M2_new = torch.where(rst, torch.zeros_like(M2_new), M2_new)
        return W1_new, W2_new, M1_new, M2_new

    def forward(self, x, doc_ids=None, reset_mask=None, v_first=None):
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        q = _l2_norm(self._conv_silu(self.conv_q, self.q_proj, x, doc_ids).view(B, T, H, Dh).transpose(1, 2))
        k = _l2_norm(self._conv_silu(self.conv_k, self.k_proj, x, doc_ids).view(B, T, H, Dh).transpose(1, 2))
        v_raw = self._conv_silu(self.conv_v, self.v_proj, x, doc_ids)
        if self.layer_idx == 0:
            v_first = v_raw
            v_flat = v_raw
        else:
            v_flat = v_raw + torch.sigmoid(self.vres_gate(x)) * (v_first - v_raw)
        v = v_flat.view(B, T, H, Dh).transpose(1, 2)
        g = F.silu(self.g_proj(x))

        # 1. Fast token-level causal delta memory (handles fine intra-chunk + exact resets via HIP kernel!)
        f_gamma = torch.sigmoid(self.fast_gamma_up(F.silu(self.fast_gamma_down(x)))).view(B, T, H, Dh).transpose(1, 2)
        f_beta = (2.0 * torch.sigmoid(self.fast_beta_proj(x))).transpose(1, 2)
        if x.is_cuda and has_native_gpu_kernels():
            y_fast = kda_deltanet_hip(q, k, v, f_gamma, f_beta, reset_mask)
        else:
            S = torch.zeros(B, H, Dh, Dh, device=x.device, dtype=torch.float32)
            ys = []
            for t in range(T):
                if reset_mask is not None:
                    S = S * (~reset_mask[:, t]).to(torch.float32).view(B, 1, 1, 1)
                Sd = f_gamma[:, :, t].float().unsqueeze(-1) * S
                pr = torch.einsum("bhk,bhkv->bhv", k[:, :, t].float(), Sd)
                dl = f_beta[:, :, t].float().unsqueeze(-1) * (v[:, :, t].float() - pr)
                S = Sd + torch.einsum("bhk,bhv->bhkv", k[:, :, t].float(), dl)
                ys.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t].float(), S).to(x.dtype))
            y_fast = torch.stack(ys, dim=2)

        # 2. Deep nonlinear 2-layer MLP neural memory (strictly causal: chunk c reads W_{c-1}, then updates W_c!)
        lr = (0.5 * torch.sigmoid(self.lr_proj(x))).transpose(1, 2)                 # (B, H, T)
        wd = torch.sigmoid(self.wd_proj(x)).transpose(1, 2)                         # (B, H, T)
        mom = (0.8 * torch.sigmoid(self.mom_proj(x))).transpose(1, 2)               # (B, H, T)

        if x.is_cuda and has_native_gpu_kernels() and self.d_mem == Dh and Dh in (32, 64) and self.chunk_size in (16, 32):
            y_mlp = ttt_mlp_hip(q, k, v, lr, wd, mom, self.W1_init, self.W2_init, reset_mask, self.chunk_size)
        else:
            lr4 = lr.unsqueeze(-1)
            W1_0 = self.W1_init.to(q.dtype)
            W2_0 = self.W2_init.to(q.dtype)
            W1 = W1_0.expand(B, H, Dh, self.d_mem).clone()
            W2 = W2_0.expand(B, H, self.d_mem, Dh).clone()
            M1 = torch.zeros_like(W1)
            M2 = torch.zeros_like(W2)

            C = self.chunk_size
            y_mlp_chunks = []
            for t0 in range(0, T, C):
                t1 = min(T, t0 + C)
                q_c = q[:, :, t0:t1]
                k_c = k[:, :, t0:t1]
                v_c = v[:, :, t0:t1]
                lr_c = lr4[:, :, t0:t1]
                wd_c = wd[:, :, t0:t1].mean(dim=-1, keepdim=True).unsqueeze(-1)
                mom_c = mom[:, :, t0:t1].mean(dim=-1, keepdim=True).unsqueeze(-1)

                if reset_mask is not None and reset_mask[:, t0:t1].any():
                    rst_chunk = reset_mask[:, t0:t1]
                    rst_seen = torch.cumsum(rst_chunk.long(), dim=1) > 0
                    y_prev = self._mlp_read(q_c, W1, W2)
                    y_init = self._mlp_read(q_c, W1_0.expand_as(W1), W2_0.expand_as(W2))
                    y_mlp_chunks.append(torch.where(rst_seen.view(B, 1, t1 - t0, 1), y_init, y_prev))
                    r4 = rst_chunk.any(dim=1).view(B, 1, 1, 1)
                    W1 = torch.where(r4, W1_0.expand_as(W1), W1)
                    W2 = torch.where(r4, W2_0.expand_as(W2), W2)
                    M1 = torch.where(r4, torch.zeros_like(M1), M1)
                    M2 = torch.where(r4, torch.zeros_like(M2), M2)
                    last_doc = doc_ids[:, t1 - 1 : t1]
                    valid_3 = (doc_ids[:, t0:t1] == last_doc).view(B, 1, t1 - t0).to(lr_c.dtype)
                    v_sum = valid_3.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    wd_c = ((wd[:, :, t0:t1] * valid_3).sum(dim=-1, keepdim=True) / v_sum).unsqueeze(-1)
                    mom_c = ((mom[:, :, t0:t1] * valid_3).sum(dim=-1, keepdim=True) / v_sum).unsqueeze(-1)
                    W1, W2, M1, M2 = self._mlp_update(
                        k_c, v_c, lr_c * valid_3.unsqueeze(-1), wd_c, mom_c, W1, W2, M1, M2, W1_0, W2_0, None
                    )
                else:
                    y_mlp_chunks.append(self._mlp_read(q_c, W1, W2))
                    W1, W2, M1, M2 = self._mlp_update(k_c, v_c, lr_c, wd_c, mom_c, W1, W2, M1, M2, W1_0, W2_0, None)
            y_mlp = torch.cat(y_mlp_chunks, dim=2)
        mix = torch.sigmoid(self.mem_mix).to(y_fast.dtype)
        y = (1.0 - mix) * y_fast + mix * y_mlp
        y = self.head_norm(y).transpose(1, 2).contiguous().view(B, T, D)
        return self.dropout(self.o_proj(g * y)), v_first

    def step(self, x_t, state, reset_mask=None, v_first=None):
        """Exact O(1) recurrent step matching chunked TTT-MLP forward()!"""
        B, D = x_t.shape
        H, Dh = self.n_heads, self.head_dim
        q_c, cq = self.conv_q.step(self.q_proj(x_t), None if state is None else state["cq"], reset_mask)
        k_c, ck = self.conv_k.step(self.k_proj(x_t), None if state is None else state["ck"], reset_mask)
        v_c, cv = self.conv_v.step(self.v_proj(x_t), None if state is None else state["cv"], reset_mask)

        v_raw = F.silu(v_c)
        if self.layer_idx == 0:
            v_first = v_raw
            v_flat = v_raw
        else:
            v_flat = v_raw + torch.sigmoid(self.vres_gate(x_t)) * (v_first - v_raw)

        q = _l2_norm(F.silu(q_c).view(B, H, Dh))
        k = _l2_norm(F.silu(k_c).view(B, H, Dh))
        v = v_flat.view(B, H, Dh)
        g = F.silu(self.g_proj(x_t))

        # 1. Fast delta branch
        fg = torch.sigmoid(self.fast_gamma_up(F.silu(self.fast_gamma_down(x_t)))).view(B, H, Dh).float()
        fb = (2.0 * torch.sigmoid(self.fast_beta_proj(x_t))).float()
        S = torch.zeros(B, H, Dh, Dh, device=x_t.device, dtype=torch.float32) if state is None else state["S"]
        if reset_mask is not None and reset_mask.any():
            S = S * (~reset_mask).to(torch.float32).view(B, 1, 1, 1)
        Sd = fg.unsqueeze(-1) * S
        pr = torch.einsum("bhk,bhkv->bhv", k.float(), Sd)
        Sn = Sd + torch.einsum("bhk,bhv->bhkv", k.float(), fb.unsqueeze(-1) * (v.float() - pr))
        y_fast = torch.einsum("bhk,bhkv->bhv", q.float(), Sn).to(x_t.dtype)

        # 2. Deep nonlinear MLP memory branch (buffers up to C tokens, updates on chunk boundary!)
        W1_0, W2_0 = self.W1_init.to(x_t.dtype), self.W2_init.to(x_t.dtype)
        if state is None:
            W1 = W1_0.expand(B, H, Dh, self.d_mem).clone()
            W2 = W2_0.expand(B, H, self.d_mem, Dh).clone()
            M1, M2 = torch.zeros_like(W1), torch.zeros_like(W2)
            buf_k, buf_v, buf_lr, buf_wd, buf_mom, buf_rst = [], [], [], [], [], []
        else:
            W1, W2, M1, M2 = state["W1"], state["W2"], state["M1"], state["M2"]
            buf_k, buf_v, buf_lr, buf_wd, buf_mom, buf_rst = (
                list(state["bk"]), list(state["bv"]), list(state["blr"]), list(state["bwd"]), list(state["bmom"]), list(state["brst"])
            )

        if reset_mask is not None and reset_mask.any():
            r4 = reset_mask.view(B, 1, 1, 1)
            W1 = torch.where(r4, W1_0.expand_as(W1), W1)
            W2 = torch.where(r4, W2_0.expand_as(W2), W2)
            M1 = torch.where(r4, torch.zeros_like(M1), M1)
            M2 = torch.where(r4, torch.zeros_like(M2), M2)

        y_mlp = self._mlp_read(q.unsqueeze(2), W1, W2).squeeze(2)

        buf_k.append(k)
        buf_v.append(v)
        buf_lr.append(0.5 * torch.sigmoid(self.lr_proj(x_t)).unsqueeze(-1))
        buf_wd.append(torch.sigmoid(self.wd_proj(x_t)))
        buf_mom.append(0.8 * torch.sigmoid(self.mom_proj(x_t)))
        buf_rst.append(torch.zeros(B, device=x_t.device, dtype=torch.bool) if reset_mask is None else reset_mask)

        if len(buf_k) == self.chunk_size:
            k_c = torch.stack(buf_k, dim=2)
            v_c = torch.stack(buf_v, dim=2)
            lr_c = torch.stack(buf_lr, dim=2)
            wd_t = torch.stack(buf_wd, dim=2)
            mom_t = torch.stack(buf_mom, dim=2)
            rst_c = torch.stack(buf_rst, dim=1)  # (B, C)
            if rst_c.any():
                # Keep ONLY tokens after the last reset in each batch element (zero cross-doc leak!)
                doc_c = torch.cumsum(rst_c.long(), dim=1)
                valid_3 = (doc_c == doc_c[:, -1:]).view(B, 1, self.chunk_size).to(lr_c.dtype)
                v_sum = valid_3.sum(dim=-1, keepdim=True).clamp_min(1.0)
                wd_c = ((wd_t * valid_3).sum(dim=-1, keepdim=True) / v_sum).unsqueeze(-1)
                mom_c = ((mom_t * valid_3).sum(dim=-1, keepdim=True) / v_sum).unsqueeze(-1)
                lr_c = lr_c * valid_3.unsqueeze(-1)
            else:
                wd_c = wd_t.mean(dim=-1, keepdim=True).unsqueeze(-1)
                mom_c = mom_t.mean(dim=-1, keepdim=True).unsqueeze(-1)
            W1, W2, M1, M2 = self._mlp_update(k_c, v_c, lr_c, wd_c, mom_c, W1, W2, M1, M2, W1_0, W2_0, None)
            buf_k, buf_v, buf_lr, buf_wd, buf_mom, buf_rst = [], [], [], [], [], []

        mix = torch.sigmoid(self.mem_mix).squeeze(2).to(y_fast.dtype)
        y = (1.0 - mix) * y_fast + mix * y_mlp
        y = self.head_norm(y).reshape(B, D)
        new_st = {
            "cq": cq, "ck": ck, "cv": cv, "S": Sn,
            "W1": W1, "W2": W2, "M1": M1, "M2": M2,
            "bk": buf_k, "bv": buf_v, "blr": buf_lr, "bwd": buf_wd, "bmom": buf_mom, "brst": buf_rst,
        }
        return self.o_proj(g * y), new_st, v_first


# ---------------------------------------------------------------------------
# Cell 5: Unified Flagship Super-Cell: Titans-Momentum + Fused TTT-MLP + v_first
# ---------------------------------------------------------------------------

class TitansTTTMLPCell(nn.Module):
    """
    Unified 100% Pure Frontier RNN Super-Cell combining BOTH benchmark champions:
      1. Fast token-level 2nd-order surprise momentum memory (S_t, M_t) via `titans_momentum_hip`
         (the exact mechanism behind 100.0% 1x & 2x Multi-Needle Passkey retrieval).
      2. Deep nonlinear 2-layer SiLU MLP neural memory (W1, W2, M1, M2) updated online via
         chunked Test-Time Training gradient descent via our custom RDNA 4 `ttt_mlp_hip` kernel
         (the exact mechanism behind #1 TinyStories LM & 99.7% Super-MQAR-Edit capacity).
      3. Dynamic data-dependent per-token, per-head router `mix_t = sigmoid(mem_mix_proj(x_t))`
         blending fast exact momentum recall with deep nonlinear associative neural memory.
      4. Cross-layer value residual (`v_first`) from layer 0.
    Zero attention layers, zero KV cache, strictly constant O(1) recurrent state forever.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        layer_idx: int,
        chunk_size: int = 32,
        mlp_mult: int = 1,
        conv_kernel: int = 4,
        dropout: float = 0.0,
        stable_gates: bool = False,
        gate_mode: str = "legacy",
    ):
        super().__init__()
        self.d_model, self.n_heads, self.head_dim = d_model, n_heads, d_model // n_heads
        self.d_mem = self.head_dim * mlp_mult
        self.layer_idx = layer_idx
        self.chunk_size = chunk_size
        self.stable_gates = stable_gates or (gate_mode == "long_stable")
        self.gate_mode = gate_mode
        if gate_mode == "long_stable":
            # Full FP32 recurrence + ~460-token fast memory half-life (0.9985^460=0.50) -> 0 overflow AND -25pt fewer loops!
            self.max_fg = 0.9985
            self.max_fb = 1.80
            self.max_fe = 0.65
            self.max_lr = 0.35
            self.max_wd = 0.99
            self.max_mom = 0.65
        elif stable_gates:
            self.max_fg = 0.985
            self.max_fb = 1.50
            self.max_fe = 0.50
            self.max_lr = 0.25
            self.max_wd = 0.95
            self.max_mom = 0.50
        else:
            self.max_fg = 1.0
            self.max_fb = 2.0
            self.max_fe = 0.85
            self.max_lr = 0.50
            self.max_wd = 1.00
            self.max_mom = 0.80

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.conv_q = DocIsolatedCausalConv1d(d_model, conv_kernel)
        self.conv_k = DocIsolatedCausalConv1d(d_model, conv_kernel)
        self.conv_v = DocIsolatedCausalConv1d(d_model, conv_kernel)

        if layer_idx > 0:
            self.vres_gate = nn.Linear(d_model, d_model, bias=True)
            with torch.no_grad():
                self.vres_gate.bias.fill_(-1.5)
                nn.init.normal_(self.vres_gate.weight, std=0.02)

        # Learned meta-init weights for the 2-layer nonlinear SiLU MLP memory
        self.W1_init = nn.Parameter(torch.randn(1, n_heads, self.head_dim, self.d_mem) * (1.0 / math.sqrt(self.head_dim)))
        self.W2_init = nn.Parameter(torch.randn(1, n_heads, self.d_mem, self.head_dim) * 0.02)

        # Online TTT-MLP optimizer projections
        self.lr_proj = nn.Linear(d_model, n_heads, bias=True)
        self.wd_proj = nn.Linear(d_model, n_heads, bias=True)
        self.mom_proj = nn.Linear(d_model, n_heads, bias=True)

        # Fast 2nd-order Titans-Momentum projections
        rank = max(24, d_model // 4)
        self.fast_gamma_down = nn.Linear(d_model, rank, bias=False)
        self.fast_gamma_up = nn.Linear(rank, d_model, bias=True)
        self.fast_beta_proj = nn.Linear(d_model, n_heads, bias=True)
        self.fast_eta_proj = nn.Linear(d_model, n_heads, bias=True)

        # Dynamic per-token, per-head memory router (fast Titans-Momentum <-> deep TTT-MLP)
        self.mem_mix_proj = nn.Linear(d_model, n_heads, bias=True)

        with torch.no_grad():
            self.lr_proj.bias.fill_(-1.5)
            self.wd_proj.bias.copy_(torch.linspace(1.5, 4.5, n_heads))
            self.mom_proj.bias.fill_(-1.0)
            hs = torch.linspace(0.8, 4.5, n_heads).unsqueeze(1)
            cj = torch.linspace(-0.25, 0.25, self.head_dim).unsqueeze(0)
            self.fast_gamma_up.bias.copy_((hs + cj).reshape(-1))
            self.fast_beta_proj.bias.copy_(torch.linspace(-0.6, 0.4, n_heads))
            self.fast_eta_proj.bias.copy_(torch.linspace(-2.5, -0.5, n_heads))
            self.mem_mix_proj.bias.fill_(-0.5)  # Start ~62% fast Titans-Momentum + ~38% deep TTT-MLP
            for l in (
                self.lr_proj, self.wd_proj, self.mom_proj,
                self.fast_gamma_up, self.fast_beta_proj, self.fast_eta_proj, self.mem_mix_proj,
            ):
                nn.init.normal_(l.weight, std=0.02)

        self.head_norm = FusedRMSNormHIP(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def _conv_silu(self, conv, proj, x, doc_ids):
        z = proj(x)
        if x.is_cuda and has_native_gpu_kernels() and conv.kernel_size == 4:
            return fused_conv4_silu_hip(z, conv.weight, conv.bias, doc_ids)
        return F.silu(conv(z, doc_ids))

    def forward(self, x, doc_ids=None, reset_mask=None, v_first=None):
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        q = _l2_norm(self._conv_silu(self.conv_q, self.q_proj, x, doc_ids).view(B, T, H, Dh).transpose(1, 2))
        k = _l2_norm(self._conv_silu(self.conv_k, self.k_proj, x, doc_ids).view(B, T, H, Dh).transpose(1, 2))
        v_raw = self._conv_silu(self.conv_v, self.v_proj, x, doc_ids)
        if self.layer_idx == 0:
            v_first = v_raw
            v_flat = v_raw
        else:
            v_flat = v_raw + torch.sigmoid(self.vres_gate(x)) * (v_first - v_raw)
        v = v_flat.view(B, T, H, Dh).transpose(1, 2)
        g = F.silu(self.g_proj(x))

        # 1. Fast token-level 2nd-order Titans-Momentum branch (`titans_momentum_hip`)
        fg = (self.max_fg * torch.sigmoid(self.fast_gamma_up(F.silu(self.fast_gamma_down(x))))).view(B, T, H, Dh).transpose(1, 2)
        fb = (self.max_fb * torch.sigmoid(self.fast_beta_proj(x))).transpose(1, 2)
        fe = (self.max_fe * torch.sigmoid(self.fast_eta_proj(x))).transpose(1, 2)
        q_r, k_r, v_r = (q.float(), k.float(), v.float()) if self.stable_gates else (q, k, v)
        if x.is_cuda and has_native_gpu_kernels():
            y_fast = titans_momentum_hip(q_r, k_r, v_r, fg, fb, fe, reset_mask)
        else:
            S = torch.zeros(B, H, Dh, Dh, device=x.device, dtype=torch.float32)
            M = torch.zeros_like(S)
            ys = []
            for t in range(T):
                if reset_mask is not None:
                    kp = (~reset_mask[:, t]).to(torch.float32).view(B, 1, 1, 1)
                    S, M = S * kp, M * kp
                Sd = fg[:, :, t].float().unsqueeze(-1) * S
                pr = torch.einsum("bhk,bhkv->bhv", k[:, :, t].float(), Sd)
                dl = fb[:, :, t].float().unsqueeze(-1) * (v[:, :, t].float() - pr)
                M = fe[:, :, t].float().view(B, H, 1, 1) * M + torch.einsum("bhk,bhv->bhkv", k[:, :, t].float(), dl)
                S = Sd + M
                ys.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t].float(), S).to(q_r.dtype))
            y_fast = torch.stack(ys, dim=2)

        # 2. Deep nonlinear 2-layer SiLU MLP Neural Memory branch (`ttt_mlp_hip`)
        lr = (self.max_lr * torch.sigmoid(self.lr_proj(x))).transpose(1, 2)
        wd = (self.max_wd * torch.sigmoid(self.wd_proj(x))).transpose(1, 2)
        mom = (self.max_mom * torch.sigmoid(self.mom_proj(x))).transpose(1, 2)
        if x.is_cuda and has_native_gpu_kernels() and self.d_mem == Dh and Dh in (32, 64) and self.chunk_size in (16, 32):
            y_mlp = ttt_mlp_hip(q_r, k_r, v_r, lr, wd, mom, self.W1_init, self.W2_init, reset_mask, self.chunk_size)
        else:
            lr4 = lr.unsqueeze(-1).to(q_r.dtype)
            W1_0, W2_0 = self.W1_init.to(q_r.dtype), self.W2_init.to(q_r.dtype)
            W1 = W1_0.expand(B, H, Dh, self.d_mem).clone()
            W2 = W2_0.expand(B, H, self.d_mem, Dh).clone()
            M1, M2 = torch.zeros_like(W1), torch.zeros_like(W2)
            C = self.chunk_size
            y_mlp_chunks = []
            for t0 in range(0, T, C):
                t1 = min(T, t0 + C)
                q_c, k_c, v_c, lr_c = q_r[:, :, t0:t1], k_r[:, :, t0:t1], v_r[:, :, t0:t1], lr4[:, :, t0:t1]
                if reset_mask is not None and reset_mask[:, t0:t1].any():
                    rst_c = reset_mask[:, t0:t1]
                    rst_seen = torch.cumsum(rst_c.long(), dim=1) > 0
                    y_p = TTTMLPMemoryCell._mlp_read(q_c, W1, W2)
                    y_i = TTTMLPMemoryCell._mlp_read(q_c, W1_0.expand_as(W1), W2_0.expand_as(W2))
                    y_mlp_chunks.append(torch.where(rst_seen.view(B, 1, t1 - t0, 1), y_i, y_p))
                    r4 = rst_c.any(dim=1).view(B, 1, 1, 1)
                    W1 = torch.where(r4, W1_0.expand_as(W1), W1)
                    W2 = torch.where(r4, W2_0.expand_as(W2), W2)
                    M1 = torch.where(r4, torch.zeros_like(M1), M1)
                    M2 = torch.where(r4, torch.zeros_like(M2), M2)
                    last_doc = doc_ids[:, t1 - 1 : t1]
                    valid_3 = (doc_ids[:, t0:t1] == last_doc).view(B, 1, t1 - t0).to(lr_c.dtype)
                    v_sum = valid_3.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    wd_c = ((wd[:, :, t0:t1].to(lr_c.dtype) * valid_3).sum(dim=-1, keepdim=True) / v_sum).unsqueeze(-1)
                    mom_c = ((mom[:, :, t0:t1].to(lr_c.dtype) * valid_3).sum(dim=-1, keepdim=True) / v_sum).unsqueeze(-1)
                    W1, W2, M1, M2 = TTTMLPMemoryCell._mlp_update(
                        k_c, v_c, lr_c * valid_3.unsqueeze(-1), wd_c, mom_c, W1, W2, M1, M2, W1_0, W2_0, None
                    )
                else:
                    y_mlp_chunks.append(TTTMLPMemoryCell._mlp_read(q_c, W1, W2))
                    wd_c = wd[:, :, t0:t1].to(lr_c.dtype).mean(dim=-1, keepdim=True).unsqueeze(-1)
                    mom_c = mom[:, :, t0:t1].to(lr_c.dtype).mean(dim=-1, keepdim=True).unsqueeze(-1)
                    W1, W2, M1, M2 = TTTMLPMemoryCell._mlp_update(
                        k_c, v_c, lr_c, wd_c, mom_c, W1, W2, M1, M2, W1_0, W2_0, None
                    )
            y_mlp = torch.cat(y_mlp_chunks, dim=2)

        mix = torch.sigmoid(self.mem_mix_proj(x)).transpose(1, 2).unsqueeze(-1).to(y_fast.dtype)
        y = (1.0 - mix) * y_fast + mix * y_mlp
        y = self.head_norm(y).to(x.dtype).transpose(1, 2).contiguous().view(B, T, D)
        return self.dropout(self.o_proj(g * y)), v_first

    def step(self, x_t, state, reset_mask=None, v_first=None):
        """Exact O(1) recurrent step matching fused GPU forward()!"""
        B, D = x_t.shape
        H, Dh = self.n_heads, self.head_dim
        q_c, cq = self.conv_q.step(self.q_proj(x_t), None if state is None else state["cq"], reset_mask)
        k_c, ck = self.conv_k.step(self.k_proj(x_t), None if state is None else state["ck"], reset_mask)
        v_c, cv = self.conv_v.step(self.v_proj(x_t), None if state is None else state["cv"], reset_mask)

        v_raw = F.silu(v_c)
        if self.layer_idx == 0:
            v_first = v_raw
            v_flat = v_raw
        else:
            v_flat = v_raw + torch.sigmoid(self.vres_gate(x_t)) * (v_first - v_raw)

        q = _l2_norm(F.silu(q_c).view(B, H, Dh))
        k = _l2_norm(F.silu(k_c).view(B, H, Dh))
        v = v_flat.view(B, H, Dh)
        g = F.silu(self.g_proj(x_t))

        # 1. Fast Titans-Momentum branch
        fg = (self.max_fg * torch.sigmoid(self.fast_gamma_up(F.silu(self.fast_gamma_down(x_t))))).view(B, H, Dh).float()
        fb = (self.max_fb * torch.sigmoid(self.fast_beta_proj(x_t))).float()
        fe = (self.max_fe * torch.sigmoid(self.fast_eta_proj(x_t))).float()
        S = torch.zeros(B, H, Dh, Dh, device=x_t.device, dtype=torch.float32) if state is None else state["S"]
        M = torch.zeros_like(S) if state is None else state["M"]
        if reset_mask is not None and reset_mask.any():
            kp = (~reset_mask).to(torch.float32).view(B, 1, 1, 1)
            S, M = S * kp, M * kp
        Sd = fg.unsqueeze(-1) * S
        pr = torch.einsum("bhk,bhkv->bhv", k.float(), Sd)
        dl = fb.unsqueeze(-1) * (v.float() - pr)
        Mn = fe.view(B, H, 1, 1) * M + torch.einsum("bhk,bhv->bhkv", k.float(), dl)
        Sn = Sd + Mn
        st_dt = torch.float32 if self.stable_gates else x_t.dtype
        y_fast = torch.einsum("bhk,bhkv->bhv", q.float(), Sn).to(st_dt)

        # 2. Deep nonlinear TTT-MLP branch
        W1_0, W2_0 = self.W1_init.to(st_dt), self.W2_init.to(st_dt)
        if state is None:
            W1 = W1_0.expand(B, H, Dh, self.d_mem).clone()
            W2 = W2_0.expand(B, H, self.d_mem, Dh).clone()
            M1, M2 = torch.zeros_like(W1), torch.zeros_like(W2)
            buf_k, buf_v, buf_lr, buf_wd, buf_mom, buf_rst = [], [], [], [], [], []
        else:
            W1, W2, M1, M2 = state["W1"], state["W2"], state["M1"], state["M2"]
            buf_k, buf_v, buf_lr, buf_wd, buf_mom, buf_rst = (
                list(state["bk"]), list(state["bv"]), list(state["blr"]), list(state["bwd"]), list(state["bmom"]), list(state["brst"])
            )

        if reset_mask is not None and reset_mask.any():
            r4 = reset_mask.view(B, 1, 1, 1)
            W1 = torch.where(r4, W1_0.expand_as(W1), W1)
            W2 = torch.where(r4, W2_0.expand_as(W2), W2)
            M1 = torch.where(r4, torch.zeros_like(M1), M1)
            M2 = torch.where(r4, torch.zeros_like(M2), M2)

        y_mlp = TTTMLPMemoryCell._mlp_read(q.to(st_dt).unsqueeze(2), W1, W2).squeeze(2)

        buf_k.append(k.to(st_dt))
        buf_v.append(v.to(st_dt))
        buf_lr.append((self.max_lr * torch.sigmoid(self.lr_proj(x_t))).to(st_dt).unsqueeze(-1))
        buf_wd.append((self.max_wd * torch.sigmoid(self.wd_proj(x_t))).to(st_dt))
        buf_mom.append((self.max_mom * torch.sigmoid(self.mom_proj(x_t))).to(st_dt))
        buf_rst.append(torch.zeros(B, device=x_t.device, dtype=torch.bool) if reset_mask is None else reset_mask)

        if len(buf_k) == self.chunk_size:
            k_c = torch.stack(buf_k, dim=2)
            v_c = torch.stack(buf_v, dim=2)
            lr_c = torch.stack(buf_lr, dim=2)
            wd_t = torch.stack(buf_wd, dim=2)
            mom_t = torch.stack(buf_mom, dim=2)
            rst_c = torch.stack(buf_rst, dim=1)
            if rst_c.any():
                doc_c = torch.cumsum(rst_c.long(), dim=1)
                valid_3 = (doc_c == doc_c[:, -1:]).view(B, 1, self.chunk_size).to(lr_c.dtype)
                v_sum = valid_3.sum(dim=-1, keepdim=True).clamp_min(1.0)
                wd_c = ((wd_t * valid_3).sum(dim=-1, keepdim=True) / v_sum).unsqueeze(-1)
                mom_c = ((mom_t * valid_3).sum(dim=-1, keepdim=True) / v_sum).unsqueeze(-1)
                lr_c = lr_c * valid_3.unsqueeze(-1)
            else:
                wd_c = wd_t.mean(dim=-1, keepdim=True).unsqueeze(-1)
                mom_c = mom_t.mean(dim=-1, keepdim=True).unsqueeze(-1)
            W1, W2, M1, M2 = TTTMLPMemoryCell._mlp_update(k_c, v_c, lr_c, wd_c, mom_c, W1, W2, M1, M2, W1_0, W2_0, None)
            buf_k, buf_v, buf_lr, buf_wd, buf_mom, buf_rst = [], [], [], [], [], []

        mix = torch.sigmoid(self.mem_mix_proj(x_t)).unsqueeze(-1).to(y_fast.dtype)
        y = (1.0 - mix) * y_fast + mix * y_mlp
        y = self.head_norm(y).to(x_t.dtype).reshape(B, D)
        new_st = {
            "cq": cq, "ck": ck, "cv": cv, "S": Sn, "M": Mn,
            "W1": W1, "W2": W2, "M1": M1, "M2": M2,
            "bk": buf_k, "bv": buf_v, "blr": buf_lr, "bwd": buf_wd, "bmom": buf_mom, "brst": buf_rst,
        }
        return self.o_proj(g * y), new_st, v_first


# ---------------------------------------------------------------------------
# Unified Pure-RNN Block & Language Model
# ---------------------------------------------------------------------------

class FrontierPureBlock(nn.Module):
    def __init__(self, cfg: FrontierPureConfig, layer_idx: int):
        super().__init__()
        self.norm1 = FusedRMSNormHIP(cfg.d_model, eps=cfg.rms_norm_eps)
        if cfg.cell_kind == "kda":
            self.cell: nn.Module = KDACell(cfg.d_model, cfg.n_heads, cfg.conv_kernel, cfg.dropout)
        elif cfg.cell_kind == "gendelta_vfirst":
            self.cell = GenDeltaVFirstCell(
                cfg.d_model, cfg.n_heads, layer_idx, cfg.conv_kernel, cfg.dropout,
                use_chunked_wy=cfg.use_chunked_wy, wy_chunk_size=cfg.wy_chunk_size,
                qkv_bias=cfg.qkv_bias,
            )
        elif cfg.cell_kind == "titans_momentum":
            self.cell = TitansMomentumCell(cfg.d_model, cfg.n_heads, layer_idx, cfg.conv_kernel, cfg.dropout)
        elif cfg.cell_kind == "ttt_mlp":
            self.cell = TTTMLPMemoryCell(
                cfg.d_model, cfg.n_heads, layer_idx, cfg.ttt_chunk_size, cfg.ttt_mlp_mult, cfg.conv_kernel, cfg.dropout
            )
        elif cfg.cell_kind == "titans_ttt_mlp":
            self.cell = TitansTTTMLPCell(
                cfg.d_model, cfg.n_heads, layer_idx, cfg.ttt_chunk_size, cfg.ttt_mlp_mult, cfg.conv_kernel, cfg.dropout,
                stable_gates=cfg.stable_gates, gate_mode=cfg.gate_mode,
            )
        else:
            raise ValueError(f"Unknown cell_kind: {cfg.cell_kind}")
        self.norm2 = FusedRMSNormHIP(cfg.d_model, eps=cfg.rms_norm_eps)
        if int(cfg.moe_num_experts) >= 2:
            sh_dff = (
                int(cfg.moe_shared_d_ff)
                if int(cfg.moe_shared_d_ff) > 0
                else max(64, ((int(round(cfg.d_ff * 0.40)) + 16) // 32) * 32)
            )
            rt_dff = (
                int(cfg.moe_routed_d_ff)
                if int(cfg.moe_routed_d_ff) > 0
                else max(64, ((max(64, cfg.d_ff - sh_dff) // max(1, int(cfg.moe_top_k)) + 16) // 32) * 32)
            )
            self.ffn: nn.Module = SparseMoEFFN(
                cfg.d_model, sh_dff, rt_dff,
                n_experts=int(cfg.moe_num_experts), top_k=int(cfg.moe_top_k), dropout=cfg.dropout,
            )
        else:
            self.ffn = SwiGLUFFN(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)
        self.detach_router_input = bool(cfg.detach_router_input)
        # DeepSeek-V3 style Shared SwiGLU FFN + Routed Weight-Space Experts inside one clean block!
        self.calc_expert: CalcExpert | None = (
            CalcExpert(cfg.d_model, n_digits=cfg.calc_digits) if cfg.calc_expert_layer == layer_idx else None
        )
        self.vm_expert: VMExpert | None = (
            VMExpert(cfg.d_model, n_digits=cfg.calc_digits, max_cycles=cfg.vm_max_cycles)
            if cfg.vm_expert_layer == layer_idx else None
        )

    @staticmethod
    def _rms_match_expert_out(base_x: torch.Tensor, exp_out: torch.Tensor) -> torch.Tensor:
        """Scale-equivariant expert injection against Pre-Norm Massive Activation spikes (1.0 on normal tokens, 0.0 when idle)."""
        x_rms = base_x.float().pow(2).mean(dim=-1, keepdim=True).sqrt()
        scale = (x_rms / 3.2).clamp(min=1.0, max=8.0).to(dtype=exp_out.dtype)
        return exp_out * scale

    def forward(self, x, doc_ids=None, reset_mask=None, v_first=None, calc_targets=None, vm_targets=None):
        h_rec, v_first = self.cell(self.norm1(x), doc_ids=doc_ids, reset_mask=reset_mask, v_first=v_first)
        x = x + h_rec
        h_ffn = self.norm2(x)
        delta = self.ffn(h_ffn)
        base_x = x + delta
        aux_loss = None
        if isinstance(self.ffn, SparseMoEFFN) and self.ffn.last_aux_loss is not None:
            aux_loss = self.ffn.last_aux_loss
            self.ffn.last_aux_loss = None
        if self.calc_expert is not None:
            calc_out, calc_aux = self.calc_expert.forward_train(
                h_ffn, reset_mask, calc_targets, detach_router=self.detach_router_input
            )
            delta = delta + self._rms_match_expert_out(base_x, calc_out)
            aux_loss = calc_aux if aux_loss is None else (aux_loss + calc_aux)
        if self.vm_expert is not None:
            vm_out, vm_aux = self.vm_expert.forward_train(
                h_ffn, reset_mask, vm_targets, detach_router=self.detach_router_input
            )
            delta = delta + self._rms_match_expert_out(base_x, vm_out)
            aux_loss = vm_aux if aux_loss is None else (aux_loss + vm_aux)
        x = x + delta
        return x, v_first, aux_loss

    def step(self, x_t, state, reset_mask=None, v_first=None, trace_log=None):
        has_experts = (self.calc_expert is not None) or (self.vm_expert is not None)
        cell_st = state["cell"] if (isinstance(state, dict) and "cell" in state) else state
        calc_st = state.get("calc") if (isinstance(state, dict) and "cell" in state) else None
        vm_st = state.get("vm") if (isinstance(state, dict) and "cell" in state) else None
        h_rec, new_cell_st, v_first = self.cell.step(self.norm1(x_t), cell_st, reset_mask=reset_mask, v_first=v_first)
        x_t = x_t + h_rec
        h_ffn = self.norm2(x_t)
        delta = self.ffn(h_ffn)
        if not has_experts:
            return x_t + delta, new_cell_st, v_first
        base_x = x_t + delta
        new_st: dict[str, Any] = {"cell": new_cell_st}
        if self.calc_expert is not None:
            calc_out, new_calc_st = self.calc_expert.step(h_ffn, calc_st, reset_mask=reset_mask, trace_log=trace_log)
            delta = delta + self._rms_match_expert_out(base_x, calc_out)
            new_st["calc"] = new_calc_st
        if self.vm_expert is not None:
            vm_out, new_vm_st = self.vm_expert.step(h_ffn, vm_st, reset_mask=reset_mask, trace_log=trace_log)
            delta = delta + self._rms_match_expert_out(base_x, vm_out)
            new_st["vm"] = new_vm_st
        return x_t + delta, new_st, v_first


class FrontierPureRNN(nn.Module):
    """100% Pure Dense Frontier RNN Family (0 attention layers, 0 KV cache).

    Supports both standard depth (`loop_iters=1`) and Design-A Looped Pure-RNN
    (`loop_iters > 1`: shared-weight recurrent core with independent per-loop
    recurrent matrix states S[r, l] -> 2D recurrence across Time x Depth with
    O(1) sequence memory and test-time depth scaling).
    """

    def __init__(self, cfg: FrontierPureConfig):
        super().__init__()
        assert cfg.loop_iters >= 1, f"loop_iters must be >= 1, got {cfg.loop_iters}"
        self.cfg = cfg
        self.is_looped = int(cfg.loop_iters) > 1
        if self.is_looped:
            assert cfg.loop_prelude_layers >= 0 and cfg.loop_coda_layers >= 0
            n_core = cfg.n_layers - cfg.loop_prelude_layers - cfg.loop_coda_layers
            assert n_core >= 1, (
                f"Looped FrontierPureRNN needs >= 1 core block: n_layers={cfg.n_layers}, "
                f"prelude={cfg.loop_prelude_layers}, coda={cfg.loop_coda_layers}"
            )
            assert cfg.loop_inject_mode in ("gated", "adapter", "none"), (
                f"Unknown loop_inject_mode={cfg.loop_inject_mode!r}"
            )
            self._p_end = int(cfg.loop_prelude_layers)
            self._c_start = int(cfg.n_layers - cfg.loop_coda_layers)
        else:
            self._p_end = 0
            self._c_start = int(cfg.n_layers)

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([FrontierPureBlock(cfg, i) for i in range(cfg.n_layers)])

        # Design-A recurrent depth modules (only allocated when loop_iters > 1 -> 0 overhead for unlooped checkpoints!)
        if self.is_looped:
            max_loops = max(int(cfg.loop_max_iters), int(cfg.loop_iters), 8)
            self.loop_step_emb = nn.Embedding(max_loops, cfg.d_model)
            self.loop_state_norm = FusedRMSNormHIP(cfg.d_model, eps=cfg.rms_norm_eps)
            if cfg.loop_inject_mode in ("gated", "adapter"):
                self.loop_pre_norm = FusedRMSNormHIP(cfg.d_model, eps=cfg.rms_norm_eps)
            if cfg.loop_inject_mode == "gated":
                self.loop_inject_gate = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
            elif cfg.loop_inject_mode == "adapter":
                self.loop_adapter = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)

        self.norm_f = FusedRMSNormHIP(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._init_weights()
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    def effective_layers_for(self, num_loops: int | None = None) -> int:
        if not self.is_looped:
            return int(self.cfg.n_layers)
        R = max(1, int(self.cfg.loop_iters if num_loops is None else num_loops))
        n_core = self._c_start - self._p_end
        return int(self._p_end + R * n_core + (self.cfg.n_layers - self._c_start))

    def _init_weights(self):
        skip_bias = (
            "gamma_up", "beta_proj", "beta_e_proj", "beta_w_proj", "eta_proj",
            "vres_gate", "lr_proj", "wd_proj", "mom_proj",
            "fast_gamma_up", "fast_beta_proj", "fast_eta_proj", "mem_mix_proj",
            "loop_inject_gate",
        )
        eff_layers = max(1, self.effective_layers_for())
        for name, m in self.named_modules():
            if "calc_expert" in name or "vm_expert" in name:
                continue
            if isinstance(m, nn.Linear):
                std = 0.02 / math.sqrt(2 * eff_layers) if name.endswith(("o_proj", "w_down")) else 0.02
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None and not name.endswith(skip_bias):
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        if self.is_looped:
            with torch.no_grad():
                nn.init.normal_(self.loop_step_emb.weight, mean=0.0, std=0.01)
                if self.cfg.loop_inject_mode == "gated":
                    # Gentle ~12% prelude anchor re-injection at init (mirrors vres_gate stability)
                    nn.init.normal_(self.loop_inject_gate.weight, mean=0.0, std=0.02)
                    self.loop_inject_gate.bias.fill_(-2.0)
                elif self.cfg.loop_inject_mode == "adapter":
                    D = self.cfg.d_model
                    nn.init.normal_(self.loop_adapter.weight, mean=0.0, std=0.01)
                    eye = torch.eye(D, dtype=self.loop_adapter.weight.dtype)
                    self.loop_adapter.weight[:, :D].add_(0.85 * eye)
                    self.loop_adapter.weight[:, D:].add_(0.15 * eye)

    def _apply_loop_inject(
        self,
        x: torch.Tensor,
        x_pre_norm: torch.Tensor | None,
        loop_idx: int,
    ) -> torch.Tensor:
        """Shared depth-loop injection used verbatim by both forward() and step()."""
        emb_idx = min(int(loop_idx), self.loop_step_emb.num_embeddings - 1)
        step_e = self.loop_step_emb.weight[emb_idx].to(x.dtype)
        if loop_idx == 0:
            return x + step_e
        x_n = self.loop_state_norm(x)
        mode = self.cfg.loop_inject_mode
        if mode == "gated":
            alpha = torch.sigmoid(self.loop_inject_gate(x_n))
            return (1.0 - alpha) * x_n + alpha * x_pre_norm + step_e
        if mode == "adapter":
            return self.loop_adapter(torch.cat([x_n, x_pre_norm], dim=-1)) + step_e
        return x_n + step_e

    @staticmethod
    def clear_expert_states(states: dict[str, Any] | None) -> None:
        """Clear CalcExpert/VMExpert scratchpads across all slots (works identically for unlooped & looped!)."""
        if not states or "layers" not in states:
            return
        for blk_st in states["layers"]:
            if isinstance(blk_st, dict):
                if "calc" in blk_st:
                    blk_st["calc"] = None
                if "vm" in blk_st:
                    blk_st["vm"] = None

    @staticmethod
    def is_expert_reading(states: dict[str, Any] | None) -> bool:
        """Return True if any CalcExpert/VMExpert slot is actively emitting exact digits."""
        if not states or "layers" not in states:
            return False
        for blk_st in states["layers"]:
            if isinstance(blk_st, dict):
                cs = blk_st.get("calc")
                vs = blk_st.get("vm")
                if cs is not None and float(cs["read_phase"][0, 2].item()) > 0.5:
                    return True
                if vs is not None and float(vs["read_phase"][0, 2].item()) > 0.5:
                    return True
        return False

    def _doc_signals(self, idx: torch.Tensor):
        reset_mask = F.pad(idx[:, :-1] == self.cfg.eos_id, (1, 0), value=False)
        doc_ids = torch.cumsum(reset_mask.long(), dim=1)
        return doc_ids, reset_mask

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        ignore_index: int = -100,
        isolate_docs: bool = True,
        calc_targets: dict[str, torch.Tensor] | None = None,
        vm_targets: dict[str, torch.Tensor] | None = None,
        return_router_loss: bool = False,
        num_loops: int | None = None,
        return_loop_logits: bool = False,
        return_hidden: bool = False,
    ):
        doc_ids, reset_mask = self._doc_signals(idx) if isolate_docs else (None, None)
        x = self.tok_emb(idx)
        v_first = None
        router_loss = torch.zeros((), device=idx.device, dtype=torch.float32)
        loop_logits: list[torch.Tensor] = []

        if not self.is_looped:
            use_gc = bool(getattr(self, "grad_checkpointing", False)) and self.training
            for block in self.blocks:
                if use_gc:
                    def _blk_fn(h_in, vf_in, _blk=block):
                        return _blk(
                            h_in, doc_ids=doc_ids, reset_mask=reset_mask, v_first=vf_in,
                            calc_targets=calc_targets, vm_targets=vm_targets,
                        )
                    x, v_first, blk_aux = torch.utils.checkpoint.checkpoint(
                        _blk_fn, x, v_first, use_reentrant=False
                    )
                else:
                    x, v_first, blk_aux = block(
                        x, doc_ids=doc_ids, reset_mask=reset_mask, v_first=v_first,
                        calc_targets=calc_targets, vm_targets=vm_targets,
                    )
                if blk_aux is not None:
                    router_loss = router_loss + blk_aux
        else:
            R = max(1, int(self.cfg.loop_iters if num_loops is None else num_loops))
            # 1. Prelude (runs once per sequence; establishes token repr & v_first anchor)
            for i in range(0, self._p_end):
                x, v_first, blk_aux = self.blocks[i](
                    x, doc_ids=doc_ids, reset_mask=reset_mask, v_first=v_first,
                    calc_targets=calc_targets, vm_targets=vm_targets,
                )
                if blk_aux is not None:
                    router_loss = router_loss + blk_aux

            x_pre_norm = (
                self.loop_pre_norm(x)
                if self.cfg.loop_inject_mode in ("gated", "adapter")
                else None
            )

            # 2. Recurrent-Depth Core (Design A: shared weights across R loops; each loop r runs its own parallel scan!)
            use_tbptt = (
                self.training
                and int(self.cfg.loop_bptt_iters) > 0
                and R > int(self.cfg.loop_bptt_iters)
                and (self.cfg.loop_inject_mode != "none" or self._p_end == 0)
            )
            grad_start_r = (R - int(self.cfg.loop_bptt_iters)) if use_tbptt else 0

            for r in range(R):
                ctx = torch.no_grad() if r < grad_start_r else contextlib.nullcontext()
                with ctx:
                    x = self._apply_loop_inject(x, x_pre_norm, r)
                    for i in range(self._p_end, self._c_start):
                        x, v_first, blk_aux = self.blocks[i](
                            x, doc_ids=doc_ids, reset_mask=reset_mask, v_first=v_first,
                            calc_targets=calc_targets, vm_targets=vm_targets,
                        )
                        if blk_aux is not None and r >= grad_start_r:
                            router_loss = router_loss + blk_aux
                    if return_loop_logits:
                        h_r = self.norm_f(x)
                        loop_logits.append(h_r if return_hidden else self.lm_head(h_r))

            # 3. Coda (runs once after all R latent thinking loops; canonical home for CalcExpert / VMExpert)
            for i in range(self._c_start, self.cfg.n_layers):
                x, v_first, blk_aux = self.blocks[i](
                    x, doc_ids=doc_ids, reset_mask=reset_mask, v_first=v_first,
                    calc_targets=calc_targets, vm_targets=vm_targets,
                )
                if blk_aux is not None:
                    router_loss = router_loss + blk_aux

        h_norm = self.norm_f(x)
        if return_hidden:
            return x, h_norm, router_loss, loop_logits

        logits = self.lm_head(h_norm)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=ignore_index)
        if return_loop_logits:
            if return_router_loss:
                return logits, loss, router_loss, loop_logits
            return logits, loss, loop_logits
        if return_router_loss:
            return logits, loss, router_loss
        return logits, loss

    def step(
        self,
        token_t: torch.Tensor,
        states: dict[str, Any] | None,
        isolate_docs: bool = True,
        trace_log: list[dict[str, Any]] | None = None,
        num_loops: int | None = None,
    ):
        B = token_t.size(0)
        R = 1 if not self.is_looped else max(1, int(self.cfg.loop_iters if num_loops is None else num_loops))
        n_slots = self.effective_layers_for(R)
        if states is None:
            layer_states: list[Any] = [None] * n_slots
            prev_eos = torch.zeros(B, device=token_t.device, dtype=torch.bool)
        else:
            layer_states, prev_eos = states["layers"], states["prev_eos"]
            assert len(layer_states) == n_slots, (
                f"State slot mismatch: expected {n_slots} slots for num_loops={R}, got {len(layer_states)}"
            )
        reset_mask = prev_eos if isolate_docs else None
        x = self.tok_emb(token_t)
        v_first = None
        new_layers: list[Any] = []

        if not self.is_looped:
            for block, st in zip(self.blocks, layer_states):
                x, new_st, v_first = block.step(x, st, reset_mask=reset_mask, v_first=v_first, trace_log=trace_log)
                new_layers.append(new_st)
        else:
            slot = 0
            # 1. Prelude slots
            for i in range(0, self._p_end):
                x, new_st, v_first = self.blocks[i].step(
                    x, layer_states[slot], reset_mask=reset_mask, v_first=v_first, trace_log=trace_log
                )
                new_layers.append(new_st)
                slot += 1

            x_pre_norm = (
                self.loop_pre_norm(x)
                if self.cfg.loop_inject_mode in ("gated", "adapter")
                else None
            )

            # 2. Core slots: independent recurrent matrix state S[r, k] for every loop pass r and core block k!
            for r in range(R):
                x = self._apply_loop_inject(x, x_pre_norm, r)
                for i in range(self._p_end, self._c_start):
                    x, new_st, v_first = self.blocks[i].step(
                        x, layer_states[slot], reset_mask=reset_mask, v_first=v_first, trace_log=trace_log
                    )
                    new_layers.append(new_st)
                    slot += 1

            # 3. Coda slots
            for i in range(self._c_start, self.cfg.n_layers):
                x, new_st, v_first = self.blocks[i].step(
                    x, layer_states[slot], reset_mask=reset_mask, v_first=v_first, trace_log=trace_log
                )
                new_layers.append(new_st)
                slot += 1

        logits = self.lm_head(self.norm_f(x))
        return logits, {"layers": new_layers, "prev_eos": (token_t == self.cfg.eos_id)}

    @torch.no_grad()
    def inspect_loop_trajectory(
        self,
        prompt_ids: torch.Tensor,
        tok: Any | None = None,
        num_loops: int | None = None,
        top_k: int = 5,
        isolate_docs: bool = True,
    ) -> list[dict[str, Any]]:
        """Dev X-ray: Logit-Lens + entropy + hidden delta across every depth loop r = 1..R at the last token."""
        assert self.is_looped, "inspect_loop_trajectory requires a looped model (loop_iters > 1)."
        assert prompt_ids.ndim == 2 and prompt_ids.size(0) == 1 and prompt_ids.size(1) >= 1
        was_training = self.training
        self.eval()
        R = max(1, int(self.cfg.loop_iters if num_loops is None else num_loops))
        st = None
        for t in range(prompt_ids.size(1) - 1):
            _, st = self.step(prompt_ids[:, t], states=st, isolate_docs=isolate_docs, num_loops=R)

        n_slots = self.effective_layers_for(R)
        if st is None:
            layer_states: list[Any] = [None] * n_slots
            prev_eos = torch.zeros(1, device=prompt_ids.device, dtype=torch.bool)
        else:
            layer_states, prev_eos = st["layers"], st["prev_eos"]
        reset_mask = prev_eos if isolate_docs else None

        x = self.tok_emb(prompt_ids[:, -1])
        v_first = None
        slot = 0
        for i in range(0, self._p_end):
            x, _, v_first = self.blocks[i].step(x, layer_states[slot], reset_mask=reset_mask, v_first=v_first)
            slot += 1
        x_pre_norm = self.loop_pre_norm(x) if self.cfg.loop_inject_mode in ("gated", "adapter") else None

        def _summarize(stage: str, x_vec: torch.Tensor, prev_vec: torch.Tensor | None) -> dict[str, Any]:
            lg = self.lm_head(self.norm_f(x_vec))[0].float()
            probs = F.softmax(lg, dim=-1)
            ent = float(-(probs * (probs.clamp_min(1e-12)).log()).sum().item())
            tv, ti = torch.topk(probs, k=min(top_k, probs.numel()))
            top_items = []
            for p_v, tid_v in zip(tv.tolist(), ti.tolist()):
                rec: dict[str, Any] = {"id": int(tid_v), "prob": round(float(p_v), 4)}
                if tok is not None:
                    rec["text"] = tok.decode([int(tid_v)])
                top_items.append(rec)
            delta = (
                round(float((x_vec.float() - prev_vec.float()).norm().item() / math.sqrt(x_vec.size(-1))), 4)
                if prev_vec is not None
                else 0.0
            )
            return {"stage": stage, "entropy": round(ent, 4), "delta_rms": delta, "top_k": top_items}

        traj: list[dict[str, Any]] = []
        prev_x = x.clone()
        for r in range(R):
            x = self._apply_loop_inject(x, x_pre_norm, r)
            for i in range(self._p_end, self._c_start):
                x, _, v_first = self.blocks[i].step(x, layer_states[slot], reset_mask=reset_mask, v_first=v_first)
                slot += 1
            traj.append(_summarize(f"loop_{r + 1}", x, prev_x))
            prev_x = x.clone()

        for i in range(self._c_start, self.cfg.n_layers):
            x, _, v_first = self.blocks[i].step(x, layer_states[slot], reset_mask=reset_mask, v_first=v_first)
            slot += 1
        traj.append(_summarize("coda_final", x, prev_x))

        if was_training:
            self.train()
        return traj

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 180,
        temperature: float = 0.75,
        min_p: float = 0.05,
        top_p: float = 0.92,
        repetition_penalty: float = 1.10,
        presence_penalty: float = 0.15,
        stop_on_eos: bool = True,
        num_loops: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        st = None
        lg = None
        for t in range(prompt_ids.size(1)):
            lg, st = self.step(prompt_ids[:, t], states=st, isolate_docs=True, num_loops=num_loops)
        hist = prompt_ids.clone()
        prompt_len = prompt_ids.size(1)
        for _ in range(max_new_tokens):
            gen_only = hist[:, prompt_len:]
            nxt = sample_logits(
                lg,
                recent_tokens=gen_only[:, -64:] if gen_only.size(1) > 0 else None,
                temperature=temperature,
                min_p=min_p,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
            )
            hist = torch.cat([hist, nxt.unsqueeze(1)], dim=1)
            if stop_on_eos and hist.size(0) == 1 and int(nxt.item()) == self.cfg.eos_id:
                break
            lg, st = self.step(nxt, states=st, isolate_docs=True, num_loops=num_loops)
        return hist

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def state_memory_kb(self, num_loops: int | None = None) -> float:
        dh = self.cfg.d_model // self.cfg.n_heads
        conv_f = 3 * self.cfg.d_model * (self.cfg.conv_kernel - 1)
        mat_f = self.cfg.n_heads * dh * dh
        if self.cfg.cell_kind == "kda":
            per = mat_f + conv_f
        elif self.cfg.cell_kind == "gendelta_vfirst":
            per = mat_f + 4 * self.cfg.d_model * (self.cfg.conv_kernel - 1)
        elif self.cfg.cell_kind == "titans_momentum":
            per = 2 * mat_f + conv_f  # S + M
        elif self.cfg.cell_kind == "ttt_mlp":
            dm = dh * self.cfg.ttt_mlp_mult
            per = mat_f + 4 * self.cfg.n_heads * dh * dm + conv_f
        else:  # titans_ttt_mlp: fast (S, M) + deep (W1, W2, M1, M2)
            dm = dh * self.cfg.ttt_mlp_mult
            per = 2 * mat_f + 4 * self.cfg.n_heads * dh * dm + conv_f
        eff_l = self.effective_layers_for(num_loops)
        return round(eff_l * per * 4.0 / 1024.0, 2)


def build_pure_frontier_suite(vocab_size: int = 4096, d_model: int = 384, n_layers: int = 6, n_heads: int = 6) -> dict[str, tuple[dict[str, Any], FrontierPureRNN]]:
    """Build tightly parameter-matched (~14.11M +/- 0.12% dense params) pure-RNN architectures."""
    specs: dict[str, dict[str, Any]] = {
        "kda": dict(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=1104, cell_kind="kda"),
        "gendelta_vfirst": dict(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=864, cell_kind="gendelta_vfirst"),
        "titans_momentum": dict(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=992, cell_kind="titans_momentum"),
        "ttt_mlp": dict(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=944, cell_kind="ttt_mlp", ttt_chunk_size=32, ttt_mlp_mult=1),
        "titans_ttt_mlp": dict(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=944, cell_kind="titans_ttt_mlp", ttt_chunk_size=32, ttt_mlp_mult=1),
    }
    return {k: (kw, FrontierPureRNN(FrontierPureConfig(**kw))) for k, kw in specs.items()}
