"""
Frontier-Grade Recurrent & Hybrid Language Model Architectures.

Upgrades over baseline Transformer-style RNNs (models.py):
  1. GatedDeltaNetMixer:
       S_t = gamma_t * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * k_t v_t^T
       - In-place key erasure & overwriting (delta rule) with beta_t in (0, 2)
         enabling negative eigenvalues / Householder reflections.
       - L2 QK-Norm guaranteeing strict contractivity ||gamma_t (I - beta_t k k^T)|| <= 1.
       - Exact O(T * C) Chunkwise Parallel WY representation for linear-time training.
       - Exact O(1) recurrent step() for inference (mathematically identical to chunkwise!).
       - Causal depthwise Conv1d (kernel_size=4) on Q, K, V before recurrence.
       - Per-head RMSNorm + SiLU output gate.
  2. Hybrid 3:1 Architecture (Qwen3-Next / Jamba / Nemotron-H pattern):
       3 GatedDeltaNet layers + 1 Grouped-Query Attention (GQA) + RoPE + QK-RMSNorm layer.
       Delivers 4x-8x KV cache reduction with exact global random-access retrieval.
  3. Modern Frontier Backbone:
       RMSNorm + SwiGLU FFN + weight-tied output softmax head + min-p & repetition/presence penalty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import apply_rope


BlockKind = Literal["deltanet", "softmax_state", "gru", "gqa_rope"]


@dataclass
class FrontierConfig:
    vocab_size: int = 512
    d_model: int = 128
    n_heads: int = 4
    n_kv_heads: int = 2          # Used by GQA attention layers (2:1 GQA ratio)
    d_ff: int = 256              # SwiGLU hidden dim
    block_types: tuple[BlockKind, ...] = ("deltanet", "deltanet", "deltanet", "deltanet")
    chunk_size: int = 32         # Chunk size C for O(T * C) WY parallel scan
    conv_kernel: int = 4         # Causal depthwise conv kernel size
    dropout: float = 0.05
    tie_weights: bool = True


# ---------------------------------------------------------------------------
# Frontier Backbone Primitives: RMSNorm, SwiGLU, CausalConv1d
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Llama / Qwen / DeltaNet standard)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SwiGLUFFN(nn.Module):
    """SwiGLU gated feed-forward network: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.05):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.dropout(self.w_down(F.silu(gate) * up))


class CausalDepthwiseConv1d(nn.Module):
    """
    Short causal depthwise 1D convolution (kernel_size=4) with exact O(1) recurrent step().
    Captures local n-grams and sharpens key/query features before recurrent mixing.
    """

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=kernel_size,
            groups=dim,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        xt = x.transpose(1, 2)  # (B, D, T)
        xt = F.pad(xt, (self.kernel_size - 1, 0))
        y = self.conv(xt)
        return y.transpose(1, 2)

    def step(self, x_t: torch.Tensor, conv_state: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        # x_t: (B, D); conv_state: (B, D, kernel_size - 1)
        B, D = x_t.shape
        k = self.kernel_size
        if conv_state is None:
            conv_state = torch.zeros(B, D, k - 1, device=x_t.device, dtype=x_t.dtype)
        window = torch.cat([conv_state, x_t.unsqueeze(-1)], dim=-1)  # (B, D, k)
        # conv.weight: (D, 1, k)
        w = self.conv.weight.squeeze(1)  # (D, k)
        out = (window * w.unsqueeze(0)).sum(dim=-1)
        if self.conv.bias is not None:
            out = out + self.conv.bias.unsqueeze(0)
        new_state = window[:, :, 1:]  # (B, D, k - 1)
        return out, new_state


# ---------------------------------------------------------------------------
# 1. Gated DeltaNet Mixer (Exact O(T*C) Chunkwise WY + Exact O(1) Step)
# ---------------------------------------------------------------------------

class GatedDeltaNetMixer(nn.Module):
    """
    Gated DeltaNet sequence mixer (Yang et al., ICLR 2025 / Qwen3-Next lineage):

        S_t = gamma_t * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * k_t v_t^T
        y_t = q_t^T S_t

    With L2-normalized q_t, k_t, decay gamma_t in (0, 1), and erasure/write rate
    beta_t in (0, 2) allowing negative eigenvalues (Householder reflections).

    - forward(): Exact O(T * C) chunkwise parallel WY scan via triangular solve.
    - step():    Exact O(1) recurrent step matching forward() to <1e-5.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        chunk_size: int = 32,
        conv_kernel: int = 4,
        dropout: float = 0.05,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)  # Output SiLU gate

        self.conv_q = CausalDepthwiseConv1d(d_model, kernel_size=conv_kernel)
        self.conv_k = CausalDepthwiseConv1d(d_model, kernel_size=conv_kernel)
        self.conv_v = CausalDepthwiseConv1d(d_model, kernel_size=conv_kernel)

        self.gamma_proj = nn.Linear(d_model, n_heads, bias=True)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Multi-scale decay bias: span fast local decay to very slow long-range memory
        with torch.no_grad():
            self.gamma_proj.bias.copy_(torch.linspace(0.5, 4.0, n_heads))
            nn.init.normal_(self.gamma_proj.weight, std=0.02)
            # beta = 2 * sigmoid(...) initialized near ~0.7 (healthy in-place update strength)
            self.beta_proj.bias.fill_(-0.6)
            nn.init.normal_(self.beta_proj.weight, std=0.02)

        self.head_norm = RMSNorm(self.head_dim)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).sum(dim=-1, keepdim=True) + eps)

    def _chunkwise_wy_scan(
        self,
        q: torch.Tensor,         # (B, H, T, Dh)
        k: torch.Tensor,         # (B, H, T, Dh)
        v: torch.Tensor,         # (B, H, T, Dh)
        log_gamma: torch.Tensor, # (B, H, T) <= 0
        beta: torch.Tensor,      # (B, H, T) in (0, 2)
    ) -> torch.Tensor:
        """
        Exact O(T * C) Chunkwise WY parallel algorithm for Gated DeltaNet.
        Pad T to a multiple of C, solve all (I + M)^{-1} intra-chunk triangular systems
        in parallel, then propagate S chunk-by-chunk across only T/C hops.
        """
        B, H, T, Dh = q.shape
        C = min(self.chunk_size, T)
        pad_len = (C - (T % C)) % C
        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))
            log_gamma = F.pad(log_gamma, (0, pad_len), value=0.0)
            beta = F.pad(beta, (0, pad_len), value=0.0)

        T_pad = q.size(2)
        N = T_pad // C

        # Reshape into N chunks of length C: (B, H, N, C, Dh) / (B, H, N, C)
        q_c = q.view(B, H, N, C, Dh)
        k_c = k.view(B, H, N, C, Dh)
        v_c = v.view(B, H, N, C, Dh)
        lg_c = log_gamma.view(B, H, N, C)
        beta_c = beta.view(B, H, N, C)

        # Intra-chunk cumulative log-decay G_r = sum_{j=0}^r log_gamma_j <= 0
        G = torch.cumsum(lg_c, dim=-1)                                   # (B, H, N, C)
        diff = G.unsqueeze(-1) - G.unsqueeze(-2)                         # (B, H, N, C, C)

        strict_lower = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
        lower_inc = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)

        # Causal decay matrices inside each chunk (zero overflow since diff <= 0 on lower triangle)
        decay_strict = torch.exp(diff.masked_fill(~strict_lower, float("-inf")))
        decay_inc = torch.exp(diff.masked_fill(~lower_inc, float("-inf")))

        # M_{r, j} = beta_r * exp(G_r - G_j) * (k_r^T k_j) for j < r
        kk = torch.matmul(k_c, k_c.transpose(-1, -2))                    # (B, H, N, C, C)
        M = beta_c.unsqueeze(-1) * decay_strict * kk

        eye = torch.eye(C, device=q.device, dtype=q.dtype)
        A = eye + M                                                      # Unit lower-triangular

        # Parallel WY factorizations across ALL chunks simultaneously!
        # W = A^{-1} (beta * exp(G) * K),  U = A^{-1} (beta * V)
        exp_G = torch.exp(G)                                             # (B, H, N, C)
        rhs_W = (beta_c * exp_G).unsqueeze(-1) * k_c                     # (B, H, N, C, Dh)
        rhs_U = beta_c.unsqueeze(-1) * v_c                               # (B, H, N, C, Dh)

        # Solve both RHS in one batched triangular solve over (B, H, N, C, 2*Dh)
        rhs = torch.cat([rhs_W, rhs_U], dim=-1)
        sol = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)
        W, U = sol.split(Dh, dim=-1)                                     # Each (B, H, N, C, Dh)

        # Precompute intra-chunk causal attention matrix: (Q K^T) * decay_inc
        qk_causal = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_inc # (B, H, N, C, C)
        q_scaled = exp_G.unsqueeze(-1) * q_c                             # (B, H, N, C, Dh)

        # Chunk-end decay factors for state propagation
        G_end = G[..., -1:]                                              # (B, H, N, 1)
        chunk_decay = torch.exp(G_end).unsqueeze(-1)                     # (B, H, N, 1, 1)
        k_end_scaled = torch.exp(G_end - G).unsqueeze(-1) * k_c          # (B, H, N, C, Dh)

        # Inter-chunk state recurrence: ONLY N = T/C dense matmul hops!
        S = torch.zeros(B, H, Dh, Dh, device=q.device, dtype=q.dtype)
        out_chunks = []
        for idx in range(N):
            # Effective chunk delta writes incorporating incoming state S
            u_eff = U[:, :, idx] - torch.matmul(W[:, :, idx], S)         # (B, H, C, Dh)
            # Chunk outputs = inter-chunk history + intra-chunk delta interactions
            y_chunk = torch.matmul(q_scaled[:, :, idx], S) + torch.matmul(qk_causal[:, :, idx], u_eff)
            out_chunks.append(y_chunk)
            # Propagate state to next chunk
            S = chunk_decay[:, :, idx] * S + torch.matmul(k_end_scaled[:, :, idx].transpose(-1, -2), u_eff)

        y = torch.cat(out_chunks, dim=2)                                 # (B, H, T_pad, Dh)
        if pad_len > 0:
            y = y[:, :, :T, :]
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        q = F.silu(self.conv_q(self.q_proj(x))).view(B, T, H, Dh).transpose(1, 2)
        k = F.silu(self.conv_k(self.k_proj(x))).view(B, T, H, Dh).transpose(1, 2)
        v = F.silu(self.conv_v(self.v_proj(x))).view(B, T, H, Dh).transpose(1, 2)
        g = F.silu(self.g_proj(x))                                       # (B, T, D)

        # L2 QK-Norm (essential for contractive Householder / delta-rule stability)
        q = self._l2_norm(q)
        k = self._l2_norm(k)

        log_gamma = F.logsigmoid(self.gamma_proj(x)).transpose(1, 2)     # (B, H, T)
        beta = 2.0 * torch.sigmoid(self.beta_proj(x)).transpose(1, 2)    # (B, H, T) in (0, 2)

        y = self._chunkwise_wy_scan(q, k, v, log_gamma, beta)            # (B, H, T, Dh)
        y = self.head_norm(y).transpose(1, 2).contiguous().view(B, T, D)
        return self.dropout(self.o_proj(g * y))

    def step(
        self, x_t: torch.Tensor, state: dict[str, torch.Tensor] | None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Exact O(1) recurrent step matching _chunkwise_wy_scan to <1e-5."""
        B, D = x_t.shape
        H, Dh = self.n_heads, self.head_dim

        cq = None if state is None else state["conv_q"]
        ck = None if state is None else state["conv_k"]
        cv = None if state is None else state["conv_v"]

        q_c, cq_new = self.conv_q.step(self.q_proj(x_t), cq)
        k_c, ck_new = self.conv_k.step(self.k_proj(x_t), ck)
        v_c, cv_new = self.conv_v.step(self.v_proj(x_t), cv)

        q = self._l2_norm(F.silu(q_c).view(B, H, Dh))
        k = self._l2_norm(F.silu(k_c).view(B, H, Dh))
        v = F.silu(v_c).view(B, H, Dh)
        g = F.silu(self.g_proj(x_t))

        gamma = torch.sigmoid(self.gamma_proj(x_t))                      # (B, H)
        beta = 2.0 * torch.sigmoid(self.beta_proj(x_t))                  # (B, H)

        if state is None:
            S_prev = torch.zeros(B, H, Dh, Dh, device=x_t.device, dtype=x_t.dtype)
        else:
            S_prev = state["S"]

        # Delta-rule update:
        #   S_dec = gamma * S_{t-1}
        #   pred  = k_t^T S_dec
        #   S_t   = S_dec + beta_t * k_t (v_t - pred)^T
        S_dec = gamma.view(B, H, 1, 1) * S_prev
        pred = torch.einsum("bhk,bhkv->bhv", k, S_dec)
        delta = beta.unsqueeze(-1) * (v - pred)
        S_new = S_dec + torch.einsum("bhk,bhv->bhkv", k, delta)

        y = torch.einsum("bhk,bhkv->bhv", q, S_new)
        y = self.head_norm(y).reshape(B, D)
        out = self.o_proj(g * y)
        return out, {"conv_q": cq_new, "conv_k": ck_new, "conv_v": cv_new, "S": S_new}


# ---------------------------------------------------------------------------
# 2. Frontier Softmax-State v2 (w/ Conv1d(k=4) + RMSNorm) for Fair Comparison
# ---------------------------------------------------------------------------

class SoftmaxStateV2Mixer(nn.Module):
    """Upgraded decay-only additive Softmax-State RNN with Conv1d(k=4) + RMSNorm."""

    def __init__(self, d_model: int, n_heads: int = 4, conv_kernel: int = 4, dropout: float = 0.05):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.eps = 1e-4

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.conv_q = CausalDepthwiseConv1d(d_model, kernel_size=conv_kernel)
        self.conv_k = CausalDepthwiseConv1d(d_model, kernel_size=conv_kernel)
        self.conv_v = CausalDepthwiseConv1d(d_model, kernel_size=conv_kernel)
        self.decay_proj = nn.Linear(d_model, n_heads, bias=True)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        with torch.no_grad():
            self.decay_proj.bias.copy_(torch.linspace(0.5, 4.0, n_heads))
            nn.init.normal_(self.decay_proj.weight, std=0.02)

        self.log_inv_temp_q = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        self.log_inv_temp_k = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        self.head_norm = RMSNorm(self.head_dim)
        self.dropout = nn.Dropout(dropout)

    def _fmap(self, q: torch.Tensor, k: torch.Tensor):
        iq = self.log_inv_temp_q.exp().clamp(0.25, 8.0)
        ik = self.log_inv_temp_k.exp().clamp(0.25, 8.0)
        if q.dim() == 3:
            iq, ik = iq.squeeze(2), ik.squeeze(2)
        return F.softmax(q * iq, dim=-1), F.softmax(k * ik, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        q = self.conv_q(self.q_proj(x)).view(B, T, H, Dh).transpose(1, 2)
        k = self.conv_k(self.k_proj(x)).view(B, T, H, Dh).transpose(1, 2)
        v = F.silu(self.conv_v(self.v_proj(x))).view(B, T, H, Dh).transpose(1, 2)
        g = F.silu(self.g_proj(x))

        qt, kt = self._fmap(q, k)
        lg = F.logsigmoid(self.decay_proj(x)).transpose(1, 2)
        G = torch.cumsum(lg, dim=-1)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        decay = torch.exp((G.unsqueeze(3) - G.unsqueeze(2)).masked_fill(mask, float("-inf")))
        scores = torch.matmul(qt, kt.transpose(-1, -2)) * decay
        y = torch.matmul(scores, v) / (scores.sum(dim=-1, keepdim=True) + self.eps)
        y = self.head_norm(y).transpose(1, 2).contiguous().view(B, T, D)
        return self.dropout(self.o_proj(g * y))

    def step(self, x_t: torch.Tensor, state: dict[str, torch.Tensor] | None):
        B, D = x_t.shape
        H, Dh = self.n_heads, self.head_dim
        cq = None if state is None else state["conv_q"]
        ck = None if state is None else state["conv_k"]
        cv = None if state is None else state["conv_v"]
        q_c, cq_new = self.conv_q.step(self.q_proj(x_t), cq)
        k_c, ck_new = self.conv_k.step(self.k_proj(x_t), ck)
        v_c, cv_new = self.conv_v.step(self.v_proj(x_t), cv)
        q = q_c.view(B, H, Dh)
        k = k_c.view(B, H, Dh)
        v = F.silu(v_c).view(B, H, Dh)
        g = F.silu(self.g_proj(x_t))
        gamma = torch.sigmoid(self.decay_proj(x_t))
        qt, kt = self._fmap(q, k)

        S = torch.zeros(B, H, Dh, Dh, device=x_t.device, dtype=x_t.dtype) if state is None else state["S"]
        z = torch.zeros(B, H, Dh, device=x_t.device, dtype=x_t.dtype) if state is None else state["z"]
        S_new = gamma.view(B, H, 1, 1) * S + torch.einsum("bhk,bhv->bhkv", kt, v)
        z_new = gamma.view(B, H, 1) * z + kt
        num = torch.einsum("bhk,bhkv->bhv", qt, S_new)
        den = (qt * z_new).sum(dim=-1, keepdim=True) + self.eps
        y = self.head_norm(num / den).reshape(B, D)
        return self.o_proj(g * y), {"conv_q": cq_new, "conv_k": ck_new, "conv_v": cv_new, "S": S_new, "z": z_new}


# ---------------------------------------------------------------------------
# 3. Frontier GQA + RoPE + QK-RMSNorm Attention Mixer (for Hybrid & Transformer)
# ---------------------------------------------------------------------------

class GQARoPEAttentionMixer(nn.Module):
    """
    Modern Frontier Causal Softmax Attention:
      - Grouped-Query Attention (n_kv_heads < n_heads => cuts KV cache 2x+)
      - QK-RMSNorm (Qwen3 / Gemma-2 logit stabilization)
      - Rotary Positional Embeddings (RoPE)
    """

    def __init__(self, d_model: int, n_heads: int = 4, n_kv_heads: int = 2, dropout: float = 0.05):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return x
        B, Hkv, T, Dh = x.shape
        return x.unsqueeze(2).expand(B, Hkv, self.n_rep, T, Dh).reshape(B, self.n_heads, T, Dh)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Hkv, Dh = self.n_heads, self.n_kv_heads, self.head_dim

        q = self.q_norm(self.q_proj(x).view(B, T, H, Dh)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, Hkv, Dh)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, Hkv, Dh).transpose(1, 2)

        pos = torch.arange(T, device=x.device)
        q = apply_rope(q, pos)
        k = apply_rope(k, pos)

        k_exp = self._repeat_kv(k)
        v_exp = self._repeat_kv(v)

        scores = torch.matmul(q, k_exp.transpose(-1, -2)) / math.sqrt(Dh)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        attn = self.attn_dropout(F.softmax(scores.masked_fill(mask, float("-inf")), dim=-1))
        y = torch.matmul(attn, v_exp).transpose(1, 2).contiguous().view(B, T, D)
        return self.resid_dropout(self.o_proj(y))

    def step(
        self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor] | None, pos: int = 0
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, D = x_t.shape
        H, Hkv, Dh = self.n_heads, self.n_kv_heads, self.head_dim

        q = self.q_norm(self.q_proj(x_t).view(B, H, Dh)).unsqueeze(2)    # (B, H, 1, Dh)
        k = self.k_norm(self.k_proj(x_t).view(B, Hkv, Dh)).unsqueeze(2)  # (B, Hkv, 1, Dh)
        v = self.v_proj(x_t).view(B, Hkv, Dh).unsqueeze(2)

        p = torch.tensor([pos], device=x_t.device)
        q = apply_rope(q, p)
        k = apply_rope(k, p)

        if state is not None:
            k = torch.cat([state[0], k], dim=2)
            v = torch.cat([state[1], v], dim=2)

        k_exp = self._repeat_kv(k)
        v_exp = self._repeat_kv(v)
        scores = torch.matmul(q, k_exp.transpose(-1, -2)) / math.sqrt(Dh)
        attn = F.softmax(scores, dim=-1)
        y = torch.matmul(attn, v_exp).squeeze(2).contiguous().view(B, D)
        return self.o_proj(y), (k, v)


class GRUV2Mixer(nn.Module):
    """GRU mixer inside the RMSNorm + SwiGLU Frontier skeleton."""

    def __init__(self, d_model: int, dropout: float = 0.05):
        super().__init__()
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.gru(x)
        return self.dropout(y)

    def step(self, x_t: torch.Tensor, state: torch.Tensor | None):
        y, new_state = self.gru(x_t.unsqueeze(1), state)
        return y.squeeze(1), new_state


# ---------------------------------------------------------------------------
# Unified Frontier Block & Language Model (Pure Recurrent, Hybrid, or Attention)
# ---------------------------------------------------------------------------

class FrontierBlock(nn.Module):
    def __init__(self, cfg: FrontierConfig, kind: BlockKind):
        super().__init__()
        self.kind = kind
        self.norm1 = RMSNorm(cfg.d_model)
        self.norm2 = RMSNorm(cfg.d_model)

        if kind == "deltanet":
            self.mixer: nn.Module = GatedDeltaNetMixer(
                cfg.d_model,
                n_heads=cfg.n_heads,
                chunk_size=cfg.chunk_size,
                conv_kernel=cfg.conv_kernel,
                dropout=cfg.dropout,
            )
        elif kind == "softmax_state":
            self.mixer = SoftmaxStateV2Mixer(
                cfg.d_model, n_heads=cfg.n_heads, conv_kernel=cfg.conv_kernel, dropout=cfg.dropout
            )
        elif kind == "gru":
            self.mixer = GRUV2Mixer(cfg.d_model, dropout=cfg.dropout)
        elif kind == "gqa_rope":
            self.mixer = GQARoPEAttentionMixer(
                cfg.d_model, n_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads, dropout=cfg.dropout
            )
        else:
            raise ValueError(f"Unknown block kind: {kind}")

        self.ffn = SwiGLUFFN(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

    def step(self, x_t: torch.Tensor, state: Any, pos: int = 0) -> tuple[torch.Tensor, Any]:
        if isinstance(self.mixer, GQARoPEAttentionMixer):
            h, new_st = self.mixer.step(self.norm1(x_t), state, pos=pos)
        else:
            h, new_st = self.mixer.step(self.norm1(x_t), state)
        x_t = x_t + h
        x_t = x_t + self.ffn(self.norm2(x_t))
        return x_t, new_st


class FrontierLM(nn.Module):
    """
    Frontier-style Language Model supporting pure Gated DeltaNet, 3:1 Hybrid
    (3 DeltaNet + 1 GQA-RoPE), upgraded Softmax-State, Res-GRU, and GQA-RoPE Transformer.
    """

    def __init__(self, cfg: FrontierConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([FrontierBlock(cfg, k) for k in cfg.block_types])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self._init_weights()
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    def _init_weights(self):
        n_layers = len(self.cfg.block_types)
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                std = 0.02 / math.sqrt(2 * n_layers) if name.endswith(("o_proj", "w_down")) else 0.02
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None and not name.endswith(("gamma_proj", "beta_proj", "decay_proj")):
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, ignore_index: int = -100):
        x = self.emb_drop(self.tok_emb(idx))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.norm_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=ignore_index)
        return logits, loss

    def step(self, token_t: torch.Tensor, pos: int, states: list[Any] | None) -> tuple[torch.Tensor, list[Any]]:
        if states is None:
            states = [None] * len(self.blocks)
        x = self.tok_emb(token_t)
        new_states = []
        for block, st in zip(self.blocks, states):
            x, new_st = block.step(x, st, pos=pos)
            new_states.append(new_st)
        logits = self.lm_head(self.norm_f(x))
        return logits, new_states

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        min_p: float = 0.05,
        top_p: float = 0.95,
        repetition_penalty: float = 1.12,
        presence_penalty: float = 0.25,
        penalty_window: int = 64,
    ) -> torch.Tensor:
        """Autoregressive decoding with frontier sampling (min-p + repetition/presence penalty)."""
        self.eval()
        B, T_prompt = prompt_ids.shape
        states = None
        logits = None
        for t in range(T_prompt):
            logits, states = self.step(prompt_ids[:, t], pos=t, states=states)

        history = prompt_ids.clone()
        pos = T_prompt
        for _ in range(max_new_tokens):
            recent = history[:, -penalty_window:] if penalty_window > 0 else history
            next_tok = sample_frontier_logits(
                logits,
                recent_tokens=recent,
                temperature=temperature,
                min_p=min_p,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
            )
            history = torch.cat([history, next_tok.unsqueeze(1)], dim=1)
            logits, states = self.step(next_tok, pos=pos, states=states)
            pos += 1
        return history


# ---------------------------------------------------------------------------
# Frontier Softmax Sampling: Min-p + Top-p + Repetition & Presence Penalty
# ---------------------------------------------------------------------------

def sample_frontier_logits(
    logits: torch.Tensor,
    recent_tokens: torch.Tensor | None = None,
    temperature: float = 0.8,
    min_p: float = 0.05,
    top_p: float = 0.95,
    repetition_penalty: float = 1.12,
    presence_penalty: float = 0.25,
) -> torch.Tensor:
    """Apply repetition/presence penalties, temperature, min-p, and top-p softmax sampling."""
    scores = logits.clone()
    if recent_tokens is not None and (repetition_penalty != 1.0 or presence_penalty != 0.0):
        B = scores.size(0)
        for b in range(B):
            uniq = torch.unique(recent_tokens[b])
            if repetition_penalty != 1.0:
                vals = scores[b, uniq]
                scores[b, uniq] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
            if presence_penalty != 0.0:
                scores[b, uniq] = scores[b, uniq] - presence_penalty

    if temperature <= 0.0:
        return torch.argmax(scores, dim=-1)

    probs = F.softmax(scores / temperature, dim=-1)

    # Min-p filtering: drop tokens with p < min_p * p_max (adapts dynamically to entropy!)
    if min_p > 0.0:
        p_max = probs.max(dim=-1, keepdim=True).values
        probs = probs.masked_fill(probs < (min_p * p_max), 0.0)

    # Top-p nucleus filtering
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum = torch.cumsum(sorted_probs, dim=-1)
        sorted_probs = sorted_probs.masked_fill((cum - sorted_probs) > top_p, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        pick = torch.multinomial(sorted_probs, num_samples=1).squeeze(-1)
        return sorted_idx.gather(-1, pick.unsqueeze(-1)).squeeze(-1)

    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_frontier_suite(vocab_size: int = 512, d_model: int = 96, chunk_size: int = 32) -> dict[str, tuple[dict[str, Any], FrontierLM]]:
    """
    Build all 5 parameter-matched (~360K params at vocab=512, d_model=96) Frontier v2 architectures:
      1. res_gru_v2          : GRU + RMSNorm + SwiGLU
      2. softmax_state_v2    : Additive Decay Softmax-State + Conv4 + RMSNorm + SwiGLU
      3. gated_deltanet      : Pure 4-layer Gated DeltaNet (Chunkwise WY + Conv4 + L2 QK-Norm + SwiGLU)
      4. hybrid_3_1          : Frontier 3:1 Hybrid (3 Gated DeltaNet + 1 GQA-RoPE Attention)
      5. transformer_gqa_rope: Pure 4-layer GQA + RoPE + QK-RMSNorm + SwiGLU Transformer
    """
    specs: dict[str, dict[str, Any]] = {
        "res_gru_v2": dict(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=4,
            n_kv_heads=2,
            d_ff=80,
            block_types=("gru", "gru", "gru", "gru"),
            chunk_size=chunk_size,
        ),
        "softmax_state_v2": dict(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=4,
            n_kv_heads=2,
            d_ff=112,
            block_types=("softmax_state", "softmax_state", "softmax_state", "softmax_state"),
            chunk_size=chunk_size,
        ),
        "gated_deltanet": dict(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=4,
            n_kv_heads=2,
            d_ff=112,
            block_types=("deltanet", "deltanet", "deltanet", "deltanet"),
            chunk_size=chunk_size,
        ),
        "hybrid_3_1": dict(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            block_types=("deltanet", "deltanet", "gqa_rope", "deltanet"),
            chunk_size=chunk_size,
        ),
        "transformer_gqa_rope": dict(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=4,
            n_kv_heads=2,
            d_ff=176,
            block_types=("gqa_rope", "gqa_rope", "gqa_rope", "gqa_rope"),
            chunk_size=chunk_size,
        ),
    }
    return {name: (kw, FrontierLM(FrontierConfig(**kw))) for name, kw in specs.items()}
