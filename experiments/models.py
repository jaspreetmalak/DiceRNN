"""
Transformer-Style RNN Architectures for Natural Language Generation.

Explores how adding Transformer architectural primitives — residual stream,
pre-LayerNorm, positional encoding, channel-mixing FFN, and internal/external
softmax layers — bridges the gap between classic RNNs and Transformers while
preserving O(1) per-token recurrent inference.

Architectures implemented:
1. VanillaRNNLM: Classic stacked Elman RNN or GRU (no residual, no LN, no PE, no FFN).
2. Res-GRU-LM: Transformer skeleton (residual stream + Pre-LN + PE + FFN + tied softmax)
   with a standard GRU as the sequence mixer.
3. Online-Softmax WKV RNN: Exact causal softmax over all past tokens with learned
   dynamic decay, computed in parallel for training and in O(1) recurrent state
   (a_t, b_t, m_t) via online log-sum-exp stabilization for inference.
4. Softmax-State Associative RNN: Multi-head recurrent associative memory whose keys
   and queries pass through temperature-scaled softmax layers (softmax(q/tau),
   softmax(k/tau)) with dynamic forget gates, yielding a normalized convex attention
   distribution over all past tokens in O(1) recurrent state (S_t, z_t).
5. Causal Transformer (GPT-style): Standard multi-head causal softmax attention
   baseline sharing the exact same residual stream, LayerNorm, PE, and FFN skeleton.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


PosEncodingType = Literal["sinusoidal", "learned", "rope", "none"]
MixerType = Literal["gru", "wkv_softmax", "softmax_state", "attention"]


@dataclass
class LMConfig:
    vocab_size: int = 65
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 256
    max_seq_len: int = 256
    dropout: float = 0.1
    mixer_type: MixerType = "softmax_state"
    pos_encoding: PosEncodingType = "sinusoidal"
    use_residual: bool = True
    use_layernorm: bool = True
    use_ffn: bool = True
    use_softmax_norm: bool = True  # Ablation toggle for internal softmax normalization
    wkv_heads: int = 16            # Independent dynamic-decay softmax heads for WKV
    tie_weights: bool = True


# ---------------------------------------------------------------------------
# Positional Encodings
# ---------------------------------------------------------------------------

class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding supporting arbitrary sequence lengths, with a
    variance-matched learnable amplitude scale (init_scale=0.03 => std ~ 0.021,
    matching std=0.02 token embeddings so PE never drowns out token semantics in Pre-LN).
    """

    def __init__(self, d_model: int, max_len: int = 4096, init_scale: float = 0.03):
        super().__init__()
        self.d_model = d_model
        self.scale = nn.Parameter(torch.tensor(init_scale, dtype=torch.float32))
        self.register_buffer("pe", self._build_table(max_len, d_model), persistent=False)

    @staticmethod
    def _build_table(length: int, d_model: int, device=None, dtype=None) -> torch.Tensor:
        position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(length, d_model, device=device, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        if dtype is not None:
            pe = pe.to(dtype)
        return pe

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """positions: LongTensor of shape (T,) or (B, T)."""
        max_pos = int(positions.max().item()) + 1
        if max_pos > self.pe.size(0):
            self.pe = self._build_table(max(max_pos, self.pe.size(0) * 2), self.d_model, device=self.pe.device, dtype=self.pe.dtype)
        return self.scale * self.pe[positions]


class LearnedPositionalEncoding(nn.Module):
    """Learned absolute positional embeddings (clamped at max_len for extrapolation)."""

    def __init__(self, d_model: int, max_len: int = 256):
        super().__init__()
        self.max_len = max_len
        self.emb = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        clamped = positions.clamp(max=self.max_len - 1)
        return self.emb(clamped)


# ---------------------------------------------------------------------------
# Building Blocks
# ---------------------------------------------------------------------------

class TokenShift(nn.Module):
    """
    1-step causal token shift (RWKV-style local temporal interpolation):
        x_tilde_t = mu * x_t + (1 - mu) * x_{t-1}
    Costs only one vector (B, D) in recurrent state and enriches local n-gram features.
    """

    def __init__(self, d_model: int, init_mu: float = 0.5):
        super().__init__()
        self.mu = nn.Parameter(torch.full((1, 1, d_model), init_mu))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        prev = F.pad(x[:, :-1, :], (0, 0, 1, 0))
        mu = torch.sigmoid(self.mu)
        return mu * x + (1.0 - mu) * prev

    def step(self, x_t: torch.Tensor, prev_x: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        # x_t: (B, D)
        if prev_x is None:
            prev_x = torch.zeros_like(x_t)
        mu = torch.sigmoid(self.mu.squeeze(0))  # (1, D)
        out = mu * x_t + (1.0 - mu) * prev_x
        return out, x_t


class FeedForward(nn.Module):
    """Transformer-style position-wise GELU MLP (channel mixing)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


# ---------------------------------------------------------------------------
# Sequence Mixers (Parallel forward + exact O(1) recurrent step)
# ---------------------------------------------------------------------------

class GRUSequenceMixer(nn.Module):
    """Standard GRU wrapped as a residual-stream sequence mixer."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.gru(x)
        return self.dropout(y)

    def step(self, x_t: torch.Tensor, state: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        # x_t: (B, D), state: (1, B, D)
        y, new_state = self.gru(x_t.unsqueeze(1), state)
        return y.squeeze(1), new_state


class OnlineSoftmaxWKVMixer(nn.Module):
    """
    Multi-Head Dynamic-Decay Online-Softmax Recurrence (RWKV / sLSTM inspired).

    For each head h in {1..H}, computes the exact causal softmax over all past tokens:
        wkv_{t, h} = sum_{i<=t} softmax_i( k_{i,h} - sum_{tau=i+1}^t w_{tau,h} + 1_{i=t} u_h ) * v_{i,h}
        y_t = W_o( sigmoid(r_t) * GroupNorm(wkv_t) )

    - Training: exact parallel matrix evaluation over (B, H, T, T).
    - Inference: exact O(1) online log-sum-exp recurrence with state (a_t, b_t, m_t, prev_x).
    - When `use_softmax_norm=False` (ablation), drops denominator normalization to test
      the impact of internal softmax normalization directly.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 16,
        dropout: float = 0.1,
        use_softmax_norm: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model={d_model} must be divisible by wkv_heads={n_heads}"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_softmax_norm = use_softmax_norm

        self.shift_r = TokenShift(d_model, init_mu=0.5)
        self.shift_k = TokenShift(d_model, init_mu=0.5)
        self.shift_v = TokenShift(d_model, init_mu=0.5)
        self.shift_w = TokenShift(d_model, init_mu=0.5)

        self.r_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads, bias=True)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.w_proj = nn.Linear(d_model, n_heads, bias=True)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Multi-scale decay bias: heads span fast local decay to slow long-range memory
        decay_init = torch.linspace(-3.5, 0.5, n_heads)
        with torch.no_grad():
            self.w_proj.bias.copy_(decay_init)
            nn.init.normal_(self.w_proj.weight, std=0.01)

        # Learned bonus on the current token (RWKV time_first)
        self.time_first = nn.Parameter(torch.zeros(n_heads))
        self.head_norm = nn.GroupNorm(n_heads, d_model)
        self.dropout = nn.Dropout(dropout)

    def _compute_decay(self, x_w: torch.Tensor) -> torch.Tensor:
        # Strictly positive per-step log-decay w_t >= 0
        return F.softplus(self.w_proj(x_w))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        xr = self.shift_r(x)
        xk = self.shift_k(x)
        xv = self.shift_v(x)
        xw = self.shift_w(x)

        r = torch.sigmoid(self.r_proj(xr))                          # (B, T, D)
        k = self.k_proj(xk).transpose(1, 2)                         # (B, H, T)
        v = self.v_proj(xv).view(B, T, H, Dh).transpose(1, 2)       # (B, H, T, Dh)
        w = self._compute_decay(xw).transpose(1, 2)                 # (B, H, T)

        # Cumulative decay G_t = sum_{tau=0}^t w_tau; G_t - G_i = sum_{tau=i+1}^t w_tau >= 0 for i <= t
        G = torch.cumsum(w, dim=-1)                                 # (B, H, T)
        # scores[b, h, t, i] = k[b, h, i] - (G[b, h, t] - G[b, h, i])
        scores = k.unsqueeze(2) - (G.unsqueeze(3) - G.unsqueeze(2)) # (B, H, T, T)

        # Add current-token bonus u_h on the diagonal (i == t)
        diag_idx = torch.arange(T, device=x.device)
        scores[:, :, diag_idx, diag_idx] = scores[:, :, diag_idx, diag_idx] + self.time_first.view(1, H, 1)

        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        if self.use_softmax_norm:
            scores = scores.masked_fill(causal_mask, float("-inf"))
            attn = F.softmax(scores, dim=-1)                        # Exact causal softmax!
        else:
            # Ablation: unnormalized decaying sigmoid-key recurrence (no softmax denominator)
            decay = torch.exp(-(G.unsqueeze(3) - G.unsqueeze(2)).clamp(min=0.0))
            decay = decay.masked_fill(causal_mask, 0.0)
            key_gate = torch.sigmoid(k).unsqueeze(2)
            attn = decay * key_gate

        wkv = torch.matmul(attn, v)                                 # (B, H, T, Dh)
        wkv = wkv.transpose(1, 2).contiguous().view(B * T, D)
        wkv = self.head_norm(wkv).view(B, T, D)
        return self.dropout(self.o_proj(r * wkv))

    def step(
        self, x_t: torch.Tensor, state: dict[str, torch.Tensor] | None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Exact O(1) recurrent step using online log-sum-exp stabilization.
        x_t: (B, D)
        """
        B, D = x_t.shape
        H, Dh = self.n_heads, self.head_dim

        prev_x = None if state is None else state["prev_x"]
        xr, _ = self.shift_r.step(x_t, prev_x)
        xk, _ = self.shift_k.step(x_t, prev_x)
        xv, _ = self.shift_v.step(x_t, prev_x)
        xw, _ = self.shift_w.step(x_t, prev_x)

        r = torch.sigmoid(self.r_proj(xr))               # (B, D)
        k = self.k_proj(xk)                              # (B, H)
        v = self.v_proj(xv).view(B, H, Dh)               # (B, H, Dh)
        w = self._compute_decay(xw)                      # (B, H)

        if self.use_softmax_norm:
            if state is None:
                a_prev = torch.zeros(B, H, Dh, device=x_t.device, dtype=x_t.dtype)
                b_prev = torch.zeros(B, H, 1, device=x_t.device, dtype=x_t.dtype)
                m_prev = torch.full((B, H), -1e30, device=x_t.device, dtype=x_t.dtype)
            else:
                a_prev, b_prev, m_prev = state["a"], state["b"], state["m"]

            m_decayed = m_prev - w                       # (B, H)
            k_now = k + self.time_first.unsqueeze(0)     # (B, H)
            p = torch.maximum(m_decayed, k_now)          # (B, H)
            e1 = torch.exp(m_decayed - p).unsqueeze(-1)  # (B, H, 1)
            e2 = torch.exp(k_now - p).unsqueeze(-1)      # (B, H, 1)
            wkv = (e1 * a_prev + e2 * v) / (e1 * b_prev + e2)

            # Update state without time_first for future steps
            m_new = torch.maximum(m_decayed, k)
            d1 = torch.exp(m_decayed - m_new).unsqueeze(-1)
            d2 = torch.exp(k - m_new).unsqueeze(-1)
            a_new = d1 * a_prev + d2 * v
            b_new = d1 * b_prev + d2
            new_state = {"prev_x": x_t, "a": a_new, "b": b_new, "m": m_new}
        else:
            a_prev = (
                torch.zeros(B, H, Dh, device=x_t.device, dtype=x_t.dtype)
                if state is None
                else state["a"]
            )
            decay = torch.exp(-w).unsqueeze(-1)
            a_new = decay * a_prev + torch.sigmoid(k).unsqueeze(-1) * v
            wkv = a_new
            new_state = {"prev_x": x_t, "a": a_new}

        wkv = wkv.view(B, D)
        wkv = self.head_norm(wkv)
        out = self.o_proj(r * wkv)
        return out, new_state


class SoftmaxStateAssociativeMixer(nn.Module):
    """
    Multi-Head Softmax-Key/Query Gated Associative State RNN.

    Bridges Transformer scaled dot-product attention and O(1) recurrent memory:
      q_tilde_t = softmax(q_t / tau_q)   in Delta^{d_k}
      k_tilde_t = softmax(k_t / tau_k)   in Delta^{d_k}
      gamma_t   = sigmoid(W_g x_t + b_g) in (0, 1)^H

    Recurrent state (O(1) per token, fixed matrix S_t in R^{H x d_k x d_v}, z_t in R^{H x d_k}):
      S_t = gamma_t * S_{t-1} + k_tilde_t (x) v_t
      z_t = gamma_t * z_{t-1} + k_tilde_t
      y_t = (q_tilde_t^T S_t) / (q_tilde_t^T z_t + eps)

    Because q_tilde >= 0, k_tilde >= 0, gamma in (0, 1), the implicit attention weights
      alpha_{t,i} proportional to (prod_{tau=i+1}^t gamma_tau) * (q_tilde_t^T k_tilde_i)
    form a strictly non-negative, normalized convex distribution over ALL past tokens,
    providing genuine content-based query-key retrieval with constant O(1) inference cost!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        dropout: float = 0.1,
        use_softmax_norm: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_softmax_norm = use_softmax_norm
        self.eps = 1e-4

        self.shift = TokenShift(d_model, init_mu=0.5)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)  # Output SiLU gate
        self.decay_proj = nn.Linear(d_model, n_heads, bias=True)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Multi-scale decay biases: head 0 forgets rapidly (local syntax), last head retains long-range context
        with torch.no_grad():
            self.decay_proj.bias.copy_(torch.linspace(0.0, 3.8, n_heads))
            nn.init.normal_(self.decay_proj.weight, std=0.02)

        # Learnable per-head inverse temperature for sharp softmax slot addressing
        self.log_inv_temp_q = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        self.log_inv_temp_k = nn.Parameter(torch.zeros(1, n_heads, 1, 1))

        self.head_norm = nn.GroupNorm(n_heads, d_model)
        self.dropout = nn.Dropout(dropout)

    def _feature_maps(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # q, k: (B, H, T, Dh) or (B, H, Dh)
        if self.use_softmax_norm:
            inv_tq = self.log_inv_temp_q.exp().clamp(0.25, 8.0)
            inv_tk = self.log_inv_temp_k.exp().clamp(0.25, 8.0)
            if q.dim() == 3:
                inv_tq = inv_tq.squeeze(2)
                inv_tk = inv_tk.squeeze(2)
            # Note: softmax is applied directly over the slot dimension of q and k
            # (not a dot product of Dh terms), so unit temperature preserves sharp slot addressing.
            return F.softmax(q * inv_tq, dim=-1), F.softmax(k * inv_tk, dim=-1)
        else:
            # Ablation: ELU+1 linear attention without softmax feature competition / denominator norm
            return F.elu(q) + 1.0, F.elu(k) + 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        xs = self.shift(x)
        q = self.q_proj(xs).view(B, T, H, Dh).transpose(1, 2)       # (B, H, T, Dh)
        k = self.k_proj(xs).view(B, T, H, Dh).transpose(1, 2)       # (B, H, T, Dh)
        v = self.v_proj(xs).view(B, T, H, Dh).transpose(1, 2)       # (B, H, T, Dh)
        g = F.silu(self.g_proj(x))                                  # (B, T, D)

        q_tilde, k_tilde = self._feature_maps(q, k)

        # log(gamma_t) = log(sigmoid(decay_proj(xs))) <= 0
        log_gamma = F.logsigmoid(self.decay_proj(xs)).transpose(1, 2)  # (B, H, T)
        G = torch.cumsum(log_gamma, dim=-1)                            # (B, H, T)
        # diff[b, h, t, i] = G[t] - G[i] <= 0 for i <= t
        log_decay = G.unsqueeze(3) - G.unsqueeze(2)
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        decay = torch.exp(log_decay.masked_fill(causal_mask, float("-inf")))

        # Pairwise non-negative similarity * causal decay
        scores = torch.matmul(q_tilde, k_tilde.transpose(-1, -2)) * decay  # (B, H, T, T)
        num = torch.matmul(scores, v)                                      # (B, H, T, Dh)

        if self.use_softmax_norm:
            den = scores.sum(dim=-1, keepdim=True) + self.eps              # (B, H, T, 1)
            y = num / den
        else:
            y = num / math.sqrt(self.head_dim)

        y = y.transpose(1, 2).contiguous().view(B * T, D)
        y = self.head_norm(y).view(B, T, D)
        return self.dropout(self.o_proj(g * y))

    def step(
        self, x_t: torch.Tensor, state: dict[str, torch.Tensor] | None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Exact O(1) recurrent step!
        x_t: (B, D)
        """
        B, D = x_t.shape
        H, Dh = self.n_heads, self.head_dim

        prev_x = None if state is None else state["prev_x"]
        xs, _ = self.shift.step(x_t, prev_x)

        q = self.q_proj(xs).view(B, H, Dh)
        k = self.k_proj(xs).view(B, H, Dh)
        v = self.v_proj(xs).view(B, H, Dh)
        g = F.silu(self.g_proj(x_t))
        gamma = torch.sigmoid(self.decay_proj(xs))  # (B, H)

        q_tilde, k_tilde = self._feature_maps(q, k)

        if state is None:
            S_prev = torch.zeros(B, H, Dh, Dh, device=x_t.device, dtype=x_t.dtype)
            z_prev = torch.zeros(B, H, Dh, device=x_t.device, dtype=x_t.dtype)
        else:
            S_prev, z_prev = state["S"], state["z"]

        S_new = gamma.view(B, H, 1, 1) * S_prev + torch.einsum("bhk,bhv->bhkv", k_tilde, v)
        z_new = gamma.view(B, H, 1) * z_prev + k_tilde

        num = torch.einsum("bhk,bhkv->bhv", q_tilde, S_new)
        if self.use_softmax_norm:
            den = (q_tilde * z_new).sum(dim=-1, keepdim=True) + self.eps
            y = num / den
        else:
            y = num / math.sqrt(self.head_dim)

        y = y.view(B, D)
        y = self.head_norm(y)
        out = self.o_proj(g * y)
        return out, {"prev_x": x_t, "S": S_new, "z": z_new}


def apply_rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """
    Apply Rotary Positional Embeddings (RoPE) to q or k.
    x: (B, H, T, Dh) where Dh is even; positions: (T,) LongTensor.
    """
    Dh = x.size(-1)
    half = Dh // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    angles = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)  # (T, half)
    cos = torch.cos(angles).to(x.dtype).view(1, 1, -1, half)
    sin = torch.sin(angles).to(x.dtype).view(1, 1, -1, half)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalSelfAttentionMixer(nn.Module):
    """Standard Transformer Multi-Head Causal Softmax Attention (optional RoPE + KV cache step)."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1, use_rope: bool = False):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        qkv = self.qkv_proj(x).view(B, T, 3, H, Dh)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)

        if self.use_rope:
            pos = torch.arange(T, device=x.device)
            q = apply_rope(q, pos)
            k = apply_rope(k, pos)

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(Dh)
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn = self.attn_dropout(F.softmax(scores, dim=-1))
        y = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        return self.resid_dropout(self.o_proj(y))

    def step(
        self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor] | None, pos: int = 0
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """O(T) step with KV cache (grows linearly with sequence length!)."""
        B, D = x_t.shape
        H, Dh = self.n_heads, self.head_dim
        qkv = self.qkv_proj(x_t).view(B, 3, H, Dh)
        q = qkv[:, 0].unsqueeze(2)  # (B, H, 1, Dh)
        k = qkv[:, 1].unsqueeze(2)  # (B, H, 1, Dh)
        v = qkv[:, 2].unsqueeze(2)  # (B, H, 1, Dh)

        if self.use_rope:
            p = torch.tensor([pos], device=x_t.device)
            q = apply_rope(q, p)
            k = apply_rope(k, p)

        if state is not None:
            k = torch.cat([state[0], k], dim=2)
            v = torch.cat([state[1], v], dim=2)

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(Dh)  # (B, H, 1, T)
        attn = F.softmax(scores, dim=-1)
        y = torch.matmul(attn, v).squeeze(2).contiguous().view(B, D)
        return self.o_proj(y), (k, v)


# ---------------------------------------------------------------------------
# Transformer-Style Residual Block & Unified Language Model
# ---------------------------------------------------------------------------

class ResidualLMBlock(nn.Module):
    """
    Pre-LN Residual Block:
      x = x + SequenceMixer(LN(x))
      x = x + FFN(LN(x))
    Supports clean ablations of residual stream, LayerNorm, and FFN.
    """

    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.use_residual = cfg.use_residual
        self.use_ffn = cfg.use_ffn

        self.ln1 = nn.LayerNorm(cfg.d_model) if cfg.use_layernorm else nn.Identity()
        self.ln2 = nn.LayerNorm(cfg.d_model) if cfg.use_layernorm else nn.Identity()

        if cfg.mixer_type == "gru":
            self.mixer = GRUSequenceMixer(cfg.d_model, dropout=cfg.dropout)
        elif cfg.mixer_type == "wkv_softmax":
            self.mixer = OnlineSoftmaxWKVMixer(
                cfg.d_model,
                n_heads=cfg.wkv_heads,
                dropout=cfg.dropout,
                use_softmax_norm=cfg.use_softmax_norm,
            )
        elif cfg.mixer_type == "softmax_state":
            self.mixer = SoftmaxStateAssociativeMixer(
                cfg.d_model,
                n_heads=cfg.n_heads,
                dropout=cfg.dropout,
                use_softmax_norm=cfg.use_softmax_norm,
            )
        elif cfg.mixer_type == "attention":
            self.mixer = CausalSelfAttentionMixer(
                cfg.d_model,
                n_heads=cfg.n_heads,
                dropout=cfg.dropout,
                use_rope=(cfg.pos_encoding == "rope"),
            )
        else:
            raise ValueError(f"Unknown mixer_type: {cfg.mixer_type}")

        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, dropout=cfg.dropout) if cfg.use_ffn else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mixer(self.ln1(x))
        x = (x + h) if self.use_residual else h
        if self.ffn is not None:
            f = self.ffn(self.ln2(x))
            x = (x + f) if self.use_residual else f
        return x

    def step(self, x_t: torch.Tensor, state: Any, pos: int = 0) -> tuple[torch.Tensor, Any]:
        if isinstance(self.mixer, CausalSelfAttentionMixer):
            h, new_state = self.mixer.step(self.ln1(x_t), state, pos=pos)
        else:
            h, new_state = self.mixer.step(self.ln1(x_t), state)
        x_t = (x_t + h) if self.use_residual else h
        if self.ffn is not None:
            f = self.ffn(self.ln2(x_t))
            x_t = (x_t + f) if self.use_residual else f
        return x_t, new_state


class TransformerStyleLM(nn.Module):
    """
    Unified LM supporting:
      - Res-GRU-LM (mixer='gru')
      - Online-Softmax WKV RNN (mixer='wkv_softmax')
      - Softmax-State Associative RNN (mixer='softmax_state')
      - Causal Transformer (mixer='attention')
    All share the exact same embedding, positional encoding, Pre-LN residual stream,
    channel-mixing FFN, and tied output softmax head.
    """

    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.pos_encoding == "sinusoidal":
            self.pos_enc: nn.Module | None = SinusoidalPositionalEncoding(cfg.d_model, max_len=max(2048, cfg.max_seq_len))
        elif cfg.pos_encoding == "learned":
            self.pos_enc = LearnedPositionalEncoding(cfg.d_model, max_len=cfg.max_seq_len)
        elif cfg.pos_encoding in ("none", "rope"):
            self.pos_enc = None
        else:
            raise ValueError(f"Unknown pos_encoding: {cfg.pos_encoding}")

        self.emb_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([ResidualLMBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model) if cfg.use_layernorm else nn.Identity()
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self._init_weights()
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    def _init_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                # Residual projection scaling (GPT-2 style) for stable deep residual streams
                std = 0.02
                if name.endswith("o_proj") or name.endswith("fc2"):
                    std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None and not name.endswith(("w_proj", "decay_proj")):
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _embed(self, idx: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
        x = self.tok_emb(idx)
        if self.pos_enc is not None:
            T = idx.size(1) if idx.dim() == 2 else 1
            pos = torch.arange(pos_offset, pos_offset + T, device=idx.device)
            pe = self.pos_enc(pos)
            if idx.dim() == 1:
                pe = pe.squeeze(0)
            else:
                pe = pe.unsqueeze(0)
            x = x + pe
        return self.emb_drop(x)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self._embed(idx, pos_offset=0)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def step(
        self, token_t: torch.Tensor, pos: int, states: list[Any] | None
    ) -> tuple[torch.Tensor, list[Any]]:
        """
        Single-token step for autoregressive generation.
        token_t: (B,) LongTensor
        Returns: logits (B, vocab_size), new_states
        """
        if states is None:
            states = [None] * len(self.blocks)
        x = self._embed(token_t, pos_offset=pos)
        new_states = []
        for block, st in zip(self.blocks, states):
            x, new_st = block.step(x, st, pos=pos)
            new_states.append(new_st)
        logits = self.lm_head(self.ln_f(x))
        return logits, new_states

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int | None = 40,
        top_p: float | None = 0.95,
    ) -> torch.Tensor:
        """Autoregressive generation via softmax sampling using recurrent step()."""
        self.eval()
        assert prompt_ids.dim() == 2 and prompt_ids.size(1) >= 1
        B, T_prompt = prompt_ids.shape
        states = None
        logits = None
        # Prefill prompt step-by-step to populate recurrent state
        for t in range(T_prompt):
            logits, states = self.step(prompt_ids[:, t], pos=t, states=states)

        generated = [prompt_ids]
        pos = T_prompt
        for _ in range(max_new_tokens):
            next_tok = sample_from_logits(logits, temperature=temperature, top_k=top_k, top_p=top_p)
            generated.append(next_tok.unsqueeze(1))
            logits, states = self.step(next_tok, pos=pos, states=states)
            pos += 1
        return torch.cat(generated, dim=1)


# ---------------------------------------------------------------------------
# Classic Vanilla RNN / GRU Baseline (No Residual, No LN, No PE, No FFN)
# ---------------------------------------------------------------------------

class VanillaRNNLM(nn.Module):
    """
    Classic stacked Elman RNN or GRU language model:
      Token Embedding -> Stacked RNN/GRU -> Linear -> Softmax output layer.
    No residual stream, no LayerNorm, no positional encoding, no FFN.
    """

    def __init__(
        self,
        vocab_size: int = 65,
        d_emb: int = 128,
        d_hidden: int = 160,
        n_layers: int = 4,
        cell_type: Literal["rnn", "gru"] = "rnn",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.cell_type = cell_type
        self.tok_emb = nn.Embedding(vocab_size, d_emb)
        self.emb_drop = nn.Dropout(dropout)
        rnn_cls = nn.RNN if cell_type == "rnn" else nn.GRU
        self.rnn = rnn_cls(
            input_size=d_emb,
            hidden_size=d_hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.out_drop = nn.Dropout(dropout)
        self.lm_head = nn.Linear(d_hidden, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.emb_drop(self.tok_emb(idx))
        y, _ = self.rnn(x)
        logits = self.lm_head(self.out_drop(y))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def step(
        self, token_t: torch.Tensor, pos: int, state: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.tok_emb(token_t).unsqueeze(1)
        y, new_state = self.rnn(x, state)
        logits = self.lm_head(y.squeeze(1))
        return logits, new_state

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int | None = 40,
        top_p: float | None = 0.95,
    ) -> torch.Tensor:
        self.eval()
        state = None
        logits = None
        for t in range(prompt_ids.size(1)):
            logits, state = self.step(prompt_ids[:, t], pos=t, state=state)
        generated = [prompt_ids]
        for step_i in range(max_new_tokens):
            next_tok = sample_from_logits(logits, temperature=temperature, top_k=top_k, top_p=top_p)
            generated.append(next_tok.unsqueeze(1))
            logits, state = self.step(next_tok, pos=prompt_ids.size(1) + step_i, state=state)
        return torch.cat(generated, dim=1)


# ---------------------------------------------------------------------------
# Softmax Output Sampling & Helpers
# ---------------------------------------------------------------------------

def sample_from_logits(
    logits: torch.Tensor,
    temperature: float = 0.8,
    top_k: int | None = 40,
    top_p: float | None = 0.95,
) -> torch.Tensor:
    """Apply temperature scaling, top-k/top-p filtering, and softmax sampling."""
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1)

    scaled = logits / temperature
    if top_k is not None and 0 < top_k < scaled.size(-1):
        v, _ = torch.topk(scaled, top_k, dim=-1)
        scaled = scaled.masked_fill(scaled < v[:, [-1]], float("-inf"))

    probs = F.softmax(scaled, dim=-1)

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_mask = (cumulative_probs - sorted_probs) > top_p
        sorted_probs = sorted_probs.masked_fill(sorted_mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        sampled_sorted = torch.multinomial(sorted_probs, num_samples=1).squeeze(-1)
        return sorted_indices.gather(-1, sampled_sorted.unsqueeze(-1)).squeeze(-1)

    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model_suite(vocab_size: int = 65, max_seq_len: int = 128) -> dict[str, tuple[str, dict[str, Any], nn.Module]]:
    """
    Build all 6 parameter-matched (~315K params) core architectures.
    Returns dict[name -> (arch_kind, init_kwargs, model)].
    """
    specs: dict[str, tuple[str, dict[str, Any]]] = {
        "vanilla_rnn": (
            "vanilla",
            dict(vocab_size=vocab_size, d_emb=96, d_hidden=198, n_layers=4, cell_type="rnn", dropout=0.1),
        ),
        "vanilla_gru": (
            "vanilla",
            dict(vocab_size=vocab_size, d_emb=96, d_hidden=112, n_layers=4, cell_type="gru", dropout=0.1),
        ),
        "res_gru": (
            "transformer_style",
            dict(
                vocab_size=vocab_size,
                d_model=96,
                n_layers=4,
                n_heads=4,
                d_ff=112,
                max_seq_len=max_seq_len,
                mixer_type="gru",
                pos_encoding="sinusoidal",
            ),
        ),
        "wkv_softmax_rnn": (
            "transformer_style",
            dict(
                vocab_size=vocab_size,
                d_model=96,
                n_layers=4,
                n_heads=4,
                wkv_heads=16,
                d_ff=232,
                max_seq_len=max_seq_len,
                mixer_type="wkv_softmax",
                pos_encoding="sinusoidal",
            ),
        ),
        "softmax_state_rnn": (
            "transformer_style",
            dict(
                vocab_size=vocab_size,
                d_model=96,
                n_layers=4,
                n_heads=4,
                d_ff=160,
                max_seq_len=max_seq_len,
                mixer_type="softmax_state",
                pos_encoding="sinusoidal",
            ),
        ),
        "transformer": (
            "transformer_style",
            dict(
                vocab_size=vocab_size,
                d_model=96,
                n_layers=4,
                n_heads=4,
                d_ff=208,
                max_seq_len=max_seq_len,
                mixer_type="attention",
                pos_encoding="sinusoidal",
            ),
        ),
        "transformer_rope": (
            "transformer_style",
            dict(
                vocab_size=vocab_size,
                d_model=96,
                n_layers=4,
                n_heads=4,
                d_ff=208,
                max_seq_len=max_seq_len,
                mixer_type="attention",
                pos_encoding="rope",
            ),
        ),
    }
    return {name: (arch, kwargs, instantiate_model(arch, kwargs)) for name, (arch, kwargs) in specs.items()}


def build_ablation_suite(vocab_size: int = 65, max_seq_len: int = 128) -> dict[str, tuple[str, dict[str, Any], nn.Module]]:
    """
    Build targeted ablations isolating Residual Stream, LayerNorm, Positional Encoding,
    and Internal Softmax Normalization on our Transformer-style RNNs.
    """
    base_ss = dict(
        vocab_size=vocab_size,
        d_model=96,
        n_layers=4,
        n_heads=4,
        d_ff=160,
        max_seq_len=max_seq_len,
        mixer_type="softmax_state",
        pos_encoding="sinusoidal",
    )
    base_gru = dict(
        vocab_size=vocab_size,
        d_model=96,
        n_layers=4,
        n_heads=4,
        d_ff=112,
        max_seq_len=max_seq_len,
        mixer_type="gru",
        pos_encoding="sinusoidal",
    )
    specs: dict[str, tuple[str, dict[str, Any]]] = {
        "abl_no_residual": ("transformer_style", {**base_ss, "use_residual": False}),
        "abl_no_layernorm": ("transformer_style", {**base_ss, "use_layernorm": False}),
        "abl_no_pe": ("transformer_style", {**base_ss, "pos_encoding": "none"}),
        "abl_learned_pe": ("transformer_style", {**base_ss, "pos_encoding": "learned"}),
        "abl_no_softmax_norm": ("transformer_style", {**base_ss, "use_softmax_norm": False}),
        "abl_res_gru_no_pe": ("transformer_style", {**base_gru, "pos_encoding": "none"}),
    }
    return {name: (arch, kwargs, instantiate_model(arch, kwargs)) for name, (arch, kwargs) in specs.items()}


def instantiate_model(arch: str, kwargs: dict[str, Any]) -> nn.Module:
    if arch == "vanilla":
        return VanillaRNNLM(**kwargs)
    if arch == "transformer_style":
        return TransformerStyleLM(LMConfig(**kwargs))
    raise ValueError(f"Unknown arch: {arch}")
