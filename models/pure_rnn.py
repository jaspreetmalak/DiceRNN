"""
Pure From-Scratch Dense KDA-DeltaNet RNN Architecture (Zero Transformer Attention, Zero KV Cache).

100% self-contained module with zero legacy dependencies:
  - Custom AMD RDNA 4 (gfx1200) Wave32 HIP C++ GPU kernels (`kda_deltanet_hip`,
    `fused_conv4_silu_hip`, `FusedRMSNormHIP`) for fast GPU training
  - Portable CPU fallback + exact O(1) recurrent `step()` for edge/mobile inference
  - Pure dense weights (quantizable to INT8/INT4) + flat O(1) recurrent state forever
  - Bit-exact cross-document state & conv isolation across `<|endoftext|>`
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
# Ensure repository root is importable when executed directly
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)


import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from hip_kernels import FusedRMSNormHIP, fused_conv4_silu_hip, has_native_gpu_kernels, kda_deltanet_hip


@dataclass
class PureRNNConfig:
    vocab_size: int = 4096
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8          # head_dim = 64 -> exact RDNA 4 2-Wave32 HIP kernel
    d_ff: int = 1344          # SwiGLU hidden width (~30.3M total dense params)
    conv_kernel: int = 4
    eos_id: int = 0
    dropout: float = 0.0
    tie_weights: bool = True


# ---------------------------------------------------------------------------
# Self-Contained Building Blocks: SwiGLU, Doc-Isolated Conv1d, Softmax Sampler
# ---------------------------------------------------------------------------

class SwiGLUFFN(nn.Module):
    """SwiGLU gated feed-forward network: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.dropout(self.w_down(F.silu(gate) * up))


class DocIsolatedCausalConv1d(nn.Module):
    """
    Causal depthwise Conv1d(k=4) with exact document-boundary isolation:
      - On GPU (k=4): fused with SiLU via `fused_conv4_silu_hip`
      - On CPU / fallback: exact tap accumulation masking cross-document taps
      - In `step()`: zeros `conv_state` cleanly on `reset_mask`
    """

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.empty(dim, kernel_size))
        self.bias = nn.Parameter(torch.zeros(dim))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = x.shape
        k = self.kernel_size
        if doc_ids is None:
            xt = F.pad(x.transpose(1, 2), (k - 1, 0))
            return F.conv1d(xt, self.weight.unsqueeze(1), self.bias, groups=D).transpose(1, 2)

        x_pad = F.pad(x, (0, 0, k - 1, 0))
        d_pad = F.pad(doc_ids, (k - 1, 0), value=-1)
        out = self.bias.view(1, 1, D).expand(B, T, D).clone()
        for offset in range(k):
            same_doc = (d_pad[:, offset : offset + T] == doc_ids).unsqueeze(-1).to(x.dtype)
            out = out + x_pad[:, offset : offset + T, :] * same_doc * self.weight[:, offset].view(1, 1, D)
        return out

    def step(
        self,
        x_t: torch.Tensor,
        conv_state: torch.Tensor | None,
        reset_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, D = x_t.shape
        k = self.kernel_size
        if conv_state is None:
            conv_state = torch.zeros(B, D, k - 1, device=x_t.device, dtype=x_t.dtype)
        elif reset_mask is not None and reset_mask.any():
            conv_state = conv_state * (~reset_mask).to(x_t.dtype).view(B, 1, 1)

        window = torch.cat([conv_state, x_t.unsqueeze(-1)], dim=-1)
        out = (window * self.weight.unsqueeze(0)).sum(dim=-1) + self.bias.unsqueeze(0)
        return out, window[:, :, 1:]


def sample_logits(
    logits: torch.Tensor,
    recent_tokens: torch.Tensor | None = None,
    temperature: float = 0.75,
    min_p: float = 0.10,
    top_p: float = 0.90,
    repetition_penalty: float = 1.10,
    presence_penalty: float = 0.15,
    adaptive_temp: bool = True,
    greedy_conf: float = 0.65,
    greedy_ratio: float = 2.0,
    greedy_entropy: float = 0.90,
    greedy_token_ids: set[int] | None = None,
) -> torch.Tensor:
    """Fact-safe adaptive sampling: entropy-aware temperature + obvious-answer greedy lock + min-p + top-p.

    Caller should pass ONLY newly generated tokens (not prompt/history tokens!) in `recent_tokens`
    so repetition_penalty never punishes recalling facts, names, or numbers from earlier turns.
    """
    scores = logits.float().clone()
    if recent_tokens is not None and recent_tokens.numel() > 0 and (repetition_penalty != 1.0 or presence_penalty != 0.0):
        for b in range(scores.size(0)):
            uniq = torch.unique(recent_tokens[b])
            if repetition_penalty != 1.0:
                vals = scores[b, uniq]
                scores[b, uniq] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
            if presence_penalty != 0.0:
                scores[b, uniq] = scores[b, uniq] - presence_penalty

    greedy_pick = torch.argmax(scores, dim=-1)
    if temperature <= 0.0:
        return greedy_pick

    if adaptive_temp:
        p_raw = F.softmax(scores, dim=-1)
        top2 = torch.topk(p_raw, k=min(2, p_raw.size(-1)), dim=-1)
        p1 = top2.values[:, 0]
        p2 = top2.values[:, 1] if top2.values.size(-1) > 1 else torch.zeros_like(p1)
        ent = -(p_raw * p_raw.clamp_min(1e-12).log()).sum(dim=-1)

        # Lock to exact argmax on obvious/factual/low-entropy tokens or when top-1 is a digit/number
        lock = (p1 >= greedy_conf) | (p1 >= greedy_ratio * p2) | (ent <= greedy_entropy)
        if greedy_token_ids:
            for b in range(scores.size(0)):
                if int(greedy_pick[b].item()) in greedy_token_ids:
                    lock[b] = True
        if lock.all():
            return greedy_pick

        # Smooth entropy-scaled temperature (EDT): low temp on semi-certain tokens, full temp on open phrasing
        t_scale = ((ent - 0.50) / 2.00).clamp(0.25, 1.0)
        t_eff = (temperature * t_scale).clamp_min(1e-4).unsqueeze(-1)
        probs = F.softmax(scores / t_eff, dim=-1)
    else:
        lock = None
        probs = F.softmax(scores / temperature, dim=-1)

    if min_p > 0.0:
        p_max = probs.max(dim=-1, keepdim=True).values
        probs = probs.masked_fill(probs < (min_p * p_max), 0.0)

    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum = torch.cumsum(sorted_probs, dim=-1)
        sorted_probs = sorted_probs.masked_fill((cum - sorted_probs) > top_p, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        pick = torch.multinomial(sorted_probs, num_samples=1).squeeze(-1)
        out = sorted_idx.gather(-1, pick.unsqueeze(-1)).squeeze(-1)
    else:
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        out = torch.multinomial(probs, num_samples=1).squeeze(-1)

    if lock is not None:
        out = torch.where(lock, greedy_pick, out)
    return out


# ---------------------------------------------------------------------------
# Pure Vector-Decay Delta-Rule Recurrent Cell & Model
# ---------------------------------------------------------------------------

class PureKDACell(nn.Module):
    """
    Pure Vector-Decay Delta-Rule Recurrent Cell accelerated by our custom RDNA 4 HIP C++ kernel:
        S_t = (I - beta_t k_t k_t^T) Diag(gamma_t) S_{t-1} + beta_t k_t v_t^T
        y_t = q_t^T S_t
    """

    def __init__(self, d_model: int, n_heads: int = 8, conv_kernel: int = 4, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)

        self.conv_q = DocIsolatedCausalConv1d(d_model, kernel_size=conv_kernel)
        self.conv_k = DocIsolatedCausalConv1d(d_model, kernel_size=conv_kernel)
        self.conv_v = DocIsolatedCausalConv1d(d_model, kernel_size=conv_kernel)

        # Low-rank bottleneck per-channel vector decay gamma_t in (0, 1)^{H x Dh}
        rank = max(32, d_model // 4)
        self.gamma_down = nn.Linear(d_model, rank, bias=False)
        self.gamma_up = nn.Linear(rank, d_model, bias=True)
        with torch.no_grad():
            head_scales = torch.linspace(0.8, 4.5, n_heads).unsqueeze(1)
            chan_jitter = torch.linspace(-0.25, 0.25, self.head_dim).unsqueeze(0)
            self.gamma_up.bias.copy_((head_scales + chan_jitter).reshape(-1))
            nn.init.normal_(self.gamma_up.weight, std=0.02)

        # Householder erasure/write rate beta_t in (0, 2)^H
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        with torch.no_grad():
            self.beta_proj.bias.copy_(torch.linspace(-0.5, 0.5, n_heads))
            nn.init.normal_(self.beta_proj.weight, std=0.02)

        self.head_norm = FusedRMSNormHIP(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).sum(dim=-1, keepdim=True) + eps)

    def _compute_gamma(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.gamma_up(F.silu(self.gamma_down(x)))
        return torch.sigmoid(raw).view(*x.shape[:-1], self.n_heads, self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        if x.is_cuda and has_native_gpu_kernels() and self.conv_q.kernel_size == 4:
            q_act = fused_conv4_silu_hip(self.q_proj(x), self.conv_q.weight, self.conv_q.bias, doc_ids)
            k_act = fused_conv4_silu_hip(self.k_proj(x), self.conv_k.weight, self.conv_k.bias, doc_ids)
            v_act = fused_conv4_silu_hip(self.v_proj(x), self.conv_v.weight, self.conv_v.bias, doc_ids)
        else:
            q_act = F.silu(self.conv_q(self.q_proj(x), doc_ids))
            k_act = F.silu(self.conv_k(self.k_proj(x), doc_ids))
            v_act = F.silu(self.conv_v(self.v_proj(x), doc_ids))

        q = self._l2_norm(q_act.view(B, T, H, Dh).transpose(1, 2))
        k = self._l2_norm(k_act.view(B, T, H, Dh).transpose(1, 2))
        v = v_act.view(B, T, H, Dh).transpose(1, 2)
        g = F.silu(self.g_proj(x))

        gamma = self._compute_gamma(x).transpose(1, 2)                     # (B, H, T, Dh)
        beta = (2.0 * torch.sigmoid(self.beta_proj(x))).transpose(1, 2)    # (B, H, T)

        if x.is_cuda and has_native_gpu_kernels():
            y = kda_deltanet_hip(q, k, v, gamma, beta, reset_mask)
        else:
            S = torch.zeros(B, H, Dh, Dh, device=x.device, dtype=torch.float32)
            ys = []
            for t in range(T):
                if reset_mask is not None:
                    S = S * (~reset_mask[:, t]).to(torch.float32).view(B, 1, 1, 1)
                S_dec = gamma[:, :, t].float().unsqueeze(-1) * S
                pred = torch.einsum("bhk,bhkv->bhv", k[:, :, t].float(), S_dec)
                delta = beta[:, :, t].float().unsqueeze(-1) * (v[:, :, t].float() - pred)
                S = S_dec + torch.einsum("bhk,bhv->bhkv", k[:, :, t].float(), delta)
                ys.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t].float(), S).to(x.dtype))
            y = torch.stack(ys, dim=2)

        y = self.head_norm(y).transpose(1, 2).contiguous().view(B, T, D)
        return self.dropout(self.o_proj(g * y))

    def step(
        self,
        x_t: torch.Tensor,
        state: dict[str, torch.Tensor] | None,
        reset_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Exact O(1) per-token recurrent inference (zero KV cache)."""
        B, D = x_t.shape
        H, Dh = self.n_heads, self.head_dim

        cq = None if state is None else state["conv_q"]
        ck = None if state is None else state["conv_k"]
        cv = None if state is None else state["conv_v"]

        q_c, cq_new = self.conv_q.step(self.q_proj(x_t), cq, reset_mask=reset_mask)
        k_c, ck_new = self.conv_k.step(self.k_proj(x_t), ck, reset_mask=reset_mask)
        v_c, cv_new = self.conv_v.step(self.v_proj(x_t), cv, reset_mask=reset_mask)

        q = self._l2_norm(F.silu(q_c).view(B, H, Dh)).float()
        k = self._l2_norm(F.silu(k_c).view(B, H, Dh)).float()
        v = F.silu(v_c).view(B, H, Dh).float()
        g = F.silu(self.g_proj(x_t))

        gamma = self._compute_gamma(x_t).float()
        beta = (2.0 * torch.sigmoid(self.beta_proj(x_t))).float()

        if state is None:
            S_prev = torch.zeros(B, H, Dh, Dh, device=x_t.device, dtype=torch.float32)
        else:
            S_prev = state["S"]
            if reset_mask is not None and reset_mask.any():
                S_prev = S_prev * (~reset_mask).to(torch.float32).view(B, 1, 1, 1)

        S_dec = gamma.unsqueeze(-1) * S_prev
        pred = torch.einsum("bhk,bhkv->bhv", k, S_dec)
        delta = beta.unsqueeze(-1) * (v - pred)
        S_new = S_dec + torch.einsum("bhk,bhv->bhkv", k, delta)

        y = torch.einsum("bhk,bhkv->bhv", q, S_new).to(x_t.dtype)
        y = self.head_norm(y).reshape(B, D)
        return self.o_proj(g * y), {"conv_q": cq_new, "conv_k": ck_new, "conv_v": cv_new, "S": S_new}


class PureKDABlock(nn.Module):
    """Pre-Norm Residual Stream Block: PureKDACell + SwiGLU FFN."""

    def __init__(self, cfg: PureRNNConfig):
        super().__init__()
        self.norm1 = FusedRMSNormHIP(cfg.d_model)
        self.cell = PureKDACell(cfg.d_model, n_heads=cfg.n_heads, conv_kernel=cfg.conv_kernel, dropout=cfg.dropout)
        self.norm2 = FusedRMSNormHIP(cfg.d_model)
        self.ffn = SwiGLUFFN(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)

    def forward(self, x: torch.Tensor, doc_ids: torch.Tensor | None = None, reset_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.cell(self.norm1(x), doc_ids=doc_ids, reset_mask=reset_mask)
        x = x + self.ffn(self.norm2(x))
        return x

    def step(self, x_t: torch.Tensor, state: Any, reset_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, Any]:
        h, new_st = self.cell.step(self.norm1(x_t), state, reset_mask=reset_mask)
        x_t = x_t + h
        x_t = x_t + self.ffn(self.norm2(x_t))
        return x_t, new_st


class PureKDARNN(nn.Module):
    """
    100% Pure From-Scratch Dense Recurrent Language Model.
      - Zero attention layers, zero KV cache, zero MoE bloat
      - Custom AMD RDNA 4 (gfx1200) Wave32 HIP C++ GPU kernels
      - Constant O(1) mobile-ready state memory forever
    """

    def __init__(self, cfg: PureRNNConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([PureKDABlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = FusedRMSNormHIP(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self._init_weights()
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    def _init_weights(self):
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                std = 0.02 / math.sqrt(2 * self.cfg.n_layers) if name.endswith(("o_proj", "w_down")) else 0.02
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None and not name.endswith(("gamma_up", "beta_proj")):
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _doc_signals(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        reset_mask = F.pad(idx[:, :-1] == self.cfg.eos_id, (1, 0), value=False)
        doc_ids = torch.cumsum(reset_mask.long(), dim=1)
        return doc_ids, reset_mask

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, isolate_docs: bool = True):
        doc_ids, reset_mask = self._doc_signals(idx) if isolate_docs else (None, None)
        x = self.tok_emb(idx)
        for block in self.blocks:
            x = block(x, doc_ids=doc_ids, reset_mask=reset_mask)
        logits = self.lm_head(self.norm_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def step(self, token_t: torch.Tensor, states: dict[str, Any] | None, isolate_docs: bool = True):
        B = token_t.size(0)
        if states is None:
            layer_states: list[Any] = [None] * len(self.blocks)
            prev_eos = torch.zeros(B, device=token_t.device, dtype=torch.bool)
        else:
            layer_states = states["layers"]
            prev_eos = states["prev_eos"]

        reset_mask = prev_eos if isolate_docs else None
        x = self.tok_emb(token_t)
        new_layers = []
        for block, st in zip(self.blocks, layer_states):
            x, new_st = block.step(x, st, reset_mask=reset_mask)
            new_layers.append(new_st)

        logits = self.lm_head(self.norm_f(x))
        return logits, {"layers": new_layers, "prev_eos": (token_t == self.cfg.eos_id)}

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 220,
        temperature: float = 0.75,
        min_p: float = 0.05,
        top_p: float = 0.92,
        repetition_penalty: float = 1.10,
        presence_penalty: float = 0.15,
        stop_on_eos: bool = True,
    ) -> torch.Tensor:
        self.eval()
        states = None
        logits = None
        for t in range(prompt_ids.size(1)):
            logits, states = self.step(prompt_ids[:, t], states=states, isolate_docs=True)

        history = prompt_ids.clone()
        for _ in range(max_new_tokens):
            nxt = sample_logits(
                logits,
                recent_tokens=history[:, -64:],
                temperature=temperature,
                min_p=min_p,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
            )
            history = torch.cat([history, nxt.unsqueeze(1)], dim=1)
            if stop_on_eos and history.size(0) == 1 and int(nxt.item()) == self.cfg.eos_id:
                break
            logits, states = self.step(nxt, states=states, isolate_docs=True)
        return history

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def state_memory_kb(self) -> float:
        per_layer = self.cfg.n_heads * (self.cfg.d_model // self.cfg.n_heads) ** 2 + 3 * self.cfg.d_model * (self.cfg.conv_kernel - 1)
        return round(self.cfg.n_layers * per_layer * 4.0 / 1024.0, 2)
