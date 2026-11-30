"""
DeepSeek-V3-Style Fine-Grained Sparse MoE FFN with Shared Expert & Aux-Loss-Free Load Balancing.

Architecture per block:
    y = SharedSwiGLU(x) + sum_{k in TopK(sigmoid(W_r x) + bias)} w_k * RoutedSwiGLU_k(x)

Key properties:
  1. Iso-FLOP 2.5x-4x Knowledge Capacity: e.g., 1 shared (d_ff=512) + 8 routed (d_ff=400, top-2)
     has IDENTICAL active FLOPs/token to dense d_ff=1312 while holding 2.83x more FFN parameters!
  2. Aux-Loss-Free Load Balancing (DeepSeek-V3): non-gradient `router_bias` nudged after each step
     by `gamma * sign(1/E - load_e)` -> balanced expert usage with ZERO LM gradient distortion,
     paired with a whisper-light `1e-3` complementary balance safeguard against early collapse.
  3. 100% Native Compatibility:
     - Each expert is a standard `SwiGLUFFN` (`nn.Linear`) -> automatically receives **Muon**
       orthogonalized momentum updates AND **CPU INT8 dynamic quantization**!
     - `step()` at `B=1` executes ONLY the `top_k` selected experts -> true `O(top_k)` CPU speed!
     - Exact `forward() == step()` parity (`< 1e-5`), seamlessly works inside Design-A Looped Core
       (different depth loops dynamically select different experts per token!).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.pure_rnn import SwiGLUFFN


class SparseMoEFFN(nn.Module):
    """DeepSeek-V3 Fine-Grained Shared + Routed SwiGLU MoE FFN."""

    def __init__(
        self,
        d_model: int,
        d_ff_shared: int,
        d_ff_routed: int,
        n_experts: int = 8,
        top_k: int = 2,
        dropout: float = 0.0,
        aux_loss_weight: float = 1e-3,
    ):
        super().__init__()
        assert n_experts >= 2 and 1 <= top_k <= n_experts
        self.d_model = int(d_model)
        self.d_ff_shared = int(d_ff_shared)
        self.d_ff_routed = int(d_ff_routed)
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.aux_loss_weight = float(aux_loss_weight)

        self.shared_expert = SwiGLUFFN(d_model, d_ff_shared, dropout=dropout) if d_ff_shared > 0 else None
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLUFFN(d_model, d_ff_routed, dropout=dropout) for _ in range(n_experts)])

        # DeepSeek-V3 Aux-Loss-Free routing bias (only affects Top-K selection, never gate weights!)
        self.register_buffer("router_bias", torch.zeros(n_experts, dtype=torch.float32))
        self.register_buffer("_step_counts", torch.zeros(n_experts, dtype=torch.float32), persistent=False)
        self.last_aux_loss: torch.Tensor | None = None

    def train(self, mode: bool = True):
        if not mode:
            self.last_aux_loss = None
        return super().train(mode)

    def _route(self, x_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sigmoid routing + bias-guided Top-K selection + normalized unbiased weights."""
        scores = torch.sigmoid(self.router(x_flat).float())                         # [N, E]
        sel_scores = scores + self.router_bias.unsqueeze(0)
        topk_idx = torch.topk(sel_scores, k=self.top_k, dim=-1).indices             # [N, K]
        topk_w = scores.gather(-1, topk_idx)                                        # [N, K] (unbiased!)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return scores, topk_idx, topk_w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        x_flat = x.reshape(-1, D)
        N = x_flat.size(0)

        out = self.shared_expert(x_flat) if self.shared_expert is not None else torch.zeros_like(x_flat)
        scores, topk_idx, topk_w = self._route(x_flat)

        # Track training load counts & complementary micro balance safeguard
        if self.training:
            with torch.no_grad():
                counts = torch.bincount(topk_idx.reshape(-1), minlength=self.n_experts).float()
                self._step_counts.add_(counts)
            if self.aux_loss_weight > 0.0:
                f_i = torch.bincount(topk_idx.reshape(-1), minlength=self.n_experts).float() / float(max(1, N * self.top_k))
                p_i = (scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)).mean(dim=0)
                self.last_aux_loss = self.aux_loss_weight * float(self.n_experts) * (f_i * p_i).sum()
            else:
                self.last_aux_loss = None
        else:
            self.last_aux_loss = None

        # Fast single-token inference path (B=1 step()): ONLY touches the `top_k` active experts!
        if N == 1:
            idx_row = topk_idx[0].tolist()
            w_row = topk_w[0]
            for k_i, e_id in enumerate(idx_row):
                e_out = self.experts[int(e_id)](x_flat)
                out = out + (w_row[k_i].to(e_out.dtype) * e_out).to(out.dtype)
            return out.view(orig_shape)

        # Vectorized token-grouped dispatch for training / batched prefill (zero padding waste, AMP-safe!)
        routed = torch.zeros_like(out)
        for e_id, expert in enumerate(self.experts):
            tok_pos, slot_pos = torch.where(topk_idx == e_id)
            if tok_pos.numel() == 0:
                continue
            y_e = expert(x_flat.index_select(0, tok_pos))
            w_e = topk_w[tok_pos, slot_pos].unsqueeze(-1).to(y_e.dtype)
            routed.index_add_(0, tok_pos, (y_e * w_e).to(routed.dtype))

        return (out + routed).view(orig_shape)


@torch.no_grad()
def update_moe_load_balance(model: nn.Module, gamma: float = 0.001, max_bias: float = 2.0) -> dict[str, float]:
    """
    DeepSeek-V3 Aux-Loss-Free bias update after each optimizer step:
        router_bias += gamma * sign(1/E - load_e)
    Returns aggregate load-balance telemetry across all SparseMoEFFN layers.
    """
    max_overloads: list[float] = []
    min_loads: list[float] = []
    n_layers = 0
    for m in model.modules():
        if isinstance(m, SparseMoEFFN):
            tot = float(m._step_counts.sum().item())
            if tot <= 0.0:
                continue
            n_layers += 1
            load = m._step_counts / tot
            target = 1.0 / float(m.n_experts)
            err = target - load
            m.router_bias.add_(torch.sign(err) * float(gamma)).clamp_(-max_bias, max_bias)
            m._step_counts.zero_()
            max_overloads.append(float(load.max().item() / target))
            min_loads.append(float(load.min().item() / target))
    if n_layers == 0:
        return {}
    return {
        "moe_layers": float(n_layers),
        "max_load_ratio": round(max(max_overloads), 3),
        "min_load_ratio": round(min(min_loads), 3),
    }


def count_active_parameters(model: nn.Module) -> tuple[int, int]:
    """Return `(total_trainable_params, active_params_per_token)` accounting for SparseMoEFFN."""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    inactive = 0
    for m in model.modules():
        if isinstance(m, SparseMoEFFN):
            per_expert = sum(p.numel() for p in m.experts[0].parameters() if p.requires_grad)
            inactive += (m.n_experts - m.top_k) * per_expert
    return total, total - inactive
