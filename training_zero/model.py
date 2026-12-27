"""
Dice-Zero: 100% From-Scratch Pure-RNN Reasoning Architecture
  - 0 Attention Layers, 0 KV Cache, Constant O(1) Recurrent State
  - GenDeltaVFirstCell (RWKV-7 decoupled erase/write + v_first + doc-isolated Conv4+SiLU)
  - DeepSeek-V3 Fine-Grained SparseMoE FFN (1 shared + E routed top-2, aux-loss-free bias balancing,
    vectorized torch._grouped_mm / bmm Tensor-Core dispatch)
  - Design-A Looped Depth (Prelude -> R x Shared Core -> Coda):
      * Reasoning Effort "low"    -> R=1
      * Reasoning Effort "medium" -> R=2
      * Reasoning Effort "high"   -> R=3 (or R=4 OOD test-time compute!)
  - Training-only Multi-Token Prediction (MTP-2) head (discarded at export -> 0 inference overhead)
  - 100% Bit-Exact parity with native C++20 PureRnnModel (src/model.cpp) & .dicernn format!
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt

from training_zero.gendelta_ops import gendelta_forward, precompute_fla_cu_seqlens, resolve_backend


@dataclass
class DiceZeroConfig:
    vocab_size: int = 49152
    d_model: int = 1280
    n_layers: int = 12             # Physical blocks = prelude + core + coda
    n_heads: int = 20              # d_model / 64 -> Dh = 64 exact!
    conv_kernel: int = 4
    gamma_rank: int = 0            # 0 -> auto max(32, d_model // 8)
    rms_norm_eps: float = 1e-6
    tie_weights: bool = True
    qkv_bias: bool = False
    eos_id: int = 0
    im_start_id: int = 1
    im_end_id: int = 2

    # DeepSeek-V3 Fine-Grained SparseMoE (set moe_num_experts=0 for dense d_ff)
    d_ff: int = 3456               # Used only when moe_num_experts < 2
    moe_num_experts: int = 16
    moe_top_k: int = 2
    moe_shared_d_ff: int = 1792
    moe_routed_d_ff: int = 896
    moe_bias_lr: float = 0.002     # Aux-loss-free bias update rate

    # Design-A Looped Depth (2D Recurrence: Time x Depth)
    loop_iters: int = 3            # Default/max training depth R (low=1, med=2, high=3)
    loop_prelude_layers: int = 2
    loop_coda_layers: int = 2
    loop_inject_mode: str = "gated"  # "gated" | "adapter" | "residual" | "residual_adaln" | "none"
    loop_max_iters: int = 6        # Step embedding table rows (supports OOD R=4,5,6)
    loop_bptt: int = 2             # Huginn TBPTT: backprop through last K loops (0 = full BPTT)
    loop_deep_sup: float = 0.15    # Ouro intermediate loop supervision weight

    # Training-only Multi-Token Prediction (DeepSeek-V3 MTP: depth=1 -> MTP-2, depth=3 -> MTP-4)
    use_mtp: bool = True
    mtp_weight: float = 0.25
    mtp_depth: int = 1             # 1 = t+2 (v1 default), 3 = t+2,t+3,t+4 (MTP-4)

    # Pure-RNN v2 Recurrence Initialization (0 extra parameters, 100% C++20 compatible!)
    multiscale_gamma_init: bool = False  # Log-spaced per-head retention [0.65..0.996] + beta=1.0 delta rule

    # Pure-RNN v3 Frontier R&D Toggles (all default to exact v1/v2 behavior!)
    mhc_streams: int = 1           # DeepSeek Manifold-Constrained Hyper-Connections (1=off, 2 or 4=multi-stream!)
    loop_block_film: bool = False  # Per-loop per-block AdaLN-Zero/FiLM specialization inside Core blocks
    ttt_chunk_size: int = 0        # Hybrid Nonlinear Fast-Weight TTT-MLP chunk size (0=off, 32=chunked OGD!)
    ttt_mlp_mult: int = 1          # TTT-MLP hidden multiplier Dm = Dh * ttt_mlp_mult
    shift_k_init: bool = False     # Half-head lag-1 conv_k/conv_a init for Step-0 induction heads
    shift_k_mode: str = "none"     # "none" | "lag1" | "multilag" (assigns lags 0,1,1,2 across fast->slow heads!)
    ffn_act: str = "silu"          # "silu" (SwiGLU) | "relu2" (Gated Squared-ReLU sparse FFN)
    use_qk_bonus: bool = False     # RWKV-7 direct diagonal (q*k*r_k)*v bonus before head_norm

    # Pure-RNN v4 Frontier R&D Toggles (all default to exact v1/v2/v3 behavior!)
    conv_act: str = "silu"         # "silu" | "linear_qka" (full-sphere signed Q/K/A!) | "linear_all"
    out_gate: str = "silu"         # "silu" | "sigmoid" (bounded NeurIPS'25 / Qwen3-Next output gate!)
    per_head_norm: bool = False    # Independent [H, Dh] RMSNorm per head (fast syntax vs slow memory scales!)
    use_rope_state: bool = False   # Mamba-3 / Complex-DeltaNet 2x2 data-dependent Givens rotary state transition!
    rope_state_mode: str = "interleaved"  # "interleaved" (even=complex, odd=real assoc!) | "half" | "all"
    rope_state_rank: int = 0       # 0 -> auto max(16, d_model // 16) low-rank theta(h1) projection
    depth_attn_res: str = "none"   # "none" | "loop" (anchored Loop+Coda AttnRes) | "kimi" (Kimi Block-AttnRes)
    ttt_mode: str = "none"         # "none" | "lact_core" (BF16 Tensor-Core Core-only LaCT-Muon fast-weight MLP!)

    # Runtime kernel selection
    kernel_backend: str = "auto"   # "auto" | "fla_dplr" | "cuda_sram" | "ref_fp32"
    grad_checkpointing: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class PerHeadRMSNorm(nn.Module):
    """Independent per-head RMSNorm [H, Dh] so fast syntax heads and slow memory heads learn distinct scales."""

    def __init__(self, n_heads: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(n_heads, head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., H, Dh]
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class DocIsolatedCausalConv1d(nn.Module):
    """Exact depthwise causal Conv1d(k=4) with zero cross-document leakage.
    Matches src/model.cpp::conv_step and src/train_cpu.cpp::conv4_silu_fwd_bt bit-for-bit!
    """

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.dim = dim
        self.k = kernel_size
        # Shape [D, 1, K] matches PyTorch Conv1d; exported as [D, K] in .dicernn
        self.weight = nn.Parameter(torch.empty(dim, 1, kernel_size))
        self.bias = nn.Parameter(torch.zeros(dim))
        self._init_weights()

    def _init_weights(self) -> None:
        with torch.no_grad():
            self.weight.zero_()
            # Identity-like causal init: strong tap on current token (j = k-1), tiny taps on past
            self.weight[:, 0, -1] = 0.85
            if self.k > 1:
                self.weight[:, 0, :-1].uniform_(-0.05, 0.05)
            self.bias.zero_()

    def forward(self, x: torch.Tensor, doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [B, T, D]
        B, T, D = x.shape
        if doc_ids is None:
            xt = x.transpose(1, 2)  # [B, D, T]
            xp = F.pad(xt, (self.k - 1, 0))
            out = F.conv1d(xp, self.weight.to(x.dtype), self.bias.to(x.dtype), groups=D)
            return out.transpose(1, 2)

        # Purely functional doc-isolated causal conv (zero in-place ops, torch.compile-friendly!)
        w = self.weight.squeeze(1).to(x.dtype)  # [D, K]
        out = x * w[:, -1].view(1, 1, D) + self.bias.to(x.dtype).view(1, 1, D)
        if self.k > 1:
            xp = F.pad(x, (0, 0, self.k - 1, 0))
            dp = F.pad(doc_ids, (self.k - 1, 0), value=-1)
            for lag in range(1, self.k):
                start = self.k - 1 - lag
                x_lag = xp[:, start : start + T, :]
                same = (dp[:, start : start + T] == doc_ids).unsqueeze(-1).to(x.dtype)
                tap_w = w[:, self.k - 1 - lag].view(1, 1, D)
                out = out + (x_lag * same) * tap_w
        return out

    def step(self, x_t: torch.Tensor, hist: torch.Tensor, reset: Optional[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        # x_t: [B, D], hist: [B, D, K-1] (oldest at 0, newest at K-2)
        if reset is not None:
            hist = torch.where(reset.view(-1, 1, 1), torch.zeros_like(hist), hist)
        w = self.weight.squeeze(1).float()  # [D, K]
        b = self.bias.float()
        xf = x_t.float()
        hf = hist.float()
        out = b.unsqueeze(0) + xf * w[:, -1].unsqueeze(0)
        for t in range(self.k - 1):
            out = out + hf[:, :, t] * w[:, t].unsqueeze(0)
        if self.k > 1:
            new_hist = torch.cat([hf[:, :, 1:], xf.unsqueeze(-1)], dim=-1)
        else:
            new_hist = hf
        return out.to(x_t.dtype), new_hist


def _gated_act(g: torch.Tensor, u: torch.Tensor, act: str = "silu") -> torch.Tensor:
    if act == "relu2":
        return F.relu(g).square() * u
    return F.silu(g) * u


class SwiGLUFFN(nn.Module):
    """Exact SwiGLU (or Gated Squared-ReLU) FFN matching src/model.cpp::swiglu_fwd."""

    def __init__(self, d_model: int, d_ff: int, ffn_act: str = "silu"):
        super().__init__()
        self.d_ff = d_ff
        self.ffn_act = ffn_act
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = self.w_gate_up(x)
        g, u = gu.chunk(2, dim=-1)
        return self.w_down(_gated_act(g, u, self.ffn_act))


class ManifoldHyperConnect(nn.Module):
    """DeepSeek Manifold-Constrained Hyper-Connections (mHC, Sinkhorn-Knopp Birkhoff polytope).
    Maintains `n` parallel D-dim residual streams with exact spectral norm <= 1 across arbitrary loop depth,
    while keeping cell/FFN FLOPs and O(1) recurrent state 100% unchanged!
    Works identically on [B, T, n, D] (forward) and [B, n, D] (step) for bit-exact parity.
    """

    def __init__(self, d_model: int, n_streams: int, eps: float = 1e-6, sinkhorn_iters: int = 8):
        super().__init__()
        self.d_model = d_model
        self.n = n_streams
        self.sinkhorn_iters = sinkhorn_iters
        self.norm = RMSNorm(d_model, eps=eps)
        self.proj = nn.Linear(d_model, 2 * n_streams + n_streams * n_streams, bias=False)
        self.alpha_pre = nn.Parameter(torch.full((1,), 0.01))
        self.alpha_post = nn.Parameter(torch.full((1,), 0.01))
        self.alpha_res = nn.Parameter(torch.full((1,), 0.01))
        self.b_pre = nn.Parameter(torch.empty(n_streams))
        self.b_post = nn.Parameter(torch.empty(n_streams))
        self.b_res = nn.Parameter(torch.empty(n_streams, n_streams))
        self._init_weights()

    def _init_weights(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
            self.alpha_pre.fill_(0.01)
            self.alpha_post.fill_(0.01)
            self.alpha_res.fill_(0.01)
            # sigmoid(-log(n-1)) == 1/n -> sum(H_pre) == 1.0 exact at Step 0!
            pre_logit = -math.log(max(1.0, float(self.n - 1))) if self.n > 1 else 0.0
            self.b_pre.fill_(pre_logit)
            self.b_post.zero_()  # 2 * sigmoid(0) == 1.0 exact at Step 0!
            self.b_res.copy_(torch.eye(self.n) * 4.0)

    def pre_mix(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # X: [..., n, D]
        n = self.n
        x_bar = self.norm(X.mean(dim=-2))  # [..., D]
        raw = self.proj(x_bar).float()     # [..., 2n + n*n] FP32 for exact Sinkhorn parity
        r_pre, r_post, r_res = raw.split([n, n, n * n], dim=-1)

        H_pre = torch.sigmoid(self.alpha_pre.float() * r_pre + self.b_pre.float())                 # [..., n]
        H_post = 2.0 * torch.sigmoid(self.alpha_post.float() * r_post + self.b_post.float())       # [..., n]
        M = self.alpha_res.float() * r_res.unflatten(-1, (n, n)) + self.b_res.float()              # [..., n, n]
        # Sinkhorn-Knopp projection onto Birkhoff doubly-stochastic manifold (||H_res||_2 <= 1!)
        P = torch.exp(M - M.amax(dim=(-2, -1), keepdim=True))
        for _ in range(self.sinkhorn_iters):
            P = P / (P.sum(dim=-1, keepdim=True) + 1e-6)
            P = P / (P.sum(dim=-2, keepdim=True) + 1e-6)

        h_in = torch.einsum("...s,...sd->...d", H_pre, X.float()).to(X.dtype)
        return h_in, P, H_post

    def post_mix(self, X: torch.Tensor, delta: torch.Tensor, H_res: torch.Tensor, H_post: torch.Tensor) -> torch.Tensor:
        # X: [..., n, D], delta: [..., D], H_res: [..., n, n] FP32, H_post: [..., n] FP32
        mixed = torch.einsum("...ij,...jd->...id", H_res, X.float())
        out = mixed + H_post.unsqueeze(-1) * delta.float().unsqueeze(-2)
        return out.to(X.dtype)


def _precompute_conv_masks(
    doc_ids: Optional[torch.Tensor], kernel_size: int
) -> Optional[tuple[torch.Tensor, ...]]:
    """Precompute doc-isolation masks for lags 1..k-1 ONCE per forward pass (saves 112x redundant compares!)."""
    if doc_ids is None or kernel_size <= 1:
        return None
    T = doc_ids.size(1)
    dp = F.pad(doc_ids, (kernel_size - 1, 0), value=-1)
    masks = []
    for lag in range(1, kernel_size):
        start = kernel_size - 1 - lag
        masks.append((dp[:, start : start + T] == doc_ids).unsqueeze(-1))  # [B, T, 1] bool
    return tuple(masks)


def _fused_doc_isolated_conv_silu(
    qkav: torch.Tensor,
    convs: tuple[DocIsolatedCausalConv1d, ...],
    doc_ids: Optional[torch.Tensor] = None,
    conv_masks: Optional[tuple[torch.Tensor, ...]] = None,
    conv_act: str = "silu",
) -> torch.Tensor:
    """Single fused depthwise causal Conv1d (+ optional SiLU) over [B, T, 4*D] (4x fewer launches, 100% bit-exact!)."""
    B, T, D4 = qkav.shape
    k = convs[0].k
    dtype = qkav.dtype
    w_all = torch.cat([c.weight for c in convs], dim=0).to(dtype)  # [4*D, 1, K]
    b_all = torch.cat([c.bias for c in convs], dim=0).to(dtype)    # [4*D]

    if doc_ids is None and conv_masks is None:
        xt = qkav.transpose(1, 2)  # [B, 4*D, T]
        xp = F.pad(xt, (k - 1, 0))
        out = F.conv1d(xp, w_all, b_all, groups=D4).transpose(1, 2)
    else:
        masks = conv_masks if conv_masks is not None else _precompute_conv_masks(doc_ids, k)
        w = w_all.squeeze(1)  # [4*D, K]
        out = qkav * w[:, -1].view(1, 1, D4) + b_all.view(1, 1, D4)
        if k > 1 and masks is not None:
            xp = F.pad(qkav, (0, 0, k - 1, 0))
            for lag in range(1, k):
                start = k - 1 - lag
                x_lag = xp[:, start : start + T, :]
                same = masks[lag - 1].to(dtype)
                tap_w = w[:, k - 1 - lag].view(1, 1, D4)
                out = out + (x_lag * same) * tap_w

    if conv_act == "linear_all":
        return out
    if conv_act == "linear_qka":
        D = D4 // 4
        return torch.cat([out[..., : 3 * D], F.silu(out[..., 3 * D :])], dim=-1)
    return F.silu(out)


_GROUPED_MM_MODES: dict[tuple[int, torch.dtype], str] = {}


def _get_grouped_mm_mode(device: torch.device, dtype: torch.dtype) -> str:
    """One-time fwd+bwd probe for torch._grouped_mm on Hopper/Blackwell (sm_90+).
    Never calls _grouped_mm on ROCm (avoids segfault) or sm_<90 (avoids per-step C++ throw).
    Returns: "aligned16_overalloc" | "aligned16_exact" | "none".
    """
    if (
        device.type != "cuda"
        or getattr(torch.version, "hip", None) is not None
        or not hasattr(torch, "_grouped_mm")
        or dtype not in (torch.bfloat16, torch.float16)
    ):
        return "none"
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, dtype)
    cached = _GROUPED_MM_MODES.get(key)
    if cached is not None:
        return cached

    try:
        cc = torch.cuda.get_device_capability(dev_idx)
    except Exception:
        _GROUPED_MM_MODES[key] = "none"
        return "none"
    if cc < (9, 0):
        _GROUPED_MM_MODES[key] = "none"
        return "none"

    # Probe BOTH forward AND backward of the EXACT 2-stage SwiGLU chain (_grouped_mm -> silu*u -> _grouped_mm)
    # with an empty expert + 16-aligned padding (plus tail-NaN safety for overalloc mode)!
    def _probe_variant(overalloc: bool) -> bool:
        try:
            with torch.inference_mode(False), torch.enable_grad(), torch.amp.autocast(device_type="cuda", enabled=False):
                E, D, F_r = 4, 64, 64
                # Expert 2 has 0 real tokens -> padded to 16 zero rows to avoid Hopper empty-expert bwd hang!
                counts = torch.tensor([11, 21, 0, 16], device=device, dtype=torch.int64)
                M = int(counts.sum().item())
                padded_counts = ((counts.clamp_min(1) + 15) // 16) * 16
                offs = padded_counts.cumsum(0).to(torch.int32)
                buf_rows = (M + 16 * E) if overalloc else int(offs[-1].item())

                x = torch.randn(M, D, device=device, dtype=dtype, requires_grad=True)
                w_gu = (torch.randn(E, 2 * F_r, D, device=device, dtype=dtype) * 0.1).detach().requires_grad_(True)
                w_dn = (torch.randn(E, D, F_r, device=device, dtype=dtype) * 0.1).detach().requires_grad_(True)

                # Reference 2-stage SwiGLU
                ref_chunks = []
                pos = 0
                for e in range(E):
                    c = int(counts[e].item())
                    if c > 0:
                        gu = F.linear(x[pos : pos + c], w_gu[e])
                        g, u = gu.chunk(2, dim=-1)
                        ref_chunks.append(F.linear(F.silu(g) * u, w_dn[e]))
                        pos += c
                y_ref = torch.cat(ref_chunks, dim=0)
                dy = torch.randn_like(y_ref)
                gx_ref, gwgu_ref, gwdn_ref = torch.autograd.grad(y_ref, (x, w_gu, w_dn), dy)

                # Poison allocator memory with NaNs before grouped_mm to verify overalloc tail rows cannot leak NaNs!
                if overalloc:
                    poison = torch.full((buf_rows, 2 * F_r), float("nan"), device=device, dtype=dtype)
                    del poison

                # Grouped MM 2-stage SwiGLU candidate
                x2 = x.detach().clone().requires_grad_(True)
                w_gu2 = w_gu.detach().clone().requires_grad_(True)
                w_dn2 = w_dn.detach().clone().requires_grad_(True)
                sorted_e = torch.repeat_interleave(torch.arange(E, device=device), counts)
                orig_starts = F.pad(counts.cumsum(0)[:-1], (1, 0))
                pad_starts = F.pad(offs[:-1].long(), (1, 0))
                dst_pos = pad_starts[sorted_e] + (torch.arange(M, device=device) - orig_starts[sorted_e])

                x_buf = x2.new_zeros((buf_rows, D)).index_copy(0, dst_pos, x2)
                gu_buf = torch._grouped_mm(x_buf, w_gu2.transpose(1, 2), offs=offs)
                if overalloc:
                    # Zero out any uninitialized tail rows [offs[-1]:buf_rows] via torch.where (0-NaN backward!)
                    valid_row = (torch.arange(buf_rows, device=device) < offs[-1]).unsqueeze(-1)
                    gu_buf = torch.where(valid_row, gu_buf, gu_buf.new_zeros(()))
                g2, u2 = gu_buf.chunk(2, dim=-1)
                mid_buf = F.silu(g2) * u2
                y_buf = torch._grouped_mm(mid_buf, w_dn2.transpose(1, 2), offs=offs)
                y2 = y_buf[dst_pos]
                gx2, gwgu2, gwdn2 = torch.autograd.grad(y2, (x2, w_gu2, w_dn2), dy)

                if not (
                    torch.isfinite(y2).all()
                    and torch.isfinite(gx2).all()
                    and torch.isfinite(gwgu2).all()
                    and torch.isfinite(gwdn2).all()
                ):
                    return False
                fwd_err = (y2.float() - y_ref.float()).abs().max().item()
                gx_err = (gx2.float() - gx_ref.float()).norm().item() / max(1e-6, gx_ref.float().norm().item())
                gwgu_err = (gwgu2.float() - gwgu_ref.float()).norm().item() / max(1e-6, gwgu_ref.float().norm().item())
                gwdn_err = (gwdn2.float() - gwdn_ref.float()).norm().item() / max(1e-6, gwdn_ref.float().norm().item())
                return fwd_err < 5e-2 and gx_err < 5e-2 and gwgu_err < 5e-2 and gwdn_err < 5e-2
        except Exception:
            return False

    for mode, overalloc in [("aligned16_overalloc", True), ("aligned16_exact", False)]:
        if _probe_variant(overalloc):
            _GROUPED_MM_MODES[key] = mode
            print(f"[SparseMoE] Verified torch._grouped_mm mode={mode} on sm_{cc[0]}{cc[1]} ({dtype})", flush=True)
            return mode

    _GROUPED_MM_MODES[key] = "none"
    return "none"


class DeepSeekSparseMoE(nn.Module):
    """DeepSeek-V3 Fine-Grained SparseMoE FFN (1 shared + E routed top-K, aux-loss-free bias balancing).
    Uses stacked 3D expert weights [E, 2*d_ff_r, D] and [E, D, d_ff_r] for fast Tensor-Core execution!
    Exports 100% bit-exact into src/model.cpp's SparseMoEView (shared_expert, router, router_bias, experts.e).
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int,
        top_k: int,
        d_ff_shared: int,
        d_ff_routed: int,
        bias_lr: float = 0.002,
        ffn_act: str = "silu",
    ):
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.d_ff_shared = d_ff_shared
        self.d_ff_routed = d_ff_routed
        self.bias_lr = bias_lr
        self.ffn_act = ffn_act

        self.shared_expert = SwiGLUFFN(d_model, d_ff_shared, ffn_act=ffn_act)
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(n_experts, dtype=torch.float32))

        # Stacked 3D weights for batched Tensor-Core MoE (split per expert on .dicernn export!)
        self.routed_w_gate_up = nn.Parameter(torch.empty(n_experts, 2 * d_ff_routed, d_model))
        self.routed_w_down = nn.Parameter(torch.empty(n_experts, d_model, d_ff_routed))
        self.register_buffer("_last_counts", torch.zeros(n_experts, dtype=torch.float32), persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        std_in = 1.0 / math.sqrt(self.d_model)
        std_out = 1.0 / math.sqrt(self.d_ff_routed)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.routed_w_gate_up, mean=0.0, std=std_in * 0.5)
        nn.init.normal_(self.routed_w_down, mean=0.0, std=std_out * 0.5)

    @torch.compiler.disable
    def _routed_eager_dispatch(
        self,
        x_flat: torch.Tensor,     # [N, D]
        sorted_tok: torch.Tensor, # [M]
        sorted_e: torch.Tensor,   # [M]
        ar_m: torch.Tensor,       # [M]
        inv_order: torch.Tensor,  # [M]
        topk_w: torch.Tensor,     # [N, K]
        counts: torch.Tensor,     # [E] int64
    ) -> torch.Tensor:
        """Dynamic per-expert BMM / tight cuBLAS fallback kept outside TorchDynamo (0 recompiles!)."""
        N, D = x_flat.shape
        K = self.top_k
        E = self.n_experts
        M = N * K
        dev = x_flat.device
        dtype = x_flat.dtype

        x_sorted = x_flat[sorted_tok]                              # [M, D]
        w_gu_all = self.routed_w_gate_up.to(dtype)
        w_dn_all = self.routed_w_down.to(dtype)

        # Single tiny 128-byte D2H copy lets us pick zero-waste tight GEMMs vs padded BMM!
        counts_list = counts.tolist()
        max_c = max(counts_list) if counts_list else 0
        if max_c == 0:
            return torch.zeros(N, D, device=dev, dtype=dtype)

        # Use single-launch Tensor-Core BMM on CUDA when experts are moderate (<=1024) & well-balanced (<=30% padding)
        cap = ((max_c + 31) // 32) * 32
        if x_flat.is_cuda and N > 64 and max_c <= 1024 and (E * cap) <= int(1.30 * M):
            starts = F.pad(counts.cumsum(0)[:-1], (1, 0))
            local_pos = ar_m - starts[sorted_e]
            flat_pad_idx = sorted_e * cap + local_pos
            x_pad = x_flat.new_zeros((E * cap, D)).index_copy(0, flat_pad_idx, x_sorted).view(E, cap, D)
            gu = torch.bmm(x_pad, w_gu_all.transpose(1, 2))        # [E, cap, 2*F_r]
            g, u = gu.chunk(2, dim=-1)
            mid = _gated_act(g, u, self.ffn_act)
            y_pad = torch.bmm(mid, w_dn_all.transpose(1, 2))       # [E, cap, D]
            y_sorted = y_pad.view(E * cap, D)[flat_pad_idx]
            y_u = y_sorted[inv_order].view(N, K, D)
            return (y_u * topk_w.to(dtype).unsqueeze(-1)).sum(dim=1)

        # Zero-waste tight per-active-expert cuBLAS GEMMs (1/E peak VRAM, 0% padding FLOPs, 100% functional!)
        y_chunks: list[torch.Tensor] = []
        pos = 0
        for e in range(E):
            c = counts_list[e]
            if c == 0:
                continue
            xe = x_sorted[pos : pos + c]
            gu = F.linear(xe, w_gu_all[e])
            g, u = gu.chunk(2, dim=-1)
            y_chunks.append(F.linear(_gated_act(g, u, self.ffn_act), w_dn_all[e]))
            pos += c
        y_sorted = torch.cat(y_chunks, dim=0)
        y_u = y_sorted[inv_order].view(N, K, D)
        return (y_u * topk_w.to(dtype).unsqueeze(-1)).sum(dim=1)

    def _routed_forward_sorted(
        self,
        x_flat: torch.Tensor,     # [N, D]
        topk_idx: torch.Tensor,   # [N, K]
        topk_w: torch.Tensor,     # [N, K]
        counts: torch.Tensor,     # [E] int64
    ) -> torch.Tensor:
        N, D = x_flat.shape
        K = self.top_k
        E = self.n_experts
        M = N * K
        dev = x_flat.device
        dtype = x_flat.dtype

        flat_e = topk_idx.reshape(-1)                              # [M]
        # Single-kernel sort by expert id for contiguous grouped GEMM
        sorted_e, order = torch.sort(flat_e, stable=False)
        sorted_tok = torch.div(order, K, rounding_mode="floor")    # [M], zero repeat_interleave alloc!

        # Precompute inverse permutation for atomic-free, deterministic functional gather-combine!
        ar_m = torch.arange(M, device=dev, dtype=order.dtype)
        inv_order = torch.empty_like(order)
        inv_order.scatter_(0, order, ar_m)

        gmm_mode = _get_grouped_mm_mode(dev, dtype)
        if gmm_mode != "none" and M >= E:
            # 16-aligned non-empty offsets guarantee TMA alignment AND prevent Hopper empty-expert bwd hang!
            padded_counts = ((counts.clamp_min(1) + 15) // 16) * 16
            offs = padded_counts.cumsum(0).to(torch.int32)
            buf_rows = (M + 16 * E) if gmm_mode == "aligned16_overalloc" else int(offs[-1].item())

            orig_starts = F.pad(counts.cumsum(0)[:-1], (1, 0))
            pad_starts = F.pad(offs[:-1].long(), (1, 0))
            dst_pos = pad_starts[sorted_e] + (ar_m - orig_starts[sorted_e])

            x_buf = x_flat.new_zeros((buf_rows, D)).index_copy(0, dst_pos, x_flat[sorted_tok])
            w_gu_t = self.routed_w_gate_up.to(dtype).transpose(1, 2)  # [E, D, 2*F_r]
            w_dn_t = self.routed_w_down.to(dtype).transpose(1, 2)     # [E, F_r, D]
            gu = torch._grouped_mm(x_buf, w_gu_t, offs=offs)          # [buf_rows, 2*F_r]
            if gmm_mode == "aligned16_overalloc":
                # Guard uninitialized tail rows [offs[-1]:buf_rows] against NaN*0 in SiLU backward (0 host syncs!)
                valid_row = (torch.arange(buf_rows, device=dev) < offs[-1]).unsqueeze(-1)
                gu = torch.where(valid_row, gu, gu.new_zeros(()))
            g, u = gu.chunk(2, dim=-1)
            mid = _gated_act(g, u, self.ffn_act)                      # [buf_rows, F_r]
            y_buf = torch._grouped_mm(mid, w_dn_t, offs=offs)         # [buf_rows, D]
            y_sorted = y_buf[dst_pos]                                 # [M, D]
            y_u = y_sorted[inv_order].view(N, K, D)
            return (y_u * topk_w.to(dtype).unsqueeze(-1)).sum(dim=1)

        return self._routed_eager_dispatch(x_flat, sorted_tok, sorted_e, ar_m, inv_order, topk_w, counts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.d_model)

        shared_out = self.shared_expert(x_flat)

        # DeepSeek-V3 FP32 router precision (router is <0.05% FLOPs; prevents BF16 ULP > bias_lr=0.002 jitter!)
        with torch.amp.autocast(device_type=x_flat.device.type, enabled=False):
            scores = torch.sigmoid(F.linear(x_flat.float(), self.router.weight.float()))  # [N, E] FP32
        sel = scores + self.router_bias.unsqueeze(0)                           # [N, E]
        _, topk_idx = torch.topk(sel, self.top_k, dim=-1)                      # [N, K]
        topk_s = scores.gather(-1, topk_idx)
        topk_w = topk_s / topk_s.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        counts = torch.bincount(topk_idx.reshape(-1), minlength=self.n_experts)
        if self.training:
            with torch.no_grad():
                # Accumulate across ALL microbatches (grad_accum) and ALL loop iterations!
                self._last_counts.add_(counts.float())

        routed_out = self._routed_forward_sorted(x_flat, topk_idx, topk_w, counts)
        return (shared_out + routed_out).view(orig_shape)

    @torch.no_grad()
    def reset_counts(self) -> None:
        self._last_counts.zero_()

    @torch.no_grad()
    def update_router_bias(self) -> None:
        """Sync-free DeepSeek-V3 aux-loss-free load balancing update (called once per optimizer step)."""
        tot = self._last_counts.sum()
        target = tot / float(self.n_experts)
        err = target - self._last_counts
        active = (tot > 0).to(self.router_bias.dtype)
        self.router_bias.add_(active * self.bias_lr * torch.sign(err))
        # Keep zero-mean and bounded so sigmoid routing stays well-conditioned
        self.router_bias.sub_(self.router_bias.mean())
        self.router_bias.clamp_(-1.5, 1.5)
        self._last_counts.zero_()


class GenDeltaVFirstCell(nn.Module):
    """Exact GenDeltaVFirst recurrent cell matching src/model.cpp::block_step bit-for-bit."""

    def __init__(self, cfg: DiceZeroConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        assert self.head_dim * self.n_heads == self.d_model
        self.gamma_rank = cfg.gamma_rank if cfg.gamma_rank > 0 else max(32, cfg.d_model // 8)
        self.backend = cfg.kernel_backend
        self.multiscale_gamma_init = cfg.multiscale_gamma_init
        self.shift_k_init = cfg.shift_k_init
        self.shift_k_mode = cfg.shift_k_mode if cfg.shift_k_mode != "none" else ("lag1" if cfg.shift_k_init else "none")
        self.use_qk_bonus = cfg.use_qk_bonus
        self.conv_act = cfg.conv_act
        self.out_gate = cfg.out_gate
        self.per_head_norm = bool(cfg.per_head_norm)
        self.use_rope_state = bool(cfg.use_rope_state)
        self.rope_state_mode = cfg.rope_state_mode
        if self.use_rope_state and cfg.rope_state_mode in ("half", "interleaved") and self.n_heads >= 2:
            self.rope_rot_heads = self.n_heads // 2
        else:
            self.rope_rot_heads = self.n_heads if self.use_rope_state else 0
        self.rope_state_rank = cfg.rope_state_rank if cfg.rope_state_rank > 0 else max(16, cfg.d_model // 16)
        is_core_layer = (cfg.loop_iters > 1) and (cfg.loop_prelude_layers <= layer_idx < cfg.n_layers - cfg.loop_coda_layers)
        self.ttt_mode = cfg.ttt_mode
        if cfg.ttt_mode == "lact_core":
            self.ttt_chunk_size = int(cfg.ttt_chunk_size) if (is_core_layer and cfg.ttt_chunk_size > 0) else 0
        else:
            self.ttt_chunk_size = int(cfg.ttt_chunk_size)
        self.ttt_mlp_dim = self.head_dim * max(1, int(cfg.ttt_mlp_mult))

        bias = cfg.qkv_bias
        D, H = self.d_model, self.n_heads
        self.q_proj = nn.Linear(D, D, bias=bias)
        self.k_proj = nn.Linear(D, D, bias=bias)
        self.a_proj = nn.Linear(D, D, bias=bias)
        self.v_proj = nn.Linear(D, D, bias=bias)
        self.g_proj = nn.Linear(D, D, bias=False)
        self.o_proj = nn.Linear(D, D, bias=False)

        self.conv_q = DocIsolatedCausalConv1d(D, cfg.conv_kernel)
        self.conv_k = DocIsolatedCausalConv1d(D, cfg.conv_kernel)
        self.conv_a = DocIsolatedCausalConv1d(D, cfg.conv_kernel)
        self.conv_v = DocIsolatedCausalConv1d(D, cfg.conv_kernel)

        self.a_scale = nn.Parameter(torch.full((D,), 0.1))
        self.has_vres: bool = layer_idx > 0
        self.vres_gate = nn.Linear(D, D, bias=True) if self.has_vres else None

        self.gamma_down = nn.Linear(D, self.gamma_rank, bias=False)
        self.gamma_up = nn.Linear(self.gamma_rank, D, bias=True)
        self.beta_e_proj = nn.Linear(D, H, bias=True)
        self.beta_w_proj = nn.Linear(D, H, bias=True)
        if self.per_head_norm:
            self.head_norm: nn.Module = PerHeadRMSNorm(H, self.head_dim, eps=1e-6)
        else:
            self.head_norm = RMSNorm(self.head_dim, eps=1e-6)

        if self.use_rope_state:
            self.theta_base: Optional[nn.Parameter] = nn.Parameter(torch.zeros(self.rope_rot_heads, self.head_dim // 2))
            self.theta_down: Optional[nn.Linear] = nn.Linear(D, self.rope_state_rank, bias=False)
            self.theta_up: Optional[nn.Linear] = nn.Linear(self.rope_state_rank, self.rope_rot_heads * (self.head_dim // 2), bias=False)
        else:
            self.theta_base = None
            self.theta_down = None
            self.theta_up = None

        if self.use_qk_bonus:
            self.r_k: Optional[nn.Parameter] = nn.Parameter(torch.zeros(H, self.head_dim))
        else:
            self.r_k = None

        if self.ttt_chunk_size > 0:
            Dm = self.ttt_mlp_dim
            self.W1_init: Optional[nn.Parameter] = nn.Parameter(torch.empty(H, self.head_dim, Dm))
            self.W2_init: Optional[nn.Parameter] = nn.Parameter(torch.zeros(H, Dm, self.head_dim))
            self.ttt_lr_proj: Optional[nn.Linear] = nn.Linear(D, H, bias=True)
            self.ttt_wd_proj: Optional[nn.Linear] = nn.Linear(D, H, bias=True)
            self.ttt_mom_proj: Optional[nn.Linear] = nn.Linear(D, H, bias=True)
            self.mem_mix_proj: Optional[nn.Linear] = nn.Linear(D, H, bias=True)
        else:
            self.W1_init = None
            self.W2_init = None
            self.ttt_lr_proj = None
            self.ttt_wd_proj = None
            self.ttt_mom_proj = None
            self.mem_mix_proj = None

        self._init_weights()

    def _init_weights(self) -> None:
        if self.multiscale_gamma_init:
            # Multi-scale log-spaced head retention (fast syntax heads 0.65 -> long associative recall heads 0.996)
            # + unit-strength orthogonal delta projection (beta_e = beta_w = 2*sigmoid(0) = 1.0)!
            with torch.no_grad():
                H, Dh = self.n_heads, self.head_dim
                if H == 1:
                    gammas = [0.95]
                else:
                    lo, hi = math.log(0.35), math.log(0.004)
                    gammas = [1.0 - math.exp(lo + (hi - lo) * (h / float(H - 1))) for h in range(H)]
                for h, g_val in enumerate(gammas):
                    logit = math.log(g_val / max(1e-6, 1.0 - g_val))
                    self.gamma_up.bias[h * Dh : (h + 1) * Dh].fill_(logit)
            nn.init.constant_(self.beta_e_proj.bias, 0.0)
            nn.init.constant_(self.beta_w_proj.bias, 0.0)
        else:
            # v1 default: uniform decay bias sigmoid(+2.2) ≈ 0.90, damped beta ≈ 0.54
            nn.init.constant_(self.gamma_up.bias, 2.2)
            nn.init.constant_(self.beta_e_proj.bias, -1.0)
            nn.init.constant_(self.beta_w_proj.bias, -1.0)
        if self.vres_gate is not None:
            nn.init.constant_(self.vres_gate.bias, -2.0)
        if self.shift_k_mode == "lag1" and self.conv_k.k >= 2:
            # Pre-align long-memory half of heads' key/erase convs to lag t-1 so induction circuits bind (k_{t-1}, v_t) at Step 0!
            with torch.no_grad():
                half = (self.n_heads // 2) * self.head_dim
                for cv in (self.conv_k, self.conv_a):
                    cv.weight[half:, 0, :] = 0.0
                    cv.weight[half:, 0, -2] = 0.85
                    cv.weight[half:, 0, -1] = 0.10
        elif self.shift_k_mode == "multilag_full" and self.conv_k.k >= 4:
            # Full conv-span multi-lag prior (0..k-1 mapped monotonically from fastest -> slowest head!)
            with torch.no_grad():
                H, Dh, K = self.n_heads, self.head_dim, self.conv_k.k
                max_lag = min(3, K - 1)
                for h in range(H):
                    lag = int(round(max_lag * (h / float(max(1, H - 1))))) if H > 1 else 0
                    if lag == 0:
                        continue
                    s0, s1 = h * Dh, (h + 1) * Dh
                    for cv in (self.conv_k, self.conv_a):
                        cv.weight[s0:s1, 0, :] = 0.0
                        cv.weight[s0:s1, 0, -1 - lag] = 0.85
                        cv.weight[s0:s1, 0, -1] = 0.10
        elif self.shift_k_mode == "multilag" and self.conv_k.k >= 3:
            # Multi-lag associative induction prior across heads (fast->slow):
            #   head 0 (fast): lag 0 (current token syntax)
            #   middle heads : lag 1 (adjacent key->value: k_{t-1} -> v_t)
            #   slowest head : lag 2 (separator-bridging key->value: `x = 42` -> k_{t-2} -> v_t!)
            with torch.no_grad():
                H, Dh = self.n_heads, self.head_dim
                for h in range(H):
                    if h == 0:
                        continue  # keep default lag-0
                    lag = 2 if (h == H - 1 and H >= 3) else 1
                    s0, s1 = h * Dh, (h + 1) * Dh
                    for cv in (self.conv_k, self.conv_a):
                        cv.weight[s0:s1, 0, :] = 0.0
                        cv.weight[s0:s1, 0, -1 - lag] = 0.85
                        cv.weight[s0:s1, 0, -1] = 0.10
        if self.r_k is not None:
            nn.init.zeros_(self.r_k)
        if self.use_rope_state and self.theta_base is not None and self.theta_up is not None:
            # Zero base drift + tiny std=0.005 data-dependent phase projection (smooth Step-0 + sharp state-tracking!)
            with torch.no_grad():
                self.theta_base.zero_()
                nn.init.normal_(self.theta_up.weight, mean=0.0, std=0.005)
        if self.ttt_chunk_size > 0:
            assert self.W1_init is not None and self.W2_init is not None
            nn.init.normal_(self.W1_init, mean=0.0, std=0.02)
            nn.init.zeros_(self.W2_init)
            assert self.ttt_lr_proj is not None and self.ttt_wd_proj is not None
            assert self.ttt_mom_proj is not None and self.mem_mix_proj is not None
            nn.init.constant_(self.ttt_lr_proj.bias, -2.5)
            nn.init.constant_(self.ttt_wd_proj.bias, 2.5)
            nn.init.constant_(self.ttt_mom_proj.bias, -1.0)
            nn.init.constant_(self.mem_mix_proj.bias, -2.5)

    @staticmethod
    def _ttt_mlp_read_batch(q: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor, use_bf16_mm: bool = False) -> torch.Tensor:
        # q: [B, H, L, Dh], W1: [B, H, Dh, Dm], W2: [B, H, Dm, Dh] -> [B, H, L, Dh] FP32
        if use_bf16_mm and q.is_cuda:
            h1 = F.silu(torch.matmul(q.to(torch.bfloat16), W1.to(torch.bfloat16)))
            return q + torch.matmul(h1, W2.to(torch.bfloat16)).float()
        h1 = F.silu(torch.matmul(q, W1))
        return q + torch.matmul(h1, W2)

    @staticmethod
    def _ns1_orth(G: torch.Tensor) -> torch.Tensor:
        # 1-step Newton-Schulz Muon preconditioner on normalized fast-weight gradient (LaCT-Muon!)
        norm = G.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        X = G / norm
        # 2-step gentle polar iteration (2.0*X - X@X^T@X) -> keeps spectral norm <= 1 smoothly!
        A = torch.matmul(X, X.transpose(-2, -1))
        X = 1.5 * X - 0.5 * torch.matmul(A, X)
        return X

    @staticmethod
    def _ttt_mlp_update_chunk(
        k_c: torch.Tensor, v_c: torch.Tensor, lr_c: torch.Tensor,
        wd_c: torch.Tensor, mom_c: torch.Tensor,
        W1: torch.Tensor, W2: torch.Tensor, M1: torch.Tensor, M2: torch.Tensor,
        W1_0: torch.Tensor, W2_0: torch.Tensor,
        lact_muon: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact analytical chunked online GD (or BF16 Tensor-Core LaCT-Muon) matching step() bit-for-bit!"""
        C = k_c.size(2)
        inv_c = 1.0 / math.sqrt(float(C))
        use_bf16 = bool(lact_muon and k_c.is_cuda)
        if use_bf16:
            z1 = torch.matmul(k_c.to(torch.bfloat16), W1.to(torch.bfloat16)).float()
        else:
            z1 = torch.matmul(k_c, W1)                 # [B, H, C, Dm]
        sig = torch.sigmoid(z1)
        h1 = z1 * sig
        if use_bf16:
            pred = k_c + torch.matmul(h1.to(torch.bfloat16), W2.to(torch.bfloat16)).float()
            err = (pred - v_c) * lr_c.unsqueeze(-1)
            gW2 = torch.matmul(h1.to(torch.bfloat16).transpose(-2, -1), err.to(torch.bfloat16)).float() * inv_c
            dh1 = torch.matmul(err.to(torch.bfloat16), W2.to(torch.bfloat16).transpose(-2, -1)).float()
            dz1 = dh1 * (sig * (1.0 + z1 * (1.0 - sig))) * inv_c
            gW1 = torch.matmul(k_c.to(torch.bfloat16).transpose(-2, -1), dz1.to(torch.bfloat16)).float()
        else:
            err = (k_c + torch.matmul(h1, W2) - v_c) * lr_c.unsqueeze(-1)  # [B, H, C, Dh]
            gW2 = torch.matmul(h1.transpose(-2, -1), err) * inv_c          # [B, H, Dm, Dh]
            dh1 = torch.matmul(err, W2.transpose(-2, -1))                  # [B, H, C, Dm]
            dz1 = dh1 * (sig * (1.0 + z1 * (1.0 - sig))) * inv_c
            gW1 = torch.matmul(k_c.transpose(-2, -1), dz1)                 # [B, H, Dh, Dm]
        if lact_muon:
            # LaCT-Muon: orthogonalize inner gradient so all key directions get equal fast-weight step!
            lr_scale = lr_c.mean(dim=-1, keepdim=True).unsqueeze(-1)
            gW1 = GenDeltaVFirstCell._ns1_orth(gW1) * lr_scale
            gW2 = GenDeltaVFirstCell._ns1_orth(gW2) * lr_scale
        else:
            # Smooth Frobenius trust-region norm clip (prevents cubic inner-loop explosion across chunks!)
            gW1 = gW1 / (1.0 + gW1.norm(dim=(-2, -1), keepdim=True))
            gW2 = gW2 / (1.0 + gW2.norm(dim=(-2, -1), keepdim=True))
        mc = mom_c.unsqueeze(-1).unsqueeze(-1)
        wc = wd_c.unsqueeze(-1).unsqueeze(-1)
        M1_new = mc * M1 + gW1
        M2_new = mc * M2 + gW2
        W1_new = W1_0 + wc * (W1 - W1_0) - M1_new
        W2_new = W2_0 + wc * (W2 - W2_0) - M2_new
        return W1_new, W2_new, M1_new, M2_new

    def _ttt_mlp_forward(
        self,
        qn: torch.Tensor,        # [B, T, H, Dh] FP32
        kn: torch.Tensor,        # [B, T, H, Dh] FP32
        vn: torch.Tensor,        # [B, T, H, Dh] FP32
        h1: torch.Tensor,        # [B, T, D]
        reset_mask: Optional[torch.Tensor],  # [B, T] bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, Dh = qn.shape
        C = self.ttt_chunk_size
        assert self.W1_init is not None and self.W2_init is not None
        assert self.ttt_lr_proj is not None and self.ttt_wd_proj is not None
        assert self.ttt_mom_proj is not None and self.mem_mix_proj is not None

        lrv = (0.35 * torch.sigmoid(self.ttt_lr_proj(h1).float())).transpose(1, 2)  # [B, H, T]
        wdv = (0.99 * torch.sigmoid(self.ttt_wd_proj(h1).float())).transpose(1, 2)
        momv = (0.65 * torch.sigmoid(self.ttt_mom_proj(h1).float())).transpose(1, 2)
        mix = torch.sigmoid(self.mem_mix_proj(h1).float()).unsqueeze(-1)            # [B, T, H, 1]

        qt = qn.transpose(1, 2)  # [B, H, T, Dh]
        kt = kn.transpose(1, 2)
        vt = vn.transpose(1, 2)

        W1_0 = self.W1_init.float().unsqueeze(0).expand(B, -1, -1, -1)
        W2_0 = self.W2_init.float().unsqueeze(0).expand(B, -1, -1, -1)
        W1, W2 = W1_0.clone(), W2_0.clone()
        M1, M2 = torch.zeros_like(W1), torch.zeros_like(W2)

        lact_muon = (self.ttt_mode == "lact_core")
        outs: list[torch.Tensor] = []
        for t0 in range(0, T, C):
            t1 = min(T, t0 + C)
            L = t1 - t0
            q_c = qt[:, :, t0:t1, :]
            rst_c = reset_mask[:, t0:t1] if reset_mask is not None else None

            if rst_c is None:
                outs.append(self._ttt_mlp_read_batch(q_c, W1, W2, use_bf16_mm=lact_muon))
            else:
                # 100% branchless, zero-sync, bit-exact mid-chunk EOS reset matching step()!
                after_rst = (rst_c.long().cumsum(dim=1) > 0).view(B, 1, L, 1)
                y_prev = self._ttt_mlp_read_batch(q_c, W1, W2, use_bf16_mm=lact_muon)
                y_init = self._ttt_mlp_read_batch(q_c, W1_0, W2_0, use_bf16_mm=lact_muon)
                outs.append(torch.where(after_rst, y_init, y_prev))
                any_rst = rst_c.any(dim=1).view(B, 1, 1, 1)
                W1 = torch.where(any_rst, W1_0, W1)
                W2 = torch.where(any_rst, W2_0, W2)
                M1 = torch.where(any_rst, torch.zeros_like(M1), M1)
                M2 = torch.where(any_rst, torch.zeros_like(M2), M2)

            # Update weights ONLY on full chunks of size C (exact match to online buf_len == C!)
            if L == C:
                k_c = kt[:, :, t0:t1, :]
                v_c = vt[:, :, t0:t1, :]
                lr_c = lrv[:, :, t0:t1]
                wd_ch = wdv[:, :, t0:t1]
                mom_ch = momv[:, :, t0:t1]
                if rst_c is not None:
                    # Keep only tokens at or after last reset in chunk (zero cross-doc leak, zero host sync!)
                    idx = torch.arange(C, device=q_c.device).view(1, C)
                    last_r = torch.where(rst_c, idx, torch.zeros_like(idx)).amax(dim=1, keepdim=True)
                    valid = (idx >= last_r).float().unsqueeze(1)  # [B, 1, C]
                    lr_c = lr_c * valid
                    v_cnt = valid.sum(dim=-1).clamp_min(1.0)
                    wd_m = (wd_ch * valid).sum(dim=-1) / v_cnt
                    mom_m = (mom_ch * valid).sum(dim=-1) / v_cnt
                else:
                    wd_m = wd_ch.mean(dim=-1)
                    mom_m = mom_ch.mean(dim=-1)
                W1, W2, M1, M2 = self._ttt_mlp_update_chunk(
                    k_c, v_c, lr_c, wd_m, mom_m, W1, W2, M1, M2, W1_0, W2_0, lact_muon=lact_muon
                )

        y_mlp = torch.cat(outs, dim=2).transpose(1, 2).contiguous()  # [B, T, H, Dh]
        return y_mlp, mix

    def forward(
        self,
        h1: torch.Tensor,                             # [B, T, D] (already RMSNormed)
        doc_ids: Optional[torch.Tensor] = None,       # [B, T] int
        reset_mask: Optional[torch.Tensor] = None,    # [B, T] bool
        v_first: Optional[torch.Tensor] = None,       # [B, T, D]
        backend: Optional[str] = None,
        conv_masks: Optional[tuple[torch.Tensor, ...]] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = h1.shape
        H, Dh = self.n_heads, self.head_dim

        # Fused Q/K/A/V/G projection via single matmul (cast to h1.dtype before cat -> 3x less HBM copy on FP16/BF16!)
        if self.q_proj.bias is None:
            dt = h1.dtype
            w_all = torch.cat(
                [
                    self.q_proj.weight.to(dt),
                    self.k_proj.weight.to(dt),
                    self.a_proj.weight.to(dt),
                    self.v_proj.weight.to(dt),
                    self.g_proj.weight.to(dt),
                ],
                dim=0,
            )
            qkavg = F.linear(h1, w_all)
            qkav = qkavg[..., : 4 * D]
            g_raw = qkavg[..., 4 * D :]
            gp = torch.sigmoid(g_raw) if self.out_gate == "sigmoid" else F.silu(g_raw)
        else:
            qkav = torch.cat([self.q_proj(h1), self.k_proj(h1), self.a_proj(h1), self.v_proj(h1)], dim=-1)
            g_raw = self.g_proj(h1)
            gp = torch.sigmoid(g_raw) if self.out_gate == "sigmoid" else F.silu(g_raw)

        # Single fused doc-isolated Conv1d(k=4) (+ configurable activation) across Q, K, A, V
        qkav_c = _fused_doc_isolated_conv_silu(
            qkav, (self.conv_q, self.conv_k, self.conv_a, self.conv_v),
            doc_ids=doc_ids, conv_masks=conv_masks, conv_act=self.conv_act,
        )
        qc, kc, ac, vc = qkav_c.chunk(4, dim=-1)

        if not self.has_vres or v_first is None or self.vres_gate is None:
            v_first_out = vc
            v_flat = vc
        else:
            alpha = torch.sigmoid(self.vres_gate(h1))
            v_flat = vc + alpha * (v_first - vc)
            v_first_out = v_first

        avec = kc + self.a_scale.to(kc.dtype).view(1, 1, D) * ac

        theta_bthd: Optional[torch.Tensor] = None
        if self.use_rope_state and self.theta_base is not None and self.theta_down is not None and self.theta_up is not None:
            Hr = self.rope_rot_heads
            raw_th = self.theta_base.float().view(1, 1, Hr, Dh // 2) + self.theta_up(F.silu(self.theta_down(h1))).float().view(B, T, Hr, Dh // 2)
            th_rot = math.pi * torch.tanh(raw_th / math.pi)
            if Hr < H:
                if self.rope_state_mode == "interleaved":
                    z = torch.zeros_like(th_rot)
                    theta_bthd = torch.stack([th_rot, z], dim=3).reshape(B, T, 2 * Hr, Dh // 2)
                    if 2 * Hr < H:
                        theta_bthd = torch.cat([theta_bthd, torch.zeros(B, T, H - 2 * Hr, Dh // 2, device=h1.device, dtype=torch.float32)], dim=2)
                else:
                    theta_bthd = torch.cat([th_rot, torch.zeros(B, T, H - Hr, Dh // 2, device=h1.device, dtype=torch.float32)], dim=2)
            else:
                theta_bthd = th_rot

        bk = backend or self.backend
        if bk == "fla_dplr" and theta_bthd is None:
            # Native [B, T, H, Dh] layout -> ZERO transpose+contiguous ping-pong!
            def l2_heads_bthd(t: torch.Tensor) -> torch.Tensor:
                th = t.float().view(B, T, H, Dh)
                inv = torch.rsqrt(th.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                return th * inv

            qn = l2_heads_bthd(qc)
            kn = l2_heads_bthd(kc)
            an = l2_heads_bthd(avec)
            vn = v_flat.float().view(B, T, H, Dh)
            gamma = torch.sigmoid(self.gamma_up(F.silu(self.gamma_down(h1))).float()).view(B, T, H, Dh)
            be = 2.0 * torch.sigmoid(self.beta_e_proj(h1).float())
            bw = 2.0 * torch.sigmoid(self.beta_w_proj(h1).float())
            y = gendelta_forward(
                qn, kn, an, vn, gamma, be, bw,
                reset_mask=reset_mask, backend=bk, layout="bthd", cu_seqlens=cu_seqlens,
            )  # [B, T, H, Dh]
            qn_bthd, kn_bthd, vn_bthd = qn, kn, vn
        else:
            # Per-head L2 norm (eps=1e-6 matching src/ops.c::dicernn_l2norm_heads!)
            def l2_heads(t: torch.Tensor) -> torch.Tensor:
                th = t.float().view(B, T, H, Dh)
                inv = torch.rsqrt(th.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                return (th * inv).transpose(1, 2).contiguous()  # [B, H, T, Dh] FP32

            qn = l2_heads(qc)
            kn = l2_heads(kc)
            an = l2_heads(avec)
            vn = v_flat.float().view(B, T, H, Dh).transpose(1, 2).contiguous()

            gamma = torch.sigmoid(self.gamma_up(F.silu(self.gamma_down(h1))).float())
            gamma = gamma.view(B, T, H, Dh).transpose(1, 2).contiguous()
            be = (2.0 * torch.sigmoid(self.beta_e_proj(h1).float())).transpose(1, 2).contiguous()
            bw = (2.0 * torch.sigmoid(self.beta_w_proj(h1).float())).transpose(1, 2).contiguous()
            th_bhtd = theta_bthd.transpose(1, 2).contiguous() if theta_bthd is not None else None

            y = gendelta_forward(qn, kn, an, vn, gamma, be, bw, reset_mask=reset_mask, backend=bk, theta=th_bhtd)
            y = y.transpose(1, 2).contiguous()                         # [B, T, H, Dh]
            if self.ttt_chunk_size > 0 or self.r_k is not None:
                qn_bthd = qn.transpose(1, 2)
                kn_bthd = kn.transpose(1, 2)
                vn_bthd = vn.transpose(1, 2)

        if self.ttt_chunk_size > 0:
            y_mlp, mix = self._ttt_mlp_forward(qn_bthd, kn_bthd, vn_bthd, h1, reset_mask)
            y = (1.0 - mix) * y + mix * y_mlp
        if self.r_k is not None:
            bonus = (qn_bthd * kn_bthd * self.r_k.float().view(1, 1, H, Dh)).sum(dim=-1, keepdim=True) * vn_bthd
            y = y + bonus

        yn = self.head_norm(y).reshape(B, T, D).to(h1.dtype)
        y_gated = yn * gp
        out = self.o_proj(y_gated)
        return out, v_first_out

    @torch.no_grad()
    def step(
        self,
        h1: torch.Tensor,                  # [B, D]
        state: dict[str, torch.Tensor],
        reset: Optional[torch.Tensor],     # [B] bool
        v_first: Optional[torch.Tensor],   # [B, D]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, D = h1.shape
        H, Dh = self.n_heads, self.head_dim

        qp = self.q_proj(h1)
        kp = self.k_proj(h1)
        ap = self.a_proj(h1)
        vp = self.v_proj(h1)
        g_raw = self.g_proj(h1)
        gp = torch.sigmoid(g_raw) if self.out_gate == "sigmoid" else F.silu(g_raw)

        qc, state["cq"] = self.conv_q.step(qp, state["cq"], reset)
        kc, state["ck"] = self.conv_k.step(kp, state["ck"], reset)
        ac, state["ca"] = self.conv_a.step(ap, state["ca"], reset)
        vc, state["cv"] = self.conv_v.step(vp, state["cv"], reset)
        if self.conv_act == "silu":
            qc, kc, ac, vc = F.silu(qc), F.silu(kc), F.silu(ac), F.silu(vc)
        elif self.conv_act == "linear_qka":
            vc = F.silu(vc)

        if not self.has_vres or v_first is None or self.vres_gate is None:
            v_first_out = vc
            v_flat = vc
        else:
            alpha = torch.sigmoid(self.vres_gate(h1))
            v_flat = vc + alpha * (v_first - vc)
            v_first_out = v_first

        avec = kc + self.a_scale.to(kc.dtype).unsqueeze(0) * ac

        def l2_h(t: torch.Tensor) -> torch.Tensor:
            th = t.float().view(B, H, Dh)
            return th * torch.rsqrt(th.pow(2).sum(dim=-1, keepdim=True) + 1e-6)

        qn = l2_h(qc)
        kn = l2_h(kc)
        an = l2_h(avec)
        vn = v_flat.float().view(B, H, Dh)

        gamma = torch.sigmoid(self.gamma_up(F.silu(self.gamma_down(h1))).float()).view(B, H, Dh)
        be = (2.0 * torch.sigmoid(self.beta_e_proj(h1).float())).unsqueeze(-1)
        bw = (2.0 * torch.sigmoid(self.beta_w_proj(h1).float())).unsqueeze(-1)

        S = state["S"]  # [B, H, Dh, Dh] FP32
        if reset is not None:
            S = torch.where(reset.view(B, 1, 1, 1), torch.zeros_like(S), S)
        if self.use_rope_state and self.theta_base is not None and self.theta_down is not None and self.theta_up is not None:
            Hr = self.rope_rot_heads
            raw_th = self.theta_base.float().unsqueeze(0) + self.theta_up(F.silu(self.theta_down(h1))).float().view(B, Hr, Dh // 2)
            th_rot = math.pi * torch.tanh(raw_th / math.pi)
            if Hr < H:
                if self.rope_state_mode == "interleaved":
                    z = torch.zeros_like(th_rot)
                    tht = torch.stack([th_rot, z], dim=2).reshape(B, 2 * Hr, Dh // 2)
                    if 2 * Hr < H:
                        tht = torch.cat([tht, torch.zeros(B, H - 2 * Hr, Dh // 2, device=h1.device, dtype=torch.float32)], dim=1)
                else:
                    tht = torch.cat([th_rot, torch.zeros(B, H - Hr, Dh // 2, device=h1.device, dtype=torch.float32)], dim=1)
            else:
                tht = th_rot
            ct = torch.cos(tht).unsqueeze(-1)
            st = torch.sin(tht).unsqueeze(-1)
            s_even = S[:, :, 0::2, :]
            s_odd = S[:, :, 1::2, :]
            S_rot = torch.stack([ct * s_even - st * s_odd, st * s_even + ct * s_odd], dim=-2).reshape(B, H, Dh, Dh)
            S_dec = S_rot * gamma.unsqueeze(-1)
        else:
            S_dec = S * gamma.unsqueeze(-1)
        pred = torch.einsum("bhr,bhrj->bhj", an, S_dec)
        S = S_dec - (be * an).unsqueeze(-1) * pred.unsqueeze(-2) + (bw * kn).unsqueeze(-1) * vn.unsqueeze(-2)
        state["S"] = S
        y = torch.einsum("bhr,bhrj->bhj", qn, S)
        if self.ttt_chunk_size > 0:
            assert self.W1_init is not None and self.W2_init is not None
            assert self.ttt_lr_proj is not None and self.ttt_wd_proj is not None
            assert self.ttt_mom_proj is not None and self.mem_mix_proj is not None
            lact_muon = (self.ttt_mode == "lact_core")
            W1_0 = self.W1_init.float().unsqueeze(0).expand(B, -1, -1, -1)
            W2_0 = self.W2_init.float().unsqueeze(0).expand(B, -1, -1, -1)
            if reset is not None:
                rm = reset.view(B, 1, 1, 1)
                state["W1"] = torch.where(rm, W1_0, state["W1"])
                state["W2"] = torch.where(rm, W2_0, state["W2"])
                state["M1"] = torch.where(rm, torch.zeros_like(state["M1"]), state["M1"])
                state["M2"] = torch.where(rm, torch.zeros_like(state["M2"]), state["M2"])
            y_mlp = self._ttt_mlp_read_batch(qn.unsqueeze(2), state["W1"], state["W2"], use_bf16_mm=lact_muon).squeeze(2)
            lrt = 0.35 * torch.sigmoid(self.ttt_lr_proj(h1).float())
            wdt = 0.99 * torch.sigmoid(self.ttt_wd_proj(h1).float())
            momt = 0.65 * torch.sigmoid(self.ttt_mom_proj(h1).float())
            mix = torch.sigmoid(self.mem_mix_proj(h1).float()).unsqueeze(-1)
            rst_b = reset if reset is not None else torch.zeros(B, device=h1.device, dtype=torch.bool)
            buf = state["ttt_buf"]
            buf.append((kn, vn, lrt, wdt, momt, rst_b))
            if len(buf) == self.ttt_chunk_size:
                k_c = torch.stack([it[0] for it in buf], dim=2)
                v_c = torch.stack([it[1] for it in buf], dim=2)
                lr_c = torch.stack([it[2] for it in buf], dim=2)
                wd_c = torch.stack([it[3] for it in buf], dim=2)
                mom_c = torch.stack([it[4] for it in buf], dim=2)
                rst_c = torch.stack([it[5] for it in buf], dim=1)
                if bool(rst_c.any().item()):
                    C = self.ttt_chunk_size
                    idx = torch.arange(C, device=h1.device).view(1, C)
                    last_r = torch.where(rst_c, idx, torch.zeros_like(idx)).amax(dim=1, keepdim=True)
                    valid = (idx >= last_r).float().unsqueeze(1)
                    lr_c = lr_c * valid
                    v_cnt = valid.sum(dim=-1).clamp_min(1.0)
                    wd_m = (wd_c * valid).sum(dim=-1) / v_cnt
                    mom_m = (mom_c * valid).sum(dim=-1) / v_cnt
                else:
                    wd_m = wd_c.mean(dim=-1)
                    mom_m = mom_c.mean(dim=-1)
                state["W1"], state["W2"], state["M1"], state["M2"] = self._ttt_mlp_update_chunk(
                    k_c, v_c, lr_c, wd_m, mom_m, state["W1"], state["W2"], state["M1"], state["M2"], W1_0, W2_0, lact_muon=lact_muon
                )
                buf.clear()
            y = (1.0 - mix) * y + mix * y_mlp
        if self.r_k is not None:
            bonus = (qn * kn * self.r_k.float().unsqueeze(0)).sum(dim=-1, keepdim=True) * vn
            y = y + bonus
        yn = self.head_norm(y).reshape(B, D).to(h1.dtype)
        out = self.o_proj(yn * gp)
        return out, v_first_out


class DiceZeroBlock(nn.Module):
    def __init__(self, cfg: DiceZeroConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.mhc_streams = int(cfg.mhc_streams)
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.cell = GenDeltaVFirstCell(cfg, layer_idx)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        if cfg.moe_num_experts >= 2:
            self.ffn: nn.Module = DeepSeekSparseMoE(
                d_model=cfg.d_model,
                n_experts=cfg.moe_num_experts,
                top_k=cfg.moe_top_k,
                d_ff_shared=cfg.moe_shared_d_ff,
                d_ff_routed=cfg.moe_routed_d_ff,
                bias_lr=cfg.moe_bias_lr,
                ffn_act=cfg.ffn_act,
            )
        else:
            self.ffn = SwiGLUFFN(cfg.d_model, cfg.d_ff, ffn_act=cfg.ffn_act)

        if self.mhc_streams > 1:
            self.mhc1: Optional[ManifoldHyperConnect] = ManifoldHyperConnect(cfg.d_model, self.mhc_streams, eps=cfg.rms_norm_eps)
            self.mhc2: Optional[ManifoldHyperConnect] = ManifoldHyperConnect(cfg.d_model, self.mhc_streams, eps=cfg.rms_norm_eps)
        else:
            self.mhc1 = None
            self.mhc2 = None

        is_core = (cfg.loop_iters > 1) and (cfg.loop_prelude_layers <= layer_idx < cfg.n_layers - cfg.loop_coda_layers)
        self.has_loop_film = bool(cfg.loop_block_film and is_core)
        if self.has_loop_film:
            self.loop_scale1: Optional[nn.Parameter] = nn.Parameter(torch.zeros(cfg.loop_max_iters, cfg.d_model))
            self.loop_scale2: Optional[nn.Parameter] = nn.Parameter(torch.zeros(cfg.loop_max_iters, cfg.d_model))
            self.loop_gate1: Optional[nn.Parameter] = nn.Parameter(torch.zeros(cfg.loop_max_iters, cfg.d_model))
            self.loop_gate2: Optional[nn.Parameter] = nn.Parameter(torch.zeros(cfg.loop_max_iters, cfg.d_model))
        else:
            self.loop_scale1 = None
            self.loop_scale2 = None
            self.loop_gate1 = None
            self.loop_gate2 = None

    def forward(
        self,
        x: torch.Tensor,
        doc_ids: Optional[torch.Tensor] = None,
        reset_mask: Optional[torch.Tensor] = None,
        v_first: Optional[torch.Tensor] = None,
        backend: Optional[str] = None,
        conv_masks: Optional[tuple[torch.Tensor, ...]] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        loop_idx: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        use_film = self.has_loop_film and loop_idx >= 0
        eidx = min(loop_idx, self.loop_scale1.size(0) - 1) if (use_film and self.loop_scale1 is not None) else 0

        if self.mhc1 is not None:
            h_in1, hr1, hp1 = self.mhc1.pre_mix(x)
        else:
            h_in1 = x
        h1 = self.norm1(h_in1)
        if use_film and self.loop_scale1 is not None:
            h1 = h1 * (1.0 + self.loop_scale1[eidx].to(h1.dtype).view(1, 1, -1))
        rec_out, v_first_out = self.cell(
            h1, doc_ids=doc_ids, reset_mask=reset_mask, v_first=v_first,
            backend=backend, conv_masks=conv_masks, cu_seqlens=cu_seqlens,
        )
        if use_film and self.loop_gate1 is not None:
            rec_out = rec_out * (1.0 + self.loop_gate1[eidx].to(rec_out.dtype).view(1, 1, -1))
        if self.mhc1 is not None:
            x = self.mhc1.post_mix(x, rec_out, hr1, hp1)
        else:
            x = x + rec_out

        if self.mhc2 is not None:
            h_in2, hr2, hp2 = self.mhc2.pre_mix(x)
        else:
            h_in2 = x
        h2 = self.norm2(h_in2)
        if use_film and self.loop_scale2 is not None:
            h2 = h2 * (1.0 + self.loop_scale2[eidx].to(h2.dtype).view(1, 1, -1))
        ffn_out = self.ffn(h2)
        if use_film and self.loop_gate2 is not None:
            ffn_out = ffn_out * (1.0 + self.loop_gate2[eidx].to(ffn_out.dtype).view(1, 1, -1))
        if self.mhc2 is not None:
            x = self.mhc2.post_mix(x, ffn_out, hr2, hp2)
        else:
            x = x + ffn_out
        return x, v_first_out

    @torch.no_grad()
    def step(
        self,
        x: torch.Tensor,
        state: dict[str, torch.Tensor],
        reset: Optional[torch.Tensor],
        v_first: Optional[torch.Tensor],
        loop_idx: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        use_film = self.has_loop_film and loop_idx >= 0
        eidx = min(loop_idx, self.loop_scale1.size(0) - 1) if (use_film and self.loop_scale1 is not None) else 0

        if self.mhc1 is not None:
            h_in1, hr1, hp1 = self.mhc1.pre_mix(x)
        else:
            h_in1 = x
        h1 = self.norm1(h_in1)
        if use_film and self.loop_scale1 is not None:
            h1 = h1 * (1.0 + self.loop_scale1[eidx].to(h1.dtype).unsqueeze(0))
        rec_out, v_first_out = self.cell.step(h1, state, reset, v_first)
        if use_film and self.loop_gate1 is not None:
            rec_out = rec_out * (1.0 + self.loop_gate1[eidx].to(rec_out.dtype).unsqueeze(0))
        if self.mhc1 is not None:
            x = self.mhc1.post_mix(x, rec_out, hr1, hp1)
        else:
            x = x + rec_out

        if self.mhc2 is not None:
            h_in2, hr2, hp2 = self.mhc2.pre_mix(x)
        else:
            h_in2 = x
        h2 = self.norm2(h_in2)
        if use_film and self.loop_scale2 is not None:
            h2 = h2 * (1.0 + self.loop_scale2[eidx].to(h2.dtype).unsqueeze(0))
        ffn_out = self.ffn(h2)
        if use_film and self.loop_gate2 is not None:
            ffn_out = ffn_out * (1.0 + self.loop_gate2[eidx].to(ffn_out.dtype).unsqueeze(0))
        if self.mhc2 is not None:
            x = self.mhc2.post_mix(x, ffn_out, hr2, hp2)
        else:
            x = x + ffn_out
        return x, v_first_out


class MTPHead(nn.Module):
    """DeepSeek-V3 Training-Only Multi-Token Prediction Head (predicts t+2; discarded at export!)."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.norm_h = RMSNorm(d_model, eps=eps)
        self.norm_e = RMSNorm(d_model, eps=eps)
        self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm_ffn = RMSNorm(d_model, eps=eps)
        self.ffn = SwiGLUFFN(d_model, d_model * 2)
        self.norm_out = RMSNorm(d_model, eps=eps)

    def forward(self, h_norm: torch.Tensor, next_emb: torch.Tensor) -> torch.Tensor:
        # h_norm: [B, T-1, D], next_emb: [B, T-1, D]
        z = self.proj(torch.cat([self.norm_h(h_norm), self.norm_e(next_emb)], dim=-1))
        z = z + self.ffn(self.norm_ffn(z))
        return self.norm_out(z)


class DiceZeroModel(nn.Module):
    """Full Dice-Zero Pure-RNN with SparseMoE + Design-A Looped Depth + MTP."""

    def __init__(self, cfg: DiceZeroConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([DiceZeroBlock(cfg, i) for i in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        if cfg.tie_weights:
            self.lm_head: Optional[nn.Linear] = None
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Design-A Looped Depth (matches src/model.cpp::apply_loop_inject bit-for-bit!)
        self.is_looped = cfg.loop_iters > 1
        self.p_end = cfg.loop_prelude_layers if self.is_looped else 0
        self.c_start = (cfg.n_layers - cfg.loop_coda_layers) if self.is_looped else cfg.n_layers
        if self.is_looped:
            assert 0 < self.p_end < self.c_start < cfg.n_layers, "Need >=1 prelude, >=1 core, >=1 coda layer"
            self.loop_step_emb = nn.Embedding(cfg.loop_max_iters, cfg.d_model)
            self.loop_state_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
            self.loop_pre_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
            if cfg.loop_inject_mode in ("gated", "residual", "residual_adaln"):
                self.loop_inject_gate = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
                self.loop_adapter = None
            elif cfg.loop_inject_mode == "adapter":
                self.loop_inject_gate = None
                self.loop_adapter = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
            else:
                self.loop_inject_gate = None
                self.loop_adapter = None
            if cfg.loop_inject_mode == "residual_adaln":
                self.loop_step_scale: Optional[nn.Parameter] = nn.Parameter(
                    torch.zeros(cfg.loop_max_iters, cfg.d_model)
                )
            else:
                self.loop_step_scale = None
            if cfg.depth_attn_res in ("loop", "kimi"):
                self.depth_norm: Optional[RMSNorm] = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
                self.depth_loop_q: Optional[nn.Parameter] = nn.Parameter(torch.zeros(cfg.loop_max_iters, cfg.d_model))
                self.depth_coda_q: Optional[nn.Parameter] = nn.Parameter(torch.zeros(cfg.d_model))
                self.depth_coda_latest_bias: Optional[nn.Parameter] = nn.Parameter(torch.tensor(2.0))
            else:
                self.depth_norm = None
                self.depth_loop_q = None
                self.depth_coda_q = None
                self.depth_coda_latest_bias = None
        else:
            self.loop_step_scale = None
            self.depth_norm = None
            self.depth_loop_q = None
            self.depth_coda_q = None
            self.depth_coda_latest_bias = None

        self.mtp_head = MTPHead(cfg.d_model, eps=cfg.rms_norm_eps) if cfg.use_mtp else None
        extra_mtp = max(0, cfg.mtp_depth - 1) if cfg.use_mtp else 0
        self.mtp_extra_heads = nn.ModuleList(
            [MTPHead(cfg.d_model, eps=cfg.rms_norm_eps) for _ in range(extra_mtp)]
        )
        self._resolved_backend: Optional[str] = None
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        n_eff = self.effective_layers()
        resid_scale = 1.0 / math.sqrt(2.0 * max(1, n_eff))
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)
        for blk in self.blocks:
            for name, m in blk.named_modules():
                if isinstance(m, nn.Linear):
                    s = std * resid_scale if (name.endswith("o_proj") or name.endswith("w_down")) else std
                    nn.init.normal_(m.weight, mean=0.0, std=s)
                    if m.bias is not None and "gamma_up" not in name and "beta_" not in name and "vres_gate" not in name:
                        nn.init.zeros_(m.bias)
            if isinstance(blk.ffn, DeepSeekSparseMoE):
                nn.init.normal_(blk.ffn.routed_w_gate_up, mean=0.0, std=std)
                nn.init.normal_(blk.ffn.routed_w_down, mean=0.0, std=std * resid_scale)
            blk.cell._init_weights()
            if blk.mhc1 is not None:
                blk.mhc1._init_weights()
            if blk.mhc2 is not None:
                blk.mhc2._init_weights()
            if blk.has_loop_film:
                nn.init.zeros_(blk.loop_scale1)
                nn.init.zeros_(blk.loop_scale2)
                nn.init.zeros_(blk.loop_gate1)
                nn.init.zeros_(blk.loop_gate2)
        if self.is_looped:
            is_res = self.cfg.loop_inject_mode in ("residual", "residual_adaln")
            nn.init.normal_(self.loop_step_emb.weight, mean=0.0, std=(0.05 if is_res else 0.01))
            if self.loop_step_scale is not None:
                nn.init.zeros_(self.loop_step_scale)
            if self.loop_inject_gate is not None:
                nn.init.normal_(self.loop_inject_gate.weight, mean=0.0, std=0.02)
                nn.init.constant_(self.loop_inject_gate.bias, -2.0 if is_res else -1.0)
            if self.loop_adapter is not None:
                nn.init.normal_(self.loop_adapter.weight, mean=0.0, std=std)
            if self.depth_loop_q is not None:
                nn.init.zeros_(self.depth_loop_q)
            if self.depth_coda_q is not None:
                nn.init.zeros_(self.depth_coda_q)
            if self.depth_coda_latest_bias is not None:
                self.depth_coda_latest_bias.data.fill_(2.0 if self.cfg.depth_attn_res == "loop" else 0.0)
        for mh in ([self.mtp_head] if self.mtp_head is not None else []) + list(self.mtp_extra_heads):
            nn.init.normal_(mh.proj.weight, mean=0.0, std=std)
            nn.init.normal_(mh.ffn.w_gate_up.weight, mean=0.0, std=std)
            nn.init.normal_(mh.ffn.w_down.weight, mean=0.0, std=std * resid_scale)

    def compile_blocks(self, mode: str = "default", dynamic: bool = False) -> None:
        """In-place torch.compile of physical blocks (preserves clean state_dict() keys without _orig_mod.)."""
        try:
            import torch._dynamo as _dynamo
            _dynamo.config.cache_size_limit = max(32, int(_dynamo.config.cache_size_limit))
        except Exception:
            pass
        dev = self.tok_emb.weight.device
        if dev.type == "cuda":
            _get_grouped_mm_mode(dev, torch.float16)
            _get_grouped_mm_mode(dev, torch.bfloat16)
        for blk in self.blocks:
            blk.compile(mode=mode, dynamic=dynamic)

    def lm_head_weight(self) -> torch.Tensor:
        return self.tok_emb.weight if self.lm_head is None else self.lm_head.weight

    def effective_layers(self, num_loops: int = 0) -> int:
        if not self.is_looped:
            return self.cfg.n_layers
        R = num_loops if num_loops > 0 else self.cfg.loop_iters
        return self.p_end + R * (self.c_start - self.p_end) + (self.cfg.n_layers - self.c_start)

    def param_counts(self, num_loops: int = 1) -> dict[str, int]:
        def _is_mtp(n: str) -> bool:
            return n.startswith("mtp_head.") or n.startswith("mtp_extra_heads.")
        total = sum(p.numel() for n, p in self.named_parameters() if not _is_mtp(n))
        mtp = sum(p.numel() for n, p in self.named_parameters() if _is_mtp(n))
        # Active per token at R=num_loops
        emb = self.tok_emb.weight.numel() + (0 if self.lm_head is None else self.lm_head.weight.numel())
        def blk_active(blk: DiceZeroBlock) -> int:
            cell_p = sum(p.numel() for p in blk.cell.parameters()) + blk.norm1.weight.numel() + blk.norm2.weight.numel()
            if isinstance(blk.ffn, DeepSeekSparseMoE):
                sh = sum(p.numel() for p in blk.ffn.shared_expert.parameters()) + blk.ffn.router.weight.numel()
                routed_per = (blk.ffn.routed_w_gate_up.numel() + blk.ffn.routed_w_down.numel()) // blk.ffn.n_experts
                ffn_a = sh + blk.ffn.top_k * routed_per
            else:
                ffn_a = sum(p.numel() for p in blk.ffn.parameters())
            return cell_p + ffn_a
        if not self.is_looped:
            act = emb + sum(blk_active(b) for b in self.blocks)
        else:
            R = max(1, num_loops)
            pre = sum(blk_active(self.blocks[i]) for i in range(self.p_end))
            core = sum(blk_active(self.blocks[i]) for i in range(self.p_end, self.c_start))
            coda = sum(blk_active(self.blocks[i]) for i in range(self.c_start, self.cfg.n_layers))
            act = emb + pre + R * core + coda
        return {"total": total, "active": act, "mtp": mtp}

    def state_memory_mb(self, num_loops: int = 0) -> float:
        D = self.cfg.d_model
        H = self.cfg.n_heads
        Dh = D // H
        per_layer_floats = H * Dh * Dh + 4 * D * (self.cfg.conv_kernel - 1)
        eff = self.effective_layers(num_loops)
        return (eff * per_layer_floats * 4.0) / (1024.0 * 1024.0)

    def _compute_doc_masks(self, x_ids: torch.Tensor, isolate_docs: bool) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not isolate_docs:
            return None, None
        is_eos = (x_ids == self.cfg.eos_id)
        # Reset happens on the token IMMEDIATELY AFTER eos_id (matches src/model.cpp: st.prev_eos!)
        reset_mask = F.pad(is_eos[:, :-1], (1, 0), value=False)
        doc_ids = reset_mask.long().cumsum(dim=-1)
        return doc_ids, reset_mask

    def compute_mtp_loss(
        self,
        h: torch.Tensor,
        x_ids: torch.Tensor,
        y_ids: torch.Tensor,
        chunk_tokens: int = 2048,
        z_loss_weight: float = 1e-4,
    ) -> Optional[torch.Tensor]:
        """Chained Multi-Token Prediction (MTP-2 when mtp_depth=1, MTP-4 when mtp_depth=3) with strict EOS masking."""
        if not self.cfg.use_mtp or self.cfg.mtp_weight <= 0.0 or self.mtp_head is None:
            return None
        from training_zero.optim import chunked_ce_zloss

        heads = [self.mtp_head, *list(self.mtp_extra_heads)]
        T = x_ids.size(1)
        # Geometric depth weights normalized to sum to cfg.mtp_weight (exact match to v1 when depth==1!)
        raw_w = [0.7 ** k for k in range(len(heads))]
        w_sum = sum(raw_w)
        weights = [self.cfg.mtp_weight * (w / w_sum) for w in raw_w]

        h_cur = h
        eos_any = (x_ids == self.cfg.eos_id)
        tot_loss: Optional[torch.Tensor] = None
        lm_w = self.lm_head_weight()

        for k, (mh, wk) in enumerate(zip(heads, weights)):
            shift = k + 1
            if T <= shift:
                break
            # Mask whenever any token in the prediction span [t .. t+shift] is EOS
            eos_span = eos_any[:, :-1] | (x_ids[:, shift:] == self.cfg.eos_id)
            eos_any = eos_span
            h_cur = mh(h_cur[:, :-1, :], self.tok_emb(x_ids[:, shift:]))
            y_k = y_ids[:, shift:].masked_fill(eos_span, -100)
            if bool((y_k != -100).any().item()):
                lk, _ = chunked_ce_zloss(h_cur, lm_w, y_k, chunk_tokens=chunk_tokens, z_loss_weight=z_loss_weight)
                tot_loss = (wk * lk) if tot_loss is None else (tot_loss + wk * lk)
        return tot_loss

    def _depth_attn_pool(
        self,
        bank: list[torch.Tensor],
        q_vec: torch.Tensor,
        latest_bias: Optional[torch.Tensor] = None,
        return_normed: bool = False,
    ) -> torch.Tensor:
        """100% Pure-RNN Depth-Only Attention Residual (Kimi AttnRes across M<=8 depth checkpoints of SAME token!)."""
        assert self.depth_norm is not None
        V = torch.stack(bank, dim=-2)               # [..., M, D]
        K = self.depth_norm(V).float()              # [..., M, D] FP32
        logits = torch.einsum("...md,d->...m", K, q_vec.float())  # [..., M]
        if latest_bias is not None:
            M = len(bank)
            b_mask = torch.zeros(M, device=logits.device, dtype=torch.float32)
            b_mask[-1] = 1.0
            logits = logits + latest_bias.float() * b_mask
        alpha = torch.softmax(logits, dim=-1)       # [..., M] FP32
        src = K if return_normed else V.float()
        return torch.einsum("...m,...md->...d", alpha, src).to(V.dtype)

    def _apply_loop_inject(
        self,
        x: torch.Tensor,
        x_pre_norm: Optional[torch.Tensor],
        loop_idx: int,
        depth_bank: Optional[list[torch.Tensor]] = None,
    ) -> torch.Tensor:
        eidx = min(loop_idx, self.cfg.loop_max_iters - 1)
        shape = (1,) * (x.ndim - 1) + (-1,)
        step_e = self.loop_step_emb.weight[eidx].to(x.dtype).view(*shape)
        if self.cfg.depth_attn_res == "kimi" and depth_bank is not None and self.depth_loop_q is not None:
            if loop_idx == 0:
                return x + step_e
            # Exact Kimi Block-AttnRes over all prior depth checkpoints + step embedding!
            h_in = self._depth_attn_pool(depth_bank, self.depth_loop_q[eidx], latest_bias=None, return_normed=False)
            return h_in + step_e
        if self.cfg.depth_attn_res == "loop" and depth_bank is not None and self.depth_loop_q is not None and self.loop_inject_gate is not None:
            if loop_idx == 0:
                return x + step_e
            # Residual-anchored Loop-Depth AttnRes: replaces static x_pre_norm with dynamic depth-routed context!
            xn = self.loop_state_norm(x)
            h_ctx = self._depth_attn_pool(depth_bank, self.depth_loop_q[eidx], latest_bias=None, return_normed=True)
            g = torch.sigmoid(self.loop_inject_gate(xn + step_e))
            return x + g * h_ctx + step_e
        mode = self.cfg.loop_inject_mode
        if mode == "residual_adaln" and self.loop_step_scale is not None:
            scale_e = self.loop_step_scale[eidx].to(x.dtype).view(*shape)
            if loop_idx == 0:
                return x * (1.0 + scale_e) + step_e
            xn = self.loop_state_norm(x)
            assert self.loop_inject_gate is not None and x_pre_norm is not None
            g = torch.sigmoid(self.loop_inject_gate(xn + step_e))
            return x * (1.0 + scale_e) + g * x_pre_norm + step_e
        if mode == "residual" and self.loop_inject_gate is not None:
            if loop_idx == 0:
                return x + step_e
            xn = self.loop_state_norm(x)
            assert x_pre_norm is not None
            g = torch.sigmoid(self.loop_inject_gate(xn + step_e))
            return x + g * x_pre_norm + step_e
        if loop_idx == 0:
            return x + step_e
        xn = self.loop_state_norm(x)
        if mode == "gated" and self.loop_inject_gate is not None:
            a = torch.sigmoid(self.loop_inject_gate(xn))
            assert x_pre_norm is not None
            return (1.0 - a) * xn + a * x_pre_norm + step_e
        if mode == "adapter" and self.loop_adapter is not None:
            assert x_pre_norm is not None
            return self.loop_adapter(torch.cat([xn, x_pre_norm], dim=-1)) + step_e
        return xn + step_e

    def _run_block(
        self,
        blk: DiceZeroBlock,
        x: torch.Tensor,
        doc_ids: Optional[torch.Tensor],
        reset_mask: Optional[torch.Tensor],
        v_first: Optional[torch.Tensor],
        bk: str,
        conv_masks: Optional[tuple[torch.Tensor, ...]] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        loop_idx: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.grad_checkpointing and self.training and torch.is_grad_enabled():
            return _grad_ckpt(
                lambda _x, _vf: blk(
                    _x, doc_ids=doc_ids, reset_mask=reset_mask, v_first=_vf,
                    backend=bk, conv_masks=conv_masks, cu_seqlens=cu_seqlens, loop_idx=loop_idx,
                ),
                x,
                v_first,
                use_reentrant=False,
            )
        return blk(
            x, doc_ids=doc_ids, reset_mask=reset_mask, v_first=v_first,
            backend=bk, conv_masks=conv_masks, cu_seqlens=cu_seqlens, loop_idx=loop_idx,
        )

    def forward_hidden(
        self,
        x_ids: torch.Tensor,
        isolate_docs: bool = True,
        num_loops: int = 0,
        return_inter_hidden: bool = False,
        loop_bptt: Optional[int] = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run Pure-RNN backbone and return final RMSNormed hidden state [B, T, D]
        plus optional Ouro intermediate loop hidden states."""
        if self._resolved_backend is None:
            self._resolved_backend = resolve_backend(self.cfg.kernel_backend)
        bk = self._resolved_backend

        doc_ids, reset_mask = self._compute_doc_masks(x_ids, isolate_docs)
        conv_masks = _precompute_conv_masks(doc_ids, self.cfg.conv_kernel)
        cu_seqlens = precompute_fla_cu_seqlens(reset_mask) if bk == "fla_dplr" else None
        # When FLA uses precomputed cu_seqlens (or None when no resets), skip per-layer reset_mask sync!
        blk_reset = None if bk == "fla_dplr" else reset_mask

        x = self.tok_emb(x_ids)
        if self.cfg.mhc_streams > 1:
            x = x.unsqueeze(-2).expand(-1, -1, self.cfg.mhc_streams, -1).contiguous()
        v_first: Optional[torch.Tensor] = None
        inter_h: list[torch.Tensor] = []

        if not self.is_looped:
            for blk in self.blocks:
                x, v_first = self._run_block(blk, x, doc_ids, blk_reset, v_first, bk, conv_masks, cu_seqlens)
            if self.cfg.mhc_streams > 1:
                x = x.mean(dim=-2)
            return self.norm_f(x), inter_h

        R = num_loops if num_loops > 0 else self.cfg.loop_iters
        tbptt = self.cfg.loop_bptt if loop_bptt is None else loop_bptt
        cutoff = (R - tbptt) if (self.training and tbptt > 0 and R > tbptt) else 0
        use_dres = self.cfg.depth_attn_res in ("loop", "kimi")
        depth_bank: Optional[list[torch.Tensor]] = [x] if use_dres else None

        for i in range(self.p_end):
            x, v_first = self._run_block(self.blocks[i], x, doc_ids, blk_reset, v_first, bk, conv_masks, cu_seqlens)

        if depth_bank is not None:
            depth_bank.append(x)
        x_pre_norm = self.loop_pre_norm(x) if self.cfg.loop_inject_mode != "none" else None

        for r in range(R):
            is_trunc = (r < cutoff)
            if is_trunc and not return_inter_hidden:
                # True Huginn TBPTT: early non-supervised loops run under no_grad (saves fwd VRAM + bwd FLOPs!)
                with torch.no_grad():
                    x = self._apply_loop_inject(x, x_pre_norm, r, depth_bank=depth_bank)
                    vf_r = v_first
                    for i in range(self.p_end, self.c_start):
                        x, vf_r = self._run_block(
                            self.blocks[i], x, doc_ids, blk_reset, vf_r, bk, conv_masks, cu_seqlens, loop_idx=r
                        )
            else:
                # Active grad loop (either within last tbptt window, OR early loop supervised by Ouro inter_h!)
                x = self._apply_loop_inject(x, x_pre_norm, r, depth_bank=depth_bank)
                vf_r = v_first
                for i in range(self.p_end, self.c_start):
                    x, vf_r = self._run_block(
                        self.blocks[i], x, doc_ids, blk_reset, vf_r, bk, conv_masks, cu_seqlens, loop_idx=r
                    )

                if return_inter_hidden and r < R - 1:
                    # Ouro intermediate loop supervision through coda!
                    xc = x
                    vfc = vf_r
                    for i in range(self.c_start, self.cfg.n_layers):
                        xc, vfc = self._run_block(
                            self.blocks[i], xc, doc_ids, blk_reset, vfc, bk, conv_masks, cu_seqlens
                        )
                    if self.cfg.mhc_streams > 1:
                        xc = xc.mean(dim=-2)
                    inter_h.append(self.norm_f(xc))

                if is_trunc:
                    # Detach state exiting early loop so main loss backprops strictly through last tbptt loops,
                    # while Ouro inter_h[r] retains full Prelude -> Core(r) -> Coda gradient!
                    x = x.detach()
            if depth_bank is not None:
                depth_bank.append(x)

        if depth_bank is not None and self.depth_coda_q is not None:
            x = self._depth_attn_pool(depth_bank, self.depth_coda_q, latest_bias=self.depth_coda_latest_bias, return_normed=False)

        for i in range(self.c_start, self.cfg.n_layers):
            x, v_first = self._run_block(self.blocks[i], x, doc_ids, blk_reset, v_first, bk, conv_masks, cu_seqlens)

        if self.cfg.mhc_streams > 1:
            x = x.mean(dim=-2)
        return self.norm_f(x), inter_h

    def forward(
        self,
        x_ids: torch.Tensor,
        isolate_docs: bool = True,
        num_loops: int = 0,
    ) -> torch.Tensor:
        h, _ = self.forward_hidden(x_ids, isolate_docs=isolate_docs, num_loops=num_loops)
        return F.linear(h, self.lm_head_weight().to(h.dtype))

    @torch.no_grad()
    def reset_moe_counts(self) -> None:
        for blk in self.blocks:
            if isinstance(blk.ffn, DeepSeekSparseMoE):
                blk.ffn.reset_counts()

    @torch.no_grad()
    def update_moe_biases(self) -> dict[str, float]:
        biases = []
        for blk in self.blocks:
            if isinstance(blk.ffn, DeepSeekSparseMoE):
                blk.ffn.update_router_bias()
                biases.append(blk.ffn.router_bias)
        if not biases:
            return {"router_bias_min": 0.0, "router_bias_max": 0.0}
        stacked = torch.stack(biases, dim=0)
        stats = torch.stack([stacked.min(), stacked.max()]).tolist()
        return {"router_bias_min": float(stats[0]), "router_bias_max": float(stats[1])}

    @torch.no_grad()
    def init_state(self, batch_size: int, device: torch.device, num_loops: int = 0) -> dict[str, Any]:
        eff = self.effective_layers(num_loops)
        D = self.cfg.d_model
        H = self.cfg.n_heads
        Dh = D // H
        km1 = self.cfg.conv_kernel - 1
        R_use = num_loops if num_loops > 0 else self.cfg.loop_iters
        # Map each effective state slot to its physical block index (needed to initialize TTT-MLP W1/W2!)
        if not self.is_looped:
            phys_ids = list(range(self.cfg.n_layers))
        else:
            phys_ids = (
                list(range(self.p_end))
                + list(range(self.p_end, self.c_start)) * R_use
                + list(range(self.c_start, self.cfg.n_layers))
            )
        layers = []
        for s_idx in range(eff):
            st_l: dict[str, Any] = {
                "cq": torch.zeros(batch_size, D, km1, device=device, dtype=torch.float32),
                "ck": torch.zeros(batch_size, D, km1, device=device, dtype=torch.float32),
                "ca": torch.zeros(batch_size, D, km1, device=device, dtype=torch.float32),
                "cv": torch.zeros(batch_size, D, km1, device=device, dtype=torch.float32),
                "S": torch.zeros(batch_size, H, Dh, Dh, device=device, dtype=torch.float32),
            }
            if self.blocks[phys_ids[s_idx]].cell.ttt_chunk_size > 0:
                cell = self.blocks[phys_ids[s_idx]].cell
                assert cell.W1_init is not None and cell.W2_init is not None
                st_l["W1"] = cell.W1_init.detach().float().to(device).unsqueeze(0).expand(batch_size, -1, -1, -1).clone()
                st_l["W2"] = cell.W2_init.detach().float().to(device).unsqueeze(0).expand(batch_size, -1, -1, -1).clone()
                st_l["M1"] = torch.zeros_like(st_l["W1"])
                st_l["M2"] = torch.zeros_like(st_l["W2"])
                st_l["ttt_buf"] = []
            layers.append(st_l)
        return {
            "layers": layers,
            "prev_eos": torch.zeros(batch_size, device=device, dtype=torch.bool),
            "num_loops": R_use,
        }

    @torch.no_grad()
    def step(
        self,
        token_ids: torch.Tensor,          # [B]
        state: dict[str, Any],
        isolate_docs: bool = True,
        num_loops: int = 0,
    ) -> torch.Tensor:
        """Exact O(1)-state single-token recurrent step matching src/model.cpp::step bit-for-bit!"""
        reset = state["prev_eos"] if isolate_docs else None
        x = self.tok_emb(token_ids)
        if self.cfg.mhc_streams > 1:
            x = x.unsqueeze(-2).expand(-1, self.cfg.mhc_streams, -1).contiguous()
        v_first: Optional[torch.Tensor] = None

        if not self.is_looped:
            for i, blk in enumerate(self.blocks):
                x, v_first = blk.step(x, state["layers"][i], reset, v_first)
        else:
            R = num_loops if num_loops > 0 else state["num_loops"]
            use_dres = self.cfg.depth_attn_res in ("loop", "kimi")
            depth_bank: Optional[list[torch.Tensor]] = [x] if use_dres else None
            slot = 0
            for i in range(self.p_end):
                x, v_first = self.blocks[i].step(x, state["layers"][slot], reset, v_first)
                slot += 1
            if depth_bank is not None:
                depth_bank.append(x)
            x_pre_norm = self.loop_pre_norm(x) if self.cfg.loop_inject_mode != "none" else None
            for r in range(R):
                # Bit-exact shared _apply_loop_inject (handles [B, D], mHC, and Depth-AttnRes!)
                x = self._apply_loop_inject(x, x_pre_norm, r, depth_bank=depth_bank)
                for i in range(self.p_end, self.c_start):
                    x, v_first = self.blocks[i].step(x, state["layers"][slot], reset, v_first, loop_idx=r)
                    slot += 1
                if depth_bank is not None:
                    depth_bank.append(x)
            if depth_bank is not None and self.depth_coda_q is not None:
                x = self._depth_attn_pool(depth_bank, self.depth_coda_q, latest_bias=self.depth_coda_latest_bias, return_normed=False)
            for i in range(self.c_start, self.cfg.n_layers):
                x, v_first = self.blocks[i].step(x, state["layers"][slot], reset, v_first)
                slot += 1

        state["prev_eos"] = (token_ids == self.cfg.eos_id)
        if self.cfg.mhc_streams > 1:
            x = x.mean(dim=-2)
        h = self.norm_f(x)
        return F.linear(h, self.lm_head_weight().to(h.dtype))
