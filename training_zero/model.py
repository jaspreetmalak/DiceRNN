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


class SwiGLUFFN(nn.Module):
    """Exact SwiGLU FFN matching src/model.cpp::swiglu_fwd & src/ops.c::dicernn_swiglu_mul."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.d_ff = d_ff
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = self.w_gate_up(x)
        g, u = gu.chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)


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
) -> torch.Tensor:
    """Single fused depthwise causal Conv1d + SiLU over [B, T, 4*D] (4x fewer launches, 100% bit-exact!)."""
    B, T, D4 = qkav.shape
    k = convs[0].k
    dtype = qkav.dtype
    w_all = torch.cat([c.weight for c in convs], dim=0).to(dtype)  # [4*D, 1, K]
    b_all = torch.cat([c.bias for c in convs], dim=0).to(dtype)    # [4*D]

    if doc_ids is None and conv_masks is None:
        xt = qkav.transpose(1, 2)  # [B, 4*D, T]
        xp = F.pad(xt, (k - 1, 0))
        out = F.conv1d(xp, w_all, b_all, groups=D4).transpose(1, 2)
        return F.silu(out)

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
    ):
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.d_ff_shared = d_ff_shared
        self.d_ff_routed = d_ff_routed
        self.bias_lr = bias_lr

        self.shared_expert = SwiGLUFFN(d_model, d_ff_shared)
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
            mid = F.silu(g) * u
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
            y_chunks.append(F.linear(F.silu(g) * u, w_dn_all[e]))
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
            mid = F.silu(g) * u                                       # [buf_rows, F_r]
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
        self.head_norm = RMSNorm(self.head_dim, eps=1e-6)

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
            gp = F.silu(qkavg[..., 4 * D :])
        else:
            qkav = torch.cat([self.q_proj(h1), self.k_proj(h1), self.a_proj(h1), self.v_proj(h1)], dim=-1)
            gp = F.silu(self.g_proj(h1))

        # Single fused doc-isolated Conv1d(k=4) + SiLU across Q, K, A, V (4x fewer kernel launches!)
        qkav_c = _fused_doc_isolated_conv_silu(
            qkav, (self.conv_q, self.conv_k, self.conv_a, self.conv_v), doc_ids=doc_ids, conv_masks=conv_masks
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

        bk = backend or self.backend
        if bk == "fla_dplr":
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

            y = gendelta_forward(qn, kn, an, vn, gamma, be, bw, reset_mask=reset_mask, backend=bk)
            y = y.transpose(1, 2).contiguous()                         # [B, T, H, Dh]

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
        gp = F.silu(self.g_proj(h1))

        qc, state["cq"] = self.conv_q.step(qp, state["cq"], reset)
        kc, state["ck"] = self.conv_k.step(kp, state["ck"], reset)
        ac, state["ca"] = self.conv_a.step(ap, state["ca"], reset)
        vc, state["cv"] = self.conv_v.step(vp, state["cv"], reset)
        qc, kc, ac, vc = F.silu(qc), F.silu(kc), F.silu(ac), F.silu(vc)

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
        S_dec = S * gamma.unsqueeze(-1)
        pred = torch.einsum("bhr,bhrj->bhj", an, S_dec)
        S = S_dec - (be * an).unsqueeze(-1) * pred.unsqueeze(-2) + (bw * kn).unsqueeze(-1) * vn.unsqueeze(-2)
        state["S"] = S
        y = torch.einsum("bhr,bhrj->bhj", qn, S)
        yn = self.head_norm(y).reshape(B, D).to(h1.dtype)
        out = self.o_proj(yn * gp)
        return out, v_first_out


class DiceZeroBlock(nn.Module):
    def __init__(self, cfg: DiceZeroConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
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
            )
        else:
            self.ffn = SwiGLUFFN(cfg.d_model, cfg.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        doc_ids: Optional[torch.Tensor] = None,
        reset_mask: Optional[torch.Tensor] = None,
        v_first: Optional[torch.Tensor] = None,
        backend: Optional[str] = None,
        conv_masks: Optional[tuple[torch.Tensor, ...]] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h1 = self.norm1(x)
        rec_out, v_first_out = self.cell(
            h1, doc_ids=doc_ids, reset_mask=reset_mask, v_first=v_first,
            backend=backend, conv_masks=conv_masks, cu_seqlens=cu_seqlens,
        )
        x = x + rec_out
        x = x + self.ffn(self.norm2(x))
        return x, v_first_out

    @torch.no_grad()
    def step(
        self,
        x: torch.Tensor,
        state: dict[str, torch.Tensor],
        reset: Optional[torch.Tensor],
        v_first: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h1 = self.norm1(x)
        rec_out, v_first_out = self.cell.step(h1, state, reset, v_first)
        x = x + rec_out
        x = x + self.ffn(self.norm2(x))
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
        else:
            self.loop_step_scale = None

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

    def _apply_loop_inject(self, x: torch.Tensor, x_pre_norm: Optional[torch.Tensor], loop_idx: int) -> torch.Tensor:
        eidx = min(loop_idx, self.cfg.loop_max_iters - 1)
        step_e = self.loop_step_emb.weight[eidx].to(x.dtype).view(1, 1, -1)
        mode = self.cfg.loop_inject_mode
        if mode == "residual_adaln" and self.loop_step_scale is not None:
            scale_e = self.loop_step_scale[eidx].to(x.dtype).view(1, 1, -1)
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.grad_checkpointing and self.training and torch.is_grad_enabled():
            return _grad_ckpt(
                lambda _x, _vf: blk(
                    _x, doc_ids=doc_ids, reset_mask=reset_mask, v_first=_vf,
                    backend=bk, conv_masks=conv_masks, cu_seqlens=cu_seqlens,
                ),
                x,
                v_first,
                use_reentrant=False,
            )
        return blk(
            x, doc_ids=doc_ids, reset_mask=reset_mask, v_first=v_first,
            backend=bk, conv_masks=conv_masks, cu_seqlens=cu_seqlens,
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
        v_first: Optional[torch.Tensor] = None
        inter_h: list[torch.Tensor] = []

        if not self.is_looped:
            for blk in self.blocks:
                x, v_first = self._run_block(blk, x, doc_ids, blk_reset, v_first, bk, conv_masks, cu_seqlens)
            return self.norm_f(x), inter_h

        R = num_loops if num_loops > 0 else self.cfg.loop_iters
        tbptt = self.cfg.loop_bptt if loop_bptt is None else loop_bptt
        cutoff = (R - tbptt) if (self.training and tbptt > 0 and R > tbptt) else 0

        for i in range(self.p_end):
            x, v_first = self._run_block(self.blocks[i], x, doc_ids, blk_reset, v_first, bk, conv_masks, cu_seqlens)

        x_pre_norm = self.loop_pre_norm(x) if self.cfg.loop_inject_mode != "none" else None

        for r in range(R):
            is_trunc = (r < cutoff)
            if is_trunc and not return_inter_hidden:
                # True Huginn TBPTT: early non-supervised loops run under no_grad (saves fwd VRAM + bwd FLOPs!)
                with torch.no_grad():
                    x = self._apply_loop_inject(x, x_pre_norm, r)
                    vf_r = v_first
                    for i in range(self.p_end, self.c_start):
                        x, vf_r = self._run_block(
                            self.blocks[i], x, doc_ids, blk_reset, vf_r, bk, conv_masks, cu_seqlens
                        )
            else:
                # Active grad loop (either within last tbptt window, OR early loop supervised by Ouro inter_h!)
                x = self._apply_loop_inject(x, x_pre_norm, r)
                vf_r = v_first
                for i in range(self.p_end, self.c_start):
                    x, vf_r = self._run_block(
                        self.blocks[i], x, doc_ids, blk_reset, vf_r, bk, conv_masks, cu_seqlens
                    )

                if return_inter_hidden and r < R - 1:
                    # Ouro intermediate loop supervision through coda!
                    xc = x
                    vfc = vf_r
                    for i in range(self.c_start, self.cfg.n_layers):
                        xc, vfc = self._run_block(
                            self.blocks[i], xc, doc_ids, blk_reset, vfc, bk, conv_masks, cu_seqlens
                        )
                    inter_h.append(self.norm_f(xc))

                if is_trunc:
                    # Detach state exiting early loop so main loss backprops strictly through last tbptt loops,
                    # while Ouro inter_h[r] retains full Prelude -> Core(r) -> Coda gradient!
                    x = x.detach()

        for i in range(self.c_start, self.cfg.n_layers):
            x, v_first = self._run_block(self.blocks[i], x, doc_ids, blk_reset, v_first, bk, conv_masks, cu_seqlens)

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
        layers = []
        for _ in range(eff):
            layers.append(
                {
                    "cq": torch.zeros(batch_size, D, km1, device=device, dtype=torch.float32),
                    "ck": torch.zeros(batch_size, D, km1, device=device, dtype=torch.float32),
                    "ca": torch.zeros(batch_size, D, km1, device=device, dtype=torch.float32),
                    "cv": torch.zeros(batch_size, D, km1, device=device, dtype=torch.float32),
                    "S": torch.zeros(batch_size, H, Dh, Dh, device=device, dtype=torch.float32),
                }
            )
        return {
            "layers": layers,
            "prev_eos": torch.zeros(batch_size, device=device, dtype=torch.bool),
            "num_loops": num_loops if num_loops > 0 else self.cfg.loop_iters,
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
        v_first: Optional[torch.Tensor] = None

        if not self.is_looped:
            for i, blk in enumerate(self.blocks):
                x, v_first = blk.step(x, state["layers"][i], reset, v_first)
        else:
            R = num_loops if num_loops > 0 else state["num_loops"]
            slot = 0
            for i in range(self.p_end):
                x, v_first = self.blocks[i].step(x, state["layers"][slot], reset, v_first)
                slot += 1
            x_pre_norm = self.loop_pre_norm(x) if self.cfg.loop_inject_mode != "none" else None
            for r in range(R):
                # Apply loop inject on [B, D] (bit-exact match to _apply_loop_inject!)
                eidx = min(r, self.cfg.loop_max_iters - 1)
                step_e = self.loop_step_emb.weight[eidx].to(x.dtype).unsqueeze(0)
                mode = self.cfg.loop_inject_mode
                if mode == "residual_adaln" and self.loop_step_scale is not None:
                    scale_e = self.loop_step_scale[eidx].to(x.dtype).unsqueeze(0)
                    if r == 0:
                        x = x * (1.0 + scale_e) + step_e
                    else:
                        xn = self.loop_state_norm(x)
                        assert self.loop_inject_gate is not None and x_pre_norm is not None
                        g = torch.sigmoid(self.loop_inject_gate(xn + step_e))
                        x = x * (1.0 + scale_e) + g * x_pre_norm + step_e
                elif mode == "residual" and self.loop_inject_gate is not None:
                    if r == 0:
                        x = x + step_e
                    else:
                        xn = self.loop_state_norm(x)
                        assert x_pre_norm is not None
                        g = torch.sigmoid(self.loop_inject_gate(xn + step_e))
                        x = x + g * x_pre_norm + step_e
                elif r == 0:
                    x = x + step_e
                else:
                    xn = self.loop_state_norm(x)
                    if mode == "gated" and self.loop_inject_gate is not None:
                        a = torch.sigmoid(self.loop_inject_gate(xn))
                        x = (1.0 - a) * xn + a * x_pre_norm + step_e
                    elif mode == "adapter" and self.loop_adapter is not None:
                        x = self.loop_adapter(torch.cat([xn, x_pre_norm], dim=-1)) + step_e
                    else:
                        x = xn + step_e
                for i in range(self.p_end, self.c_start):
                    x, v_first = self.blocks[i].step(x, state["layers"][slot], reset, v_first)
                    slot += 1
            for i in range(self.c_start, self.cfg.n_layers):
                x, v_first = self.blocks[i].step(x, state["layers"][slot], reset, v_first)
                slot += 1

        state["prev_eos"] = (token_ids == self.cfg.eos_id)
        h = self.norm_f(x)
        return F.linear(h, self.lm_head_weight().to(h.dtype))
