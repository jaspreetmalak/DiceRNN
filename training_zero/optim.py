"""
Frontier Training Optimization Stack for Dice-Zero:
  - HybridMuonAdamW: Batched BF16 Tensor-Core 5-step Newton-Schulz Muon on all 2D hidden weights
    (including 3D stacked SparseMoE expert weights [E, out, in]!) + fused AdamW on embeddings/norms/convs/routers
  - Open-ended WSD (Warmup -> Stable Plateau -> 1-sqrt Annealing Cooldown) + Cosine LR schedules
  - Sync-free Chunked Linear Cross-Entropy + PaLM z_loss + Hard-Token Focusing + Assistant-Only Masking
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


_NATIVE_BF16: Optional[bool] = None
_LIGER_FLCE_CHECKED: bool = False
_LIGER_FLCE_CLS = None
_LIGER_LOSS_INCLUDES_Z: bool = True  # Auto-verified by probe


def _is_native_bf16() -> bool:
    global _NATIVE_BF16
    if _NATIVE_BF16 is None:
        _NATIVE_BF16 = bool(
            torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
        )
    return _NATIVE_BF16


_POLAR_EXPRESS_5: tuple[tuple[float, float, float], ...] = (
    # Minimax Remez odd-quintic Polar Express coefficients (l0=0.002, safety=1.01, BF16-verified!)
    (8.343354, -24.202766, 17.594972),
    (4.072647,  -2.970841,  0.547382),
    (3.687972,  -2.705460,  0.518168),
    (2.780396,  -2.039159,  0.445697),
    (2.010546,  -1.399989,  0.394876),
)


def _newton_schulz_5_batched(
    G: torch.Tensor,
    steps: int = 5,
    max_chunk_elems: int = 64_000_000,
    polar_express: bool = False,
) -> torch.Tensor:
    """Memory-capped, FP32-normalized Tensor-Core Newton-Schulz-5 / Polar Express orthogonalization.
    Uses native BF16 on Hopper/Blackwell/Ampere/Ada/RDNA4, and FP16 Tensor Cores on Turing T4 (sm_75).
    G: [N_mats, R, C] -> returns orthogonalized [N_mats, R, C] with bounded peak VRAM (<500 MB).
    """
    use_pe = bool(polar_express and steps == 5)
    norm_cushion = 1.02 if use_pe else 1.0
    N, R, C = G.shape
    if G.is_cuda:
        work_dtype = torch.bfloat16 if _is_native_bf16() else torch.float16
    else:
        work_dtype = torch.float32
    max_batch = max(1, max_chunk_elems // max(1, R * C))

    def _ns5_core(chunk: torch.Tensor) -> torch.Tensor:
        transposed = chunk.size(-2) > chunk.size(-1)
        X = chunk.transpose(-2, -1).contiguous() if transposed else chunk.contiguous()
        Xf = X.float()
        norms = (Xf.norm(dim=(-2, -1), keepdim=True) * norm_cushion).clamp_min(1e-7)
        X = (Xf / norms).to(work_dtype)
        if use_pe:
            for a, b, c in _POLAR_EXPRESS_5:
                A = torch.bmm(X, X.transpose(-2, -1))
                B = b * A + c * torch.bmm(A, A)
                X = a * X + torch.bmm(B, X)
        else:
            a, b, c = 3.4445, -4.7750, 2.0315
            for _ in range(steps):
                A = torch.bmm(X, X.transpose(-2, -1))
                B = b * A + c * torch.bmm(A, A)
                X = a * X + torch.bmm(B, X)
        if transposed:
            X = X.transpose(-2, -1).contiguous()
        return X.to(chunk.dtype)

    if N <= max_batch:
        return _ns5_core(G)
    out = torch.empty_like(G)
    for s in range(0, N, max_batch):
        e = min(N, s + max_batch)
        out[s:e] = _ns5_core(G[s:e])
    return out


class HybridMuonAdamW(torch.optim.Optimizer):
    """Shape-Batched Tensor-Core Muon NS5 for 2D/3D-expert hidden weights + AdamW for all other params."""

    def __init__(
        self,
        named_parameters: Iterable[tuple[str, nn.Parameter]],
        lr: float = 1e-3,
        muon_lr_mult: float = 3.0,
        muon_momentum: float = 0.95,
        muon_ns_steps: int = 5,
        adam_betas: tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
        weight_decay: float = 0.1,
        muon_mup_scale: bool = False,
        cautious_wd: bool = False,
        polar_express: bool = False,
        normuon: bool = False,
        normuon_beta2: float = 0.95,
        emb_lr_mult: float = 1.0,
    ):
        muon_params: list[nn.Parameter] = []
        adam_decay: list[nn.Parameter] = []
        adam_nodecay: list[nn.Parameter] = []
        adam_emb: list[nn.Parameter] = []

        for name, p in named_parameters:
            if not p.requires_grad:
                continue
            is_emb_or_head = ("tok_emb" in name) or ("lm_head" in name) or ("loop_step_emb" in name)
            is_norm = ("norm" in name)
            is_conv = ".conv_" in name
            is_router = ".router." in name
            is_small_gate = (
                ("beta_" in name) or ("gamma_" in name) or ("theta_" in name) or ("loop_inject" in name)
                or ("mhc" in name) or ("ttt_" in name) or ("mem_mix" in name)
                or ("W1_init" in name) or ("W2_init" in name) or ("W3_init" in name)
                or ("loop_scale" in name) or ("loop_gate" in name) or ("depth_" in name)
            )
            # 2D hidden linears OR 3D stacked SparseMoE expert weights [E, O, I] get Muon NS5!
            is_muon = (
                ((p.ndim == 2) or (p.ndim == 3 and "routed_w_" in name))
                and not is_emb_or_head
                and not is_norm
                and not is_conv
                and not is_router
                and not is_small_gate
                and min(p.shape[-2], p.shape[-1]) >= 64
            )
            if is_muon:
                muon_params.append(p)
            elif is_emb_or_head and emb_lr_mult != 1.0:
                adam_emb.append(p)
            elif p.ndim >= 2 and not is_emb_or_head and not is_norm:
                adam_decay.append(p)
            else:
                adam_nodecay.append(p)

        groups = [
            {"params": muon_params, "kind": "muon", "lr": lr * muon_lr_mult, "lr_mult": muon_lr_mult, "weight_decay": weight_decay},
            {"params": adam_decay, "kind": "adamw", "lr": lr, "lr_mult": 1.0, "weight_decay": weight_decay},
            {"params": adam_nodecay, "kind": "adamw", "lr": lr, "lr_mult": 1.0, "weight_decay": 0.0},
        ]
        if adam_emb:
            groups.append({"params": adam_emb, "kind": "adamw", "lr": lr * emb_lr_mult, "lr_mult": emb_lr_mult, "weight_decay": 0.0})
        defaults = dict(
            lr=lr,
            muon_momentum=muon_momentum,
            muon_ns_steps=muon_ns_steps,
            betas=adam_betas,
            eps=adam_eps,
            weight_decay=weight_decay,
            muon_mup_scale=muon_mup_scale,
            cautious_wd=cautious_wd,
            polar_express=polar_express,
            normuon=normuon,
            normuon_beta2=normuon_beta2,
        )
        super().__init__(groups, defaults)

    def set_lr(self, base_lr: float) -> None:
        for pg in self.param_groups:
            pg["lr"] = base_lr * pg["lr_mult"]

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None

        for pg in self.param_groups:
            kind = pg["kind"]
            lr = pg["lr"]
            wd = pg["weight_decay"]

            if kind == "muon":
                mu = pg["muon_momentum"]
                ns_steps = pg["muon_ns_steps"]

                # Vectorized in-place momentum update across all Muon params per (device, dtype) -> ZERO extra VRAM!
                mom_groups: dict[
                    tuple[torch.device, torch.dtype],
                    tuple[list[nn.Parameter], list[torch.Tensor], list[torch.Tensor]],
                ] = defaultdict(lambda: ([], [], []))
                for p in pg["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if "m" not in st:
                        st["m"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    ps, ms, gs = mom_groups[(p.device, p.dtype)]
                    ps.append(p)
                    ms.append(st["m"])
                    gs.append(p.grad)

                # Group (p, g, m) references by identical (R, C, device, dtype) without materializing global Nesterov `u`!
                buckets: dict[
                    tuple[int, int, torch.device, torch.dtype],
                    list[tuple[nn.Parameter, torch.Tensor, torch.Tensor]],
                ] = defaultdict(list)
                for (_dev, _dt), (ps, ms, gs) in mom_groups.items():
                    if not ps:
                        continue
                    torch._foreach_mul_(ms, mu)
                    torch._foreach_add_(ms, gs)
                    for p, g, m in zip(ps, gs, ms):
                        buckets[(p.shape[-2], p.shape[-1], p.device, p.dtype)].append((p, g, m))

                # Cap stacked buffer per NS5 call to <=40M floats (~160 MB) so 280-expert L_2.1B peaks <500 MB (was 12.8 GB!)
                max_chunk_elems = 40_000_000
                mup_mode = bool(pg.get("muon_mup_scale", False))
                cwd_mode = bool(pg.get("cautious_wd", False))
                pe_mode = bool(pg.get("polar_express", False))
                nm_mode = bool(pg.get("normuon", False))
                nm_b2 = float(pg.get("normuon_beta2", 0.95))
                for (rows, cols, _dev, _dt), items in buckets.items():
                    if mup_mode:
                        # True Spectral MuP scaling: exact width- & aspect-ratio-invariant ||dW x||_rms!
                        # Calibrated at d_ref=512 (0.2*sqrt(512)=4.525) so base lr matches standard range
                        # while rectangular w_down [D, D_ff] never gets over-stepped vs w_gate_up [2*D_ff, D]!
                        rms_scale = 4.525 * math.sqrt(max(1.0, float(rows) / float(cols)))
                    else:
                        # Moonlight / DeepSeek-calibrated RMS scaling: 0.2 * sqrt(max(rows, cols))
                        rms_scale = 0.2 * math.sqrt(float(max(rows, cols)))
                    step_lr = lr * rms_scale
                    max_mats = max(1, max_chunk_elems // max(1, rows * cols))

                    cur_items: list[tuple[nn.Parameter, torch.Tensor, torch.Tensor, int, int, bool]] = []
                    cur_mats = 0

                    def _flush_muon_chunk() -> None:
                        nonlocal cur_items, cur_mats
                        if not cur_items:
                            return
                        p_list = [it[0] for it in cur_items]
                        g_list = [it[1] for it in cur_items]
                        m_list = [it[2] for it in cur_items]
                        u_list = torch._foreach_add(g_list, m_list, alpha=mu)  # Nesterov momentum ONLY for this chunk!
                        if len(u_list) == 1:
                            stacked = u_list[0].unsqueeze(0) if u_list[0].ndim == 2 else u_list[0]
                        else:
                            stacked = torch.cat(
                                [u.unsqueeze(0) if u.ndim == 2 else u for u in u_list], dim=0
                            )
                        del u_list
                        orth = _newton_schulz_5_batched(
                            stacked, steps=ns_steps, max_chunk_elems=max_chunk_elems, polar_express=pe_mode
                        )
                        del stacked
                        upd_list: list[torch.Tensor] = []
                        for p, _g, _m, s0, s1, is_3d in cur_items:
                            upd = orth[s0:s1] if is_3d else orth[s0]
                            if nm_mode:
                                # NorMuon: neuron-wise (row-wise) adaptive variance norm + exact Frobenius preservation!
                                st = self.state[p]
                                uf = upd.float()
                                # Reduce along the smaller axis (Adafactor/NorMuon convention) or output rows
                                r_dim = -1 if uf.size(-2) >= uf.size(-1) else -2
                                v_cur = uf.pow(2).mean(dim=r_dim, keepdim=True)
                                if "v_row" not in st:
                                    st["v_row"] = v_cur.clone()
                                else:
                                    st["v_row"].mul_(nm_b2).add_(v_cur, alpha=1.0 - nm_b2)
                                orig_norm = uf.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
                                uf_n = uf * torch.rsqrt(st["v_row"].clamp_min(1e-10))
                                new_norm = uf_n.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
                                upd = (uf_n * (orig_norm / new_norm)).to(p.dtype)
                            upd_list.append(upd if upd.dtype == p.dtype else upd.to(p.dtype))
                        if wd > 0.0:
                            if cwd_mode:
                                # Cautious Weight Decay: only decay coordinates aligned with optimizer update!
                                for p, u in zip(p_list, upd_list):
                                    p.addcmul_(p, (u * p > 0).to(p.dtype), value=-lr * wd)
                            else:
                                torch._foreach_mul_(p_list, 1.0 - lr * wd)
                        torch._foreach_add_(p_list, upd_list, alpha=-step_lr)
                        del orth, upd_list
                        cur_items = []
                        cur_mats = 0

                    for p, g, m in items:
                        is_3d = (p.ndim == 3)
                        n_m = p.size(0) if is_3d else 1
                        if cur_mats > 0 and (cur_mats + n_m) > max_mats:
                            _flush_muon_chunk()
                        cur_items.append((p, g, m, cur_mats, cur_mats + n_m, is_3d))
                        cur_mats += n_m
                    _flush_muon_chunk()
            else:
                b1, b2 = pg["betas"]
                eps = pg["eps"]
                # Vectorized multi-tensor AdamW grouped by (device, dtype, step) -> ~7 kernels for ALL 230+ params!
                adam_buckets: dict[
                    tuple[torch.device, torch.dtype, int],
                    tuple[list[nn.Parameter], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
                ] = defaultdict(lambda: ([], [], [], []))
                for p in pg["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st["step"] += 1
                    ps, gs, ms, vs = adam_buckets[(p.device, p.dtype, int(st["step"]))]
                    ps.append(p)
                    gs.append(p.grad)
                    ms.append(st["exp_avg"])
                    vs.append(st["exp_avg_sq"])

                cwd_mode = bool(pg.get("cautious_wd", False))
                for (_dev, _dt, step_num), (ps, gs, ms, vs) in adam_buckets.items():
                    if not ps:
                        continue
                    torch._foreach_mul_(ms, b1)
                    torch._foreach_add_(ms, gs, alpha=1.0 - b1)
                    torch._foreach_mul_(vs, b2)
                    torch._foreach_addcmul_(vs, gs, gs, value=1.0 - b2)
                    bc1 = 1.0 - b1 ** step_num
                    bc2_sqrt = math.sqrt(1.0 - b2 ** step_num)
                    step_size = lr / bc1
                    denom = torch._foreach_sqrt(vs)
                    torch._foreach_div_(denom, bc2_sqrt)
                    torch._foreach_add_(denom, eps)
                    if wd > 0.0:
                        if cwd_mode:
                            u_list = torch._foreach_div(ms, denom)
                            for p, u in zip(ps, u_list):
                                p.addcmul_(p, (u * p > 0).to(p.dtype), value=-lr * wd)
                            torch._foreach_add_(ps, u_list, alpha=-step_size)
                            continue
                        else:
                            torch._foreach_mul_(ps, 1.0 - lr * wd)
                    torch._foreach_addcdiv_(ps, ms, denom, value=-step_size)

        return loss


def wsd_lr(
    step: int,
    peak_lr: float,
    warmup_steps: int = 500,
    phase: str = "stable",       # "stable" (open-ended WSD plateau) | "decay" (1-sqrt cooldown) | "cosine"
    total_steps: int = 10000,
    decay_start_step: int = 0,
    decay_steps: int = 2000,
    min_ratio: float = 0.05,
) -> float:
    min_lr = peak_lr * min_ratio
    if warmup_steps > 0 and step <= warmup_steps:
        return peak_lr * float(step) / float(warmup_steps)
    if phase == "stable":
        return peak_lr
    if phase == "decay":
        prog = max(0.0, min(1.0, float(step - decay_start_step) / float(max(1, decay_steps))))
        # 1 - sqrt(t) WSD cooldown (proven optimal for annealing!)
        return min_lr + (peak_lr - min_lr) * (1.0 - math.sqrt(prog))
    # Cosine fallback
    prog = max(0.0, min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


class _FusedChunkedCEZLossFn(torch.autograd.Function):
    """True O(chunk_tokens)-VRAM analytical Chunked Linear Cross-Entropy + PaLM z_loss + Hard-Token Focusing.
    Eliminates multi-GB saved FP32 logit tensors across chunks (saves ~25 GB at B=16, T=2048, R=3!)
    AND avoids recomputing the forward [M, V] GEMM during backward!
    """

    @staticmethod
    def forward(
        ctx,
        h_flat: torch.Tensor,         # [N, D]
        lm_weight: torch.Tensor,      # [V, D]
        y_flat: torch.Tensor,         # [N]
        chunk_tokens: int,
        z_loss_weight: float,
        hard_token_alpha: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, D = h_flat.shape
        dev = h_flat.device
        work_dtype = h_flat.dtype
        w_cast = lm_weight.to(work_dtype)

        need_h = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        need_grad = need_h or need_w

        valid_total = (y_flat != -100).sum().clamp_min(1).float()
        inv_valid = 1.0 / valid_total

        ce_sum = torch.zeros((), device=dev, dtype=torch.float32)
        loss_sum = torch.zeros((), device=dev, dtype=torch.float32)

        d_h = torch.empty((N, D), device=dev, dtype=work_dtype) if need_h else None
        # Accumulate d_W in FP32 across chunks to prevent FP16 overflow & preserve exact master grad precision!
        d_w = torch.zeros_like(lm_weight, dtype=torch.float32) if need_w else None

        for s in range(0, N, chunk_tokens):
            e = min(N, s + chunk_tokens)
            hc = h_flat[s:e]                                           # [M, D]
            yc = y_flat[s:e]                                           # [M]
            logits = F.linear(hc, w_cast).float()                      # [M, V] FP32 (discarded each chunk!)
            mask = (yc != -100).float()                                # [M]
            y_safe = yc.clamp_min(0)
            lse = torch.logsumexp(logits, dim=-1)                      # [M]
            tgt_logit = logits.gather(-1, y_safe.unsqueeze(-1)).squeeze(-1)
            tok_ce = (lse - tgt_logit) * mask
            ce_sum.add_(tok_ce.sum())

            if hard_token_alpha > 0.0:
                w_tok = (1.0 + hard_token_alpha * (tok_ce - 2.5)).clamp(0.5, 2.5) * mask
                loss_sum.add_((tok_ce * w_tok).sum())
            else:
                w_tok = mask
                loss_sum.add_(tok_ce.sum())

            if z_loss_weight > 0.0:
                loss_sum.add_((lse.pow(2) * mask).sum() * z_loss_weight)

            if need_grad:
                # Exact analytical d(loss_sum)/d(logits) UNSCALED by inv_valid in forward() so FP16 softmax
                # gradients stay O(1/V) >> FP16 min subnormal (5.96e-8); inv_valid is applied in backward()!
                #   p = softmax(logits) = exp(logits - lse)
                #   dL_sum/dlogits = (w_tok + 2 * z_w * mask * lse) * p - w_tok * one_hot(y)
                logits.sub_(lse.unsqueeze(-1)).exp_()
                scale_p = w_tok + (2.0 * z_loss_weight) * mask * lse
                logits.mul_(scale_p.unsqueeze(-1))
                logits.scatter_add_(-1, y_safe.unsqueeze(-1), (-w_tok).unsqueeze(-1))
                dl_cast = logits.to(work_dtype)
                del logits
                if d_h is not None:
                    d_h[s:e] = torch.mm(dl_cast, w_cast)
                if d_w is not None:
                    d_w.add_(torch.mm(dl_cast.t(), hc))
                del dl_cast
            else:
                del logits

        ctx.save_for_backward(d_h, d_w, inv_valid)
        ctx.h_dtype = h_flat.dtype
        ctx.w_dtype = lm_weight.dtype
        total_loss = loss_sum * inv_valid
        raw_ce = ce_sum * inv_valid
        ctx.mark_non_differentiable(raw_ce)
        return total_loss, raw_ce

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, grad_raw_ce: Optional[torch.Tensor]):
        d_h, d_w, inv_valid = ctx.saved_tensors
        gl = grad_loss.float() * inv_valid
        gh = (d_h.float() * gl).to(ctx.h_dtype) if d_h is not None else None
        gw = (d_w * gl).to(ctx.w_dtype) if d_w is not None else None
        return gh, gw, None, None, None, None


def _get_liger_flce(device: torch.device):
    """One-time auto-verified probe for optional liger_kernel LigerFusedLinearCrossEntropyLoss."""
    global _LIGER_FLCE_CHECKED, _LIGER_FLCE_CLS, _LIGER_LOSS_INCLUDES_Z
    if _LIGER_FLCE_CHECKED:
        return _LIGER_FLCE_CLS
    _LIGER_FLCE_CHECKED = True
    if device.type != "cuda" or getattr(torch.version, "hip", None) is not None:
        return None
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    except Exception:
        return None

    # Empirically verify forward, z_loss semantics, AND backward gradients against _FusedChunkedCEZLossFn!
    try:
        work_dt = torch.bfloat16 if _is_native_bf16() else torch.float16
        with torch.inference_mode(False), torch.enable_grad(), torch.amp.autocast(device_type="cuda", enabled=False):
            torch.manual_seed(77)
            h = torch.randn(32, 64, device=device, dtype=work_dt, requires_grad=True)
            w = torch.randn(128, 64, device=device, dtype=work_dt, requires_grad=True)
            y = torch.randint(0, 128, (32,), device=device)
            y[0] = -100
            zw = 1e-3

            ref_loss, ref_ce = _FusedChunkedCEZLossFn.apply(h, w, y, 16, zw, 0.0)
            ref_gh, ref_gw = torch.autograd.grad(ref_loss, (h, w))

            h2 = h.detach().clone().requires_grad_(True)
            w2 = w.detach().clone().requires_grad_(True)
            fn = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, lse_square_scale=zw, reduction="mean", return_z_loss=True)
            out = fn(w2, h2, y)
            l_out, z_out = (out[0], out[1]) if isinstance(out, tuple) else (out, None)
            l_gh, l_gw = torch.autograd.grad(l_out, (h2, w2))

            if not (torch.isfinite(l_out) and torch.isfinite(l_gh).all() and torch.isfinite(l_gw).all()):
                return None
            gh_rel = (l_gh.float() - ref_gh.float()).norm().item() / max(1e-6, ref_gh.float().norm().item())
            gw_rel = (l_gw.float() - ref_gw.float()).norm().item() / max(1e-6, ref_gw.float().norm().item())
            err_incl = abs(float(l_out.item()) - float(ref_loss.item()))
            err_excl = 1e9
            if z_out is not None:
                err_excl = abs(float((l_out + z_out).item()) - float(ref_loss.item()))
                _LIGER_LOSS_INCLUDES_Z = (err_incl <= err_excl)
            else:
                _LIGER_LOSS_INCLUDES_Z = True
            loss_err = err_incl if _LIGER_LOSS_INCLUDES_Z else err_excl
            if loss_err < 2e-2 and gh_rel < 2e-2 and gw_rel < 2e-2:
                _LIGER_FLCE_CLS = LigerFusedLinearCrossEntropyLoss
                print(
                    f"[optim] LigerFusedLinearCrossEntropyLoss VERIFIED "
                    f"(loss_includes_z={_LIGER_LOSS_INCLUDES_Z}, gh_rel={gh_rel:.3e}, gw_rel={gw_rel:.3e})",
                    flush=True,
                )
                return _LIGER_FLCE_CLS
    except Exception:
        pass
    return None


def chunked_ce_zloss(
    h_norm: torch.Tensor,         # [B, T, D]
    lm_weight: torch.Tensor,      # [V, D]
    targets: torch.Tensor,        # [B, T] (ignore_index = -100)
    chunk_tokens: int = 2048,
    z_loss_weight: float = 1e-4,
    hard_token_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Low-VRAM sync-free Chunked Cross-Entropy + PaLM z_loss + optional hard-token focusing.
    Uses optional auto-verified Liger Triton fused linear CE when installed and hard_token_alpha == 0,
    falling back seamlessly to our true O(chunk_tokens)-VRAM analytical _FusedChunkedCEZLossFn!
    Returns (total_loss, raw_ce_mean).
    """
    D = h_norm.size(-1)
    h_flat = h_norm.reshape(-1, D).contiguous()
    y_flat = targets.reshape(-1).contiguous()

    # Optional Liger-Kernel fused SRAM Triton linear cross-entropy fast-path
    if hard_token_alpha == 0.0 and h_flat.is_cuda:
        liger_cls = _get_liger_flce(h_flat.device)
        if liger_cls is not None:
            w_cast = lm_weight.to(h_flat.dtype)
            fn = liger_cls(
                ignore_index=-100,
                lse_square_scale=z_loss_weight,
                reduction="mean",
                return_z_loss=(z_loss_weight > 0.0),
            )
            out = fn(w_cast, h_flat, y_flat)
            if isinstance(out, tuple):
                l_out, z_out = out[0], out[1]
                if z_out is not None and _LIGER_LOSS_INCLUDES_Z:
                    return l_out, (l_out - z_out).detach()
                elif z_out is not None:
                    return l_out + z_out, l_out.detach()
                return l_out, l_out.detach()
            return out, out.detach()

    return _FusedChunkedCEZLossFn.apply(
        h_flat, lm_weight, y_flat, int(chunk_tokens), float(z_loss_weight), float(hard_token_alpha)
    )
