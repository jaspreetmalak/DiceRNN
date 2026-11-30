"""
Rigorous GPU Verification & Speed/VRAM Benchmark for our 6th Custom RDNA 4 (gfx1200)
HIP C++ Kernel: `ttt_mlp_hip` (Fused Chunked 2-Layer SiLU MLP Online Test-Time Training).

Verifies:
  1. Exact Forward + Backward gradient match (< 1e-4 across ALL 8 differentiable inputs:
     q, k, v, lr, wd, mom, W1_init, W2_init) vs pure PyTorch autograd reference at:
       - DH=32, C=16 (with mid-chunk, start-of-chunk, and multi-reset <|eos|> boundaries!)
       - DH=64, C=16
       - DH=64, C=32
  2. Exact 0.00e+00 cross-document isolation across mid-chunk resets.
  3. RX 9060 XT Forward+Backward Speedup & Peak VRAM reduction vs eager PyTorch chunked TTT-MLP!
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
# Ensure repository root is importable when executed directly
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)


import math
import time
import torch
import torch.nn.functional as F

from hip_kernels.ttt_mlp_hip import ttt_mlp_hip


def ttt_mlp_ref(q, k, v, lr, wd, mom, w1_init, w2_init, rst, chunk_size: int):
    B, H, T, Dh = q.shape
    W1_0 = w1_init.view(1, H, Dh, Dh)
    W2_0 = w2_init.view(1, H, Dh, Dh)
    W1 = W1_0.expand(B, H, Dh, Dh).clone()
    W2 = W2_0.expand(B, H, Dh, Dh).clone()
    M1 = torch.zeros_like(W1)
    M2 = torch.zeros_like(W2)
    doc_ids = torch.cumsum(rst.long(), dim=1)

    ys = []
    for t0 in range(0, T, chunk_size):
        t1 = min(T, t0 + chunk_size)
        L = t1 - t0
        q_c, k_c, v_c = q[:, :, t0:t1], k[:, :, t0:t1], v[:, :, t0:t1]
        lr_c = lr[:, :, t0:t1].unsqueeze(-1)

        if rst[:, t0:t1].any():
            rst_c = rst[:, t0:t1]
            rst_seen = torch.cumsum(rst_c.long(), dim=1) > 0
            y_prev = q_c + torch.matmul(F.silu(torch.matmul(q_c, W1)), W2)
            y_init = q_c + torch.matmul(F.silu(torch.matmul(q_c, W1_0.expand_as(W1))), W2_0.expand_as(W2))
            ys.append(torch.where(rst_seen.view(B, 1, L, 1), y_init, y_prev))
            r4 = rst_c.any(dim=1).view(B, 1, 1, 1)
            W1 = torch.where(r4, W1_0.expand_as(W1), W1)
            W2 = torch.where(r4, W2_0.expand_as(W2), W2)
            M1 = torch.where(r4, torch.zeros_like(M1), M1)
            M2 = torch.where(r4, torch.zeros_like(M2), M2)
            last_doc = doc_ids[:, t1 - 1 : t1]
            valid_3 = (doc_ids[:, t0:t1] == last_doc).view(B, 1, L).to(q.dtype)
            v_sum = valid_3.sum(dim=-1, keepdim=True).clamp_min(1.0)
            wd_c = ((wd[:, :, t0:t1] * valid_3).sum(dim=-1, keepdim=True) / v_sum).unsqueeze(-1)
            mom_c = ((mom[:, :, t0:t1] * valid_3).sum(dim=-1, keepdim=True) / v_sum).unsqueeze(-1)
            lr_eff = lr_c * valid_3.unsqueeze(-1)
        else:
            ys.append(q_c + torch.matmul(F.silu(torch.matmul(q_c, W1)), W2))
            wd_c = wd[:, :, t0:t1].mean(dim=-1, keepdim=True).unsqueeze(-1)
            mom_c = mom[:, :, t0:t1].mean(dim=-1, keepdim=True).unsqueeze(-1)
            lr_eff = lr_c

        z1 = torch.matmul(k_c, W1)
        sig = torch.sigmoid(z1)
        h1 = z1 * sig
        pred = k_c + torch.matmul(h1, W2)
        err = (pred - v_c) * lr_eff
        inv_c = 1.0 / math.sqrt(L)
        gW2 = (torch.matmul(h1.transpose(-1, -2), err) * inv_c).clamp(-2.0, 2.0)
        dh1 = torch.matmul(err, W2.transpose(-1, -2))
        dz1 = dh1 * (sig * (1.0 + z1 * (1.0 - sig)))
        gW1 = (torch.matmul(k_c.transpose(-1, -2), dz1) * inv_c).clamp(-2.0, 2.0)
        M1 = mom_c * M1 - gW1
        M2 = mom_c * M2 - gW2
        W1 = W1_0 + wd_c * (W1 - W1_0) + M1
        W2 = W2_0 + wd_c * (W2 - W2_0) + M2
    return torch.cat(ys, dim=2)


def test_exactness():
    print("=== 1. Verifying Custom RDNA 4 (gfx1200) Fused `ttt_mlp_hip` Forward + 2nd-Order Backward ===")
    names = ["q", "k", "v", "lr", "wd", "mom", "W1_init", "W2_init"]
    for dh, chunk_c, T in [(32, 16, 47), (64, 16, 47), (64, 32, 83)]:
        torch.manual_seed(100 + dh + chunk_c)
        B, H = 3, 4
        q0 = F.normalize(torch.randn(B, H, T, dh, device="cuda"), dim=-1)
        k0 = F.normalize(torch.randn(B, H, T, dh, device="cuda"), dim=-1)
        v0 = torch.randn(B, H, T, dh, device="cuda") * 0.5
        lr0 = 0.4 * torch.sigmoid(torch.randn(B, H, T, device="cuda"))
        wd0 = torch.sigmoid(torch.randn(B, H, T, device="cuda") + 1.5)
        mom0 = 0.7 * torch.sigmoid(torch.randn(B, H, T, device="cuda"))
        w1_0 = torch.randn(1, H, dh, dh, device="cuda") * (1.0 / math.sqrt(dh))
        w2_0 = torch.randn(1, H, dh, dh, device="cuda") * 0.15
        rst = torch.zeros(B, T, device="cuda", dtype=torch.bool)
        # Mid-chunk reset, chunk-boundary reset, AND double reset in one chunk!
        rst[0, 5] = rst[0, 12] = rst[0, chunk_c] = True
        rst[1, chunk_c + 7] = True
        rst[2, T - 5] = True
        dy = torch.randn(B, H, T, dh, device="cuda")

        t_ref = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, lr0, wd0, mom0, w1_0, w2_0)]
        y_ref = ttt_mlp_ref(*t_ref, rst, chunk_c)
        (y_ref * dy).sum().backward()

        t_hip = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, lr0, wd0, mom0, w1_0, w2_0)]
        y_hip = ttt_mlp_hip(*t_hip, rst, chunk_c)
        (y_hip * dy).sum().backward()

        fwd_err = (y_ref - y_hip).abs().max().item()
        g_errs = {nm: (a.grad - b.grad).abs().max().item() for nm, a, b in zip(names, t_ref, t_hip)}
        max_g = max(g_errs.values())
        print(f"  [TTT-MLP HIP DH={dh:2d} C={chunk_c:2d} T={T:2d}] fwd={fwd_err:.2e} | max_grad={max_g:.2e} | per_grad=" +
              " ".join(f"{k}:{v:.1e}" for k, v in g_errs.items()))
        assert fwd_err < 1e-4 and max_g < 1e-4, f"Mismatch! fwd={fwd_err}, grads={g_errs}"

        # Exact 0.00 cross-document isolation across mid-chunk reset (b=1 reset at chunk_c+7)
        q2, k2, v2 = q0.clone(), k0.clone(), v0.clone()
        pos = chunk_c + 7
        q2[1, :, :pos] = torch.randn_like(q2[1, :, :pos])
        k2[1, :, :pos] = torch.randn_like(k2[1, :, :pos])
        v2[1, :, :pos] = torch.randn_like(v2[1, :, :pos])
        with torch.no_grad():
            ya = ttt_mlp_hip(q0, k0, v0, lr0, wd0, mom0, w1_0, w2_0, rst, chunk_c)
            yb = ttt_mlp_hip(q2, k2, v2, lr0, wd0, mom0, w1_0, w2_0, rst, chunk_c)
            leak = (ya[1, :, pos:] - yb[1, :, pos:]).abs().max().item()
        print(f"    -> Mid-chunk Doc0->Doc1 leak = {leak:.2e} | PASS")
        assert leak == 0.0


def benchmark_speed_and_vram():
    print("\n=== 2. RX 9060 XT Speed & Peak VRAM: Custom RDNA 4 `ttt_mlp_hip` vs PyTorch Chunked Autograd ===")
    B, H, DH, C = 16, 6, 64, 32
    for T in [256, 512, 1024]:
        q0 = F.normalize(torch.randn(B, H, T, DH, device="cuda"), dim=-1)
        k0 = F.normalize(torch.randn(B, H, T, DH, device="cuda"), dim=-1)
        v0 = torch.randn(B, H, T, DH, device="cuda") * 0.5
        lr0 = 0.4 * torch.sigmoid(torch.randn(B, H, T, device="cuda"))
        wd0 = torch.sigmoid(torch.randn(B, H, T, device="cuda") + 1.5)
        mom0 = 0.7 * torch.sigmoid(torch.randn(B, H, T, device="cuda"))
        w1_0 = torch.randn(1, H, DH, DH, device="cuda") * 0.1
        w2_0 = torch.randn(1, H, DH, DH, device="cuda") * 0.1
        rst = (torch.rand(B, T, device="cuda") < 0.006)
        rst[:, 0] = False
        dy = torch.randn(B, H, T, DH, device="cuda")

        def run_fn(fn):
            for _ in range(2):
                ts = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, lr0, wd0, mom0, w1_0, w2_0)]
                (fn(*ts, rst, C) * dy).sum().backward()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(6):
                ts = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, lr0, wd0, mom0, w1_0, w2_0)]
                (fn(*ts, rst, C) * dy).sum().backward()
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) / 6 * 1000.0
            mb = torch.cuda.max_memory_allocated() / (1024**2)
            return ms, mb

        py_ms, py_mb = run_fn(ttt_mlp_ref)
        hip_ms, hip_mb = run_fn(ttt_mlp_hip)
        print(
            f"  T={T:4d} (B={B}, H={H}, DH={DH}, C={C}): "
            f"PyTorch={py_ms:6.2f} ms ({py_mb:6.1f} MB) | "
            f"HIP={hip_ms:6.2f} ms ({hip_mb:6.1f} MB) | "
            f"Speedup={py_ms/hip_ms:5.2f}x | VRAM={py_mb/hip_mb:4.2f}x less"
        )


if __name__ == "__main__":
    test_exactness()
    benchmark_speed_and_vram()
    print("\nCUSTOM RDNA 4 `ttt_mlp_hip` KERNEL 100% VERIFIED!")
