"""
Self-contained GPU verification & benchmark suite for all three custom native
AMD RDNA 4 (gfx1200) HIP C++ GPU kernels:
  1. `kda_deltanet_hip` (DH=32 & DH=64, Forward + Backward + 0.00 cross-doc leak)
  2. `fused_conv4_silu_hip` (Forward + Backward + doc isolation)
  3. `FusedRMSNormHIP` (Forward + Backward)
  4. Full `PureKDARNN` GPU forward() <-> O(1) step() equivalence (< 1e-4)
  5. RX 9060 XT Speed & Peak VRAM Benchmark: Custom HIP C++ Kernel vs PyTorch Chunkwise WY
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
# Ensure repository root is importable when executed directly
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)


import time
import torch
import torch.nn.functional as F

from hip_kernels import FusedRMSNormHIP, fused_conv4_silu_hip, kda_deltanet_hip
from models.pure_rnn import DocIsolatedCausalConv1d, PureKDARNN, PureRNNConfig


def kda_pytorch_reference(q, k, v, gamma, beta, reset_mask):
    """Exact step-by-step PyTorch reference for autograd gradient verification."""
    B, H, T, DH = q.shape
    S = torch.zeros(B, H, DH, DH, device=q.device, dtype=torch.float32)
    ys = []
    for t in range(T):
        if reset_mask is not None:
            S = S * (~reset_mask[:, t]).to(torch.float32).view(B, 1, 1, 1)
        S_dec = gamma[:, :, t].unsqueeze(-1) * S
        pred = torch.einsum("bhk,bhkv->bhv", k[:, :, t], S_dec)
        delta = beta[:, :, t].unsqueeze(-1) * (v[:, :, t] - pred)
        S = S_dec + torch.einsum("bhk,bhv->bhkv", k[:, :, t], delta)
        ys.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t], S))
    return torch.stack(ys, dim=2)


def kda_chunkwise_wy_pytorch(q, k, v, log_gamma, beta, chunk_size: int = 32):
    """Self-contained PyTorch Chunkwise WY baseline for GPU speed/VRAM comparison."""
    B, H, T, Dh = q.shape
    C = min(chunk_size, T)
    N = T // C
    q_c, k_c, v_c = q.view(B, H, N, C, Dh), k.view(B, H, N, C, Dh), v.view(B, H, N, C, Dh)
    lg_c = log_gamma.view(B, H, N, C, Dh).double().clamp(min=-8.0)
    beta_c = beta.view(B, H, N, C)

    G64 = torch.cumsum(lg_c, dim=-2)
    G_rel = G64 - 0.5 * G64[..., -1:, :]
    exp_pos, exp_neg = torch.exp(G_rel), torch.exp(-G_rel)

    strict_lower = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
    lower_inc = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)

    k64, q64 = k_c.double(), q_c.double()
    kk = torch.matmul(k64 * exp_pos, (k64 * exp_neg).transpose(-1, -2))
    M = beta_c.unsqueeze(-1) * torch.where(strict_lower, kk, torch.zeros_like(kk)).to(q.dtype)
    A = torch.eye(C, device=q.device, dtype=q.dtype) + M

    exp_G = torch.exp(G64).to(q.dtype)
    rhs = torch.cat([beta_c.unsqueeze(-1) * exp_G * k_c, beta_c.unsqueeze(-1) * v_c], dim=-1)
    W, U = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True).split(Dh, dim=-1)

    qk = torch.matmul(q64 * exp_pos, (k64 * exp_neg).transpose(-1, -2))
    qk_causal = torch.where(lower_inc, qk, torch.zeros_like(qk)).to(q.dtype)
    q_scaled = exp_G * q_c
    G_end64 = G64[..., -1:, :]
    chunk_decay = torch.exp(G_end64).to(q.dtype).transpose(-1, -2)
    k_end = torch.exp(G_end64 - G64).to(q.dtype) * k_c

    S = torch.zeros(B, H, Dh, Dh, device=q.device, dtype=q.dtype)
    outs = []
    for idx in range(N):
        u_eff = U[:, :, idx] - torch.matmul(W[:, :, idx], S)
        outs.append(torch.matmul(q_scaled[:, :, idx], S) + torch.matmul(qk_causal[:, :, idx], u_eff))
        S = chunk_decay[:, :, idx] * S + torch.matmul(k_end[:, :, idx].transpose(-1, -2), u_eff)
    return torch.cat(outs, dim=2)


def test_kda_exactness(dh: int):
    torch.manual_seed(42 + dh)
    B, H, T = 3, 4, 47
    q0 = F.normalize(torch.randn(B, H, T, dh, device="cuda"), dim=-1)
    k0 = F.normalize(torch.randn(B, H, T, dh, device="cuda"), dim=-1)
    v0 = torch.randn(B, H, T, dh, device="cuda") * 0.5
    g0 = torch.sigmoid(torch.randn(B, H, T, dh, device="cuda") + 1.0)
    b0 = 2.0 * torch.sigmoid(torch.randn(B, H, T, device="cuda"))
    rst = torch.zeros(B, T, device="cuda", dtype=torch.bool)
    rst[0, 11] = rst[0, 32] = rst[1, 16] = rst[2, 25] = True
    dy = torch.randn(B, H, T, dh, device="cuda")

    q1, k1, v1, g1, b1 = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, g0, b0)]
    (kda_pytorch_reference(q1, k1, v1, g1, b1, rst) * dy).sum().backward()

    q2, k2, v2, g2, b2 = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, g0, b0)]
    y_hip = kda_deltanet_hip(q2, k2, v2, g2, b2, rst)
    (y_hip * dy).sum().backward()

    y_ref = kda_pytorch_reference(q0, k0, v0, g0, b0, rst)
    errs = [
        (y_ref - y_hip).abs().max().item(),
        (q1.grad - q2.grad).abs().max().item(),
        (k1.grad - k2.grad).abs().max().item(),
        (v1.grad - v2.grad).abs().max().item(),
        (g1.grad - g2.grad).abs().max().item(),
        (b1.grad - b2.grad).abs().max().item(),
    ]
    print(f"  [KDA HIP DH={dh:2d}, T={T}] fwd={errs[0]:.2e} dq={errs[1]:.2e} dk={errs[2]:.2e} dv={errs[3]:.2e} dg={errs[4]:.2e} db={errs[5]:.2e}")
    assert max(errs) < 1e-4

    # Cross-doc isolation
    rst2 = torch.zeros(2, 40, device="cuda", dtype=torch.bool)
    rst2[:, 20] = True
    qa = F.normalize(torch.randn(2, 4, 40, dh, device="cuda"), dim=-1)
    ka = F.normalize(torch.randn(2, 4, 40, dh, device="cuda"), dim=-1)
    va = torch.randn(2, 4, 40, dh, device="cuda")
    ga = torch.sigmoid(torch.randn(2, 4, 40, dh, device="cuda"))
    ba = 2.0 * torch.sigmoid(torch.randn(2, 4, 40, device="cuda"))
    qb, kb, vb = qa.clone(), ka.clone(), va.clone()
    qb[:, :, :20] = F.normalize(torch.randn(2, 4, 20, dh, device="cuda"), dim=-1)
    kb[:, :, :20] = F.normalize(torch.randn(2, 4, 20, dh, device="cuda"), dim=-1)
    vb[:, :, :20] = torch.randn(2, 4, 20, dh, device="cuda")
    leak = (kda_deltanet_hip(qa, ka, va, ga, ba, rst2)[:, :, 20:] - kda_deltanet_hip(qb, kb, vb, ga, ba, rst2)[:, :, 20:]).abs().max().item()
    assert leak == 0.0
    print(f"  [KDA HIP DH={dh:2d} Doc Isolation] PASS (Doc0->Doc1 leak = {leak:.2e})")


def test_conv4_and_rmsnorm():
    torch.manual_seed(99)
    B, T, D = 3, 47, 128
    x0 = torch.randn(B, T, D, device="cuda")
    dy = torch.randn_like(x0)
    doc_ids = torch.zeros(B, T, device="cuda", dtype=torch.long)
    doc_ids[0, 15:] = 1
    doc_ids[0, 32:] = 2
    doc_ids[1, 20:] = 1

    conv = DocIsolatedCausalConv1d(D, 4).cuda()
    x1 = x0.clone().requires_grad_(True)
    y_ref = F.silu(conv(x1, doc_ids))
    (y_ref * dy).sum().backward()
    dx1, dw1, db1 = x1.grad.clone(), conv.weight.grad.clone(), conv.bias.grad.clone()

    conv.zero_grad()
    x2 = x0.clone().requires_grad_(True)
    y_hip = fused_conv4_silu_hip(x2, conv.weight, conv.bias, doc_ids)
    (y_hip * dy).sum().backward()
    ce = max((y_ref - y_hip).abs().max().item(), (dx1 - x2.grad).abs().max().item(), (dw1 - conv.weight.grad).abs().max().item(), (db1 - conv.bias.grad).abs().max().item())
    print(f"  [FusedConv4SiLU HIP]           PASS (max fwd/bwd err = {ce:.2e})")
    assert ce < 1e-4

    # RMSNorm
    x0_r = torch.randn(16, 128, 512, device="cuda")
    w0 = torch.randn(512, device="cuda") * 0.2 + 1.0
    dy_r = torch.randn_like(x0_r)
    x1, w1 = x0_r.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    y_ref_r = x1 * torch.rsqrt(x1.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w1
    (y_ref_r * dy_r).sum().backward()

    norm = FusedRMSNormHIP(512).cuda()
    with torch.no_grad():
        norm.weight.copy_(w0)
    x2 = x0_r.clone().requires_grad_(True)
    y_hip_r = norm(x2)
    (y_hip_r * dy_r).sum().backward()
    re = max((y_ref_r - y_hip_r).abs().max().item(), (x1.grad - x2.grad).abs().max().item(), (w1.grad - norm.weight.grad).abs().max().item())
    print(f"  [FusedRMSNormHIP D=512]        PASS (max fwd/bwd err = {re:.2e})")
    assert re < 1e-4


def test_pure_rnn_end_to_end():
    cfg = PureRNNConfig(vocab_size=256, d_model=128, n_layers=2, n_heads=2, d_ff=256, eos_id=0)
    m = PureKDARNN(cfg).cuda().eval()
    idx = torch.randint(1, 256, (2, 47), device="cuda")
    idx[0, 15] = idx[1, 29] = 0
    with torch.no_grad():
        par, _ = m(idx, isolate_docs=True)
        st = None
        outs = []
        for t in range(47):
            lg, st = m.step(idx[:, t], states=st, isolate_docs=True)
            outs.append(lg)
        rec = torch.stack(outs, dim=1)
        diff = (par - rec).abs().max().item()
        idx2 = idx.clone()
        idx2[0, :15] = torch.randint(1, 256, (15,), device="cuda")
        leak = (par[0, 16:] - m(idx2, isolate_docs=True)[0][0, 16:]).abs().max().item()
    print(f"  [PureKDARNN GPU fwd<->step]    PASS (diff={diff:.2e}, Doc0->Doc1 leak={leak:.2e})")
    assert diff < 1e-4 and leak == 0.0


def benchmark_speed_and_vram():
    print("\n=== RX 9060 XT (gfx1200) Benchmark: Custom HIP C++ Kernel vs PyTorch Chunkwise WY (B=16, H=8, DH=64) ===")
    B, H, DH = 16, 8, 64
    for T in [128, 256, 512, 1024]:
        q = F.normalize(torch.randn(B, H, T, DH, device="cuda"), dim=-1).requires_grad_(True)
        k = F.normalize(torch.randn(B, H, T, DH, device="cuda"), dim=-1).requires_grad_(True)
        v = torch.randn(B, H, T, DH, device="cuda", requires_grad=True)
        g = torch.sigmoid(torch.randn(B, H, T, DH, device="cuda") + 1.5).detach().requires_grad_(True)
        b = (2.0 * torch.sigmoid(torch.randn(B, H, T, device="cuda"))).detach().requires_grad_(True)
        rst = torch.zeros(B, T, device="cuda", dtype=torch.bool)

        for _ in range(3):
            kda_deltanet_hip(q, k, v, g, b, rst).sum().backward()
            q.grad = k.grad = v.grad = g.grad = b.grad = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        iters = 8
        for _ in range(iters):
            kda_deltanet_hip(q, k, v, g, b, rst).sum().backward()
            q.grad = k.grad = v.grad = g.grad = b.grad = None
        torch.cuda.synchronize()
        hip_ms = (time.perf_counter() - t0) / iters * 1000.0
        hip_mb = torch.cuda.max_memory_allocated() / (1024**2)

        lg = torch.log(g.detach().clamp(min=1e-4)).requires_grad_(True)
        for _ in range(2):
            kda_chunkwise_wy_pytorch(q, k, v, lg, b, chunk_size=32).sum().backward()
            q.grad = k.grad = v.grad = lg.grad = b.grad = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(iters):
            kda_chunkwise_wy_pytorch(q, k, v, lg, b, chunk_size=32).sum().backward()
            q.grad = k.grad = v.grad = lg.grad = b.grad = None
        torch.cuda.synchronize()
        py_ms = (time.perf_counter() - t0) / iters * 1000.0
        py_mb = torch.cuda.max_memory_allocated() / (1024**2)

        print(f"  T={T:4d} | Custom HIP: {hip_ms:6.2f} ms ({hip_mb:6.1f} MB) | PyTorch WY: {py_ms:7.2f} ms ({py_mb:6.1f} MB) | Speedup: {py_ms/hip_ms:5.2f}x | VRAM: {py_mb/hip_mb:4.2f}x")


if __name__ == "__main__":
    print("=== Verifying All Custom Native RDNA 4 (gfx1200) HIP C++ Kernels ===")
    test_kda_exactness(32)
    test_kda_exactness(64)
    test_conv4_and_rmsnorm()
    test_pure_rnn_end_to_end()
    benchmark_speed_and_vram()
    print("\nALL CUSTOM RDNA 4 HIP C++ KERNELS & PURE RNN CHECKS PASSED!")
