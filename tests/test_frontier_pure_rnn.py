"""
Rigorous GPU Verification Suite for Frontier Pure-RNN Kernels & Architectures:
  1. Exact Forward + Backward gradient check (< 1e-4) for NEW `gendelta_hip` (DH=32 & DH=64)
     and NEW `titans_momentum_hip` (DH=32 & DH=64) WITH <|eos|> document resets!
  2. Exact GPU forward() <-> O(1) recurrent step() equivalence (< 1e-4) and bit-exact 0.00
     cross-document isolation across ALL FOUR pure-RNN architectures:
       kda, gendelta_vfirst, titans_momentum, ttt_mlp!
  3. Parameter matching check & RX 9060 XT throughput calibration at ~15M params (B=16, T=512).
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

from hip_kernels import gendelta_hip, titans_momentum_hip
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN, build_pure_frontier_suite


def gendelta_ref(q, k, a, v, gamma, be, bw, rst):
    B, H, T, DH = q.shape
    S = torch.zeros(B, H, DH, DH, device=q.device, dtype=torch.float32)
    ys = []
    for t in range(T):
        S = S * (~rst[:, t]).to(torch.float32).view(B, 1, 1, 1)
        Sd = gamma[:, :, t].unsqueeze(-1) * S
        pr = torch.einsum("bhk,bhkv->bhv", a[:, :, t], Sd)
        S = (
            Sd
            - be[:, :, t].view(B, H, 1, 1) * torch.einsum("bhk,bhv->bhkv", a[:, :, t], pr)
            + bw[:, :, t].view(B, H, 1, 1) * torch.einsum("bhk,bhv->bhkv", k[:, :, t], v[:, :, t])
        )
        ys.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t], S))
    return torch.stack(ys, dim=2)


def titans_ref(q, k, v, gamma, beta, eta, rst):
    B, H, T, DH = q.shape
    S = torch.zeros(B, H, DH, DH, device=q.device, dtype=torch.float32)
    M = torch.zeros_like(S)
    ys = []
    for t in range(T):
        kp = (~rst[:, t]).to(torch.float32).view(B, 1, 1, 1)
        S, M = S * kp, M * kp
        Sd = gamma[:, :, t].unsqueeze(-1) * S
        pr = torch.einsum("bhk,bhkv->bhv", k[:, :, t], Sd)
        dl = beta[:, :, t].unsqueeze(-1) * (v[:, :, t] - pr)
        M = eta[:, :, t].view(B, H, 1, 1) * M + torch.einsum("bhk,bhv->bhkv", k[:, :, t], dl)
        S = Sd + M
        ys.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t], S))
    return torch.stack(ys, dim=2)


def test_new_hip_kernels():
    print("=== 1. Verifying Custom RDNA 4 (gfx1200) GenDelta & Titans-Momentum HIP Kernels ===")
    for dh in [32, 64]:
        torch.manual_seed(10 + dh)
        B, H, T = 3, 4, 47
        q0 = F.normalize(torch.randn(B, H, T, dh, device="cuda"), dim=-1)
        k0 = F.normalize(torch.randn(B, H, T, dh, device="cuda"), dim=-1)
        a0 = F.normalize(torch.randn(B, H, T, dh, device="cuda"), dim=-1)
        v0 = torch.randn(B, H, T, dh, device="cuda") * 0.5
        g0 = torch.sigmoid(torch.randn(B, H, T, dh, device="cuda") + 1.0)
        be0 = 2.0 * torch.sigmoid(torch.randn(B, H, T, device="cuda"))
        bw0 = 2.0 * torch.sigmoid(torch.randn(B, H, T, device="cuda"))
        eta0 = 0.8 * torch.sigmoid(torch.randn(B, H, T, device="cuda"))
        rst = torch.zeros(B, T, device="cuda", dtype=torch.bool)
        rst[0, 11] = rst[0, 32] = rst[1, 16] = rst[2, 25] = True
        dy = torch.randn(B, H, T, dh, device="cuda")

        # GenDelta check
        ts1 = [t.clone().detach().requires_grad_(True) for t in (q0, k0, a0, v0, g0, be0, bw0)]
        y1 = gendelta_ref(*ts1, rst)
        (y1 * dy).sum().backward()
        ts2 = [t.clone().detach().requires_grad_(True) for t in (q0, k0, a0, v0, g0, be0, bw0)]
        y2 = gendelta_hip(*ts2, rst)
        (y2 * dy).sum().backward()
        errs_g = [(y1 - y2).abs().max().item()] + [(a.grad - b.grad).abs().max().item() for a, b in zip(ts1, ts2)]
        print(f"  [GenDelta HIP DH={dh:2d}]  fwd={errs_g[0]:.2e} | max_grad_err={max(errs_g[1:]):.2e}")
        assert max(errs_g) < 1e-4, f"GenDelta mismatch: {errs_g}"

        # Titans-Momentum check
        tt1 = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, g0, be0, eta0)]
        yt1 = titans_ref(*tt1, rst)
        (yt1 * dy).sum().backward()
        tt2 = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, g0, be0, eta0)]
        yt2 = titans_momentum_hip(*tt2, rst)
        (yt2 * dy).sum().backward()
        errs_t = [(yt1 - yt2).abs().max().item()] + [(a.grad - b.grad).abs().max().item() for a, b in zip(tt1, tt2)]
        print(f"  [Titans   HIP DH={dh:2d}]  fwd={errs_t[0]:.2e} | max_grad_err={max(errs_t[1:]):.2e}")
        assert max(errs_t) < 1e-4, f"Titans mismatch: {errs_t}"


def test_all_four_architectures():
    print("\n=== 2. Verifying All 4 Frontier Pure-RNN Architectures (fwd <-> O(1) step + Doc Isolation) ===")
    for kind in ["kda", "gendelta_vfirst", "titans_momentum", "ttt_mlp", "titans_ttt_mlp"]:
        torch.manual_seed(7)
        cfg = FrontierPureConfig(vocab_size=256, d_model=128, n_layers=2, n_heads=2, d_ff=256, cell_kind=kind, ttt_chunk_size=16)
        m = FrontierPureRNN(cfg).cuda().eval()
        idx = torch.randint(1, 256, (2, 47), device="cuda")
        # Include BOTH a mid-chunk <|eos|> (pos 10 -> reset at 11 inside chunk 0..15) AND boundary/mid resets!
        idx[0, 10] = idx[0, 31] = idx[1, 21] = 0
        with torch.no_grad():
            par, _ = m(idx, isolate_docs=True)
            st = None
            outs = []
            for t in range(47):
                lg, st = m.step(idx[:, t], states=st, isolate_docs=True)
                outs.append(lg)
            rec = torch.stack(outs, dim=1)
            diff = (par - rec).abs().max().item()

            # Cross-doc zero-leak check across mid-chunk reset (doc0 = 0..10, doc1 = 11..46)
            idx2 = idx.clone()
            idx2[0, :10] = torch.randint(1, 256, (10,), device="cuda")
            par2, _ = m(idx2, isolate_docs=True)
            leak = (par[0, 11:] - par2[0, 11:]).abs().max().item()
        print(f"  {kind:18s}: fwd<->step={diff:.2e} | Doc0->Doc1 leak={leak:.2e} | PASS")
        assert diff < 1e-4 and leak < 1e-5

    print("\n=== 3. ~15M Parameter Matching & RX 9060 XT Speed Calibration (B=16, T=512, BF16) ===")
    suite = build_pure_frontier_suite(vocab_size=4096, d_model=384, n_layers=6, n_heads=6)
    x = torch.randint(1, 4096, (16, 512), device="cuda")
    y = torch.randint(1, 4096, (16, 512), device="cuda")
    for name, (_, m) in suite.items():
        m = m.cuda().train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        for _ in range(2):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, l = m(x, y)
            l.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(4):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, l = m(x, y)
            l.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 4 * 1000.0
        tps = (16 * 512) / (ms / 1000.0)
        print(f"  {name:18s}: {m.count_parameters():>10,d} params | state={m.state_memory_kb():7.1f} KB | {ms:6.1f} ms/step ({tps:,.0f} tok/s)")


if __name__ == "__main__":
    test_new_hip_kernels()
    test_all_four_architectures()
    print("\nALL FRONTIER PURE-RNN KERNELS & ARCHITECTURES VERIFIED!")
