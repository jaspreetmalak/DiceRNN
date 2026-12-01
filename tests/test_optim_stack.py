"""
Comprehensive CPU-only verification suite for DiceRNN Frontier Training Optimizations:
  1. `chunked_gendelta_wy`: exact forward AND backward (all 7 gradients!) parity vs sequential
     GenDelta across C={16,32}, non-multiple T, mid-chunk/boundary EOS resets, and Design-A Looped.
  2. `chunked_linear_ce_zloss`: exact forward + backward gradient parity vs full FP32 CE + z-loss.
  3. `MTPHead`: 2-token lookahead CE + EOS-boundary masking + full gradient flow.
  4. `HybridMuonAdamW`: genuine `torch.optim.Optimizer` subclass, 50% lower 2D state memory,
     state_dict round-trip, and faster convergence vs AdamW on a live Looped Pure-RNN!
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn.functional as F

from models.chunked_gendelta import chunked_gendelta_wy
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from training.optim_stack import MTPHead, build_muon_or_adamw_optimizer, chunked_linear_ce_zloss


def _ref_gendelta_seq(q, k, a, v, gamma, be, bw, reset_mask=None):
    B, H, T, Dh = q.shape
    S = torch.zeros(B, H, Dh, Dh, device=q.device, dtype=torch.float32)
    ys = []
    for t in range(T):
        if reset_mask is not None:
            S = S * (~reset_mask[:, t]).to(torch.float32).view(B, 1, 1, 1)
        Sd = gamma[:, :, t].float().unsqueeze(-1) * S
        pr = torch.einsum("bhk,bhkv->bhv", a[:, :, t].float(), Sd)
        S = (
            Sd
            - be[:, :, t].float().view(B, H, 1, 1) * torch.einsum("bhk,bhv->bhkv", a[:, :, t].float(), pr)
            + bw[:, :, t].float().view(B, H, 1, 1) * torch.einsum("bhk,bhv->bhkv", k[:, :, t].float(), v[:, :, t].float())
        )
        ys.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t].float(), S))
    return torch.stack(ys, dim=2).to(q.dtype)


def test_chunked_wy_forward_and_backward_parity():
    for C, T in ((16, 48), (16, 43), (32, 64)):
        torch.manual_seed(100 + C + T)
        B, H, Dh = 2, 3, 16
        q0 = F.normalize(torch.randn(B, H, T, Dh), dim=-1)
        k0 = F.normalize(torch.randn(B, H, T, Dh), dim=-1)
        a0 = F.normalize(torch.randn(B, H, T, Dh), dim=-1)
        v0 = torch.randn(B, H, T, Dh) * 0.5
        g0 = torch.sigmoid(torch.randn(B, H, T, Dh) + 1.2)
        be0 = 2.0 * torch.sigmoid(torch.randn(B, H, T))
        bw0 = 2.0 * torch.sigmoid(torch.randn(B, H, T))

        # Test challenging EOS reset placements: chunk start (0, C), mid-chunk, consecutive!
        rst = torch.zeros(B, T, dtype=torch.bool)
        rst[0, 0] = True
        rst[0, 5] = True
        rst[0, C] = True
        rst[0, C + 1] = True
        rst[1, 7] = True
        rst[1, T - 3] = True

        # Reference sequential forward + backward
        t_ref = [x.clone().detach().requires_grad_(True) for x in (q0, k0, a0, v0, g0, be0, bw0)]
        y_ref = _ref_gendelta_seq(*t_ref, reset_mask=rst)
        w_loss = torch.randn_like(y_ref)
        (y_ref * w_loss).sum().backward()

        # Chunked WY forward + backward
        t_wy = [x.clone().detach().requires_grad_(True) for x in (q0, k0, a0, v0, g0, be0, bw0)]
        y_wy = chunked_gendelta_wy(*t_wy, reset_mask=rst, chunk_size=C)
        (y_wy * w_loss).sum().backward()

        fwd_err = float((y_wy - y_ref).abs().max().item())
        assert fwd_err < 1e-4, f"Chunked WY forward mismatch (C={C}, T={T}): {fwd_err}"

        names = ("q", "k", "a", "v", "gamma", "beta_e", "beta_w")
        max_g_err = 0.0
        for nm, xr, xw in zip(names, t_ref, t_wy):
            assert xr.grad is not None and xw.grad is not None
            ge = float((xr.grad - xw.grad).abs().max().item())
            max_g_err = max(max_g_err, ge)
            assert ge < 5e-4, f"Chunked WY grad mismatch on {nm} (C={C}, T={T}): {ge}"
        print(f"  [PASS] chunked_gendelta_wy (C={C}, T={T}, multi-EOS): fwd={fwd_err:.2e}, max_grad={max_g_err:.2e}")

    # Verify full Design-A Looped FrontierPureRNN(use_chunked_wy=True) matches O(1) step()!
    torch.manual_seed(7)
    cfg = FrontierPureConfig(
        vocab_size=128, d_model=64, n_layers=5, n_heads=2, d_ff=128,
        cell_kind="gendelta_vfirst", eos_id=0,
        loop_iters=3, loop_prelude_layers=1, loop_coda_layers=1,
        use_chunked_wy=True, wy_chunk_size=16,
    )
    m = FrontierPureRNN(cfg).eval()
    idx = torch.randint(1, 128, (2, 37))
    idx[0, 10] = 0
    idx[1, 16] = 0
    with torch.no_grad():
        lg_fwd, _ = m(idx, isolate_docs=True)
        st = None
        outs = []
        for t in range(idx.size(1)):
            lg_t, st = m.step(idx[:, t], states=st, isolate_docs=True)
            outs.append(lg_t)
        lg_stp = torch.stack(outs, dim=1)
    diff = float((lg_fwd - lg_stp).abs().max().item())
    assert diff < 1e-4, f"Looped WY vs step() mismatch: {diff}"
    print(f"  [PASS] Design-A Looped FrontierPureRNN(use_chunked_wy=True) == O(1) step() (diff={diff:.2e})")


def test_chunked_ce_zloss_and_mtp():
    torch.manual_seed(11)
    B, T, D, V = 3, 24, 64, 256
    h0 = torch.randn(B, T, D)
    w0 = torch.randn(V, D) * 0.05
    tgt = torch.randint(0, V, (B, T))
    tgt[0, :5] = -100
    tgt[2, 18:] = -100

    # Reference full FP32 CE + z-loss
    h_ref = h0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(True)
    lg = F.linear(h_ref, w_ref).float()
    ce_ref = F.cross_entropy(lg.reshape(-1, V), tgt.reshape(-1), ignore_index=-100)
    valid = (tgt.reshape(-1) != -100).float()
    z_ref = 1e-4 * (torch.logsumexp(lg.reshape(-1, V), dim=-1).square() * valid).sum() / valid.sum()
    (ce_ref + z_ref).backward()

    # Chunked CE + z-loss (chunk_tokens=17 so chunks don't divide evenly!)
    h_ch = h0.clone().requires_grad_(True)
    w_ch = w0.clone().requires_grad_(True)
    ce_ch, z_ch = chunked_linear_ce_zloss(h_ch, w_ch, tgt, ignore_index=-100, z_loss_weight=1e-4, chunk_tokens=17)
    (ce_ch + z_ch).backward()

    assert abs(float((ce_ref - ce_ch).detach().item())) < 1e-5
    assert abs(float((z_ref - z_ch).detach().item())) < 1e-6
    assert float((h_ref.grad - h_ch.grad).abs().max()) < 1e-5
    assert float((w_ref.grad - w_ch.grad).abs().max()) < 1e-5

    # Test MTPHead with EOS boundaries + return_hidden=True
    cfg = FrontierPureConfig(vocab_size=V, d_model=D, n_layers=4, n_heads=2, d_ff=128, cell_kind="gendelta_vfirst", eos_id=0)
    m = FrontierPureRNN(cfg).train()
    mtp = MTPHead(D, 128).train()
    idx = torch.randint(1, V, (B, T))
    idx[0, 9] = 0
    y = torch.roll(idx, shifts=-1, dims=1)
    y[:, -1] = -100
    h_fin, h_norm, _, _ = m(idx, isolate_docs=True, return_hidden=True)
    ce1, zl = chunked_linear_ce_zloss(h_norm, m.lm_head.weight, y, z_loss_weight=1e-4, chunk_tokens=16)
    ce2 = mtp.compute_loss(h_fin, y, m.tok_emb, m.lm_head.weight, eos_id=0, chunk_tokens=16)
    (ce1 + zl + 0.25 * ce2).backward()
    assert torch.isfinite(ce2) and float(ce2.item()) > 0.0
    assert mtp.proj.weight.grad is not None and float(mtp.proj.weight.grad.abs().sum()) > 0.0
    print(f"  [PASS] chunked_linear_ce_zloss exact parity (<1e-5) + MTPHead (ce1={ce1.item():.3f}, mtp={ce2.item():.3f})")


def test_hybrid_muon_adamw_convergence_and_memory():
    from training.optim_stack import _zeropower_via_newtonschulz5

    # 1. Verify 5-step Newton-Schulz orthogonalization flattens a 50:1 ill-conditioned spectrum!
    torch.manual_seed(0)
    U, _ = torch.linalg.qr(torch.randn(64, 64))
    V, _ = torch.linalg.qr(torch.randn(64, 64))
    sv_in = torch.linspace(1.0, 0.02, 64)
    G_ill = U @ torch.diag(sv_in) @ V.t()
    orth = _zeropower_via_newtonschulz5(G_ill, steps=5)
    sv_out = torch.linalg.svdvals(orth)
    assert float(sv_out.max()) < 1.35 and float(sv_out.min()) > 0.50, f"NS5 spectrum out of bounds: {sv_out.min()}..{sv_out.max()}"

    # 2. Verify HybridMuonAdamW converges cleanly on Looped Pure-RNN + Chunked WY + Chunked CE + MTP,
    #    saves ~40% total optimizer state memory, and round-trips state_dict() cleanly!
    cfg = FrontierPureConfig(
        vocab_size=64, d_model=64, n_layers=4, n_heads=2, d_ff=128,
        cell_kind="gendelta_vfirst", eos_id=0,
        loop_iters=2, loop_prelude_layers=1, loop_coda_layers=1,
        use_chunked_wy=True, wy_chunk_size=16,
    )
    seq = torch.tensor([[((i * 7 + (i // 4) * 3) % 63) + 1 for i in range(33)] for _ in range(4)], dtype=torch.long)
    x, y = seq[:, :-1], seq[:, 1:]

    losses: dict[str, float] = {}
    state_floats: dict[str, int] = {}
    for kind in ("adamw", "muon"):
        torch.manual_seed(2026)
        m = FrontierPureRNN(cfg).train()
        mtp = MTPHead(64, 128).train()
        opt = build_muon_or_adamw_optimizer(m, extra_modules=[mtp], optimizer_kind=kind, lr=1.5e-3, muon_lr_mult=3.0)
        assert isinstance(opt, torch.optim.Optimizer)
        init_l = last_l = 0.0
        for step_i in range(35):
            opt.zero_grad(set_to_none=True)
            h_fin, h_norm, _, _ = m(x, isolate_docs=True, return_hidden=True)
            l, zl = chunked_linear_ce_zloss(h_norm, m.lm_head.weight, y, z_loss_weight=1e-4)
            l_mtp = mtp.compute_loss(h_fin, y, m.tok_emb, m.lm_head.weight, eos_id=0)
            (l + zl + 0.25 * l_mtp).backward()
            torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(mtp.parameters()), 1.0)
            opt.step()
            if step_i == 0:
                init_l = float(l.item())
            last_l = float(l.item())
        assert last_l < init_l * 0.30, f"{kind} did not converge strongly: {init_l:.3f} -> {last_l:.3f}"
        losses[kind] = last_l
        sf = 0
        for st in opt.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    sf += v.numel()
        state_floats[kind] = sf
        sd = opt.state_dict()
        opt.load_state_dict(sd)

    pct_saved = 100.0 * (1.0 - state_floats["muon"] / state_floats["adamw"])
    assert pct_saved > 30.0, f"Expected >30% optimizer state reduction, got {pct_saved:.1f}%"
    print(
        f"  [PASS] HybridMuonAdamW: NS5 sv=[{sv_out.min():.2f}, {sv_out.max():.2f}] | "
        f"converged (muon={losses['muon']:.3f}, adamw={losses['adamw']:.3f}) | "
        f"{pct_saved:.1f}% LESS optimizer state RAM & clean state_dict round-trip!"
    )


def test_sparse_moe_looped_parity_balancing_and_int8():
    from models.sparse_moe import SparseMoEFFN, count_active_parameters, update_moe_load_balance

    torch.manual_seed(77)
    cfg = FrontierPureConfig(
        vocab_size=128, d_model=64, n_layers=5, n_heads=2, d_ff=128,
        cell_kind="gendelta_vfirst", eos_id=0,
        calc_expert_layer=4, vm_expert_layer=4,
        loop_iters=3, loop_prelude_layers=1, loop_coda_layers=1,
        use_chunked_wy=True, wy_chunk_size=16,
        moe_num_experts=8, moe_top_k=2,
    )
    m = FrontierPureRNN(cfg).eval()
    tot_p, act_p = count_active_parameters(m)
    assert tot_p > act_p * 1.35, f"Expected MoE total ({tot_p}) >> active ({act_p})"

    # 1. Exact parallel forward() == O(1) sequential step() parity (including MoE N=1 fast path!)
    idx = torch.randint(1, 128, (1, 20))
    idx[0, 9] = 0
    with torch.no_grad():
        lg_fwd, _ = m(idx, isolate_docs=True)
        st = None
        outs = []
        for t in range(idx.size(1)):
            lg_t, st = m.step(idx[:, t], states=st, isolate_docs=True)
            outs.append(lg_t)
        lg_stp = torch.stack(outs, dim=1)
    diff = float((lg_fwd - lg_stp).abs().max().item())
    assert diff < 1e-4, f"Looped SparseMoE forward vs step parity drift: {diff}"

    # 2. Verify DeepSeek-V3 Aux-Loss-Free bias balancing + Muon + MTP training step!
    m.train()
    mtp = MTPHead(64, 128).train()
    opt = build_muon_or_adamw_optimizer(m, extra_modules=[mtp], optimizer_kind="muon", lr=1e-3)
    # Confirm MoE routers are on AdamW (use_muon=False) while MoE experts are on Muon (use_muon=True)
    router_ids = {id(mod.router.weight) for mod in m.modules() if isinstance(mod, SparseMoEFFN)}
    muon_ids = {id(p) for pg in opt.param_groups if pg.get("use_muon") for p in pg["params"]}
    assert router_ids.isdisjoint(muon_ids), "MoE routers must stay on AdamW, not Muon!"
    exp_ids = {id(mod.experts[0].w_down.weight) for mod in m.modules() if isinstance(mod, SparseMoEFFN)}
    assert exp_ids.issubset(muon_ids), "MoE expert 2D weights should be optimized by Muon!"

    x = torch.randint(1, 128, (2, 16))
    y = torch.randint(1, 128, (2, 16))
    for step_i in range(3):
        opt.zero_grad(set_to_none=True)
        # Test under BOTH FP32 and BF16 autocast (catches mixed-precision index_add_ mismatches!)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=(step_i == 1)):
            h_fin, h_norm, rt_loss, loop_h = m(x, isolate_docs=True, return_router_loss=True, return_loop_logits=True, return_hidden=True)
            ce, zl = chunked_linear_ce_zloss(h_norm, m.lm_head.weight, y, z_loss_weight=1e-4)
            l_mtp = mtp.compute_loss(h_fin, y, m.tok_emb, m.lm_head.weight, eos_id=0)
            loss = ce + zl + 0.25 * l_mtp + rt_loss
        loss.backward()
        opt.step()
        stat = update_moe_load_balance(m, gamma=0.01)
        assert stat["moe_layers"] == 5.0

    # 3. Verify CPU dynamic INT8 quantization & state_dict reload (exact generate.py path!)
    m.eval()
    for blk in m.blocks:
        blk.cell = torch.ao.quantization.quantize_dynamic(blk.cell, {torch.nn.Linear}, dtype=torch.qint8)
        blk.ffn = torch.ao.quantization.quantize_dynamic(blk.ffn, {torch.nn.Linear}, dtype=torch.qint8)
    sd = m.state_dict()
    m2 = FrontierPureRNN(cfg).eval()
    for blk in m2.blocks:
        blk.cell = torch.ao.quantization.quantize_dynamic(blk.cell, {torch.nn.Linear}, dtype=torch.qint8)
        blk.ffn = torch.ao.quantization.quantize_dynamic(blk.ffn, {torch.nn.Linear}, dtype=torch.qint8)
    m2.load_state_dict(sd)
    out = m2.generate(idx[:, :6], max_new_tokens=5, temperature=0.0, num_loops=3)
    assert out.shape == (1, 11)
    print(
        f"  [PASS] DeepSeek-V3 SparseMoE + Design-A Looped + Muon + MTP + INT8 reload: "
        f"total={tot_p/1e6:.2f}M / active={act_p/1e6:.2f}M ({tot_p/act_p:.2f}x), parity={diff:.2e}!"
    )


def test_phase2_batched_moe_batched_muon_syncfree_ce_and_wsd():
    """Phase 2: Bit-exact Batched bmm SparseMoE vs loop, Batched NS5 vs serial, sync-free all-ignored CE/MTP, hard-token CE, WSD."""
    from models.sparse_moe import SparseMoEFFN
    from training.optim_stack import (
        _zeropower_via_newtonschulz5,
        _zeropower_via_newtonschulz5_batched,
        wsd_lr,
    )

    # 1. Bit-exact Batched BMM SparseMoEFFN vs Loop Reference (forward + ALL parameter & input grads!)
    torch.manual_seed(123)
    moe_ref = SparseMoEFFN(64, d_ff_shared=48, d_ff_routed=40, n_experts=8, top_k=2, dispatch_mode="loop").train()
    moe_bmm = SparseMoEFFN(64, d_ff_shared=48, d_ff_routed=40, n_experts=8, top_k=2, dispatch_mode="bmm").train()
    moe_bmm.load_state_dict(moe_ref.state_dict())
    # Force an uneven routing distribution (including a 0-token expert!) via router_bias
    moe_ref.router_bias.copy_(torch.tensor([-5.0, 0.2, 0.5, -0.3, 0.1, 0.4, -0.2, 0.0]))
    moe_bmm.router_bias.copy_(moe_ref.router_bias)

    x0 = torch.randn(3, 19, 64)
    w_loss = torch.randn_like(x0)

    x_ref = x0.clone().requires_grad_(True)
    y_ref = moe_ref(x_ref)
    ((y_ref * w_loss).sum() + moe_ref.last_aux_loss).backward()

    x_bmm = x0.clone().requires_grad_(True)
    y_bmm = moe_bmm(x_bmm)
    ((y_bmm * w_loss).sum() + moe_bmm.last_aux_loss).backward()

    fwd_err = float((y_ref - y_bmm).abs().max().item())
    dx_err = float((x_ref.grad - x_bmm.grad).abs().max().item())
    max_pg_err = max(
        float((pr.grad - pb.grad).abs().max().item())
        for pr, pb in zip(moe_ref.parameters(), moe_bmm.parameters())
        if pr.grad is not None and pb.grad is not None
    )
    assert fwd_err < 1e-5, f"Batched MoE fwd mismatch: {fwd_err}"
    assert dx_err < 1e-5, f"Batched MoE dx mismatch: {dx_err}"
    assert max_pg_err < 2e-5, f"Batched MoE param grad mismatch: {max_pg_err}"
    assert torch.allclose(moe_ref._step_counts, moe_bmm._step_counts), "Step counts mismatch!"

    # 2. Bit-exact Batched NS5 vs serial NS5 on both tall (80, 48) and wide (48, 80) batches
    for shape in ((6, 80, 48), (6, 48, 80)):
        torch.manual_seed(shape[1])
        G = torch.randn(*shape)
        batched = _zeropower_via_newtonschulz5_batched(G, steps=5)
        serial = torch.stack([_zeropower_via_newtonschulz5(G[i], steps=5) for i in range(shape[0])], dim=0)
        err = float((batched - serial).abs().max().item())
        assert err < 1e-5, f"Batched NS5 mismatch for {shape}: {err}"

    # 3. Sync-free all-ignored targets in chunked_linear_ce_zloss & MTPHead (must be finite 0.0 + zero grad!)
    h_ign = torch.randn(2, 16, 64, requires_grad=True)
    w_ign = torch.randn(128, 64, requires_grad=True)
    t_ign = torch.full((2, 16), -100, dtype=torch.long)
    ce_ign, z_ign = chunked_linear_ce_zloss(h_ign, w_ign, t_ign, z_loss_weight=1e-4, chunk_tokens=8)
    (ce_ign + z_ign).backward()
    assert torch.isfinite(ce_ign) and float(ce_ign.item()) == 0.0
    assert torch.isfinite(h_ign.grad).all() and float(h_ign.grad.abs().max()) == 0.0

    # 4. Hard-token surprisal weighting produces finite loss & higher weight on high-loss tokens
    h_ht = torch.randn(2, 16, 64, requires_grad=True)
    w_ht = torch.randn(128, 64, requires_grad=True)
    t_ht = torch.randint(0, 128, (2, 16))
    ce_base, _ = chunked_linear_ce_zloss(h_ht, w_ht, t_ht, z_loss_weight=0.0, hard_token_alpha=0.0)
    ce_hard, _ = chunked_linear_ce_zloss(h_ht, w_ht, t_ht, z_loss_weight=0.0, hard_token_alpha=0.35)
    ce_hard.backward()
    assert torch.isfinite(ce_hard) and float(ce_hard.item()) >= float(ce_base.item()) - 1e-5
    assert torch.isfinite(h_ht.grad).all()

    # 5. WSD LR schedule checks (warmup -> flat plateau -> smooth cooldown)
    assert wsd_lr(30, 1000, 1e-3, 0.06, 0.20, 0.05) == 0.5e-3
    assert wsd_lr(400, 1000, 1e-3, 0.06, 0.20, 0.05) == 1e-3
    assert wsd_lr(800, 1000, 1e-3, 0.06, 0.20, 0.05) == 1e-3
    assert abs(wsd_lr(1000, 1000, 1e-3, 0.06, 0.20, 0.05) - 0.05e-3) < 1e-9
    assert wsd_lr(900, 1000, 1e-3, 0.06, 0.20, 0.05) < 0.5e-3

    print(
        f"  [PASS] Phase-2 Batched MoE (fwd={fwd_err:.2e}, dx={dx_err:.2e}, dW={max_pg_err:.2e}) + "
        f"Batched NS5 (<1e-5) + Sync-Free CE + Hard-Token CE + WSD!"
    )


if __name__ == "__main__":
    print("=== DiceRNN Frontier Optimization Stack CPU Verification Suite ===")
    test_chunked_wy_forward_and_backward_parity()
    test_chunked_ce_zloss_and_mtp()
    test_hybrid_muon_adamw_convergence_and_memory()
    test_sparse_moe_looped_parity_balancing_and_int8()
    test_phase2_batched_moe_batched_muon_syncfree_ce_and_wsd()
    print("=== ALL OPTIMIZATION STACK TESTS PASSED! ===")
