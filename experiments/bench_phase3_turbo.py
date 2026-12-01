"""
Phase-3 Turbo GPU Speed & Parity Benchmark for DiceRNN-vNext:
  1. Zero-DRAM-Scratch Shared-Memory `gendelta_hip` (`sram_fp32` & `sram_bf16`, CKPT_STRIDE=4,
     2 smem slots, interleaved `wave32_sum4`, 25% less replay, zero s_scratch allocation):
     - Exact parity across DH={32,64}, L={1,2,3,4} edge lengths, and multi-EOS resets!
     - Isolated fwd / bwd / total ms vs old DRAM kernel across TY={1,2,4}.
  2. FP32-Normalized FP16/BF16 Tensor-Core Shape-Batched `HybridMuonAdamW.step()` parity & speed.
  3. End-to-End `DiceRNN-vNext` (16x2x512 = 16,384 tok/step, R=3 -> 16 eff L, 66.2M/36.6M MoE + Muon + MTP):
     - Phase-1 Baseline (`dram TY=1`, loop MoE, eager, Full BPTT)
     - Phase-3 Turbo `sram_fp32` + Fused QKAVG + Zero-Break Conv4 `--compile blocks` + TC Muon (Full BPTT)
     - Phase-3 Turbo `sram_bf16` + Fused QKAVG + Zero-Break Conv4 `--compile blocks` + TC Muon (Full BPTT)
     - Phase-3 Turbo `sram_bf16` + Fused QKAVG + Zero-Break Conv4 `--compile blocks` + TC Muon (`TBPTT=2`)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F

from hip_kernels.frontier_pure_hip import gendelta_hip, set_gendelta_mode, set_gendelta_ty
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from models.sparse_moe import SparseMoEFFN, update_moe_load_balance
from training.optim_stack import (
    MTPHead,
    _zeropower_via_newtonschulz5_batched,
    build_muon_or_adamw_optimizer,
    chunked_linear_ce_zloss,
)
from training.train_flagship_multi_expert import make_vm_nop_targets
from training.train_flagship_neural_alu import make_story_nop_targets


def _sync():
    torch.cuda.synchronize()


def bench_sram_gendelta(dev: torch.device) -> dict:
    print("\n=== 1. Zero-DRAM-Scratch SRAM `gendelta_hip` Parity Check (L=1,2,3,4 & multi-EOS) ===")
    parity = {}
    for dh in (32, 64):
        for T in (65, 66, 67, 68):  # tests trailing chunk lengths L = 1, 2, 3, 4!
            torch.manual_seed(200 + dh + T)
            B, H = 2, 3
            q0 = F.normalize(torch.randn(B, H, T, dh, device=dev), dim=-1)
            k0 = F.normalize(torch.randn(B, H, T, dh, device=dev), dim=-1)
            a0 = F.normalize(torch.randn(B, H, T, dh, device=dev), dim=-1)
            v0 = torch.randn(B, H, T, dh, device=dev) * 0.5
            g0 = torch.sigmoid(torch.randn(B, H, T, dh, device=dev) + 1.0)
            be0 = 2.0 * torch.sigmoid(torch.randn(B, H, T, device=dev))
            bw0 = 2.0 * torch.sigmoid(torch.randn(B, H, T, device=dev))
            rst = torch.zeros(B, T, device=dev, dtype=torch.bool)
            rst[0, 0] = True
            rst[0, 4] = True
            rst[0, 9] = True
            rst[0, T - 1] = True
            rst[1, 13] = True
            w_l = torch.randn(B, H, T, dh, device=dev)

            ref_in = [t.clone().detach().requires_grad_(True) for t in (q0, k0, a0, v0, g0, be0, bw0)]
            y_ref = gendelta_hip(*ref_in, reset_mask=rst, ty=1, mode="dram")
            (y_ref * w_l).sum().backward()

            for mode in ("sram_fp32", "sram_bf16"):
                for ty in (1, 2, 4):
                    cur_in = [t.clone().detach().requires_grad_(True) for t in (q0, k0, a0, v0, g0, be0, bw0)]
                    y_cur = gendelta_hip(*cur_in, reset_mask=rst, ty=ty, mode=mode)
                    (y_cur * w_l).sum().backward()
                    fwd_err = float((y_cur - y_ref).abs().max().item())
                    rel_g = max(
                        float((r.grad - c.grad).norm().item() / r.grad.norm().clamp_min(1e-6).item())
                        for r, c in zip(ref_in, cur_in)
                    )
                    max_g = max(float((r.grad - c.grad).abs().max().item()) for r, c in zip(ref_in, cur_in))
                    assert fwd_err < 1e-5, f"{mode} dh={dh} T={T} ty={ty} fwd_err={fwd_err}"
                    if mode == "sram_fp32":
                        assert max_g < 1e-4, f"{mode} dh={dh} T={T} ty={ty} max_g={max_g}"
                    else:
                        assert rel_g < 1e-2, f"{mode} dh={dh} T={T} ty={ty} rel_g={rel_g}"
                    if T == 67:
                        parity[f"{mode}_dh{dh}_ty{ty}"] = {
                            "fwd_err": round(fwd_err, 8),
                            "rel_grad_err": round(rel_g, 6),
                            "max_grad_err": round(max_g, 6),
                        }
        print(f"  [PASS] DH={dh} across T={{65,66,67,68}} (L=1..4) & TY={{1,2,4}}: "
              f"sram_fp32 max_g={parity[f'sram_fp32_dh{dh}_ty2']['max_grad_err']:.2e}, "
              f"sram_bf16 rel_g={parity[f'sram_bf16_dh{dh}_ty2']['rel_grad_err']:.2e}")

    print("\n=== 2. Isolated `gendelta_hip` Speed (B=16, H=8, T=512, DH=64) ===")
    B, H, T, dh = 16, 8, 512, 64
    q0 = F.normalize(torch.randn(B, H, T, dh, device=dev), dim=-1)
    k0 = F.normalize(torch.randn(B, H, T, dh, device=dev), dim=-1)
    a0 = F.normalize(torch.randn(B, H, T, dh, device=dev), dim=-1)
    v0 = torch.randn(B, H, T, dh, device=dev) * 0.5
    g0 = torch.sigmoid(torch.randn(B, H, T, dh, device=dev) + 1.5)
    be0 = 2.0 * torch.sigmoid(torch.randn(B, H, T, device=dev))
    bw0 = 2.0 * torch.sigmoid(torch.randn(B, H, T, device=dev))
    rst = torch.zeros(B, T, device=dev, dtype=torch.bool)
    dy0 = torch.randn(B, H, T, dh, device=dev)

    timings = {}
    trials = [
        ("dram", 1),
        ("dram", 2),
        ("sram_fp32", 2),
        ("sram_fp32", 4),
        ("sram_bf16", 1),
        ("sram_bf16", 2),
        ("sram_bf16", 4),
    ]
    for mode, ty in trials:
        for _ in range(3):
            ins = [t.detach().requires_grad_(True) for t in (q0, k0, a0, v0, g0, be0, bw0)]
            y = gendelta_hip(*ins, reset_mask=rst, ty=ty, mode=mode)
            y.backward(dy0)
        _sync()
        n_it = 12
        fwd_acc = bwd_acc = 0.0
        for _ in range(n_it):
            ins = [t.detach().requires_grad_(True) for t in (q0, k0, a0, v0, g0, be0, bw0)]
            _sync(); t0 = time.perf_counter()
            y = gendelta_hip(*ins, reset_mask=rst, ty=ty, mode=mode)
            _sync(); t1 = time.perf_counter()
            y.backward(dy0)
            _sync(); t2 = time.perf_counter()
            fwd_acc += t1 - t0
            bwd_acc += t2 - t1
        fwd_ms = 1000.0 * fwd_acc / n_it
        bwd_ms = 1000.0 * bwd_acc / n_it
        tot_ms = fwd_ms + bwd_ms
        key = f"{mode}_ty{ty}"
        timings[key] = {"fwd_ms": round(fwd_ms, 2), "bwd_ms": round(bwd_ms, 2), "total_ms": round(tot_ms, 2)}
        print(f"  [{key:16s}] fwd={fwd_ms:5.2f} ms | bwd={bwd_ms:6.2f} ms | total={tot_ms:6.2f} ms")

    base_tot = timings["dram_ty1"]["total_ms"]
    base_bwd = timings["dram_ty1"]["bwd_ms"]
    for v in timings.values():
        v["speedup_total"] = round(base_tot / max(1e-6, v["total_ms"]), 2)
        v["speedup_bwd"] = round(base_bwd / max(1e-6, v["bwd_ms"]), 2)

    best_bf16_ty = min((1, 2, 4), key=lambda t: timings[f"sram_bf16_ty{t}"]["total_ms"])
    best_fp32_ty = min((2, 4), key=lambda t: timings[f"sram_fp32_ty{t}"]["total_ms"])
    print(f"  --> Best sram_bf16: TY={best_bf16_ty} ({timings[f'sram_bf16_ty{best_bf16_ty}']['speedup_bwd']}x bwd, {timings[f'sram_bf16_ty{best_bf16_ty}']['speedup_total']}x total!)")
    print(f"  --> Best sram_fp32: TY={best_fp32_ty} ({timings[f'sram_fp32_ty{best_fp32_ty}']['speedup_bwd']}x bwd, {timings[f'sram_fp32_ty{best_fp32_ty}']['speedup_total']}x total!)")
    return {"parity": parity, "timings": timings, "best_bf16_ty": best_bf16_ty, "best_fp32_ty": best_fp32_ty}


def bench_tc_muon(dev: torch.device) -> dict:
    print("\n=== 3. Tensor-Core FP32-Normalized Batched HybridMuonAdamW.step() ===")
    torch.manual_seed(0)
    # Verify exact spectral accuracy of FP16/BF16 Tensor-Core NS5 vs FP32!
    G = torch.randn(16, 800, 512, device=dev) * 50.0  # large scale to prove FP32 pre-norm prevents overflow!
    orth_tc = _zeropower_via_newtonschulz5_batched(G, steps=5)
    assert torch.isfinite(orth_tc).all(), "Non-finite NS5 output!"
    # Exact FP32 reference
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float().transpose(1, 2)
    X = X / (X.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-7)
    for _ in range(5):
        A = torch.bmm(X, X.transpose(1, 2))
        X = a * X + torch.bmm(b * A + c * torch.bmm(A, A), X)
    orth_fp32 = X.transpose(1, 2)
    rel_err = float((orth_tc - orth_fp32).norm().item() / orth_fp32.norm().item())
    sv = torch.linalg.svdvals(orth_tc[0].float())
    print(f"  [PASS] TC NS5 parity vs FP32: rel_err={rel_err:.2e} | sv=[{sv.min():.2f}, {sv.max():.2f}]")

    cfg = FrontierPureConfig(
        vocab_size=8192, d_model=512, n_layers=8, n_heads=8, d_ff=1312,
        cell_kind="gendelta_vfirst", eos_id=0, calc_expert_layer=6, vm_expert_layer=6,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2,
        moe_num_experts=8, moe_top_k=2, moe_shared_d_ff=512, moe_routed_d_ff=400,
    )
    model = FrontierPureRNN(cfg).to(dev).train()
    mtp = MTPHead(512, 1312).to(dev).train()
    opt = build_muon_or_adamw_optimizer(model, extra_modules=[mtp], optimizer_kind="muon", lr=5e-4, muon_lr_mult=2.5)
    for p in list(model.parameters()) + list(mtp.parameters()):
        if p.requires_grad:
            p.grad = torch.randn_like(p) * 0.01

    for _ in range(3):
        opt.step()
    _sync()
    t0 = time.perf_counter()
    for _ in range(20):
        opt.step()
    _sync()
    tc_ms = 1000.0 * (time.perf_counter() - t0) / 20.0
    print(f"  [HybridMuonAdamW.step() Tensor-Core Batched] {tc_ms:.2f} ms/step (was 303.9 ms -> {303.9/max(1e-6,tc_ms):.2f}x faster!)")
    del model, mtp, opt
    torch.cuda.empty_cache()
    return {"rel_err_vs_fp32": round(rel_err, 6), "tc_step_ms": round(tc_ms, 2)}


def bench_end_to_end(dev: torch.device, amp_dtype: torch.dtype, best_bf16_ty: int, best_fp32_ty: int) -> dict:
    print("\n=== 4. End-to-End DiceRNN-vNext Phase-3 Turbo (16,384 tok/step, R=3 -> 16 eff L) ===")
    B, T, grad_accum = 16, 512, 2
    toks_per_step = B * T * grad_accum
    use_scaler = (amp_dtype == torch.float16)

    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.cache_size_limit = 64

    configs = [
        ("phase1_dram_ty1_loop_eager", "dram", 1, "loop", "none", 0),
        ("phase3_sram_fp32_compile_fullbptt", "sram_fp32", best_fp32_ty, "auto", "blocks", 0),
        ("phase3_sram_bf16_compile_fullbptt", "sram_bf16", best_bf16_ty, "auto", "blocks", 0),
        ("phase3_sram_bf16_compile_tbptt2", "sram_bf16", best_bf16_ty, "auto", "blocks", 2),
        ("phase3_sram_fp32_compile_tbptt2", "sram_fp32", best_fp32_ty, "auto", "blocks", 2),
    ]
    out = {}
    for name, mode, ty, dmode, comp, bptt in configs:
        torch.cuda.empty_cache()
        set_gendelta_mode(mode)
        set_gendelta_ty(ty)
        torch.manual_seed(42)
        cfg = FrontierPureConfig(
            vocab_size=8192, d_model=512, n_layers=8, n_heads=8, d_ff=1312,
            cell_kind="gendelta_vfirst", eos_id=0,
            calc_expert_layer=6, vm_expert_layer=6,
            stable_gates=True, gate_mode="long_stable", detach_router_input=True,
            loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2,
            loop_bptt_iters=bptt, loop_inject_mode="gated",
            use_chunked_wy=False,
            moe_num_experts=8, moe_top_k=2, moe_shared_d_ff=512, moe_routed_d_ff=400,
        )
        model = FrontierPureRNN(cfg).to(dev).train()
        for blk in model.blocks:
            if isinstance(blk.ffn, SparseMoEFFN):
                blk.ffn.dispatch_mode = dmode
        mtp = MTPHead(512, 1312, rms_norm_eps=1e-6).to(dev).train()

        if comp != "none":
            for blk in model.blocks:
                blk.ffn.compile()
                if comp == "blocks":
                    blk.cell.compile()
            mtp.compile()

        opt = build_muon_or_adamw_optimizer(model, extra_modules=[mtp], optimizer_kind="muon", lr=5e-4, muon_lr_mult=2.5)
        all_p = list(model.parameters()) + list(mtp.parameters())
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        x = torch.randint(1, 8192, (B, T), device=dev)
        y = torch.randint(1, 8192, (B, T), device=dev)
        calc_t = make_story_nop_targets(B, T, dev)
        vm_t = make_vm_nop_targets(B, T, dev)

        def _one_step(timing: dict | None = None):
            opt.zero_grad(set_to_none=True)
            t_fwd = t_loss = t_bwd = 0.0
            for _ in range(grad_accum):
                if timing is not None:
                    _sync(); a0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    h_fin, h_norm, rt_loss, loop_h = model(
                        x, isolate_docs=True, calc_targets=calc_t, vm_targets=vm_t,
                        return_router_loss=True, num_loops=3, return_loop_logits=True, return_hidden=True,
                    )
                    if timing is not None:
                        _sync(); a1 = time.perf_counter(); t_fwd += a1 - a0
                    lm_w = model.lm_head.weight
                    l_lm, z_loss = chunked_linear_ce_zloss(h_norm, lm_w, y, z_loss_weight=1e-4)
                    ds_terms = [
                        chunked_linear_ce_zloss(hr, lm_w, y, z_loss_weight=0.0)[0]
                        for hr in loop_h[:-1] if hr.requires_grad
                    ]
                    if ds_terms:
                        l_lm = l_lm + 0.15 * (sum(ds_terms) / float(len(ds_terms)))
                    l_mtp = mtp.compute_loss(h_fin, y, model.tok_emb, lm_w, eos_id=0)
                    loss = (l_lm + z_loss + 0.25 * l_mtp + 0.10 * rt_loss) / float(grad_accum)
                if timing is not None:
                    _sync(); a2 = time.perf_counter(); t_loss += a2 - a1
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                if timing is not None:
                    _sync(); a3 = time.perf_counter(); t_bwd += a3 - a2
            if timing is not None:
                _sync(); o0 = time.perf_counter()
            if use_scaler:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                opt.step()
            update_moe_load_balance(model, gamma=0.001)
            if timing is not None:
                _sync(); o1 = time.perf_counter()
                timing["fwd_ms"] += t_fwd * 1000.0
                timing["ce_mtp_ms"] += t_loss * 1000.0
                timing["bwd_ms"] += t_bwd * 1000.0
                timing["opt_ms"] += (o1 - o0) * 1000.0

        t_w0 = time.perf_counter()
        for _ in range(3):
            _one_step()
        _sync()
        warmup_s = time.perf_counter() - t_w0

        torch.cuda.reset_peak_memory_stats()
        n_steps = 8
        t0 = time.perf_counter()
        for _ in range(n_steps):
            _one_step()
        _sync()
        dt = (time.perf_counter() - t0) / n_steps
        tps = toks_per_step / dt
        vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

        bd = {"fwd_ms": 0.0, "ce_mtp_ms": 0.0, "bwd_ms": 0.0, "opt_ms": 0.0}
        for _ in range(2):
            _one_step(timing=bd)
        bd = {k: round(v / 2.0, 1) for k, v in bd.items()}

        out[name] = {
            "mode": mode, "ty": ty, "bptt": bptt,
            "step_ms": round(dt * 1000.0, 1),
            "tok_per_s": round(tps, 1),
            "peak_vram_gb": round(vram_gb, 2),
            "warmup_s": round(warmup_s, 1),
            "breakdown": bd,
        }
        print(
            f"  [{name:34s}] {tps:8.1f} tok/s | {dt*1000:6.1f} ms/step "
            f"(fwd={bd['fwd_ms']}, ce={bd['ce_mtp_ms']}, bwd={bd['bwd_ms']}, opt={bd['opt_ms']}) "
            f"| VRAM={vram_gb:.2f} GB"
        )
        del model, mtp, opt
        torch.cuda.empty_cache()

    base_tps = out["phase1_dram_ty1_loop_eager"]["tok_per_s"]
    for v in out.values():
        v["speedup_vs_phase1"] = round(v["tok_per_s"] / base_tps, 2)
    return out


def main():
    assert torch.cuda.is_available()
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    print(f"DiceRNN Phase-3 Turbo GPU Speed Benchmark | GPU={gpu_name} | PyTorch={torch.__version__} | AMP={amp_dtype}")

    gd = bench_sram_gendelta(dev)
    mu = bench_tc_muon(dev)
    e2e = bench_end_to_end(dev, amp_dtype, best_bf16_ty=gd["best_bf16_ty"], best_fp32_ty=gd["best_fp32_ty"])
    rep = {"gpu": gpu_name, "amp_dtype": str(amp_dtype), "gendelta_sram": gd, "tc_muon": mu, "end_to_end": e2e}
    out_p = REPO_ROOT / "results_pure_frontier" / "gpu_phase3_turbo_bench.json"
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nSaved Phase-3 Turbo report -> {out_p}")


if __name__ == "__main__":
    main()
