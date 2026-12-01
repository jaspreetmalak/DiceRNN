"""
Verify & Benchmark 2D Row-Tiled `gendelta_hip` (`TY in {1, 2, 4, 8}`) + End-to-End DiceRNN-vNext!
  1. Bit-exact forward + all-7-gradient parity vs `ty=1` (DH=32 & DH=64, multi-EOS resets).
  2. Isolated `gendelta_hip` fwd / bwd / total ms/call at B=16, H=8, T=512, DH=64 for TY={1, 2, 4, 8}.
  3. End-to-End DiceRNN-vNext (16,384 tok/step, R=3 -> 16 eff L, 66.2M/36.6M MoE + Muon + MTP):
       - Phase-1 Baseline (`ty=1`, loop MoE, eager, full BPTT)
       - Phase-2 + Tiled `ty=4` + `--compile blocks` (full BPTT)
       - Phase-2 + Tiled `ty=8` + `--compile blocks` (full BPTT)
       - Phase-2 + Tiled best `ty` + `--compile blocks` + Huginn TBPTT (`loop_bptt=2`)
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

from hip_kernels.frontier_pure_hip import gendelta_hip, set_gendelta_ty
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from models.sparse_moe import SparseMoEFFN, update_moe_load_balance
from training.optim_stack import MTPHead, build_muon_or_adamw_optimizer, chunked_linear_ce_zloss
from training.train_flagship_multi_expert import make_vm_nop_targets
from training.train_flagship_neural_alu import make_story_nop_targets


def _sync():
    torch.cuda.synchronize()


def verify_and_bench_gendelta_tiled(dev: torch.device) -> dict:
    print("\n=== 1. Exact Parity Check: gendelta_hip TY={2, 4, 8} vs TY=1 (DH=32 & DH=64, multi-EOS) ===")
    parity_out = {}
    for dh in (32, 64):
        torch.manual_seed(100 + dh)
        B, H, T = 2, 4, 67
        q0 = F.normalize(torch.randn(B, H, T, dh, device=dev), dim=-1)
        k0 = F.normalize(torch.randn(B, H, T, dh, device=dev), dim=-1)
        a0 = F.normalize(torch.randn(B, H, T, dh, device=dev), dim=-1)
        v0 = torch.randn(B, H, T, dh, device=dev) * 0.5
        g0 = torch.sigmoid(torch.randn(B, H, T, dh, device=dev) + 1.0)
        be0 = 2.0 * torch.sigmoid(torch.randn(B, H, T, device=dev))
        bw0 = 2.0 * torch.sigmoid(torch.randn(B, H, T, device=dev))
        rst = torch.zeros(B, T, device=dev, dtype=torch.bool)
        rst[0, 0] = True
        rst[0, 11] = True
        rst[0, 32] = True
        rst[1, 19] = True
        w_l = torch.randn(B, H, T, dh, device=dev)

        ref_in = [t.clone().detach().requires_grad_(True) for t in (q0, k0, a0, v0, g0, be0, bw0)]
        y_ref = gendelta_hip(*ref_in, reset_mask=rst, ty=1)
        (y_ref * w_l).sum().backward()

        for ty in (2, 4, 8):
            if dh % ty != 0:
                continue
            cur_in = [t.clone().detach().requires_grad_(True) for t in (q0, k0, a0, v0, g0, be0, bw0)]
            y_cur = gendelta_hip(*cur_in, reset_mask=rst, ty=ty)
            (y_cur * w_l).sum().backward()
            fwd_err = float((y_cur - y_ref).abs().max().item())
            max_g = max(float((r.grad - c.grad).abs().max().item()) for r, c in zip(ref_in, cur_in))
            assert fwd_err < 1e-5, f"DH={dh} TY={ty} fwd err={fwd_err}"
            assert max_g < 1e-4, f"DH={dh} TY={ty} grad err={max_g}"
            parity_out[f"dh{dh}_ty{ty}"] = {"fwd_err": fwd_err, "max_grad_err": max_g}
            print(f"  [PASS] DH={dh} TY={ty}: fwd_err={fwd_err:.2e}, max_grad_err={max_g:.2e}")

    print("\n=== 2. Isolated gendelta_hip Speedup (B=16, H=8, T=512, DH=64) ===")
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
    for ty in (1, 2, 4, 8):
        # Warmup
        for _ in range(3):
            ins = [t.detach().requires_grad_(True) for t in (q0, k0, a0, v0, g0, be0, bw0)]
            y = gendelta_hip(*ins, reset_mask=rst, ty=ty)
            y.backward(dy0)
        _sync()

        n_it = 12
        fwd_acc = bwd_acc = 0.0
        for _ in range(n_it):
            ins = [t.detach().requires_grad_(True) for t in (q0, k0, a0, v0, g0, be0, bw0)]
            _sync(); t0 = time.perf_counter()
            y = gendelta_hip(*ins, reset_mask=rst, ty=ty)
            _sync(); t1 = time.perf_counter()
            y.backward(dy0)
            _sync(); t2 = time.perf_counter()
            fwd_acc += t1 - t0
            bwd_acc += t2 - t1
        fwd_ms = 1000.0 * fwd_acc / n_it
        bwd_ms = 1000.0 * bwd_acc / n_it
        tot_ms = fwd_ms + bwd_ms
        timings[f"ty{ty}"] = {
            "fwd_ms": round(fwd_ms, 2),
            "bwd_ms": round(bwd_ms, 2),
            "total_ms": round(tot_ms, 2),
        }
        print(f"  [gendelta_hip TY={ty}] fwd={fwd_ms:6.2f} ms | bwd={bwd_ms:6.2f} ms | total={tot_ms:6.2f} ms")

    base_tot = timings["ty1"]["total_ms"]
    base_bwd = timings["ty1"]["bwd_ms"]
    for k, v in timings.items():
        v["speedup_total"] = round(base_tot / max(1e-6, v["total_ms"]), 2)
        v["speedup_bwd"] = round(base_bwd / max(1e-6, v["bwd_ms"]), 2)
    best_ty = min((1, 2, 4, 8), key=lambda ty: timings[f"ty{ty}"]["total_ms"])
    print(f"  --> Best isolated gendelta_hip: TY={best_ty} ({timings[f'ty{best_ty}']['speedup_total']}x total, {timings[f'ty{best_ty}']['speedup_bwd']}x bwd!)")
    return {"parity": parity_out, "timings": timings, "best_ty": best_ty}


def bench_end_to_end(dev: torch.device, amp_dtype: torch.dtype, best_ty: int) -> dict:
    print("\n=== 3. End-to-End DiceRNN-vNext (16x2x512 = 16,384 tok/step, R=3 -> 16 eff L) ===")
    B, T, grad_accum = 16, 512, 2
    toks_per_step = B * T * grad_accum
    use_scaler = (amp_dtype == torch.float16)

    configs = [
        ("phase1_ty1_loop_eager", 1, "loop", "none", 0),
        ("phase2_ty4_compile_blocks", 4, "auto", "blocks", 0),
        ("phase2_ty8_compile_blocks", 8, "auto", "blocks", 0),
        (f"phase2_ty{best_ty}_compile_blocks_tbptt2", best_ty, "auto", "blocks", 2),
    ]
    out = {}
    for name, ty, dmode, comp, bptt in configs:
        torch.cuda.empty_cache()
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

        for _ in range(3):
            _one_step()
        _sync()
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
            "step_ms": round(dt * 1000.0, 1),
            "tok_per_s": round(tps, 1),
            "peak_vram_gb": round(vram_gb, 2),
            "breakdown": bd,
        }
        print(
            f"  [{name:34s}] {tps:8.1f} tok/s | {dt*1000:6.1f} ms/step "
            f"(fwd={bd['fwd_ms']}, ce={bd['ce_mtp_ms']}, bwd={bd['bwd_ms']}, opt={bd['opt_ms']}) | VRAM={vram_gb:.2f} GB"
        )
        del model, mtp, opt
        torch.cuda.empty_cache()

    base_tps = out["phase1_ty1_loop_eager"]["tok_per_s"]
    for v in out.values():
        v["speedup_vs_phase1"] = round(v["tok_per_s"] / base_tps, 2)
    return out


def main():
    assert torch.cuda.is_available()
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    print(f"2D Row-Tiled GenDelta + Phase-2 End-to-End Benchmark | GPU={gpu_name} | AMP={amp_dtype}")

    gd = verify_and_bench_gendelta_tiled(dev)
    e2e = bench_end_to_end(dev, amp_dtype, best_ty=gd["best_ty"])
    rep = {"gpu": gpu_name, "amp_dtype": str(amp_dtype), "gendelta_tiled": gd, "end_to_end": e2e}
    out_p = REPO_ROOT / "results_pure_frontier" / "gpu_phase2_gendelta_tiled_bench.json"
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
