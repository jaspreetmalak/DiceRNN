"""
Controlled GPU Micro-Benchmark for DiceRNN Phase-2 Throughput Optimizations:
  1. SparseMoEFFN fwd+bwd (N=8192, D=512, 1s+8r top-2): `loop` vs `bmm` vs `grouped_mm` (+ exact parity!)
  2. HybridMuonAdamW.step() on full DiceRNN-vNext (66.2M / 36.6M active): serial NS5 vs Shape-Batched NS5!
  3. Full End-to-End DiceRNN-vNext step (B=16, T=512, grad_accum=2 = 16,384 tok/step, R=3 looped,
     Ouro deep_sup, MTP, Chunked CE, Coda Calc/VM experts, HybridMuonAdamW):
       - Phase-1 Baseline (loop MoE, eager)
       - Phase-2 Auto Batched MoE + Batched Muon + Sync-Free CE (eager)
       - Phase-2 + in-place `--compile ffn`
       - Phase-2 + in-place `--compile blocks`

Saves full measurements to `results_pure_frontier/gpu_phase2_throughput_bench.json`.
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

from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from models.sparse_moe import (
    SparseMoEFFN,
    _supports_grouped_mm,
    count_active_parameters,
    update_moe_load_balance,
)
from training.optim_stack import (
    MTPHead,
    _zeropower_via_newtonschulz5,
    build_muon_or_adamw_optimizer,
    chunked_linear_ce_zloss,
)
from training.train_flagship_multi_expert import make_vm_nop_targets
from training.train_flagship_neural_alu import make_story_nop_targets


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def bench_moe_isolated(dev: torch.device, amp_dtype: torch.dtype) -> dict:
    print("\n=== 1. Isolated SparseMoEFFN (N=8192, D=512, 1s+8r top-2, fwd+bwd) ===")
    has_grouped = _supports_grouped_mm(dev, amp_dtype)
    print(f"  PyTorch={torch.__version__} | amp_dtype={amp_dtype} | grouped_mm_supported={has_grouped}")

    torch.manual_seed(42)
    x0 = torch.randn(16, 512, 512, device=dev, dtype=torch.float32)
    w_loss = torch.randn_like(x0)

    base = SparseMoEFFN(512, d_ff_shared=512, d_ff_routed=400, n_experts=8, top_k=2, dispatch_mode="loop").to(dev).train()
    modes = ["loop", "bmm"] + (["grouped"] if has_grouped else [])

    # Parity check first (single pass, deterministic seed)
    ref_y = ref_dx = None
    parity = {}
    results = {}

    for mode in modes:
        mod = SparseMoEFFN(512, d_ff_shared=512, d_ff_routed=400, n_experts=8, top_k=2, dispatch_mode=mode).to(dev).train()
        mod.load_state_dict(base.state_dict())
        x = x0.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            y = mod(x)
            loss = (y.float() * w_loss).sum() + (mod.last_aux_loss or 0.0)
        loss.backward()
        if mode == "loop":
            ref_y = y.detach().float()
            ref_dx = x.grad.detach().float()
        else:
            y_err = float((y.detach().float() - ref_y).abs().max().item())
            dx_err = float((x.grad.detach().float() - ref_dx).abs().max().item())
            rel_y = float((y.detach().float() - ref_y).norm().item() / ref_y.norm().clamp_min(1e-6).item())
            parity[mode] = {"max_y_err": round(y_err, 5), "rel_y_err": round(rel_y, 6), "max_dx_err": round(dx_err, 5)}
            print(f"  [Parity] {mode} vs loop: rel_y={rel_y:.2e}, max_y={y_err:.4f}, max_dx={dx_err:.4f}")

        # Warmup + Timed runs (fwd + bwd)
        for _ in range(5):
            mod.zero_grad(set_to_none=True)
            x_w = x0.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                yw = mod(x_w)
                lw = yw.float().square().mean()
            lw.backward()
        _sync()
        torch.cuda.reset_peak_memory_stats()
        n_iters = 20
        t0 = time.perf_counter()
        for _ in range(n_iters):
            mod.zero_grad(set_to_none=True)
            x_w = x0.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                yw = mod(x_w)
                lw = yw.float().square().mean()
            lw.backward()
        _sync()
        ms = 1000.0 * (time.perf_counter() - t0) / n_iters
        mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        results[mode] = {"ms_per_call": round(ms, 3), "peak_mb": round(mb, 1)}
        print(f"  [MoE {mode:8s}] {ms:6.2f} ms/call | peak={mb:6.1f} MB")

    base_ms = results["loop"]["ms_per_call"]
    for m in results:
        results[m]["speedup_vs_loop"] = round(base_ms / max(1e-6, results[m]["ms_per_call"]), 2)
    return {"grouped_mm_supported": has_grouped, "modes": results, "parity": parity}


def _make_vnext_model(dev: torch.device, dispatch_mode: str = "auto") -> tuple[FrontierPureRNN, MTPHead]:
    cfg = FrontierPureConfig(
        vocab_size=8192, d_model=512, n_layers=8, n_heads=8, d_ff=1312,
        cell_kind="gendelta_vfirst", eos_id=0,
        calc_expert_layer=6, vm_expert_layer=6,
        stable_gates=True, gate_mode="long_stable", detach_router_input=True,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2,
        loop_bptt_iters=0, loop_inject_mode="gated",
        use_chunked_wy=False,
        moe_num_experts=8, moe_top_k=2, moe_shared_d_ff=512, moe_routed_d_ff=400,
    )
    model = FrontierPureRNN(cfg).to(dev).train()
    for blk in model.blocks:
        if isinstance(blk.ffn, SparseMoEFFN):
            blk.ffn.dispatch_mode = dispatch_mode
    mtp = MTPHead(512, 1312, rms_norm_eps=1e-6).to(dev).train()
    return model, mtp


def bench_muon_step(dev: torch.device) -> dict:
    print("\n=== 2. HybridMuonAdamW.step() Serial vs Shape-Batched NS5 (Full DiceRNN-vNext) ===")
    torch.manual_seed(7)
    model, mtp = _make_vnext_model(dev, "auto")
    opt = build_muon_or_adamw_optimizer(model, extra_modules=[mtp], optimizer_kind="muon", lr=5e-4, muon_lr_mult=2.5)
    params = list(model.parameters()) + list(mtp.parameters())
    for p in params:
        if p.requires_grad:
            p.grad = torch.randn_like(p) * 0.01

    # Time Batched HybridMuonAdamW.step()
    for _ in range(3):
        opt.step()
    _sync()
    t0 = time.perf_counter()
    for _ in range(15):
        opt.step()
    _sync()
    batched_ms = 1000.0 * (time.perf_counter() - t0) / 15.0

    # Time Serial NS5 over the exact same Muon group for apples-to-apples comparison
    muon_params = [p for pg in opt.param_groups if pg.get("use_muon") for p in pg["params"]]
    for _ in range(2):
        for p in muon_params:
            _ = _zeropower_via_newtonschulz5(p.grad, steps=5)
    _sync()
    t0 = time.perf_counter()
    for _ in range(5):
        for p in muon_params:
            _ = _zeropower_via_newtonschulz5(p.grad, steps=5)
    _sync()
    serial_ns5_ms = 1000.0 * (time.perf_counter() - t0) / 5.0
    print(f"  Serial NS5 only: {serial_ns5_ms:.2f} ms/step | Full Shape-Batched HybridMuonAdamW.step(): {batched_ms:.2f} ms/step ({serial_ns5_ms/max(1e-6,batched_ms):.2f}x faster!)")
    return {
        "n_muon_matrices": len(muon_params),
        "serial_ns5_ms": round(serial_ns5_ms, 2),
        "batched_full_step_ms": round(batched_ms, 2),
        "speedup": round(serial_ns5_ms / max(1e-6, batched_ms), 2),
    }


def bench_end_to_end(dev: torch.device, amp_dtype: torch.dtype) -> dict:
    print("\n=== 3. Full End-to-End DiceRNN-vNext Training Step (16x2x512 = 16,384 tok/step, R=3) ===")
    B, T, grad_accum = 16, 512, 2
    toks_per_step = B * T * grad_accum
    configs = [
        ("phase1_loop_eager", "loop", "none"),
        ("phase2_bmm_eager", "bmm", "none"),
        ("phase2_auto_eager", "auto", "none"),
        ("phase2_auto_compile_ffn", "auto", "ffn"),
        ("phase2_auto_compile_blocks", "auto", "blocks"),
    ]
    out = {}
    for name, dmode, comp in configs:
        if dmode == "auto" and not _supports_grouped_mm(dev, amp_dtype) and "bmm" in out:
            pass  # still run to confirm exact auto overhead
        torch.cuda.empty_cache()
        torch.manual_seed(42)
        model, mtp = _make_vnext_model(dev, dmode)
        tot_p, act_p = count_active_parameters(model)
        sd_keys_before = set(model.state_dict().keys())

        if comp != "none":
            for blk in model.blocks:
                blk.ffn.compile()
                if comp == "blocks":
                    blk.cell.compile()
            mtp.compile()
            sd_keys_after = set(model.state_dict().keys())
            assert sd_keys_before == sd_keys_after, f"state_dict keys changed after in-place compile({comp})!"

        opt = build_muon_or_adamw_optimizer(model, extra_modules=[mtp], optimizer_kind="muon", lr=5e-4, muon_lr_mult=2.5)
        all_p = list(model.parameters()) + list(mtp.parameters())

        x = torch.randint(1, 8192, (B, T), device=dev)
        y = torch.randint(1, 8192, (B, T), device=dev)
        # Real training always supplies parallel calc_targets & vm_targets (avoiding random-router sequential step() fallback!)
        calc_t = make_story_nop_targets(B, T, dev)
        vm_t = make_vm_nop_targets(B, T, dev)
        use_scaler = (amp_dtype == torch.float16)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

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

        try:
            # Warmup (3 steps so Inductor finishes compiling!)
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
            # 2-step exact phase breakdown
            bd = {"fwd_ms": 0.0, "ce_mtp_ms": 0.0, "bwd_ms": 0.0, "opt_ms": 0.0}
            for _ in range(2):
                _one_step(timing=bd)
            bd = {k: round(v / 2.0, 1) for k, v in bd.items()}
            out[name] = {
                "step_ms": round(dt * 1000.0, 1),
                "tok_per_s": round(tps, 1),
                "peak_vram_gb": round(vram_gb, 2),
                "warmup_s": round(warmup_s, 1),
                "breakdown": bd,
                "total_params": tot_p,
                "active_params": act_p,
            }
            print(
                f"  [{name:28s}] {tps:8.1f} tok/s | {dt*1000:6.1f} ms/step "
                f"(fwd={bd['fwd_ms']}, ce+mtp={bd['ce_mtp_ms']}, bwd={bd['bwd_ms']}, opt={bd['opt_ms']}) "
                f"| VRAM={vram_gb:.2f} GB (warmup {warmup_s:.1f}s)"
            )
        except Exception as exc:
            out[name] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"  [{name:28s}] FAILED: {type(exc).__name__}: {exc}")
        finally:
            del model, mtp, opt
            torch.cuda.empty_cache()

    base_tps = out.get("phase1_loop_eager", {}).get("tok_per_s", 0.0)
    if base_tps > 0:
        for k, v in out.items():
            if "tok_per_s" in v:
                v["speedup_vs_phase1"] = round(v["tok_per_s"] / base_tps, 2)
    return out


def main():
    assert torch.cuda.is_available(), "GPU required for Phase-2 GPU benchmark."
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    print(f"DiceRNN Phase-2 GPU Throughput Benchmark | GPU={gpu_name} | PyTorch={torch.__version__} | AMP={amp_dtype}")

    report = {
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "amp_dtype": str(amp_dtype),
        "moe_isolated": bench_moe_isolated(dev, amp_dtype),
        "muon_step": bench_muon_step(dev),
        "end_to_end_vnext": bench_end_to_end(dev, amp_dtype),
    }
    out_p = REPO_ROOT / "results_pure_frontier" / "gpu_phase2_throughput_bench.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Phase-2 GPU benchmark report -> {out_p}")


if __name__ == "__main__":
    main()
