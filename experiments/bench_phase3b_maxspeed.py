"""
Phase-3B Max-Speed GPU Benchmark (T4 / L4):
  1. Isolated SparseMoEFFN: eager bmm vs Inductor `compile(dynamic=True)` (+ out.index_add fusion)
  2. Isolated GenDeltaVFirstCell: eager vs Inductor `compile()` (Fused QKAVG + Zero-Break Conv4)
  3. Isolated Chunked CE (V=8192): use_checkpoint=True vs False (ms & MB)
  4. End-to-End DiceRNN-vNext (16,384 tok/step, R=3 -> 16 eff L, 66.2M/36.6M MoE + Muon + MTP):
       - B=16 x ga=2, Full BPTT, sram_bf16, compile(blocks + dynamic_ffn)
       - B=16 x ga=2, TBPTT=2, sram_bf16, compile(blocks + dynamic_ffn)
       - B=16 x ga=2, TBPTT=2, sram_bf16, compile(blocks + dynamic_ffn), ce_nockpt
       - B=32 x ga=1, TBPTT=2, sram_bf16, compile(blocks + dynamic_ffn)
       - B=32 x ga=1, TBPTT=2, sram_bf16, compile(blocks + dynamic_ffn), ce_nockpt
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

from hip_kernels.frontier_pure_hip import set_gendelta_mode, set_gendelta_ty
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN, GenDeltaVFirstCell
from models.sparse_moe import SparseMoEFFN, update_moe_load_balance
from training.optim_stack import MTPHead, build_muon_or_adamw_optimizer, chunked_linear_ce_zloss
from training.train_flagship_multi_expert import make_vm_nop_targets
from training.train_flagship_neural_alu import make_story_nop_targets


def _sync():
    torch.cuda.synchronize()


def bench_components(dev: torch.device, amp_dtype: torch.dtype) -> dict:
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.cache_size_limit = 64

    print("\n=== 1. Component Breakdown (B=16, T=512, D=512, fwd+bwd) ===")
    x0 = torch.randn(16, 512, 512, device=dev)
    res = {}

    # A. SparseMoEFFN eager vs compile(dynamic=True)
    for label, do_comp in [("moe_bmm_eager", False), ("moe_bmm_compile_dyn", True)]:
        mod = SparseMoEFFN(512, 512, 400, n_experts=8, top_k=2, dispatch_mode="auto").to(dev).train()
        if do_comp:
            mod.compile(dynamic=True)
        for _ in range(4):
            mod.zero_grad(set_to_none=True)
            xw = x0.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                y = mod(xw)
                l = y.float().square().mean()
            l.backward()
        _sync()
        t0 = time.perf_counter()
        for _ in range(15):
            mod.zero_grad(set_to_none=True)
            xw = x0.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                y = mod(xw)
                l = y.float().square().mean()
            l.backward()
        _sync()
        ms = 1000.0 * (time.perf_counter() - t0) / 15.0
        res[label] = round(ms, 2)
        print(f"  [{label:24s}] {ms:6.2f} ms/call")
        del mod

    # B. GenDeltaVFirstCell eager vs compile()
    set_gendelta_mode("sram_bf16")
    set_gendelta_ty(2)
    doc_ids = torch.zeros(16, 512, device=dev, dtype=torch.long)
    rst = torch.zeros(16, 512, device=dev, dtype=torch.bool)
    vf0 = torch.randn(16, 512, 512, device=dev)
    for label, do_comp in [("cell_sram_eager", False), ("cell_sram_compile", True)]:
        cell = GenDeltaVFirstCell(512, 8, layer_idx=2).to(dev).train()
        if do_comp:
            cell.compile()
        for _ in range(4):
            cell.zero_grad(set_to_none=True)
            xw = x0.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                y, _ = cell(xw, doc_ids=doc_ids, reset_mask=rst, v_first=vf0)
                l = y.float().square().mean()
            l.backward()
        _sync()
        t0 = time.perf_counter()
        for _ in range(12):
            cell.zero_grad(set_to_none=True)
            xw = x0.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                y, _ = cell(xw, doc_ids=doc_ids, reset_mask=rst, v_first=vf0)
                l = y.float().square().mean()
            l.backward()
        _sync()
        ms = 1000.0 * (time.perf_counter() - t0) / 12.0
        res[label] = round(ms, 2)
        print(f"  [{label:24s}] {ms:6.2f} ms/call")
        del cell

    # C. Chunked CE (V=8192) use_checkpoint True vs False
    w_lm = torch.randn(8192, 512, device=dev, requires_grad=True)
    y_t = torch.randint(0, 8192, (16, 512), device=dev)
    for ckpt in (True, False):
        label = f"ce_v8192_ckpt_{ckpt}"
        for _ in range(3):
            w_lm.grad = None
            hw = x0.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                ce, zl = chunked_linear_ce_zloss(hw, w_lm, y_t, use_checkpoint=ckpt)
            (ce + zl).backward()
        _sync()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(15):
            w_lm.grad = None
            hw = x0.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                ce, zl = chunked_linear_ce_zloss(hw, w_lm, y_t, use_checkpoint=ckpt)
            (ce + zl).backward()
        _sync()
        ms = 1000.0 * (time.perf_counter() - t0) / 15.0
        mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        res[label] = {"ms": round(ms, 2), "mb": round(mb, 1)}
        print(f"  [{label:24s}] {ms:6.2f} ms/call | peak={mb:6.1f} MB")

    return res


def bench_e2e(dev: torch.device, amp_dtype: torch.dtype) -> dict:
    print("\n=== 2. End-to-End DiceRNN-vNext Phase-3B Max-Speed (16,384 tok/step, R=3 -> 16 eff L) ===")
    set_gendelta_mode("sram_bf16")
    set_gendelta_ty(2)
    use_scaler = (amp_dtype == torch.float16)
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.cache_size_limit = 64

    trials = [
        ("b16_ga2_fullbptt_dynffn", 16, 2, 0, True),
        ("b16_ga2_tbptt2_dynffn", 16, 2, 2, True),
        ("b16_ga2_tbptt2_dynffn_cenockpt", 16, 2, 2, False),
        ("b32_ga1_tbptt2_dynffn", 32, 1, 2, True),
        ("b32_ga1_tbptt2_dynffn_cenockpt", 32, 1, 2, False),
    ]
    out = {}
    for name, B, ga, bptt, ce_ckpt in trials:
        torch.cuda.empty_cache()
        torch.manual_seed(42)
        T = 512
        toks_per_step = B * T * ga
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
        mtp = MTPHead(512, 1312, rms_norm_eps=1e-6).to(dev).train()
        for blk in model.blocks:
            blk.ffn.compile(dynamic=True)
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
            for _ in range(ga):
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
                    l_lm, z_loss = chunked_linear_ce_zloss(h_norm, lm_w, y, z_loss_weight=1e-4, use_checkpoint=ce_ckpt)
                    ds_terms = [
                        chunked_linear_ce_zloss(hr, lm_w, y, z_loss_weight=0.0, use_checkpoint=ce_ckpt)[0]
                        for hr in loop_h[:-1] if hr.requires_grad
                    ]
                    if ds_terms:
                        l_lm = l_lm + 0.15 * (sum(ds_terms) / float(len(ds_terms)))
                    l_mtp = mtp.compute_loss(h_fin, y, model.tok_emb, lm_w, eos_id=0)
                    loss = (l_lm + z_loss + 0.25 * l_mtp + 0.10 * rt_loss) / float(ga)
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
                "B": B, "ga": ga, "bptt": bptt, "ce_ckpt": ce_ckpt,
                "step_ms": round(dt * 1000.0, 1),
                "tok_per_s": round(tps, 1),
                "peak_vram_gb": round(vram_gb, 2),
                "breakdown": bd,
            }
            print(
                f"  [{name:32s}] {tps:8.1f} tok/s | {dt*1000:6.1f} ms/step "
                f"(fwd={bd['fwd_ms']}, ce={bd['ce_mtp_ms']}, bwd={bd['bwd_ms']}, opt={bd['opt_ms']}) | VRAM={vram_gb:.2f} GB"
            )
        except Exception as exc:
            out[name] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"  [{name:32s}] FAILED: {type(exc).__name__}: {exc}")
        finally:
            del model, mtp, opt
            torch.cuda.empty_cache()

    return out


def main():
    assert torch.cuda.is_available()
    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    print(f"DiceRNN Phase-3B Max-Speed Benchmark | GPU={gpu} | AMP={amp}")
    rep = {
        "gpu": gpu,
        "amp_dtype": str(amp),
        "components": bench_components(dev, amp),
        "end_to_end": bench_e2e(dev, amp),
    }
    p = REPO_ROOT / "results_pure_frontier" / "gpu_phase3b_maxspeed_bench.json"
    p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nSaved -> {p}")


if __name__ == "__main__":
    main()
