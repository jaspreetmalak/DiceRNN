"""
Phase 0 Colab Hardware & Kernel Showdown (G4 Blackwell 96GB vs H100 80GB):
  1. Verifies exact forward & backward parity of `fla_dplr` (Triton Tensor-Core Chunked WY)
     and native `cuda_sram` (kernels/gendelta_sram.hip) against `ref_fp32`, including EOS resets!
  2. Benchmarks real end-to-end training step throughput (`tok/s`, `ms/step`, peak VRAM)
     at T=2048 across 3 candidate Dice-Zero scales (S: ~1.0B, M: ~1.5B, L: ~2.1B)
     with Design-A Looped Depth (R=2 mean / R=3 max), SparseMoE (torch._grouped_mm),
     MTP-2, and HybridMuonAdamW!
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F

from training_zero.gendelta_ops import (
    gendelta_cuda_sram,
    gendelta_fla_dplr,
    gendelta_ref_fp32,
    resolve_backend,
)
from training_zero.model import DiceZeroConfig, DiceZeroModel
from training_zero.optim import HybridMuonAdamW, chunked_ce_zloss


def verify_kernel_parity() -> dict:
    dev = torch.device("cuda")
    torch.manual_seed(42)
    B, H, T, Dh = 2, 4, 64, 64

    def make_inputs():
        q = F.normalize(torch.randn(B, H, T, Dh, device=dev), dim=-1).requires_grad_(True)
        k = F.normalize(torch.randn(B, H, T, Dh, device=dev), dim=-1).requires_grad_(True)
        a = F.normalize(torch.randn(B, H, T, Dh, device=dev), dim=-1).requires_grad_(True)
        v = (torch.randn(B, H, T, Dh, device=dev) * 0.5).requires_grad_(True)
        gamma = torch.sigmoid(torch.randn(B, H, T, Dh, device=dev) + 1.5).clamp(1e-4, 1.0 - 1e-4).detach().requires_grad_(True)
        be = (2.0 * torch.sigmoid(torch.randn(B, H, T, device=dev) - 0.5)).detach().requires_grad_(True)
        bw = (2.0 * torch.sigmoid(torch.randn(B, H, T, device=dev) - 0.5)).detach().requires_grad_(True)
        rst = torch.zeros(B, T, device=dev, dtype=torch.bool)
        rst[0, 23] = True
        rst[1, 41] = True
        return q, k, a, v, gamma, be, bw, rst

    base = make_inputs()
    dy = torch.randn(B, H, T, Dh, device=dev)
    y_ref = gendelta_ref_fp32(*base)
    y_ref.backward(dy)
    ref_grads = [t.grad.detach().clone() for t in base[:7]]

    report = {}
    for name in ("fla_dplr", "cuda_sram"):
        try:
            resolve_backend(name)
        except Exception as e:
            report[name] = {"available": False, "error": str(e)}
            continue
        inps = [t.detach().clone().requires_grad_(True) for t in base[:7]] + [base[7].clone()]
        fn = gendelta_fla_dplr if name == "fla_dplr" else gendelta_cuda_sram
        y = fn(*inps)
        y.backward(dy)
        fwd_err = (y.float() - y_ref.float()).abs().max().item()
        grad_rels = []
        for g_ref, t in zip(ref_grads, inps[:7]):
            rel = (t.grad.float() - g_ref.float()).norm().item() / max(1e-6, g_ref.float().norm().item())
            grad_rels.append(rel)
        report[name] = {
            "available": True,
            "fwd_max_abs": round(fwd_err, 6),
            "grad_max_rel": round(max(grad_rels), 6),
            "grad_rels": [round(r, 6) for r in grad_rels],
        }
        print(f"[Parity {name}] fwd_max_abs={fwd_err:.3e} | max_grad_rel={max(grad_rels):.3e}", flush=True)
    return report


def bench_isolated_cell(T: int = 2048, B: int = 8, H: int = 24, Dh: int = 64) -> dict:
    dev = torch.device("cuda")
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    cell_dtype = torch.bfloat16 if native_bf16 else torch.float16
    res = {}
    for name in ("fla_dplr", "cuda_sram"):
        try:
            resolve_backend(name)
        except Exception:
            continue
        q = F.normalize(torch.randn(B, H, T, Dh, device=dev, dtype=cell_dtype), dim=-1).requires_grad_(True)
        k = F.normalize(torch.randn(B, H, T, Dh, device=dev, dtype=cell_dtype), dim=-1).requires_grad_(True)
        a = F.normalize(torch.randn(B, H, T, Dh, device=dev, dtype=cell_dtype), dim=-1).requires_grad_(True)
        v = (torch.randn(B, H, T, Dh, device=dev, dtype=cell_dtype) * 0.5).requires_grad_(True)
        gamma = torch.sigmoid(torch.randn(B, H, T, Dh, device=dev) + 2.0).clamp(1e-4, 1.0 - 1e-4).requires_grad_(True)
        be = (2.0 * torch.sigmoid(torch.randn(B, H, T, device=dev) - 0.5)).requires_grad_(True)
        bw = (2.0 * torch.sigmoid(torch.randn(B, H, T, device=dev) - 0.5)).requires_grad_(True)
        rst = torch.zeros(B, T, device=dev, dtype=torch.bool)
        rst[:, T // 2] = True
        fn = gendelta_fla_dplr if name == "fla_dplr" else gendelta_cuda_sram
        dy = torch.randn_like(q)

        # Warmup
        for _ in range(3):
            y = fn(q, k, a, v, gamma, be, bw, rst)
            y.backward(dy)
            for t in (q, k, a, v, gamma, be, bw):
                t.grad = None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 10
        for _ in range(iters):
            y = fn(q, k, a, v, gamma, be, bw, rst)
            y.backward(dy)
            for t in (q, k, a, v, gamma, be, bw):
                t.grad = None
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        res[name] = round(ms, 2)
        print(f"[Cell B={B} H={H} T={T}] {name}: {ms:.2f} ms (fwd+bwd)", flush=True)
    return res


def bench_model_config(
    name: str,
    cfg: DiceZeroConfig,
    B: int,
    T: int,
    grad_accum: int,
    use_compile: bool = False,
    cu_per_hr: float = 0.0,
    fast_sched: bool = False,
) -> dict:
    dev = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats(dev)

    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    use_scaler = (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler, init_scale=4096.0)

    model = DiceZeroModel(cfg).to(dev)
    counts = model.param_counts(1)
    counts_r2 = model.param_counts(2)
    counts_r3 = model.param_counts(3)
    if use_compile:
        if hasattr(model, "compile_blocks"):
            model.compile_blocks(mode="default", dynamic=False)
        else:
            for i in range(len(model.blocks)):
                model.blocks[i] = torch.compile(model.blocks[i], dynamic=False)

    opt = HybridMuonAdamW(model.named_parameters(), lr=1e-3, muon_lr_mult=3.0)

    x_in = torch.randint(1, cfg.vocab_size - 1, (B, T), device=dev)
    x_in[:, T // 2] = cfg.eos_id
    y_tgt = torch.randint(1, cfg.vocab_size - 1, (B, T), device=dev)

    def run_one_step(R_loop: int):
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                h, inter = model.forward_hidden(
                    x_in, isolate_docs=True, num_loops=R_loop, return_inter_hidden=(R_loop > 1 and cfg.loop_deep_sup > 0)
                )
                l_main, _ = chunked_ce_zloss(h, model.lm_head_weight(), y_tgt, chunk_tokens=2048, hard_token_alpha=0.10)
                loss = l_main
                if inter:
                    for hi in inter:
                        li, _ = chunked_ce_zloss(hi, model.lm_head_weight(), y_tgt, chunk_tokens=2048)
                        loss = loss + (cfg.loop_deep_sup / len(inter)) * li
                if model.mtp_head is not None:
                    h_mtp = model.mtp_head(h[:, :-1, :], model.tok_emb(x_in[:, 1:]))
                    l_mtp, _ = chunked_ce_zloss(h_mtp, model.lm_head_weight(), y_tgt[:, 1:], chunk_tokens=2048)
                    loss = loss + cfg.mtp_weight * l_mtp
                scaled = loss / grad_accum
            if use_scaler:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
        if use_scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.update_moe_biases()

    # Warmup (exercise R=1,2,3)
    for r in (1, 2, 3):
        run_one_step(r)
    torch.cuda.synchronize()

    # Timed: average across stochastic loop mix (mean R=2.17 standard, or [1, 2, 3] mean R=2.0 for fast T4 sweep)
    r_sched = [1, 2, 3] if fast_sched else [1, 2, 2, 3, 2, 3]
    t0 = time.perf_counter()
    for r in r_sched:
        run_one_step(r)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    toks = B * T * grad_accum * len(r_sched)
    tps = toks / elapsed
    peak_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)

    row = {
        "name": name,
        "backend": model._resolved_backend,
        "compile": use_compile,
        "total_M": round(counts["total"] / 1e6, 1),
        "active_R1_M": round(counts["active"] / 1e6, 1),
        "active_R2_M": round(counts_r2["active"] / 1e6, 1),
        "active_R3_M": round(counts_r3["active"] / 1e6, 1),
        "state_R3_MB": round(model.state_memory_mb(3), 2),
        "B": B,
        "T": T,
        "grad_accum": grad_accum,
        "tok_per_step": B * T * grad_accum,
        "tok_per_s": round(tps, 1),
        "ms_per_step": round(elapsed * 1000.0 / len(r_sched), 1),
        "peak_vram_gb": round(peak_gb, 2),
        "tokens_per_100h_B": round(tps * 3600.0 * 100.0 / 1e9, 2),
    }
    cu_str = ""
    if cu_per_hr > 0.0:
        tps_per_cu = tps / cu_per_hr
        tok_per_cu_M = (tps * 3600.0 / cu_per_hr) / 1e6
        proj_750cu_B = (tps * 3600.0 * (750.0 / cu_per_hr)) / 1e9
        row["cu_per_hr"] = round(cu_per_hr, 4)
        row["tok_per_s_per_cu"] = round(tps_per_cu, 1)
        row["tok_per_cu_M"] = round(tok_per_cu_M, 2)
        row["projected_750cu_B"] = round(proj_750cu_B, 2)
        cu_str = f" | {tps_per_cu:7.1f} tok/s/CU | 750CU={proj_750cu_B:.2f}B tok"

    print(
        f"[Bench {name:24s} cmp={int(use_compile)}] tot={row['total_M']:6.1f}M act(R1/R2/R3)={row['active_R1_M']:.0f}/{row['active_R2_M']:.0f}/{row['active_R3_M']:.0f}M "
        f"| {row['tok_per_s']:8.1f} tok/s | {row['ms_per_step']:6.1f} ms/step | VRAM={row['peak_vram_gb']:5.2f} GB{cu_str}",
        flush=True,
    )
    del model, opt
    torch.cuda.empty_cache()
    gc.collect()
    return row


def main() -> None:
    ap = argparse.ArgumentParser("Dice-Zero Phase 0 Colab Benchmark")
    ap.add_argument("--cu-per-hr", type=float, default=0.0, help="Measured Colab CU/hr from `colab usage`")
    ap.add_argument("--compile", action="store_true", help="Also benchmark torch.compile(blocks) alongside eager")
    ap.add_argument("--compile-only", action="store_true", help="Only benchmark torch.compile(blocks)")
    ap.add_argument("--presets", default="xs_650m,s_1b,m_1_5b,l_2_1b", help="Comma-separated presets to benchmark")
    ap.add_argument("--t4-sweep", action="store_true", help="Run T4/16GB sweep comparing xxs_350m & xs_650m across B=2/4/8, T=1024/2048, eager vs compile, fla_dplr vs cuda_sram")
    ap.add_argument("--out", default="/content/phase0_bench.json")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    cc = torch.cuda.get_device_capability(0)
    print(f"=== Phase 0 Benchmark: {gpu_name} ({vram_gb:.1f} GB, sm_{cc[0]}{cc[1]}) | PyTorch {torch.__version__} ===", flush=True)
    print(f"    has torch._grouped_mm = {hasattr(torch, '_grouped_mm')} | cu_per_hr = {args.cu_per_hr:.2f}", flush=True)

    parity = verify_kernel_parity()
    cell_B = 4 if vram_gb < 20.0 else 8
    cell_H = 16 if vram_gb < 20.0 else 24
    cell_T = 1024 if args.t4_sweep else 2048
    cell_ms = bench_isolated_cell(T=cell_T, B=cell_B, H=cell_H, Dh=64)

    # Pick fastest parity-verified backend (strict numerical gate: finite, fwd < 5e-2, grad < 5e-2!)
    def _parity_ok(bk_name: str) -> bool:
        p = parity.get(bk_name, {})
        if not p.get("available"):
            return False
        fwd_e = p.get("fwd_max_abs", float("inf"))
        grd_e = p.get("grad_max_rel", float("inf"))
        return (
            isinstance(fwd_e, (int, float))
            and isinstance(grd_e, (int, float))
            and fwd_e == fwd_e
            and grd_e == grd_e
            and fwd_e < 5e-2
            and grd_e < 5e-2
        )

    valid_bks = [k for k in ("fla_dplr", "cuda_sram") if _parity_ok(k)]
    if not valid_bks:
        raise RuntimeError(f"No CUDA recurrent kernel passed parity gate (<5e-2)! parity={parity}")
    best_bk = min(valid_bks, key=lambda k: cell_ms.get(k, float("inf")))
    print(f"\n>>> Winning Parity-Verified Recurrent Kernel: {best_bk} (verified={valid_bks}) <<<\n", flush=True)

    results = []
    if args.t4_sweep:
        # Fast <0.3 CU T4/16GB sweep: mini_200m, xxs_350m, xs_650m across B=2/4/8, T=1024/2048, eager vs compile, fla vs cuda_sram
        preset_cfgs = {
            "mini_200m": dict(
                d_model=640, n_layers=10, n_heads=10,
                moe_num_experts=12, moe_top_k=2, moe_shared_d_ff=896, moe_routed_d_ff=448,
                loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2, loop_bptt=2,
            ),
            "xxs_350m": dict(
                d_model=768, n_layers=12, n_heads=12,
                moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=1024, moe_routed_d_ff=512,
                loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2, loop_bptt=2,
            ),
            "xs_650m": dict(
                d_model=1024, n_layers=12, n_heads=16,
                moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=1408, moe_routed_d_ff=704,
                loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2, loop_bptt=2,
            ),
        }
        # First test both verified backends on xxs_350m B=4 T=1024 eager, then sweep best_bk across B/T/compile!
        sweep_jobs: list[tuple[str, str, str, int, int, int, bool]] = []
        for bk in valid_bks:
            sweep_jobs.append((f"xxs_350m_{bk}_B4_T1024", "xxs_350m", bk, 4, 1024, 4, False))
        # Quick mini_200m reference rows on best_bk
        sweep_jobs.append((f"mini_200m_{best_bk}_B8_T1024", "mini_200m", best_bk, 8, 1024, 2, False))
        sweep_jobs.append((f"mini_200m_{best_bk}_B4_T2048", "mini_200m", best_bk, 4, 2048, 2, False))
        # Microbatch & seq-len sweep on best_bk for xxs_350m and xs_650m
        for pk in ("xxs_350m", "xs_650m"):
            for T in (1024, 2048):
                for B in (2, 4, 8):
                    ga = max(1, (16384 // (B * T)))  # Keep ~16K tok/step fast for T4 bench!
                    tag = f"{pk}_{best_bk}_B{B}_T{T}"
                    if any(j[0] == tag for j in sweep_jobs):
                        continue
                    sweep_jobs.append((tag, pk, best_bk, B, T, ga, False))
        # Also test --compile on winning T=1024 B=4 shape for both presets
        for pk in ("xxs_350m", "xs_650m"):
            sweep_jobs.append((f"{pk}_{best_bk}_B4_T1024_cmp", pk, best_bk, 4, 1024, 4, True))

        for tag, pk, bk, B, T, ga, cmp_flag in sweep_jobs:
            ccfg = DiceZeroConfig(**preset_cfgs[pk], kernel_backend=bk, grad_checkpointing=True)
            try:
                row = bench_model_config(tag, ccfg, B, T, ga, use_compile=cmp_flag, cu_per_hr=args.cu_per_hr, fast_sched=True)
                row["tokens_per_24h_M"] = round(row["tok_per_s"] * 86400.0 / 1e6, 1)
                results.append(row)
            except torch.cuda.OutOfMemoryError as exc:
                print(f"[Sweep {tag}] OOM: {exc}", flush=True)
                torch.cuda.empty_cache()
                gc.collect()
                results.append({"name": tag, "B": B, "T": T, "compile": cmp_flag, "error": "OOM"})
            except Exception as exc:
                print(f"[Sweep {tag}] FAILED: {exc}", flush=True)
                results.append({"name": tag, "B": B, "T": T, "compile": cmp_flag, "error": str(exc)})
    else:
        B_mb = 16 if vram_gb >= 60.0 else (8 if vram_gb >= 32.0 else 4)
        GA_mb = max(1, 32 // B_mb)  # Keep constant 65,536 tok/step across all GPUs!

        want = {p.strip().lower() for p in args.presets.split(",") if p.strip()}
        candidates = [
            (
                "mini_200m",
                "MINI_200M_d640_10L_12E",
                DiceZeroConfig(
                    d_model=640, n_layers=10, n_heads=10,
                    moe_num_experts=12, moe_top_k=2, moe_shared_d_ff=896, moe_routed_d_ff=448,
                    loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2, loop_bptt=2,
                    kernel_backend=best_bk, grad_checkpointing=True,
                ),
                B_mb, 2048, GA_mb,
            ),
            (
                "xxs_350m",
                "XXS_350M_d768_12L_16E",
                DiceZeroConfig(
                    d_model=768, n_layers=12, n_heads=12,
                    moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=1024, moe_routed_d_ff=512,
                    loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2, loop_bptt=2,
                    kernel_backend=best_bk, grad_checkpointing=True,
                ),
                B_mb, 2048, GA_mb,
            ),
            (
                "xs_650m",
                "XS_650M_d1024_12L_16E",
                DiceZeroConfig(
                    d_model=1024, n_layers=12, n_heads=16,
                    moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=1408, moe_routed_d_ff=704,
                    loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2, loop_bptt=2,
                    kernel_backend=best_bk, grad_checkpointing=True,
                ),
                B_mb, 2048, GA_mb,
            ),
            (
                "s_1b",
                "S_1.0B_d1280_12L_16E",
                DiceZeroConfig(
                    d_model=1280, n_layers=12, n_heads=20,
                    moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=1792, moe_routed_d_ff=896,
                    loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2, loop_bptt=2,
                    kernel_backend=best_bk, grad_checkpointing=True,
                ),
                B_mb, 2048, GA_mb,
            ),
            (
                "m_1_5b",
                "M_1.5B_d1536_12L_16E",
                DiceZeroConfig(
                    d_model=1536, n_layers=12, n_heads=24,
                    moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=2048, moe_routed_d_ff=1024,
                    loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2, loop_bptt=2,
                    kernel_backend=best_bk, grad_checkpointing=True,
                ),
                B_mb, 2048, GA_mb,
            ),
            (
                "l_2_1b",
                "L_2.1B_d1536_14L_20E",
                DiceZeroConfig(
                    d_model=1536, n_layers=14, n_heads=24,
                    moe_num_experts=20, moe_top_k=2, moe_shared_d_ff=2048, moe_routed_d_ff=1024,
                    loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2, loop_bptt=2,
                    kernel_backend=best_bk, grad_checkpointing=True,
                ),
                max(2, B_mb // 2), 2048, GA_mb * 2,
            ),
        ]

        compile_modes = [True] if args.compile_only else ([False, True] if args.compile else [False])
        for key, cname, ccfg, B0, T, ga0 in candidates:
            if key not in want:
                continue
            for cmp_flag in compile_modes:
                B, ga = B0, ga0
                last_err = None
                ok = False
                while B >= 1:
                    try:
                        results.append(
                            bench_model_config(cname, ccfg, B, T, ga, use_compile=cmp_flag, cu_per_hr=args.cu_per_hr)
                        )
                        ok = True
                        break
                    except torch.cuda.OutOfMemoryError as exc:
                        last_err = str(exc)
                        print(f"[Bench {cname} cmp={int(cmp_flag)}] OOM at B={B}; retrying B={B//2}...", flush=True)
                        torch.cuda.empty_cache()
                        gc.collect()
                        B //= 2
                        ga *= 2
                    except Exception as exc:
                        last_err = str(exc)
                        break
                if not ok:
                    print(f"[Bench {cname} cmp={int(cmp_flag)}] FAILED: {last_err}", flush=True)
                    results.append({"name": cname, "compile": cmp_flag, "error": last_err})

    out = {
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "sm": f"sm_{cc[0]}{cc[1]}",
        "torch": torch.__version__,
        "cu_per_hr": round(args.cu_per_hr, 4) if args.cu_per_hr > 0 else None,
        "parity": parity,
        f"cell_ms_B{cell_B}_H{cell_H}_T{cell_T}": cell_ms,
        "best_backend": best_bk,
        "models": results,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p}!", flush=True)


if __name__ == "__main__":
    main()
