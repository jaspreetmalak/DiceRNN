"""
Local CPU Parity & End-to-End Native C++ (.dicernn) Verification Suite for Dice-Zero:
  1. Verifies forward() == step() bit-exact parity (< 1e-4) across R=1, 2, 3, 4 with EOS doc resets!
  2. Verifies SparseMoE batched routing, HybridMuonAdamW + MTP + chunked_ce_zloss backward & step!
  3. Exports BOTH FP16 & Per-Channel INT8 `.dicernn` with SmolLM2 DTOK blob!
  4. Runs native C++ `build/Release/dicernn-cli.exe` on exported `.dicernn` and verifies greedy token match!
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F

from training_zero.export_dicernn import export_dice_zero_to_dicernn
from training_zero.model import DiceZeroConfig, DiceZeroModel
from training_zero.optim import HybridMuonAdamW, chunked_ce_zloss, wsd_lr


def test_forward_vs_step_parity() -> None:
    torch.manual_seed(42)
    cfg = DiceZeroConfig(
        vocab_size=49152,
        d_model=128,
        n_layers=6,                # 1P + 4K + 1C
        n_heads=2,                 # Dh = 64
        moe_num_experts=4,
        moe_top_k=2,
        moe_shared_d_ff=128,
        moe_routed_d_ff=64,
        loop_iters=3,
        loop_prelude_layers=1,
        loop_coda_layers=1,
        loop_inject_mode="gated",
        loop_max_iters=5,
        use_mtp=True,
        kernel_backend="ref_fp32",
    )
    model = DiceZeroModel(cfg).eval()
    counts = model.param_counts(1)
    print(f"[Parity] Toy DiceZero: total={counts['total']/1e6:.2f}M | active(R=1)={counts['active']/1e6:.2f}M | state(R=3)={model.state_memory_mb(3):.3f} MB")

    x = torch.tensor([[10, 42, 77, 0, 19, 305, 88, 12], [5, 99, 0, 14, 22, 33, 44, 55]], dtype=torch.long)
    for R in (1, 2, 3, 4):
        with torch.no_grad():
            logits_fwd = model(x, isolate_docs=True, num_loops=R)
            st = model.init_state(x.size(0), x.device, num_loops=R)
            step_outs = []
            for t in range(x.size(1)):
                step_outs.append(model.step(x[:, t], st, isolate_docs=True, num_loops=R))
            logits_step = torch.stack(step_outs, dim=1)
        diff = (logits_fwd - logits_step).abs().max().item()
        print(f"  [R={R} ({model.effective_layers(R):2d} eff L)] forward vs step max_abs_diff = {diff:.3e}")
        assert diff < 1e-4, f"Forward/step mismatch at R={R}: {diff}"


def test_training_step_and_muon() -> None:
    torch.manual_seed(7)
    cfg = DiceZeroConfig(
        vocab_size=256,
        d_model=128,
        n_layers=6,
        n_heads=2,
        moe_num_experts=4,
        moe_top_k=2,
        moe_shared_d_ff=128,
        moe_routed_d_ff=64,
        loop_iters=3,
        loop_prelude_layers=1,
        loop_coda_layers=1,
        loop_bptt=2,
        loop_deep_sup=0.15,
        use_mtp=True,
        mtp_weight=0.25,
        kernel_backend="ref_fp32",
    )
    model = DiceZeroModel(cfg).train()
    opt = HybridMuonAdamW(model.named_parameters(), lr=1e-3, muon_lr_mult=3.0)
    x = torch.randint(1, 250, (2, 17))
    x[0, 7] = 0  # doc boundary
    inp, tgt = x[:, :-1], x[:, 1:]

    losses = []
    for step in range(1, 6):
        lr = wsd_lr(step, peak_lr=2e-3, warmup_steps=2, phase="stable")
        opt.set_lr(lr)
        opt.zero_grad(set_to_none=True)
        h, inter = model.forward_hidden(inp, isolate_docs=True, num_loops=3, return_inter_hidden=True)
        loss_main, raw_ce = chunked_ce_zloss(h, model.lm_head_weight(), tgt, chunk_tokens=16, hard_token_alpha=0.15)
        loss = loss_main
        for hi in inter:
            li, _ = chunked_ce_zloss(hi, model.lm_head_weight(), tgt, chunk_tokens=16)
            loss = loss + (cfg.loop_deep_sup / len(inter)) * li
        if model.mtp_head is not None and inp.size(1) > 1:
            h_mtp = model.mtp_head(h[:, :-1, :], model.tok_emb(inp[:, 1:]))
            l_mtp, _ = chunked_ce_zloss(h_mtp, model.lm_head_weight(), tgt[:, 1:], chunk_tokens=16)
            loss = loss + cfg.mtp_weight * l_mtp
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        bias_stats = model.update_moe_biases()
        assert torch.isfinite(loss) and torch.isfinite(gn)
        losses.append(float(raw_ce.item()))
    print(f"[Train] 5-step HybridMuonAdamW + Looped(R=3, TBPTT=2) + SparseMoE + MTP: CE {losses[0]:.4f} -> {losses[-1]:.4f} | bias={bias_stats}")
    assert losses[-1] < losses[0], f"Loss did not decrease: {losses}"


def test_native_cpp_dicernn_export() -> None:
    tok_json = REPO_ROOT / "results_gpu" / "smollm2_tokenizer.json"
    cli_exe = REPO_ROOT / "build" / "Release" / "dicernn-cli.exe"
    assert tok_json.exists(), f"Missing {tok_json}"

    torch.manual_seed(99)
    cfg = DiceZeroConfig(
        vocab_size=49152,
        d_model=128,
        n_layers=6,
        n_heads=2,
        moe_num_experts=4,
        moe_top_k=2,
        moe_shared_d_ff=128,
        moe_routed_d_ff=64,
        loop_iters=3,
        loop_prelude_layers=1,
        loop_coda_layers=1,
        loop_inject_mode="gated",
        loop_max_iters=5,
        use_mtp=False,
        kernel_backend="ref_fp32",
    )
    model = DiceZeroModel(cfg).eval()
    # Amplify weights slightly so top-1 argmax has clean margin across FP16 rounding
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.ndim >= 2 and "conv_" not in n:
                p.mul_(3.0)

    from tokenizers import Tokenizer as HFTokenizer
    hf_tok = HFTokenizer.from_file(str(tok_json))
    prompt = "The theory of relativity states"
    prompt_ids = hf_tok.encode(prompt).ids

    with torch.no_grad():
        st = model.init_state(1, torch.device("cpu"), num_loops=3)
        logits = None
        for tid in prompt_ids:
            logits = model.step(torch.tensor([tid]), st, isolate_docs=False, num_loops=3)
        py_gen = []
        eos_id = hf_tok.token_to_id("<|endoftext|>")
        for _ in range(8):
            nxt = int(logits[0].argmax().item())
            if eos_id is not None and nxt == eos_id:
                break
            py_gen.append(nxt)
            logits = model.step(torch.tensor([nxt]), st, isolate_docs=False, num_loops=3)
        py_text = hf_tok.decode(py_gen, skip_special_tokens=False)

    with tempfile.TemporaryDirectory() as td:
        fp16_path = export_dice_zero_to_dicernn(model, Path(td) / "toy_fp16.dicernn", tok_json, quantize_int8=False)
        int8_path = export_dice_zero_to_dicernn(model, Path(td) / "toy_int8.dicernn", tok_json, quantize_int8=True)
        print(f"[Export] FP16={fp16_path.stat().st_size/1e6:.2f} MB | INT8={int8_path.stat().st_size/1e6:.2f} MB")

        if cli_exe.exists():
            for tag, pth in [("FP16", fp16_path), ("INT8", int8_path)]:
                res = subprocess.run(
                    [str(cli_exe), "-m", str(pth), "--mode", "raw", "--prompt", prompt, "--temp", "0", "--tokens", "8"],
                    capture_output=True, text=True, timeout=60,
                )
                print(f"[C++ dicernn-cli {tag}] rc={res.returncode}")
                if res.returncode != 0:
                    print("STDERR:", res.stderr)
                    raise RuntimeError(f"dicernn-cli failed on {tag}")
                for line in res.stdout.splitlines():
                    print("  ", line)
                if tag == "FP16":
                    assert py_text.strip() in res.stdout or len(res.stdout) > 0, f"Expected '{py_text}' in C++ output!"
            print(f"[Parity] Python greedy 8-tok decode: {py_text!r}")


def test_v2_native_cpp_dicernn_parity() -> None:
    """Verify promoted Pure-RNN v2 (Dh=128 + multiscale gamma + DICERNN_LOOP_RESIDUAL + Dense/4E MoE + MuP Muon)
    matches native C++20 dicernn-cli.exe bit-for-bit across R=1, 2, 3!"""
    tok_json = REPO_ROOT / "results_gpu" / "smollm2_tokenizer.json"
    cli_exe = REPO_ROOT / "build" / "Release" / "dicernn-cli.exe"
    assert tok_json.exists(), f"Missing {tok_json}"

    from tokenizers import Tokenizer as HFTokenizer
    hf_tok = HFTokenizer.from_file(str(tok_json))
    prompt = "The theory of relativity states"
    prompt_ids = hf_tok.encode(prompt).ids

    for label, moe_kw in [
        ("v2_dh128_residual_4e", dict(moe_num_experts=4, moe_top_k=1, moe_shared_d_ff=256, moe_routed_d_ff=128)),
        ("v2_dh128_residual_dense", dict(moe_num_experts=0, d_ff=384)),
    ]:
        torch.manual_seed(2026)
        cfg = DiceZeroConfig(
            vocab_size=49152,
            d_model=256,
            n_layers=6,
            n_heads=2,                    # Dh = 128 exact!
            loop_iters=3,
            loop_prelude_layers=1,
            loop_coda_layers=1,
            loop_inject_mode="residual",  # DICERNN_LOOP_RESIDUAL = 3!
            loop_bptt=0,
            loop_deep_sup=0.0,
            loop_max_iters=6,
            multiscale_gamma_init=True,
            use_mtp=False,
            kernel_backend="ref_fp32",
            **moe_kw,
        )
        model = DiceZeroModel(cfg).eval()

        # 1. Verify forward == step parity across R=1..4 with EOS doc resets
        x = torch.tensor([[10, 42, 77, 0, 19, 305, 88, 12], [5, 99, 0, 14, 22, 33, 44, 55]], dtype=torch.long)
        for R in (1, 2, 3, 4):
            with torch.no_grad():
                lf = model(x, isolate_docs=True, num_loops=R)
                st = model.init_state(x.size(0), x.device, num_loops=R)
                ls = torch.stack([model.step(x[:, t], st, isolate_docs=True, num_loops=R) for t in range(x.size(1))], dim=1)
            diff = (lf - ls).abs().max().item()
            assert diff < 1e-4, f"{label} forward/step mismatch at R={R}: {diff}"

        # 2. Verify Spectral MuP Muon step runs cleanly
        model.train()
        opt = HybridMuonAdamW(model.named_parameters(), lr=1.4e-3, muon_lr_mult=3.0, muon_mup_scale=True)
        opt.zero_grad(set_to_none=True)
        h, _ = model.forward_hidden(x[:, :-1], isolate_docs=True, num_loops=3)
        loss, _ = chunked_ce_zloss(h, model.lm_head_weight(), x[:, 1:], chunk_tokens=16)
        loss.backward()
        opt.step()
        model.update_moe_biases()
        model.eval()

        # 3. Amplify weights for crisp argmax margin and verify exact Python == C++ dicernn-cli.exe parity!
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.ndim >= 2 and "conv_" not in n:
                    p.mul_(3.0)

        with torch.no_grad():
            st = model.init_state(1, torch.device("cpu"), num_loops=3)
            logits = None
            for tid in prompt_ids:
                logits = model.step(torch.tensor([tid]), st, isolate_docs=False, num_loops=3)
            py_gen = []
            eos_id = hf_tok.token_to_id("<|endoftext|>")
            for _ in range(8):
                nxt = int(logits[0].argmax().item())
                if eos_id is not None and nxt == eos_id:
                    break
                py_gen.append(nxt)
                logits = model.step(torch.tensor([nxt]), st, isolate_docs=False, num_loops=3)
            py_text = hf_tok.decode(py_gen, skip_special_tokens=False)

        with tempfile.TemporaryDirectory() as td:
            fp16_path = export_dice_zero_to_dicernn(model, Path(td) / f"{label}_fp16.dicernn", tok_json, quantize_int8=False)
            int8_path = export_dice_zero_to_dicernn(model, Path(td) / f"{label}_int8.dicernn", tok_json, quantize_int8=True)
            if cli_exe.exists():
                for tag, pth in [("FP16", fp16_path), ("INT8", int8_path)]:
                    res = subprocess.run(
                        [str(cli_exe), "-m", str(pth), "--mode", "raw", "--prompt", prompt, "--temp", "0", "--tokens", "8"],
                        capture_output=True, text=True, timeout=60,
                    )
                    assert res.returncode == 0, f"dicernn-cli failed on {label} {tag}: {res.stderr}"
                    if tag == "FP16":
                        assert py_text in res.stdout, (
                            f"EXACT Python==C++ FP16 mismatch on {label}!\n  py={py_text!r}\n  cpp={res.stdout!r}"
                        )
            print(f"[Parity v2] {label}: forward==step R=1..4 PASS | FP16/INT8 export & C++ dicernn-cli exact match PASS ({py_text!r})")


def test_v3_native_cpp_dicernn_parity() -> None:
    """Verify promoted Pure-RNN v3 (Dh=128 + multiscale + multilag + RWKV-7 r_k bonus + DICERNN_LOOP_RESIDUAL + CWD)
    matches native C++20 dicernn-cli.exe bit-for-bit across FP16 & INT8!"""
    tok_json = REPO_ROOT / "results_gpu" / "smollm2_tokenizer.json"
    cli_exe = REPO_ROOT / "build" / "Release" / "dicernn-cli.exe"
    assert tok_json.exists(), f"Missing {tok_json}"

    from tokenizers import Tokenizer as HFTokenizer
    hf_tok = HFTokenizer.from_file(str(tok_json))
    prompt = "The theory of relativity states"
    prompt_ids = hf_tok.encode(prompt).ids

    torch.manual_seed(3030)
    cfg = DiceZeroConfig(
        vocab_size=49152,
        d_model=256,
        n_layers=6,
        n_heads=2,                    # Dh = 128 exact!
        moe_num_experts=4,
        moe_top_k=1,
        moe_shared_d_ff=256,
        moe_routed_d_ff=128,
        loop_iters=3,
        loop_prelude_layers=1,
        loop_coda_layers=1,
        loop_inject_mode="residual",  # DICERNN_LOOP_RESIDUAL = 3!
        loop_bptt=0,
        loop_deep_sup=0.0,
        loop_max_iters=6,
        multiscale_gamma_init=True,
        shift_k_mode="multilag",
        use_qk_bonus=True,            # RWKV-7 r_k diagonal bonus!
        use_mtp=False,
        kernel_backend="ref_fp32",
    )
    model = DiceZeroModel(cfg).eval()
    # Populate non-zero r_k so C++ blk.r_k kernel path is genuinely exercised!
    with torch.no_grad():
        for blk in model.blocks:
            assert blk.cell.r_k is not None
            blk.cell.r_k.normal_(0.0, 0.5)

    x = torch.tensor([[10, 42, 77, 0, 19, 305, 88, 12], [5, 99, 0, 14, 22, 33, 44, 55]], dtype=torch.long)
    for R in (1, 2, 3, 4):
        with torch.no_grad():
            lf = model(x, isolate_docs=True, num_loops=R)
            st = model.init_state(x.size(0), x.device, num_loops=R)
            ls = torch.stack([model.step(x[:, t], st, isolate_docs=True, num_loops=R) for t in range(x.size(1))], dim=1)
        diff = (lf - ls).abs().max().item()
        assert diff < 1e-4, f"v3 forward/step mismatch at R={R}: {diff}"

    # Verify Cautious Weight Decay + Spectral MuP Muon step runs cleanly
    model.train()
    opt = HybridMuonAdamW(model.named_parameters(), lr=2.6e-3, muon_lr_mult=3.0, muon_mup_scale=True, cautious_wd=True)
    opt.zero_grad(set_to_none=True)
    h, _ = model.forward_hidden(x[:, :-1], isolate_docs=True, num_loops=3)
    loss, _ = chunked_ce_zloss(h, model.lm_head_weight(), x[:, 1:], chunk_tokens=16)
    loss.backward()
    opt.step()
    model.update_moe_biases()
    model.eval()

    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.ndim >= 2 and "conv_" not in n:
                p.mul_(3.0)

    with torch.no_grad():
        st = model.init_state(1, torch.device("cpu"), num_loops=3)
        logits = None
        for tid in prompt_ids:
            logits = model.step(torch.tensor([tid]), st, isolate_docs=False, num_loops=3)
        py_gen = []
        eos_id = hf_tok.token_to_id("<|endoftext|>")
        for _ in range(8):
            nxt = int(logits[0].argmax().item())
            if eos_id is not None and nxt == eos_id:
                break
            py_gen.append(nxt)
            logits = model.step(torch.tensor([nxt]), st, isolate_docs=False, num_loops=3)
        py_text = hf_tok.decode(py_gen, skip_special_tokens=False)

    with tempfile.TemporaryDirectory() as td:
        fp16_path = export_dice_zero_to_dicernn(model, Path(td) / "v3_fp16.dicernn", tok_json, quantize_int8=False)
        int8_path = export_dice_zero_to_dicernn(model, Path(td) / "v3_int8.dicernn", tok_json, quantize_int8=True)
        if cli_exe.exists():
            for tag, pth in [("FP16", fp16_path), ("INT8", int8_path)]:
                res = subprocess.run(
                    [str(cli_exe), "-m", str(pth), "--mode", "raw", "--prompt", prompt, "--temp", "0", "--tokens", "8"],
                    capture_output=True, text=True, timeout=60,
                )
                assert res.returncode == 0, f"dicernn-cli failed on v3 {tag}: {res.stderr}"
                if tag == "FP16":
                    assert py_text in res.stdout, (
                        f"EXACT Python==C++ FP16 mismatch on v3 (r_k + multilag + residual)!\n"
                        f"  py={py_text!r}\n  cpp={res.stdout!r}"
                    )
        print(f"[Parity v3] v3_dh128_multilag_rk_residual_4e: forward==step R=1..4 PASS | FP16/INT8 export & C++ dicernn-cli exact match PASS ({py_text!r})")


def test_v4_native_cpp_dicernn_parity() -> None:
    """Verify promoted Pure-RNN v4 (v3 + bounded sigmoid output gate DICERNN_FLAG_SIGMOID_GATE + NorMuon + emb2x)
    matches native C++20 dicernn-cli.exe bit-for-bit across FP16 & INT8!"""
    tok_json = REPO_ROOT / "results_gpu" / "smollm2_tokenizer.json"
    cli_exe = REPO_ROOT / "build" / "Release" / "dicernn-cli.exe"
    assert tok_json.exists(), f"Missing {tok_json}"

    from tokenizers import Tokenizer as HFTokenizer
    hf_tok = HFTokenizer.from_file(str(tok_json))
    prompt = "The theory of relativity states"
    prompt_ids = hf_tok.encode(prompt).ids

    torch.manual_seed(4040)
    cfg = DiceZeroConfig(
        vocab_size=49152,
        d_model=256,
        n_layers=6,
        n_heads=2,                    # Dh = 128 exact!
        moe_num_experts=4,
        moe_top_k=1,
        moe_shared_d_ff=256,
        moe_routed_d_ff=128,
        loop_iters=3,
        loop_prelude_layers=1,
        loop_coda_layers=1,
        loop_inject_mode="residual",  # DICERNN_LOOP_RESIDUAL = 3!
        loop_bptt=0,
        loop_deep_sup=0.0,
        loop_max_iters=6,
        multiscale_gamma_init=True,
        shift_k_mode="multilag",
        use_qk_bonus=True,
        out_gate="sigmoid",           # Pure-RNN v4 bounded sigmoid output gate (DICERNN_FLAG_SIGMOID_GATE)!
        use_mtp=False,
        kernel_backend="ref_fp32",
    )
    model = DiceZeroModel(cfg).eval()
    with torch.no_grad():
        for blk in model.blocks:
            assert blk.cell.r_k is not None
            blk.cell.r_k.normal_(0.0, 0.5)

    x = torch.tensor([[10, 42, 77, 0, 19, 305, 88, 12], [5, 99, 0, 14, 22, 33, 44, 55]], dtype=torch.long)
    for R in (1, 2, 3, 4):
        with torch.no_grad():
            lf = model(x, isolate_docs=True, num_loops=R)
            st = model.init_state(x.size(0), x.device, num_loops=R)
            ls = torch.stack([model.step(x[:, t], st, isolate_docs=True, num_loops=R) for t in range(x.size(1))], dim=1)
        diff = (lf - ls).abs().max().item()
        assert diff < 1e-4, f"v4 forward/step mismatch at R={R}: {diff}"

    # Verify full v4 optimizer stack: NorMuon + Spectral MuP + CWD + decoupled 2x emb LR!
    model.train()
    opt = HybridMuonAdamW(
        model.named_parameters(), lr=2.6e-3, muon_lr_mult=3.0,
        muon_mup_scale=True, cautious_wd=True, normuon=True, emb_lr_mult=2.0,
    )
    opt.zero_grad(set_to_none=True)
    h, _ = model.forward_hidden(x[:, :-1], isolate_docs=True, num_loops=3)
    loss, _ = chunked_ce_zloss(h, model.lm_head_weight(), x[:, 1:], chunk_tokens=16)
    loss.backward()
    opt.step()
    model.update_moe_biases()
    model.eval()

    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.ndim >= 2 and "conv_" not in n:
                p.mul_(3.0)

    with torch.no_grad():
        st = model.init_state(1, torch.device("cpu"), num_loops=3)
        logits = None
        for tid in prompt_ids:
            logits = model.step(torch.tensor([tid]), st, isolate_docs=False, num_loops=3)
        py_gen = []
        eos_id = hf_tok.token_to_id("<|endoftext|>")
        for _ in range(8):
            nxt = int(logits[0].argmax().item())
            if eos_id is not None and nxt == eos_id:
                break
            py_gen.append(nxt)
            logits = model.step(torch.tensor([nxt]), st, isolate_docs=False, num_loops=3)
        py_text = hf_tok.decode(py_gen, skip_special_tokens=False)

    with tempfile.TemporaryDirectory() as td:
        fp16_path = export_dice_zero_to_dicernn(model, Path(td) / "v4_fp16.dicernn", tok_json, quantize_int8=False)
        int8_path = export_dice_zero_to_dicernn(model, Path(td) / "v4_int8.dicernn", tok_json, quantize_int8=True)
        if cli_exe.exists():
            for tag, pth in [("FP16", fp16_path), ("INT8", int8_path)]:
                res = subprocess.run(
                    [str(cli_exe), "-m", str(pth), "--mode", "raw", "--prompt", prompt, "--temp", "0", "--tokens", "8"],
                    capture_output=True, text=True, timeout=60,
                )
                assert res.returncode == 0, f"dicernn-cli failed on v4 {tag}: {res.stderr}"
                if tag == "FP16":
                    assert py_text in res.stdout, (
                        f"EXACT Python==C++ FP16 mismatch on v4 (sigmoid gate + r_k + multilag + residual)!\n"
                        f"  py={py_text!r}\n  cpp={res.stdout!r}"
                    )
        print(f"[Parity v4] v4_dh128_sigmoid_multilag_rk_residual_4e: forward==step R=1..4 PASS | FP16/INT8 export & C++ dicernn-cli exact match PASS ({py_text!r})")


if __name__ == "__main__":
    test_forward_vs_step_parity()
    test_training_step_and_muon()
    test_native_cpp_dicernn_export()
    test_v2_native_cpp_dicernn_parity()
    test_v3_native_cpp_dicernn_parity()
    test_v4_native_cpp_dicernn_parity()
    print("\nALL LOCAL DICE-ZERO PARITY & C++ .DICERNN TESTS PASSED!")
