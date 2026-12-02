r"""
Clean CLI natural language generator for our 100% Pure Dense KDA-DeltaNet RNN
(supporting both FP16 GPU/CPU and INT8 quantized mobile checkpoints!).

Usage:
    .venv-rocm\Scripts\python.exe generate.py --prompt "Once upon a time, a tiny fox" --tokens 200
    .venv-rocm\Scripts\python.exe generate.py --checkpoint results_gpu/pure_kda_30m_int8.pt --device cpu --prompt "Once upon a time,"
    .venv-rocm\Scripts\python.exe generate.py --list
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from models.calc_alu import generate_with_calc
from models.pure_rnn import PureKDARNN, PureRNNConfig
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from data_utils.fineweb_dolly_data import CorpusBPETokenizer


def load_pure_rnn_checkpoint(path: Path, device: torch.device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    raw_tp = str(ckpt["tokenizer_path"]).replace("\\", "/")
    tp = Path(raw_tp)
    if not tp.exists():
        for cand in (path.parent / tp.name, Path("results_gpu") / tp.name):
            if cand.exists():
                tp = cand
                break
    tokenizer = CorpusBPETokenizer.load(tp)
    if arch in ("pure_kda_rnn", "pure_kda_rnn_int8"):
        model = PureKDARNN(PureRNNConfig(**ckpt["model_kwargs"])).cpu().eval()
    elif arch in (
        "frontier_pure_rnn",
        "frontier_pure_rnn_int8",
        "frontier_pure_rnn_nalu_int8",
        "frontier_pure_rnn_calcexpert_int8",
        "frontier_pure_rnn_calcexpert_int8_pc",
    ):
        model = FrontierPureRNN(FrontierPureConfig(**ckpt["model_kwargs"])).cpu().eval()
    else:
        raise ValueError(f"Unsupported checkpoint arch '{arch}'.")

    if arch in ("frontier_pure_rnn_calcexpert_int8", "frontier_pure_rnn_calcexpert_int8_pc"):
        # Quantize every block's recurrent cell & SwiGLU FFN to INT8 while keeping CalcExpert ALU exact FP32!
        if arch == "frontier_pure_rnn_calcexpert_int8_pc":
            pc_qcfg = torch.ao.quantization.QConfig(
                activation=torch.ao.quantization.PlaceholderObserver.with_args(
                    dtype=torch.float32, compute_dtype=torch.quint8
                ),
                weight=torch.ao.quantization.default_per_channel_weight_observer,
            )
            for blk in model.blocks:
                blk.cell = torch.ao.quantization.quantize_dynamic(blk.cell, {torch.nn.Linear: pc_qcfg})
                blk.ffn = torch.ao.quantization.quantize_dynamic(blk.ffn, {torch.nn.Linear: pc_qcfg})
        else:
            for blk in model.blocks:
                blk.cell = torch.ao.quantization.quantize_dynamic(blk.cell, {torch.nn.Linear}, dtype=torch.qint8)
                blk.ffn = torch.ao.quantization.quantize_dynamic(blk.ffn, {torch.nn.Linear}, dtype=torch.qint8)
        sd = ckpt["state_dict"]  # Preserve OrderedDict._metadata (required by torch.ao.quantized Linear v3!)
        # Support compact FP16-stored embeddings/head inside INT8 checkpoints (casts cleanly to FP32 & keeps tie!)
        if "tok_emb.weight" in sd and isinstance(sd["tok_emb.weight"], torch.Tensor) and sd["tok_emb.weight"].dtype == torch.float16:
            w32 = sd["tok_emb.weight"].float()
            sd["tok_emb.weight"] = w32
            if "lm_head.weight" in sd:
                sd["lm_head.weight"] = w32
        elif "lm_head.weight" in sd and isinstance(sd["lm_head.weight"], torch.Tensor) and sd["lm_head.weight"].dtype == torch.float16:
            sd["lm_head.weight"] = sd["lm_head.weight"].float()
        model.load_state_dict(sd)
        device = torch.device("cpu")
    elif arch == "frontier_pure_rnn_nalu_int8":
        model.blocks = torch.ao.quantization.quantize_dynamic(model.blocks, {torch.nn.Linear}, dtype=torch.qint8)
        model.load_state_dict(ckpt["state_dict"])
        device = torch.device("cpu")
    elif arch.endswith("_int8"):
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        model.load_state_dict(ckpt["state_dict"])
        device = torch.device("cpu")  # INT8 dynamic quantized linear runs on CPU
    else:
        sd = {k: v.float() for k, v in ckpt["state_dict"].items()}
        model.load_state_dict(sd)
        model = model.to(device)
    model.eval()
    return model, tokenizer, ckpt, device


def main():
    parser = argparse.ArgumentParser(description="Generate text from a PureKDARNN checkpoint (FP16 or INT8).")
    parser.add_argument("--checkpoint", type=str, default="results_pure_frontier/checkpoints/flagship_titans_ttt_30m_multiexpert_int8.pt")
    parser.add_argument("--prompt", type=str, default="### Instruction:\nExplain how photosynthesis works in simple terms.\n\n### Response:\n")
    parser.add_argument("--tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--min-p", type=float, default=0.05)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--rep-penalty", type=float, default=1.10)
    parser.add_argument("--presence-penalty", type=float, default=0.15)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--calc", type=str, default="auto", choices=["auto", "on", "off"], help="Enable exact CalcALU register coprocessor.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--list", action="store_true", help="List available trained checkpoints.")
    args = parser.parse_args()

    if args.list:
        for folder in [Path("results_gpu"), Path("results_pure_frontier/checkpoints")]:
            if folder.exists():
                for p in sorted(folder.glob("*.pt")):
                    print(f"  {p} ({p.stat().st_size / (1024**2):.1f} MB)")
        return

    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model, tok, meta, actual_dev = load_pure_rnn_checkpoint(Path(args.checkpoint), device)
    prompt = args.prompt.replace("\\n", "\n")
    use_calc = (args.calc == "on") or (args.calc == "auto" and bool(meta.get("calc_alu_enabled", False)))

    t0 = time.perf_counter()
    if use_calc and isinstance(model, FrontierPureRNN):
        rep_p = 1.0 if args.temperature <= 0.0 else args.rep_penalty
        pres_p = 0.0 if args.temperature <= 0.0 else args.presence_penalty
        res = generate_with_calc(
            model, tok, prompt, actual_dev,
            max_new_tokens=args.tokens,
            temperature=args.temperature,
            min_p=args.min_p,
            top_p=args.top_p,
            repetition_penalty=rep_p,
            presence_penalty=pres_p,
            enable_calc=True,
        )
        if actual_dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        n_gen = len(res["gen_ids"])
        out_text = (prompt + res["text"]).replace("<|endoftext|>", "").strip()
        extra = f" | calc_calls={res['n_calc_calls']}"
    else:
        prompt_ids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=actual_dev)
        if prompt_ids.numel() == 0:
            prompt_ids = torch.tensor([[1]], dtype=torch.long, device=actual_dev)
        rep_p = 1.0 if args.temperature <= 0.0 else args.rep_penalty
        pres_p = 0.0 if args.temperature <= 0.0 else args.presence_penalty
        out_ids = model.generate(
            prompt_ids,
            max_new_tokens=args.tokens,
            temperature=args.temperature,
            min_p=args.min_p,
            top_p=args.top_p,
            repetition_penalty=rep_p,
            presence_penalty=pres_p,
        )[0].tolist()
        if actual_dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        n_gen = len(out_ids) - prompt_ids.size(1)
        out_text = tok.decode(out_ids).replace("<|endoftext|>", "").strip()
        extra = ""

    vl = meta.get("val_loss", float("nan"))
    print(
        f"--- {meta.get('name', args.checkpoint)} | device={actual_dev} | "
        f"val_loss={vl:.4f} | {n_gen} tok @ {n_gen / max(1e-6, dt):.1f} tok/s{extra} ---"
    )
    print(out_text)


if __name__ == "__main__":
    main()
