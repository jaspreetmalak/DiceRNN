"""
Unit tests for Swarm-Free Pretrain RSI & Layer-5 Analytical Probe Engine (`discovery/pretrain_rsi.py`).

Verifies:
  1. 100% live Layer-5 `Base10LinearALU` parity (`use_live_alu=True` == `use_live_alu=False`) across
     quadratic, cubic, exponential, Fibonacci, Pell, and periodic sequences.
  2. Exact invariant tag classification (`quad`, `cubic`, `geom_3`, `rec_1_1`, `rec_2_1`, `periodic_3`).
  3. Strictly ZERO leakage against all 30 held-out `MysteryLaws-OOD` in both elementary cold-start
     and `PretrainRSIEngine` buffer ingestion.
  4. End-to-end swarm-free RSI cycle on a live `FrontierPureRNN` (`CalcExpert` + `VMExpert`).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch

from data_utils.fineweb_dolly_data import CorpusBPETokenizer
from discovery.discovery_engine import sample_mystery_laws_ood
from discovery.pretrain_rsi import (
    PretrainRSIEngine,
    compute_alu_analytical_probe,
    sample_elementary_probe_repair_trace,
)
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from models.vm_expert import VMExpert


def test_live_alu_analytical_probe():
    vm_ex = VMExpert(d_model=64, n_digits=24)
    cases = [
        ("centered_sq", [1, 2, 3, 4, 5], [1, 5, 13, 25, 41], "quad"),
        ("cubes", [1, 2, 3, 4, 5], [1, 8, 27, 64, 125], "cubic"),
        ("powers_of_3_p1", [1, 2, 3, 4, 5], [4, 10, 28, 82, 244], "geom_3"),
        ("fibonacci", [0, 1, 2, 3, 4, 5], [0, 1, 1, 2, 3, 5], "rec_1_1"),
        ("pell", [0, 1, 2, 3, 4, 5], [0, 1, 2, 5, 12, 29], "rec_2_1"),
        ("mod_3_cycle", [1, 2, 3, 4, 5, 6], [1, 2, 0, 1, 2, 0], "periodic_3"),
    ]
    for name, xs, ys, exp_tag in cases:
        p_live = compute_alu_analytical_probe(vm_ex, xs, ys, use_live_alu=True)
        p_fast = compute_alu_analytical_probe(vm_ex, xs, ys, use_live_alu=False)
        assert p_live == p_fast, f"Live ALU vs fast mismatch on {name}: {p_live} vs {p_fast}"
        assert p_live["tag"] == exp_tag, f"Tag mismatch on {name}: got {p_live['tag']}, expected {exp_tag}"
    print("[PASS] Live Layer-5 Base10LinearALU Analytical Probe: 6/6 exact parity + invariant tags!")


def test_zero_leakage_and_rsi_cycle():
    vm_ex = VMExpert(d_model=64, n_digits=24)
    rng = np.random.default_rng(42)
    banned = {(tuple(it["xs"]), tuple(it["ys"])) for it in sample_mystery_laws_ood()}

    # 1. Verify 300 elementary cold-start traces have 0 nonlinear/loop/mod/recurrence leaks & 0 OOD overlap
    for _ in range(300):
        tr = sample_elementary_probe_repair_trace(rng, vm_ex)
        assert (tuple(tr["xs"]), tuple(tr["ys"])) not in banned
        for forbidden in ("for ", "while ", "if ", "%", "//", "n * n"):
            assert forbidden not in tr["code"], f"Forbidden construct {forbidden!r} in cold-start: {tr['code']}"

    # 2. Verify PretrainRSIEngine runs a full swarm-free cycle on a tiny FrontierPureRNN
    tok = CorpusBPETokenizer.load(_Path("results_gpu/bpe_fineweb_dolly_8192.json"))
    cfg = FrontierPureConfig(
        vocab_size=tok.vocab_size,
        d_model=128,
        n_layers=2,
        n_heads=4,
        d_ff=256,
        cell_kind="titans_ttt_mlp",
        ttt_chunk_size=16,
        calc_expert_layer=1,
        vm_expert_layer=1,
    )
    model = FrontierPureRNN(cfg).cpu().eval()
    rsi = PretrainRSIEngine()
    out = rsi.run_rsi_cycle(model, tok, model.blocks[1].vm_expert, torch.device("cpu"), rng, n_conjectures=4, max_turns=2)
    assert out["added"] >= 1, f"Expected >=1 verified RSI entry, got {out}"
    for it in rsi.buffer:
        assert (tuple(it["xs"]), tuple(it["ys"])) not in banned
    pairs = rsi.sample_training_pairs(4, rng, model.blocks[1].vm_expert)
    assert len(pairs) == 4
    print(f"[PASS] Zero-leakage cold-start (300 traces) + Swarm-Free Pretrain RSI cycle: {out}")


if __name__ == "__main__":
    test_live_alu_analytical_probe()
    test_zero_leakage_and_rsi_cycle()
    print("\nALL PRETRAIN RSI TESTS PASSED 100%!")
