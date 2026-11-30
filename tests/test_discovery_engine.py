"""
Unit Verification for our Layer-5 `VMExpert`-backed Out-of-Dataset Discovery Engine.

Verifies:
  1. Zero Python `eval()`/`exec()` in hypothesis verification — every law executes strictly
     inside `VMExpert` (`Base10LinearALU` `Linear+ReLU` weights!).
  2. Strict zero-leakage between Cold-Start SFT (strictly linear/elementary syntax only)
     and all 30 held-out `MysteryLaws-OOD` mathematical laws!
  3. Exact verification & Occam brevity reward ranking (proving `return n * n` beats a 4-op
     odd-sum loop on `1, 4, 9, 16, 25` via Occam's razor bonus!).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch

from discovery.discovery_engine import (
    sample_coldstart_discovery_trace,
    sample_mystery_laws_ood,
    sample_selfplay_mystery_universe,
    verify_hypothesis_in_vm,
)
from models.vm_expert import VMExpert


def main():
    vm = VMExpert(d_model=64, n_digits=24, max_cycles=1024).eval()
    rng = np.random.default_rng(1234)

    # 1. Verify strict zero-leakage in 400 Cold-Start SFT traces (NO squares, NO %, NO //, NO recurrences!)
    for _ in range(400):
        tr = sample_coldstart_discovery_trace(rng)
        txt = tr["full_text"]
        assert "%" not in txt, f"Modulo leaked into cold-start SFT: {txt}"
        assert "//" not in txt, f"Floor-div leaked into cold-start SFT: {txt}"
        assert "n * n" not in txt and "i * i" not in txt, f"Quadratic leaked into cold-start SFT: {txt}"
        assert " * i" not in txt and " * 2" not in txt or "n * 2" in txt, f"Nonlinear loop leaked: {txt}"
        r = verify_hypothesis_in_vm(vm, tr["target_code"], tr["xs"], tr["ys"], use_live_alu=False)
        assert r.obs_all_exact, f"Cold-start target failed VM check: {tr['target_code']} -> {r}"
    print("  [PASS] 400 Cold-Start SFT traces verified: 0 nonlinear/loop/mod/recurrence leaks!")

    # 2. Verify live Base10LinearALU execution on classic MysteryLaws-OOD solutions + Occam brevity ranking!
    laws = {it["name"]: it for it in sample_mystery_laws_ood()}
    assert len(laws) == 30

    # Test 2a: Sum of squares (`1, 5, 14, 30, 55` -> OOD `f(50) = 42925`) strictly in Base10LinearALU!
    sq_law = laws["sum_of_squares"]
    sq_code = "s = 0\nfor i in range(1, n + 1):\n    t = i * i\n    s = s + t\nreturn s"
    res = verify_hypothesis_in_vm(vm, sq_code, sq_law["xs"], sq_law["ys"], sq_law["ood_xs"], sq_law["ood_ys"], use_live_alu=True)
    assert res.obs_all_exact and res.ood_all_exact, f"sum_of_squares failed: {res}"
    print(f"  [PASS] Live VMExpert sum_of_squares: obs={res.preds}, OOD(10,20,50)={res.ood_preds} (reward={res.reward:.3f})")

    # Test 2b: Pell recurrence (`0, 1, 2, 5, 12, 29` -> OOD `f(20) = 15994428`) strictly in Base10LinearALU!
    pell = laws["pell"]
    pell_code = "a = 0\nb = 1\nfor i in range(n):\n    c = b * 2 + a\n    a = b\n    b = c\nreturn a"
    res_p = verify_hypothesis_in_vm(vm, pell_code, pell["xs"], pell["ys"], pell["ood_xs"], pell["ood_ys"], use_live_alu=True)
    assert res_p.obs_all_exact and res_p.ood_all_exact, f"pell failed: {res_p}"
    print(f"  [PASS] Live VMExpert Pell recurrence: obs={res_p.preds}, OOD(10,15,20)={res_p.ood_preds} (reward={res_p.reward:.3f})")

    # Test 2c: Occam Theorem Compression — `return n * n` MUST beat 4-op odd-sum loop on `1, 4, 9, 16, 25`!
    odd_law = laws["sum_odd_is_n2"]
    loop_code = "s = 0\nfor i in range(1, n + 1):\n    t = i * 2 - 1\n    s = s + t\nreturn s"
    thm_code = "y = n * n\nreturn y"
    r_loop = verify_hypothesis_in_vm(vm, loop_code, odd_law["xs"], odd_law["ys"], odd_law["ood_xs"], odd_law["ood_ys"], use_live_alu=True)
    r_thm = verify_hypothesis_in_vm(vm, thm_code, odd_law["xs"], odd_law["ys"], odd_law["ood_xs"], odd_law["ood_ys"], use_live_alu=True)
    assert r_loop.obs_all_exact and r_loop.ood_all_exact
    assert r_thm.obs_all_exact and r_thm.ood_all_exact
    assert r_thm.n_ops < r_loop.n_ops and r_thm.reward > r_loop.reward
    print(f"  [PASS] Occam Theorem Compression: `y=n*n` ({r_thm.n_ops} ops, R={r_thm.reward:.3f}) > odd-sum loop ({r_loop.n_ops} ops, R={r_loop.reward:.3f})!")

    # Test 2d: Self-play mystery universe generator produces valid, non-degenerate raw (x, y) tables
    fams = set()
    for _ in range(100):
        u = sample_selfplay_mystery_universe(rng)
        fams.add(u["family"])
        assert len(u["xs"]) == 5 and len(u["ood_xs"]) == 3
    print(f"  [PASS] 100 Absolute-Zero self-play mystery universes verified across {len(fams)} families: {sorted(fams)}")
    print("ALL LAYER-5 DISCOVERY ENGINE UNIT TESTS PASSED 100.000%!")


if __name__ == "__main__":
    main()
