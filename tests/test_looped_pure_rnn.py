"""
Comprehensive CPU-only verification suite for Design-A Looped Pure-RNN
(2D Recurrence: Time x Depth, Shared Weights + Independent Per-Loop Matrix States S[r, l]).

Verifies:
  1. 100% backward compatibility for unlooped checkpoints (loop_iters=1 -> zero extra keys).
  2. Exact parallel forward() == O(1) sequential step() parity across ALL 5 pure-RNN cells,
     all 3 loop injection modes (gated, adapter, none), EOS doc resets, and test-time loop scaling.
  3. Coda CalcExpert + VMExpert integration + clear_expert_states() / is_expert_reading().
  4. Full BPTT & Huginn-style Truncated BPTT (loop_bptt_iters=2 @ R=4) + Ouro Deep Supervision
     gradient flow to Prelude, tok_emb, loop adapters, Core, and Coda.
  5. Dev X-ray inspect_loop_trajectory() (per-loop Logit Lens + entropy + hidden delta).
  6. CPU dynamic INT8 quantization + test-time generate(num_loops=R) + state_memory_kb(R).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn.functional as F

from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from training.train_flagship_multi_expert import make_vm_nop_targets
from training.train_flagship_neural_alu import make_story_nop_targets


def _step_sequence(model: FrontierPureRNN, idx: torch.Tensor, isolate_docs: bool = True, num_loops: int | None = None) -> torch.Tensor:
    st = None
    outs = []
    for t in range(idx.size(1)):
        lg, st = model.step(idx[:, t], states=st, isolate_docs=isolate_docs, num_loops=num_loops)
        outs.append(lg)
    return torch.stack(outs, dim=1)


def test_unlooped_backward_compat():
    torch.manual_seed(0)
    cfg = FrontierPureConfig(vocab_size=128, d_model=64, n_layers=4, n_heads=2, d_ff=128, cell_kind="gendelta_vfirst")
    m = FrontierPureRNN(cfg).eval()
    assert not m.is_looped
    assert m.effective_layers_for() == 4
    sd_keys = set(m.state_dict().keys())
    for forbidden in ("loop_step_emb.weight", "loop_state_norm.weight", "loop_pre_norm.weight", "loop_inject_gate.weight"):
        assert forbidden not in sd_keys, f"Unlooped model should not allocate {forbidden}"
    idx = torch.randint(1, 128, (2, 12))
    idx[0, 5] = cfg.eos_id
    with torch.no_grad():
        lg_fwd, _ = m(idx, isolate_docs=True)
        lg_stp = _step_sequence(m, idx, isolate_docs=True)
    diff = float((lg_fwd - lg_stp).abs().max().item())
    assert diff < 1e-4, f"Unlooped parity drift: {diff}"
    print(f"  [PASS] Unlooped backward compat (0 extra keys, parity diff={diff:.2e})")


def test_design_a_forward_step_parity_all_cells_and_modes():
    cells = ["kda", "gendelta_vfirst", "titans_momentum", "ttt_mlp", "titans_ttt_mlp"]
    for cell_kind in cells:
        for mode in ("gated", "adapter", "none"):
            torch.manual_seed(17)
            cfg = FrontierPureConfig(
                vocab_size=128,
                d_model=64,
                n_layers=5,           # 1 Prelude + 3 Core + 1 Coda
                n_heads=2,
                d_ff=128,
                cell_kind=cell_kind,  # type: ignore[arg-type]
                ttt_chunk_size=8,
                conv_kernel=4,
                eos_id=0,
                stable_gates=True,
                gate_mode="long_stable",
                loop_iters=3,
                loop_prelude_layers=1,
                loop_coda_layers=1,
                loop_inject_mode=mode,
            )
            m = FrontierPureRNN(cfg).eval()
            assert m.is_looped
            assert m.effective_layers_for() == 1 + 3 * 3 + 1 == 11
            idx = torch.randint(1, 128, (2, 16))  # exact multiple of ttt_chunk_size=8
            idx[0, 6] = 0
            idx[1, 11] = 0
            # Test training depth (R=3), reduced depth (R=1), and test-time extrapolated depth (R=5)!
            for r_test in (1, 3, 5):
                with torch.no_grad():
                    lg_fwd, _ = m(idx, isolate_docs=True, num_loops=r_test)
                    lg_stp = _step_sequence(m, idx, isolate_docs=True, num_loops=r_test)
                diff = float((lg_fwd - lg_stp).abs().max().item())
                assert diff < 1e-4, f"Parity failed for cell={cell_kind}, mode={mode}, R={r_test}: diff={diff}"
            # Verify state memory scales cleanly with effective depth
            kb_1 = m.state_memory_kb(num_loops=1)
            kb_3 = m.state_memory_kb(num_loops=3)
            kb_5 = m.state_memory_kb(num_loops=5)
            assert kb_1 < kb_3 < kb_5, f"state_memory_kb should scale with R: {kb_1}, {kb_3}, {kb_5}"
        print(f"  [PASS] Parity across gated/adapter/none + R={{1,3,5}} for cell={cell_kind} (diff < 1e-4)")


def test_bptt_truncated_bptt_deep_sup_and_coda_experts():
    for bptt_k, inject_mode in ((0, "gated"), (2, "gated"), (2, "adapter"), (1, "gated")):
        torch.manual_seed(42)
        cfg = FrontierPureConfig(
            vocab_size=128,
            d_model=64,
            n_layers=6,              # 1 Prelude + 3 Core + 2 Coda (expert in Coda layer 4!)
            n_heads=2,
            d_ff=128,
            cell_kind="gendelta_vfirst",
            conv_kernel=4,
            eos_id=0,
            calc_expert_layer=4,
            vm_expert_layer=4,
            detach_router_input=True,
            loop_iters=4,
            loop_prelude_layers=1,
            loop_coda_layers=2,
            loop_bptt_iters=bptt_k,
            loop_inject_mode=inject_mode,
        )
        m = FrontierPureRNN(cfg).train()
        B, T = 2, 16
        idx = torch.randint(1, 128, (B, T))
        tgt = torch.randint(1, 128, (B, T))
        c_nop = make_story_nop_targets(B, T, idx.device)
        v_nop = make_vm_nop_targets(B, T, idx.device)
        logits, lm_loss, rt_loss, loop_lgs = m(
            idx, targets=tgt, isolate_docs=True,
            calc_targets=c_nop, vm_targets=v_nop,
            return_router_loss=True, return_loop_logits=True,
        )
        assert logits.shape == (B, T, 128)
        assert len(loop_lgs) == 4
        ds_terms = [
            F.cross_entropy(lg_r.reshape(-1, 128), tgt.reshape(-1))
            for lg_r in loop_lgs[:-1]
            if lg_r.requires_grad
        ]
        loss = lm_loss + 0.1 * rt_loss + (0.15 * (sum(ds_terms) / len(ds_terms)) if ds_terms else 0.0)
        assert torch.isfinite(loss), f"Non-finite loss: {loss}"
        loss.backward()

        # Verify Prelude, tok_emb, loop modules, Core, and Coda ALL get finite non-zero gradients!
        must_have_grad = [
            "tok_emb.weight",
            "blocks.0.ffn.w_down.weight",          # Prelude
            "blocks.1.ffn.w_down.weight",          # Core
            "blocks.4.ffn.w_down.weight",          # Coda (with experts)
            "blocks.5.ffn.w_down.weight",          # Final Coda
            "loop_step_emb.weight",
            "loop_state_norm.weight",
            "loop_pre_norm.weight",
            "loop_inject_gate.weight" if inject_mode == "gated" else "loop_adapter.weight",
            "norm_f.weight",
        ]
        p_map = dict(m.named_parameters())
        for name in must_have_grad:
            g = p_map[name].grad
            assert g is not None, f"Missing gradient on {name} (bptt={bptt_k}, mode={inject_mode})"
            assert torch.isfinite(g).all(), f"Non-finite gradient on {name}"
            assert float(g.abs().sum().item()) > 0.0, f"Zero gradient on {name} (bptt={bptt_k}, mode={inject_mode})"

        # Verify state helpers work seamlessly on looped states!
        m.eval()
        with torch.no_grad():
            _, st = m.step(idx[:1, 0], states=None, isolate_docs=True)
            assert len(st["layers"]) == m.effective_layers_for(4) == 1 + 4 * 3 + 2 == 15
            # Expert slot is at index 1 + 4*3 + 0 = 13!
            assert isinstance(st["layers"][13], dict) and "calc" in st["layers"][13] and "vm" in st["layers"][13]
            _ = m.is_expert_reading(st)
            m.clear_expert_states(st)
            assert st["layers"][13]["calc"] is None and st["layers"][13]["vm"] is None
    print("  [PASS] Full & Truncated BPTT + Deep Supervision + Coda Calc/VM + state helpers verified!")


def test_logit_lens_and_cpu_int8_generate():
    torch.manual_seed(99)
    cfg = FrontierPureConfig(
        vocab_size=128,
        d_model=64,
        n_layers=6,
        n_heads=2,
        d_ff=128,
        cell_kind="gendelta_vfirst",
        calc_expert_layer=4,
        loop_iters=3,
        loop_prelude_layers=1,
        loop_coda_layers=2,
        loop_inject_mode="gated",
    )
    m = FrontierPureRNN(cfg).eval()
    prompt = torch.randint(1, 128, (1, 10))
    traj = m.inspect_loop_trajectory(prompt, num_loops=4, top_k=3)
    assert len(traj) == 5, f"Expected 4 loops + coda_final = 5 stages, got {len(traj)}"
    assert [s["stage"] for s in traj] == ["loop_1", "loop_2", "loop_3", "loop_4", "coda_final"]
    for stg in traj:
        assert stg["entropy"] >= 0.0 and len(stg["top_k"]) == 3

    # CPU Dynamic INT8 quantization + test-time depth extrapolation in generate()
    for blk in m.blocks:
        blk.cell = torch.ao.quantization.quantize_dynamic(blk.cell, {torch.nn.Linear}, dtype=torch.qint8)
        blk.ffn = torch.ao.quantization.quantize_dynamic(blk.ffn, {torch.nn.Linear}, dtype=torch.qint8)
    out3 = m.generate(prompt, max_new_tokens=6, temperature=0.0, num_loops=3)
    out5 = m.generate(prompt, max_new_tokens=6, temperature=0.0, num_loops=5)
    assert out3.shape == (1, 16) and out5.shape == (1, 16)
    print(f"  [PASS] Logit Lens ({len(traj)} stages) + CPU INT8 generate(R=3 & R=5) verified!")


if __name__ == "__main__":
    print("=== Design-A Looped Pure-RNN CPU Verification Suite ===")
    test_unlooped_backward_compat()
    test_design_a_forward_step_parity_all_cells_and_modes()
    test_bptt_truncated_bptt_deep_sup_and_coda_experts()
    test_logit_lens_and_cpu_int8_generate()
    print("=== ALL DESIGN-A LOOPED PURE-RNN TESTS PASSED! ===")
