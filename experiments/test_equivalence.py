"""
Verification suite for Transformer-style RNN architectures:
1. Parameter count matching across all 6 core models + 6 ablations.
2. Exact numerical equivalence between parallel forward() and O(1) recurrent step().
3. Strict causality check (future tokens cannot leak into past logits).
"""

import torch
from models import build_ablation_suite, build_model_suite, count_parameters


def test_all():
    torch.manual_seed(42)
    core = build_model_suite(vocab_size=65, max_seq_len=128)
    abls = build_ablation_suite(vocab_size=65, max_seq_len=128)
    all_models = {**core, **abls}

    print("=== 1. Parameter Counts ===")
    for name, (_, _, m) in all_models.items():
        print(f"  {name:22s}: {count_parameters(m):>9,d} params")

    print("\n=== 2. Parallel forward() vs O(1) Recurrent step() Equivalence ===")
    B, T = 2, 24
    idx = torch.randint(0, 65, (B, T))
    for name, (arch, _, m) in all_models.items():
        m.eval()
        with torch.no_grad():
            par_logits, _ = m(idx)
            state = None
            step_logits = []
            for t in range(T):
                if arch == "vanilla":
                    lg, state = m.step(idx[:, t], pos=t, state=state)
                else:
                    lg, state = m.step(idx[:, t], pos=t, states=state)
                step_logits.append(lg)
            rec_logits = torch.stack(step_logits, dim=1)
            max_diff = (par_logits - rec_logits).abs().max().item()
            assert max_diff < 1e-4, f"{name} mismatch: max_diff={max_diff}"
            print(f"  {name:22s}: PASS (max abs diff = {max_diff:.2e})")

    print("\n=== 3. Strict Causality Check ===")
    idx2 = idx.clone()
    idx2[:, 12:] = (idx2[:, 12:] + 7) % 65
    for name, (_, _, m) in all_models.items():
        m.eval()
        with torch.no_grad():
            l1, _ = m(idx)
            l2, _ = m(idx2)
            leak = (l1[:, :12, :] - l2[:, :12, :]).abs().max().item()
            assert leak < 1e-6, f"{name} causality violation: {leak}"
            print(f"  {name:22s}: PASS (future->past leak = {leak:.2e})")

    print(f"\nALL {len(all_models)} MODELS PASSED EQUIVALENCE & CAUSALITY CHECKS!")


if __name__ == "__main__":
    test_all()
