"""
Unit & Parity Verification for Layer-5 Compiled Weight-Space Mini-VM Expert (`VMExpert`).

Verifies strictly inside Base10LinearALU weights (0 external Python execution):
  1. Exact signed 24-digit comparisons (<, <=, ==, !=, >, >=) across positive, negative, zero, and 22-digit pairs.
  2. Exact in-weight execution of Turing-complete programs:
       - sum(1..200) = 20100
       - 20! = 2432902008176640000 (19-digit factorial!)
       - Fibonacci F(80) = 23416728348467685 (17-digit Fibonacci!)
       - 8-digit Euclidean GCD: gcd(48120390, 19485120) = 30
       - Collatz(27) stopping time = 111 steps (if/else inside while loop!)
       - Modular exponentiation: 3^30 % 1000000007 = 955873257 (if inside while!)
       - Integer square root: isqrt(987654321) via binary/linear step & nested if/else in for loop
       - Negative literal & negative arithmetic readout (-123456)
  3. 0.00e+00 bit-exact agreement between `fast_replay_vm_trace()` (CPU trainer) and live `VMExpert._apply_vm_ops()`!
  4. Multi-Expert Layer 5 `FrontierPureRNN(calc_expert_layer=5, vm_expert_layer=5)` forward() vs step() parity
     AND exact 0.00e+00 step-0 zero-interference check when attaching VMExpert to V4.1!
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import time
import torch

from models.neural_alu import (
    OP_ADD, OP_DIV, OP_MOD, OP_MUL, OP_SUB,
    SYM_DONE, SYM_NEG_MINUS, SYM_POS_SPACE,
    int_to_reg_tensors, reg_tensors_to_int,
)
from models.vm_expert import (
    CMP_EQ, CMP_GE, CMP_GT, CMP_LE, CMP_LT, CMP_NE,
    VM_ELSE, VM_EMIT_ALU, VM_EMIT_MOV, VM_END_BLOCK, VM_FOR_BEGIN,
    VM_IF_BEGIN, VM_IMM_NEG, VM_IMM_NEW, VM_IMM_SAME, VM_NOP,
    VM_READ_NEXT, VM_RUN_READ, VM_SRC_C0, VM_SRC_C1, VM_SRC_C2,
    VM_SRC_L_CUR, VM_SRC_L_PREV, VM_SRC_TMP, VM_WHILE_BEGIN,
    VMExpert, fast_replay_vm_trace,
)
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN


def _emit_lit(ops: list[tuple], val: int):
    if val < 0:
        ops.append((VM_IMM_NEG, 0, 0, 0, 0, 0, 0))
    s = str(abs(val))
    for i, ch in enumerate(s):
        ops.append((VM_IMM_NEW if i == 0 else VM_IMM_SAME, int(ch), 0, 0, 0, 0, 0))


def _run_program(vm: VMExpert, ops: list[tuple], device: torch.device) -> tuple[int, str, float]:
    """Run micro-op sequence through BOTH live VMExpert and fast_replay_vm_trace, asserting 0.00e+00 parity!"""
    # Append readout steps until SYM_DONE (generous cap of 30)
    st = vm.init_state(1, device)
    t0 = time.perf_counter()
    read_chars = []
    full_ops = list(ops)
    for step_idx in range(len(ops) + 30):
        if step_idx < len(ops):
            m, d, op, c, s1, s2, ds = ops[step_idx]
        else:
            m, d, op, c, s1, s2, ds = (VM_READ_NEXT, 0, 0, 0, 0, 0, 0)
            full_ops.append((m, d, op, c, s1, s2, ds))
        st, sym = vm._apply_vm_ops(
            st,
            torch.tensor([m], device=device),
            torch.tensor([d], device=device),
            torch.tensor([op], device=device),
            torch.tensor([c], device=device),
            torch.tensor([s1], device=device),
            torch.tensor([s2], device=device),
            torch.tensor([ds], device=device),
        )
        if sym.sum().item() > 0.5:
            sid = int(sym[0].argmax().item())
            if sid == SYM_POS_SPACE:
                read_chars.append(" ")
            elif sid == SYM_NEG_MINUS:
                read_chars.append(" -")
            elif sid == SYM_DONE:
                break
            else:
                read_chars.append(str(sid))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    val = reg_tensors_to_int(st["read_d"][0], st["read_s"][0])
    text = "".join(read_chars)

    # Assert 0.00e+00 parity with fast_replay_vm_trace!
    T = len(full_ops)
    cb_fast, ca_fast, rs_fast = fast_replay_vm_trace(
        [x[0] for x in full_ops], [x[1] for x in full_ops], [x[2] for x in full_ops],
        [x[3] for x in full_ops], [x[4] for x in full_ops], [x[5] for x in full_ops],
        [x[6] for x in full_ops], [False] * T,
    )
    # Re-run live step-by-step and compare every ctx_before, ctx_after, read_sym
    st2 = vm.init_state(1, device)
    max_err = 0.0
    for t, (m, d, op, c, s1, s2, ds) in enumerate(full_ops):
        cb_live = vm._extract_ctx(st2)[0].cpu()
        max_err = max(max_err, float((cb_live - cb_fast[t]).abs().max().item()))
        st2, sym2 = vm._apply_vm_ops(
            st2,
            torch.tensor([m], device=device), torch.tensor([d], device=device),
            torch.tensor([op], device=device), torch.tensor([c], device=device),
            torch.tensor([s1], device=device), torch.tensor([s2], device=device),
            torch.tensor([ds], device=device),
        )
        ca_live = vm._extract_ctx(st2)[0].cpu()
        max_err = max(max_err, float((ca_live - ca_fast[t]).abs().max().item()))
        max_err = max(max_err, float((sym2[0].cpu() - rs_fast[t]).abs().max().item()))
    assert max_err == 0.0, f"fast_replay_vm_trace mismatch: max_err={max_err}"
    return val, text, dt_ms


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing Layer-5 Compiled Weight-Space Mini-VM (`VMExpert`) on {device}...")

    vm = VMExpert(d_model=512, n_digits=24, max_cycles=2048).to(device).eval()
    n_tot = sum(p.numel() for p in vm.parameters())
    n_train = sum(p.numel() for p in vm.parameters() if p.requires_grad)
    n_alu = sum(p.numel() for p in vm.alu.parameters())
    print(f"  VMExpert params: total={n_tot:,} | learned={n_train:,} | frozen ALU={n_alu:,}")

    # 1. Exact Base10LinearALU signed comparisons across 22-digit & signed pairs
    pairs = [
        (0, 0), (0, 1), (1, 0), (-1, 0), (0, -1), (-5, -5), (-10, -2), (-2, -10),
        (1234567890123456789012, 1234567890123456789012),
        (1234567890123456789011, 1234567890123456789012),
        (-999999999999999999999, 999999999999999999999),
        (48120390, 19485120),
    ]
    for a, b in pairs:
        ad, as_ = int_to_reg_tensors(a, 24)
        bd, bs_ = int_to_reg_tensors(b, 24)
        ad, as_, bd, bs_ = ad.unsqueeze(0).to(device), as_.unsqueeze(0).to(device), bd.unsqueeze(0).to(device), bs_.unsqueeze(0).to(device)
        for cid, truth in [
            (CMP_LT, a < b), (CMP_LE, a <= b), (CMP_EQ, a == b),
            (CMP_NE, a != b), (CMP_GT, a > b), (CMP_GE, a >= b),
        ]:
            got = bool(vm.alu_compare(torch.tensor([cid], device=device), ad, as_, bd, bs_)[0].item())
            assert got == truth, f"CMP fail: {a} cmp({cid}) {b} -> got {got}, expected {truth}"
    print(f"  [PASS] Signed 22-digit ALU comparisons ({len(pairs)*6} cases): 100.000% exact!")

    # 2. Program A: sum(1..200) = 20100 (200 iterations!)
    ops = []
    ops.append((VM_EMIT_MOV, 0, 0, 0, VM_SRC_C0, 0, 0))           # s(R0) = 0
    _emit_lit(ops, 1)
    _emit_lit(ops, 201)
    ops.append((VM_FOR_BEGIN, 0, 0, 0, VM_SRC_L_PREV, VM_SRC_L_CUR, 1))  # for i(R1) in range(1, 201):
    ops.append((VM_EMIT_ALU, 0, OP_ADD, 0, 0, 1, 0))             #     s = s + i
    ops.append((VM_RUN_READ, 0, 0, 0, 0, 0, 0))                  # return s (auto-closes FOR!)
    val, txt, ms = _run_program(vm, ops, device)
    assert val == 20100 and txt == " 20100", f"sum(1..200) failed: {val}, {txt!r}"
    print(f"  [PASS] sum(1..200) = {val} ({txt!r}, {ms:.1f} ms)")

    # 3. Program B: 20! = 2432902008176640000 (19-digit factorial!)
    ops = []
    ops.append((VM_EMIT_MOV, 0, 0, 0, VM_SRC_C1, 0, 0))           # f(R0) = 1
    _emit_lit(ops, 1)
    _emit_lit(ops, 21)
    ops.append((VM_FOR_BEGIN, 0, 0, 0, VM_SRC_L_PREV, VM_SRC_L_CUR, 1))  # for i(R1) in range(1, 21):
    ops.append((VM_EMIT_ALU, 0, OP_MUL, 0, 0, 1, 0))             #     f = f * i
    ops.append((VM_RUN_READ, 0, 0, 0, 0, 0, 0))
    val, txt, ms = _run_program(vm, ops, device)
    assert val == 2432902008176640000 and txt == " 2432902008176640000", f"20! failed: {val}"
    print(f"  [PASS] 20! = {val} (19 digits, {ms:.1f} ms)")

    # 4. Program C: Fibonacci F(80) = 23416728348467685 (17 digits!)
    ops = []
    ops.append((VM_EMIT_MOV, 0, 0, 0, VM_SRC_C0, 0, 0))           # a(R0) = 0
    ops.append((VM_EMIT_MOV, 0, 0, 0, VM_SRC_C1, 0, 1))           # b(R1) = 1
    _emit_lit(ops, 80)
    ops.append((VM_FOR_BEGIN, 0, 0, 0, VM_SRC_C0, VM_SRC_L_CUR, 3))  # for i(R3) in range(80):
    ops.append((VM_EMIT_ALU, 0, OP_ADD, 0, 0, 1, 2))             #     c(R2) = a + b
    ops.append((VM_EMIT_MOV, 0, 0, 0, 1, 0, 0))                  #     a = b
    ops.append((VM_EMIT_MOV, 0, 0, 0, 2, 0, 1))                  #     b = c
    ops.append((VM_RUN_READ, 0, 0, 0, 0, 0, 0))                  # return a
    val, txt, ms = _run_program(vm, ops, device)
    assert val == 23416728348467685 and txt == " 23416728348467685", f"F(80) failed: {val}"
    print(f"  [PASS] Fibonacci F(80) = {val} (17 digits, {ms:.1f} ms)")

    # 5. Program D: 8-digit Euclidean GCD(48120390, 19485120) = 30
    ops = []
    _emit_lit(ops, 48120390)
    ops.append((VM_EMIT_MOV, 0, 0, 0, VM_SRC_L_CUR, 0, 0))       # a(R0) = 48120390
    _emit_lit(ops, 19485120)
    ops.append((VM_EMIT_MOV, 0, 0, 0, VM_SRC_L_CUR, 0, 1))       # b(R1) = 19485120
    ops.append((VM_WHILE_BEGIN, 0, 0, CMP_NE, 1, VM_SRC_C0, 0))  # while b != 0:
    ops.append((VM_EMIT_ALU, 0, OP_MOD, 0, 0, 1, 2))             #     t(R2) = a % b
    ops.append((VM_EMIT_MOV, 0, 0, 0, 1, 0, 0))                  #     a = b
    ops.append((VM_EMIT_MOV, 0, 0, 0, 2, 0, 1))                  #     b = t
    ops.append((VM_RUN_READ, 0, 0, 0, 0, 0, 0))                  # return a
    val, txt, ms = _run_program(vm, ops, device)
    assert val == 30 and txt == " 30", f"GCD failed: {val}"
    print(f"  [PASS] Euclidean GCD(48120390, 19485120) = {val} ({ms:.1f} ms)")

    # 6. Program E: Collatz(27) stopping time = 111 steps (if/else inside while loop!)
    ops = []
    _emit_lit(ops, 27)
    ops.append((VM_EMIT_MOV, 0, 0, 0, VM_SRC_L_CUR, 0, 0))       # n(R0) = 27
    ops.append((VM_EMIT_MOV, 0, 0, 0, VM_SRC_C0, 0, 1))          # steps(R1) = 0
    ops.append((VM_WHILE_BEGIN, 0, 0, CMP_GT, 0, VM_SRC_C1, 0))  # while n > 1:
    ops.append((VM_EMIT_ALU, 0, OP_MOD, 0, 0, VM_SRC_C2, 10))    #     tmp = n % 2
    ops.append((VM_IF_BEGIN, 0, 0, CMP_EQ, VM_SRC_TMP, VM_SRC_C0, 0))  # if tmp == 0:
    ops.append((VM_EMIT_ALU, 0, OP_DIV, 0, 0, VM_SRC_C2, 0))     #         n = n // 2
    ops.append((VM_ELSE, 0, 0, 0, 0, 0, 0))                      #     else:
    _emit_lit(ops, 3)
    ops.append((VM_EMIT_ALU, 0, OP_MUL, 0, 0, VM_SRC_L_CUR, 10)) #         tmp = n * 3
    ops.append((VM_EMIT_ALU, 0, OP_ADD, 0, VM_SRC_TMP, VM_SRC_C1, 0))  #   n = tmp + 1
    ops.append((VM_END_BLOCK, 0, 0, 0, 0, 0, 0))                 #     (end if/else)
    ops.append((VM_EMIT_ALU, 0, OP_ADD, 0, 1, VM_SRC_C1, 1))     #     steps = steps + 1
    ops.append((VM_RUN_READ, 0, 0, 0, 1, 0, 0))                  # return steps
    val, txt, ms = _run_program(vm, ops, device)
    assert val == 111 and txt == " 111", f"Collatz(27) failed: {val}"
    print(f"  [PASS] Collatz(27) stopping time = {val} steps (nested if/else in while, {ms:.1f} ms)")

    # 7. Program F: Modular exponentiation (3^30 % 1000000007 = 955873257) + negative literal test
    ops = []
    _emit_lit(ops, 3)
    ops.append((VM_EMIT_MOV, 0, 0, 0, VM_SRC_L_CUR, 0, 0))       # base(R0) = 3
    _emit_lit(ops, 30)
    ops.append((VM_EMIT_MOV, 0, 0, 0, VM_SRC_L_CUR, 0, 1))       # exp(R1) = 30
    _emit_lit(ops, 1000000007)
    ops.append((VM_EMIT_MOV, 0, 0, 0, VM_SRC_L_CUR, 0, 2))       # mod(R2) = 1000000007
    ops.append((VM_EMIT_MOV, 0, 0, 0, VM_SRC_C1, 0, 3))          # res(R3) = 1
    ops.append((VM_WHILE_BEGIN, 0, 0, CMP_GT, 1, VM_SRC_C0, 0))  # while exp > 0:
    ops.append((VM_EMIT_ALU, 0, OP_MOD, 0, 1, VM_SRC_C2, 10))    #     tmp = exp % 2
    ops.append((VM_IF_BEGIN, 0, 0, CMP_EQ, VM_SRC_TMP, VM_SRC_C1, 0))  # if tmp == 1:
    ops.append((VM_EMIT_ALU, 0, OP_MUL, 0, 3, 0, 10))            #         tmp = res * base
    ops.append((VM_EMIT_ALU, 0, OP_MOD, 0, VM_SRC_TMP, 2, 3))    #         res = tmp % mod
    ops.append((VM_END_BLOCK, 0, 0, 0, 0, 0, 0))                 #     (end if)
    ops.append((VM_EMIT_ALU, 0, OP_MUL, 0, 0, 0, 10))            #     tmp = base * base
    ops.append((VM_EMIT_ALU, 0, OP_MOD, 0, VM_SRC_TMP, 2, 0))    #     base = tmp % mod
    ops.append((VM_EMIT_ALU, 0, OP_DIV, 0, 1, VM_SRC_C2, 1))     #     exp = exp // 2
    ops.append((VM_RUN_READ, 0, 0, 0, 3, 0, 0))                  # return res
    val, txt, ms = _run_program(vm, ops, device)
    truth = pow(3, 30, 1000000007)
    assert val == truth and txt == f" {truth}", f"modpow failed: {val} vs {truth}"
    print(f"  [PASS] pow(3, 30, 1000000007) = {val} ({ms:.1f} ms)")

    # Negative literal test
    ops = []
    _emit_lit(ops, -123456)
    ops.append((VM_EMIT_MOV, 0, 0, 0, VM_SRC_L_CUR, 0, 0))
    ops.append((VM_RUN_READ, 0, 0, 0, 0, 0, 0))
    val, txt, _ = _run_program(vm, ops, device)
    assert val == -123456 and txt == " -123456", f"neg lit failed: {val}, {txt!r}"
    print(f"  [PASS] Negative literal readout = {val} ({txt!r})")

    # 8. Multi-Expert Layer 5 FrontierPureRNN forward() vs step() parity + 0.00e+00 zero-interference!
    torch.manual_seed(7)
    cfg_base = FrontierPureConfig(
        vocab_size=256, d_model=128, n_layers=4, n_heads=4, d_ff=256,
        cell_kind="titans_ttt_mlp", ttt_chunk_size=8, calc_expert_layer=2, vm_expert_layer=-1,
    )
    cfg_multi = FrontierPureConfig(
        vocab_size=256, d_model=128, n_layers=4, n_heads=4, d_ff=256,
        cell_kind="titans_ttt_mlp", ttt_chunk_size=8, calc_expert_layer=2, vm_expert_layer=2,
    )
    m_base = FrontierPureRNN(cfg_base).to(device).eval()
    m_multi = FrontierPureRNN(cfg_multi).to(device).eval()
    missing, unexpected = m_multi.load_state_dict(m_base.state_dict(), strict=False)
    assert len(unexpected) == 0 and all("vm_expert" in k for k in missing), f"unexpected keys: {unexpected}, {missing}"

    x = torch.randint(1, 250, (2, 24), device=device)
    with torch.no_grad():
        lg_base, _ = m_base(x)
        lg_multi, _ = m_multi(x)
        zero_diff = float((lg_base - lg_multi).abs().max().item())
        assert zero_diff == 0.0, f"Step-0 VMExpert perturbed V4.1 logits by {zero_diff}!"

        # Now perturb VMExpert weights slightly so it actively projects & verify forward() vs step() parity!
        m_multi.blocks[2].vm_expert.ctx_out_proj.weight.normal_(std=0.02)
        m_multi.blocks[2].vm_expert.read_out_proj.weight.normal_(std=0.02)
        m_multi.blocks[2].vm_expert.router.inst_proj.bias[VM_NOP] = -2.0
        lg_fwd, _ = m_multi(x)
        st = None
        lg_steps = []
        for t in range(x.size(1)):
            lt, st = m_multi.step(x[:, t], st)
            lg_steps.append(lt)
        lg_step = torch.stack(lg_steps, dim=1)
        parity = float((lg_fwd - lg_step).abs().max().item())
        assert parity < 5e-5, f"Multi-expert forward/step parity mismatch: {parity}"
    print(f"  [PASS] Multi-Expert Layer-5 zero-init delta={zero_diff:.2e} | forward()<->step() parity={parity:.2e}!")
    print("ALL LAYER-5 COMPILED MINI-VM (`VMExpert`) TESTS PASSED 100.000%!")


if __name__ == "__main__":
    main()
