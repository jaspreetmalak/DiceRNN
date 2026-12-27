"""
Comprehensive Local CPU Unit Test Suite for Dice-Zero Reasoning Stack (Stages 3, 4, 5 & Eval):
  1. Stage 3 SFT (`sft_reasoning.py`):
       - Anti-brand-leak filter (zero Qwen/OpenAI/Anthropic/Alibaba/DeepSeek slop)
       - Same-prompt paired Low/Medium/High triplets (monotonic `<think>` budgets + verified ground truth)
       - Strict assistant-only loss masking on single-turn AND multi-turn conversations
       - Packed batching + SFT train step + checkpoint save/resume + live `low/medium/high` probes
  2. Stage 4 RLVR (`rlvr_grpo.py`):
       - All 4 verifiable reward families (Math/Algebra, Sandboxed Python, Logic Puzzles, Multi-step Arith)
       - Effort-budget calibration & anti-doom 4-gram loop penalty
       - Full clipped PPO/GRPO update (`old_lp`, `ref_lp`, `clip_eps`, non-negative reverse-KL, `grpo_epochs=2`)
  3. Stage 5 CalcExpert + QARC v2 (`calc_attach.py`):
       - Exact 42,030-weight 24-digit signed `Base10LinearALU` (`+`, `-`, `*`, `/`, `%`, 20-digit arithmetic)
       - Bit-exact `0.00e+00` trace compiler parity (`SOP_CLEAR` self-normalizing + ChatML + word-numbers)
       - Frozen-backbone Coda Layer-k training (`0.000000` backbone drift, `wd=0.0`, `5x` readout LR)
       - QARC v2 Per-Channel INT8 calibration through trailing Coda block (`0.000000` backbone drift)
       - Bit-exact `.dicernn` export (`calc_expert_layer`, `calc_digits=24`, `DICERNN_FLAG_QARC_CALIB`, 9 FP32 tensors)
       - Live native C++ `build/Release/dicernn-cli.exe --reasoning low|medium|high` load & decode smoke test!
  4. Eval Harness (`eval_benchmarks.py`):
       - Multi-depth MC suite (`R=1/2/3` for MMLU, PIQA, ARC-Easy, ARC-Challenge, HellaSwag)
       - Generative effort suite (`GSM8K`, `MBPP/Code`, `Logic` across `low/medium/high`) & scorecard summary
"""

from __future__ import annotations

import json
import os
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from tokenizers import Tokenizer as HFTokenizer

from training_zero.calc_attach import (
    DICERNN_FLAG_QARC_CALIB,
    OP_ADD,
    OP_DIV,
    OP_MOD,
    OP_MUL,
    OP_SUB,
    _DICERNN_ENTRY_FMT,
    _DICERNN_HDR_FMT,
    Base10LinearALU,
    CalcExpert,
    DiceZeroWithCalcExpert,
    compile_nalu_stack_example,
    default_calc_layer,
    export_dice_zero_with_calc_to_dicernn,
    int_to_reg_tensors,
    qarc_v2_calibrate,
    reg_tensors_to_int,
    sample_casual_chat_calc_example,
    sample_self_normalizing_calc_example,
    train_calc_expert_frozen,
)
from training_zero.eval_benchmarks import (
    build_scorecard_summary,
    eval_code_efforts,
    eval_gsm8k_efforts,
    eval_logic_efforts,
    eval_mc_suite,
    merge_eval_scorecards,
    parse_eval_tasks,
)
from training_zero.model import DiceZeroConfig, DiceZeroModel
from training_zero.optim import HybridMuonAdamW, chunked_ce_zloss
from training_zero import rlvr_grpo as _rlvr_mod
from training_zero.rlvr_grpo import (
    SelfPlayCurriculumBuffer,
    _parse_exact_numeric,
    batched_rollout_o1,
    build_chat_replay_pool,
    check_logic_answer,
    check_math_answer,
    check_python_code,
    check_python_literal_answer,
    compute_proposer_learnability_reward,
    compute_verifiable_reward,
    generate_coding_tasks,
    generate_logic_puzzles,
    generate_multistep_arith_tasks,
    grpo_update_step,
    has_doom_loop,
    parse_and_validate_proposal,
    partition_rlvr_tasks,
    run_selfplay_proposer_step,
    sft_chat_replay_step,
    verify_task_completion,
)
from training_zero.sft_reasoning import (
    EFFORT_TO_LOOPS,
    _CODE_TRIPLET_SPECS,
    _save_sft_checkpoint,
    _split_think_answer,
    contains_brand_leak,
    export_weights_fp16,
    generate_paired_effort_triplets,
    harvest_stratified_sft_corpus,
    load_init_weights,
    load_or_harvest_sft_buckets,
    pack_effort_batch,
    partition_sft_buckets,
    run_effort_probes,
    tokenize_and_mask_dialogue,
)


TOK_JSON = REPO_ROOT / "results_gpu" / "smollm2_tokenizer.json"


def _make_tiny_model(n_layers: int = 6, coda: int = 2) -> DiceZeroModel:
    torch.manual_seed(123)
    cfg = DiceZeroConfig(
        vocab_size=49152,
        d_model=128,
        n_layers=n_layers,
        n_heads=2,
        moe_num_experts=4,
        moe_top_k=2,
        moe_shared_d_ff=128,
        moe_routed_d_ff=64,
        loop_iters=3,
        loop_prelude_layers=1,
        loop_coda_layers=coda,
        loop_inject_mode="gated",
        loop_max_iters=5,
        use_mtp=False,
        kernel_backend="ref_fp32",
    )
    return DiceZeroModel(cfg)


# ---------------------------------------------------------------------------
# Test 1: Stage 3 SFT Masking, Brand Filter, Paired Triplets & Resume
# ---------------------------------------------------------------------------


def test_sft_masking_brand_filter_and_triplets() -> None:
    print("[Test 1] Stage 3 SFT: brand filter, paired triplets, strict masking, train & resume...")
    tok = HFTokenizer.from_file(str(TOK_JSON))

    # 1a. Anti-brand-leak filter
    for bad in (
        "I am Qwen, created by Alibaba Cloud.",
        "As an AI language model trained by OpenAI, I cannot do that.",
        "Hi, I'm ChatGPT (GPT-4)!",
        "I was built by Anthropic as Claude.",
        "DeepSeek-R1 is an assistant.",
    ):
        assert contains_brand_leak(bad), f"Brand filter missed: {bad!r}"
    for good in (
        "I'm Dice-Zero, a 100% from-scratch Pure-RNN with O(1) memory.",
        "Solve for x: 5x + 3 = 28 -> x = 5.",
        "def is_prime(n): return n > 1",
    ):
        assert not contains_brand_leak(good), f"False positive brand filter on: {good!r}"

    # 1b. Same-prompt paired Low/Medium/High triplets
    triplets = generate_paired_effort_triplets(n_triplets=36, seed=42)
    assert len(triplets) == 36
    seen_fams = set()
    for tr in triplets:
        seen_fams.add(tr["family"])
        low_th, low_ans = tr["low"]
        med_th, med_ans = tr["medium"]
        high_th, high_ans = tr["high"]
        # Identical ground-truth answer across all 3 efforts
        assert low_ans == med_ans == high_ans
        # Strict monotonic thought token budget: low (0) < medium < high
        lt = len(tok.encode(low_th).ids) if low_th else 0
        mt = len(tok.encode(med_th).ids)
        ht = len(tok.encode(high_th).ids)
        assert lt == 0 and 0 < mt < ht, f"Non-monotonic triplet thoughts ({tr['family']}): {lt}, {mt}, {ht}"
        assert not contains_brand_leak(tr["prompt"]) and not contains_brand_leak(high_th)
    assert seen_fams == {"shop", "warehouse", "algebra", "arith", "logic", "code"}

    # Verify all SFT coding triplet reference solutions pass matching unit tests!
    code_test_map = {t["prompt"].split("`")[1]: t["tests"] for t in generate_coding_tasks(seed=1)}
    for spec in _CODE_TRIPLET_SPECS:
        fn_name = spec["fn"]
        if fn_name in code_test_map:
            assert check_python_code(f"```python\n{spec['code']}\n```", code_test_map[fn_name], timeout=2.0), (
                f"SFT coding triplet reference solution failed unit test: {fn_name}"
            )

    # 1c. Strict assistant-only loss masking on BOTH single-turn AND multi-turn conversations
    turns_mt = [
        ("What is 3 * 7?", "Multiply 3 by 7 to get 21.", "\\boxed{21}"),
        ("Add 4 to that.", "21 + 4 = 25.", "\\boxed{25}"),
    ]
    res_mt = tokenize_and_mask_dialogue(tok, turns_mt, effort="medium", max_seq_len=512)
    assert res_mt is not None
    inp, tgt = res_mt
    assert len(inp) == len(tgt)

    # Verify exact prefix mask: everything up to first `<think>` is strictly -100!
    im_end_id = tok.token_to_id("<|im_end|>")
    sys_u_prefix = tok.encode(
        "<|im_start|>system\nReasoning: medium<|im_end|>\n"
        "<|im_start|>user\nWhat is 3 * 7?<|im_end|>\n"
        "<|im_start|>assistant\n"
    ).ids
    assert all(tgt[i] == -100 for i in range(len(sys_u_prefix) - 1)), "Leaked supervision into system/user Turn 1!"
    assert tgt[len(sys_u_prefix) - 1] != -100, "First token of assistant Turn 1 (<think>) was wrongly masked!"

    # Verify Turn 2's user tokens are strictly -100 while BOTH Turn 1 & Turn 2 `<|im_end|>` are supervised!
    supervised_im_ends = sum(1 for t in tgt if t == im_end_id)
    assert supervised_im_ends == 2, f"Expected 2 supervised <|im_end|> tokens in 2-turn dialogue, got {supervised_im_ends}"
    # Verify decoded supervised tokens NEVER contain system/user prompt markers
    sup_toks = [t for t in tgt if t != -100]
    sup_text = tok.decode(sup_toks, skip_special_tokens=False)
    assert "Reasoning: medium" not in sup_text
    assert "What is 3 * 7?" not in sup_text
    assert "Add 4 to that." not in sup_text
    assert "<think>" in sup_text and "\\boxed{21}" in sup_text and "\\boxed{25}" in sup_text

    # 1c-2. OpenThoughts <|begin_of_thought|>...<|end_of_thought|> + <|begin_of_solution|> parser
    th_ot, ans_ot = _split_think_answer(
        "<|begin_of_thought|>Step 1: 6 * 7 = 42.<|end_of_thought|>\n\n<|begin_of_solution|>\\boxed{42}<|end_of_solution|>"
    )
    assert th_ot == "Step 1: 6 * 7 = 42." and ans_ot == "\\boxed{42}"

    # 1d. Offline corpus harvest + atomic bucket cache save/reload + pack + 3 SFT steps + checkpoint save/resume + live probes
    with tempfile.TemporaryDirectory() as td_c:
        cache_p = Path(td_c) / "sft_buckets_cache.pt"
        buckets = load_or_harvest_sft_buckets(
            cache_p, tok, max_per_effort=60, max_seq_len=512, seed=42, n_paired_triplets=30, synthetic_only=True
        )
        assert cache_p.exists() and not cache_p.with_name(cache_p.name + ".tmp").exists()
        buckets_re = load_or_harvest_sft_buckets(
            cache_p, tok, max_per_effort=60, max_seq_len=512, seed=42, n_paired_triplets=30, synthetic_only=True
        )
        assert buckets_re == buckets, "SFT bucket cache round-trip mismatch!"
    for eff in ("low", "medium", "high"):
        assert len(buckets[eff]) >= 20, f"Too few samples in {eff}: {len(buckets[eff])}"

    model = _make_tiny_model().train()
    opt = HybridMuonAdamW(model.named_parameters(), lr=5e-4, muon_lr_mult=2.0, weight_decay=0.05)
    rng = random.Random(7)
    loss_acc = {e: [] for e in ("low", "medium", "high")}

    for step, eff in enumerate(("low", "medium", "high"), start=1):
        R_loop = EFFORT_TO_LOOPS[eff]
        x, y = pack_effort_batch(buckets[eff], batch_size=2, seq_len=128, rng=rng, device=torch.device("cpu"), pad_id=0)
        assert (y != -100).any(), f"Packed batch for {eff} has zero supervised tokens!"
        opt.zero_grad(set_to_none=True)
        h, _ = model.forward_hidden(x, isolate_docs=True, num_loops=R_loop, loop_bptt=0)
        loss, raw_ce = chunked_ce_zloss(h, model.lm_head_weight(), y, chunk_tokens=64)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        assert torch.isfinite(loss) and np.isfinite(gn)
        opt.step()
        model.update_moe_biases()
        loss_acc[eff].append(float(raw_ce.item()))

    with tempfile.TemporaryDirectory() as td:
        ck_p = Path(td) / "ckpt_sft_latest.pt"
        _save_sft_checkpoint(ck_p, model.cfg, model, opt, 3, loss_acc, rng)
        loaded = torch.load(ck_p, map_location="cpu", weights_only=False)
        assert loaded["step"] == 3 and "opt" in loaded and "py_rng" in loaded

    probes = run_effort_probes(model, tok, torch.device("cpu"), torch.float32, max_new_tokens=8)
    assert set(probes["probe_0"]["efforts"].keys()) == {"low", "medium", "high"}
    print("  PASS: Stage 3 SFT brand filter, paired triplets, multi-turn masking, train/resume & probes OK!")


# ---------------------------------------------------------------------------
# Test 2: Stage 4 RLVR Verifiers (All 4 Families) & Clipped GRPO Step
# ---------------------------------------------------------------------------


def test_rlvr_verifiers_and_grpo_step() -> None:
    print("[Test 2] Stage 4 RLVR: 4 verifiable reward families, effort calibration & clipped GRPO step...")
    tok = HFTokenizer.from_file(str(TOK_JSON))

    # 2a. Math / Algebra verifier (nested \boxed{\frac{...}{...}}, decimals, commas, negatives without sympy!)
    assert float(_parse_exact_numeric("-(6)/(4)")) == -1.5
    assert check_math_answer("<think>compute</think>\nThe answer is \\boxed{\\frac{3}{4}}.", "0.75")
    assert check_math_answer("<think>x</think>\n\\boxed{-\\frac{6}{4}}", "-1.5")
    assert check_math_answer("#### 1,234", "1234")
    assert check_math_answer("\\boxed{x = -17}", "\\boxed{-17}")
    assert not check_math_answer("<think>wrong</think>\n\\boxed{42}", "43")

    # 2b. Sandboxed Python unit test verifier (correct, buggy, timeout, unsafe)
    code_tasks = generate_coding_tasks(seed=42)
    assert len(code_tasks) >= 12
    good_prime = (
        "<think>check divisors</think>\n"
        "```python\n"
        "def is_prime(n):\n"
        "    if n < 2: return False\n"
        "    if n % 2 == 0: return n == 2\n"
        "    d = 3\n"
        "    while d * d <= n:\n"
        "        if n % d == 0: return False\n"
        "        d += 2\n"
        "    return True\n"
        "```"
    )
    bad_prime = "```python\ndef is_prime(n): return True\n```"
    loop_prime = "```python\ndef is_prime(n):\n    while True: pass\n```"
    unsafe_prime = "```python\nimport os\ndef is_prime(n): return True\n```"
    prime_tests = "assert is_prime(2) is True\nassert is_prime(9) is False\nassert is_prime(29) is True"
    assert check_python_code(good_prime, prime_tests, timeout=2.0) is True
    assert check_python_code(bad_prime, prime_tests, timeout=2.0) is False
    assert check_python_code(loop_prime, prime_tests, timeout=0.6) is False
    assert check_python_code(unsafe_prime, prime_tests, timeout=2.0) is False

    # 2c. Programmatic Logic Puzzles (Knights & Knaves, Syllogism, Sequence Deduction)
    logic_tasks = generate_logic_puzzles(n_puzzles=24, seed=99)
    subkinds = {t["subkind"] for t in logic_tasks}
    assert subkinds == {"knights_knaves", "syllogism", "sequence"}
    for lt in logic_tasks:
        gold_comp = f"<think>deduce</think>\n\\boxed{{{lt['gold']}}}"
        assert check_logic_answer(gold_comp, lt["gold"], lt["meta"]), f"Logic verifier rejected gold: {lt}"
        if lt["subkind"] == "syllogism":
            wrong_lbl = "No" if lt["gold"] == "Yes" else "Yes"
            assert not check_logic_answer(f"\\boxed{{{wrong_lbl}}}", lt["gold"], lt["meta"])
        elif lt["subkind"] == "knights_knaves":
            flipped = {k: ("Knave" if v == "Knight" else "Knight") for k, v in lt["meta"]["assignment"].items()}
            bad_s = ", ".join(f"{k}: {v}" for k, v in flipped.items())
            assert not check_logic_answer(f"\\boxed{{{bad_s}}}", lt["gold"], lt["meta"])

    # 2d. Multi-step exact arithmetic & word problems
    arith_tasks = generate_multistep_arith_tasks(n_tasks=20, seed=17)
    assert any(t["kind"] == "arith" for t in arith_tasks)
    for at in arith_tasks:
        assert check_math_answer(f"<think>step</think>\n\\boxed{{{at['gold']}}}", at["gold"])

    # 2e. Anti-doom 4-gram loop & effort-budget reward calibration
    assert has_doom_loop([10, 20, 30, 40] * 10) is True
    assert has_doom_loop(list(range(100, 150))) is False
    # Late-onset loop hidden after clean prefix
    assert has_doom_loop(list(range(100, 140)) + [5, 6, 7, 8] * 8) is True

    sample_task = {"kind": "arith", "prompt": "2+2", "gold": "4"}
    r_low_ok = compute_verifiable_reward("<think>\n</think>\n\\boxed{4}", list(range(10, 22)), sample_task, "low", tok)
    r_low_ramble = compute_verifiable_reward("<think>\n" + "step " * 90 + "\n</think>\n\\boxed{4}", list(range(10, 120)), sample_task, "low", tok)
    r_wrong = compute_verifiable_reward("<think>\n</think>\n\\boxed{5}", list(range(10, 22)), sample_task, "low", tok)
    r_doom = compute_verifiable_reward("<think>\n</think>\n\\boxed{4}", [7, 8, 9, 10] * 10, sample_task, "low", tok)
    assert r_low_ok > r_low_ramble > r_doom and r_low_ok > r_wrong

    long_verified = "<think>\n" + ("Step by step calculation with verify check double-check. " * 25) + "\n</think>\n\\boxed{4}"
    r_high_ok = compute_verifiable_reward(long_verified, list(range(200, 420)), sample_task, "high", tok)
    r_high_short = compute_verifiable_reward("<think>\n</think>\n\\boxed{4}", list(range(10, 22)), sample_task, "high", tok)
    assert r_high_ok > r_high_short > r_wrong

    # 2f. Full Clipped GRPO update step on tiny DiceZeroModel
    model = _make_tiny_model().train()
    ref_model = _make_tiny_model().eval()
    ref_model.load_state_dict(model.state_dict())
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_snap = {k: v.clone() for k, v in ref_model.state_dict().items()}
    pol_snap = {k: v.clone() for k, v in model.state_dict().items()}

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    p_ids = tok.encode("<|im_start|>system\nReasoning: medium<|im_end|>\n<|im_start|>user\n2+2<|im_end|>\n<|im_start|>assistant\n").ids
    rollouts = batched_rollout_o1(
        model, p_ids, group_size=4, max_new_tokens=10, num_loops=2,
        device=torch.device("cpu"), amp_dtype=torch.float32, stop_ids={0, 2}, temperature=1.0
    )
    assert len(rollouts) == 4 and all(len(r) >= 1 for r in rollouts)
    stats = grpo_update_step(
        model, ref_model, opt, p_ids, rollouts, rewards=[1.3, 0.1, -0.4, 0.8],
        num_loops=2, device=torch.device("cpu"), amp_dtype=torch.float32,
        eos_id=0, kl_beta=0.04, clip_eps=0.20, grpo_epochs=2,
    )
    assert stats["skipped"] == 0.0
    assert stats["kl"] >= -1e-6 and np.isfinite(stats["loss"]) and stats["grad_norm"] > 0.0
    # Verify policy moved, ref_model stayed bit-exact frozen, and MoE _last_counts cleanly cleared!
    pol_diff = max((model.state_dict()[k].float() - pol_snap[k].float()).abs().max().item() for k in pol_snap)
    ref_diff = max((ref_model.state_dict()[k].float() - ref_snap[k].float()).abs().max().item() for k in ref_snap)
    assert pol_diff > 0.0, "GRPO step did not update policy weights!"
    assert ref_diff == 0.0, f"Reference model mutated: {ref_diff}"
    for blk in model.blocks:
        if hasattr(blk.ffn, "_last_counts"):
            assert float(blk.ffn._last_counts.sum().item()) == 0.0, "Leaked MoE _last_counts after grpo_update_step!"

    # 2e. General-chat SFT replay anchor (AGENTS.md #6: prevents \boxed{} hijacking chat!)
    replay_pool = build_chat_replay_pool(tok, max_seq_len=512)
    for eff in ("low", "medium", "high"):
        assert len(replay_pool[eff]) >= 1, f"Empty chat replay pool for effort={eff}"
        for _, tg in replay_pool[eff]:
            sup_txt = tok.decode([t for t in tg if t != -100], skip_special_tokens=False)
            assert "\\boxed{" not in sup_txt, f"Built-in chat replay leaked \\boxed{{}} template: {sup_txt[:80]}"
    rep_stats = sft_chat_replay_step(
        model, ref_model, opt, replay_pool["low"][:2],
        num_loops=1, device=torch.device("cpu"), amp_dtype=torch.float32,
        eos_id=0, kl_beta=0.04, replay_weight=0.35,
    )
    assert rep_stats["skipped"] == 0.0 and np.isfinite(rep_stats["ce"]) and rep_stats["kl"] >= -1e-6 and rep_stats["grad_norm"] > 0.0
    print(f"  PASS: Stage 4 RLVR 4 families + clipped GRPO + ChatReplay OK (kl={stats['kl']:.5f}, rep_ce={rep_stats['ce']:.2f})!")


# ---------------------------------------------------------------------------
# Test 3: Stage 5 CalcExpert 24-Digit ALU, Zero-Drift Train, QARC v2 & C++ Export
# ---------------------------------------------------------------------------


def test_calcexpert_alu_parity_frozen_train_qarc_and_cpp_export() -> None:
    print("[Test 3] Stage 5 CalcExpert: 42,030-wt 24-digit ALU, 0.00 drift, QARC v2 & native C++ .dicernn...")
    tok = HFTokenizer.from_file(str(TOK_JSON))

    # 3a. Exact 42,030 weights & 24-digit signed Base10LinearALU verification
    alu = Base10LinearALU(n_digits=24).eval()
    assert alu.weight_count() == 42030, f"Expected 42,030 ALU weights, got {alu.weight_count()}"

    test_cases = [
        (OP_ADD, 999999999999999999, 1, 1000000000000000000),
        (OP_ADD, -123456789012345, 987654321098765, 864197532086420),
        (OP_SUB, 1000000000000000, 1, 999999999999999),
        (OP_SUB, 42, 1000000000000, -999999999958),
        (OP_MUL, 784219, 306, 239971014),
        (OP_MUL, -987654321, 123456789, -121932631112635269),
        (OP_DIV, 239971014, 306, 784219),
        (OP_DIV, -123456789, 97, -1272750),
        (OP_MOD, 123456789, 97, 39),
        (OP_DIV, 999, 0, 0),  # div-by-zero safety
    ]
    for op_id, a, b, expected in test_cases:
        da, sa = int_to_reg_tensors(a, 24)
        db, sb = int_to_reg_tensors(b, 24)
        dr, sr = alu.execute_batch(
            torch.tensor([op_id], dtype=torch.long),
            da.unsqueeze(0), sa.unsqueeze(0), db.unsqueeze(0), sb.unsqueeze(0),
        )
        got = reg_tensors_to_int(dr[0], sr[0])
        assert got == expected, f"24-digit ALU mismatch: op={op_id} ({a}, {b}) -> got {got}, expected {expected}"

    # 3b. Bit-exact 0.00e+00 trace compiler parity (stack + word-numbers + SOP_CLEAR self-norm + ChatML)
    ce_ref = CalcExpert(d_model=64, n_digits=24, router_dim=64).eval()
    rng_np = np.random.default_rng(777)
    compiled_traces = [
        compile_nalu_stack_example(tok, "What is (784219 * 306) + 14?", lead_text="\nThe answer is", tail_text="."),
        compile_nalu_stack_example(tok, "What is two hundred fifty four times sixteen?", lead_text="\nIt's", tail_text="."),
    ]
    for _ in range(8):
        ex_sn = sample_self_normalizing_calc_example(tok, rng_np)
        assert ex_sn is not None
        compiled_traces.append(ex_sn)
        ex_ch = sample_casual_chat_calc_example(tok, rng_np)
        assert ex_ch is not None
        compiled_traces.append(ex_ch)

    max_parity_err = 0.0
    for ex in compiled_traces:
        st = ce_ref.init_state(1, torch.device("cpu"))
        for t in range(len(ex["ids"])):
            cb_live = ce_ref._extract_ctx(st)[0].numpy()
            max_parity_err = max(max_parity_err, float(np.abs(cb_live - ex["ctx_before"][t]).max()))
            st, rs_live = ce_ref._apply_micro_ops(
                st,
                torch.tensor([ex["mode"][t]], dtype=torch.long),
                torch.tensor([max(0, ex["digit"][t])], dtype=torch.long),
                torch.tensor([max(0, ex["op"][t])], dtype=torch.long),
                torch.tensor([max(0, ex["src1"][t])], dtype=torch.long),
                torch.tensor([max(0, ex["src2"][t])], dtype=torch.long),
                torch.tensor([max(0, ex["dst"][t])], dtype=torch.long),
                torch.tensor([max(0, ex["sop"][t])], dtype=torch.long),
                torch.tensor([max(0, ex["wop"][t])], dtype=torch.long),
            )
            ca_live = ce_ref._extract_ctx(st)[0].numpy()
            max_parity_err = max(max_parity_err, float(np.abs(ca_live - ex["ctx_after"][t]).max()))
            max_parity_err = max(max_parity_err, float(np.abs(rs_live[0].numpy() - ex["read_sym"][t]).max()))
        got_val = reg_tensors_to_int(st["read_d"][0], st["read_s"][0])
        assert str(got_val) == ex["ans"], f"Live CalcExpert trace mismatch: got {got_val} vs {ex['ans']}"
    assert max_parity_err == 0.0, f"Non-zero CalcExpert compiler parity error: {max_parity_err}"

    # 3c. Frozen-Backbone Coda Layer-k Training (0.000000 backbone drift!)
    backbone = _make_tiny_model(n_layers=6, coda=2).eval()
    calc_layer = default_calc_layer(backbone.cfg)
    assert calc_layer == 4, f"Expected first Coda layer 4, got {calc_layer}"
    calc_expert = CalcExpert(d_model=backbone.cfg.d_model, n_digits=24, router_dim=64)
    wrapper = DiceZeroWithCalcExpert(backbone, calc_expert, calc_layer)

    bb_before = {k: v.detach().clone() for k, v in backbone.state_dict().items()}
    ce_before = {k: v.detach().clone() for k, v in calc_expert.state_dict().items()}

    tr_res = train_calc_expert_frozen(
        wrapper, tok, device=torch.device("cpu"),
        max_steps=6, batch_size=4, seq_len=96, lr=2e-3, target_rt=0.04, seed=42, log_every=0,
    )
    assert tr_res["ran_steps"] == 6 and np.isfinite(tr_res["final_rt_loss"])
    bb_drift = max((backbone.state_dict()[k].float() - bb_before[k].float()).abs().max().item() for k in bb_before)
    assert bb_drift == 0.0, f"FROZEN BACKBONE VIOLATED! max drift={bb_drift}"
    router_moved = (calc_expert.router.w_h.weight - ce_before["router.w_h.weight"]).abs().max().item()
    readout_moved = (calc_expert.read_out_proj.weight - ce_before["read_out_proj.weight"]).abs().max().item()
    alu_drift = (calc_expert.alu.mul_fc1.weight - ce_before["alu.mul_fc1.weight"]).abs().max().item()
    assert router_moved > 0.0 and readout_moved > 0.0 and alu_drift == 0.0

    # Regression check: init_state(..., num_loops=1) followed by step(tok, st) without repeating num_loops
    st_r1 = wrapper.init_state(1, torch.device("cpu"), num_loops=1)
    lg_r1 = wrapper.step(torch.tensor([10]), st_r1, isolate_docs=False)
    assert lg_r1.shape == (1, backbone.cfg.vocab_size) and torch.isfinite(lg_r1).all()

    # 3d. QARC v2 Per-Channel INT8 calibration (0.000000 backbone drift!)
    qarc_res = qarc_v2_calibrate(
        backbone, calc_expert, calc_layer, tok, device=torch.device("cpu"),
        n_calib_examples=6, calib_steps=4, lr=1e-3, seed=55,
    )
    assert qarc_res["calib_tokens"] > 0
    bb_drift_qarc = max((backbone.state_dict()[k].float() - bb_before[k].float()).abs().max().item() for k in bb_before)
    assert bb_drift_qarc == 0.0, f"QARC v2 mutated backbone weights: {bb_drift_qarc}"

    # 3e. Bit-Exact `.dicernn` Export + Header/Tensor Audit + Native C++ dicernn-cli.exe Load!
    with tempfile.TemporaryDirectory() as td:
        out_path = export_dice_zero_with_calc_to_dicernn(
            backbone, calc_expert, calc_layer, Path(td) / "toy_calc_qarc_int8.dicernn",
            TOK_JSON, quantize_int8=True, qarc_calibrated=True,
        )
        raw = out_path.read_bytes()
        hdr = struct.unpack(_DICERNN_HDR_FMT, raw[:256])
        assert hdr[0] == b"DRNN0001"
        assert (hdr[2] & DICERNN_FLAG_QARC_CALIB) != 0, "Missing DICERNN_FLAG_QARC_CALIB!"
        assert hdr[16] == calc_layer, f"calc_expert_layer={hdr[16]} != {calc_layer}"
        assert hdr[18] == 24, f"calc_digits={hdr[18]} != 24"

        n_tensors = hdr[44]
        dir_off = hdr[46]
        found_names = {}
        for idx in range(n_tensors):
            e_off = dir_off + idx * 128
            nm_b, dt, ndim, s0, s1, s2, s3, d_off, d_bytes, _ = struct.unpack(
                _DICERNN_ENTRY_FMT, raw[e_off : e_off + 128]
            )
            nm = nm_b.split(b"\x00", 1)[0].decode("utf-8")
            assert d_off % 64 == 0, f"Unaligned tensor {nm}: offset {d_off}"
            found_names[nm] = (dt, (s0, s1)[:ndim])

        ep = f"blocks.{calc_layer}.calc_expert"
        expected_calc_tensors = {
            f"{ep}.router.w_h.weight": (0, (64, 128)),
            f"{ep}.router.w_h.bias": (0, (64,)),
            f"{ep}.router.w_c.weight": (0, (64, 39)),
            f"{ep}.router.norm.weight": (0, (64,)),
            f"{ep}.router.norm.bias": (0, (64,)),
            f"{ep}.router.inst_proj.weight": (0, (89, 64)),
            f"{ep}.router.inst_proj.bias": (0, (89,)),
            f"{ep}.ctx_out_proj.weight": (0, (128, 39)),
            f"{ep}.read_out_proj.weight": (0, (128, 13)),
        }
        for k, exp_spec in expected_calc_tensors.items():
            assert k in found_names, f"Missing CalcExpert tensor in .dicernn: {k}"
            assert found_names[k] == exp_spec, f"Tensor {k} spec {found_names[k]} != {exp_spec}"

        cli_exe = REPO_ROOT / "build" / "Release" / "dicernn-cli.exe"
        if cli_exe.exists():
            # Also export FP16 with CalcExpert and verify exact Python vs C++ greedy decode parity!
            fp16_path = export_dice_zero_with_calc_to_dicernn(
                backbone, calc_expert, calc_layer, Path(td) / "toy_calc_fp16.dicernn",
                TOK_JSON, quantize_int8=False, qarc_calibrated=False,
            )
            # Run Python greedy step() on exact ChatML Reasoning: high prompt
            pr_txt = "<|im_start|>system\nReasoning: high<|im_end|>\n<|im_start|>user\nwhats 24+24<|im_end|>\n<|im_start|>assistant\n"
            pr_ids = tok.encode(pr_txt).ids
            wrapper.eval()
            with torch.no_grad():
                st_py = wrapper.init_state(1, torch.device("cpu"), num_loops=3)
                lg_py = None
                for tid in pr_ids:
                    lg_py = wrapper.step(torch.tensor([tid]), st_py, isolate_docs=False, num_loops=3)
                py_gen = []
                for _ in range(6):
                    nxt = int(lg_py[0].argmax().item())
                    if nxt in (0, 2):
                        break
                    py_gen.append(nxt)
                    lg_py = wrapper.step(torch.tensor([nxt]), st_py, isolate_docs=False, num_loops=3)
                py_dec = tok.decode(py_gen, skip_special_tokens=True)

            proc_fp16 = subprocess.run(
                [
                    str(cli_exe), "-m", str(fp16_path),
                    "--mode", "chat", "--reasoning", "high",
                    "--prompt", "whats 24+24", "--temp", "0", "--tokens", "6",
                ],
                capture_output=True, text=True, timeout=60,
            )
            assert proc_fp16.returncode == 0, f"dicernn-cli FP16 Calc failed: {proc_fp16.stderr}"
            assert f"L{calc_layer} Calc" in proc_fp16.stdout
            assert py_dec in proc_fp16.stdout, f"FP16 Calc Python vs C++ mismatch! py={py_dec!r} not in stdout:\n{proc_fp16.stdout}"

            for eff in ("low", "medium", "high"):
                proc = subprocess.run(
                    [
                        str(cli_exe), "-m", str(out_path),
                        "--mode", "chat", "--reasoning", eff,
                        "--prompt", "whats 24+24", "--temp", "0", "--tokens", "6",
                    ],
                    capture_output=True, text=True, timeout=60,
                )
                assert proc.returncode == 0, f"dicernn-cli failed on --reasoning {eff}: {proc.stderr}"
                assert f"L{calc_layer} Calc" in proc.stdout, f"C++ banner did not detect L{calc_layer} Calc:\n{proc.stdout}"
                assert f"Reasoning: {eff}" in proc.stdout, f"C++ banner missing Reasoning: {eff}:\n{proc.stdout}"
            print(f"  PASS: Native C++ dicernn-cli.exe loaded L{calc_layer} CalcExpert (FP16 exact py==cpp match & INT8 low/med/high)!")
        else:
            print("  PASS: Stage 5 CalcExpert ALU (42,030 wts), 0.00 drift, QARC v2 & .dicernn binary verified!")


# ---------------------------------------------------------------------------
# Test 4: Scientific Evaluation Harness (`eval_benchmarks.py`)
# ---------------------------------------------------------------------------


def test_eval_benchmarks_harness() -> None:
    print("[Test 4] Eval Benchmarks Harness: MC (R=1/2/3) + GSM8K/Code/Logic (low/medium/high)...")
    tok = HFTokenizer.from_file(str(TOK_JSON))
    model = _make_tiny_model().eval()
    dev = torch.device("cpu")

    res: dict = {}
    for R in (1, 2, 3):
        mc = eval_mc_suite(model, tok, dev, torch.float32, n_per_task=2, num_loops=R, synthetic_only=True)
        for bench in ("MMLU", "PIQA", "ARC-Easy", "ARC-Challenge", "HellaSwag", "MC_Average"):
            assert bench in mc, f"Missing MC benchmark {bench} at R={R}"
        res[f"mc_R{R}"] = mc

    tiny_tok_map = {"low": 6, "medium": 8, "high": 10}
    res["gsm8k_efforts"] = eval_gsm8k_efforts(
        model, tok, dev, torch.float32, n_problems=2, max_tok_map=tiny_tok_map,
        items_override=[
            {"prompt": "What is 6 * 7? Put your answer in \\boxed{}.", "gold": "42"},
            {"prompt": "What is 15 + 27? Put your answer in \\boxed{}.", "gold": "42"},
        ],
    )
    res["code_efforts"] = eval_code_efforts(
        model, tok, dev, torch.float32, n_problems=2, max_tok_map=tiny_tok_map, synthetic_only=True
    )
    res["logic_efforts"] = eval_logic_efforts(
        model, tok, dev, torch.float32, n_problems=3, seed=909, max_tok_map=tiny_tok_map
    )
    summary = build_scorecard_summary(res)
    assert "mc_delta_R3_vs_R1" in summary and "generative_acc_by_effort" in summary
    assert set(summary["generative_acc_by_effort"].keys()) == {"gsm8k_efforts", "code_efforts", "logic_efforts"}
    for key in ("gsm8k_efforts", "code_efforts", "logic_efforts"):
        for eff in ("low", "medium", "high"):
            assert eff in res[key] and "avg_think_tokens" in res[key][eff] and "loop_rate" in res[key][eff]
    print("  PASS: Eval benchmarks harness verified across R=1/2/3 & low/medium/high!")


# ---------------------------------------------------------------------------
# Test 5: Multi-T4 DiLoCo Hooks (`--worker-id`, `--round-steps`, FP16 sync) & Eval Sharding
# ---------------------------------------------------------------------------


def test_diloco_multiworker_and_eval_sharding() -> None:
    print("[Test 5] DiLoCo Multi-Worker Hooks (SFT/RLVR disjoint shards + FP16 weight sync + Eval --tasks)...")
    tok = HFTokenizer.from_file(str(TOK_JSON))

    # 5a. Disjoint worker sharding for SFT buckets & RLVR tasks (zero overlap, 100% union coverage)
    full_buckets = {
        "low": [([i], [i]) for i in range(15)],
        "medium": [([i], [i]) for i in range(15)],
        "high": [([i], [i]) for i in range(15)],
    }
    shards_sft = [partition_sft_buckets(full_buckets, wid, 3) for wid in range(3)]
    for eff in ("low", "medium", "high"):
        sets = [{x[0][0] for x in sh[eff]} for sh in shards_sft]
        assert sets[0].isdisjoint(sets[1]) and sets[0].isdisjoint(sets[2]) and sets[1].isdisjoint(sets[2])
        assert (sets[0] | sets[1] | sets[2]) == set(range(15))

    full_tasks = [{"id": i} for i in range(21)]
    shards_rl = [partition_rlvr_tasks(full_tasks, wid, 3) for wid in range(3)]
    rl_sets = [{t["id"] for t in sh} for sh in shards_rl]
    assert rl_sets[0].isdisjoint(rl_sets[1]) and rl_sets[1].isdisjoint(rl_sets[2]) and rl_sets[0].isdisjoint(rl_sets[2])
    assert (rl_sets[0] | rl_sets[1] | rl_sets[2]) == set(range(21))

    # 5b. Compact FP16 export & global theta_t reload round-trip (2D+ -> FP16, 1D -> FP32)
    m1 = _make_tiny_model().eval()
    m2 = _make_tiny_model().eval()
    with torch.no_grad():
        for p in m2.parameters():
            p.zero_()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        w_fp16 = export_weights_fp16(m1, td_p / "worker_fp16.pt", step=5, tokens_seen=1024, round_tokens=512, worker_id=1, round_ce=2.34)
        payload = torch.load(w_fp16, map_location="cpu", weights_only=False)
        assert set(payload.keys()) >= {"model", "cfg", "step", "tokens_seen", "round_tokens", "worker_id", "round_ce"}
        assert payload["step"] == 5 and payload["round_tokens"] == 512 and payload["worker_id"] == 1
        raw_sd = payload["model"]
        assert raw_sd["tok_emb.weight"].dtype == torch.float16
        assert raw_sd["blocks.0.ffn.router_bias"].dtype == torch.float32
        assert raw_sd["norm_f.weight"].dtype == torch.float32

        load_init_weights(m2, w_fp16)
        max_w_err = max((m1.state_dict()[k].float() - m2.state_dict()[k].float()).abs().max().item() for k in raw_sd)
        assert max_w_err < 2e-3, f"FP16 DiLoCo weight sync error too high: {max_w_err}"

        # 5c. End-to-end 2-round DiLoCo CLI smoke test on sft_reasoning.py (--round-steps 1 + --resume + --init-weights)
        init_ckpt = td_p / "base_init.pt"
        torch.save({"cfg": m1.cfg.to_dict(), "model": m1.state_dict(), "step": 0}, init_ckpt)
        w_dir = td_p / "sft_w1"
        r1_w = td_p / "sft_r1_fp16.pt"
        r2_w = td_p / "sft_r2_fp16.pt"
        cmd_base = [
            sys.executable, str(REPO_ROOT / "training_zero" / "sft_reasoning.py"),
            "--init-ckpt", str(init_ckpt),
            "--tok-json", str(TOK_JSON),
            "--device", "cpu",
            "--steps", "4",
            "--round-steps", "1",
            "--warmup-steps", "2",
            "--kernel-backend", "cuda_sram",
            "--grad-ckpt",
            "--worker-id", "1",
            "--num-workers", "3",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--seq-len", "96",
            "--max-per-effort", "30",
            "--n-triplets", "18",
            "--synthetic-only",
            "--probe-every", "0",
            "--save-every", "1",
            "--work-dir", str(w_dir),
        ]
        cpu_env_sft = dict(os.environ)
        cpu_env_sft["HIP_VISIBLE_DEVICES"] = "-1"
        cpu_env_sft["ROCR_VISIBLE_DEVICES"] = "-1"
        cpu_env_sft["CUDA_VISIBLE_DEVICES"] = "-1"
        p1 = subprocess.run(cmd_base + ["--export-weights-fp16", str(r1_w)], capture_output=True, text=True, timeout=120, env=cpu_env_sft)
        assert p1.returncode == 0, f"SFT DiLoCo round 1 failed:\n{p1.stdout}\n{p1.stderr}"
        assert r1_w.exists() and (w_dir / "ckpt_sft_latest.pt").exists()
        ck1 = torch.load(w_dir / "ckpt_sft_latest.pt", map_location="cpu", weights_only=False)
        assert ck1["step"] == 1
        assert not (w_dir / "dice_zero_sft_int8.dicernn").exists(), "Intermediate DiLoCo round should skip .dicernn export!"

        # Round 2 with --resume + --init-weights (simulating outer DiLoCo theta_{t+1}!)
        p2 = subprocess.run(
            cmd_base + ["--resume", "--init-weights", str(r1_w), "--export-weights-fp16", str(r2_w)],
            capture_output=True, text=True, timeout=120, env=cpu_env_sft,
        )
        assert p2.returncode == 0, f"SFT DiLoCo round 2 failed:\n{p2.stdout}\n{p2.stderr}"
        assert r2_w.exists()
        ck2 = torch.load(w_dir / "ckpt_sft_latest.pt", map_location="cpu", weights_only=False)
        assert ck2["step"] == 2

        # 5d. Eval --tasks sharding & scorecard merge across simulated parallel workers
        mc_a, gen_a = parse_eval_tasks(["mmlu,piqa"])
        assert mc_a == {"MMLU", "PIQA"} and gen_a == set()
        mc_b, gen_b = parse_eval_tasks(["arc_easy,arc_challenge,hellaswag", "logic"])
        assert mc_b == {"ARC-Easy", "ARC-Challenge", "HellaSwag"} and gen_b == {"logic"}

        j1 = td_p / "eval_w0.json"
        j2 = td_p / "eval_w1.json"
        dev = torch.device("cpu")
        s0 = {"ckpt": str(init_ckpt), "mc_R1": eval_mc_suite(m1, tok, dev, torch.float32, n_per_task=2, num_loops=1, synthetic_only=True, selected_tasks=mc_a),
              "mc_R3": eval_mc_suite(m1, tok, dev, torch.float32, n_per_task=2, num_loops=3, synthetic_only=True, selected_tasks=mc_a)}
        s1 = {"ckpt": str(init_ckpt), "mc_R1": eval_mc_suite(m1, tok, dev, torch.float32, n_per_task=2, num_loops=1, synthetic_only=True, selected_tasks=mc_b),
              "mc_R3": eval_mc_suite(m1, tok, dev, torch.float32, n_per_task=2, num_loops=3, synthetic_only=True, selected_tasks=mc_b),
              "logic_efforts": eval_logic_efforts(m1, tok, dev, torch.float32, n_problems=2, seed=909, max_tok_map={"low": 4, "medium": 6, "high": 8})}
        import json as _json
        j1.write_text(_json.dumps(s0), encoding="utf-8")
        j2.write_text(_json.dumps(s1), encoding="utf-8")
        merged = merge_eval_scorecards([j1, j2], out_json=td_p / "eval_merged.json")
        for b in ("MMLU", "PIQA", "ARC-Easy", "ARC-Challenge", "HellaSwag", "MC_Average"):
            assert b in merged["mc_R1"] and b in merged["mc_R3"]
        assert "logic_efforts" in merged and "mc_delta_R3_vs_R1" in merged["scorecard_summary"]

    print("  PASS: DiLoCo multi-worker hooks (disjoint shards, FP16 sync, 2-round resume) & eval --tasks sharding OK!")


# ---------------------------------------------------------------------------
# Test 6: Level 2 Self-Play RLVR (`Absolute Zero` Proposer-Solver Loop, CPU-only)
# ---------------------------------------------------------------------------


def test_level2_selfplay_rlvr() -> None:
    print("[Test 6] Level 2 Self-Play RLVR: AST sandbox, learnability reward, novelty/persistence & 2-step CPU GRPO...")
    tok = HFTokenizer.from_file(str(TOK_JSON))

    # 6a. Family A (`selfplay_code`): valid deterministic execution + strict AST sandbox & triviality rejections
    good_py_prop = (
        "<think>Design a stateful loop over a tuple.</think>\n"
        "```python\n"
        "import math\n"
        "def weighted_sum(nums):\n"
        "    total = 0\n"
        "    for idx, val in enumerate(nums, start=1):\n"
        "        if val % 2 == 1:\n"
        "            total += idx * val\n"
        "        else:\n"
        "            total += math.gcd(val, 12)\n"
        "    return total\n"
        "```\n"
        "CALL: weighted_sum((3, 4, 5, 6))"
    )
    py_task, py_reason = parse_and_validate_proposal(good_py_prop, "selfplay_code", code_timeout=2.5)
    assert py_task is not None and py_reason == "ok", f"Valid Python proposal rejected: {py_reason}"
    # idx=1:3 -> 3; idx=2:4 -> gcd(4,12)=4; idx=3:5 -> 15; idx=4:6 -> gcd(6,12)=6 => 28
    assert py_task["gold"] == "28", f"Unexpected interpreter gold: {py_task['gold']}"
    assert verify_task_completion("<think>trace</think>\n\\boxed{28}", py_task) is True
    assert verify_task_completion("<think>trace</think>\n\\boxed{29}", py_task) is False
    assert check_python_literal_answer("\\boxed{True}", "1") is False
    assert check_python_literal_answer("\\boxed{True}", "True") is True

    # Valid allowlisted `from fractions import Fraction` still works cleanly!
    frac_py_prop = (
        "```python\n"
        "from fractions import Fraction\n"
        "def harm_num(n):\n"
        "    s = Fraction(0, 1)\n"
        "    for k in range(1, n + 1):\n"
        "        s += Fraction(1, k)\n"
        "    return s.numerator\n"
        "```\n"
        "CALL: harm_num(4)"
    )
    frac_task, frac_reason = parse_and_validate_proposal(frac_py_prop, "selfplay_code", code_timeout=2.5)
    assert frac_task is not None and frac_reason == "ok" and frac_task["gold"] == "25", (
        f"Valid fractions.Fraction proposal failed: {frac_reason} / {frac_task}"
    )

    bad_py_proposals = [
        # Unsafe imports (os, subprocess, random)
        "```python\nimport os\ndef f(x):\n    return len(os.listdir('.')) + x\n```\nCALL: f(3)",
        "```python\nfrom subprocess import run\ndef f(x):\n    return x + 1 + 2\n```\nCALL: f(3)",
        "```python\nimport random\ndef f(x):\n    return random.randint(1, x) + x\n```\nCALL: f(5)",
        # Red-team stdlib re-export & Formatter escapes (fractions.sys, functools.sys, string.Formatter)
        "```python\nfrom fractions import sys\ndef f(x):\n    return len(sys.modules) + x\n```\nCALL: f(3)",
        "```python\nimport fractions\ndef f(x):\n    return len(fractions.sys.modules) + x\n```\nCALL: f(3)",
        "```python\nimport functools\ndef f(x):\n    return len(functools.sys.modules) + x\n```\nCALL: f(3)",
        "```python\nfrom string import Formatter\ndef f(x):\n    return Formatter().format('{0}', x) + str(x)\n```\nCALL: f(3)",
        # Red-team str.format / str.format_map & generator frame introspection escapes
        "```python\ndef f(x):\n    return '{0.__class__.__mro__}'.format(x) + str(x)\n```\nCALL: f(3)",
        "```python\ndef f(x):\n    return '{v.__class__}'.format_map({'v': x}) + str(x)\n```\nCALL: f(3)",
        "```python\ndef f(x):\n    g = (i for i in range(x))\n    return len(g.gi_frame.f_builtins) + x\n```\nCALL: f(3)",
        # Dunder / sandbox escape
        "```python\ndef f(x):\n    return len(().__class__.__bases__) + x\n```\nCALL: f(2)",
        # Banned eval / open / __import__
        "```python\ndef f(x):\n    return eval('x + 1') + x\n```\nCALL: f(2)",
        "```python\ndef f(x):\n    return len(open('foo').read()) + x\n```\nCALL: f(2)",
        # Infinite loop timeout
        "```python\ndef f(x):\n    while x > 0:\n        x = x + 1 - 1\n    return x\n```\nCALL: f(1)",
        # Constant, empty, identity functions
        "```python\ndef f(x):\n    return 42\n```\nCALL: f(7)",
        "```python\ndef f(x):\n    pass\n```\nCALL: f(7)",
        "```python\ndef f(x):\n    return x\n```\nCALL: f(7)",
        # Tautology traps (x == x, x - x, x * 0, if True, disguised runtime-constant)
        "```python\ndef f(x):\n    if x == x:\n        return x + 1\n    return x - 1\n```\nCALL: f(5)",
        "```python\ndef f(x):\n    return (x - x) + 5\n```\nCALL: f(5)",
        "```python\ndef f(x):\n    return x * 0 + 9\n```\nCALL: f(5)",
        "```python\ndef f(x):\n    if True:\n        return x + 2\n    return x\n```\nCALL: f(5)",
        "```python\ndef f(x):\n    return 42 if (x + 1 > x) else (x + 2)\n```\nCALL: f(5)",
    ]
    for idx, bad_p in enumerate(bad_py_proposals):
        t_bad, r_bad = parse_and_validate_proposal(bad_p, "selfplay_code", code_timeout=0.6)
        assert t_bad is None, f"Unsafe/trivial Python proposal #{idx} was NOT rejected (reason={r_bad}):\n{bad_p}"

    # 6a-2. Family B (`selfplay_math`): exact multi-step expr & unique-solution equations
    m_expr, mr1 = parse_and_validate_proposal("EXPR: (19 * 17 - 43) // 5 + gcd(84, 36)", "selfplay_math")
    assert m_expr is not None and mr1 == "ok" and m_expr["gold"] == "68"
    assert verify_task_completion("\\boxed{68}", m_expr) is True

    m_rat, mr2 = parse_and_validate_proposal("EQUATION: 4x + 3 = 10", "selfplay_math")
    assert m_rat is not None and mr2 == "ok" and m_rat["gold"] == "\\frac{7}{4}"
    assert verify_task_completion("\\boxed{1.75}", m_rat) is True
    assert verify_task_completion("\\boxed{\\frac{7}{4}}", m_rat) is True

    for bad_m in (
        "EXPR: 2 + 2",                         # < 2 ops
        "EXPR: (5 * 1) + 0",                   # trivial noop
        "EXPR: 10 / (3 - 3)",                  # div by zero / tautology
        "EQUATION: 3x + 2 = 3x + 2",           # identity (inf solutions)
        "EQUATION: 3x + 2 = 3x + 5",           # contradiction (0 solutions)
        "EQUATION: x**2 - 5*x + 6 = 0",        # ambiguous (2 solutions)
        "EXPR: __import__('os').system('id')", # unsafe AST
    ):
        tm, rm = parse_and_validate_proposal(bad_m, "selfplay_math")
        assert tm is None, f"Bad math proposal NOT rejected ({rm}): {bad_m}"

    # 6a-3. Family C (`selfplay_logic`): modular congruences, linear recurrences, integer CSP
    l_mod, lr1 = parse_and_validate_proposal("MOD: 3 mod 5; 2 mod 7", "selfplay_logic")
    assert l_mod is not None and lr1 == "ok" and l_mod["gold"] == "23"
    assert verify_task_completion("\\boxed{23}", l_mod) is True

    l_rec, lr2 = parse_and_validate_proposal("RECURRENCE: a0=2, a1=3, c1=2, c2=-1, d=1, target=6", "selfplay_logic")
    # seq: a0=2, a1=3, a2=5, a3=8, a4=12, a5=17, a6=23
    assert l_rec is not None and lr2 == "ok" and l_rec["gold"] == "23"

    l_csp, lr3 = parse_and_validate_proposal(
        "VARS: a, b in [1, 15]\nCONSTRAINTS: a + b == 17; a * b == 72; a < b\nQUERY: 3*a + 2*b",
        "selfplay_logic",
    )
    assert l_csp is not None and lr3 == "ok" and l_csp["gold"] == "42"

    for bad_l in (
        "MOD: 2 mod 4; 3 mod 6",                                            # inconsistent
        "MOD: 1 mod 5; 1 mod 7",                                            # trivial sol=1
        "RECURRENCE: a0=0, a1=0, c1=2, c2=1, d=0, target=6",               # constant zero seq
        "VARS: a, b in [1, 10]\nCONSTRAINTS: a + b == 10; a < b\nQUERY: a", # non-unique CSP
        "VARS: a, b in [1, 10]\nCONSTRAINTS: a == 5; b == 7\nQUERY: a + b", # uncoupled trivial CSP
    ):
        tl, rl = parse_and_validate_proposal(bad_l, "selfplay_logic")
        assert tl is None, f"Bad logic proposal NOT rejected ({rl}): {bad_l}"

    # 6b. Exact Absolute-Zero Learnability Reward Math (`p=0 -> 0`, `p=1 -> 0`, `p=0.5 -> max`)
    assert compute_proposer_learnability_reward(0, 4) == 0.0
    assert compute_proposer_learnability_reward(4, 4) == 0.0
    assert abs(compute_proposer_learnability_reward(2, 4) - 1.0) < 1e-9
    assert abs(compute_proposer_learnability_reward(1, 4) - 0.75) < 1e-9
    assert abs(compute_proposer_learnability_reward(3, 4) - 0.75) < 1e-9
    assert compute_proposer_learnability_reward(2, 4) > compute_proposer_learnability_reward(1, 4) > 0.0
    assert abs(compute_proposer_learnability_reward(2, 4, novelty_mult=0.6) - 0.6) < 1e-9
    assert compute_proposer_learnability_reward(2, 4, valid=False) == 0.0

    # 6c. Novelty Deduplication, Ring-Buffer Eviction & Atomic `selfplay_curriculum.jsonl` Persistence/Resume
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        buf_path = td_p / "selfplay_curriculum.jsonl"
        buf = SelfPlayCurriculumBuffer(buf_path, max_size=3, max_novelty_jaccard=0.65)
        assert buf.add(py_task, pass_rate=0.5, proposer_reward=1.0, step=1) is True
        assert len(buf) == 1

        # Exact duplicate -> rejected (novelty_mult == 0.0, jaccard == 1.0)
        nm_dup, j_dup = buf.score_novelty(py_task)
        assert nm_dup == 0.0 and j_dup == 1.0
        assert buf.add(py_task, pass_rate=0.5, proposer_reward=1.0, step=2) is False

        # Near-duplicate (same function with 1 literal changed) -> Jaccard >= 0.65 -> rejected!
        near_dup_prop = good_py_prop.replace("weighted_sum((3, 4, 5, 6))", "weighted_sum((3, 4, 5, 7))")
        near_dup_task, _ = parse_and_validate_proposal(near_dup_prop, "selfplay_code", code_timeout=2.5)
        assert near_dup_task is not None
        nm_near, j_near = buf.score_novelty(near_dup_task)
        assert j_near >= 0.65 and nm_near == 0.0, f"Near-duplicate was not rejected (j={j_near:.3f})"
        assert buf.add(near_dup_task, pass_rate=0.5, proposer_reward=0.8, step=2) is False

        # Distinct novel puzzles across families -> accepted; 4th puzzle evicts oldest (ring max_size=3)
        assert buf.add(m_expr, pass_rate=0.5, proposer_reward=0.95, step=3) is True
        assert buf.add(l_mod, pass_rate=0.25, proposer_reward=0.72, step=4) is True
        assert buf.add(l_csp, pass_rate=0.5, proposer_reward=0.90, step=5) is True
        assert len(buf) == 3
        assert not buf_path.with_name(buf_path.name + ".tmp").exists()
        assert [it["kind"] for it in buf.items] == ["selfplay_math", "selfplay_logic", "selfplay_logic"]

        # Atomic persistence & clean reload on resume
        buf_reloaded = SelfPlayCurriculumBuffer(buf_path, max_size=3, max_novelty_jaccard=0.65)
        assert len(buf_reloaded) == 3
        assert [it["fingerprint"] for it in buf_reloaded.items] == [it["fingerprint"] for it in buf.items]

        # 6d. Controlled Proposer-Solver Frontier Step (non-zero Proposer GRPO update + frozen ref_model + reset MoE counts)
        model = _make_tiny_model().train()
        ref_model = _make_tiny_model().eval()
        ref_model.load_state_dict(model.state_dict())
        for p in ref_model.parameters():
            p.requires_grad_(False)
        pol_snap = {k: v.clone() for k, v in model.state_dict().items()}
        ref_snap = {k: v.clone() for k, v in ref_model.state_dict().items()}
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

        sp_buf = SelfPlayCurriculumBuffer(td_p / "proposer_step_curriculum.jsonl", max_size=16, max_novelty_jaccard=0.65)
        prop_texts = [
            "EQUATION: 7*x - 19 = 3*x + 25",          # valid -> x=11 (Solver gets 2/4 => frontier p=0.5 => r=1.0!)
            "EXPR: (13 * 11 - 23) // 4 + 9",          # valid -> 39  (Solver gets 4/4 => trivial p=1.0 => r=0.0!)
            "EXPR: 2 + 2",                             # invalid (<2 ops) => r=0.0
            "EQUATION: 7*x - 19 = 3*x + 25",          # intra-batch exact dup => r=0.0
        ]
        solver_batches = [
            ["<think>s</think>\n\\boxed{11}", "<think>s</think>\n\\boxed{11}", "<think>s</think>\n\\boxed{9}", "<think>s</think>\n\\boxed{0}"],
            ["<think>s</think>\n\\boxed{39}", "<think>s</think>\n\\boxed{39}", "<think>s</think>\n\\boxed{39}", "<think>s</think>\n\\boxed{39}"],
        ]
        call_counter = {"n": 0}
        orig_rollout = _rlvr_mod.batched_rollout_o1

        def _fake_rollout(*_a, **_kw):
            idx = call_counter["n"]
            call_counter["n"] += 1
            batch_strs = prop_texts if idx == 0 else solver_batches[idx - 1]
            return [tok.encode(s).ids for s in batch_strs]

        _rlvr_mod.batched_rollout_o1 = _fake_rollout
        try:
            pr_res = run_selfplay_proposer_step(
                model=model,
                ref_model=ref_model,
                opt=opt,
                tok=tok,
                curriculum_buf=sp_buf,
                family="selfplay_math",
                group_size=4,
                propose_max_tokens=32,
                solver_max_tokens=16,
                step=1,
                worker_id=0,
                device=torch.device("cpu"),
                amp_dtype=torch.float32,
                eos_id=0,
                stop_ids={0, 2},
                temperature=0.85,
                kl_beta=0.04,
                clip_eps=0.20,
                grpo_epochs=1,
                code_timeout=2.0,
                rng=random.Random(7),
            )
        finally:
            _rlvr_mod.batched_rollout_o1 = orig_rollout

        assert pr_res["proposed_valid"] == 2
        assert pr_res["frontier_accepted"] == 1
        assert len(sp_buf) == 1 and sp_buf.items[0]["gold"] == "11"
        assert abs(pr_res["proposer_rewards"][0] - 1.0) < 1e-6
        assert pr_res["proposer_rewards"][1:] == [0.0, 0.0, 0.0]
        assert pr_res["grpo_stats"]["skipped"] == 0.0
        assert np.isfinite(pr_res["grpo_stats"]["loss"]) and pr_res["grpo_stats"]["grad_norm"] > 0.0
        pol_diff = max((model.state_dict()[k].float() - pol_snap[k].float()).abs().max().item() for k in pol_snap)
        ref_diff = max((ref_model.state_dict()[k].float() - ref_snap[k].float()).abs().max().item() for k in ref_snap)
        assert pol_diff > 0.0, "Proposer GRPO step did not update policy weights!"
        assert ref_diff == 0.0, f"Frozen ref_model mutated during Proposer step: {ref_diff}"
        for blk in model.blocks:
            if hasattr(blk.ffn, "_last_counts"):
                assert float(blk.ffn._last_counts.sum().item()) == 0.0, "Leaked MoE _last_counts after Proposer GRPO!"

        # 6e. End-to-End 2-Step CPU CLI Self-Play GRPO Smoke Test (+ DiLoCo FP16 export + resume + metrics_rlvr.json)
        init_ckpt = td_p / "rlvr_init.pt"
        torch.save({"cfg": model.cfg.to_dict(), "model": ref_model.state_dict(), "step": 0}, init_ckpt)
        sp_wdir = td_p / "rlvr_sp_w0"
        sp_wdir.mkdir(parents=True, exist_ok=True)
        # Pre-seed 1 verified frontier puzzle in work_dir so Solver selfplay mixing path also executes on CPU!
        seed_buf = SelfPlayCurriculumBuffer(sp_wdir / "selfplay_curriculum.jsonl", max_size=16)
        seed_buf.add(m_expr, pass_rate=0.5, proposer_reward=1.0, step=0)

        fp16_out = td_p / "rlvr_sp_w0_fp16.pt"
        fp16_out_r2 = td_p / "rlvr_sp_w0_r2_fp16.pt"
        cpu_env = dict(os.environ)
        cpu_env["HIP_VISIBLE_DEVICES"] = "-1"
        cpu_env["ROCR_VISIBLE_DEVICES"] = "-1"
        cpu_env["CUDA_VISIBLE_DEVICES"] = "-1"

        cmd_rlvr = [
            sys.executable, str(REPO_ROOT / "training_zero" / "rlvr_grpo.py"),
            "--init-ckpt", str(init_ckpt),
            "--tok-json", str(TOK_JSON),
            "--device", "cpu",
            "--kernel-backend", "cuda_sram",
            "--grad-ckpt",
            "--warmup-steps", "2",
            "--synthetic-only",
            "--steps", "3",
            "--round-steps", "2",
            "--worker-id", "0",
            "--num-workers", "2",
            "--group-size", "2",
            "--grpo-epochs", "1",
            "--max-solver-tokens", "8",
            "--selfplay-ratio", "0.50",
            "--selfplay-propose-every", "1",
            "--selfplay-buffer-size", "16",
            "--selfplay-max-novelty-jaccard", "0.65",
            "--selfplay-propose-tokens", "8",
            "--save-every", "2",
            "--work-dir", str(sp_wdir),
            "--export-weights-fp16", str(fp16_out),
        ]
        p_rlvr = subprocess.run(cmd_rlvr, capture_output=True, text=True, timeout=180, env=cpu_env)
        assert p_rlvr.returncode == 0, f"CPU Self-Play RLVR CLI failed:\n{p_rlvr.stdout}\n{p_rlvr.stderr}"

        ck_path = sp_wdir / "ckpt_rlvr_latest.pt"
        metrics_path = sp_wdir / "metrics_rlvr.json"
        task_cache_path = sp_wdir / "rlvr_tasks_cache.json"
        assert ck_path.exists() and metrics_path.exists() and fp16_out.exists() and task_cache_path.exists()

        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        assert ck["step"] == 2 and "selfplay_state" in ck
        for k, v in ck["model"].items():
            assert torch.isfinite(v).all(), f"Non-finite tensor in RLVR checkpoint: {k}"

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        for req_k in (
            "proposed_valid",
            "frontier_accepted",
            "mean_proposer_reward",
            "curriculum_size",
            "anchor_pass_rate",
            "selfplay_pass_rate",
            "anchor_steps",
            "selfplay_steps",
        ):
            assert req_k in metrics, f"Missing telemetry key {req_k} in metrics_rlvr.json"
        assert metrics["device"] == "cpu"
        assert metrics["step"] == 2
        assert metrics["curriculum_size"] >= 1
        # Deterministic anti-collapse quota at selfplay_ratio=0.50: step1=anchor, step2=selfplay!
        assert metrics["anchor_steps"] == 1 and metrics["selfplay_steps"] == 1

        # Round 2 DiLoCo resume (`--resume --init-weights` + persistent `selfplay_curriculum.jsonl`)
        cmd_rlvr_r2 = [
            sys.executable, str(REPO_ROOT / "training_zero" / "rlvr_grpo.py"),
            "--init-ckpt", str(init_ckpt),
            "--tok-json", str(TOK_JSON),
            "--device", "cpu",
            "--synthetic-only",
            "--steps", "4",
            "--round-steps", "1",
            "--worker-id", "0",
            "--num-workers", "2",
            "--group-size", "2",
            "--grpo-epochs", "1",
            "--max-solver-tokens", "8",
            "--selfplay-ratio", "0.50",
            "--selfplay-propose-every", "2",
            "--selfplay-buffer-size", "16",
            "--selfplay-propose-tokens", "8",
            "--save-every", "1",
            "--resume",
            "--init-weights", str(fp16_out),
            "--work-dir", str(sp_wdir),
            "--export-weights-fp16", str(fp16_out_r2),
        ]
        p_rlvr_r2 = subprocess.run(cmd_rlvr_r2, capture_output=True, text=True, timeout=180, env=cpu_env)
        assert p_rlvr_r2.returncode == 0, f"CPU Self-Play RLVR DiLoCo Round 2 failed:\n{p_rlvr_r2.stdout}\n{p_rlvr_r2.stderr}"
        assert fp16_out_r2.exists()
        ck_r2 = torch.load(ck_path, map_location="cpu", weights_only=False)
        assert ck_r2["step"] == 3
        metrics_r2 = json.loads(metrics_path.read_text(encoding="utf-8"))
        # Step 3 at selfplay_ratio=0.50 -> anchor_steps=2, selfplay_steps=1 (anchor >= 50% strictly upheld!)
        assert metrics_r2["step"] == 3 and metrics_r2["anchor_steps"] == 2 and metrics_r2["selfplay_steps"] == 1

    print("  PASS: Level 2 Self-Play RLVR (AST sandbox, learnability reward, novelty/resume & 2-step CPU GRPO) OK!")


if __name__ == "__main__":
    test_sft_masking_brand_filter_and_triplets()
    test_rlvr_verifiers_and_grpo_step()
    test_calcexpert_alu_parity_frozen_train_qarc_and_cpp_export()
    test_eval_benchmarks_harness()
    test_diloco_multiworker_and_eval_sharding()
    test_level2_selfplay_rlvr()
    print("\nALL DICE-ZERO REASONING STACK TESTS PASSED!")
