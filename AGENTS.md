# AGENTS.md — Dice-Zero Pure-RNN R&D Guidelines

## Core R&D Directive (North Star)
- **Do NOT optimize for patching or salvaging a single `.pt`/`.pth` checkpoint.** This repo is **architecture & pretraining R&D**.
- **Goal:** Make the **Pure Looped RNN architecture, recurrence math, optimizer, and pretraining recipe** so sample- and FLOP-efficient that **every from-scratch pretrain run produces a genuinely smart base model from the start**.
- Post-training (SFT, RLVR, Stage-5 `CalcExpert`) should sharpen an already-smart pretrained base — never act as a band-aid for weak pretraining.

## Hard Architectural & Verification Invariants
- **100% From-Scratch Pure-RNN:** Zero Attention, zero KV cache, constant `O(1)` state memory at any context length, and zero weight copying/transplanting from external pretrained models.
- **Native C++20 Bit-Exact Parity:** Every architectural change in `training_zero/model.py` must remain exportable via `training_zero/export_dicernn.py` and match `src/model.cpp` / `dicernn-cli.exe` (`forward == step`, `dicernn-tests.exe` 9/9 PASS, `test_local_parity.py` PASS).
- **Local & Colab Discipline:**
  - Store large checkpoints, shards, and eval caches under `D:\DiceZero\` (never fill `C:`).
  - Run fast controlled A/B ablations on the free local **AMD RX 9060 XT (16 GB, ROCm `.venv-rocm`, `0.00 CU/hr`)** before spending Google Colab Compute Units.
  - Always stop Colab sessions in `finally:` (`0` leaked CU).

## Empirical Bottlenecks Identified (419M-tok `xxs_350m` Baseline)
Prioritize pretraining R&D hypotheses that directly attack these measured bottlenecks:
1. **Loop Fixed-Point Collapse (`R=2 → R=3` gained only `-0.02 PPL`, `18.36 → 18.34`):**
   - Test learned per-iteration conditioning (`loop_emb[r]` / AdaLN), residual input re-injection (`h_0`), and removing premature pass-1 supervision drag so Loop 1 (syntax), Loop 2 (facts), and Loop 3 (reasoning) specialize rather than collapsing to a fixed point.
2. **`Dh=64` Associative Memory Ceiling (limits coding & multi-step recall):**
   - A `64×64` linear state matrix saturates around ~64 active key-value pairs. Test wider `Dh=128` (`4×` larger O(1) state matrix), full Householder `β ∈ [0, 2]`, and/or nonlinear fast-weight MLP state (Titans/TTT-style) evaluated on **MQAR** (Multi-Query Associative Recall).
3. **MoE Over-Fragmentation at Sub-2B Token Scale:**
   - `16` routed experts (`top-2`) diluted updates to `~50M` tok/expert. Match sparsity to token budget — benchmark Dense / 4-expert / heavy-shared MoE at identical wall-clock.
4. **Planning Horizon & Optimization Transfer:**
   - Test `MTP-4` (forcing O(1) state to plan 4 tokens ahead), QK-Norm, and MuP scaling for Muon so optimal LR transfers across scales.
5. **Pretrain Data Density from Step 0:**
   - High-density math + textbooks + strictly **pre-AI human code** (`codeparrot/github-code-clean`, June 2022, 22 programming languages) drove a `30.6 → 8.1` PPL crash and spontaneous `<think>` before SFT. Start pretraining dense rather than diluting Step 0 with generic web text.
6. **RLVR Anti-Regression Rule (for downstream checks):**
   - Always retain general-chat SFT replay during RLVR so `\boxed{}` math rewards never hijack open-ended chat/coding prompts.

## R&D Experiment Discipline
Every architecture or pretrain change must be judged on an **immutable fixed-wall-clock / fixed-token held-out benchmark** before promotion:
- 5-domain held-out Val NLL (`FineWeb-Edu`, `Cosmopedia`, `FineMath`, `OpenCoder`, `pre_ai_code` in `D:\DiceZero\val_shards\`),
- **MQAR** exact associative recall accuracy,
- True **`R=1 → R=2 → R=3`** loop scaling gain,
- Real GPU `tok/s` + bit-exact `forward == step` parity.

## Promoted v2 Empirical Findings (`rnd_ablation.py`, RX 9060 XT, `0.00 CU`)
- **Promoted to `pretrain.py` (`xxs_350m_v2`, `xxs_220m_v2_4e`, `xxs_180m_v2_dense`, `s_1b_v2`) & C++20 (`src/model.cpp`, `format.h`):**
  1. **`DICERNN_LOOP_RESIDUAL` (`loop_inject_mode="residual"`) + Full BPTT (`loop_bptt=0`) + `loop_deep_sup=0.0` + `r_probs=(0.10, 0.20, 0.70)`:** Breaks `R=2 → R=3` loop collapse (`-0.46 → +0.18..+0.29 PPL`), lifts `R1 → R3` NLL gain `2.4×–2.8×`, improves Val PPL (`-11.3`), and speeds up training (`+17% tok/s`) with zero new tensor names.
  2. **`Dh=128` (native HIPRTC/NVRTC SRAM & AVX-512 C++20) + `multiscale_gamma_init` (`gamma ∈ [0.65..0.996]`, `beta=1.0`):** Parameter-matched MQAR `kv=16` jumped `17.6% → 97.0%`; standalone LM Val PPL dropped `-14.6` across FW/Cosmo/Math/Code.
  3. **Spectral MuP Muon (`--muon-mup`) + `lr=1.4e-3`:** Single largest optimizer win (`-96.6 PPL` at 120 steps, `0` NaN skips, width-invariant LR transfer across `d=512→1280`).
  4. **Balanced Step-0 `dense_v2` Mix (`25% FW, 22% Math, 20% Cosmo, 15% PreAI, 13% Code, 5% Wiki`, `16K`-char doc clamp):** Combined `78.3M` 4E v2 cut 400-step 5-domain Val PPL `271.01 → 184.74` (`-0.383 NLL`, PreAI `1144 → 224`, Math `116 → 88`) in `21%` less wall-clock than `125.5M` v1.
  5. **RLVR General-Chat Replay (`--chat-replay-ratio 0.15`):** Protects open-ended chat & non-math coding during Stage 4 GRPO.
- **Empirically Rejected (do not promote without new evidence):** `MTP-4` (`+4.8 PPL` worse & `-13%` slower than `MTP-2`), `residual_adaln` / `deep_r_adapter` / `deep_r_gated` (all strictly beaten by simpler `residual`).
