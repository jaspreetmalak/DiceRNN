# Pure-RNN (`Titans-TTT-MLP` + Layer-5 Experts + Pretrain RSI) — Pretraining Ablation & Architecture Reference

> **Purpose**: Permanent engineering reference recording empirical root causes, controlled reverse-ablation measurements, GPU kernel fixes, and the verified V2 Step-0 pretraining recipe for our `32.8M` 100% Pure Dense RNN (`0` Attention Layers, `0` KV Cache, `0` External Tools, `0` External Swarms).

---

## 1. Controlled 5-Rung Reverse Ablation (`800` Matched Steps = `6.55M` Tokens/Rung)

**Hardware**: AMD Radeon RX 9060 XT (`gfx1200`, `BF16`, native HIP kernels) | **Seed**: `42` | **LR**: `5.0e-4` | **Script**: [reverse_ablation_english.py](../experiments/reverse_ablation_english.py) | **Raw JSON**: [reverse_ablation_english.json](../results_pure_frontier/reverse_ablation_english.json)

| Rung | Active Components | LM Tokens | Val PPL (`T=512`) | `2×` PPL (`T=1024`) | **BPC ↓** | FineWeb PPL | Dolly PPL | **Greedy Loop ↓ (`T=0`)** | **Greedy U4 ↑** | Sampled Loop (`T=0.65`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A0_full_unified`** | Experts ON + RSI ON + FineWeb/Dolly (`fg ≤ 0.985`) | `4.38M` | `175.84` | `175.78` | `1.9338` | `181.34` | `115.80` | `81.2%` | `32.1%` | `3.1%` |
| **`A1_no_rsi`** | Experts ON + **0 RSI** + FineWeb/Dolly (`fg ≤ 0.985`) | `4.79M` | `168.71` | `168.49` | `1.9183` | `173.82` | `111.08` | `71.9%` | `45.5%` | `0.0%` |
| **`A2_no_experts`** | **0 Experts** + **0 RSI** + FineWeb/Dolly (`fg ≤ 0.985`) | `6.55M` | `125.97` | `126.22` | `1.8090` | `130.19` | `83.49` | `65.6%` | `49.3%` | `0.0%` |
| **`A2b_orig_gates`** | **0 Experts** + **0 RSI** + FineWeb/Dolly (**`fg ≤ 1.0`**) | `6.55M` | `128.63` | `128.46` | `1.8168` | `132.96` | `85.84` | **`40.6%`** | **`70.1%`** | `3.1%` |
| **`A3_tinystories`** | **0 Experts** + **0 RSI** + **TinyStories** (`BPE-4096`) | `6.55M` | **`8.75`** | **`9.02`** | **`0.7991`** | — | — | **`9.4%`** | **`93.1%`** | `0.0%` |

### Exact Root-Cause Attribution
1. **#1 Dataset Entropy (`A2 → A3`: `-1.01 BPC`, `-56.2 pts` greedy loops)**: Raw web-scraped FineWeb-Edu (`1.81 BPC`) is **2.26× higher entropy per character** than TinyStories (`0.80 BPC`). Citations, tables, random years, and open-web clutter spread a `32.8M` model too thin.
2. **#2 Over-Tight Decay Cap (`A2 → A2b`: `-25.0 pts` greedy loops, `+25.0 pts` clean EOS stopping)**: Capping `fg ≤ 0.985` reduced fast-memory half-life to **46 tokens** (`0.985^46 = 0.50`, 78% erased by 100 tokens), causing the RNN to forget what it had just written and loop.
3. **#3 Step-0 Expert Compute & Router Interference Tax (`A1 → A2`: `-42.7` PPL, `+39%` tok/s)**: Giving Calc/VM `25–37%` of batch tokens AND backpropagating 15-head `router_loss` directly into shared Layers 0–5 starved and disturbed early language representations.
4. **#4 Pretrain RSI Digit-Prior Contamination (`A0 → A1`: `-7.1` PPL, `-9.3 pts` greedy loops)**: Injecting `12.5%` synthetic code/digit traces without explicit mode headers caused `"more than 100000000..."` digit lockups on 3/4 greedy English prompts.

---

## 2. Long-Run Colab Scaling Post-Mortem (`98.3M` Tokens on Tesla T4)

### Run 1 Failure Diagnosis (Step 1,500 Peak → Step 3,606 Explosion)
- At Step 1,500 (`lr=7.5e-4`, unbounded gates, T4 `FP16`), the `32.8M` model reached `val_PPL = 67.44` (`Dolly = 52.08`, exact `Calc = 239904`, exact `CodeVM = 1275`).
- Past Step 1,500 on long 512-token FineWeb-Edu docs without frequent `<|endoftext|>` resets, unbounded `wd → 1.0`, `mom → 0.8`, `fg → 1.0`, `fe → 0.85` allowed TTT-MLP fast weights `(W1, W2)` and momentum state `(S, M)` to compound past `FP16` max (`65,504`) before `head_norm`, causing divergence (`67 → 180 → 2405 → NaN`).

### Run 2 Success (`stable_gates=True`, `lr=5.0e-4`, `z_loss=1e-4`, `6,000` Steps = `98.3M` Tokens)
- **Zero NaNs, Zero Rollbacks** across all `6,000` steps (`5.8 hrs`, `~8` Colab compute units, peak `8.4 GB` VRAM).
- **Results** ([metrics JSON](../results_pure_frontier/flagship_titans_ttt_32m_scaled_fineweb_dolly_metrics.json)):
  - FineWeb-Edu PPL: **`38.42`** (10.0× vs prior `384.5`) | Dolly-15k PPL: **`23.32`** (10.8× vs prior `251.9`)
  - 4× Context Extrapolation: `T=512: 36.88 → T=1024: 35.99 → T=2048: 37.30`
  - Weight-space math: **`Orig320 = 96.6%`**, **`ConvMath-OOD-100 = 97.0%`**, **`Spurious = 0/20`**
  - CPU INT8 (`46.6 MB`): `784,219 × 306 = 239971014.` exact, `sum(1..50) = 1275` exact, `13–15 tok/s` pure CPU.
- **Remaining Gap Confirmed by Reverse Ablation**: Pure-greedy loop rate stayed `65.6%` primarily because Run 2 used raw FineWeb-Edu (`1.81 BPC`) + over-tight `fg ≤ 0.985`!

---

## 3. The V2 Native Step-0 Pretraining Recipe (All 4 Fixes Combined)

To keep **Layer-5 `CalcExpert` + `VMExpert` + `Pretrain RSI` 100% native from Step 0** with near-zero English tax:

| # | Culprit | V2 Pretraining-Level Fix | Implementation |
| :-: | :--- | :--- | :--- |
| **1** | Step-0 Expert Tax (`+42.7` PPL) | **Detach router backbone input (`detach_router_input=True`)** so 15-head `router_loss` trains `CalcRouter`/`VMRouter` without disturbing Layers 0–5; shrink Phase 1–2 expert share to **1 Calc + 1 VM (`12.5%` combined -> `87.5%` English!)** | [neural_alu.py](../models/neural_alu.py), [vm_expert.py](../models/vm_expert.py), [pure_rnn_frontier.py](../models/pure_rnn_frontier.py) |
| **2** | RSI Digit Lockups (`-9.3 pts` loops) | Wrap RSI trajectories in strict domain header (`### Program Law:\n`), cap RSI budget to **`≤ 3.1%`** (`n_rsi=1` every 2nd step in Phase 2/3 only) | [train_flagship_30m_titans_ttt.py](../training/train_flagship_30m_titans_ttt.py) |
| **3** | Over-Tight `fg ≤ 0.985` Cap (`+25 pts` loops) | **`gate_mode="long_stable"`**: keep full **FP32 recurrence + FP32 `head_norm` + PaLM `z_loss=1e-4`** (zero FP16 overflow), while raising memory bounds to **`fg ≤ 0.9985`** (~460-token half-life, **10× longer memory**), **`wd ≤ 0.99`**, `fb ≤ 1.80`, `fe ≤ 0.65`, `lr ≤ 0.35`, `mom ≤ 0.65` | [pure_rnn_frontier.py](../models/pure_rnn_frontier.py) |
| **4** | Noisy Web Corpus (`1.81 BPC`) | **Clean Small-LM Textbook + Fact + Chat Corpus**: **`Cosmopedia-v2`** (`middle_school / general / children / high_school`) + **Simple English Wikipedia** (`20231101.simple`) + **`Smol-SmolTalk`** (`### Instruction / ### Response`) on digit-safe `BPE-8192` | [clean_textbook_data.py](../data_utils/clean_textbook_data.py) |

### Gate Mode Compatibility Table (Never Break Saved Checkpoints)
| `stable_gates` | `gate_mode` | Bounds (`fg / fb / fe / lr / wd / mom`) | Recurrence Dtype | Used By |
| :---: | :--- | :--- | :---: | :--- |
| `False` | `"legacy"` | `1.000 / 2.00 / 0.85 / 0.50 / 1.00 / 0.80` | `x.dtype` | Original TinyStories 30M checkpoints |
| `True` | `"legacy"` | `0.985 / 1.50 / 0.50 / 0.25 / 0.95 / 0.50` | `FP32` | Saved Colab `98.3M` FineWeb+Dolly checkpoint |
| `True` | `"long_stable"` | **`0.9985 / 1.80 / 0.65 / 0.35 / 0.99 / 0.65`** | **`FP32`** | **All V2+ scaled runs (recommended default)** |

---

## 3.5 Controlled V2 Verification (`800` Matched Steps = `6.55M` Tokens, Step-0 Experts + Pretrain RSI ACTIVE)

**Script**: [verify_pretrain_v2.py](../experiments/verify_pretrain_v2.py) | **Raw JSON**: [verify_pretrain_v2.json](../results_pure_frontier/verify_pretrain_v2.json)

| Rung | Corpus & Config | Step-0 Experts + RSI | Val PPL (`512`) | `2×` PPL (`1024`) | **BPC ↓** | **Dolly-32 Greedy Loop ↓** | **Dolly-32 GrU4 ↑** | Sampled Loop (`Dolly-32`) | Layer-5 Experts (`800` steps) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`A0_full_unified`** | Old Unified (FineWeb/Dolly, `fg≤0.985`) | ON (old) | `175.84` | `175.78` | `1.9338` | `81.2%` | `32.1%` | `3.1%` | ON (old) |
| **`A2_no_experts`** | Pure LM (FineWeb/Dolly, `fg≤0.985`) | OFF | `125.97` | `126.22` | `1.8090` | `65.6%` | `49.3%` | `0.0%` | OFF |
| **`A2b_orig_gates`** | Pure LM (FineWeb/Dolly, `fg≤1.0`) | OFF | `128.63` | `128.46` | `1.8168` | `40.6%` | `70.1%` | `3.1%` | OFF |
| **`V2a_fixes123_fineweb`** | **Fixes #1–#3 on SAME FineWeb/Dolly** | **ON** | **`156.32`** (`-19.5`) | **`156.05`** | **`1.8898`** | **`62.5%`** (`-18.7 pts`) | **`43.3%`** | **`0.0%`** | `Spur=0/20`, `sum(1..50)=1275` exact (`VM 13.3%`) |
| **`V2b_all4_clean_textbook`** | **ALL 4 Fixes (`Cosmopedia+SimpleWiki+SmolTalk`)** | **ON** | **`86.78`** (**`-89.1`**) | **`94.35`** | **`1.7527`** | **`21.9%`** (**`-59.3 pts`**) | **`79.0%`** (**`+46.9`**) | **`0.0%`** | `Spur=0/20`, `Orig 12.5%`, `VM 23.3%` (`6` RSI laws) |

### Key Verification Takeaways & Post-Run Engineering Polish
1. **Fixes #1–#3 work apples-to-apples (`A0 → V2a`)**: On the exact same FineWeb-Edu + Dolly dataset, keeping Step-0 Experts + Pretrain RSI active cut Val PPL by `-19.5` (`175.84 → 156.32`), cut Greedy Loops by `-18.7 pts` (`81.2% → 62.5%`, beating Pure-LM `A2: 65.6%`), eliminated `"100000000..."` digit lockups (`3/4 → 0/4`), and kept `0/20` spurious execs with `sum(1..50)=1275` already exact at 800 steps.
2. **Adding Fix #4 (`V2b`) is a breakthrough**: With Step-0 Experts + Pretrain RSI still active, Val PPL fell **more than 2×** (`175.84 → 86.78`, Chat PPL `115.80 → 42.92`), BPC dropped to `1.7527` (beating Pure-LM FineWeb `A2: 1.8090`!), and Pure-Greedy Doom-Loop Rate on the **exact same 32 Dolly-15k prompts** plunged from **`81.2% → 21.9%` (`-59.3 pts`!)**, beating even Pure-LM `A2b_orig_gates` (`40.6%`) by nearly half — while also accelerating detached Layer-5 expert learning (`Orig 2.5% → 12.5%`, `VM 13.3% → 23.3%`) because cleaner English representations in Layers 0–5 feed cleaner hidden states to Layer 5!
3. **Two Critical Polish Items Caught From Verbatim Inspection & Fixed Immediately**:
   - **Upstream `smol-smoltalk` Magpie duplication**: Verbatim `V2b` inspection revealed `961` copies of the "snail in a 20-foot well" riddle and `513` copies of the "bat & ball cost $1.10" riddle inside `smol-smoltalk` (`smol-magpie-ultra-short`, ~6% of chats!). Fixed in [clean_textbook_data.py](../data_utils/clean_textbook_data.py) via opening-8-word prompt prefix deduplication (`max 2` per prefix).
   - **Detached Router LR (`2.5×`)**: Because `detach_router_input=True` guarantees exact `0.00` router gradient leakage into Layers 0–5, sparse `1/16` experts converge slower at `1.0×` LR (`router_loss = 2.02` at 800 steps). Bumped `exp_d/exp_nd` router LR to `2.5×` when `detach_router_input=True` in [train_flagship_30m_titans_ttt.py](../training/train_flagship_30m_titans_ttt.py) for faster expert convergence with zero language tax.

---

## 3.6 Full `98.3M`-Token Scaled Comparison (Old Run 2 vs New V2 — Exact Token-Matched)

Both runs trained the exact same `32,788,097`-param Pure-RNN (`Titans-TTT-MLP` + Layer-5 `CalcExpert` + `VMExpert` + Pretrain RSI) for **`6,000` steps = `98,304,000` tokens** (`lr=5.0e-4`) on Colab Tesla T4 (`FP16 + GradScaler`, `0` NaNs, `0` rollbacks):

| Metric (`98.3M` Tokens Exact Match) | Old Run 2 (`FineWeb+Dolly`, `fg≤0.985`) | **New V2 (`Clean Textbook + All 4 Fixes`)** | Delta |
| :--- | :---: | :---: | :---: |
| **Combined Val PPL (`T=512`)** | `36.88` | **`17.42`** | **`2.12×` better** |
| **Vocab-Independent BPC (`T=512`)** | `1.3495` | **`1.1229`** | **`-0.2266` BPC** |
| **`2×` Extrapolation (`T=1024`)** | `35.99` | **`17.40`** | **`2.07×` better** |
| **`4×` Extrapolation (`T=2048`)** | `37.30` (`+0.42` worse) | **`16.21`** (**`-1.21` BETTER!**) | **`2.30×` better** |
| **Prose Val PPL (`T=512`)** | `38.42` | **`21.26`** | **`1.81×` better** |
| **Chat Val PPL (`T=512`)** | `23.32` | **`9.53`** | **`2.45×` better** |
| **Dolly-32 Greedy Loops / U4 (`T=0`)** | `65.6%` / `~50%` | `62.5%` / `51.7%` (`SmolTalk-32: 43.8%`) | Still needs Anti-Doom FTPO + more tokens |
| **Sampled Loops / U4 (`T=0.65`)** | — | `9.4%` / `93.4–95.5%` | Clean prose, factual confabulation at `98M` tok |
| **`CodeVM-OOD-150`** | `36.7%` | **`38.0%`** | **`+1.3 pts`** |
| **`Orig320` / `ConvMath-OOD-100`** | `96.6%` / `97.0%` | `86.6%` / `85.0%` (`Spurious = 0/20`) | Sparse `1/16` tradeoff (exact `784,219×306`, `sum(1..50)`) |
| **Wall Time (`T4`) / CPU INT8 Size** | `348.7m` / `46.6 MB` | **`312.4m` (`-10.4%`) / `46.64 MB` (`15.1 tok/s` CPU)** | Faster + identical size |

**Honest Conclusions for Next Scaling Leap**:
1. `gate_mode="long_stable"` (`fg ≤ 0.9985`) solved long-context decay completely — `4×` extrapolation (`T=2048`) dropped to `16.21` (actually **better** than `T=512`'s `17.42`!).
2. Detached `2.5×` Layer-5 routers + sparse `1/16` experts work cleanly from Step 0 (`CodeVM 38.0%`, `Orig 86.6%`, `Spurious 0/20`, zero backbone gradient interference).
3. **Antidoom FTPO (4 rounds, `19.0 min` on T4, zero extra ref-model VRAM via cached `ref_logits`, frozen Layer-5 experts)** ([antidoom_ftpo.py](../training/antidoom_ftpo.py), [metrics JSON](../results_pure_frontier/flagship_titans_ttt_32m_v2_antidoom_ftpo_metrics.json)):
   - **`Dolly-32` Pure-Greedy (`T=0`) Loops**: **`62.5% → 28.1%`** (`-34.4 pts`, **2.2× lower!**) | **U4**: **`51.7% → 72.2%`** (`+20.5 pts`)
   - **`CleanTextbook-64` Pure-Greedy Loops**: **`37.5% → 20.3%`** (`-17.2 pts`) | **U4**: **`74.8% → 86.9%`** (`+12.1 pts`)
   - **`SmolTalk-32` Pure-Greedy Loops**: **`43.8% → 34.4%`** | **U4**: **`58.3% → 77.8%`** (`+19.5 pts`)
   - **PPL & Experts preserved**: Prose `20.19 → 21.57`, Chat `9.79 → 11.54`, `784,219×306 = 239971014.` exact, `sum(1..50) = 1275` exact, `Spurious = 0/20`.
   - **Native Phase-3 Pretraining Integration**: Wired directly into [train_flagship_30m_titans_ttt.py](../training/train_flagship_30m_titans_ttt.py) (`--antidoom-every 250`, `--antidoom-weight 0.15`, default ON, `0` extra GPU VRAM via cached `ref_logits`).
4. **Remaining Knowledge Frontier**: At `32.8M` params / `98.3M` tokens (`3×` params), repetition is largely tamed, but open-ended factual reliability still requires Chinchilla+ token scaling (`650M–2B+` tokens) and/or larger parameter scale (`60M–125M`).

---

## 3.7 MOHAWK / RADLADS Pure-RNN Distillation + 4 Guaranteed Expert Convergence Invariants

### Breakthrough: `SmolLM2-135M` Attention Transplant + `SmolLM2-1.7B` Top-128 Logit KD (`0` Attention Layers!)
- **Script**: [distill_smollm2_pure_rnn.py](../training/distill_smollm2_pure_rnn.py) | **Metrics**: [flagship_gendelta_155m_smollm2_distill_metrics.json](../results_pure_frontier/flagship_gendelta_155m_smollm2_distill_metrics.json)
- **Architecture**: `183.5M`-param 30-layer 100% Pure Dense `GenDeltaVFirst` RNN (`d=576, H=9, head_dim=64, d_ff=1536, vocab=49,152, rms_norm_eps=1e-5`, **constant `5.01 MB` O(1) state, `0` Attention, `0` KV Cache**, `259 MB` CPU INT8).
- **Results (`115 min` on single Colab L4, `~4.5 CU`)**:
  - Stage 1 (`1,200` steps parallel per-layer alignment): End-to-end Val PPL plunged **`14,070.57 → 7.83`** (`96.37%` cosine match to attention across all 30 layers in `29 min`).
  - Stage 2 (`2,000` steps end-to-end `SmolLM2-1.7B-Instruct` Top-128 KD): **`Val PPL = 7.09`** (`7.56` final), `Spurious = 0/20`, fluent & accurate answers even on typos (*`"bruh whats photosythsis"` → accurate chloroplast/glucose/oxygen explanation*, *`"hi"` → `"Hello! How can I help you today?"`*, *`"whats 24+24"` → `"24 + 24 = 48"`*).

### 4 Pretraining Invariants Preventing Under-Trained Layer-k Experts ([expert_convergence.py](../training/expert_convergence.py))
1. **Fixed Expert Token Floor**: Size Calc/VM batch share from `~6M tokens/expert` (`compute_expert_batch_counts`) rather than a blind ratio.
2. **Automatic Frozen-Backbone Convergence Gate (`router_loss <= 0.10`)**: Runs Layers `0..k-1` under `torch.no_grad()` (~`10×` faster on 30-layer models!), uses sparse supervised-only `lm_head` (`6×` lower VRAM), freezes 100% of language weights (`0.0000` PPL/chat drift), and trains ONLY Layer-`k` experts until `router_loss <= 0.10` and live probes pass.
3. **Native Chat-Template Wrapping (`ChatAwareNALUPacker` / `ChatAwareVMPacker`)**: Wraps ~`35–40%` of Calc & VM traces inside active `ChatML` or `### Instruction:` templates (including casual no-space `"whats 24+24"`, `"whats 784219*306"`, and Python snippets, with 100% unambiguous trigger placement on `<|im_start|>assistant\n`) alongside real chat `MODE_NOP` negatives, plus architectural empty-buffer guards (`prog_len > 0` in `VMExpert`, `val_depth > 0` in `CalcExpert`) so idle experts never collide.
4. **Norm-Free Readout Optimization (`wd = 0.0`, `5×` LR on `read_out_proj`)**: Frozen `SmolLM2`/Llama Layer-29 residual norms spike **`5.4×` higher** at `<|im_start|>assistant\n` (`910–1,032`) than after `Answer:` (`192`). Zero weight decay + `5×` LR lets `read_out_proj` naturally scale up to override `lm_head` on **both** standard prose and ChatML boundaries without touching any backbone weight.

### Verified Frozen-Backbone Layer-28 Polish Results on `183.5M` Distilled Pure RNN ([metrics JSON](../results_pure_frontier/flagship_gendelta_155m_smollm2_distill_experts_metrics.json))
- **Checkpoints**: [FP16](../results_pure_frontier/checkpoints/flagship_gendelta_155m_smollm2_distill_experts_fp16.pt) (`404.5 MB`) | [CPU INT8](../results_pure_frontier/checkpoints/flagship_gendelta_155m_smollm2_distill_experts_int8.pt) (`259.4 MB`, `5.01 MB` O(1) state, `~10–14 tok/s` CPU)
- **Round 1 (`1,200` steps, `21.7m` L4) → Round 2 (`1,600` steps, `wd=0` + `5×` readout LR, `53.5m` L4) → Round 3 Conversational (`750` steps `--calc-only`, `14.1m` L4)**:
  - **Router / Readout Convergence**: `rt_loss: 0.786 → 0.200 (R1) → 0.064 (R2) → 0.031 (R3)`.
  - **Bit-Exact Chat Invariance**: **`True` (`0.0000` drift)** on `"hi"`, `"bruh whats photosythsis"`, and `"What is a black hole?"` (zero spurious fires on ChatML chats).
  - **OOD & Live Conversational CPU INT8 Expert Verification**:
    - **`Orig-80` OOD**: **`96.2%`** (`95.0%` R1 → `93.8%` R2 → **`96.2%`** R3)
    - **`Conv-45` OOD**: **`82.2%`** (`28.9%` R1 → `48.9%` R2 → **`82.2%`** R3, **`+33.3 pts`** once ChatML stopped flushing bare digits on `assistant\n`!)
    - `"What is seven hundred eighty four thousand two hundred nineteen times three hundred six? That would be"` → **`239971014.`** (`STACK_FLUSH`)
    - ChatML `"whats 24+24"` → **`"That's 48."`** (`STACK_FLUSH -> 48`), `"whats 784219*306"` → **`"That would be 239971014."`** (`STACK_FLUSH -> 239971014`) — natural conversational replies with exact Layer-28 math!
  - **Honest Limitations & Permanent Pretrain Guardrails Wired**:
    1. **`VMExpert` requires co-adapted backbone layers**: On a 100% frozen backbone, `VMExpert` plateaued at `21.7%` (and dropped during `--calc-only` R3 since Calc readout shifted), confirming why Step-0 joint pretraining with `compute_expert_batch_counts` + zero-WD high-LR `exp_out` in `train_flagship_30m_titans_ttt.py` & `distill_smollm2_pure_rnn.py` is essential for code VM.
    2. **Prose false triggers (`Spurious: 7/20 → 4/20` on TinyStories, `0` on ChatML)**: Mixing 50/50 ChatML + narrative prose negatives cut TinyStories false fires nearly in half in 14 min and is now enforced inside `frozen_backbone_expert_converge`.
    3. **Hard-wired into all future pretrains**: (a) `<|im_start|>assistant\n` / `### Response:\n` is always `MODE_NOP`, (b) `read_out_proj` & `ctx_out_proj` always get `weight_decay=0.0` + boosted LR (`5×–8×`) from Step 0, (c) empty-buffer guards (`prog_len > 0`, `val_depth > 0`), (d) auto-mixed 50/50 ChatML + prose negatives, and (e) conversational length check inside `probe_experts_live`.
  - **Dice v1 KL-Anchored Metacognitive Upgrade (`flagship_gendelta_155m_dice_{fp16,int8}.pt`, 600 steps T4, `55.1 min`, `kl = 0.0649`)**:
    - Added learned **`SOP_CLEAR` (`INST_TOTAL = 89`)** in [models/neural_alu.py](../models/neural_alu.py) + 6-family self-normalizing data + native **"Dice"** identity ([data_utils/dice_metacog_data.py](../data_utils/dice_metacog_data.py)), permanently wired into both `train_flagship_30m_titans_ttt.py` and `distill_smollm2_pure_rnn.py`.
    - Verified live on CPU INT8 with O(1) persistent state caching in [serve/app.py](../serve/app.py) (`Turn-5 latency: 15.12s -> 2.35s`, flat `~2.4s` across turns!):
      - Identity: `"I'm Dice! I'm a pure RNN assistant with zero attention layers and a built-in exact calculator."` (`0` spurious fires)
      - Self-normalizing `SOP_CLEAR` math: `What's 25*25k -> "25k is 25000, so 25 * 25000 = 625000."`, `whats 15% of 400 -> "15% of 400 is 400 * 15 / 100 = 60."`, `whats 17 squared -> "17 squared is 17 * 17 = 289."`, `how many seconds in 7 hours -> "There are 3600 seconds in an hour, so 7 * 3600 = 25200 seconds."`
      - TinyStories `Spurious: 4/20 -> 2/20` (`0` on ChatML), `Orig-80 = 93.8%`.
    - **Honest Remaining Edge Cases**: (1) Multi-turn `What about 25*25000` echoed `"25 * 25000 ="` without firing `SOP_CLEAR` first, double-pushing onto the user stack (`62500000`), and (2) unfreezing the backbone for 600 steps left `rt = 0.101` (vs `0.031`), dropping `Conv-45` OOD (`82.2% -> 35.6%`) and missing `784219*306` — fixable via a short frozen-backbone Layer-28 polish (`rt -> 0.03`, `0.00` identity/chat drift) or firing `SOP_CLEAR` when an assistant turn echoes an equation.

### 3.8 Design-A Looped Pure-RNN (2D Recurrence: Time × Depth)
- Implemented natively inside [models/pure_rnn_frontier.py](../models/pure_rnn_frontier.py) (`FrontierPureConfig.loop_iters > 1`) and wired into [training/train_flagship_30m_titans_ttt.py](../training/train_flagship_30m_titans_ttt.py):
  - **Architecture**: `Prelude (P layers) -> R × Shared-Weight Core (K layers, independent per-loop recurrent states S[r, k]) -> Coda (C layers, hosting CalcExpert + VMExpert)`.
  - **Stability & Test-Time Scaling**: Bounded-norm gated prelude re-injection `(1 - α) * RMSNorm(x) + α * RMSNorm(x_pre) + step_emb[r]` prevents input forgetting and residual blowup across arbitrary test-time depth `R`. Supports Huginn-style Truncated BPTT (`--loop-bptt`), stochastic training depth (`--loop-stochastic`), Ouro-style intermediate loop supervision (`--loop-deep-sup`), and dev X-ray `model.inspect_loop_trajectory()`.
  - **Verified CPU-only ([tests/test_looped_pure_rnn.py](../tests/test_looped_pure_rnn.py))**: `forward() == step()` parity (`diff < 1e-4`) across all 5 pure-RNN cells, all 3 injection modes, EOS resets, test-time extrapolation `R={1,3,5}`, Full & Truncated BPTT gradients, Coda experts, Logit Lens, and CPU INT8 `generate()`.
  - **Verified Parameter-Matched Colab T4 Showdown (`gendelta_vfirst`, Clean Textbook+SimpleWiki+SmolTalk, `26.2M` tokens each, identical seed & batch)**:
    - **Unlooped Baseline (`R=1`, `8L`, `36.73M` trainable, `1.19 MB` state, `49.8 min`)**: Combined T=512 PPL = **`37.39`** (`1.4229` BPC), `4×` T=2048 = **`35.81`**, Prose = **`45.74`**, Chat = **`19.90`**, `Spurious = 1/20`.
    - **Design-A Looped (`R=3`, `2P + 3×4K + 2C = 16` eff L, `36.60M` trainable — `125K` FEWER weights!, `2.38 MB` state, `80.0 min`, `--loop-stochastic --loop-deep-sup 0.15`)**: Combined T=512 PPL = **`34.67`** (**`-2.72` PPL / `-7.3%`**, `1.3933` BPC), `4×` T=2048 = **`32.88`** (**`-2.93` PPL / `-8.2%`**), Prose = **`42.24`**, Chat = **`18.43`**, `Spurious = 2/20`.
    - **Sample Efficiency**: Beat Baseline's final step-1600 PPL (`38.63`) by **step 1,200 (`38.32`)** — **25% fewer training tokens** with fewer parameters!
    - **Zero-Retraining Test-Time Depth Scaling (`R=1..5`, 24-batch)**: `R=1` (`8L`, `1.19 MB`) = **`35.83`** (already beats 8L baseline at identical inference FLOPs!) → `R=2` (`12L`) = **`34.23`** → `R=3` (`16L`) = **`34.03`** → `R=4` (`20L`) = **`34.17`** → OOD `R=5` (`24L`, unseen in training!) = **`34.46`** (bounded norm, zero divergence!).
    - **Dev X-Ray Fixed-Point Convergence (CPU INT8 `showdown_looped_design_a_r3_int8.pt`)**: `dRMS` contracts monotonically across loops (`0.800 → 0.615 → 0.160 → 0.103`), entropy drops monotonically (`6.128 → 6.093 → 6.022 → 6.001 → 5.814`), native Step-0 Dice identity (`"I'm Dice, a pure-RNN AI assistant with a built-in exact calculator."`) and Coda `CalcExpert` (`784 × 306 = 239904.`) both exact!

### 3.9 `DiceRNN-vNext`: Iso-FLOP Training Optimization Stack (`Design-A Looped` + `DeepSeek-V3 SparseMoE` + `HybridMuonAdamW` + `MTP` + `Chunked CE`)
- **Modules**: [models/sparse_moe.py](../models/sparse_moe.py), [training/optim_stack.py](../training/optim_stack.py), [models/chunked_gendelta.py](../models/chunked_gendelta.py), [tests/test_optim_stack.py](../tests/test_optim_stack.py)
- **L4 GPU Kernel & Memory Micro-Benchmark** ([gpu_optim_microbench.json](../results_pure_frontier/gpu_optim_microbench.json)):
  - **Custom C++ `gendelta_hip` vs Eager Python Chunked WY**: `gendelta_hip` (`6.78 ms/call`, `180.8 MB`) is **`4.4×` faster** than eager PyTorch `chunked_gendelta_wy` (`29.59 ms` @ `C=32`, `50.92 ms` @ `C=16`). Auto-defaulted to native `gendelta_hip` (`--chunked-wy` kept as research option).
  - **`chunked_linear_ce_zloss` VRAM Savings**: **`3.34×` lower peak VRAM** at `V=8,192` (`668.3 → 200.3 MB`) and **`3.63×` lower** at `V=49,152` (`3,920.3 → 1,080.3 MB`, saving `2.84 GB`/microbatch with `< 1e-5` exact forward/backward parity).
- **Controlled 3-Way Iso-FLOP Showdown (`1,600` Steps = `26.2M` Tokens, Identical Corpus & Seed `42`, `gendelta_vfirst`)**:

| Architecture (`26.2M` Tokens, `~36.6M` Active Params/Tok) | Total / Active Params | Combined PPL (`T=512`) ↓ | BPC ↓ | `4×` PPL (`T=2048`) ↓ | Prose PPL ↓ | Chat PPL ↓ | Tokens to Beat Baseline Final (`38.63`) | Spurious |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Unlooped Dense Baseline (`R=1`, `8L`, AdamW)** | `36.73M / 36.73M` | `37.39` | `1.4229` | `35.81` | `45.74` | `19.90` | `26.2M` (`1.00×`) | `1/20` |
| **2. Design-A Looped Dense (`R=3`, `16` eff L, AdamW)** | `36.60M / 36.60M` | `34.67` (`-7.3%`) | `1.3933` | `32.88` | `42.24` | `18.43` | `19.7M` (`1.33×`) | `2/20` |
| **3. `DiceRNN-vNext` (Looped `R=3` + `1s+8r` Top-2 SparseMoE + Muon + MTP)** | `66.21M / 36.63M` | **`28.70` (`-23.2%`)** | **`1.3191`** | **`26.96` (`-24.7%`)** | **`35.38`** | **`14.96` (`-24.8%`)** | **`~15.3M` (`1.71×`)** | **`1/20`** |

- **Raw Metrics**: [showdown_vnext_looped_moe_muon_mtp_metrics.json](../results_pure_frontier/showdown_vnext_looped_moe_muon_mtp_metrics.json) (`59.2 min` on Colab L4, `14.87 GB` peak VRAM, `2.83 CU`):
  - **Zero-Retraining Test-Time Depth Scaling (`R=1..5`, 24-batch)**: `R=1` (`8L`, `1.19 MB` state) = **`29.80`** (crushes 8L baseline `37.39` by `-7.59` PPL at identical inference FLOPs!) → `R=2` (`12L`) = **`28.31`** → `R=3` (`16L`) = **`28.18`** → `R=4` (`20L`) = **`28.23`** → OOD `R=5` (`24L`, unseen in training) = **`28.33`**.
  - **Aux-Loss-Free MoE Load Balance**: Learned `router_bias` stayed tightly bounded across all 8 layers (`[-0.16, +0.14]`), zero expert collapse.
  - **Step-0 Native Experts at 1,600 Steps**: `Calc-OOD-160 = 50.6%` (`81/160` across all 8 ID+OOD buckets), `CodeVM-OOD-60 = 25.0%`, `Spurious = 1/20`.
  - **Live CPU INT8 Verification** (`showdown_vnext_looped_moe_muon_mtp_int8.pt`, **`77.98 MB`**):
    - **`R=1` (`8L`)**: **`31.4 – 33.5 tok/s`** pure CPU (`What is 25 * 25k?` → `"25k is 25000, so 25 * 25000 = 625000."` exact; `784 * 306` → `306` miss at 1 loop).
    - **`R=3` (`16` eff L)**: **`16.3 – 19.1 tok/s`** pure CPU (`784 * 306? Answer:` → **`239904`** exact once given 3 loops of depth thinking!).
  - **Honest Bottleneck Identified for Phase 2**: Despite `1.71×` sample efficiency, L4 wall-clock throughput was throttled to **`7.8K tok/s`** due to `SparseMoEFFN`'s 8-expert Python loop + `torch.where` (`nonzero()`) syncs, eager per-op cell overhead, and low-occupancy `gendelta_bwd_kernel` (`64` threads/block).

### 3.10 Phase-2 Throughput & Kernel Engineering (`Batched MoE` + `2D Row-Tiled GenDelta` + `In-Place Compile` + `Huginn TBPTT`)
- **Modules**: [models/sparse_moe.py](../models/sparse_moe.py) (`_forward_grouped_mm` SM80+ BF16 & universal vectorized `_forward_bmm`), [training/optim_stack.py](../training/optim_stack.py) (shape-batched Tensor-Core NS5 + `_foreach_*` AdamW + sync-free `chunked_linear_ce_zloss` / `MTPHead` + `wsd_lr` + `--hard-token-alpha`), [hip_kernels/frontier_pure_hip.py](../hip_kernels/frontier_pure_hip.py) (2D row-tiled `gendelta_hip`, default `TY=2`, `@torch.compiler.disable` across all 6 C++ kernels), [training/train_flagship_30m_titans_ttt.py](../training/train_flagship_30m_titans_ttt.py) (`--compile blocks`, `--lr-schedule wsd`, `--hard-token-alpha`).
- **Verified GPU Micro-Benchmarks on Tesla T4 (`16,384 tok/step`, `R=3 -> 16 eff L`, `66.2M/36.6M` SparseMoE + Muon + MTP + Ouro DeepSup)** ([bench 1](../results_pure_frontier/gpu_phase2_throughput_bench.json), [bench 2](../results_pure_frontier/gpu_phase2_gendelta_tiled_bench.json)):
  - **Isolated `SparseMoEFFN` (`N=8,192`, `1s+8r top-2`)**: `loop = 16.11 ms` → `bmm = 13.09 ms` (**`1.23×` faster**, bit-exact `rel_y = 1.05e-5` on FP16, `4.47e-8` on FP32 CPU).
  - **Isolated 2D Row-Tiled `gendelta_hip` (`B=16, H=8, T=512, DH=64`)**: `TY=1` (`19.06 ms` bwd / `20.63 ms` tot) → **`TY=2` (`16.30 ms` bwd / `17.86 ms` tot, `1.17×` faster bwd)** with **`2.98e-7` forward & `7.15e-7` max gradient parity** across `DH={32, 64}` and multi-EOS resets (`TY=4/8` verified at `<7.2e-7`, `TY=2` fastest on T4 due to fewer barriers).
  - **End-to-End `DiceRNN-vNext` Training Throughput on Cheap Tesla T4 (`1.5 CU/hr`)**:

| Config (`DiceRNN-vNext`, `66.2M / 36.6M` Active, `R=3` = `16` Eff L) | T4 `tok/s` ↑ | `ms/step` (`fwd / ce / bwd / opt`) | Peak VRAM ↓ | Speedup vs Phase-1 |
| :--- | :---: | :---: | :---: | :---: |
| **Phase-1 Baseline (`TY=1`, loop MoE, eager, full BPTT)** | `6,060` | `2,704` (`537 / 81 / 1,834 / 274`) | `12.29 GB` | `1.00×` |
| **Phase-2 Full-BPTT (`TY=4`, batched MoE, `--compile blocks`)** | `6,745` | `2,429` (`447 / 83 / 1,632 / 288`) | `11.04 GB` (`-1.25 GB`) | `1.11×` |
| **Phase-2 + Huginn TBPTT (`TY=2`, batched MoE, `--compile blocks`, `--loop-bptt 2`)** | **`7,913`** | **`2,071`** (`461 / 69 / 1,256 / 295`) | **`9.57 GB` (`-2.72 GB`)** | **`1.31×`** |

- **Net Effective Intelligence-per-Compute Multiplier**: Combining Phase-1 sample efficiency (**`1.71×` fewer tokens** to beat Baseline) with Phase-2 T4 throughput (**`1.31×` faster wall-clock** at `-2.72 GB` less VRAM) yields **`2.24×` less total GPU time** on T4 — and runs **faster on a `1.5 CU/hr` T4 (`7,913 tok/s`) than Phase-1 ran on a `4.8 CU/hr` L4 (`7,750 tok/s`)**, a **`>5×` cost reduction per unit of perplexity!**

### 3.11 Phase-3 Turbo & Phase-3B Max-Speed (`11,538 tok/s` on Tesla T4 — `>2.1×` Speedup, `-4.2 GB` VRAM!)
- **Engineering Breakthroughs** ([frontier_pure_hip.py](../hip_kernels/frontier_pure_hip.py), [sparse_moe.py](../models/sparse_moe.py), [pure_rnn_frontier.py](../models/pure_rnn_frontier.py), [optim_stack.py](../training/optim_stack.py)):
  1. **Zero-DRAM-Scratch Shared-Memory `gendelta_hip` (`sram_bf16`, `TY=2`, `CKPT_STRIDE=4`)**: Keeps `s = L-1` live in registers, `s = 0` in `s_ckpt`, and ONLY `2` intermediate slots (`16 KiB` BF16 / `32 KiB` FP32) in on-chip Shared Memory — eliminating **`2.15 GB/call`** of global DRAM `s_scratch` traffic, cutting forward replay `25%`, removing 1 `__syncthreads()`/timestep, and interleaving 4-way warp shuffles (`wave32_sum4`). Verified across `DH={32,64}` and all trailing lengths `L={1,2,3,4}` (`sram_fp32` max grad err `0.00e+00 / 1.00e-06`; `sram_bf16` bit-exact FP32 forward `<1e-5`, rel grad err `1.70e-3`, **`1.51×` faster bwd: `21.33 → 14.12 ms`**!).
  2. **FP32-Normalized Tensor-Core Batched Muon NS5**: Normalizes 2D updates to unit Frobenius norm in FP32 before running 5-step `bmm` Newton-Schulz on FP16 (T4 SM75) / BF16 (SM80+/ROCm) Tensor Cores (`rel_err = 2.96e-3`, zero overflow at `50×` grad scale) — **`3.22×` faster `HybridMuonAdamW.step()` (`303.9 → 94.3 ms`)**!
  3. **Fused `Q/K/A/V/G` GEMM + Zero-Break Inductor `Conv4+SiLU`**: Collapses 5 cell projections into 1 GEMM (`5×` less input-read traffic, zero `state_dict` change) and removes all 4 per-layer conv graph breaks under `--compile blocks` — **`1.54×` faster `GenDeltaVFirstCell` (`44.55 → 28.85 ms`)**!
  4. **Dynamic Inductor-Compiled `SparseMoEFFN` (`compile(dynamic=True)` + `out.index_add` + coarse 64-tok cap)**: **`1.73×` faster isolated `SparseMoEFFN` (`16.11 → 9.29 ms`)**!
- **Verified End-to-End Tesla T4 Progression (`16,384 tok/step`, `R=3 → 16` Eff L, `66.2M / 36.6M` SparseMoE + Muon + MTP + DeepSup)** ([Phase-3 JSON](../results_pure_frontier/gpu_phase3_turbo_bench.json), [Phase-3B JSON](../results_pure_frontier/gpu_phase3b_maxspeed_bench.json)):

| Optimization Stage (Tesla T4, `16,384 tok/step`) | T4 `tok/s` ↑ | `ms/step` (`fwd / ce / bwd / opt`) | Peak VRAM ↓ | Speedup vs Phase-1 | Est. `26.2M` tok Time (T4) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Phase-1 Baseline** (`dram TY=1`, loop MoE, FP32 Muon, eager) | `5,412 – 6,060` | `2,704 – 3,028` (`584 / 85 / 1,992 / 313`) | `12.29 GB` | `1.00×` | `~72–81 min` |
| **Phase-2** (`dram TY=2`, bmm MoE, compile blocks, `TBPTT=2`) | `7,913` | `2,071` (`461 / 69 / 1,256 / 295`) | `9.57 GB` | `1.31× – 1.46×` | `~55 min` |
| **Phase-3B `Full BPTT`** (`sram_bf16 TY=2`, dyn-MoE, Fused QKAVG+Conv4, TC Muon) | **`9,415`** | **`1,740`** (`352 / 81 / 1,211 / 101`) | **`10.37 GB`** | **`1.55× – 1.74×`** | **`~46.4 min`** |
| **Phase-3B `TBPTT=2`** (`loop_bptt=2`, `ce_ckpt=True`) | **`11,351`** | **`1,443`** (`349 / 66 / 932 / 105`) | **`8.11 GB`** | **`1.87× – 2.10×`** | **`~38.5 min`** |
| **Phase-3B `TBPTT=2` + Auto CE** (`ce_ckpt=False` for `V≤8192`) | **`11,538`** | **`1,420`** (`348 / 66 / 902 / 104`) | **`9.39 GB`** | **`1.90× – 2.13×`** | **`~37.9 min`** |

- **Bottom-Line Impact**: Even at **100% Full BPTT (`9,415 tok/s`)**, `DiceRNN-vNext` (16 effective layers + 8-expert SparseMoE + Muon + MTP) now trains **faster on a cheap `1.5 CU/hr` T4 than the old unlooped 8L dense baseline (`8,770 tok/s`)** and **`1.49×` faster on T4 (`11,538 tok/s` w/ TBPTT) than Phase-1 ran on a `4.8 CU/hr` L4 (`7,750 tok/s`)** — cutting Colab Compute Unit cost by **`~3×`** (`2.83 CU → 0.95–1.16 CU` per `26.2M` tokens) while delivering **`-23.2%` lower PPL (`28.70` vs `37.39`)**!

### 3.12 Verified End-to-End 4-Way Iso-FLOP Breakthrough: `DiceRNN-vNext2` on Tesla T4 (`24.98` PPL in `53.9 min` / `1.36 CU`!)
- **Raw Metrics**: [showdown_vnext2_t4_turbo_metrics.json](../results_pure_frontier/showdown_vnext2_t4_turbo_metrics.json) (`1,600` steps = `26.2M` tokens, identical `clean_textbook` corpus, seed `42`, `66.21M` total / `36.63M` active params, `--lr 6.0e-4 --lr-schedule wsd --wsd-decay-frac 0.20 --hard-token-alpha 0.15 --loop-bptt 2 --compile blocks --optimizer muon --muon-lr-mult 2.5 --mtp-weight 0.25 --chunked-ce`).
- **4-Way Controlled Iso-FLOP Showdown (`26.2M` Tokens, `~36.6M` Active Params/Tok)**:

| Model (`26.2M` Tokens, Identical Corpus & Seed `42`) | Hardware / Time / Cost | Peak VRAM | Combined PPL (`T=512`) ↓ | BPC ↓ | `4×` PPL (`T=2048`) ↓ | Prose ↓ | Chat ↓ | Calc-160 / VM-60 | Spurious |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Unlooped 8L Dense Baseline (AdamW)** | T4 · `49.8m` · `~1.25 CU` | `3.72 GB` | `37.39` | `1.4229` | `35.81` | `45.74` | `19.90` | — | `1/20` |
| **2. Design-A Looped Dense (`R=3`, AdamW)** | T4 · `80.0m` · `~2.00 CU` | `8.01 GB` | `34.67` (`-7.3%`) | `1.3933` | `32.88` | `42.24` | `18.43` | — | `2/20` |
| **3. Phase-1 `DiceRNN-vNext` (Cosine, Full BPTT)** | L4 · `59.2m` · `2.83 CU` | `14.87 GB` | `28.70` (`-23.2%`) | `1.3191` | `26.96` | `35.38` | `14.96` | `50.6%` / `25.0%` | `1/20` |
| **4. Phase-3B `DiceRNN-vNext2` (`sram_bf16`, `TBPTT=2`, `WSD`, `hard_a=0.15`, `compile`)** | **T4 · `53.9m` · `1.36 CU`** | **`10.08 GB`** | **`24.98` (`-33.2%`)** | **`1.2645`** | **`23.45` (`-34.5%`)** | **`30.99`** | **`12.90` (`-35.2%`)** | **`53.8%` / `30.0%`** | **`0/20`** |

- **Key Scientific Findings**:
  1. **Zero Quality Loss from `TBPTT=2` + `sram_bf16` + Tensor-Core FP16 Muon — Huge Net Win from `WSD` + `hard-token-alpha=0.15`!** During the final 20% `1-sqrt` WSD cooldown (`step 1,280 → 1,600`), rolling Val PPL plunged from `34.43 → 25.74` (full 48-batch **`24.98` PPL**, **`-3.72` PPL / `-13.0%` BETTER than Phase-1 `DiceRNN-vNext`**, and **`-12.41` PPL / `-33.2%` BETTER than Baseline**!).
  2. **Cheaper, Faster, AND Smarter Than L4**: Ran at **`8,800 – 9,142 tok/s`** steady-state on a cheap `1.5 CU/hr` Tesla T4 — finishing **`5.3 min` faster**, using **`2.08×` fewer Colab Compute Units (`1.36` vs `2.83 CU`)**, **`-4.79 GB` less VRAM (`10.08` vs `14.87 GB`)**, and winning every single metric (Prose, Chat, 4× Extrap, Calc-OOD `+3.2 pts`, CodeVM-OOD `+5.0 pts`, Spurious `0/20`!).
  3. **Test-Time Depth Scaling (`R=1..5`, 24-batch)**: `R=1` (`8L`, `1.19 MB`) = **`25.94`** (crushes Phase-1 16L `28.70` and Baseline 8L `37.39`!) → `R=2` (`12L`) = **`24.51`** → `R=3` (`16L`) = **`24.43`** → `R=4` (`20L`) = **`24.43`** → OOD `R=5` (`24L`, unseen in training) = **`24.48`**.
  4. **Tighter Aux-Loss-Free MoE Load Balance**: `router_bias ∈ [-0.066, +0.104]` across all 8 layers.

### 3.13 Dice v2: `595.2M` Pure-RNN Conversational Flagship (`Qwen2.5-0.5B` MOHAWK → `3B` KD + Per-Channel INT8 + QARC)
- **Trainer & Metrics**: [train_dice_v2_pure_rnn.py](../training/train_dice_v2_pure_rnn.py) | [dice_v2_qwen25_05b_pure_rnn_metrics.json](../results_pure_frontier/dice_v2_qwen25_05b_pure_rnn_metrics.json) | [dice_v2_live_cpu_audit.json](../results_pure_frontier/dice_v2_live_cpu_audit.json)
- **Architecture**: `595.2M` params (`L=24, d=896, H=14, DH=64, d_ff=4864, V=151,936, qkv_bias=True, rms_norm_eps=1e-6`, `GenDeltaVFirstCell` + `v_first`), **`0` Attention Layers**, **`0` KV Cache**, **`6.23 MB` constant O(1) recurrent state**, Layer-22 weight-space `CalcExpert` (`24`-digit `Base10LinearALU` + `CalcRouter`), single-digit BPE tokenization (`0..9` = IDs `15..24`).
- **4.5-Stage Training Pipeline (`13.37` Colab CU total on NVIDIA L4)**:
  1. **Stage 1 (MOHAWK Parallel Alignment, 1,200 steps, 29.2m, `HybridMuonAdamW` + `WSD` + `sram_bf16` `gendelta_hip`)**: Transplants `Qwen/Qwen2.5-0.5B-Instruct` FFN/emb/norm/`qkv_bias` into 24 Pure-RNN blocks (`g_proj` `std=0.01`, `head_norm=0.25`) → `cos = 0.9666`, `rel_mse = 0.0659`, End-to-End Val PPL = **`10.08`**.
  2. **Stage 2 (End-to-End `Qwen/Qwen2.5-3B-Instruct` Chunked Top-128 Soft-Logit KD, 1,200 steps, 68.7m, per-block `grad_checkpointing=True`)**: Switching from `HybridMuonAdamW` (whose `0.2 * sqrt(d_ff)` RMS scaling overheated pretrained FFNs: `10.08 → 10.98`) to **gentle fused `AdamW`** (`1.2e-4` cells / `3e-5` FFNs / `1.8e-5` emb, cosine decay) dropped Val PPL monotonically `10.08 → 8.45 → 8.32 → 7.99 → 7.82 →` **`7.65`**.
  3. **Stage 2.5 (Gentle High-EQ Assistant-Only Polish, 180 steps, `lr=2.5e-5`, 5.7m)**: Drops Val PPL further **`7.65 → 7.47`** with natural multi-turn casual/philosophical/ELI10/coding conversational tone and zero identity spam.
  4. **Stage 3 (Safe Auto-Revert Anti-Doom FTPO)**: Enforces `len(pool) >= 16` + automatic pre-FTPO rollback guard so sparse-pool steps cannot collapse greedy diversity.
  5. **Stage 4 (100% Frozen-Backbone Layer-22 `CalcExpert` Convergence, 1,400 steps, 26.8m)**: Freezes 100% of language weights (`ChatDrift = 0.0000: True`), converging `CalcExpert` to `rt = 0.029`, **`Orig-80 = 98.8%`**, **`Conv-45 = 91.1%`**, `Val PPL = 7.81`, with explicit `sqrt`/float/identity `MODE_NOP` negatives.
- **Three Post-Training CPU INT8 Engineering Breakthroughs (`0%` Local GPU, `0` Colab CU)**:
  1. **Per-Channel Symmetric Dynamic INT8 (`frontier_pure_rnn_calcexpert_int8_pc`, `707.6 MB` compact disk via shared FP16 `tok_emb`/`lm_head`)**: `Qwen2.5-0.5B` contains up to `37.9×` weight outliers (`w_gate_up`, `w_down`, `q_proj`, `v_proj`). Switching from PyTorch's default Per-Tensor Dynamic INT8 (`56.5%` Top-1 FP32 match, `KL = 2.371`, garbled multilingual glitches) to **Per-Channel Dynamic INT8** jumped Top-1 FP32 match from **`56.5% → 95.7%` (`3.8×` lower KL = `0.628`)** at identical CPU speed (`~5–10 tok/s`).
  2. **Quantization-Aware Layer-22 `CalcRouter` + `read_out_proj` Calibration (QARC v2)**: Freezing 100% of INT8 language weights (`0.0000` chat drift), harvests exact `B=1` `step()` Per-Channel INT8 `h_ffn[22]` states across single-turn + multi-turn math & prose NOPs, calibrates only `ce.router` (`263K` FP32 params, L2-anchored) and `ce.read_out_proj[:, :10]` (`8,960` FP32 params, `bias=False` → literal `0.0000` non-math drift). Lifts worst-digit INT8 Layer-23 margin (`SYM_0`) from **`-4.80 → +6.88`** (`SYM_4`: `+0.21 → +8.11`), cuts prose spurious triggers (`10/20 → 1–3/20`), and nails exact 9-digit CPU INT8 multiplication (`784219*306 = 239971014`, `98765*4321 = 426763565`, `15% of 400 = 60`, `17^2 = 289`, `24+24 = 48`, `sqrt(17) ≈ 4.123 [0 spurious]`).
  3. **RMS-Equivariant Expert Readout Scaling (`FrontierPureBlock._rms_match_expert_out`)**: Discovered Qwen2.5's single-channel Massive Activation spike (`max = 478.5`, `norm = 491.4`) crushed fixed-norm `read_out_proj` (`norm = 33`) by `5.1×` inside `norm_f` on multi-turn readout. Scaling active expert output by `(x_rms / 3.2).clamp(1.0, 8.0)` (`1.0000` on normal tokens, `0.0000` when idle, `0.00e+00` forward/step parity) eliminates readout token corruption completely!

---

## 4. Dual-Backend GPU Kernel Engineering Notes (ROCm HIP + NVIDIA CUDA)

All 6 custom C++ kernels (`kda_deltanet_hip`, `gendelta_hip`, `titans_momentum_hip`, `ttt_mlp_hip`, `fused_rmsnorm_hip`, `fused_conv4_silu_hip`) run natively on **both** AMD ROCm (`hiprtc`) and NVIDIA CUDA (`nvrtc`) via [hip_runtime.py](../hip_kernels/hip_runtime.py):

1. **Autograd Worker Thread Context (`CUDA_ERROR_INVALID_CONTEXT = 201`)**: PyTorch C++ backward worker threads may not have `CUcontext` bound. `HIPRuntime.launch()` automatically binds the captured primary `CUcontext` via `cuCtxSetCurrent`.
2. **Dynamic Shared Memory (`> 48 KiB`)**: `ttt_mlp_hip` uses `49.9–50.2 KiB` (`DH=64, C=32`, bank-conflict-free `SP=65`). Converted to `extern __shared__ float smem[]` with automatic `cuFuncSetAttribute(..., CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)` opt-in (fits T4 `64 KiB`, L4 `99 KiB`, A100 `164 KiB`, RDNA 4 `64 KiB`).
3. **Tesla T4 FP16 vs Emulated BF16**: PyTorch 2.x returns `is_bf16_supported() == True` on T4 (`sm_75`) via slow software emulation (`4,420 tok/s`). Always check `is_bf16_supported(including_emulation=False)` on NVIDIA CUDA so T4 uses native FP16 Tensor Cores + `GradScaler` (**`6,294 tok/s`, +42% speedup**).
4. **Colab CLI Pitfalls (VRAM & Idle-Reaper)**:
   - Persistent Jupyter kernels keep VRAM allocated across `colab exec` calls — never import `torch` in the parent kernel before spawning a training subprocess (detect VRAM via `nvidia-smi`), or call `colab restart-kernel -s <name>`.
   - **Never run training detached (`nohup`) under an idle Jupyter kernel on G4/A100/L4**: Colab reaps idle GPU kernels after ~20 min (`404/401`). Always run training foreground via `colab exec -s <name> --timeout 14400 -f <runner.py>` (streaming stdout live so the kernel stays `BUSY` continuously) + mount Google Drive (`colab drivemount`) for rolling checkpoint sync (`--backup-dir`).
   - Always call `colab stop -s <name>` immediately after downloading final artifacts.

---

## 5. Quick Reference Commands

```bash
# 1. Verify all 6 native GPU kernels (ROCm HIP or NVIDIA CUDA NVRTC)
python tests/test_gpu_kernels.py

# 2. Prepare Clean Textbook + SimpleWiki + Smol-SmolTalk corpus (180 MB local / 600-1000 MB Colab)
python data_utils/clean_textbook_data.py --scale-mb 180

# 3. Train V2 Unified Step-0 Multi-Expert + Pretrain RSI (all 4 fixes ON)
python training/train_flagship_30m_titans_ttt.py \
  --corpus clean_textbook --fineweb-mb 180 \
  --steps 6000 --batch-size 16 --grad-accum 2 --lr 5.0e-4 \
  --save-prefix flagship_titans_ttt_32m_v2_textbook

# 4. Run live CPU INT8 generation
python generate.py --checkpoint results_pure_frontier/checkpoints/<ckpt>_int8.pt \
  --device cpu --temperature 0.65 --tokens 140 \
  --prompt "### Instruction:\nExplain how photosynthesis works in simple terms.\n\n### Response:\n"
```
