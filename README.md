# Dice Pure-RNN (`595.2M` Pure Dense RNN · 0 Attention · 0 KV Cache · CPU INT8) + Custom HIP/CUDA Kernels

A standalone **100% pure dense Recurrent Neural Network** research lab & conversational assistant (**zero Transformer self-attention layers, zero KV cache, constant $O(1)$ recurrent state**) featuring a **weight-space `CalcExpert`** (compiled 24-digit `Base10LinearALU` inside the residual stream — zero external calculator tools) and **6 hand-written native GPU kernels** compiled via `hiprtc` (AMD RDNA 4 `gfx1200`) / `nvrtc` (NVIDIA CUDA).

## 0. Flagship Conversational Assistant: Dice v2 (`595.2M` Pure-RNN, CPU Per-Channel INT8)

* **Architecture** ([models/pure_rnn_frontier.py](models/pure_rnn_frontier.py), [training/train_dice_v2_pure_rnn.py](training/train_dice_v2_pure_rnn.py)): `595.2M` params (`24L, d=896, H=14, DH=64, d_ff=4864, V=151,936`, `GenDeltaVFirstCell` + `qkv_bias`), **`0` Attention Layers**, **`0` KV Cache**, **`6.23 MB` constant $O(1)$ recurrent state**, Layer-22 weight-space `CalcExpert`.
* **Training & Quantization** ([metrics](results_pure_frontier/dice_v2_qwen25_05b_pure_rnn_metrics.json), [live CPU audit](results_pure_frontier/dice_v2_live_cpu_audit.json)):
  * **MOHAWK Stage 1** (`Qwen2.5-0.5B-Instruct` → Pure-RNN, `cos=0.9666`, Val PPL `10.08`) → **Stage 2** (`Qwen2.5-3B-Instruct` Chunked Top-128 KD, gentle fused AdamW, Val PPL `7.65`) → **Stage 2.5** (High-EQ Conversational Polish, Val PPL **`7.47`**) → **Stage 4** (100% Frozen-Backbone Layer-22 `CalcExpert`, **`ChatDrift = 0.0000`**, **`Orig-80 = 98.8%`**, **`Conv-45 = 91.1%`**).
  * **Per-Channel Symmetric Dynamic INT8 + QARC v2 + RMS-Equivariant Readout** (`707.6 MB` disk checkpoint, **`0%` GPU**, **`95.7%` Top-1 FP32 match** vs `56.5%` per-tensor): fluent multi-turn conversation (casual slang, philosophical Q&A, ELI10 science, Python coding) + exact weight-space arithmetic (`784219*306 = 239971014`, `98765*4321 = 426763565`, `15% of 400 = 60`, `17^2 = 289`, while keeping `sqrt(17) ≈ 4.123` strictly `MODE_NOP`).
* **Launch Live CPU-Only Streaming Web UI & OpenAI API** ([serve/app.py](serve/app.py)):
  ```powershell
  $env:CUDA_VISIBLE_DEVICES=""
  .venv-rocm\Scripts\python.exe serve/app.py --port 7860
  # Open http://127.0.0.1:7860 (0% GPU load, 6.23 MB O(1) state!)
  ```

## 1. 5-Architecture Pure-RNN Frontier Showdown (`pure_rnn_frontier.py`)

All five 100% pure-RNN architectures share the exact same Pre-Norm (`FusedRMSNormHIP`), SwiGLU FFN, document-isolated `Conv1d(k=4)` (`fused_conv4_silu_hip`), and tied softmax head — strictly parameter-matched to **`14.11M ± 0.12%`** dense parameters (`~915K` for memory stress tests) on identical seeds and batch streams:

| Architecture | Recurrence Mechanism | O(1) State (14M) | MQAR-Edit 1× / 2× | 4-Needle Passkey 1× / 2× | TinyStories Val PPL (1× / 2× / 4×) | Val BPC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **KDA-DeltaNet** *(Baseline)* | Coupled vector-decay delta (`kda_deltanet_hip`) | `657 KB` | `96.2%` / `88.1%` | `24.3%` / `23.7%` | `8.19` / `8.22` / `7.98` | `0.761` |
| **GenDelta + `v_first`** | Residual-decoupled erase/write (`gendelta_hip`) + layer-0 `v_first` | `684 KB` | `87.2%` / `79.3%` | `2.9%` / `2.4%` | `8.12` / `8.13` / `7.92` | `0.758` |
| **Titans Momentum + `v_first`** | 2nd-order surprise momentum $(S_t, M_t)$ (`titans_momentum_hip`) + `v_first` | `1,233 KB` | `59.3%` / `51.9%` | **`100.0%` / `100.0%`** | `8.19` / `8.20` / `7.97` | `0.762` |
| **TTT-MLP + `v_first`** | Nonlinear 2-layer SiLU MLP memory (`ttt_mlp_hip`) + fast delta + `v_first` | `2,961 KB` | **`99.7%` / `95.9%`** | `5.2%` / `4.5%` | `7.90` / `7.92` / `7.71` | `0.748` |
| **Titans-TTT-MLP** *(LM Champion)* | Fast 2nd-order Titans-Momentum + deep fused `ttt_mlp_hip` + dynamic token router + `v_first` | `3,537 KB` | `37.9%` / `32.4%` | `52.5%` / `52.1%` | **`7.85` / `7.86` / `7.66`** | **`0.746`** |

### Key Scientific Findings
* **`Titans-TTT-MLP` sets the best real language modeling perplexity across all context lengths**: Beats `KDA` by **`-0.34 PPL`** (`7.85` vs `8.19`) on `T=512`, **`-0.36 PPL`** at `2× T=1024` (`7.86` vs `8.22`), and **`-0.32 PPL`** at `4× T=2048` (`7.66` vs `7.98`), while boosting `TTT-MLP`'s 4-Needle Passkey recall by **`10.1×`** (`5.2% -> 52.5%`).
* **Momentum vs. Rapid Overwrite Physics**: 2nd-order surprise momentum $M_t$ excels when consecutive tokens reinforce one memory item (`Titans-Momentum` hits **`100.0%`** 1× and 2× zero-shot on 4-Needle Passkey), whereas 1st-order `KDA + TTT-MLP` excels on rapid unrelated key-value overwrites (**`99.7%` 1× / `95.9%` 2× zero-shot**, `0.2%` stale error).
* **Residual-Decoupled Erase Initialization**: Parameterizing `GenDelta`'s erase direction as $a_t = \text{L2Norm}(k_t + s \odot \Delta a_t)$ starts on the exact DeltaNet manifold and boosted `Super-MQAR-Edit` by **`+34.4 pts`** (`52.8% -> 87.2%`).

## 2. Scaled ~30.2M Flagship Pure-RNN Comparison (TinyStoriesV2-GPT4)

* **`30.23M` Unified `Titans-TTT-MLP`** (`L=8, d=512, H=8, DH=64, d_ff=1136`, `6.14 MB` flat $O(1)$ state, `7.47 GB` peak VRAM, trained on `11.80M` BPE-4096 tokens):
  * Official Validation & Zero-Shot Extrapolation: `T=512` **PPL `5.36`** (`0.608 BPC`) · `2× T=1024` **PPL `5.31`** · `4× T=2048` **PPL `5.21`** (`-0.15 PPL` better at `4×` unseen context!).
  * At the matched `11.80M`-token milestone vs `30.25M PureKDARNN` (`PPL 6.56`), `Titans-TTT-MLP` is **`-1.20 PPL` lower** (`5.36` vs `6.56`, reaching KDA's `~19.5M`-token loss in `11.8M` tokens — combining architectural gains + smaller-batch step density).
  * Mobile INT8 Edge Checkpoint (`results_pure_frontier/checkpoints/flagship_titans_ttt_30m_int8.pt`): **`38.7 MB`** on disk, **`61.3 tok/s`** steady CPU decoding (`0` GPU).
* **`30.25M` `PureKDARNN`** (`results_gpu/`, trained `29.5M` tokens in `16.8 min` @ `30,250 tok/s`):
  * Official Validation & Extrapolation: `T=512` **PPL `4.76`** (`0.565 BPC`) · `2× T=1024` **PPL `4.71`** · `4× T=2048` **PPL `4.73`** with `1.14 MB` flat state (`37.2 MB` INT8, `101.5 tok/s` CPU).

## 3. Pure-RNN Math & Generalizing Chain-of-Thought (`math_benchmark.py`, `train_flagship_math_cot.py`)

* **Architectural Math Showdown (`math_benchmark.py`, `~915K` matched params)**:
  * **4-Digit Autoregressive Addition** (unseen pairs): All 4 `v_first` frontier pure-RNNs (`GenDelta`, `Titans-Momentum`, `TTT-MLP`, `Titans-TTT-MLP`) achieved **`100.0%` exact accuracy** (`100.0%` on `>=3`-carry cascades) vs **`9.6%`** for `KDA-DeltaNet`.
  * **Zero-Scratchpad Running `+/- mod 10` Chain** (length extrapolation): `Titans-Momentum` led at **`100.0%`** (1× `K=8`), **`96.8%`** (2× `K=16`), **`65.8%`** (4× `K=32`), and **`32.2%`** (8× `K=64`).
* **`30.23M` Unified `Titans-TTT-MLP` Math+CoT Flagship V8** (`flagship_titans_ttt_30m_math_fp16.pt` / `_int8.pt`, trained with **10's-complement `NegComp:`**, **fact-split `@` ALU register isolation**, **rightmost-`*` bracketed `Step: [L] (a @ b) [R]`**, **name-agnostic symbolic `Fact: A/B` + `Sub:`**, **0.2× TTT meta-LR**, and fresh-seed TinyStories replay, `6.50 GB` peak VRAM, **`38.7 MB` INT8 @ `~62 tok/s` CPU**):
  * **Original 320-Problem Suite**: **`92.8%` (`297/320`)** — **`100.0%`** (`160/160`) across all four unseen-number ID suites (`5d+5d`, `5d-5d`/negatives, `4d×1d`/`2d×2d` mul, linear algebra), **`100.0%`** (`40/40`) on `a*b ± c*d` & `a + b*c - d` PEMDAS, **`100.0%`** (`40/40`) zero-shot on unseen Pool-B two-person comparison & double-multiply word problems, **`92.5%`** (`37/40`) on `4–5`-op chains, and **`50.0%`** (`20/40`; `65.0%` in V5) zero-shot on unseen Pool-B distractor word templates.
  * **Strict Boundary Stress Tests (V1–V8)**:
    * Under strict `<= 3` ops / `<= 1` `*` (V5): **`37.5%`** strict OOD (`7.5×` V1; `100%` middle-`*`, `65%` Pool-B word, `35%` zero-shot double-`*`), hitting `0.0%` on `4–5`-op chains (`len(R) <= 2` slot trap).
    * Expanding chain support to `1..5` ops (V8) triggered an empirical **RASP-L phase transition**: **`23.3%`** (`7/30`) zero-shot exact accuracy on **never-taught `6–7`-op chains** (`7–8` terms), while exposing the next sharp walls on `3`-`*` PEMDAS, unseen 3-person cascades, and `6`-digit addition (`pa` width cap).
  * **English Fluency Retention**: TinyStories `T=512` **PPL `5.83`** (`5.27` pre-FT), `4× T=2048` **PPL `5.64`**.
* **`30.23M` Neuro-Symbolic `Titans-TTT-MLP` + Exact `CalcALU` Register Coprocessor (`calc_alu.py`, `train_flagship_calc_alu.py`)** (`flagship_titans_ttt_30m_calc_fp16.pt` / `_int8.pt`, `38.7 MB` INT8):
  * Attaches a zero-dependency exact arbitrary-precision `Fraction` AST register coprocessor (`CalcALU`) directly to `model.step()`, automatically latching prompt numbers left-to-right into exact registers `n1..nK` alongside persistent scratchpad registers `A..Z` & `ans` (`step()` vs `forward()` parity `1.24e-5`). Trained via **Masked-Injection SFT** (`y=-100` on prompts & ALU outputs) + **Online GRPO RLVR** (all strictly `<= 5d` digits, `<= 5` ops, `<= 2` `*`s, Pool-A only).
  * **Original 320-Problem Suite**: **`96.9%` (`310/320`)** — **7/8 buckets at `100.0%`** (`5d+`, `5d-`, `mul`, `algebra`, `4–5op`, `2-mul PEMDAS`, unseen Pool-B `2-person`) + **`75.0%`** unseen Pool-B distractors/templates!
  * **V8 `OOD-Hard` 120-Problem Suite**: **`60.8%` (`10.5×` V8's `5.8%`)** — **`100.0%`** zero-shot on unseen `6d+6d` & `3-mul` PEMDAS (`a*b ± c*d ± e*f`), and online GRPO boosted unseen Pool-B cascades (`(a*b)+(c*d)-e` & 3-person) from **`0.0% -> 40.0%`**.
  * **Brand-New `WholeMath-150` OOD Stress Suite**: **`55.3%` (`4.2×` raw-digit CalcALU-V1)** — **`100.0%`** zero-shot on unseen **8–10 digit arithmetic & `4d×4d`/`5d×5d`**, **`80.0%`** on unseen **6–8 digit Pool-B word problems**, **`76.7%`** on unseen **Pool-B multi-step discount×qty / split-jars / area×cost**, and **`100%`** on 6–8 digit `a*x+b=c` algebra (`20%` overall across unseen equation syntaxes).
  * **English Retention & Zero Interference**: TinyStories `T=512` **PPL `5.80`** (`4× T=2048: 5.71`) with **`0/20` spurious `CalcALU` triggers** on story generation.
* **`30.46M` Frontier-Clean Pure Dense `Titans-TTT-MLP` + Layer-5 MoE `CalcExpert` (V4)** (`neural_alu.py`, `pure_rnn_frontier.py`, `train_flagship_neural_alu.py`; `flagship_titans_ttt_30m_calcexpert_fp16.pt` / `_int8.pt`, **`37.71 MB` INT8**, **ZERO external tools**):
  * **DeepSeek-V3-style frontier layout** (zero tailpiece, zero `x_emb` side-channel): Block 5 pairs its shared `SwiGLUFFN` with one routed weight-space `CalcExpert` (`x = x + ffn(h) + calc_expert(h)` — unified 16-slot 24-digit memory + single fused `CalcRouter` + compiled `42,030`-param `Base10LinearALU` + causal English word-number primitives). **Layers 6–7 sit *after* `CalcExpert`**, reading exact calculated values from the residual stream and weaving them naturally into fluent mid-sentence and multi-readout English prose (`"That is 4."`, `"That would be 6."`, `"Maya has 8 apples."`, `"Hugo has 111 crystals, so together they have 205 crystals."`).
  * **840-Problem Autonomous Zero-Shot Suite (V4.1 Polish)**: **`89.2%` (`749/840`, peaked `90.0%` @ step 250)** across 25 suites, with **`Orig320 = 99.4%` (`318/320`, peaked `99.7%` = `319/320`!)**, **`ConvMath-OOD 100 = 90.0%` (`91.0%` peak)**, **`WordedMath-OOD 150 = 86.0%`**, **`WholeMath-150 = 81.3%`** (`96.7%` multi-step Pool-B applied, `86.7%` 6–8d Pool-B word), and **`V8 OOD-Hard 120 = 75.0%`** (`100.0%` on `6–7op`, `3-Mul`, `6d+6d`).
    * **`ConvMath-OOD 100` (Conversational & Multi-Readout Suite)**: **`90.0%` (`90/100`)** — **`100.0%` (`30/30`)** free-form conversational replies, **`91.4%` (`32/35`)** Pool-B natural sentences & bare declarative `"So Priya has"` continuations (`+22.8` pts over V4.0!), and **`80.0%` (`85.7%` peak)** user-prefixed mid-sentence continuations (including unseen `"Altogether, that is"` → `" 1139."`, `"So that makes"` → `" 42."`, `"Which equals"` → `" 1596."`).
  * **Best English Retention & Zero Interference**: TinyStories `T=512` **PPL `5.73`** (`4× T=2048: 5.62`) with **`0/20` spurious Layer-5 `CalcExpert` execs** on stories!

## 4. Six Custom Native AMD RDNA 4 (`gfx1200`) HIP C++ GPU Kernels (`hip_kernels/`)

All 6 Forward + Backward kernels compile via `hiprtc` and launch zero-copy directly on PyTorch's GPU stream with exact FP32 accumulation and literal `0.00e+00` cross-document leak:
* **`ttt_mlp_hip`** ([ttt_mlp_hip.py](file:///C:/Users/jassm/Desktop/Projects/RNN/hip_kernels/ttt_mlp_hip.py)): Fused chunked 2-layer SiLU MLP online Test-Time Training with exact analytical 2nd-order $\text{SiLU}''$ meta-gradients in RDNA 4 `64 KB` LDS (`fwd <= 3.6e-7`, all 8 grads `<= 2.38e-6`, `0.00` mid-chunk doc leak; up to **`2.25×` faster** & **`2.26×` less VRAM** vs PyTorch chunked autograd at `T=1024`, speeding up end-to-end 14M `ttt_mlp` by `2.30×`).
* **`kda_deltanet_hip`** ([kda_hip.py](file:///C:/Users/jassm/Desktop/Projects/RNN/hip_kernels/kda_hip.py)): Register-resident Wave32 `__shfl_xor` scan (`fwd < 1.2e-7`, all 5 grads `< 1.7e-6`, up to **`7.58×` faster** & **`2.81×` less VRAM**).
* **`gendelta_hip`** & **`titans_momentum_hip`** ([frontier_pure_hip.py](file:///C:/Users/jassm/Desktop/Projects/RNN/hip_kernels/frontier_pure_hip.py)): Decoupled erase/write (`grads < 1.7e-6`) and 2nd-order `(S_t, M_t)` momentum scan (`grads < 2.4e-6`).
* **`fused_conv4_silu_hip`** & **`FusedRMSNormHIP`** ([kda_hip.py](file:///C:/Users/jassm/Desktop/Projects/RNN/hip_kernels/kda_hip.py)): Document-isolated causal `Conv1d(k=4)` + SiLU (`< 3.8e-6`) and Wave32 RMSNorm (`< 2.3e-5`).

## Repository Structure

```text
RNN/
├── README.md                          # Project overview & quickstart
├── generate.py                        # CLI for story & CalcExpert inference (CPU INT8 / GPU FP16)
├── models/                            # Core pure-RNN architectures & embedded weight-space experts
│   ├── pure_rnn_frontier.py           # 5 frontier pure-RNN architectures + Layer-5 MoE CalcExpert & VMExpert
│   ├── neural_alu.py                  # Compiled 24-digit Base10LinearALU + CalcRouter + CalcExpert
│   ├── vm_expert.py                   # Layer-5 Compiled Weight-Space Mini-VM (11 regs, loops, branches)
│   ├── pure_rnn.py                    # PureKDARNN baseline + shared RMSNorm/SwiGLU/Conv1d blocks
│   └── calc_alu.py                    # External Python Fraction register coprocessor baseline
├── discovery/                         # Out-of-dataset scientific law discovery & Swarm-Free Pretrain RSI
│   ├── discovery_engine.py            # MysteryLaws-OOD 30, self-play universes & live Layer-5 ALU verifier
│   └── pretrain_rsi.py                # Layer-5 Analytical Probe + Swarm-Free Pretrain RSI self-play loop
├── hip_kernels/                       # 6 custom native AMD RDNA 4 (gfx1200) HIP C++ GPU kernels
│   ├── hip_runtime.py                 # hiprtc JIT compiler & PyTorch stream launcher
│   ├── kda_hip.py                     # kda_deltanet_hip, fused_conv4_silu_hip, FusedRMSNormHIP
│   ├── frontier_pure_hip.py           # gendelta_hip, titans_momentum_hip
│   └── ttt_mlp_hip.py                 # Fused chunked 2-layer SiLU TTT-MLP kernel
├── data_utils/                        # Tokenizers, FineWeb-Edu + Dolly 15k & zero-leakage math/code compilers
│   ├── fineweb_dolly_data.py          # FineWeb-Edu (HTTP Range stream) + Dolly 15k + digit-safe BPE-8192
│   ├── tinystories_data.py            # Legacy TinyStoriesV2-GPT4 loader (for historical paper checkpoints)
│   ├── vm_code_data.py                # Zero-leakage Python-to-VMExpert compiler + CodeVM-OOD 150 suite
│   ├── math_neural_alu_data.py        # Layer-5 CalcExpert micro-op compiler + 840-problem OOD suite
│   ├── math_calc_data.py              # External CalcALU data generator + WholeMath-150 suite
│   └── math_cot_data.py               # Pure CoT math generator + Orig320 suite
├── training/                          # Training, fine-tuning, RLVR, and benchmark runners
│   ├── train_flagship_30m_titans_ttt.py # Flagship Titans-TTT-MLP pretraining on FineWeb-Edu + Dolly 15k
│   ├── train_flagship_neural_alu.py   # Layer-5 MoE CalcExpert (V4.0/V4.1) trainer & evaluator
│   ├── train_flagship_multi_expert.py # Multi-Expert Layer-5 (SwiGLU + CalcExpert + VMExpert) trainer
│   ├── train_discovery_rlvr.py        # Self-Play RLVR (GRPO) + Wake-Sleep scientific law discovery
│   ├── train_flagship_calc_alu.py     # External CalcALU SFT + GRPO trainer
│   ├── train_flagship_math_cot.py     # Pure CoT math trainer
│   ├── train_frontier_pure_showdown.py  # 5-architecture 14.11M pure-RNN showdown
│   ├── train_gpu_pure_rnn.py          # 30.25M PureKDARNN pretraining
│   ├── run_titans_ttt_mlp_showdown.py # Titans-TTT-MLP showdown runner
│   ├── math_benchmark.py              # 915K architectural math benchmark
│   └── debug_boundaries_v8.py         # V8 boundary stress trainer + V8-Hard120 suite
├── tests/                             # Unit tests, HIP kernel checks & forward/step parity tests
│   ├── test_neural_alu.py             # Base10LinearALU bit-exactness + Layer-5 forward/step parity
│   ├── test_vm_expert.py              # VMExpert exact loops/branches/GCD/Collatz/Fib + parity tests
│   ├── test_discovery_engine.py       # Zero-leakage discovery & live Layer-5 ALU verification tests
│   ├── test_pretrain_rsi.py           # Live Layer-5 Analytical Probe + Swarm-Free Pretrain RSI tests
│   ├── test_frontier_pure_rnn.py      # 5 pure-RNN architectures + GenDelta/Titans HIP checks
│   ├── test_hip_kernels.py            # KDA, Conv4+SiLU, RMSNorm HIP forward/backward checks
│   └── test_ttt_mlp_hip.py            # Fused TTT-MLP 2nd-order meta-gradient HIP checks
├── reports/                           # Self-contained HTML visual dashboard builders
├── paper/                             # Overleaf / arXiv-ready LaTeX research paper
├── experiments/                       # Archived V1–V3 exploratory prototypes
├── data/                              # Raw datasets on disk
├── results_pure_frontier/             # Flagship checkpoints, JSON metrics & HTML reports
└── results_gpu/                       # BPE tokenizer & 30M KDA checkpoints/metrics
```

## Quickstart

```powershell
# 1. Verify Layer-5 CalcExpert, VMExpert, Swarm-Free Pretrain RSI, all 6 custom RDNA 4 HIP kernels & 5 pure-RNN architectures
.venv-rocm\Scripts\python.exe tests/test_neural_alu.py
.venv-rocm\Scripts\python.exe tests/test_vm_expert.py
.venv-rocm\Scripts\python.exe tests/test_pretrain_rsi.py
.venv-rocm\Scripts\python.exe tests/test_hip_kernels.py
.venv-rocm\Scripts\python.exe tests/test_ttt_mlp_hip.py
.venv-rocm\Scripts\python.exe tests/test_frontier_pure_rnn.py

# 2. Pretrain Unified 32.8M Step-0 Multi-Expert (CalcExpert + VMExpert) + Swarm-Free Pretrain RSI on FineWeb-Edu + Dolly 15k
#    (Works natively on BOTH AMD ROCm HIP AND NVIDIA CUDA / Google Colab!)
.venv-rocm\Scripts\python.exe training/train_flagship_30m_titans_ttt.py --steps 3000 --rsi-every 180

# 3. Generate Dolly instructions, exact math, or code on CPU (INT8 — zero GPU, zero external tools!)
.venv-rocm\Scripts\python.exe generate.py --checkpoint results_pure_frontier/checkpoints/flagship_titans_ttt_30m_multiexpert_int8.pt --device cpu --temperature 0 --prompt "two plus two"
.venv-rocm\Scripts\python.exe generate.py --checkpoint results_pure_frontier/checkpoints/flagship_titans_ttt_30m_multiexpert_int8.pt --device cpu --temperature 0 --prompt "What is seven hundred eighty four thousand two hundred nineteen times three hundred six? That would be"
.venv-rocm\Scripts\python.exe generate.py --checkpoint results_pure_frontier/checkpoints/flagship_titans_ttt_30m_multiexpert_int8.pt --device cpu --temperature 0 --prompt "Maya has three apples and buys five more. So Maya has"

# 4. List all saved FP16 / INT8 checkpoints
.venv-rocm\Scripts\python.exe generate.py --list
```
