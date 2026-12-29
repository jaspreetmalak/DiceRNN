# DiceRNN — 100% Native C/C++ (+ CUDA/HIP) Pure-RNN Engine (`0` Attention · `0` KV Cache)

[![Linux C++20 CI](https://github.com/jaspreetmalak/DiceRNN/actions/workflows/ci.yml/badge.svg)](https://github.com/jaspreetmalak/DiceRNN/actions/workflows/ci.yml)

A zero-dependency **C11 / C++20 + CUDA/HIP** runtime and training engine for the **Dice Pure-RNN** architecture family — **zero Transformer self-attention layers, zero KV cache, constant $O(1)$ recurrent state**, embedded **weight-compiled 24-digit `CalcExpert` & bytecode `VMExpert`** driven by an autonomous learned Layer-$k$ router, **AVX-512 / AVX2 SIMD Per-Channel INT8 + FP16 CPU kernels**, **zero-copy `mmap` `.dicernn` binary weights**, a native **HTTP/SSE Web Chat UI + OpenAI API server**, a **native CPU & CUDA/HIP training engine (`dicernn-train`)**, and a companion **from-scratch Pure-RNN R&D suite (`training_zero/`)**.

## Native C/C++ GPU Training Benchmarks (NVIDIA Tesla T4 `sm_75` · `T=512` · `16,384 tok/step` · Full BPTT)

> **Benchmark scope:** The table below compares native C++/CUDA `dicernn-train` strictly against **our own PyTorch / `torch.compile` implementations running the same custom SRAM kernel** (isolating Python/PyTorch framework overhead and VRAM savings). It is **not** a comparison against external Triton libraries such as `fla-org/flash-linear-attention` (`chunk_dplr_delta_rule`). For longer sequences (`T = 2048–4096`) on Hopper/Blackwell Tensor Cores, `training_zero/gendelta_ops.py` integrates `flash-linear-attention`'s Chunked-WY kernel (`--kernel-backend fla_dplr`) alongside our portable HIPRTC/NVRTC SRAM kernel (`--kernel-backend cuda_sram`).

| Training Stack (`8L d=512 H=8 Dh=64 d_ff=1344 V=8192`, `~36M` active) | Optimizer | Throughput | Step Time | Peak VRAM | Speedup vs. Our PyTorch Stack |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Our PyTorch 2.14 Eager (pure Python recurrence, `B=16×2`) | AdamW | **OOM** | OOM | `>14.56 GB` | — |
| Our PyTorch Eager + custom CUDA GenDelta kernel (`Phase-1`) | Hybrid Muon | `5,412 tok/s` | `3,027 ms` | `12.29 GB` | `1.00×` |
| Our PyTorch 8L Dense Pure-RNN + custom CUDA kernel | Hybrid Muon | `8,770 tok/s` | `1,868 ms` | `3.72 GB`* | `1.62×` |
| Our PyTorch `torch.compile` + SRAM BF16 + TC Muon (`Phase-3B`) | Hybrid Muon | `9,415 tok/s` | `1,740 ms` | `10.37 GB` | `1.74×` |
| **Native C++/CUDA `dicernn-train` (FP16-TC + SRAM BF16, `B=16×2`)** | **Hybrid Muon NS5** | **`18,738 tok/s`** | **`874 ms`** | **`6.31 GB`** | **`3.46×` vs Eager · `2.14×` vs 8L Dense · `1.99×` vs Compiled** |
| **Native C++/CUDA `dicernn-train` (FP16-TC + SRAM BF16, `B=16×2`)** | **AdamW** | **`19,206 tok/s`** | **`853 ms`** | **`6.41 GB`** | **`3.55×` vs Eager · `2.19×` vs 8L Dense · `2.04×` vs Compiled** |

- **Exact GPU-vs-CPU Parity**: `0.00e+00`–`4.77e-7` loss diff & `2.62e-6`–`5.31e-6` max tensor gradient L2 relative error in FP32 across `GenDeltaVFirst`, `KDA`, and `TitansMomentum` (`2.10e-5` loss diff / `2.81e-3` max grad rel error in FP16 Tensor-Core + SRAM BF16 mode).
- **24-Layer 304.26M Scale on a Single 15 GB T4** (`24L d=896 H=14 d_ff=2432 V=8192`, `B=4×T=512×4`, no activation checkpointing): **`2,155 tok/s`** in **`11.28 GB` VRAM**!
- **40-Step Live Convergence + Native `.dicernn` Export on T4**: Loss `9.0894 → 1.9234` in `38.3s` (`17,094 tok/s`), saved directly to `39.0 MB` Per-Channel INT8 `.dicernn`, reloaded in `dicernn-cli` in **`0.002s`** at `195.9 tok/s` on 2-vCPU Xeon.
- **CPU-Only AVX-512 Training (Ryzen 7 7800X3D, `0%` GPU)**: `4.88M` `GenDeltaVFirst` (`4L d=256 H=4 d_ff=640`, FP32 BPTT + Muon NS5) runs at **`1,421 tok/s`** (`360 ms/step`).

## Native C/C++ CPU Inference Benchmarks (`0%` GPU · AMD Ryzen 7 7800X3D · 8 Threads · AVX-512)

| Model (`.dicernn` Zero-Copy `mmap`) | Architecture | $O(1)$ State | Mmap Size | Startup Load | Steady CPU Decode | Speedup vs Old PyTorch |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Dice v2 (`595.2M`)** | 24L `GenDeltaVFirst` + `qkv_bias` + Layer-22 `CalcExpert` (Per-Channel INT8 + QARC v2) | `6.23 MB` | `706.9 MB` | **`0.027s`** *(was `12.56s`)* | **`41.26 tok/s`** (`24.2 ms/tok`) | **`5×–7×` decode · `465×` load** |
| **Dice v1 (`183.5M`)** | 30L `GenDeltaVFirst` + Layer-28 `CalcExpert` + `VMExpert` (INT8) | `5.01 MB` | `207.5 MB` | **`0.012s`** | **`66.50 tok/s`** (`15.0 ms/tok`) | **`8×–10×` decode** |
| **Titans-TTT-MLP (`30.7M`)** | 8L `TitansTTTMLP` (2nd-order momentum + chunked nonlinear 2-layer SiLU MLP) + Layer-5 `CalcExpert` + `VMExpert` | `6.14 MB` | `34.5 MB` | **`0.001s`** | **`324.81 tok/s`** (`3.1 ms/tok`) | **`5.3×` decode** |

## From-Scratch Pure-RNN Architecture & Pretraining R&D (`v1 → v4`, `training_zero/`)

Controlled 400-step (`6.55M`-token) ablations on an immutable 5-domain held-out benchmark (`FineWeb-Edu`, `Cosmopedia`, `FineMath`, `OpenCoder`, and pre-AI human code from `codeparrot/github-code-clean`) on a local AMD RX 9060 XT (`BF16`, native `DH=64/128` HIPRTC SRAM kernels), with 100% Python ↔ C++20 `.dicernn` parity verified across `v1..v4` in [training_zero/test_local_parity.py](training_zero/test_local_parity.py):

| Configuration (`400` steps / `6.55M` tok) | Params | Data Mix | 5-Domain Val NLL ↓ | Val PPL ↓ | FineMath PPL ↓ | Pre-AI Code PPL ↓ | Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1` Baseline** (`Dh=64`, 16E, legacy gated loop) | `125.5M` | `foundation` | `5.6022` | `271.0` | `115.8` | `1144.2` *(0-shot)* | `4,678 tok/s` |
| **`v2` Arch+Opt** (`Dh=128`, residual deep-$R$ loop, multiscale $\gamma$, Spectral MuP) | `78.3M` | `foundation` | `5.4735` | `238.3` | `103.0` | `1023.3` *(0-shot)* | `5,936 tok/s` |
| **`v3` Arch+Opt** (`+multilag` induction init `[0,1,1,2]`, `+r_k` bonus, `+CWD`) | `78.3M` | `foundation` | `5.2556` | `191.6` | `74.0` | `638.2` *(0-shot)* | `5,756 tok/s` |
| **`v4` Arch+Opt** (`+sigmoid` output gate `DICERNN_FLAG_SIGMOID_GATE`, `+NorMuon`, `+emb2x`) | **`78.3M`** | `foundation` | **`4.9683`** | **`143.8`** | **`56.0`** | **`351.0`** *(0-shot)* | **`5,761 tok/s`** |
| **`v4` Full Stack** (`4E` heavy-shared MoE + Step-0 `dense_v2` mix) | **`78.3M`** | `dense_v2` | **`4.6888`** | **`108.7`** | **`45.0`** | **`74.6`** | **`5,754 tok/s`** |

- **Associative Recall (`MQAR`, `kv=64`, `T=384`):** `v4` reaches **`100.0%` (`loss = 0.001`)** with `0` extra parameters over `v3`.
- **State-Tracking Kernel (`use_rope_state` R&D toggle):** Native `DH=64/128+Rot` 2×2 Givens rotary state transition in [kernels/gendelta_sram.hip](kernels/gendelta_sram.hip) (verified `2.09e-7` fwd / `1.91e-3` grad) lifts non-abelian $D_8$ group state-tracking **`26.3% → 79.0%`** (`OOD T=128`: `19.8% → 67.6%`), kept off by default after testing flat (`+0.006` NLL) on natural language.

## Self-WSP+ — Plateau-Fixed Forward-Only Weight-Space Programming (`0` Backprop)

Native C++20 implementation of **Self-WSP** ([arXiv:2611.28833](https://arxiv.org/abs/2611.28833)) + **5-part plateau & drift fix** ([include/dicernn/self_wsp.hpp](include/dicernn/self_wsp.hpp), [src/self_wsp.cpp](src/self_wsp.cpp), [src/wsp_main.cpp](src/wsp_main.cpp)):

1. **Causal Forward Sensitivity + UCB1 Meta-Bandit**: eliminates Layer-0 fixation (`47.1% → 3.7%`) and automatically pivots across `tok_emb`, `o_proj`, and `ffn.w_down` as layers saturate.
2. **FWSP Residual/Readout Credit + Activation-Aligned Subspace Edits** ([arXiv:2611.34612](https://arxiv.org/abs/2611.34612)): breaks the scalar/rank-1 edit ceiling using pure forward activations and antithetic 2-point probes (zero backprop).
3. **Continuous Loss+Margin Surrogate + Rotating Practice + Strict Val Gate + 5-Point Line Search**: kills practice-set overfitting and flat 0/1 accuracy stalls.
4. **Forward-Only Retention-Orthogonal Subspace Projection (`U_ret`, `1.4e-8` nullspace leakage)**: prevents round-over-round catastrophic forgetting.
5. **Closed-Loop Adaptive Editor Ledger**: per-tensor EMA credit, directional edit momentum, and cosine trust-region restarts.

| 36-Round Showdown (`4L d=96 GenDeltaVFirst`, **0 Backprop**) | Val Loss | Unseen Test Loss | Test Acc | Late Gain (R13–36) | Retention Drift | Layer-0 Share |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Vanilla Self-WSP (`arXiv:2611.28833`) | `4.170 → 4.151` | `4.224 → 4.160` | `0.0%` | `+0.0007` *(stalled)* | `+0.4210` | `47.1%` |
| Random-WSP (`arXiv:2611.28833` baseline) | `4.170 → 4.114` | `4.224 → 4.126` | `0.0%` | `+0.0510` | `+0.0271` | `16.7%` |
| **`Self-WSP+` (Plateau-Fixed)** | **`4.170 → 2.817`** | **`4.224 → 3.034`** | **`9.4%`** | **`+0.0474` test / `+0.1604` val** | **`+0.0089`** (`47×` safer) | **`3.7%`** |

```powershell
# Run 3-way Self-WSP showdown & export self-improved Per-Channel INT8 .dicernn
.\build\Release\dicernn-wsp.exe --compare --rounds 36 --report results_pure_frontier/self_wsp_plateau_fix.json --save out_wsp_int8.dicernn --export-int8
```

## Model-Level Live Self-WSP (Inference-Agnostic, $O(1)$ Memory, `0` Backprop)

Self-WSP is built directly inside `PureRnnModel::step()` and the `.dicernn` format (`DICERNN_FLAG_MODEL_WSP`), so **any** inference runner (`dicernn-cli`, `dicernn-server`, OpenAI `/v1/chat/completions`, or custom C/C++ caller) gets live online weight-space adaptation over read-only zero-copy `mmap` INT8/FP16 weights:

- **Zero-Copy Additive Low-Rank Patches + 64-Slot Sparse `lm_head`**: $y = W_{\text{base}}\,x + \sum_{k=1}^{r}(V_k \cdot x)\,U_k$ on the top 4 blocks (`o_proj`, `ffn`) + pre-readout `h_norm` + sparse token-row deltas (`< 900 KB` portable `.dwsp` sidecar on `595.2M` Dice v2!).
- **Exact Online Forward-Only Credit + Surprise Gate**: computes exact next-token NLL surprise and $O(K\cdot D)$ forward residual credit (`0` backprop, `0` labels), firing only when surprise exceeds threshold.
- **Exact Retention Nullspace Protection ($U_{\text{ret}}$)**: every rank-1 key $V_k$ and sparse `lm_head` delta is projected strictly orthogonal to calibrated/baked retention bases (`max |patch · U_ret| = 1.55e-08`), preserving all general & `CalcExpert` math capabilities.

| Live Benchmark on Pretrained **Dice v2 `595.2M` INT8** (`0` Backprop · `0%` GPU) | Model-WSP OFF | Model-WSP ON (Live) | Delta / Verification |
| :--- | :---: | :---: | :---: |
| **Novel Domain Perplexity** (115-tok stream) | `304.27` (`NLL 5.718`) | **`22.40`** (`NLL 3.109`) | **`13.58×` lower PPL** (`277` live edits) |
| **Anchor Retention NLL** | `2.9566` | **`2.9376`** | **`-0.0190` nats** (`1.55e-08` nullspace orth) |
| **Canonical Live Chat + 24-Digit Math Probes** | `8/8` | **`8/8`** | **Zero catastrophic forgetting** |
| **Steady CPU Decode Throughput** | `39.15 tok/s` | **`39.16 tok/s`** | **`-0.02%` overhead** (literally free!) |
| **`.dwsp` Sidecar Reload / `clear_wsp_patches()`** | — | **`0.00e+00` diff** | **Bit-exact save, load & instant rollback** |

```powershell
# Run live Model-Level Self-WSP benchmark on Dice v2 (595.2M INT8, 0% GPU)
.\build\Release\dicernn-cli.exe --wsp-bench --wsp-json results_pure_frontier/model_level_wsp_bench.json

# Interactive CLI or Web Chat Server with Live Model-Level Self-WSP & persistent .dwsp sidecar
.\build\Release\dicernn-cli.exe --chat --wsp --wsp-save session.dwsp
.\build\Release\dicernn-server.exe --port 7860 --wsp
```

## OmniPulse-RNN — Discovered Tokenizer-Free Multi-Modal Pure-RNN (`0` Tokenizer · `0` Attention · `0` Modality Labels)

Native C++20 + CUDA/cuBLAS tokenizer-free architecture ([include/dicernn/pulse_rnn.hpp](include/dicernn/pulse_rnn.hpp), [src/pulse_rnn.cpp](src/pulse_rnn.cpp), [include/dicernn/omni_bytes.hpp](include/dicernn/omni_bytes.hpp), [kernels/pulse_gpu.cu](kernels/pulse_gpu.cu)) reading **any raw byte stream (`0x00..0xFF`)**—3D meshes, binary audio, raw images, C++ code, and UTF-8 text—in ONE unified $O(1)$-state model:

1. **Universal `BitWave + Multi-Scale HashNgram` Byte Stem**: pairs exact byte & rolling 2/3/4-byte FNV-1a hashes with 12 deterministic continuous+bitplane geometry features (`[b/255, Δb/255, sin/cos, bit0..bit7]`)—exposing audio waveform slopes, pixel gradients, IEEE-754 float bits, and UTF-8 masks natively (`0` tokenizer).
2. **Causal Running-EMA Z-Normalized Anticipatory Entropy Router ($\tilde{H}_t$)**: fires the heavy trunk **right before** unpredictable bytes (fixing the 1-byte-late past-surprise causal paradox) and normalizes entropy causally per stream so high-entropy binary signals (`.wav`, `.bmp`) never starve structured modalities (`.obj`, `.stl`, C++, text).
3. **Lossless $O(1)$ Intra-Chunk Associative Folding**: folds 100% of intra-chunk bytes into the event-driven heavy `GenDeltaVFirst` trunk (zero dropped bytes, ~`4×–9×` slower heavy state decay!).
4. **Direct 1-Hop Semantic Readout Bridge + Residual Predictive-Coding Head**: $\ell_t = \ell^{\text{fast}}_t + W_{\text{dec}}\,\text{RMSNorm}(h^{\text{dec}}_t) + W_{\text{trunk}}\,\text{RMSNorm}(\bar{z}_t)$.

### Verified NVIDIA L4 GPU 6-Modality Omni-Byte Benchmarks (`0` Python · `0` Modality Labels · Equal 30s Wall-Clock)

| Architecture (`~9–11M`, `B=18×T=384`) | **Omni-Avg BPB** | **3D `.obj`** | **Bin 3D `.stl`** | **Raw `.wav`** | **Raw `.bmp`** | **C++ Code** | **UTF-8 Text** | **L4 Speed** | **Pulse Rate** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FlatByte-RNN` (MambaByte-style) | `4.3798` | `1.898` | `2.213` | `7.871` | `7.893` | `3.360` | `3.043` | `42.4 KB/s` | `100.0%` |
| `FixedPatch-RNN` (MegaByte `P=4`) | `4.3636` | `1.670` | `2.215` | `7.881` | `8.101` | `3.335` | `2.980` | `69.4 KB/s` | `25.0%` |
| `HNet-Cosine-RNN` (H-Net-style) | `4.3459` | `1.738` | `2.181` | `7.855` | `7.968` | `3.348` | `2.987` | `80.6 KB/s` | `7.1%` |
| `BLT-Entropy-RNN` (BLT-style) | `4.5411` | `1.968` | `2.262` | `7.995` | `7.985` | `3.709` | `3.329` | `33.1 KB/s` | `68.7%` |
| `PulseRNN-v1` (Past-Surprise) | `4.3313` | `1.737` | `2.256` | `7.405` | `8.251` | `3.444` | `2.895` | `40.7 KB/s` | `30.7%` |
| **`OmniPulse-v3` (Discovered)** | **`4.0590`** | **`1.557`** | **`2.178`** | **`7.149`** | **`7.750`** | **`3.117`** | **`2.604`** | **`70.5 KB/s`** | **`11.3%`** |

- **Data-Matched 500-Step Showdown (`3.46M` raw bytes each on L4)**: **`OmniPulse-v2` = `3.7980` BPB** & **`OmniPulse-v3` = `3.8433` BPB (`70.0 KB/s`)** vs `FlatByte 3.9256` (`43.1 KB/s`), `H-Net 4.2351`, `BLT 4.2549`, `FixedPatch 4.2790`.
- **5/5 Component Ablations Verified on L4**: removing **HashNgram** (`+0.248 BPB`), **BitWave** (`+0.164 BPB`, `+1.239 BPB` on `.bmp`), **Anticipatory Entropy** (`+0.073 BPB`), **Intra-Chunk Folding** (`+0.064 BPB`), or **Direct Semantic Bridge** (`+0.048 BPB`) degrades Omni-BPB across every test.
- **CPU WikiText-2 Discovery (`dicernn-pulse.exe`, `0%` GPU)**: `PulseRNN` reaches **`2.2605` Test BPB** (`56.2%` byte acc, `2.13×` faster streaming decode than `FlatByte-RNN`'s `2.3747`) and autonomously discovers English word boundaries (`|The |pure |recurrent |... |net|work |comp|resses |...`), CamelCase/snake_case C++ splits, and digit/operator math boundaries with zero tokenizer.

## Architecture Overview

1. **Five 100% Pure-RNN Recurrent Cells** ([include/dicernn/model.hpp](include/dicernn/model.hpp), [src/model.cpp](src/model.cpp)):
   - `KDACell`, `GenDeltaVFirstCell` (`a_t = L2Norm(k_t + a_scale ⊙ Δa_t)` + cross-layer `v_first` residual + optional `qkv_bias`), `TitansMomentumCell`, `TTTMLPMemoryCell`, and `TitansTTTMLPCell` (`long_stable` gate caps).
   - Supports dense **SwiGLU FFN**, **DeepSeek-V3 Fine-Grained SparseMoE FFN**, and **Design-A Looped Depth** (`loop_iters > 1`).
2. **Weight-Space Experts Embedded Inside Layer `k`** (`x = x + ffn(h) + rms_match(calc_expert(h)) + rms_match(vm_expert(h))`):
   - **`Base10LinearALU`** ([alu_expert.hpp](include/dicernn/alu_expert.hpp), [alu_expert.cpp](src/alu_expert.cpp)): `42,030` hand-compiled `Linear + ReLU` triangle-bump weights executing exact signed 24-digit `+`, `-`, `*`, `/`, `%`, and comparisons (`0.00e+00` error).
   - **`CalcExpert`** & **`VMExpert`** ([vm_expert.hpp](include/dicernn/vm_expert.hpp), [vm_expert.cpp](src/vm_expert.cpp)): learned `CalcRouter`/`VMRouter`, RMS-equivariant readout scaling, 11-register 32-op bytecode loops & branches.
3. **Zero-Dependency C11 SIMD & C++20 Runtime + Native Trainer**:
   - **C11 SIMD Kernels** ([ops.h](include/dicernn/ops.h), [ops.c](src/ops.c)): AVX-512BW / AVX2 exact `int32` Per-Channel INT8×UINT8 GEMV, F16C FP16 GEMV, FP32 batched GEMM (training fwd/bwd), RMSNorm, LayerNorm, L2-head norm, and L1-hot per-head state step kernels.
   - **Native CPU & CUDA/HIP Trainer** ([train.hpp](include/dicernn/train.hpp), [train_cpu.cpp](src/train_cpu.cpp), [train_main.cpp](src/train_main.cpp), [train_gpu.cu](kernels/train_gpu.cu)): Analytical BPTT for `GenDeltaVFirst`, `KDA`, `TitansMomentum`, `DocIsolatedCausalConv1d(k=4)+SiLU`, `v_first` cross-layer residual, `HybridMuonAdamW` (5-step Newton-Schulz NS5 on CPU & cuBLAS GPU), `WSD` (`1-sqrt`) & Cosine schedules, `.bin`/`.txt`/synthetic data loaders, and native FP16 / Per-Channel INT8 `.dicernn` exporter.
   - **Bit-Exact ByteLevel BPE Tokenizer** ([tokenizer.hpp](include/dicernn/tokenizer.hpp), [tokenizer.cpp](src/tokenizer.cpp)): UTF-8 pre-tokenizers for **Qwen2.5**, **SmolLM2**, and **GPT-2** (100% bit-exact vs HuggingFace `tokenizers`).
   - **Native HTTP/SSE Streaming Server** ([server.hpp](include/dicernn/server.hpp), [server.cpp](src/server.cpp)): Winsock2 / POSIX sockets, persistent $O(1)$ session state cache, embedded Web Chat UI (`/`), `/api/stream` (SSE), and OpenAI `/v1/chat/completions`.
4. **Standalone Native GPU Kernel Suites** ([kernels/](kernels/)):
   - [train_gpu.cu](kernels/train_gpu.cu), [gendelta_sram.hip](kernels/gendelta_sram.hip), [gendelta_dram.hip](kernels/gendelta_dram.hip), [kda_deltanet.hip](kernels/kda_deltanet.hip), [titans_momentum.hip](kernels/titans_momentum.hip), [ttt_mlp.hip](kernels/ttt_mlp.hip), [conv4_rmsnorm.hip](kernels/conv4_rmsnorm.hip), and [dicernn_gpu_common.cuh](kernels/dicernn_gpu_common.cuh).

## Repository Layout

```text
DiceRNN/
├── CMakeLists.txt                   # Portable C11 + C++20 + optional CUDA/HIP CMake build
├── build.ps1                        # One-command Windows MSVC Release build script
├── include/dicernn/
│   ├── format.h                     # Pure C11 `.dicernn` binary format spec (64B-aligned mmap)
│   ├── ops.h                        # Pure C11 SIMD GEMV / GEMM / norm / RNN head-step C API
│   ├── tokenizer.hpp                # Native UTF-8 ByteLevel BPE tokenizer (Qwen2.5 / SmolLM2 / GPT-2)
│   ├── alu_expert.hpp               # Compiled 42,030-weight Base10LinearALU + CalcExpert
│   ├── vm_expert.hpp                # Compiled Weight-Space Mini-VM Expert (loops, branches, bytecode)
│   ├── model.hpp                    # All 5 Pure-RNN cells, SparseMoE, Looped depth, Model-Level Live WSP & sampler
│   ├── train.hpp                    # Native CPU & GPU training engine, Hybrid Muon NS5, .dicernn exporter
│   ├── self_wsp.hpp                 # Plateau-Fixed Self-WSP+ offline forward-only weight programmer
│   └── server.hpp                   # Native HTTP/1.1 + SSE Web UI & OpenAI API server
├── src/
│   ├── ops.c                        # Hand-tuned C11 AVX-512 / AVX2 + FMA + F16C kernels
│   ├── threadpool.hpp               # Zero-allocation persistent worker threadpool
│   ├── tokenizer.cpp                # Bit-exact BPE encoder/decoder
│   ├── alu_expert.cpp               # 24-digit Linear+ReLU ALU + CalcRouter + CalcExpert
│   ├── vm_expert.cpp                # VMRouter + VMExpert in-weight bytecode execution
│   ├── model.cpp                    # Zero-copy mmap loader + Pure-RNN runtime + Model-Level Live WSP
│   ├── train_cpu.cpp                # Exact analytical BPTT, Hybrid Muon NS5, WSD, .dicernn saver
│   ├── self_wsp.cpp                 # Causal UCB1, FWSP nullspace projector, Self-WSP+ engine
│   ├── server.cpp                   # Multi-threaded HTTP/SSE server + embedded Dice UI
│   ├── cli_main.cpp                 # `dicernn-cli` (prompt, interactive chat, benchmark, --wsp/--wsp-bench)
│   ├── server_main.cpp              # `dicernn-server` (Web UI + OpenAI API on CPU, --wsp)
│   ├── wsp_main.cpp                 # `dicernn-wsp` (Self-WSP+ showdown & INT8/FP16 export)
│   └── train_main.cpp               # `dicernn-train` (CPU & CUDA/HIP training + grad/parity checks)
├── kernels/                         # Native CUDA/HIP GPU training engine + 6 standalone kernel suites
├── tests/
│   └── test_dicernn.cpp             # Unit, ALU, VM, tokenizer, live 3-model & O(h^4) Richardson BPTT tests
├── training_zero/                   # From-scratch Pure-RNN v1->v4 R&D, HIPRTC/NVRTC/FLA ops, parity & SFT/RLVR
├── docs/                            # Pretraining ablations & architecture design guide
├── paper/                           # Overleaf / arXiv-ready LaTeX research paper
└── results_pure_frontier/           # Saved JSON benchmark & diagnostic audit logs
```

## Known Limitations & Honest Engineering Notes

- **Weight-Space Expert ALU vs. Learned Router Boundary:** `Base10LinearALU` executes exact 24-digit decimal arithmetic (`0.00e+00` error, 13/13 checks including `-25000 * 25000 = -625000000` in [tests/test_dicernn.cpp](tests/test_dicernn.cpp)), and post-QARC v2 C++20 `Dice v2` (`595.2M` INT8) passes all 8/8 canonical math & NOP probes (`784219*306 = 239971014`, `15% of 400 = 60`, `sqrt(17) ≈ 4.123`). However, the learned Layer-22 router on a `595M` backbone still has semantic-to-symbolic edge cases on slang or repeated-operand prompts (for example, the legacy pre-QARC PyTorch diagnostic log [results_pure_frontier/dice_v2_live_cpu_audit.json](results_pure_frontier/dice_v2_live_cpu_audit.json) records `"25k times 25k"` hallucinating `"250000 * 250000 = 250000000"`, and even post-QARC C++20 expands `"25k is 25000"` accurately but drops a zero to `62500000` during multi-digit stack routing). Improving base-model representations for stronger autonomous routing is what motivated the `v1 → v4` pretraining R&D in `training_zero/`.
- **Single-Node Kernel & Engine Focus:** `dicernn-train` targets single-GPU CUDA/HIP and single-node AVX-512 CPU execution. Multi-worker scripts in `training_zero/` use lightweight async DiLoCo weight sync rather than multi-node NCCL FSDP/TP/PP.
- **GPU Benchmark Scope:** The T4 `1.99×`–`3.46×` native C++/CUDA speedups measure framework/dispatch overhead removal against our own PyTorch/`torch.compile` implementations using the same SRAM kernel; long-context Hopper/Blackwell runs should use the `fla_dplr` (`flash-linear-attention`) backend wired into `training_zero/gendelta_ops.py`.

## Build & Quickstart

### Windows (MSVC + CMake — CPU Inference, Serving & CPU Training)
```powershell
powershell -ExecutionPolicy Bypass -File build.ps1

# 1. Run full native C/C++ unit, 24-digit ALU, VM, tokenizer, live model & BPTT grad-check suite
.\build\Release\dicernn-tests.exe

# 2. Launch native CPU-only streaming Web Chat UI + OpenAI API (http://127.0.0.1:7860)
.\build\Release\dicernn-server.exe --port 7860

# 3. Interactive terminal chat or single-prompt CLI / decode benchmark
.\build\Release\dicernn-cli.exe --chat
.\build\Release\dicernn-cli.exe --prompt "whats 784219*306" --temp 0
.\build\Release\dicernn-cli.exe --bench

# 4. Native CPU training (Hybrid Muon NS5 + WSD) & direct Per-Channel INT8 .dicernn export
.\build\Release\dicernn-train.exe --device cpu --d-model 256 --n-layers 4 --n-heads 4 --d-ff 640 --steps 50 --save out_int8.dicernn --export-int8
```

### Linux with NVIDIA CUDA (Native GPU Training + Inference, Zero Python)
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDICERNN_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j

# Exact GPU vs CPU mathematical parity check
./build/dicernn-train --parity-check --fp32 --cell gendelta_vfirst

# Train 8L 35.8M GenDeltaVFirst Pure-RNN with Hybrid Muon NS5 + WSD & export Per-Channel INT8 .dicernn
./build/dicernn-train --device gpu --cell gendelta_vfirst --d-model 512 --n-layers 8 --n-heads 8 --d-ff 1344 --vocab 8192 --batch 16 --seq-len 512 --grad-accum 2 --steps 100 --optimizer muon --schedule wsd --save dice_8l_int8.dicernn --export-int8
./build/dicernn-cli -m dice_8l_int8.dicernn --bench
```

### Linux with AMD ROCm HIP (Native GPU Training via `hipcc` + `rocBLAS`, Zero Python)
```bash
# Supports RDNA 3 (gfx1100), RDNA 4 (gfx1200/gfx1201), CDNA 2/3 (gfx90a/gfx942)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDICERNN_ENABLE_HIP=ON -DDICERNN_HIP_ARCH="gfx1201"
cmake --build build -j

./build/dicernn-train --parity-check --fp32 --cell gendelta_vfirst
./build/dicernn-train --device gpu --cell gendelta_vfirst --d-model 512 --n-layers 8 --n-heads 8 --d-ff 1344 --vocab 8192 --batch 16 --seq-len 512 --grad-accum 2 --steps 100 --optimizer muon --schedule wsd --save dice_8l_int8.dicernn --export-int8
```
