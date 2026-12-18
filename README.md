# DiceRNN — 100% Native C/C++ (+ CUDA/HIP) Pure-RNN Engine (`0` Attention · `0` KV Cache · `0` Python)

A zero-dependency **C11 / C++20 + CUDA/HIP** implementation of the **Dice Pure-RNN** architecture family — **zero Python, zero PyTorch, zero Transformer self-attention layers, zero KV cache, constant $O(1)$ recurrent state**, embedded **weight-compiled 24-digit `CalcExpert` & `VMExpert`**, **AVX-512 / AVX2 SIMD Per-Channel INT8 + FP16 CPU kernels**, **zero-copy `mmap` `.dicernn` binary weights**, a native **HTTP/SSE Web Chat UI + OpenAI API server**, and a **full native CPU & CUDA/HIP GPU training engine (`dicernn-train`)** with analytical BPTT, **Hybrid Muon NS5 + AdamW**, **WSD** (`1-sqrt` cooldown), and direct FP16 / Per-Channel INT8 `.dicernn` export.

## Native C/C++ GPU Training Benchmarks (NVIDIA Tesla T4 `sm_75` · `T=512` · `16,384 tok/step` · Full BPTT)

| Training Stack (`8L d=512 H=8 Dh=64 d_ff=1344 V=8192`, `~36M` active) | Optimizer | Throughput | Step Time | Peak VRAM | Speedup vs PyTorch |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch 2.14 Eager (pure Python recurrence, `B=16×2`) | AdamW | **OOM** | OOM | `>14.56 GB` | — |
| Old PyTorch Eager + custom CUDA GenDelta kernel (`Phase-1`) | Hybrid Muon | `5,412 tok/s` | `3,027 ms` | `12.29 GB` | `1.00×` |
| Old PyTorch 8L Dense Pure-RNN + custom CUDA kernel | Hybrid Muon | `8,770 tok/s` | `1,868 ms` | `3.72 GB`* | `1.62×` |
| Old PyTorch `torch.compile` + SRAM BF16 + TC Muon (`Phase-3B`) | Hybrid Muon | `9,415 tok/s` | `1,740 ms` | `10.37 GB` | `1.74×` |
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
│   ├── model.hpp                    # All 5 Pure-RNN cells, SparseMoE, Looped depth, O(1) state & sampler
│   ├── train.hpp                    # Native CPU & GPU training engine, Hybrid Muon NS5, .dicernn exporter
│   └── server.hpp                   # Native HTTP/1.1 + SSE Web UI & OpenAI API server
├── src/
│   ├── ops.c                        # Hand-tuned C11 AVX-512 / AVX2 + FMA + F16C kernels
│   ├── threadpool.hpp               # Zero-allocation persistent worker threadpool
│   ├── tokenizer.cpp                # Bit-exact BPE encoder/decoder
│   ├── alu_expert.cpp               # 24-digit Linear+ReLU ALU + CalcRouter + CalcExpert
│   ├── vm_expert.cpp                # VMRouter + VMExpert in-weight bytecode execution
│   ├── model.cpp                    # Zero-copy mmap loader + Pure-RNN runtime
│   ├── train_cpu.cpp                # Exact analytical BPTT, Hybrid Muon NS5, WSD, .dicernn saver
│   ├── server.cpp                   # Multi-threaded HTTP/SSE server + embedded Dice UI
│   ├── cli_main.cpp                 # `dicernn-cli` (prompt, interactive chat, benchmark)
│   ├── server_main.cpp              # `dicernn-server` (Web UI + OpenAI API on CPU)
│   └── train_main.cpp               # `dicernn-train` (CPU & CUDA/HIP training + grad/parity checks)
├── kernels/                         # Native CUDA/HIP GPU training engine + 6 standalone kernel suites
├── tests/
│   └── test_dicernn.cpp             # Unit, ALU, VM, tokenizer, live 3-model & finite-diff BPTT tests
├── docs/                            # Pretraining ablations & architecture design guide
├── paper/                           # Overleaf / arXiv-ready LaTeX research paper
└── results_pure_frontier/           # Saved JSON benchmark & live audit metrics
```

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
