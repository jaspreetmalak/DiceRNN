#pragma once

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "dicernn/format.h"
#include "dicernn/tokenizer.hpp"

namespace dicernn {

class ThreadPool;

struct TrainConfig {
    /* Model architecture (100% pure RNN, 0 attention, 0 KV cache) */
    int vocab_size   = 8192;
    int d_model      = 512;
    int n_layers     = 8;
    int n_heads      = 8;
    int d_ff         = 1344;
    int conv_kernel  = 4;
    int gamma_rank   = 0;       /* 0 -> auto max(16, d_model / 8) */
    uint32_t cell_kind = DICERNN_CELL_GENDELTA_VFIRST;
    bool tie_weights = true;
    bool qkv_bias    = false;
    float rms_norm_eps = 1e-6f;
    int32_t eos_id   = 0;
    bool isolate_docs = true;

    /* Optimization & Schedule */
    int batch_size   = 4;
    int seq_len      = 128;
    int grad_accum   = 1;
    int steps        = 100;
    int warmup_steps = 10;
    float lr         = 3e-4f;
    float min_lr_ratio = 0.1f;
    float weight_decay = 0.1f;
    float beta1      = 0.9f;
    float beta2      = 0.95f;
    float eps        = 1e-8f;
    float grad_clip  = 1.0f;
    float hard_token_alpha = 0.0f; /* 0 = standard CE, >0 = hard-token focusing */

    /* Hybrid Muon + AdamW */
    std::string optimizer = "muon"; /* "muon" or "adamw" */
    float muon_lr_mult    = 1.0f;
    float muon_momentum   = 0.95f;
    int   muon_ns_steps   = 5;

    /* LR Schedule */
    std::string schedule  = "wsd";  /* "wsd" (1-sqrt cooldown) or "cosine" */
    float wsd_decay_frac  = 0.20f;

    /* Runtime & Precision */
    uint32_t seed         = 42;
    int n_threads         = 0;      /* 0 -> auto */
    bool gpu_fp16_tc      = true;   /* FP16 Tensor Cores + FP32 master weights on GPU */
};

/* A single trainable FP32 parameter tensor with optimizer state */
struct TrainParam {
    std::string name;
    int ndim = 0;
    int shape[4] = {0, 0, 0, 0};
    size_t numel = 0;
    bool is_2d_hidden = false; /* True -> Muon NS5 orthogonalized update */
    bool no_decay     = false; /* True -> skip decoupled weight decay (1D/bias/norm) */

    std::vector<float> data;
    std::vector<float> grad;
    std::vector<float> m;      /* AdamW 1st moment OR Muon momentum buffer */
    std::vector<float> v;      /* AdamW 2nd moment (unused when Muon is active on this param) */
};

struct TrainLinear {
    TrainParam* weight = nullptr; /* [out_dim, in_dim] */
    TrainParam* bias   = nullptr; /* [out_dim] or nullptr */
    int out_dim = 0;
    int in_dim  = 0;
};

struct TrainConv1d {
    TrainParam* weight = nullptr; /* [dim, 4] */
    TrainParam* bias   = nullptr; /* [dim] */
    int dim = 0;
    int k   = 4;
};

struct TrainBlock {
    int layer_idx = 0;
    TrainParam* norm1_w = nullptr;
    TrainParam* norm2_w = nullptr;

    TrainLinear q_proj, k_proj, a_proj, v_proj, g_proj, o_proj;
    TrainConv1d conv_q, conv_k, conv_a, conv_v;
    TrainParam* a_scale     = nullptr; /* GenDeltaVFirst [D] */
    TrainLinear vres_gate;             /* layers >= 1, non-KDA */

    TrainLinear gamma_down, gamma_up;
    TrainLinear beta_proj;             /* KDA / TitansMomentum */
    TrainLinear beta_e_proj, beta_w_proj; /* GenDeltaVFirst */
    TrainLinear eta_proj;              /* TitansMomentum */

    TrainParam* head_norm_w = nullptr; /* [Dh] */

    TrainLinear ffn_gate_up;           /* [2*d_ff, D] */
    TrainLinear ffn_down;              /* [D, d_ff] */
};

/* Pure C++ Token Dataset (supports .bin uint16/uint32 shards, .txt files, and synthetic benchmarks) */
class TokenDataset {
public:
    bool load_bin_u16(const std::string& path);
    bool load_bin_u32(const std::string& path);
    bool load_text_file(const std::string& path, const Tokenizer& tok, int32_t eos_id);
    bool load_text_bytes(const std::string& path, int vocab_size, int32_t eos_id);
    void generate_synthetic(size_t n_tokens, int vocab_size, int32_t eos_id, uint32_t seed = 1337);

    size_t size() const { return tokens_.size(); }
    const std::vector<int32_t>& tokens() const { return tokens_; }

    void sample_batch(
        int B, int T, std::mt19937& rng,
        std::vector<int32_t>& x_out,
        std::vector<int32_t>& y_out
    ) const;

private:
    std::vector<int32_t> tokens_;
};

/* Pure C++ Trainable Pure-RNN Model (CPU Forward/BPTT Backward + AdamW/Muon + .dicernn I/O) */
class TrainablePureRNN {
public:
    explicit TrainablePureRNN(const TrainConfig& cfg);
    ~TrainablePureRNN();

    TrainablePureRNN(const TrainablePureRNN&) = delete;
    TrainablePureRNN& operator=(const TrainablePureRNN&) = delete;

    const TrainConfig& config() const { return cfg_; }
    uint64_t total_params() const { return total_params_; }
    int gamma_rank() const { return gamma_rank_; }

    std::vector<std::unique_ptr<TrainParam>>& params() { return params_; }
    const std::vector<std::unique_ptr<TrainParam>>& params() const { return params_; }
    const std::vector<TrainBlock>& blocks() const { return blocks_; }
    const TrainParam* tok_emb() const { return tok_emb_; }
    TrainParam* tok_emb() { return tok_emb_; }
    const TrainParam* norm_f_w() const { return norm_f_w_; }
    TrainParam* norm_f_w() { return norm_f_w_; }
    const TrainLinear& lm_head() const { return lm_head_; }
    TrainLinear& lm_head() { return lm_head_; }

    /* Initialize weights with stable RNN/GenDelta scaling */
    void init_weights(uint32_t seed);

    /* Load weights from an existing .dicernn checkpoint (FP32 / FP16 / INT8 dequantized to FP32) */
    bool load_from_dicernn(const std::string& path);

    /* Export trained weights directly to native .dicernn (FP16 or Per-Channel Symmetric INT8!)
     * If donor_tok_dicernn is non-empty, copies its embedded DTOK tokenizer blob;
     * otherwise embeds a valid byte-level ASCII DTOK blob so dicernn-cli/server can load it immediately. */
    bool save_dicernn(
        const std::string& out_path,
        bool quantize_int8 = false,
        const std::string& donor_tok_dicernn = ""
    ) const;

    /* Zero all parameter gradients */
    void zero_grad();

    /* Exact analytical CPU Forward + BPTT Backward (accumulates into param.grad!).
     * Returns scalar cross-entropy loss (unscaled mean over B*T tokens). */
    float forward_backward_cpu(
        const int32_t* x_ids,
        const int32_t* y_ids,
        int B, int T,
        float loss_scale = 1.0f
    );

    /* Forward-only evaluation metrics & optional activation snapshot (for Self-WSP / FWSP) */
    struct ForwardEvalResult {
        float  loss          = 0.0f; /* Mean cross-entropy loss over scored tokens */
        double loss_f64      = 0.0;  /* Full double-precision cross-entropy sum / n_scored */
        float  accuracy      = 0.0f; /* Exact top-1 next-token accuracy over scored tokens */
        float  mean_margin   = 0.0f; /* Mean (logit[target] - max_{v!=target} logit[v]) */
        int    n_scored      = 0;
    };
    struct ForwardActSnapshot {
        int N = 0;
        std::vector<std::vector<float>> h1;      /* [L][N * D] inputs to q/k/a/v/g/vres/gamma_down/beta */
        std::vector<std::vector<float>> y_gated; /* [L][N * D] inputs to o_proj */
        std::vector<std::vector<float>> h2;      /* [L][N * D] inputs to ffn.w_gate_up */
        std::vector<std::vector<float>> ffn_mid; /* [L][N * F] inputs to ffn.w_down */
        std::vector<float>              h_final; /* [N * D]    inputs to lm_head */
        /* Optional forward-only output error statistics on scored tokens (0 backprop!) */
        std::vector<int>                scored_indices; /* indices n in [0, N) where mask==1 */
        std::vector<float>              err_logits;     /* [n_scored * V]: (one_hot(y) - softmax(z)) / n_scored */
        std::vector<float>              err_resid;      /* [n_scored * D]: err_logits @ W_lm_head */
    };

    /* Exact CPU Forward-Only Evaluation (zero backprop; optional token mask & activation capture) */
    ForwardEvalResult forward_eval_cpu(
        const int32_t* x_ids,
        const int32_t* y_ids,
        int B, int T,
        const uint8_t* score_mask = nullptr,
        ForwardActSnapshot* acts_out = nullptr
    ) const;

    /* Exact CPU Forward-Only (returns mean cross-entropy loss; used for eval & grad-check) */
    float forward_loss_cpu(
        const int32_t* x_ids,
        const int32_t* y_ids,
        int B, int T
    );

    /* Global L2 gradient norm clipping (returns pre-clip global norm) */
    float clip_grad_norm(float max_norm);

    /* LR schedule (WSD 1-sqrt cooldown or Cosine) */
    float compute_lr(int step) const;

    /* Optimizer update on CPU (AdamW or Hybrid Muon NS5 + AdamW) */
    void optimizer_step_cpu(float lr);

    int step_count() const { return opt_step_; }

private:
    TrainParam* add_param(
        const std::string& name,
        int ndim, int s0, int s1, int s2, int s3,
        bool is_2d_hidden, bool no_decay
    );
    TrainLinear add_linear(
        const std::string& prefix,
        int out_dim, int in_dim,
        bool with_bias, bool is_2d_hidden
    );
    TrainConv1d add_conv1d(const std::string& prefix, int dim, int k);

    /* Parallel CPU GEMM helper: C[M,N] = (accum?C:0) + op(A)[M,K] * op(B)[K,N] */
    void gemm_mt(
        const float* A, const float* B, float* C,
        int M, int N, int K,
        int transA, int transB, int accum
    ) const;

    /* Linear helpers for batched [N, in] -> [N, out] */
    void linear_fwd_bt(const TrainLinear& lin, const float* X, float* Y, int N) const;
    void linear_bwd_bt(const TrainLinear& lin, const float* X, const float* dY, float* dX, int N, bool accum_dx) const;

    TrainConfig cfg_;
    int gamma_rank_ = 64;
    uint64_t total_params_ = 0;
    int opt_step_ = 0;

    std::unique_ptr<ThreadPool> pool_;
    std::vector<std::unique_ptr<TrainParam>> params_;
    TrainParam* tok_emb_ = nullptr;
    TrainParam* norm_f_w_ = nullptr;
    TrainLinear lm_head_;
    std::vector<TrainBlock> blocks_;
};

/* ============================================================================
 * Native GPU Training Backend (CUDA / cuBLAS + ROCm HIP / rocBLAS)
 * Implemented in kernels/train_gpu.cu when compiled with CUDA or HIP.
 * ============================================================================ */
bool gpu_training_available();
std::string gpu_device_summary();

class GpuTrainer {
public:
    explicit GpuTrainer(TrainablePureRNN& model);
    ~GpuTrainer();

    GpuTrainer(const GpuTrainer&) = delete;
    GpuTrainer& operator=(const GpuTrainer&) = delete;

    /* Zero GPU gradients */
    void zero_grad();

    /* Run 1 microbatch forward + BPTT backward on GPU (accumulates into GPU grads).
     * Returns scalar mean CE loss over B*T tokens. */
    float forward_backward(
        const int32_t* x_ids,
        const int32_t* y_ids,
        int B, int T,
        float loss_scale = 1.0f
    );

    /* Clip global grad norm + run AdamW or Hybrid Muon NS5 + refresh FP16 weight cache on GPU.
     * Returns pre-clip global grad norm. */
    float optimizer_step(float lr);

    /* Full synchronized GPU training step (handles grad_accum microbatches).
     * x_batches / y_batches each have size [grad_accum * B * T]. */
    float train_step(
        const int32_t* x_batches,
        const int32_t* y_batches,
        int B, int T, int grad_accum,
        float lr,
        float* out_gnorm = nullptr
    );

    /* Copy master FP32 weights or FP32 gradients from GPU back to host TrainablePureRNN */
    void sync_weights_to_host(TrainablePureRNN& model) const;
    void sync_grads_to_host(TrainablePureRNN& model) const;

    double allocated_vram_mb() const;
    double peak_vram_mb() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace dicernn
