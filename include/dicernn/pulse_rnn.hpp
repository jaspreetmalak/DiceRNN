#pragma once

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace dicernn {

class ThreadPool;

struct PulseParam {
    std::string name;
    int rows = 0;
    int cols = 0;
    bool decay = true;
    std::vector<float> data;
    std::vector<float> grad;
    std::vector<float> m;
    std::vector<float> v;
};

struct PulseLinear {
    int in_dim = 0;
    int out_dim = 0;
    bool has_bias = false;
    PulseParam weight;
    PulseParam bias;
};

/* ============================================================================
 * Tokenizer-Free Pure-RNN Architecture Discovery Suite (0 Tokenizer, 0 Attn)
 *
 * Implements 5 apples-to-apples byte-level Pure-RNN architectures sharing the
 * exact same AVX-512 GenDeltaVFirst recurrent blocks, AdamW optimizer, and
 * exact analytical BPTT engine:
 *   1. FLAT_BYTE    : MambaByte-style flat byte-level Pure-RNN (100% trunk)
 *   2. FIXED_PATCH  : MegaByte-style fixed stride P=4 byte patching (25% trunk)
 *   3. HNET_COSINE  : H-Net-style cosine boundary router + EMA dechunker
 *   4. BLT_ENTROPY  : BLT-style pure endogenous surprise threshold router
 *   5. PULSE_RNN    : Discovered PC-HRNN — Causal Multi-Scale Hash-Ngram Stem
 *                     + Endogenous Predictive-Coding Hybrid Event Router
 *                     + Lossless O(1) Intra-Chunk Associative Folding
 *                     + Event-Driven Heavy GenDeltaVFirst Trunk (0 inter-pulse decay)
 *                     + Top-Down Chunk-Conditioned FiLM + Byte-Offset Decoder
 *                     + Residual Predictive-Coding Byte Head
 * ============================================================================ */

enum TokenizerFreeArch {
    ARCH_FLAT_BYTE    = 0,
    ARCH_FIXED_PATCH  = 1,
    ARCH_HNET_COSINE  = 2,
    ARCH_BLT_ENTROPY  = 3,
    ARCH_PULSE_RNN    = 4
};

const char* arch_name(TokenizerFreeArch a);

struct PulseConfig {
    TokenizerFreeArch arch = ARCH_PULSE_RNN;

    /* Fast byte-clock encoder & decoder dimensions */
    int d_byte        = 96;
    int n_heads_byte  = 3;
    int d_ff_byte     = 256;
    int enc_layers    = 1;
    int dec_layers    = 1;

    /* Event-driven heavy semantic trunk dimensions */
    int d_main        = 192;
    int n_heads_main  = 4;
    int d_ff_main     = 512;
    int main_layers   = 3;

    int conv_kernel   = 4;
    float rms_eps     = 1e-5f;

    /* Causal rolling multi-scale byte n-gram hash tables (0 tokenizer!) */
    bool use_hash_ngram = true;
    int  hash2_buckets  = 1024;
    int  hash3_buckets  = 2048;
    int  hash4_buckets  = 2048;

    /* PulseRNN ablation toggles (for exact component attribution) */
    bool use_chunk_folding   = true;  /* Lossless O(1) intra-chunk folding vs boundary-only drop */
    bool use_film_decoder    = true;  /* Top-down FiLM + intra-chunk offset emb vs plain additive */
    bool use_pc_residual     = true;  /* Residual predictive-coding logit sum (l_fast + l_dec) */
    bool stop_grad_surprise  = true;  /* Detach endogenous surprise into router (keeps sensor honest) */

    /* Event routing & compression control */
    int   fixed_patch_size   = 4;     /* Stride for ARCH_FIXED_PATCH */
    int   max_chunk_span     = 16;    /* Safety cap preventing infinite silence */
    float target_pulse_rate  = 0.25f; /* Target fraction of bytes triggering heavy trunk (~4 bytes/pulse) */
    float lambda_fast_ce     = 0.25f; /* Auxiliary local predictive-coding sensor CE weight */
    float lambda_rate        = 2.0f;  /* Soft firing-rate regularizer weight */
    float blt_entropy_thresh = 2.15f; /* Threshold (nats) for ARCH_BLT_ENTROPY */

    /* Optimizer hyperparameters */
    float weight_decay       = 0.02f;
    float beta1              = 0.9f;
    float beta2              = 0.95f;
    float eps                = 1e-8f;
    uint32_t seed            = 42;
};

struct PulseStepMetrics {
    double total_loss   = 0.0;
    float  byte_nll     = 0.0f; /* Final byte cross-entropy (nats) */
    float byte_bpb     = 0.0f; /* Exact Bits-Per-Byte = byte_nll / ln(2) */
    float fast_bpb     = 0.0f; /* Local fast predictive-coding sensor BPB */
    float pulse_rate   = 1.0f; /* Fraction of bytes that fired the heavy trunk */
    float bytes_per_pulse = 1.0f;
};

struct PulseEvalResult {
    float byte_nll        = 0.0f;
    float byte_bpb        = 0.0f;
    float fast_bpb        = 0.0f;
    float accuracy        = 0.0f;
    float pulse_rate      = 1.0f;
    float bytes_per_pulse = 1.0f;
    int   n_bytes         = 0;
    int   n_pulses        = 0;
};

/* Per-layer O(1) recurrent state for streaming byte-by-byte inference */
struct PulseBlockState {
    std::vector<float> cq, ck, ca, cv; /* [D * (k-1)] */
    std::vector<float> S;              /* [H * Dh * Dh] */
};

/* Complete O(1) streaming inference state (0 KV cache, 0 tokenizer!) */
struct PulseInferState {
    std::vector<PulseBlockState> enc_layers;
    std::vector<PulseBlockState> main_layers;
    std::vector<PulseBlockState> dec_layers;

    uint8_t prev_bytes[3] = {0, 0, 0};
    int     step_idx      = 0;
    int     bytes_since_pulse = 0;
    bool    prev_pulsed   = false;
    bool    has_prev_fast = false;

    std::vector<float> prev_fast_logits; /* [256] */
    std::vector<float> prev_router_k;    /* [d_byte] */
    std::vector<float> fold_c;           /* [d_byte] */
    std::vector<float> z_bar;            /* [d_main] */
    uint64_t total_bytes  = 0;
    uint64_t total_pulses = 0;
};

/* Trainable GenDeltaVFirst Pure-RNN block supporting packed variable-length batches */
struct PulseGenDeltaBlock {
    int D = 0, H = 0, Dh = 0, F = 0, gr = 0, k = 4;
    float rms_eps = 1e-5f;

    PulseParam norm1_w, norm2_w, head_norm_w, a_scale;
    PulseLinear q_proj, k_proj, a_proj, v_proj, g_proj, o_proj;
    PulseParam conv_q_w, conv_q_b, conv_k_w, conv_k_b, conv_a_w, conv_a_b, conv_v_w, conv_v_b;
    PulseLinear gamma_down, gamma_up, beta_e_proj, beta_w_proj;
    PulseLinear w_gate_up, w_down;

    void init(int d_model, int n_heads, int d_ff, int conv_k, float eps, std::mt19937& rng,
              std::vector<PulseParam*>& reg, const std::string& prefix);

    /* Forward on packed sequences: seg_offs has size B+1, total rows N = seg_offs[B].
     * Writes output [N * D] and optionally caches activations in `cache` for exact BPTT. */
    struct Cache {
        int N = 0;
        std::vector<int> seg_offs;
        std::vector<float> x_in, h1, h1_rstd;
        std::vector<float> qp, kp, ap, vp, gp;
        std::vector<float> qc_pre, kc_pre, ac_pre, vc_pre;
        std::vector<float> qc_silu, kc_silu, ac_silu, vc_silu, gp_silu;
        std::vector<float> q_hat, k_hat, a_hat, q_invn, k_invn, a_invn, a_raw;
        std::vector<float> gd_pre, gd_silu, gamma_pre, gamma, be_pre, be, bw_pre, bw;
        std::vector<float> S_hist; /* [N * H * Dh * Dh] state AFTER step t */
        std::vector<float> y_rec, yn_norm, yn_rstd, yn_gated;
        std::vector<float> x1, h2, h2_rstd;
        std::vector<float> gu, mid;
    };

    void forward(const float* x_in, const std::vector<int>& seg_offs, float* x_out,
                 Cache* cache, ThreadPool& pool) const;

    void backward(const float* dx_out, const Cache& cache, float* dx_in,
                  ThreadPool& pool);

    /* Exact O(1) single-step streaming forward */
    void step_infer(const float* x_in, PulseBlockState& st, float* x_out) const;
};

class PulseRnnModel {
public:
    explicit PulseRnnModel(const PulseConfig& cfg, int n_threads = 0);
    ~PulseRnnModel();

    const PulseConfig& config() const { return cfg_; }
    uint64_t num_params() const { return total_params_; }
    uint64_t active_params_per_byte() const;
    double   state_memory_kb() const;
    const std::vector<PulseParam*>& params() const { return params_; }

    void zero_grad();

    /* Exact analytical Forward + BPTT Backward on raw UTF-8 byte sequences x[B, T] -> y[B, T] */
    PulseStepMetrics forward_backward(
        const uint8_t* x_bytes,
        const uint8_t* y_bytes,
        int B, int T
    );

    /* Exact Forward-Only Evaluation (no grad accumulation; returns exact BPB & pulse telemetry) */
    PulseEvalResult forward_eval(
        const uint8_t* x_bytes,
        const uint8_t* y_bytes,
        int B, int T,
        std::vector<uint8_t>* boundary_mask_out = nullptr
    ) const;

    float clip_grad_norm(float max_norm);
    void  optimizer_step(float lr);

    /* Exact O(1) streaming inference API (0 KV cache, 0 tokenizer!) */
    PulseInferState init_infer_state() const;
    void step_infer(uint8_t byte_in, PulseInferState& st, float* logits_256_out) const;

    /* Autonomous boundary segmentation visualization: inserts '|' wherever heavy trunk fires */
    std::string visualize_boundaries(const std::string& text, float* out_rate = nullptr) const;

    /* Live streaming UTF-8 byte-by-byte generation */
    std::string generate(const std::string& prompt, int max_bytes, float temperature, uint32_t seed) const;

    /* Central finite-difference verification of exact analytical BPTT gradients */
    struct GradCheckResult {
        bool        passed = false;
        int         n_checked = 0;
        float       max_abs_err = 0.0f;
        float       max_rel_err = 0.0f;
        std::string worst_param;
    };
    GradCheckResult grad_check(int B = 2, int T = 12, float eps = 5e-4f);

private:
    void embed_bytes_fwd(const uint8_t* x_bytes, int B, int T, float* out,
                         std::vector<uint32_t>* h2_idx = nullptr,
                         std::vector<uint32_t>* h3_idx = nullptr,
                         std::vector<uint32_t>* h4_idx = nullptr) const;
    void embed_bytes_bwd(const float* dout, const uint8_t* x_bytes, int B, int T,
                         const std::vector<uint32_t>& h2_idx,
                         const std::vector<uint32_t>& h3_idx,
                         const std::vector<uint32_t>& h4_idx);

    PulseConfig cfg_;
    std::unique_ptr<ThreadPool> pool_;
    std::vector<PulseParam*> params_;
    uint64_t total_params_ = 0;
    int opt_step_ = 0;

    /* Byte + Causal Rolling Multi-Scale Hash-Ngram Stem (0 tokenizer!) */
    PulseParam byte_emb_;   /* [256, d_stem] */
    PulseParam hash2_emb_;  /* [H2,  d_stem] */
    PulseParam hash3_emb_;  /* [H3,  d_stem] */
    PulseParam hash4_emb_;  /* [H4,  d_stem] */
    PulseParam hash_alpha_; /* [3] learnable scales for 2,3,4-gram hashes */

    /* Fast Byte-Clock Encoder (used in all hierarchical architectures) */
    std::vector<PulseGenDeltaBlock> enc_blocks_;

    /* Endogenous Predictive-Coding Fast Byte Sensor (256-way, <0.5% FLOPs) */
    PulseParam  fast_norm_w_;
    PulseLinear fast_head_; /* [256, d_byte] */

    /* Learned Hybrid Event Boundary Router */
    PulseLinear router_q_;   /* [d_byte, d_byte] */
    PulseLinear router_k_;   /* [d_byte, d_byte] */
    PulseParam  router_wh_;  /* [d_byte] */
    PulseParam  router_cfg_; /* [4]: [w_s, w_delta, w_tau, b_g] */

    /* Lossless O(1) Intra-Chunk Associative Folder + Up-Projections */
    PulseLinear fold_val_;   /* [d_byte, d_byte] */
    PulseLinear fold_lam_;   /* [d_byte, d_byte] (with bias) */
    PulseParam  up_norm_h_;  /* [d_byte] */
    PulseParam  up_norm_c_;  /* [d_byte] */
    PulseLinear up_proj_h_;  /* [d_main, d_byte] */
    PulseLinear up_proj_c_;  /* [d_main, d_byte] */

    /* Event-Driven Heavy Semantic Trunk (GenDeltaVFirst, ticks ONLY on pulses!) */
    std::vector<PulseGenDeltaBlock> main_blocks_;

    /* Top-Down Chunk-Conditioned FiLM + Byte-Offset + Fast Byte Decoder */
    PulseParam  z_norm_w_;   /* [d_main] */
    PulseLinear down_film_;  /* [2 * d_byte, d_main] (or [d_byte, d_main] when !use_film_decoder) */
    PulseParam  off_emb_;    /* [16, d_byte] intra-chunk byte-offset embedding */
    std::vector<PulseGenDeltaBlock> dec_blocks_;

    /* Final 256-Byte Readout (Residual Predictive-Coding Head) */
    PulseParam  out_norm_w_; /* [d_out] */
    PulseLinear out_head_;   /* [256, d_out] */
};

} // namespace dicernn
