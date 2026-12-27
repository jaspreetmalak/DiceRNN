#pragma once

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "dicernn/alu_expert.hpp"
#include "dicernn/format.h"
#include "dicernn/tokenizer.hpp"
#include "dicernn/vm_expert.hpp"

namespace dicernn {

class ThreadPool;

/* Non-owning tensor view pointing directly into zero-copy mmap buffer */
struct LinearView {
    int            in_dim  = 0;
    int            out_dim = 0;
    uint32_t       dtype   = DICERNN_DTYPE_F32;
    const float*    w_f32  = nullptr;
    const uint16_t* w_f16  = nullptr;
    const int8_t*   w_i8   = nullptr;
    const float*    qscale = nullptr;
    const int32_t*  qrowsum = nullptr;
    const float*    bias   = nullptr;

    bool valid() const { return in_dim > 0 && out_dim > 0 && (w_f32 || w_f16 || w_i8); }
};

struct Conv1dView {
    int          dim = 0;
    int          k   = 4;
    const float* weight = nullptr; /* [dim, k] */
    const float* bias   = nullptr; /* [dim] */
};

struct SwiGLUView {
    LinearView w_gate_up; /* [2*d_ff, d_model] */
    LinearView w_down;    /* [d_model, d_ff] */
};

struct SparseMoEView {
    bool                    enabled = false;
    int                     n_experts = 0;
    int                     top_k = 2;
    int                     d_ff_shared = 0;
    int                     d_ff_routed = 0;
    SwiGLUView              shared_expert;
    LinearView              router;
    const float*            router_bias = nullptr;
    std::vector<SwiGLUView> experts;
};

struct BlockWeights {
    int layer_idx = 0;
    const float* norm1_w = nullptr;
    const float* norm2_w = nullptr;

    /* Recurrent cell weights (populated according to cell_kind) */
    LinearView q_proj, k_proj, a_proj, v_proj, g_proj, o_proj;
    Conv1dView conv_q, conv_k, conv_a, conv_v;
    const float* a_scale = nullptr;          /* GenDeltaVFirst [d_model] */
    const float* r_k     = nullptr;          /* Optional v3 RWKV-7 diagonal bonus [H * Dh] */
    LinearView   vres_gate;                  /* layers >= 1 */
    LinearView   gamma_down, gamma_up;       /* KDA / GenDelta / TitansMomentum */
    LinearView   beta_proj;                  /* KDA / TitansMomentum */
    LinearView   beta_e_proj, beta_w_proj;   /* GenDeltaVFirst */
    LinearView   eta_proj;                   /* TitansMomentum */

    /* TTT-MLP & Titans-TTT-MLP specific weights */
    const float* W1_init = nullptr;          /* [H, Dh, Dm] */
    const float* W2_init = nullptr;          /* [H, Dm, Dh] */
    LinearView   lr_proj, wd_proj, mom_proj;
    LinearView   fast_gamma_down, fast_gamma_up;
    LinearView   fast_beta_proj, fast_eta_proj;
    const float* mem_mix = nullptr;          /* TTT-MLP [H] */
    LinearView   mem_mix_proj;               /* Titans-TTT-MLP [H, d_model] */

    const float* head_norm_w = nullptr;      /* [head_dim] */

    /* FFN: either dense SwiGLU or DeepSeek-V3 SparseMoE */
    SwiGLUView    ffn_dense;
    SparseMoEView ffn_moe;

    /* Optional Layer-k Weight-Space Experts */
    std::unique_ptr<CalcExpert> calc_expert;
    std::unique_ptr<VMExpert>   vm_expert;

    /* Optional baked retention nullspace bases [k, D] for Model-Level Live WSP */
    const float* wsp_ret_o  = nullptr; int wsp_ret_o_rank  = 0;
    const float* wsp_ret_h2 = nullptr; int wsp_ret_h2_rank = 0;
};

/* ============================================================================
 * Model-Level Live Self-WSP (Inference-Agnostic, O(1) Memory, 0 Backprop!)
 * Additive low-rank FP32 patches over read-only mmap INT8/FP16 base weights:
 *   y = W_base * x + sum_k (V_k . x) * U_k   with  V_k _|_ U_ret  (FWSP guard)
 * ============================================================================ */
struct ModelWspConfig {
    bool  enabled            = false;
    int   rank               = 6;     /* Low-rank patch slots per layer (o_proj, ffn_h2, out) */
    int   lm_slots           = 64;    /* Sparse O(1) token-row patch slots on lm_head */
    int   ret_rank           = 8;     /* Retention nullspace rank when calibrating online */
    int   n_active_layers    = 4;     /* Top-N layers edited (deepest layers have cleanest credit!) */
    float surprise_threshold = 1.25f; /* Min NLL (nats) before programming weights */
    float lr_backbone        = 0.015f;/* Step size for low-rank backbone patches */
    float lr_lm_head         = 0.85f; /* Step size (nats) for sparse retention-orthogonal lm_head rows */
    float decay              = 0.992f;/* Gentle online decay preventing rank saturation/plateaus */
    float max_patch_norm     = 0.25f; /* Hard trust-region cap per rank-1 factor (zero divergence!) */
    float max_lm_norm        = 4.50f; /* Hard logit-shift trust-region cap per sparse lm_head slot */
};

struct WspLayerPatch {
    int rank = 0;
    int dim  = 0;
    /* o_proj residual patch: dy = sum_k (V_o[k] . y_gated) * U_o[k] */
    std::vector<float> U_o, V_o;
    /* FFN residual patch: dy = sum_k (V_f[k] . h2) * U_f[k] (works for Dense & SparseMoE!) */
    std::vector<float> U_f, V_f;
    /* Last-step cached inputs for self-supervised next-token FWSP update */
    std::vector<float> prev_y_gated;
    std::vector<float> prev_h2;
    /* Optional online-calibrated retention nullspace basis [ret_rank, dim] */
    int ret_o_rank = 0, ret_h2_rank = 0;
    std::vector<float> ret_o, ret_h2;
};

struct WspLmSlot {
    int32_t token_id = -1;
    uint32_t hits    = 0;
    std::vector<float> delta; /* [D] additive delta on lm_head row[token_id], orthogonal to ret_out */
};

struct ModelWspState {
    ModelWspConfig cfg;
    bool adapting      = false; /* True while ingesting real observed input tokens; false during self-decode */
    bool has_prev      = false; /* True when prev_h_norm & prev_logits_top are valid for next-token surprise */
    int  active_start  = 0;     /* First layer index edited (L - n_active_layers) */

    /* Pre-readout low-rank patch on h_norm [rank, D] */
    std::vector<float> U_out, V_out;
    std::vector<float> prev_h_norm;
    /* Online-calibrated retention nullspace on h_norm [ret_out_rank, D] */
    int ret_out_rank = 0;
    std::vector<float> ret_out;

    /* Sparse O(1) lm_head token-row patch bank (works even on V=151,936 with 0.005ms overhead!) */
    std::vector<WspLmSlot> lm_slots;

    /* Compact summary of previous step's logits for O(K*D) exact forward credit */
    static constexpr int TOP_K = 16;
    int32_t prev_top_ids[TOP_K]   = {};
    float   prev_top_probs[TOP_K] = {};
    float   prev_lse              = 0.0f;
    float   prev_max_logit        = 0.0f;
    /* Optional full prev logits buffer (only kept while adapting=true to look up exact z[actual_tid]) */
    std::vector<float> prev_logits;

    /* Live telemetry */
    uint64_t tokens_observed = 0;
    uint64_t edits_applied   = 0;
    double   ema_surprise    = 0.0;
    float    last_surprise   = 0.0f;
    float    max_active_norm = 0.0f;
};

/* Per-layer O(1) recurrent state */
struct LayerState {
    /* Causal Conv1d(k=4) ring histories: [dim * (k - 1)] */
    std::vector<float> cq, ck, ca, cv;
    /* Matrix recurrent memory: S [H * Dh * Dh], optional M [H * Dh * Dh] */
    std::vector<float> S, M;
    /* Nonlinear 2-layer MLP neural memory (TTT-MLP / Titans-TTT-MLP): [H * Dh * Dm] */
    std::vector<float> W1, W2, M1, M2;
    /* Chunk buffer for exact online TTT-MLP updates (length 0..chunk_size) */
    int buf_len = 0;
    std::vector<float> bk, bv, blr, bwd, bmom;
    std::vector<uint8_t> brst;

    bool      has_calc = false;
    CalcState calc;
    bool      has_vm = false;
    VMState   vm;

    /* Model-level live WSP patch for this layer (empty when WSP is disabled!) */
    WspLayerPatch wsp;
};

/* Complete O(1) Recurrent Session State (zero KV cache!) */
struct ModelState {
    std::vector<LayerState> layers;
    bool prev_eos = false;
    ModelWspState wsp;
};

struct SampleParams {
    float temperature        = 0.55f;
    float min_p              = 0.12f;
    float top_p              = 0.90f;
    float repetition_penalty = 1.10f;
    float presence_penalty   = 0.10f;
    bool  adaptive_temp      = true;
    float greedy_conf        = 0.65f;
    float greedy_ratio       = 2.0f;
    float greedy_entropy     = 0.90f;
};

class PureRnnModel {
public:
    PureRnnModel();
    ~PureRnnModel();

    PureRnnModel(const PureRnnModel&) = delete;
    PureRnnModel& operator=(const PureRnnModel&) = delete;

    bool load(const std::string& path, int n_threads = 0);
    void unload();

    const DiceRnnHeader& header() const { return hdr_; }
    const Tokenizer& tokenizer() const { return tok_; }
    double file_mb() const { return (double)file_size_ / (1024.0 * 1024.0); }
    double load_seconds() const { return load_s_; }
    double state_memory_kb(int num_loops = 0) const;
    int    effective_layers(int num_loops = 0) const;
    int    num_threads() const;
    std::string model_name() const { return model_name_; }

    ModelState init_state(int num_loops = 0) const;
    void clear_expert_states(ModelState& st) const;
    bool is_expert_reading(const ModelState& st) const;

    /* Model-Level Live Self-WSP API (inference-agnostic, O(1), 0 backprop!) */
    void enable_wsp(ModelState& st, const ModelWspConfig& cfg = ModelWspConfig{}) const;
    void set_wsp_adapting(ModelState& st, bool adapting) const;
    void clear_wsp_patches(ModelState& st) const;
    void calibrate_wsp_retention(ModelState& st, const std::vector<std::string>& anchor_prompts) const;
    bool save_wsp_patch(const ModelState& st, const std::string& path) const;
    bool load_wsp_patch(ModelState& st, const std::string& path) const;

    /* Run 1 exact O(1) recurrent step: advances state in-place and writes logits[vocab_size] */
    void step(
        int32_t token_id,
        ModelState& st,
        float* logits_out,
        bool isolate_docs = true,
        std::vector<ExpertEvent>* trace_log = nullptr,
        int num_loops = 0
    ) const;

    /* Fact-safe adaptive sampler (identical logic to models/pure_rnn.py::sample_logits) */
    int32_t sample(
        const float* logits,
        const std::vector<int32_t>& recent_gen_tokens,
        const SampleParams& params,
        std::mt19937& rng,
        bool force_greedy = false
    ) const;

    /* Format ChatML / Instruct prompt identically to serve/app.py */
    struct ChatMsg {
        std::string role;
        std::string content;
    };
    std::string format_prompt(const std::string& prompt, const std::string& mode, const std::vector<ChatMsg>& messages) const;
    bool is_stop_token(int32_t tid) const;

private:
    void linear_fwd(const LinearView& lv, const float* x, float* y) const;
    void conv_step(const Conv1dView& cv, const float* x_t, std::vector<float>& hist, bool reset, float* out) const;
    void swiglu_fwd(const SwiGLUView& sw, const float* x, float* out) const;
    void block_step(const BlockWeights& blk, LayerState& lst, float* x, std::vector<float>& v_first, bool reset, std::vector<ExpertEvent>* trace_log, bool wsp_active = false, bool wsp_record = false) const;
    void apply_wsp_online_update(int32_t observed_tid, ModelState& st) const;
    void get_lm_head_row(int32_t tid, float* out_row) const;
    void apply_loop_inject(float* x, const float* x_pre_norm, int loop_idx) const;

    void ttt_mlp_read(const float* q, const float* W1, const float* W2, float* out, int dh, int dm) const;
    void ttt_mlp_update_head(
        const float* k_c, const float* v_c, const float* lr_c,
        float wd_c, float mom_c,
        float* W1, float* W2, float* M1, float* M2,
        const float* W1_0, const float* W2_0,
        int C, int dh, int dm
    ) const;

    DiceRnnHeader hdr_{};
    Tokenizer tok_;
    std::unique_ptr<ThreadPool> pool_;
    std::string model_name_;
    double load_s_ = 0.0;

    /* Zero-copy mmap backing */
    const uint8_t* mmap_base_ = nullptr;
    size_t         file_size_ = 0;
#ifdef _WIN32
    void* win_file_ = nullptr;
    void* win_map_  = nullptr;
#else
    int   fd_ = -1;
#endif

    std::unordered_map<std::string, const DiceRnnTensorEntry*> tensor_dir_;

    /* Embeddings & Output Head */
    uint32_t        tok_emb_dtype_ = DICERNN_DTYPE_F16;
    const float*    tok_emb_f32_   = nullptr;
    const uint16_t* tok_emb_f16_   = nullptr;
    const float*    norm_f_w_      = nullptr;
    LinearView      lm_head_;
    const float*    wsp_ret_out_   = nullptr;
    int             wsp_ret_out_rank_ = 0;

    /* Blocks */
    std::vector<BlockWeights> blocks_;

    /* Optional Design-A Looped Depth weights */
    bool         is_looped_ = false;
    int          p_end_ = 0;
    int          c_start_ = 0;
    const float* loop_step_emb_  = nullptr;
    int          loop_step_rows_ = 0;
    const float* loop_state_norm_w_ = nullptr;
    const float* loop_pre_norm_w_   = nullptr;
    LinearView   loop_inject_gate_;
    LinearView   loop_adapter_;
};

} // namespace dicernn
