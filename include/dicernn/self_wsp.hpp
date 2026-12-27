#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "dicernn/train.hpp"

namespace dicernn {

/* ============================================================================
 * Self-WSP & Self-WSP+ (Plateau-Fixed Weight-Space Programming)
 * Pure C++20, 0 External Dependencies, 100% Forward-Only (0 Backprop!)
 *
 * Implements:
 *   1. WSP_VANILLA    — Faithfully reproduces arXiv:2611.28833 (Ling et al., 2026)
 *                       layer-ordered catalog, coarse scalar edits, greedy static
 *                       practice-split hill-climbing (exhibits the plateau & drift bug).
 *   2. WSP_RANDOM     — Random-WSP baseline from arXiv:2611.28833.
 *   3. WSP_FIXED_PLUS — Plateau-fixed Self-WSP+ combining 5 forward-only fixes:
 *                       (1) Causal forward sensitivity + UCB1 meta-bandit selection
 *                       (2) Multi-rank antithetic directional subspace edits (dW = U V^T)
 *                       (3) Continuous loss/margin surrogate + rotating practice + val gate
 *                       (4) Retention-orthogonal subspace projection (FWSP, arXiv:2611.34612)
 *                       (5) Closed-loop adaptive editor ledger (trust-region + edit momentum)
 * ============================================================================ */

enum WspMode {
    WSP_VANILLA    = 0,
    WSP_RANDOM     = 1,
    WSP_FIXED_PLUS = 2
};

enum WspEditOp {
    WSP_OP_SCALE          = 0, /* W *= scalar */
    WSP_OP_ADD            = 1, /* W += scalar */
    WSP_OP_CLAMP          = 2, /* W = clamp(W, -bound, +bound) */
    WSP_OP_ZERO_SLICE     = 3, /* W[start:end] = 0 */
    WSP_OP_VECTOR_DELTA   = 4, /* W += alpha * dir (1D gates / norms / biases) */
    WSP_OP_LOW_RANK_DELTA = 5  /* W += sum_k u_k v_k^T (retention-orthogonal 2D subspace!) */
};

struct WspTensorStats {
    int         param_idx = -1;
    std::string name;
    int         ndim = 0;
    int         shape[4] = {0, 0, 0, 0};
    size_t      numel = 0;
    float       mean = 0.0f;
    float       std_dev = 0.0f;
    float       l2_norm = 0.0f;
    float       min_val = 0.0f;
    float       max_val = 0.0f;

    /* Self-WSP+ Meta-Editor telemetry */
    int         trials = 0;
    int         accepts = 0;
    float       ema_val_gain = 0.0f;
    float       sensitivity = 0.0f;
    float       trust_radius = 0.02f;
    float       ucb_score = 0.0f;
};

struct WspPatch {
    std::string tensor_name;
    WspEditOp   op = WSP_OP_SCALE;
    float       scalar = 1.0f;        /* scale factor / add offset / clamp bound */
    size_t      slice_begin = 0;
    size_t      slice_end = 0;
    int         rank = 0;             /* rank for low-rank delta */
    float       delta_l2_norm = 0.0f;
    std::vector<float> delta;         /* dense materialized delta for VECTOR_DELTA / LOW_RANK_DELTA */
    std::string rationale;

    std::string to_json() const;
    static bool parse_json(const std::string& json_text, WspPatch& out_patch);
};

/* Batch container for practice / val / test / retention splits */
struct WspBatch {
    int B = 0;
    int T = 0;
    std::vector<int32_t> x_ids;
    std::vector<int32_t> y_ids;
    std::vector<uint8_t> score_mask; /* optional: empty -> score all tokens */
};

struct WspDatasetSplits {
    std::vector<WspBatch> practice_batches; /* rotating practice pools (vanilla uses [0] only!) */
    WspBatch              val_batch;        /* held-out validation split */
    WspBatch              test_batch;       /* completely unseen test split */
    WspBatch              retention_batch;  /* retention anchor batch (general capability guard) */
};

/* Forward-only Retention-Orthogonal Subspace Projector (FWSP, arXiv:2611.34612)
 * Extracts top-k right-singular basis U_ret of retention forward activations via
 * deflated power iteration (0 SVD dependencies!) and projects any 2D patch dW
 * orthogonal to span(U_ret): dW_safe = dW - (dW U_ret) U_ret^T. */
class RetentionProjector {
public:
    struct Basis {
        int dim = 0;
        int rank = 0;
        std::vector<float> U; /* [rank, dim] orthonormal rows */
    };

    void build(const TrainablePureRNN::ForwardActSnapshot& snap, int rank_k = 8, int power_iters = 12);

    /* Project delta_W [rows, cols] orthogonal to input-space retention basis of tensor_name.
     * Returns true if a matching retention basis was found and applied. */
    bool project_orthogonal(const std::string& tensor_name, float* delta_W, int rows, int cols) const;

    /* Measure residual leakage ||dW U_ret||_F / (||dW||_F + 1e-12) for unit-test verification */
    float measure_leakage(const std::string& tensor_name, const float* delta_W, int rows, int cols) const;

    const Basis* find_basis_for_tensor(const std::string& tensor_name) const;
    int num_bases() const { return (int)bases_.size(); }

private:
    static Basis extract_top_k(const std::vector<float>& X, int N, int D, int rank_k, int power_iters);
    std::unordered_map<std::string, Basis> bases_;
};

struct WspConfig {
    WspMode  mode                 = WSP_FIXED_PLUS;
    int      rounds               = 24;
    int      probes_per_round     = 4;     /* K antithetic probes (or candidates) per round */
    int      subspace_rank        = 4;     /* rank r for 2D low-rank directional subspace edits */
    float    init_sigma           = 0.03f; /* initial trust-region probe radius */
    float    min_sigma            = 0.002f;
    float    max_sigma            = 0.25f;
    float    momentum_beta        = 0.65f; /* directional weight-edit momentum */
    int      retention_rank       = 8;     /* top-k retention directions protected per layer */
    float    retention_max_drift  = 0.03f; /* max allowed retention loss increase over base */
    float    val_guard_tol        = 0.002f;/* max allowed val-loss noise slack on holdout gate */
    int      vanilla_reject_stop  = 8;     /* vanilla early-stop rejection streak (paper Sec. 3) */
    int      stagnation_restart   = 4;     /* Self-WSP+ trust-region restart after N rejects */
    uint32_t seed                 = 42;
    bool     verbose              = true;
};

struct WspRoundRecord {
    int         round = 0;
    int         fwd_evals_cum = 0;
    bool        accepted = false;
    bool        early_stopped = false;
    std::string target_tensor;
    std::string op_name;
    float       patch_l2_norm = 0.0f;
    float       trust_radius = 0.0f;
    float       practice_loss = 0.0f;
    float       practice_acc  = 0.0f;
    float       val_loss = 0.0f;
    float       val_acc  = 0.0f;
    float       test_loss = 0.0f;
    float       test_acc  = 0.0f;
    float       ret_loss = 0.0f;
    float       delta_val_loss = 0.0f;
    std::string patch_json;
};

struct WspRunSummary {
    WspMode  mode = WSP_FIXED_PLUS;
    int      rounds_completed = 0;
    int      total_accepts = 0;
    int      total_fwd_evals = 0;
    double   elapsed_seconds = 0.0;

    float    init_practice_loss = 0.0f, final_practice_loss = 0.0f;
    float    init_practice_acc  = 0.0f, final_practice_acc  = 0.0f;
    float    init_val_loss      = 0.0f, final_val_loss      = 0.0f;
    float    init_val_acc       = 0.0f, final_val_acc       = 0.0f;
    float    init_test_loss     = 0.0f, final_test_loss     = 0.0f;
    float    init_test_acc      = 0.0f, final_test_acc      = 0.0f;
    float    init_ret_loss      = 0.0f, final_ret_loss      = 0.0f;

    /* Plateau diagnostics: gain in early rounds (1..R/3) vs late rounds (R/3+1..R) */
    float    early_val_gain = 0.0f;
    float    late_val_gain  = 0.0f;
    float    late_test_gain = 0.0f;
    int      unique_tensors_edited = 0;
    float    layer0_share = 0.0f; /* fraction of edits targeting blocks.0.* */

    std::vector<WspRoundRecord> history;
};

/* Build structured JSON catalog of a model's tensors (arXiv:2611.28833 interface) */
std::vector<WspTensorStats> compute_tensor_catalog(const TrainablePureRNN& model);
std::string format_tensor_catalog_json(const std::vector<WspTensorStats>& catalog, int max_entries = 24);

/* Deterministic benchmark generator: associative key-value recall + modular arithmetic task
 * with strictly disjoint Practice (rotating pools), Held-Out Val, Unseen Test, and Retention splits. */
WspDatasetSplits build_wsp_benchmark_splits(
    int vocab_size, int B, int T, int32_t eos_id,
    int n_practice_pools = 4, uint32_t seed = 2026
);

/* Main Self-WSP / Self-WSP+ Controller (100% forward-only, zero backprop!) */
class SelfWspEngine {
public:
    SelfWspEngine(TrainablePureRNN& model, const WspConfig& cfg);

    WspRunSummary run(const WspDatasetSplits& splits);

    /* Apply a single verified JSON patch (e.g., emitted by an external or self-prompted LLM)
     * with optional retention-orthogonal projection and val/retention safety gate! */
    bool apply_verified_json_patch(
        const std::string& patch_json,
        const WspDatasetSplits& splits,
        const RetentionProjector* proj,
        float base_ret_loss,
        float& cur_val_loss,
        WspPatch* out_applied = nullptr
    );

    const std::vector<WspTensorStats>& ledger() const { return ledger_; }
    const RetentionProjector& retention_projector() const { return ret_proj_; }

    static const char* mode_name(WspMode m);
    static const char* op_name(WspEditOp op);
    static bool save_comparison_json(
        const std::string& path,
        const WspRunSummary& vanilla,
        const WspRunSummary& random_wsp,
        const WspRunSummary& fixed_plus
    );

private:
    void refresh_tensor_stats(int pidx);
    void apply_patch_inplace(TrainParam& p, const WspPatch& patch, std::vector<float>& backup) const;
    void revert_patch_inplace(TrainParam& p, const std::vector<float>& backup) const;

    /* Run 1 round of Vanilla Self-WSP or Random-WSP (exact arXiv:2611.28833 reproduction) */
    WspRoundRecord run_round_vanilla_or_random(
        int round_idx,
        const WspDatasetSplits& splits,
        float& best_prac_loss,
        float& best_prac_acc,
        int& reject_streak,
        int& fwd_evals,
        std::mt19937& rng
    );

    /* Run 1 round of Plateau-Fixed Self-WSP+ (all 5 fixes active!) */
    WspRoundRecord run_round_fixed_plus(
        int round_idx,
        const WspDatasetSplits& splits,
        float base_ret_loss,
        float& best_val_loss,
        int& global_stagnation,
        int& fwd_evals,
        std::mt19937& rng
    );

    TrainablePureRNN& model_;
    WspConfig cfg_;
    std::vector<WspTensorStats> ledger_;
    std::vector<std::vector<float>> edit_momentum_; /* per-tensor directional momentum M_p */
    std::unordered_map<std::string, int> name_to_idx_;
    RetentionProjector ret_proj_;
};

} // namespace dicernn
