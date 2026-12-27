#include "dicernn/self_wsp.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
#include <unordered_set>

namespace dicernn {

namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

bool extract_json_string(const std::string& s, const std::string& key, std::string& val) {
    std::string needle = "\"" + key + "\"";
    size_t pos = s.find(needle);
    if (pos == std::string::npos) return false;
    pos = s.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    pos = s.find('\"', pos + 1);
    if (pos == std::string::npos) return false;
    size_t end = pos + 1;
    std::string out;
    while (end < s.size()) {
        if (s[end] == '\\' && end + 1 < s.size()) {
            char nxt = s[end + 1];
            if (nxt == 'n') out.push_back('\n');
            else if (nxt == 't') out.push_back('\t');
            else out.push_back(nxt);
            end += 2;
        } else if (s[end] == '\"') {
            val = out;
            return true;
        } else {
            out.push_back(s[end++]);
        }
    }
    return false;
}

bool extract_json_number(const std::string& s, const std::string& key, double& val) {
    std::string needle = "\"" + key + "\"";
    size_t pos = s.find(needle);
    if (pos == std::string::npos) return false;
    pos = s.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    pos++;
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) pos++;
    if (pos >= s.size()) return false;
    char* endp = nullptr;
    double v = strtod(s.c_str() + pos, &endp);
    if (endp == s.c_str() + pos) return false;
    val = v;
    return true;
}

WspTensorStats stats_for_param(int pidx, const TrainParam& p) {
    WspTensorStats st{};
    st.param_idx = pidx;
    st.name = p.name;
    st.ndim = p.ndim;
    for (int d = 0; d < 4; ++d) st.shape[d] = p.shape[d];
    st.numel = p.numel;
    if (p.numel == 0) return st;

    double sum = 0.0, sum_sq = 0.0;
    float mn = p.data[0], mx = p.data[0];
    for (float v : p.data) {
        sum += (double)v;
        sum_sq += (double)v * (double)v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    double mean = sum / (double)p.numel;
    double var  = std::max(0.0, sum_sq / (double)p.numel - mean * mean);
    st.mean    = (float)mean;
    st.std_dev = (float)sqrt(var);
    st.l2_norm = (float)sqrt(sum_sq);
    st.min_val = mn;
    st.max_val = mx;
    return st;
}

bool parse_layer_index(const std::string& name, int& out_layer) {
    const std::string pfx = "blocks.";
    if (name.compare(0, pfx.size(), pfx) != 0) return false;
    size_t dot = name.find('.', pfx.size());
    if (dot == std::string::npos) return false;
    out_layer = atoi(name.substr(pfx.size(), dot - pfx.size()).c_str());
    return true;
}

float vec_l2_norm(const std::vector<float>& v) {
    double ss = 0.0;
    for (float x : v) ss += (double)x * (double)x;
    return (float)sqrt(ss);
}

/* Generate unit-Frobenius low-rank matrix probe dW[rows, cols] = (1/sqrt(r)) sum_k u_k v_k^T */
void make_low_rank_probe(
    std::vector<float>& out, int rows, int cols, int rank, std::mt19937& rng
) {
    const size_t n = (size_t)rows * cols;
    out.assign(n, 0.0f);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int r_eff = std::max(1, std::min(rank, std::min(rows, cols)));
    std::vector<float> u((size_t)rows), v((size_t)cols);
    for (int k = 0; k < r_eff; ++k) {
        for (int i = 0; i < rows; ++i) u[i] = nd(rng);
        for (int j = 0; j < cols; ++j) v[j] = nd(rng);
        float nu = vec_l2_norm(u) + 1e-8f;
        float nv = vec_l2_norm(v) + 1e-8f;
        for (int i = 0; i < rows; ++i) u[i] /= nu;
        for (int j = 0; j < cols; ++j) v[j] /= nv;
        for (int i = 0; i < rows; ++i) {
            float ui = u[i];
            float* row = out.data() + (size_t)i * cols;
            for (int j = 0; j < cols; ++j) row[j] += ui * v[j];
        }
    }
    float nrm = vec_l2_norm(out) + 1e-8f;
    for (float& x : out) x /= nrm;
}

/* Generate unit-L2 Rademacher/Gaussian vector probe for 1D tensors */
void make_vector_probe(std::vector<float>& out, size_t n, std::mt19937& rng) {
    out.resize(n);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) out[i] = nd(rng);
    float nrm = vec_l2_norm(out) + 1e-8f;
    for (float& x : out) x /= nrm;
}

} // namespace

/* ============================================================================
 * WspPatch JSON Serialization & Parsing
 * ============================================================================ */

const char* SelfWspEngine::mode_name(WspMode m) {
    switch (m) {
        case WSP_VANILLA:    return "vanilla_self_wsp";
        case WSP_RANDOM:     return "random_wsp";
        case WSP_FIXED_PLUS: return "self_wsp_plus_fixed";
        default:             return "unknown";
    }
}

const char* SelfWspEngine::op_name(WspEditOp op) {
    switch (op) {
        case WSP_OP_SCALE:          return "scale";
        case WSP_OP_ADD:            return "add";
        case WSP_OP_CLAMP:          return "clamp";
        case WSP_OP_ZERO_SLICE:     return "zero_slice";
        case WSP_OP_VECTOR_DELTA:   return "vector_delta";
        case WSP_OP_LOW_RANK_DELTA: return "low_rank_delta";
        default:                    return "unknown";
    }
}

std::string WspPatch::to_json() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    oss << "{\"tensor\":\"" << json_escape(tensor_name) << "\""
        << ",\"op\":\"" << SelfWspEngine::op_name(op) << "\""
        << ",\"scalar\":" << scalar;
    if (op == WSP_OP_ZERO_SLICE) {
        oss << ",\"slice_begin\":" << slice_begin << ",\"slice_end\":" << slice_end;
    }
    if (op == WSP_OP_LOW_RANK_DELTA || op == WSP_OP_VECTOR_DELTA) {
        oss << ",\"rank\":" << rank << ",\"delta_l2\":" << delta_l2_norm;
    }
    if (!rationale.empty()) {
        oss << ",\"rationale\":\"" << json_escape(rationale) << "\"";
    }
    oss << "}";
    return oss.str();
}

bool WspPatch::parse_json(const std::string& json_text, WspPatch& out_patch) {
    WspPatch p{};
    if (!extract_json_string(json_text, "tensor", p.tensor_name)) return false;
    std::string op_s;
    if (!extract_json_string(json_text, "op", op_s)) return false;

    if (op_s == "scale" || op_s == "multiply") p.op = WSP_OP_SCALE;
    else if (op_s == "add" || op_s == "shift") p.op = WSP_OP_ADD;
    else if (op_s == "clamp" || op_s == "clip") p.op = WSP_OP_CLAMP;
    else if (op_s == "zero_slice" || op_s == "zero") p.op = WSP_OP_ZERO_SLICE;
    else if (op_s == "vector_delta") p.op = WSP_OP_VECTOR_DELTA;
    else if (op_s == "low_rank_delta") p.op = WSP_OP_LOW_RANK_DELTA;
    else return false;

    double v = 0.0;
    if (extract_json_number(json_text, "scalar", v) || extract_json_number(json_text, "value", v)) {
        p.scalar = (float)v;
    } else if (p.op == WSP_OP_SCALE) {
        p.scalar = 1.0f;
    }
    double sb = 0.0, se = 0.0, rk = 0.0;
    if (extract_json_number(json_text, "slice_begin", sb)) p.slice_begin = (size_t)std::max(0.0, sb);
    if (extract_json_number(json_text, "slice_end", se))   p.slice_end   = (size_t)std::max(0.0, se);
    if (extract_json_number(json_text, "rank", rk))        p.rank        = (int)std::max(0.0, rk);
    extract_json_string(json_text, "rationale", p.rationale);

    out_patch = std::move(p);
    return true;
}

/* ============================================================================
 * Tensor Catalog (arXiv:2611.28833 Interface)
 * ============================================================================ */

std::vector<WspTensorStats> compute_tensor_catalog(const TrainablePureRNN& model) {
    std::vector<WspTensorStats> out;
    out.reserve(model.params().size());
    for (size_t i = 0; i < model.params().size(); ++i) {
        out.push_back(stats_for_param((int)i, *model.params()[i]));
    }
    return out;
}

std::string format_tensor_catalog_json(const std::vector<WspTensorStats>& catalog, int max_entries) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{\"tensors\":[";
    int lim = std::min((int)catalog.size(), std::max(1, max_entries));
    for (int i = 0; i < lim; ++i) {
        const auto& s = catalog[(size_t)i];
        if (i > 0) oss << ",";
        oss << "{\"name\":\"" << json_escape(s.name) << "\",\"shape\":[";
        for (int d = 0; d < s.ndim; ++d) {
            if (d > 0) oss << ",";
            oss << s.shape[d];
        }
        oss << "],\"mean\":" << s.mean
            << ",\"std\":" << s.std_dev
            << ",\"norm\":" << s.l2_norm
            << ",\"ucb\":" << s.ucb_score
            << ",\"sigma\":" << s.trust_radius
            << "}";
    }
    oss << "]}";
    return oss.str();
}

/* ============================================================================
 * Forward-Only Retention-Orthogonal Subspace Projector (FWSP, arXiv:2611.34612)
 * ============================================================================ */

RetentionProjector::Basis RetentionProjector::extract_top_k(
    const std::vector<float>& X, int N, int D, int rank_k, int power_iters
) {
    Basis b{};
    b.dim = D;
    if (N <= 0 || D <= 0 || rank_k <= 0) return b;
    int max_r = std::min(rank_k, std::min(N, D));
    b.U.reserve((size_t)max_r * D);

    std::mt19937 rng(2026001u + (uint32_t)D);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> v((size_t)D), w((size_t)D), proj((size_t)N);

    for (int k = 0; k < max_r; ++k) {
        for (int j = 0; j < D; ++j) v[j] = nd(rng);

        auto orth_against_prev = [&](std::vector<float>& vec) {
            /* Modified Gram-Schmidt twice for < 1e-6 numerical orthogonality */
            for (int pass = 0; pass < 2; ++pass) {
                for (int prev = 0; prev < b.rank; ++prev) {
                    const float* u_p = b.U.data() + (size_t)prev * D;
                    double dot = 0.0;
                    for (int j = 0; j < D; ++j) dot += (double)vec[j] * (double)u_p[j];
                    for (int j = 0; j < D; ++j) vec[j] -= (float)dot * u_p[j];
                }
            }
        };

        orth_against_prev(v);
        float vn = vec_l2_norm(v);
        if (vn < 1e-8f) break;
        for (float& x : v) x /= vn;

        float sigma_sq = 0.0f;
        for (int it = 0; it < power_iters; ++it) {
            /* proj = X @ v */
            for (int n = 0; n < N; ++n) {
                const float* xr = X.data() + (size_t)n * D;
                double s = 0.0;
                for (int j = 0; j < D; ++j) s += (double)xr[j] * (double)v[j];
                proj[n] = (float)s;
            }
            /* w = X^T @ proj */
            std::fill(w.begin(), w.end(), 0.0f);
            for (int n = 0; n < N; ++n) {
                float pn = proj[n];
                const float* xr = X.data() + (size_t)n * D;
                for (int j = 0; j < D; ++j) w[j] += pn * xr[j];
            }
            orth_against_prev(w);
            sigma_sq = vec_l2_norm(w);
            if (sigma_sq < 1e-8f) break;
            for (int j = 0; j < D; ++j) v[j] = w[j] / sigma_sq;
        }
        if (sigma_sq < 1e-7f) break;
        b.U.insert(b.U.end(), v.begin(), v.end());
        b.rank += 1;
    }
    return b;
}

void RetentionProjector::build(
    const TrainablePureRNN::ForwardActSnapshot& snap, int rank_k, int power_iters
) {
    bases_.clear();
    if (snap.N <= 0) return;
    int L = (int)snap.h1.size();
    for (int l = 0; l < L; ++l) {
        int D = (int)(snap.h1[(size_t)l].size() / (size_t)snap.N);
        int F = (int)(snap.ffn_mid[(size_t)l].size() / (size_t)snap.N);
        std::string ls = std::to_string(l);
        bases_["h1." + ls]      = extract_top_k(snap.h1[(size_t)l],      snap.N, D, rank_k, power_iters);
        bases_["y_gated." + ls] = extract_top_k(snap.y_gated[(size_t)l], snap.N, D, rank_k, power_iters);
        bases_["h2." + ls]      = extract_top_k(snap.h2[(size_t)l],      snap.N, D, rank_k, power_iters);
        bases_["ffn_mid." + ls] = extract_top_k(snap.ffn_mid[(size_t)l], snap.N, F, rank_k, power_iters);
    }
    if (!snap.h_final.empty()) {
        int D = (int)(snap.h_final.size() / (size_t)snap.N);
        bases_["h_final"] = extract_top_k(snap.h_final, snap.N, D, rank_k, power_iters);
    }
}

const RetentionProjector::Basis* RetentionProjector::find_basis_for_tensor(const std::string& name) const {
    if (name == "lm_head.weight" || name == "tok_emb.weight") {
        auto it = bases_.find("h_final");
        return (it != bases_.end() && it->second.rank > 0) ? &it->second : nullptr;
    }
    int l = -1;
    if (!parse_layer_index(name, l)) return nullptr;
    std::string ls = std::to_string(l);
    std::string key;
    if (name.find(".o_proj.weight") != std::string::npos) key = "y_gated." + ls;
    else if (name.find(".ffn.w_gate_up.weight") != std::string::npos) key = "h2." + ls;
    else if (name.find(".ffn.w_down.weight") != std::string::npos) key = "ffn_mid." + ls;
    else if (name.find(".cell.") != std::string::npos && name.find(".weight") != std::string::npos &&
             name.find(".conv_") == std::string::npos && name.find("gamma_up") == std::string::npos) {
        key = "h1." + ls;
    } else {
        return nullptr;
    }
    auto it = bases_.find(key);
    return (it != bases_.end() && it->second.rank > 0) ? &it->second : nullptr;
}

bool RetentionProjector::project_orthogonal(
    const std::string& tensor_name, float* delta_W, int rows, int cols
) const {
    const Basis* b = find_basis_for_tensor(tensor_name);
    if (!b || b->dim != cols || b->rank <= 0) return false;
    for (int r = 0; r < rows; ++r) {
        float* row = delta_W + (size_t)r * cols;
        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < b->rank; ++k) {
                const float* uk = b->U.data() + (size_t)k * cols;
                double dot = 0.0;
                for (int c = 0; c < cols; ++c) dot += (double)row[c] * (double)uk[c];
                float df = (float)dot;
                for (int c = 0; c < cols; ++c) row[c] -= df * uk[c];
            }
        }
    }
    return true;
}

float RetentionProjector::measure_leakage(
    const std::string& tensor_name, const float* delta_W, int rows, int cols
) const {
    const Basis* b = find_basis_for_tensor(tensor_name);
    if (!b || b->dim != cols || b->rank <= 0) return 0.0f;
    double leak_sq = 0.0, norm_sq = 0.0;
    for (int r = 0; r < rows; ++r) {
        const float* row = delta_W + (size_t)r * cols;
        for (int c = 0; c < cols; ++c) norm_sq += (double)row[c] * (double)row[c];
        for (int k = 0; k < b->rank; ++k) {
            const float* uk = b->U.data() + (size_t)k * cols;
            double dot = 0.0;
            for (int c = 0; c < cols; ++c) dot += (double)row[c] * (double)uk[c];
            leak_sq += dot * dot;
        }
    }
    return (float)(sqrt(leak_sq) / (sqrt(norm_sq) + 1e-12));
}

/* ============================================================================
 * Structured Multi-Split Benchmark Generator (Practice / Val / Test / Retention)
 * ============================================================================ */

WspDatasetSplits build_wsp_benchmark_splits(
    int vocab_size, int B, int T, int32_t eos_id,
    int n_practice_pools, uint32_t seed
) {
    WspDatasetSplits splits;
    const int safe_v = std::max(64, vocab_size);
    /* Token layout (non-overlapping semantic bands):
     *   eos_id (0)
     *   [1 .. 16]   : Special task syntax tokens (ASSIGN, SEP, QUERY, PLUS, EQ, RET_START, ...)
     *   [17 .. 48]  : Task keys (32 keys)
     *   [49 .. 80]  : Task values (mod 32)
     *   [81 .. 127] : Retention domain tokens (completely disjoint vocabulary band!) */
    const int TOK_ASSIGN = 1;
    const int TOK_QUERY  = 2;
    const int TOK_EQ     = 3;
    const int TOK_ADD    = 4;
    const int KEY_BASE   = 17;
    const int VAL_BASE   = 49;
    const int MOD_N      = std::min(16, std::max(8, (safe_v - VAL_BASE) / 2));
    const int RET_BASE   = std::min(safe_v - 16, VAL_BASE + MOD_N + 1);
    const int RET_SPAN   = std::max(8, std::min(32, safe_v - RET_BASE));

    auto make_reasoning_batch = [&](uint32_t s_seed, int key_lo, int key_hi) -> WspBatch {
        std::mt19937 rng(s_seed);
        WspBatch batch;
        batch.B = B;
        batch.T = T;
        batch.x_ids.assign((size_t)(B * T), eos_id);
        batch.y_ids.assign((size_t)(B * T), eos_id);
        batch.score_mask.assign((size_t)(B * T), 0);

        for (int b = 0; b < B; ++b) {
            std::vector<int32_t> seq;
            std::vector<uint8_t> ans_pos; /* 1 at position t when y[t] = seq[t+1] is an answer token */
            seq.reserve((size_t)T + 16);
            ans_pos.reserve((size_t)T + 16);

            while ((int)seq.size() < T + 2) {
                int k1 = KEY_BASE + key_lo + (int)(rng() % (key_hi - key_lo));
                int k2 = KEY_BASE + key_lo + (int)(rng() % (key_hi - key_lo));
                if (k2 == k1) k2 = KEY_BASE + key_lo + ((k1 - KEY_BASE - key_lo + 1) % (key_hi - key_lo));
                int v1 = (int)(rng() % MOD_N);
                int v2 = (int)(rng() % MOD_N);
                int vsum = (v1 + v2) % MOD_N;

                /* Episode: [k1, ASSIGN, v1, k2, ASSIGN, v2, QUERY, k1, EQ, v1, QUERY, k2, ADD, k1, EQ, vsum, EOS] */
                int ep[17] = {
                    k1, TOK_ASSIGN, VAL_BASE + v1,
                    k2, TOK_ASSIGN, VAL_BASE + v2,
                    TOK_QUERY, k1, TOK_EQ, VAL_BASE + v1,
                    TOK_QUERY, k2, TOK_ADD, k1, TOK_EQ, VAL_BASE + vsum,
                    eos_id
                };
                /* Score answer tokens: predicting v1 after EQ (idx 8->9) and vsum after EQ (idx 14->15) */
                uint8_t mask[17] = {0,0,0, 0,0,0, 0,0,1,0, 0,0,0,0,1,0, 0};
                for (int i = 0; i < 17 && (int)seq.size() < T + 2; ++i) {
                    seq.push_back(ep[i] % safe_v);
                    ans_pos.push_back(mask[i]);
                }
            }
            for (int t = 0; t < T; ++t) {
                batch.x_ids[(size_t)b * T + t]      = seq[(size_t)t];
                batch.y_ids[(size_t)b * T + t]      = seq[(size_t)t + 1];
                batch.score_mask[(size_t)b * T + t] = ans_pos[(size_t)t];
            }
        }
        return batch;
    };

    auto make_retention_batch = [&](uint32_t r_seed) -> WspBatch {
        std::mt19937 rng(r_seed);
        WspBatch batch;
        batch.B = B;
        batch.T = T;
        batch.x_ids.assign((size_t)(B * T), eos_id);
        batch.y_ids.assign((size_t)(B * T), eos_id);
        /* Retention scores ALL tokens (general autoregressive language/pattern modeling) */
        for (int b = 0; b < B; ++b) {
            std::vector<int32_t> seq;
            seq.reserve((size_t)T + 8);
            while ((int)seq.size() < T + 2) {
                int mlen = 4 + (int)(rng() % 3);
                int motif[6];
                for (int m = 0; m < mlen; ++m) motif[m] = RET_BASE + (int)(rng() % RET_SPAN);
                int reps = 3 + (int)(rng() % 3);
                for (int r = 0; r < reps; ++r) {
                    for (int m = 0; m < mlen && (int)seq.size() < T + 2; ++m) {
                        seq.push_back(motif[m] % safe_v);
                    }
                }
                if ((int)seq.size() < T + 2) seq.push_back(eos_id);
            }
            for (int t = 0; t < T; ++t) {
                batch.x_ids[(size_t)b * T + t] = seq[(size_t)t];
                batch.y_ids[(size_t)b * T + t] = seq[(size_t)t + 1];
            }
        }
        return batch;
    };

    /* Practice pools use keys [0..16), Val uses [16..24), Test uses [24..32) — STRICTLY DISJOINT KEYS! */
    int n_pools = std::max(1, n_practice_pools);
    splits.practice_batches.reserve((size_t)n_pools);
    for (int p = 0; p < n_pools; ++p) {
        splits.practice_batches.push_back(make_reasoning_batch(seed + 101u * (uint32_t)(p + 1), 0, 16));
    }
    splits.val_batch       = make_reasoning_batch(seed + 9001u, 16, 24);
    splits.test_batch      = make_reasoning_batch(seed + 19001u, 24, 32);
    splits.retention_batch = make_retention_batch(seed + 29001u);
    return splits;
}

/* ============================================================================
 * SelfWspEngine
 * ============================================================================ */

SelfWspEngine::SelfWspEngine(TrainablePureRNN& model, const WspConfig& cfg)
    : model_(model), cfg_(cfg) {
    ledger_ = compute_tensor_catalog(model_);
    edit_momentum_.resize(model_.params().size());
    for (size_t i = 0; i < ledger_.size(); ++i) {
        ledger_[i].trust_radius = cfg_.init_sigma;
        name_to_idx_[ledger_[i].name] = (int)i;
    }
}

void SelfWspEngine::refresh_tensor_stats(int pidx) {
    if (pidx < 0 || pidx >= (int)ledger_.size()) return;
    WspTensorStats fresh = stats_for_param(pidx, *model_.params()[(size_t)pidx]);
    fresh.trials       = ledger_[(size_t)pidx].trials;
    fresh.accepts      = ledger_[(size_t)pidx].accepts;
    fresh.ema_val_gain = ledger_[(size_t)pidx].ema_val_gain;
    fresh.sensitivity  = ledger_[(size_t)pidx].sensitivity;
    fresh.trust_radius = ledger_[(size_t)pidx].trust_radius;
    fresh.ucb_score    = ledger_[(size_t)pidx].ucb_score;
    ledger_[(size_t)pidx] = std::move(fresh);
}

void SelfWspEngine::apply_patch_inplace(
    TrainParam& p, const WspPatch& patch, std::vector<float>& backup
) const {
    backup = p.data;
    const size_t n = p.numel;
    switch (patch.op) {
        case WSP_OP_SCALE:
            for (size_t i = 0; i < n; ++i) p.data[i] *= patch.scalar;
            break;
        case WSP_OP_ADD:
            for (size_t i = 0; i < n; ++i) p.data[i] += patch.scalar;
            break;
        case WSP_OP_CLAMP: {
            float bnd = std::max(1e-4f, fabsf(patch.scalar));
            for (size_t i = 0; i < n; ++i) {
                p.data[i] = std::max(-bnd, std::min(bnd, p.data[i]));
            }
            break;
        }
        case WSP_OP_ZERO_SLICE: {
            size_t b = std::min(n, patch.slice_begin);
            size_t e = std::min(n, patch.slice_end);
            for (size_t i = b; i < e; ++i) p.data[i] = 0.0f;
            break;
        }
        case WSP_OP_VECTOR_DELTA:
        case WSP_OP_LOW_RANK_DELTA: {
            size_t m = std::min(n, patch.delta.size());
            float sc = (patch.scalar == 0.0f) ? 1.0f : patch.scalar;
            for (size_t i = 0; i < m; ++i) p.data[i] += sc * patch.delta[i];
            break;
        }
    }
}

void SelfWspEngine::revert_patch_inplace(TrainParam& p, const std::vector<float>& backup) const {
    p.data = backup;
}

bool SelfWspEngine::apply_verified_json_patch(
    const std::string& patch_json,
    const WspDatasetSplits& splits,
    const RetentionProjector* proj,
    float base_ret_loss,
    float& cur_val_loss,
    WspPatch* out_applied
) {
    WspPatch patch;
    if (!WspPatch::parse_json(patch_json, patch)) return false;
    auto it = name_to_idx_.find(patch.tensor_name);
    if (it == name_to_idx_.end()) return false;
    int pidx = it->second;
    TrainParam& p = *model_.params()[(size_t)pidx];

    /* If retention projector is supplied and patch is a 2D dense delta, enforce exact orthogonality! */
    if (proj && p.ndim == 2 && !patch.delta.empty() &&
        (patch.op == WSP_OP_LOW_RANK_DELTA || patch.op == WSP_OP_VECTOR_DELTA)) {
        proj->project_orthogonal(p.name, patch.delta.data(), p.shape[0], p.shape[1]);
        patch.delta_l2_norm = vec_l2_norm(patch.delta);
    }

    std::vector<float> backup;
    apply_patch_inplace(p, patch, backup);

    const auto& vb = splits.val_batch;
    const auto& rb = splits.retention_batch;
    auto val_res = model_.forward_eval_cpu(
        vb.x_ids.data(), vb.y_ids.data(), vb.B, vb.T,
        vb.score_mask.empty() ? nullptr : vb.score_mask.data()
    );
    auto ret_res = model_.forward_eval_cpu(
        rb.x_ids.data(), rb.y_ids.data(), rb.B, rb.T, nullptr
    );

    bool ok = std::isfinite(val_res.loss) &&
              (val_res.loss < cur_val_loss - 1e-6f) &&
              (ret_res.loss <= base_ret_loss + cfg_.retention_max_drift);
    if (ok) {
        cur_val_loss = val_res.loss;
        refresh_tensor_stats(pidx);
        if (out_applied) *out_applied = patch;
        return true;
    }
    revert_patch_inplace(p, backup);
    return false;
}

/* ============================================================================
 * Vanilla Self-WSP & Random-WSP Round (Faithful arXiv:2611.28833 Baseline)
 * ============================================================================ */

WspRoundRecord SelfWspEngine::run_round_vanilla_or_random(
    int round_idx,
    const WspDatasetSplits& splits,
    float& best_prac_loss,
    float& best_prac_acc,
    int& reject_streak,
    int& fwd_evals,
    std::mt19937& rng
) {
    WspRoundRecord rec{};
    rec.round = round_idx;
    const auto& pb = splits.practice_batches[0]; /* Static practice split (exact paper setup) */
    const auto& vb = splits.val_batch;
    const auto& tb = splits.test_batch;
    const auto& rb = splits.retention_batch;

    const int n_params = (int)model_.params().size();
    const int n_cands  = std::max(2, 2 * cfg_.probes_per_round); /* Matched forward-eval budget! */

    /* Vanilla Self-WSP exhibits layer-ordered bias toward Layer-0 & 1D gates (paper Sec. 5-6) */
    auto pick_tensor_idx = [&]() -> int {
        if (cfg_.mode == WSP_RANDOM) {
            return (int)(rng() % (uint32_t)n_params);
        }
        /* Layer-ordered catalog bias: 65% early layers / gates (blocks.0.*, norm, gamma/beta/a_scale), 35% rest */
        if ((rng() % 100) < 65) {
            std::vector<int> early;
            for (int i = 0; i < n_params; ++i) {
                const std::string& nm = ledger_[(size_t)i].name;
                if (nm.find("blocks.0.") == 0 || nm.find("gamma_up.bias") != std::string::npos ||
                    nm.find("a_scale") != std::string::npos || nm.find("norm") != std::string::npos) {
                    early.push_back(i);
                }
            }
            if (!early.empty()) return early[rng() % early.size()];
        }
        return (int)(rng() % (uint32_t)n_params);
    };

    WspPatch best_patch{};
    int best_pidx = -1;
    float best_cand_loss = best_prac_loss;
    float best_cand_acc  = best_prac_acc;
    bool found_improve   = false;

    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (int c = 0; c < n_cands; ++c) {
        int pidx = pick_tensor_idx();
        TrainParam& p = *model_.params()[(size_t)pidx];
        const auto& st = ledger_[(size_t)pidx];

        WspPatch cand{};
        cand.tensor_name = p.name;
        int op_sel = (int)(rng() % 4);
        if (op_sel == 0) {
            cand.op = WSP_OP_SCALE;
            /* Coarse scalar scaling (paper: 0.7..1.35 or catalog-stat-derived) */
            cand.scalar = 1.0f + 0.18f * nd(rng);
            cand.scalar = std::max(0.5f, std::min(1.6f, cand.scalar));
            cand.rationale = "vanilla_scalar_scale";
        } else if (op_sel == 1) {
            cand.op = WSP_OP_ADD;
            /* Statistic-copying / uniform shift by fraction of tensor std */
            float mag = std::max(1e-3f, st.std_dev);
            cand.scalar = 0.20f * mag * nd(rng);
            cand.rationale = "vanilla_stat_shift";
        } else if (op_sel == 2) {
            cand.op = WSP_OP_CLAMP;
            cand.scalar = std::max(0.05f, st.std_dev * (1.5f + 1.5f * u01(rng)));
            cand.rationale = "vanilla_clamp";
        } else {
            cand.op = WSP_OP_ZERO_SLICE;
            size_t span = std::max<size_t>(1, p.numel / 16);
            cand.slice_begin = (size_t)(rng() % std::max<size_t>(1, p.numel));
            cand.slice_end   = std::min(p.numel, cand.slice_begin + span);
            cand.rationale   = "vanilla_zero_slice";
        }

        std::vector<float> backup;
        apply_patch_inplace(p, cand, backup);
        auto pr = model_.forward_eval_cpu(
            pb.x_ids.data(), pb.y_ids.data(), pb.B, pb.T,
            pb.score_mask.empty() ? nullptr : pb.score_mask.data()
        );
        fwd_evals++;
        revert_patch_inplace(p, backup);

        /* Greedy practice-split acceptance (exact paper Sec. 3: keep if practice improves!) */
        bool improves = std::isfinite(pr.loss) &&
                        ((pr.accuracy > best_cand_acc + 1e-6f) ||
                         (fabsf(pr.accuracy - best_cand_acc) < 1e-6f && pr.loss < best_cand_loss - 1e-5f));
        if (improves) {
            best_cand_loss = pr.loss;
            best_cand_acc  = pr.accuracy;
            best_patch     = cand;
            best_pidx      = pidx;
            found_improve  = true;
        }
    }

    if (found_improve && best_pidx >= 0) {
        TrainParam& p = *model_.params()[(size_t)best_pidx];
        std::vector<float> backup;
        apply_patch_inplace(p, best_patch, backup);
        double d_sq = 0.0;
        for (size_t i = 0; i < p.numel; ++i) {
            double diff = (double)p.data[i] - (double)backup[i];
            d_sq += diff * diff;
        }
        best_patch.delta_l2_norm = (float)sqrt(d_sq);
        best_prac_loss = best_cand_loss;
        best_prac_acc  = best_cand_acc;
        reject_streak  = 0;

        ledger_[(size_t)best_pidx].trials++;
        ledger_[(size_t)best_pidx].accepts++;
        refresh_tensor_stats(best_pidx);

        rec.accepted      = true;
        rec.target_tensor = p.name;
        rec.op_name       = op_name(best_patch.op);
        rec.patch_l2_norm = best_patch.delta_l2_norm;
        rec.patch_json    = best_patch.to_json();
    } else {
        reject_streak++;
        rec.accepted      = false;
        rec.target_tensor = "-";
        rec.op_name       = "reject";
        if (reject_streak >= cfg_.vanilla_reject_stop) rec.early_stopped = true;
    }

    auto pr_now  = model_.forward_eval_cpu(pb.x_ids.data(), pb.y_ids.data(), pb.B, pb.T, pb.score_mask.empty() ? nullptr : pb.score_mask.data());
    auto val_now = model_.forward_eval_cpu(vb.x_ids.data(), vb.y_ids.data(), vb.B, vb.T, vb.score_mask.empty() ? nullptr : vb.score_mask.data());
    auto tst_now = model_.forward_eval_cpu(tb.x_ids.data(), tb.y_ids.data(), tb.B, tb.T, tb.score_mask.empty() ? nullptr : tb.score_mask.data());
    auto ret_now = model_.forward_eval_cpu(rb.x_ids.data(), rb.y_ids.data(), rb.B, rb.T, nullptr);

    rec.fwd_evals_cum = fwd_evals;
    rec.practice_loss = pr_now.loss;
    rec.practice_acc  = pr_now.accuracy;
    rec.val_loss      = val_now.loss;
    rec.val_acc       = val_now.accuracy;
    rec.test_loss     = tst_now.loss;
    rec.test_acc      = tst_now.accuracy;
    rec.ret_loss      = ret_now.loss;
    return rec;
}

/* ============================================================================
 * Plateau-Fixed Self-WSP+ Round (All 5 Forward-Only Fixes Active!)
 * ============================================================================ */

WspRoundRecord SelfWspEngine::run_round_fixed_plus(
    int round_idx,
    const WspDatasetSplits& splits,
    float base_ret_loss,
    float& best_val_loss,
    int& global_stagnation,
    int& fwd_evals,
    std::mt19937& rng
) {
    WspRoundRecord rec{};
    rec.round = round_idx;

    /* Fix #3: Rotating practice pools eliminate static practice-set overfitting! */
    const auto& pb = splits.practice_batches[(size_t)(round_idx - 1) % splits.practice_batches.size()];
    const auto& vb = splits.val_batch;
    const auto& tb = splits.test_batch;
    const auto& rb = splits.retention_batch;

    /* Fix #4b: Periodically refresh forward-only retention nullspace so it tracks evolving weights! */
    if (round_idx > 1 && (round_idx % 8) == 0) {
        TrainablePureRNN::ForwardActSnapshot ret_snap;
        model_.forward_eval_cpu(rb.x_ids.data(), rb.y_ids.data(), rb.B, rb.T, nullptr, &ret_snap);
        ret_proj_.build(ret_snap, cfg_.retention_rank, 12);
        fwd_evals++;
    }

    /* Fix #1 + #2 (FWSP): Single forward-only snapshot on rotating practice batch (0 backprop!) */
    TrainablePureRNN::ForwardActSnapshot prac_snap;
    model_.forward_eval_cpu(
        pb.x_ids.data(), pb.y_ids.data(), pb.B, pb.T,
        pb.score_mask.empty() ? nullptr : pb.score_mask.data(),
        &prac_snap
    );
    fwd_evals++;

    /* Helper: map a 2D tensor name to its forward input activation matrix X[N, in_dim] & direct FWSP error mode */
    auto get_input_acts = [&](const std::string& name, int& fwsp_mode) -> const std::vector<float>* {
        /* fwsp_mode: 0 = nonlinear (activation-aligned probes), 1 = residual writer (err_resid), 2 = lm_head (err_logits) */
        fwsp_mode = 0;
        if (name == "lm_head.weight" || name == "tok_emb.weight") {
            fwsp_mode = 2;
            return &prac_snap.h_final;
        }
        int l = -1;
        if (!parse_layer_index(name, l) || l < 0 || l >= (int)prac_snap.h1.size()) return nullptr;
        if (name.find(".o_proj.weight") != std::string::npos) {
            fwsp_mode = 1;
            return &prac_snap.y_gated[(size_t)l];
        }
        if (name.find(".ffn.w_down.weight") != std::string::npos) {
            fwsp_mode = 1;
            return &prac_snap.ffn_mid[(size_t)l];
        }
        if (name.find(".ffn.w_gate_up.weight") != std::string::npos) {
            return &prac_snap.h2[(size_t)l];
        }
        if (name.find(".q_proj.weight") != std::string::npos ||
            name.find(".k_proj.weight") != std::string::npos ||
            name.find(".a_proj.weight") != std::string::npos ||
            name.find(".v_proj.weight") != std::string::npos ||
            name.find(".g_proj.weight") != std::string::npos) {
            return &prac_snap.h1[(size_t)l];
        }
        return nullptr;
    };

    /* Fix #1 + #5: Focused UCB1 Meta-Bandit across high-leverage tensors in ALL layers (no Layer-0 fixation,
     * no single-trial starvation across irrelevant biases!). */
    const int n_params = (int)model_.params().size();
    float total_trials = 1.0f;
    for (const auto& s : ledger_) total_trials += (float)s.trials;
    const float explore_c = (global_stagnation >= 2) ? 0.08f : 0.035f;

    int chosen = -1;
    float best_ucb = -1e30f;
    std::uniform_real_distribution<float> jitter(0.0f, 5e-4f);

    for (int i = 0; i < n_params; ++i) {
        const auto& p = *model_.params()[(size_t)i];
        auto& st = ledger_[(size_t)i];

        int fwsp_mode = 0;
        const std::vector<float>* acts = get_input_acts(p.name, fwsp_mode);
        bool is_high_leverage_1d = (p.name == "norm_f.weight") ||
                                   (p.name.find(".gamma_up.bias") != std::string::npos) ||
                                   (p.name.find(".a_scale") != std::string::npos);
        if (!acts && !is_high_leverage_1d) continue;

        /* Tiered prior: direct FWSP residual/readout writers & multi-layer hidden projections */
        float struct_prior = (fwsp_mode == 2) ? 0.06f : ((fwsp_mode == 1) ? 0.055f : ((acts != nullptr) ? 0.035f : 0.02f));
        float exploit = 2.0f * st.ema_val_gain + 0.05f * st.sensitivity;
        float explore = explore_c * sqrtf(logf(total_trials + 2.0f) / (float)(st.trials + 1));
        st.ucb_score = struct_prior + exploit + explore + jitter(rng);
        if (st.ucb_score > best_ucb) {
            best_ucb = st.ucb_score;
            chosen = i;
        }
    }
    if (chosen < 0) chosen = 0;

    TrainParam& p = *model_.params()[(size_t)chosen];
    auto& st      = ledger_[(size_t)chosen];
    st.trials++;

    /* Fix #5: Cosine multi-scale trust-region restart when stuck in a local basin! */
    if (global_stagnation >= cfg_.stagnation_restart) {
        float phase = (float)(round_idx % 8) / 8.0f;
        st.trust_radius = cfg_.min_sigma + 0.5f * (cfg_.init_sigma * 2.5f - cfg_.min_sigma) *
                          (1.0f + cosf(3.14159265f * phase));
        global_stagnation = 0;
    }

    const float base_scale = std::max(0.5f, st.l2_norm);
    const float probe_eps  = st.trust_radius * base_scale;

    int fwsp_mode = 0;
    const std::vector<float>* input_acts = get_input_acts(p.name, fwsp_mode);
    const int n_scored = (int)prac_snap.scored_indices.size();

    /* Build candidate probe set:
     *   - For direct FWSP writers (lm_head, o_proj, ffn.w_down): closed-form forward credit E^T @ X_scored!
     *   - For nonlinear 2D layers: task-activation-aligned low-rank probes (V from X_scored)!
     *   - Plus directional edit momentum M_p when available!
     * Every probe is projected strictly orthogonal to U_ret and verified by forward-only 2-point probes! */
    std::vector<std::vector<float>> probes;
    probes.reserve((size_t)std::max(2, cfg_.probes_per_round));

    /* Probe 0: Closed-form Forward-Only FWSP Residual/Readout Direction (ZERO backprop!) */
    if (fwsp_mode > 0 && input_acts && n_scored > 0 && p.ndim == 2) {
        const int rows = p.shape[0];
        const int cols = p.shape[1];
        std::vector<float> fwsp_dir(p.numel, 0.0f);
        const float* err_mat = (fwsp_mode == 2) ? prac_snap.err_logits.data() : prac_snap.err_resid.data();
        const int err_dim = rows; /* V for lm_head, D for o_proj & ffn.w_down */
        for (int s = 0; s < n_scored; ++s) {
            int tok_idx = prac_snap.scored_indices[(size_t)s];
            const float* xr = input_acts->data() + (size_t)tok_idx * cols;
            const float* er = err_mat + (size_t)s * err_dim;
            for (int r = 0; r < rows; ++r) {
                float err_r = er[r];
                if (fabsf(err_r) < 1e-9f) continue;
                float* dr = fwsp_dir.data() + (size_t)r * cols;
                for (int c = 0; c < cols; ++c) dr[c] += err_r * xr[c];
            }
        }
        ret_proj_.project_orthogonal(p.name, fwsp_dir.data(), rows, cols);
        float nrm = vec_l2_norm(fwsp_dir);
        if (nrm > 1e-8f) {
            for (float& x : fwsp_dir) x /= nrm;
            probes.push_back(std::move(fwsp_dir));
        }
    }

    /* Probe 1 (if momentum exists): Directional Edit Momentum M_p */
    if (!edit_momentum_[(size_t)chosen].empty()) {
        std::vector<float> mom_probe = edit_momentum_[(size_t)chosen];
        if (p.ndim == 2) ret_proj_.project_orthogonal(p.name, mom_probe.data(), p.shape[0], p.shape[1]);
        float nrm = vec_l2_norm(mom_probe);
        if (nrm > 1e-8f) {
            for (float& x : mom_probe) x /= nrm;
            probes.push_back(std::move(mom_probe));
        }
    }

    /* Remaining probes up to K: task-activation-aligned low-rank probes (or 1D vector probes) */
    const int K_target = (fwsp_mode > 0) ? std::max(2, cfg_.probes_per_round / 2) : std::max(3, cfg_.probes_per_round);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    while ((int)probes.size() < K_target) {
        std::vector<float> prb;
        if (p.ndim == 2 && input_acts && n_scored > 0) {
            /* Input-span aligned low-rank probe: v_k = random linear combination of actual scored X_l! */
            int rows = p.shape[0], cols = p.shape[1];
            prb.assign(p.numel, 0.0f);
            int r_eff = std::max(1, std::min(cfg_.subspace_rank, n_scored));
            std::vector<float> u((size_t)rows), v((size_t)cols);
            for (int rk = 0; rk < r_eff; ++rk) {
                for (int i = 0; i < rows; ++i) u[i] = nd(rng);
                std::fill(v.begin(), v.end(), 0.0f);
                for (int s = 0; s < n_scored; ++s) {
                    float coeff = nd(rng);
                    int tok_idx = prac_snap.scored_indices[(size_t)s];
                    const float* xr = input_acts->data() + (size_t)tok_idx * cols;
                    for (int c = 0; c < cols; ++c) v[c] += coeff * xr[c];
                }
                float nu = vec_l2_norm(u) + 1e-8f, nv = vec_l2_norm(v) + 1e-8f;
                for (float& x : u) x /= nu;
                for (float& x : v) x /= nv;
                for (int i = 0; i < rows; ++i) {
                    float ui = u[i];
                    float* row = prb.data() + (size_t)i * cols;
                    for (int c = 0; c < cols; ++c) row[c] += ui * v[c];
                }
            }
            ret_proj_.project_orthogonal(p.name, prb.data(), rows, cols);
            float nrm = vec_l2_norm(prb);
            if (nrm < 1e-7f) {
                make_low_rank_probe(prb, rows, cols, cfg_.subspace_rank, rng);
                ret_proj_.project_orthogonal(p.name, prb.data(), rows, cols);
                nrm = vec_l2_norm(prb) + 1e-8f;
            }
            for (float& x : prb) x /= nrm;
        } else if (p.ndim == 2) {
            make_low_rank_probe(prb, p.shape[0], p.shape[1], cfg_.subspace_rank, rng);
            ret_proj_.project_orthogonal(p.name, prb.data(), p.shape[0], p.shape[1]);
            float nrm = vec_l2_norm(prb) + 1e-8f;
            for (float& x : prb) x /= nrm;
        } else {
            make_vector_probe(prb, p.numel, rng);
        }
        probes.push_back(std::move(prb));
    }

    /* Antithetic Two-Point Forward Evaluation of probes (exact descent sign + weighting, 0 backprop!) */
    std::vector<float> synth_dir(p.numel, 0.0f);
    std::vector<float> orig_data = p.data;
    double sum_abs_slope = 0.0;

    for (const auto& probe : probes) {
        for (size_t i = 0; i < p.numel; ++i) p.data[i] = orig_data[i] + probe_eps * probe[i];
        auto ep = model_.forward_eval_cpu(
            pb.x_ids.data(), pb.y_ids.data(), pb.B, pb.T,
            pb.score_mask.empty() ? nullptr : pb.score_mask.data()
        );
        fwd_evals++;

        for (size_t i = 0; i < p.numel; ++i) p.data[i] = orig_data[i] - probe_eps * probe[i];
        auto em = model_.forward_eval_cpu(
            pb.x_ids.data(), pb.y_ids.data(), pb.B, pb.T,
            pb.score_mask.empty() ? nullptr : pb.score_mask.data()
        );
        fwd_evals++;

        float obj_p = ep.loss - 0.04f * ep.mean_margin;
        float obj_m = em.loss - 0.04f * em.mean_margin;
        float slope = (obj_p - obj_m) / (2.0f * std::max(1e-6f, probe_eps));
        if (!std::isfinite(slope)) continue;

        sum_abs_slope += fabs((double)slope);
        for (size_t i = 0; i < p.numel; ++i) synth_dir[i] -= slope * probe[i];
    }

    p.data = orig_data;
    st.sensitivity = 0.65f * st.sensitivity + 0.35f * (float)(sum_abs_slope / (double)std::max<size_t>(1, probes.size()));

    if (p.ndim == 2) {
        ret_proj_.project_orthogonal(p.name, synth_dir.data(), p.shape[0], p.shape[1]);
    }
    float dir_norm = vec_l2_norm(synth_dir);

    bool accepted = false;
    WspPatch applied_patch{};
    float chosen_alpha = 0.0f;

    if (dir_norm > 1e-8f) {
        for (float& x : synth_dir) x /= dir_norm;

        /* Fix #3: 5-point adaptive line search verified strictly on Held-Out Val + Retention Ceiling! */
        const float step_mults[5] = {0.5f, 1.0f, 2.0f, 4.0f, 0.25f};
        float best_cand_val = best_val_loss;
        float best_mult     = 0.0f;

        for (float mult : step_mults) {
            float alpha = mult * probe_eps;
            for (size_t i = 0; i < p.numel; ++i) p.data[i] = orig_data[i] + alpha * synth_dir[i];

            auto vr = model_.forward_eval_cpu(
                vb.x_ids.data(), vb.y_ids.data(), vb.B, vb.T,
                vb.score_mask.empty() ? nullptr : vb.score_mask.data()
            );
            fwd_evals++;
            if (!std::isfinite(vr.loss) || vr.loss >= best_cand_val - 1e-6f) continue;

            auto rr = model_.forward_eval_cpu(rb.x_ids.data(), rb.y_ids.data(), rb.B, rb.T, nullptr);
            fwd_evals++;
            if (!std::isfinite(rr.loss) || rr.loss > base_ret_loss + cfg_.retention_max_drift) continue;

            best_cand_val = vr.loss;
            best_mult     = mult;
        }

        if (best_mult > 0.0f) {
            chosen_alpha = best_mult * probe_eps;
            for (size_t i = 0; i < p.numel; ++i) p.data[i] = orig_data[i] + chosen_alpha * synth_dir[i];
            float val_gain = best_val_loss - best_cand_val;
            best_val_loss  = best_cand_val;
            accepted       = true;
            global_stagnation = 0;

            /* Fix #5: Closed-loop meta-editor updates (EMA credit, trust-region adaptation, directional momentum!) */
            st.accepts++;
            st.ema_val_gain = 0.55f * st.ema_val_gain + 0.45f * val_gain;
            float grow = (best_mult >= 2.0f) ? 1.40f : ((best_mult <= 0.5f) ? 0.85f : 1.15f);
            st.trust_radius = std::max(cfg_.min_sigma, std::min(cfg_.max_sigma, st.trust_radius * grow));

            auto& mom = edit_momentum_[(size_t)chosen];
            if (mom.empty()) {
                mom = synth_dir;
            } else {
                float b = cfg_.momentum_beta;
                for (size_t i = 0; i < p.numel; ++i) mom[i] = b * mom[i] + (1.0f - b) * synth_dir[i];
                float mn = vec_l2_norm(mom) + 1e-8f;
                for (float& x : mom) x /= mn;
            }
            refresh_tensor_stats(chosen);

            applied_patch.tensor_name   = p.name;
            applied_patch.op            = (p.ndim == 2) ? WSP_OP_LOW_RANK_DELTA : WSP_OP_VECTOR_DELTA;
            applied_patch.scalar        = chosen_alpha;
            applied_patch.rank          = (p.ndim == 2) ? ((fwsp_mode > 0) ? n_scored : cfg_.subspace_rank) : 1;
            applied_patch.delta_l2_norm = chosen_alpha;
            applied_patch.rationale     = (fwsp_mode > 0) ? "self_wsp_plus_fwsp_ret_orth" : "self_wsp_plus_act_subspace";
            rec.delta_val_loss          = -val_gain;
        } else {
            p.data = orig_data;
            st.ema_val_gain *= 0.80f;
            st.trust_radius = std::max(cfg_.min_sigma, st.trust_radius * 0.72f);
            global_stagnation++;
        }
    } else {
        p.data = orig_data;
        st.trust_radius = std::max(cfg_.min_sigma, st.trust_radius * 0.72f);
        global_stagnation++;
    }

    const auto& pb0 = splits.practice_batches[0];
    auto pr_now  = model_.forward_eval_cpu(pb0.x_ids.data(), pb0.y_ids.data(), pb0.B, pb0.T, pb0.score_mask.empty() ? nullptr : pb0.score_mask.data());
    auto val_now = model_.forward_eval_cpu(vb.x_ids.data(),  vb.y_ids.data(),  vb.B,  vb.T,  vb.score_mask.empty()  ? nullptr : vb.score_mask.data());
    auto tst_now = model_.forward_eval_cpu(tb.x_ids.data(),  tb.y_ids.data(),  tb.B,  tb.T,  tb.score_mask.empty()  ? nullptr : tb.score_mask.data());
    auto ret_now = model_.forward_eval_cpu(rb.x_ids.data(),  rb.y_ids.data(),  rb.B,  rb.T,  nullptr);

    rec.fwd_evals_cum = fwd_evals;
    rec.accepted      = accepted;
    rec.target_tensor = p.name;
    rec.op_name       = accepted ? op_name(applied_patch.op) : "reject";
    rec.patch_l2_norm = accepted ? chosen_alpha : 0.0f;
    rec.trust_radius  = st.trust_radius;
    rec.practice_loss = pr_now.loss;
    rec.practice_acc  = pr_now.accuracy;
    rec.val_loss      = val_now.loss;
    rec.val_acc       = val_now.accuracy;
    rec.test_loss     = tst_now.loss;
    rec.test_acc      = tst_now.accuracy;
    rec.ret_loss      = ret_now.loss;
    rec.patch_json    = accepted ? applied_patch.to_json() : "{}";
    return rec;
}

/* ============================================================================
 * Main Multi-Round Execution Loop
 * ============================================================================ */

WspRunSummary SelfWspEngine::run(const WspDatasetSplits& splits) {
    auto t0 = std::chrono::steady_clock::now();
    WspRunSummary sum{};
    sum.mode = cfg_.mode;

    const auto& pb0 = splits.practice_batches[0];
    const auto& vb  = splits.val_batch;
    const auto& tb  = splits.test_batch;
    const auto& rb  = splits.retention_batch;

    /* Initial baseline evaluation + forward-only retention subspace extraction for Self-WSP+ */
    TrainablePureRNN::ForwardActSnapshot ret_snap;
    auto pr0  = model_.forward_eval_cpu(pb0.x_ids.data(), pb0.y_ids.data(), pb0.B, pb0.T, pb0.score_mask.empty() ? nullptr : pb0.score_mask.data());
    auto val0 = model_.forward_eval_cpu(vb.x_ids.data(),  vb.y_ids.data(),  vb.B,  vb.T,  vb.score_mask.empty()  ? nullptr : vb.score_mask.data());
    auto tst0 = model_.forward_eval_cpu(tb.x_ids.data(),  tb.y_ids.data(),  tb.B,  tb.T,  tb.score_mask.empty()  ? nullptr : tb.score_mask.data());
    auto ret0 = model_.forward_eval_cpu(rb.x_ids.data(),  rb.y_ids.data(),  rb.B,  rb.T,  nullptr,
                                        (cfg_.mode == WSP_FIXED_PLUS) ? &ret_snap : nullptr);

    if (cfg_.mode == WSP_FIXED_PLUS) {
        ret_proj_.build(ret_snap, cfg_.retention_rank, 12);
    }

    sum.init_practice_loss = pr0.loss;  sum.init_practice_acc = pr0.accuracy;
    sum.init_val_loss      = val0.loss; sum.init_val_acc      = val0.accuracy;
    sum.init_test_loss     = tst0.loss; sum.init_test_acc     = tst0.accuracy;
    sum.init_ret_loss      = ret0.loss;

    if (cfg_.verbose) {
        printf("[Self-WSP:%s] Round 0 | prac=%.4f(%.1f%%) | val=%.4f(%.1f%%) | test=%.4f(%.1f%%) | ret=%.4f",
               mode_name(cfg_.mode),
               pr0.loss, pr0.accuracy * 100.0f,
               val0.loss, val0.accuracy * 100.0f,
               tst0.loss, tst0.accuracy * 100.0f,
               ret0.loss);
        if (cfg_.mode == WSP_FIXED_PLUS) printf(" | ret_bases=%d(k=%d)", ret_proj_.num_bases(), cfg_.retention_rank);
        printf("\n");
    }

    std::mt19937 rng(cfg_.seed);
    float best_prac_loss = pr0.loss;
    float best_prac_acc  = pr0.accuracy;
    float best_val_loss  = val0.loss;
    int reject_streak     = 0;
    int global_stagnation = 0;
    int fwd_evals         = 0;

    std::unordered_set<std::string> edited_set;
    int layer0_edits = 0;
    int early_split = std::max(1, cfg_.rounds / 3);
    float val_at_early = val0.loss;
    float test_at_early = tst0.loss;

    for (int r = 1; r <= cfg_.rounds; ++r) {
        WspRoundRecord rec = (cfg_.mode == WSP_FIXED_PLUS)
            ? run_round_fixed_plus(r, splits, ret0.loss, best_val_loss, global_stagnation, fwd_evals, rng)
            : run_round_vanilla_or_random(r, splits, best_prac_loss, best_prac_acc, reject_streak, fwd_evals, rng);

        if (rec.accepted) {
            sum.total_accepts++;
            edited_set.insert(rec.target_tensor);
            if (rec.target_tensor.find("blocks.0.") == 0) layer0_edits++;
        }
        sum.history.push_back(rec);
        sum.rounds_completed = r;

        if (r == early_split) {
            val_at_early  = rec.val_loss;
            test_at_early = rec.test_loss;
        }

        if (cfg_.verbose && (r == 1 || r == cfg_.rounds || r % std::max(1, cfg_.rounds / 6) == 0 || rec.early_stopped)) {
            printf("  round %2d/%d [%s] %-26s %-14s | prac=%.4f(%.1f%%) val=%.4f(%.1f%%) test=%.4f(%.1f%%) ret=%.4f\n",
                   r, cfg_.rounds, rec.accepted ? "KEEP" : "REJ ",
                   rec.target_tensor.c_str(), rec.op_name.c_str(),
                   rec.practice_loss, rec.practice_acc * 100.0f,
                   rec.val_loss, rec.val_acc * 100.0f,
                   rec.test_loss, rec.test_acc * 100.0f,
                   rec.ret_loss);
        }

        if (rec.early_stopped) {
            if (cfg_.verbose) {
                printf("  [EARLY STOP] %s stalled after %d consecutive rejected rounds at round %d!\n",
                       mode_name(cfg_.mode), reject_streak, r);
            }
            /* Pad remaining checkpoint telemetry conceptually at plateau value for split accounting */
            if (r < early_split) {
                val_at_early  = rec.val_loss;
                test_at_early = rec.test_loss;
            }
            break;
        }
    }

    const auto& last = sum.history.empty()
        ? WspRoundRecord{0, 0, false, false, "-", "-", 0, 0, pr0.loss, pr0.accuracy, val0.loss, val0.accuracy, tst0.loss, tst0.accuracy, ret0.loss, 0, "{}"}
        : sum.history.back();

    sum.total_fwd_evals     = fwd_evals;
    sum.elapsed_seconds     = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    sum.final_practice_loss = last.practice_loss; sum.final_practice_acc = last.practice_acc;
    sum.final_val_loss      = last.val_loss;      sum.final_val_acc      = last.val_acc;
    sum.final_test_loss     = last.test_loss;     sum.final_test_acc     = last.test_acc;
    sum.final_ret_loss      = last.ret_loss;

    sum.early_val_gain        = sum.init_val_loss - val_at_early;
    sum.late_val_gain         = val_at_early - sum.final_val_loss;
    sum.late_test_gain        = test_at_early - sum.final_test_loss;
    sum.unique_tensors_edited = (int)edited_set.size();
    sum.layer0_share          = (sum.total_accepts > 0) ? ((float)layer0_edits / (float)sum.total_accepts) : 0.0f;
    return sum;
}

bool SelfWspEngine::save_comparison_json(
    const std::string& path,
    const WspRunSummary& vanilla,
    const WspRunSummary& random_wsp,
    const WspRunSummary& fixed_plus
) {
    std::ofstream out(path, std::ios::trunc);
    if (!out) return false;
    out << std::fixed << std::setprecision(6);

    auto write_run = [&](const char* key, const WspRunSummary& s, bool comma) {
        out << "  \"" << key << "\": {\n"
            << "    \"mode\": \"" << mode_name(s.mode) << "\",\n"
            << "    \"rounds_completed\": " << s.rounds_completed << ",\n"
            << "    \"total_accepts\": " << s.total_accepts << ",\n"
            << "    \"total_fwd_evals\": " << s.total_fwd_evals << ",\n"
            << "    \"elapsed_seconds\": " << s.elapsed_seconds << ",\n"
            << "    \"init_practice_loss\": " << s.init_practice_loss << ", \"final_practice_loss\": " << s.final_practice_loss << ",\n"
            << "    \"init_practice_acc\": "  << s.init_practice_acc  << ", \"final_practice_acc\": "  << s.final_practice_acc  << ",\n"
            << "    \"init_val_loss\": "      << s.init_val_loss      << ", \"final_val_loss\": "      << s.final_val_loss      << ",\n"
            << "    \"init_val_acc\": "       << s.init_val_acc       << ", \"final_val_acc\": "       << s.final_val_acc       << ",\n"
            << "    \"init_test_loss\": "     << s.init_test_loss     << ", \"final_test_loss\": "     << s.final_test_loss     << ",\n"
            << "    \"init_test_acc\": "      << s.init_test_acc      << ", \"final_test_acc\": "      << s.final_test_acc      << ",\n"
            << "    \"init_ret_loss\": "      << s.init_ret_loss      << ", \"final_ret_loss\": "      << s.final_ret_loss      << ",\n"
            << "    \"early_val_gain\": "     << s.early_val_gain     << ", \"late_val_gain\": "       << s.late_val_gain       << ",\n"
            << "    \"late_test_gain\": "     << s.late_test_gain     << ",\n"
            << "    \"unique_tensors_edited\": " << s.unique_tensors_edited << ",\n"
            << "    \"layer0_share\": "       << s.layer0_share       << ",\n"
            << "    \"trajectory\": [\n";
        for (size_t i = 0; i < s.history.size(); ++i) {
            const auto& r = s.history[i];
            out << "      {\"round\":" << r.round
                << ",\"accepted\":" << (r.accepted ? "true" : "false")
                << ",\"tensor\":\"" << json_escape(r.target_tensor) << "\""
                << ",\"op\":\"" << json_escape(r.op_name) << "\""
                << ",\"prac_loss\":" << r.practice_loss
                << ",\"val_loss\":" << r.val_loss
                << ",\"val_acc\":" << r.val_acc
                << ",\"test_loss\":" << r.test_loss
                << ",\"test_acc\":" << r.test_acc
                << ",\"ret_loss\":" << r.ret_loss
                << "}" << (i + 1 < s.history.size() ? "," : "") << "\n";
        }
        out << "    ]\n  }" << (comma ? "," : "") << "\n";
    };

    out << "{\n"
        << "  \"paper_reference\": \"Self-WSP (Ling et al., arXiv:2611.28833) + FWSP (Yao, arXiv:2611.34612)\",\n"
        << "  \"engine\": \"DiceRNN 100% Pure C++20 Forward-Only Self-WSP+ (0 Backprop, 0 Python)\",\n";
    write_run("vanilla_self_wsp", vanilla, true);
    write_run("random_wsp", random_wsp, true);
    write_run("self_wsp_plus_fixed", fixed_plus, false);
    out << "}\n";
    return (bool)out;
}

} // namespace dicernn
