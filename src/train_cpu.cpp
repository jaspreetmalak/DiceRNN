#include "dicernn/train.hpp"
#include "dicernn/ops.h"
#include "threadpool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <unordered_map>

namespace dicernn {

namespace {

inline float clamp_exp_arg(float x) {
    if (x > 80.0f) return 80.0f;
    if (x < -80.0f) return -80.0f;
    return x;
}

inline float sigmoidf_safe(float x) {
    return 1.0f / (1.0f + expf(-clamp_exp_arg(x)));
}

inline float siluf_safe(float x) {
    return x * sigmoidf_safe(x);
}

inline float silu_deriv_safe(float x) {
    float s = sigmoidf_safe(x);
    return s * (1.0f + x * (1.0f - s));
}

inline uint64_t align64(uint64_t x) {
    return (x + 63ull) & ~63ull;
}

/* Build a valid UTF-8 GPT-2 byte-level DTOK blob when no donor .dicernn is provided */
std::vector<uint8_t> build_byte_level_dtok(int vocab_size, int32_t eos_id) {
    /* Standard GPT-2 byte-to-unicode codepoint map */
    uint32_t b2cp[256];
    bool is_direct[256] = {};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        b2cp[b] = is_direct[b] ? (uint32_t)b : (uint32_t)(256 + extra++);
    }
    auto cp_to_utf8 = [](uint32_t cp) -> std::string {
        std::string out;
        if (cp < 0x80u) {
            out.push_back((char)cp);
        } else if (cp < 0x800u) {
            out.push_back((char)(0xC0u | (cp >> 6)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back((char)(0xE0u | (cp >> 12)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        }
        return out;
    };

    std::vector<uint8_t> blob;
    auto push_bytes = [&](const void* ptr, size_t n) {
        const auto* p = (const uint8_t*)ptr;
        blob.insert(blob.end(), p, p + n);
    };
    auto push_u16 = [&](uint16_t v) { push_bytes(&v, 2); };
    auto push_u32 = [&](uint32_t v) { push_bytes(&v, 4); };

    uint32_t n_vocab = (uint32_t)std::max(vocab_size, 257);
    DiceRnnTokHeader th{};
    th.magic       = 0x4B4F5444u; /* "DTOK" */
    th.pretok_kind = DICERNN_PRETOK_GPT2;
    th.n_vocab     = n_vocab;
    th.n_merges    = 0;
    th.n_special   = 1;
    th.reserved    = 0;
    push_bytes(&th, sizeof(th));

    /* Map byte b -> token id (b + 1) when eos_id == 0, else byte b -> token id b */
    for (uint32_t i = 0; i < n_vocab; ++i) {
        std::string piece;
        if ((int32_t)i == eos_id) {
            piece = "<|endoftext|>";
        } else {
            int b = (eos_id == 0) ? ((int)i - 1) : (int)i;
            if (b >= 0 && b < 256) {
                piece = cp_to_utf8(b2cp[b]);
            } else {
                piece = "<tok_" + std::to_string(i) + ">";
            }
        }
        push_u16((uint16_t)piece.size());
        push_bytes(piece.data(), piece.size());
    }
    /* Special token: <|endoftext|> */
    std::string eos_str = "<|endoftext|>";
    push_u32((uint32_t)std::max(0, eos_id));
    push_u16((uint16_t)eos_str.size());
    push_bytes(eos_str.data(), eos_str.size());
    return blob;
}

/* Extract embedded DTOK blob from an existing .dicernn file */
bool extract_dtok_blob(const std::string& path, std::vector<uint8_t>& out_blob) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    DiceRnnHeader h{};
    f.read((char*)&h, sizeof(h));
    if (!f || memcmp(h.magic, DICERNN_MAGIC, 8) != 0 || h.tok_bytes == 0) return false;
    out_blob.resize((size_t)h.tok_bytes);
    f.seekg((std::streamoff)h.tok_offset, std::ios::beg);
    f.read((char*)out_blob.data(), (std::streamsize)h.tok_bytes);
    return (bool)f;
}

} // namespace

/* ============================================================================
 * TokenDataset
 * ============================================================================ */

bool TokenDataset::load_bin_u16(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize sz = f.tellg();
    if (sz < 4) return false;
    f.seekg(0, std::ios::beg);
    size_t n = (size_t)sz / sizeof(uint16_t);
    std::vector<uint16_t> raw(n);
    f.read((char*)raw.data(), (std::streamsize)(n * sizeof(uint16_t)));
    if (!f) return false;
    tokens_.resize(n);
    for (size_t i = 0; i < n; ++i) tokens_[i] = (int32_t)raw[i];
    return true;
}

bool TokenDataset::load_bin_u32(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize sz = f.tellg();
    if (sz < 8) return false;
    f.seekg(0, std::ios::beg);
    size_t n = (size_t)sz / sizeof(uint32_t);
    tokens_.resize(n);
    f.read((char*)tokens_.data(), (std::streamsize)(n * sizeof(int32_t)));
    return (bool)f;
}

bool TokenDataset::load_text_file(const std::string& path, const Tokenizer& tok, int32_t eos_id) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (content.empty()) return false;
    tokens_ = tok.encode(content);
    if (tokens_.empty() || tokens_.back() != eos_id) tokens_.push_back(eos_id);
    return !tokens_.empty();
}

bool TokenDataset::load_text_bytes(const std::string& path, int vocab_size, int32_t eos_id) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (content.empty()) return false;
    tokens_.clear();
    tokens_.reserve(content.size() + 1);
    for (unsigned char c : content) {
        int32_t tid = (eos_id == 0) ? ((int32_t)c + 1) : (int32_t)c;
        if (tid >= vocab_size) tid = (tid % std::max(1, vocab_size - 1)) + 1;
        tokens_.push_back(tid);
    }
    tokens_.push_back(eos_id);
    return true;
}

void TokenDataset::generate_synthetic(size_t n_tokens, int vocab_size, int32_t eos_id, uint32_t seed) {
    tokens_.clear();
    tokens_.reserve(n_tokens);
    std::mt19937 rng(seed);
    /* Structured learnable corpus: repeating motif blocks + associative recall pairs + doc boundaries */
    int safe_v = std::max(16, vocab_size);
    int non_eos_base = (eos_id == 0) ? 1 : 0;
    int non_eos_span = std::max(8, std::min(safe_v - 2, 250));

    while (tokens_.size() < n_tokens) {
        int doc_len = 64 + (int)(rng() % 192);
        int key = non_eos_base + (int)(rng() % non_eos_span);
        int val = non_eos_base + (int)(rng() % non_eos_span);
        int motif_len = 4 + (int)(rng() % 5);
        int motif[8];
        for (int m = 0; m < motif_len; ++m) {
            motif[m] = non_eos_base + (int)(rng() % non_eos_span);
        }
        for (int i = 0; i < doc_len && tokens_.size() < n_tokens; ++i) {
            int32_t tok;
            if (i == 0) tok = key;
            else if (i == 1) tok = val;
            else if (i == doc_len - 2) tok = key;
            else if (i == doc_len - 1) tok = val;
            else tok = motif[i % motif_len];
            if (tok == eos_id) tok = (tok + 1) % safe_v;
            tokens_.push_back(tok);
        }
        if (tokens_.size() < n_tokens) tokens_.push_back(eos_id);
    }
}

void TokenDataset::sample_batch(
    int B, int T, std::mt19937& rng,
    std::vector<int32_t>& x_out,
    std::vector<int32_t>& y_out
) const {
    x_out.resize((size_t)(B * T));
    y_out.resize((size_t)(B * T));
    const size_t n = tokens_.size();
    if (n <= (size_t)(T + 1)) {
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                size_t pos = ((size_t)b * 7u + (size_t)t) % std::max<size_t>(1, n);
                size_t nxt = (pos + 1u) % std::max<size_t>(1, n);
                x_out[(size_t)b * T + t] = tokens_[pos];
                y_out[(size_t)b * T + t] = tokens_[nxt];
            }
        }
        return;
    }
    std::uniform_int_distribution<size_t> dist(0, n - (size_t)T - 1);
    for (int b = 0; b < B; ++b) {
        size_t start = dist(rng);
        memcpy(x_out.data() + (size_t)b * T, tokens_.data() + start, (size_t)T * sizeof(int32_t));
        memcpy(y_out.data() + (size_t)b * T, tokens_.data() + start + 1, (size_t)T * sizeof(int32_t));
    }
}

/* ============================================================================
 * TrainablePureRNN Construction & Initialization
 * ============================================================================ */

TrainablePureRNN::TrainablePureRNN(const TrainConfig& cfg) : cfg_(cfg) {
    gamma_rank_ = (cfg.gamma_rank > 0) ? cfg.gamma_rank : std::max(16, cfg.d_model / 8);
    pool_ = std::make_unique<ThreadPool>(cfg.n_threads);

    const int V  = cfg.vocab_size;
    const int D  = cfg.d_model;
    const int H  = cfg.n_heads;
    const int Dh = D / H;
    const int F  = cfg.d_ff;
    const int K  = cfg.conv_kernel;

    tok_emb_ = add_param("tok_emb.weight", 2, V, D, 0, 0, false, false);
    norm_f_w_ = add_param("norm_f.weight", 1, D, 0, 0, 0, false, true);

    if (cfg.tie_weights) {
        lm_head_.weight  = tok_emb_;
        lm_head_.bias    = nullptr;
        lm_head_.out_dim = V;
        lm_head_.in_dim  = D;
    } else {
        lm_head_ = add_linear("lm_head", V, D, false, false);
    }

    blocks_.resize((size_t)cfg.n_layers);
    for (int i = 0; i < cfg.n_layers; ++i) {
        TrainBlock& blk = blocks_[(size_t)i];
        blk.layer_idx = i;
        std::string bp = "blocks." + std::to_string(i);
        blk.norm1_w = add_param(bp + ".norm1.weight", 1, D, 0, 0, 0, false, true);
        blk.norm2_w = add_param(bp + ".norm2.weight", 1, D, 0, 0, 0, false, true);

        std::string cp = bp + ".cell";
        blk.q_proj = add_linear(cp + ".q_proj", D, D, cfg.qkv_bias, true);
        blk.k_proj = add_linear(cp + ".k_proj", D, D, cfg.qkv_bias, true);
        blk.v_proj = add_linear(cp + ".v_proj", D, D, cfg.qkv_bias, true);
        blk.g_proj = add_linear(cp + ".g_proj", D, D, false, true);
        blk.o_proj = add_linear(cp + ".o_proj", D, D, false, true);

        blk.conv_q = add_conv1d(cp + ".conv_q", D, K);
        blk.conv_k = add_conv1d(cp + ".conv_k", D, K);
        blk.conv_v = add_conv1d(cp + ".conv_v", D, K);
        blk.head_norm_w = add_param(cp + ".head_norm.weight", 1, Dh, 0, 0, 0, false, true);

        if (i > 0 && cfg.cell_kind != DICERNN_CELL_KDA) {
            blk.vres_gate = add_linear(cp + ".vres_gate", D, D, true, true);
        }

        blk.gamma_down = add_linear(cp + ".gamma_down", gamma_rank_, D, false, true);
        blk.gamma_up   = add_linear(cp + ".gamma_up", D, gamma_rank_, true, true);

        if (cfg.cell_kind == DICERNN_CELL_GENDELTA_VFIRST) {
            blk.a_proj      = add_linear(cp + ".a_proj", D, D, cfg.qkv_bias, true);
            blk.conv_a      = add_conv1d(cp + ".conv_a", D, K);
            blk.a_scale     = add_param(cp + ".a_scale", 1, D, 0, 0, 0, false, true);
            blk.beta_e_proj = add_linear(cp + ".beta_e_proj", H, D, true, false);
            blk.beta_w_proj = add_linear(cp + ".beta_w_proj", H, D, true, false);
        } else if (cfg.cell_kind == DICERNN_CELL_KDA) {
            blk.beta_proj   = add_linear(cp + ".beta_proj", H, D, true, false);
        } else if (cfg.cell_kind == DICERNN_CELL_TITANS_MOMENTUM) {
            blk.beta_proj   = add_linear(cp + ".beta_proj", H, D, true, false);
            blk.eta_proj    = add_linear(cp + ".eta_proj", H, D, true, false);
        }

        blk.ffn_gate_up = add_linear(bp + ".ffn.w_gate_up", 2 * F, D, false, true);
        blk.ffn_down    = add_linear(bp + ".ffn.w_down", D, F, false, true);
    }

    init_weights(cfg.seed);
}

TrainablePureRNN::~TrainablePureRNN() = default;

TrainParam* TrainablePureRNN::add_param(
    const std::string& name,
    int ndim, int s0, int s1, int s2, int s3,
    bool is_2d_hidden, bool no_decay
) {
    auto p = std::make_unique<TrainParam>();
    p->name = name;
    p->ndim = ndim;
    p->shape[0] = s0; p->shape[1] = s1; p->shape[2] = s2; p->shape[3] = s3;
    size_t n = 1;
    for (int d = 0; d < ndim; ++d) n *= (size_t)p->shape[d];
    p->numel = n;
    p->is_2d_hidden = is_2d_hidden;
    p->no_decay = no_decay;
    p->data.assign(n, 0.0f);
    p->grad.assign(n, 0.0f);
    p->m.assign(n, 0.0f);
    p->v.assign(n, 0.0f);
    total_params_ += (uint64_t)n;
    TrainParam* raw = p.get();
    params_.push_back(std::move(p));
    return raw;
}

TrainLinear TrainablePureRNN::add_linear(
    const std::string& prefix,
    int out_dim, int in_dim,
    bool with_bias, bool is_2d_hidden
) {
    TrainLinear lin{};
    lin.out_dim = out_dim;
    lin.in_dim  = in_dim;
    bool use_muon = is_2d_hidden && (out_dim >= 16) && (in_dim >= 16);
    lin.weight = add_param(prefix + ".weight", 2, out_dim, in_dim, 0, 0, use_muon, false);
    if (with_bias) {
        lin.bias = add_param(prefix + ".bias", 1, out_dim, 0, 0, 0, false, true);
    }
    return lin;
}

TrainConv1d TrainablePureRNN::add_conv1d(const std::string& prefix, int dim, int k) {
    TrainConv1d cv{};
    cv.dim = dim;
    cv.k   = k;
    cv.weight = add_param(prefix + ".weight", 2, dim, k, 0, 0, false, true);
    cv.bias   = add_param(prefix + ".bias", 1, dim, 0, 0, 0, false, true);
    return cv;
}

void TrainablePureRNN::init_weights(uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> n02(0.0f, 0.02f);
    float res_std = 0.02f / sqrtf(2.0f * (float)std::max(1, cfg_.n_layers));
    std::normal_distribution<float> n_res(0.0f, res_std);

    for (auto& up : params_) {
        TrainParam& p = *up;
        std::fill(p.grad.begin(), p.grad.end(), 0.0f);
        std::fill(p.m.begin(), p.m.end(), 0.0f);
        std::fill(p.v.begin(), p.v.end(), 0.0f);

        if (p.name.find("norm") != std::string::npos && p.ndim == 1) {
            std::fill(p.data.begin(), p.data.end(), 1.0f);
        } else if (p.name.find(".a_scale") != std::string::npos) {
            std::fill(p.data.begin(), p.data.end(), 0.1f);
        } else if (p.name.find("gamma_up.bias") != std::string::npos) {
            std::fill(p.data.begin(), p.data.end(), 2.0f); /* sigmoid(2.0) ~ 0.88 retention */
        } else if (p.name.find("vres_gate.bias") != std::string::npos) {
            std::fill(p.data.begin(), p.data.end(), -2.0f);
        } else if (p.name.find("eta_proj.bias") != std::string::npos) {
            std::fill(p.data.begin(), p.data.end(), -1.0f);
        } else if (p.name.find(".bias") != std::string::npos) {
            std::fill(p.data.begin(), p.data.end(), 0.0f);
        } else if (p.name.find(".conv_") != std::string::npos && p.name.find(".weight") != std::string::npos) {
            /* Causal conv initialized near identity on current tap (k-1) */
            int dim = p.shape[0], k = p.shape[1];
            std::normal_distribution<float> n_conv(0.0f, 0.05f);
            for (int d = 0; d < dim; ++d) {
                for (int j = 0; j < k; ++j) {
                    p.data[(size_t)d * k + j] = (j == k - 1) ? (0.85f + n_conv(rng)) : n_conv(rng);
                }
            }
        } else if (p.name.find(".o_proj.weight") != std::string::npos ||
                   p.name.find(".w_down.weight") != std::string::npos) {
            for (float& v : p.data) v = n_res(rng);
        } else {
            for (float& v : p.data) v = n02(rng);
        }
    }
    opt_step_ = 0;
}

/* ============================================================================
 * Native .dicernn Loading & Saving (FP16 + Per-Channel Symmetric INT8!)
 * ============================================================================ */

bool TrainablePureRNN::load_from_dicernn(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    DiceRnnHeader hdr{};
    f.read((char*)&hdr, sizeof(hdr));
    if (!f || memcmp(hdr.magic, DICERNN_MAGIC, 8) != 0) return false;

    std::vector<DiceRnnTensorEntry> entries(hdr.n_tensors);
    f.seekg((std::streamoff)hdr.dir_offset, std::ios::beg);
    f.read((char*)entries.data(), (std::streamsize)(entries.size() * sizeof(DiceRnnTensorEntry)));
    if (!f) return false;

    std::unordered_map<std::string, const DiceRnnTensorEntry*> by_name;
    for (const auto& e : entries) by_name[std::string(e.name)] = &e;

    auto read_raw = [&](const DiceRnnTensorEntry* e, void* dst) -> bool {
        f.seekg((std::streamoff)e->data_offset, std::ios::beg);
        f.read((char*)dst, (std::streamsize)e->data_bytes);
        return (bool)f;
    };

    for (auto& up : params_) {
        TrainParam& p = *up;
        auto it = by_name.find(p.name);
        if (it != by_name.end()) {
            const DiceRnnTensorEntry* e = it->second;
            if (e->dtype == DICERNN_DTYPE_F32 && e->data_bytes == p.numel * sizeof(float)) {
                if (!read_raw(e, p.data.data())) return false;
            } else if (e->dtype == DICERNN_DTYPE_F16 && e->data_bytes == p.numel * sizeof(uint16_t)) {
                std::vector<uint16_t> tmp(p.numel);
                if (!read_raw(e, tmp.data())) return false;
                dicernn_fp16_row_to_fp32(tmp.data(), p.data.data(), (int)p.numel);
            }
            continue;
        }
        /* Check for Per-Channel INT8 qweight + qscale */
        if (p.name.size() > 7 && p.name.substr(p.name.size() - 7) == ".weight") {
            std::string prefix = p.name.substr(0, p.name.size() - 7);
            auto iq = by_name.find(prefix + ".qweight");
            auto is = by_name.find(prefix + ".qscale");
            if (iq != by_name.end() && is != by_name.end()) {
                int out_d = p.shape[0], in_d = p.shape[1];
                std::vector<int8_t> qw(p.numel);
                std::vector<float> qs((size_t)out_d);
                if (!read_raw(iq->second, qw.data())) return false;
                if (!read_raw(is->second, qs.data())) return false;
                for (int r = 0; r < out_d; ++r) {
                    float sc = qs[(size_t)r];
                    for (int c = 0; c < in_d; ++c) {
                        p.data[(size_t)r * in_d + c] = (float)qw[(size_t)r * in_d + c] * sc;
                    }
                }
            }
        }
    }
    return true;
}

bool TrainablePureRNN::save_dicernn(
    const std::string& out_path,
    bool quantize_int8,
    const std::string& donor_tok_dicernn
) const {
    std::vector<uint8_t> dtok_blob;
    if (!donor_tok_dicernn.empty()) {
        if (!extract_dtok_blob(donor_tok_dicernn, dtok_blob)) {
            fprintf(stderr, "[dicernn-train] Warning: failed to read donor tokenizer from %s, using byte-level DTOK\n",
                    donor_tok_dicernn.c_str());
        }
    }
    if (dtok_blob.empty()) {
        dtok_blob = build_byte_level_dtok(cfg_.vocab_size, cfg_.eos_id);
    }

    struct OutTensor {
        std::string name;
        uint32_t dtype = DICERNN_DTYPE_F32;
        uint32_t ndim  = 1;
        uint32_t shape[4] = {0, 0, 0, 0};
        std::vector<uint8_t> bytes;
    };
    std::vector<OutTensor> tensors;
    tensors.reserve(params_.size() * (quantize_int8 ? 2u : 1u));

    auto push_f32 = [&](const std::string& name, int ndim, const int sh[4], const float* src, size_t n) {
        OutTensor t{};
        t.name = name;
        t.dtype = DICERNN_DTYPE_F32;
        t.ndim = (uint32_t)ndim;
        for (int d = 0; d < 4; ++d) t.shape[d] = (uint32_t)sh[d];
        t.bytes.resize(n * sizeof(float));
        memcpy(t.bytes.data(), src, n * sizeof(float));
        tensors.push_back(std::move(t));
    };
    auto push_f16 = [&](const std::string& name, int ndim, const int sh[4], const float* src, size_t n) {
        OutTensor t{};
        t.name = name;
        t.dtype = DICERNN_DTYPE_F16;
        t.ndim = (uint32_t)ndim;
        for (int d = 0; d < 4; ++d) t.shape[d] = (uint32_t)sh[d];
        t.bytes.resize(n * sizeof(uint16_t));
        auto* dst = (uint16_t*)t.bytes.data();
        for (size_t i = 0; i < n; ++i) dst[i] = dicernn_fp32_to_fp16(src[i]);
        tensors.push_back(std::move(t));
    };

    for (const auto& up : params_) {
        const TrainParam& p = *up;
        bool is_emb_or_head = (p.name == "tok_emb.weight" || p.name == "lm_head.weight");
        bool is_conv = (p.name.find(".conv_") != std::string::npos);
        bool is_linear_2d = (p.ndim == 2 && !is_emb_or_head && !is_conv &&
                             p.name.size() > 7 && p.name.substr(p.name.size() - 7) == ".weight");

        if (is_emb_or_head) {
            push_f16(p.name, p.ndim, p.shape, p.data.data(), p.numel);
        } else if (is_linear_2d && quantize_int8) {
            std::string prefix = p.name.substr(0, p.name.size() - 7);
            int out_d = p.shape[0], in_d = p.shape[1];
            OutTensor tq{}, ts{}, tr{};
            tq.name = prefix + ".qweight"; tq.dtype = DICERNN_DTYPE_I8;  tq.ndim = 2;
            tq.shape[0] = (uint32_t)out_d; tq.shape[1] = (uint32_t)in_d;
            tq.bytes.resize((size_t)out_d * (size_t)in_d);

            ts.name = prefix + ".qscale";  ts.dtype = DICERNN_DTYPE_F32; ts.ndim = 1;
            ts.shape[0] = (uint32_t)out_d;
            ts.bytes.resize((size_t)out_d * sizeof(float));

            tr.name = prefix + ".qrowsum"; tr.dtype = DICERNN_DTYPE_I32; tr.ndim = 1;
            tr.shape[0] = (uint32_t)out_d;
            tr.bytes.resize((size_t)out_d * sizeof(int32_t));

            auto* qw = (int8_t*)tq.bytes.data();
            auto* qs = (float*)ts.bytes.data();
            auto* qr = (int32_t*)tr.bytes.data();

            for (int r = 0; r < out_d; ++r) {
                const float* row = p.data.data() + (size_t)r * in_d;
                float amax = 0.0f;
                for (int c = 0; c < in_d; ++c) {
                    float a = fabsf(row[c]);
                    if (a > amax) amax = a;
                }
                float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
                float inv_sc = 1.0f / sc;
                qs[r] = sc;
                int32_t rsum = 0;
                int8_t* qrow = qw + (size_t)r * in_d;
                for (int c = 0; c < in_d; ++c) {
                    int q = (int)lrintf(row[c] * inv_sc);
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    qrow[c] = (int8_t)q;
                    rsum += q;
                }
                qr[r] = rsum;
            }
            tensors.push_back(std::move(tq));
            tensors.push_back(std::move(ts));
            tensors.push_back(std::move(tr));
        } else if (is_linear_2d) {
            push_f16(p.name, p.ndim, p.shape, p.data.data(), p.numel);
        } else {
            push_f32(p.name, p.ndim, p.shape, p.data.data(), p.numel);
        }
    }

    DiceRnnHeader hdr{};
    memcpy(hdr.magic, DICERNN_MAGIC, 8);
    hdr.version     = DICERNN_FORMAT_VER;
    hdr.flags       = 0;
    if (cfg_.tie_weights) hdr.flags |= DICERNN_FLAG_TIE_WEIGHTS;
    if (cfg_.qkv_bias)    hdr.flags |= DICERNN_FLAG_QKV_BIAS;
    if (quantize_int8)    hdr.flags |= DICERNN_FLAG_PER_CHANNEL;

    hdr.vocab_size  = (uint32_t)cfg_.vocab_size;
    hdr.d_model     = (uint32_t)cfg_.d_model;
    hdr.n_layers    = (uint32_t)cfg_.n_layers;
    hdr.n_heads     = (uint32_t)cfg_.n_heads;
    hdr.d_ff        = (uint32_t)cfg_.d_ff;
    hdr.conv_kernel = (uint32_t)cfg_.conv_kernel;
    hdr.cell_kind   = cfg_.cell_kind;
    hdr.gate_mode   = DICERNN_GATE_LEGACY;
    hdr.ttt_chunk_size = 0;
    hdr.ttt_mlp_mult   = 0;
    hdr.eos_id      = cfg_.eos_id;
    hdr.im_start_id = -1;
    hdr.im_end_id   = -1;
    hdr.calc_expert_layer = -1;
    hdr.vm_expert_layer   = -1;
    hdr.calc_digits = 24;
    hdr.vm_max_cycles = 64;
    hdr.loop_iters  = 1;
    hdr.chat_format = DICERNN_CHAT_INSTRUCT;
    hdr.pretok_kind = DICERNN_PRETOK_GPT2;
    hdr.rms_norm_eps = cfg_.rms_norm_eps;
    hdr.total_params = total_params_;
    hdr.n_stop_ids  = 1;
    hdr.stop_ids[0] = cfg_.eos_id;

    uint64_t cur = align64(sizeof(DiceRnnHeader));
    hdr.tok_offset = cur;
    hdr.tok_bytes  = (uint64_t)dtok_blob.size();
    cur = align64(cur + hdr.tok_bytes);

    std::vector<DiceRnnTensorEntry> dir(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        DiceRnnTensorEntry& e = dir[i];
        memset(&e, 0, sizeof(e));
        strncpy(e.name, tensors[i].name.c_str(), sizeof(e.name) - 1);
        e.dtype = tensors[i].dtype;
        e.ndim  = tensors[i].ndim;
        for (int d = 0; d < 4; ++d) e.shape[d] = tensors[i].shape[d];
        e.data_offset = cur;
        e.data_bytes  = (uint64_t)tensors[i].bytes.size();
        cur = align64(cur + e.data_bytes);
    }
    hdr.n_tensors  = (uint32_t)tensors.size();
    hdr.dir_offset = cur;

    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out) return false;

    auto write_pad = [&](uint64_t target_off) {
        uint64_t pos = (uint64_t)out.tellp();
        if (target_off > pos) {
            static const uint8_t zeros[64] = {};
            uint64_t rem = target_off - pos;
            while (rem > 0) {
                uint64_t chunk = std::min<uint64_t>(rem, 64);
                out.write((const char*)zeros, (std::streamsize)chunk);
                rem -= chunk;
            }
        }
    };

    out.write((const char*)&hdr, sizeof(hdr));
    write_pad(hdr.tok_offset);
    out.write((const char*)dtok_blob.data(), (std::streamsize)dtok_blob.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        write_pad(dir[i].data_offset);
        out.write((const char*)tensors[i].bytes.data(), (std::streamsize)tensors[i].bytes.size());
    }
    write_pad(hdr.dir_offset);
    out.write((const char*)dir.data(), (std::streamsize)(dir.size() * sizeof(DiceRnnTensorEntry)));
    return (bool)out;
}

/* ============================================================================
 * CPU Math Helpers (Multi-threaded GEMM + Linear + Norm + Conv + Recurrent Cells)
 * ============================================================================ */

void TrainablePureRNN::gemm_mt(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    int transA, int transB, int accum
) const {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((long long)M * N * K < 65536LL || M < 4 || !pool_) {
        dicernn_gemm_f32_rows(A, B, C, M, N, K, transA, transB, accum, 0, M);
    } else {
        pool_->parallel_for(M, [&](int mb, int me) {
            dicernn_gemm_f32_rows(A, B, C, M, N, K, transA, transB, accum, mb, me);
        });
    }
}

void TrainablePureRNN::linear_fwd_bt(const TrainLinear& lin, const float* X, float* Y, int N) const {
    /* Y[N, out] = X[N, in] * W[out, in]^T + bias */
    gemm_mt(X, lin.weight->data.data(), Y, N, lin.out_dim, lin.in_dim, 0, 1, 0);
    if (lin.bias) {
        const float* b = lin.bias->data.data();
        const int O = lin.out_dim;
        for (int n = 0; n < N; ++n) {
            float* yr = Y + (size_t)n * O;
            for (int o = 0; o < O; ++o) yr[o] += b[o];
        }
    }
}

void TrainablePureRNN::linear_bwd_bt(
    const TrainLinear& lin,
    const float* X, const float* dY, float* dX,
    int N, bool accum_dx
) const {
    const int O = lin.out_dim;
    const int I = lin.in_dim;
    /* dW[O, I] += dY[N, O]^T * X[N, I] */
    gemm_mt(dY, X, lin.weight->grad.data(), O, I, N, 1, 0, 1);
    /* db[O] += sum_n dY[n, O] */
    if (lin.bias) {
        float* db = lin.bias->grad.data();
        for (int n = 0; n < N; ++n) {
            const float* dyr = dY + (size_t)n * O;
            for (int o = 0; o < O; ++o) db[o] += dyr[o];
        }
    }
    /* dX[N, I] (+)= dY[N, O] * W[O, I] */
    if (dX) {
        gemm_mt(dY, lin.weight->data.data(), dX, N, I, O, 0, 0, accum_dx ? 1 : 0);
    }
}

namespace {

void rmsnorm_fwd_bt(const float* x, const float* w, float* out, float* rstd, int N, int D, float eps) {
    for (int n = 0; n < N; ++n) {
        const float* xr = x + (size_t)n * D;
        float* orow = out + (size_t)n * D;
        float ss = 0.0f;
        for (int d = 0; d < D; ++d) ss += xr[d] * xr[d];
        float inv = 1.0f / sqrtf(ss / (float)D + eps);
        rstd[n] = inv;
        for (int d = 0; d < D; ++d) orow[d] = xr[d] * inv * w[d];
    }
}

void rmsnorm_bwd_bt(
    const float* x, const float* w, const float* dy, const float* rstd,
    float* dx, float* dw, int N, int D, bool accum_dx
) {
    for (int n = 0; n < N; ++n) {
        const float* xr  = x  + (size_t)n * D;
        const float* dyr = dy + (size_t)n * D;
        float* dxr       = dx + (size_t)n * D;
        float inv = rstd[n];
        float dot = 0.0f;
        for (int d = 0; d < D; ++d) {
            float dyw = dyr[d] * w[d];
            dot += dyw * xr[d];
            dw[d] += dyr[d] * (xr[d] * inv);
        }
        float coeff = dot * (inv * inv) / (float)D;
        if (accum_dx) {
            for (int d = 0; d < D; ++d) dxr[d] += inv * (dyr[d] * w[d] - xr[d] * coeff);
        } else {
            for (int d = 0; d < D; ++d) dxr[d] = inv * (dyr[d] * w[d] - xr[d] * coeff);
        }
    }
}

void l2norm_heads_fwd_bt(const float* x, float* out, float* inv_nrm, int N, int H, int Dh, float eps) {
    for (int n = 0; n < N; ++n) {
        for (int h = 0; h < H; ++h) {
            const float* xr = x + ((size_t)n * H + h) * Dh;
            float* orow = out + ((size_t)n * H + h) * Dh;
            float ss = 0.0f;
            for (int j = 0; j < Dh; ++j) ss += xr[j] * xr[j];
            float inv = 1.0f / sqrtf(ss + eps);
            inv_nrm[(size_t)n * H + h] = inv;
            for (int j = 0; j < Dh; ++j) orow[j] = xr[j] * inv;
        }
    }
}

void l2norm_heads_bwd_bt(
    const float* y_norm, const float* dy, const float* inv_nrm,
    float* dx, int N, int H, int Dh, bool accum_dx
) {
    for (int n = 0; n < N; ++n) {
        for (int h = 0; h < H; ++h) {
            const float* yr  = y_norm + ((size_t)n * H + h) * Dh;
            const float* dyr = dy     + ((size_t)n * H + h) * Dh;
            float* dxr       = dx     + ((size_t)n * H + h) * Dh;
            float inv = inv_nrm[(size_t)n * H + h];
            float dot = 0.0f;
            for (int j = 0; j < Dh; ++j) dot += dyr[j] * yr[j];
            if (accum_dx) {
                for (int j = 0; j < Dh; ++j) dxr[j] += inv * (dyr[j] - dot * yr[j]);
            } else {
                for (int j = 0; j < Dh; ++j) dxr[j] = inv * (dyr[j] - dot * yr[j]);
            }
        }
    }
}

void conv4_silu_fwd_bt(
    const float* x, const TrainConv1d& cv,
    const int* doc_ids, bool has_docs,
    float* pre_silu, float* out,
    int B, int T, int D
) {
    const float* w = cv.weight->data.data();
    const float* bias = cv.bias->data.data();
    const int K = cv.k;
    for (int b = 0; b < B; ++b) {
        const int* doc_b = has_docs ? (doc_ids + (size_t)b * T) : nullptr;
        for (int t = 0; t < T; ++t) {
            int cur_doc = doc_b ? doc_b[t] : 0;
            float* pr = pre_silu + ((size_t)b * T + t) * D;
            float* orow = out + ((size_t)b * T + t) * D;
            for (int d = 0; d < D; ++d) {
                const float* wd = w + (size_t)d * K;
                float acc = bias[d];
                for (int j = 0; j < K; ++j) {
                    int src_t = t - (K - 1 - j);
                    if (src_t >= 0 && (!doc_b || doc_b[src_t] == cur_doc)) {
                        acc += x[((size_t)b * T + src_t) * D + d] * wd[j];
                    }
                }
                pr[d] = acc;
                orow[d] = siluf_safe(acc);
            }
        }
    }
}

void conv4_silu_bwd_bt(
    const float* x, const float* pre_silu, const float* dy,
    const TrainConv1d& cv, const int* doc_ids, bool has_docs,
    float* dx, int B, int T, int D
) {
    const float* w = cv.weight->data.data();
    float* dw = cv.weight->grad.data();
    float* db = cv.bias->grad.data();
    const int K = cv.k;
    const size_t total = (size_t)B * T * D;
    std::vector<float> dz(total);
    for (size_t i = 0; i < total; ++i) {
        dz[i] = dy[i] * silu_deriv_safe(pre_silu[i]);
    }

    for (int b = 0; b < B; ++b) {
        const int* doc_b = has_docs ? (doc_ids + (size_t)b * T) : nullptr;
        for (int t = 0; t < T; ++t) {
            int cur_doc = doc_b ? doc_b[t] : 0;
            const float* dz_r = dz.data() + ((size_t)b * T + t) * D;
            float* dx_r = dx + ((size_t)b * T + t) * D;
            for (int d = 0; d < D; ++d) {
                float dz_val = dz_r[d];
                db[d] += dz_val;
                float* dwd = dw + (size_t)d * K;
                const float* wd = w + (size_t)d * K;
                for (int j = 0; j < K; ++j) {
                    int src_t = t - (K - 1 - j);
                    if (src_t >= 0 && (!doc_b || doc_b[src_t] == cur_doc)) {
                        dwd[j] += dz_val * x[((size_t)b * T + src_t) * D + d];
                    }
                }
                float dx_acc = 0.0f;
                for (int j = 0; j < K; ++j) {
                    int dst_t = t + (K - 1 - j);
                    if (dst_t < T && (!doc_b || doc_b[dst_t] == cur_doc)) {
                        dx_acc += dz[((size_t)b * T + dst_t) * D + d] * wd[j];
                    }
                }
                dx_r[d] = dx_acc;
            }
        }
    }
}

void build_doc_reset_masks(
    const int32_t* x_ids, int B, int T, int32_t eos_id, bool isolate_docs,
    std::vector<int>& doc_ids, std::vector<uint8_t>& reset_mask
) {
    doc_ids.assign((size_t)(B * T), 0);
    reset_mask.assign((size_t)(B * T), 0);
    if (!isolate_docs) return;
    for (int b = 0; b < B; ++b) {
        int cur_doc = 0;
        for (int t = 0; t < T; ++t) {
            if (t > 0 && x_ids[(size_t)b * T + (t - 1)] == eos_id) {
                cur_doc += 1;
                reset_mask[(size_t)b * T + t] = 1;
            }
            doc_ids[(size_t)b * T + t] = cur_doc;
        }
    }
}

/* Per-layer saved activations for exact CPU BPTT */
struct LayerCache {
    std::vector<float> x_in, h1, rstd1;
    std::vector<float> qp, kp, ap, vp, gp, gp_silu;
    std::vector<float> q_pre, k_pre, a_pre, v_pre;
    std::vector<float> qc, kc, ac, vc;
    std::vector<float> vres_alpha, v_flat;
    std::vector<float> qn, kn, an, inv_q, inv_k, inv_a;
    std::vector<float> gd_pre, gd_silu, gamma;
    std::vector<float> be, bw, eta;
    /* Saved recurrent states [B*H, T, Dh*Dh] for exact BPTT */
    std::vector<float> S_hist;
    std::vector<float> M_hist;
    std::vector<float> y_rec, yn, rstd_h, y_gated;
    std::vector<float> x_mid, h2, rstd2;
    std::vector<float> gu, ffn_mid;
};

} // namespace

/* ============================================================================
 * Exact Analytical CPU Forward + BPTT Backward
 * ============================================================================ */

void TrainablePureRNN::zero_grad() {
    for (auto& p : params_) {
        std::fill(p->grad.begin(), p->grad.end(), 0.0f);
    }
}

TrainablePureRNN::ForwardEvalResult TrainablePureRNN::forward_eval_cpu(
    const int32_t* x_ids,
    const int32_t* y_ids,
    int B, int T,
    const uint8_t* score_mask,
    ForwardActSnapshot* acts_out
) const {
    const int N  = B * T;
    const int V  = cfg_.vocab_size;
    const int D  = cfg_.d_model;
    const int H  = cfg_.n_heads;
    const int Dh = D / H;
    const int F  = cfg_.d_ff;
    const int L  = cfg_.n_layers;

    if (acts_out) {
        acts_out->N = N;
        acts_out->h1.resize((size_t)L);
        acts_out->y_gated.resize((size_t)L);
        acts_out->h2.resize((size_t)L);
        acts_out->ffn_mid.resize((size_t)L);
    }

    std::vector<int> doc_ids;
    std::vector<uint8_t> reset_mask;
    build_doc_reset_masks(x_ids, B, T, cfg_.eos_id, cfg_.isolate_docs, doc_ids, reset_mask);

    std::vector<float> x((size_t)N * D);
    for (int n = 0; n < N; ++n) {
        int32_t tid = std::max(0, std::min(V - 1, x_ids[n]));
        memcpy(x.data() + (size_t)n * D, tok_emb_->data.data() + (size_t)tid * D, (size_t)D * sizeof(float));
    }

    std::vector<float> v_first((size_t)N * D, 0.0f);
    std::vector<float> h1((size_t)N * D), rstd((size_t)N);
    std::vector<float> qp((size_t)N * D), kp((size_t)N * D), vp((size_t)N * D), gp((size_t)N * D);
    std::vector<float> q_pre((size_t)N * D), k_pre((size_t)N * D), v_pre((size_t)N * D);
    std::vector<float> qc((size_t)N * D), kc((size_t)N * D), vc((size_t)N * D), v_flat((size_t)N * D);
    std::vector<float> qn((size_t)N * D), kn((size_t)N * D), inv_q((size_t)N * H), inv_k((size_t)N * H);
    std::vector<float> gd((size_t)N * gamma_rank_), gamma((size_t)N * D);
    std::vector<float> y_rec((size_t)N * D), yn((size_t)N * D), h_rec((size_t)N * D);
    std::vector<float> h2((size_t)N * D), gu((size_t)N * 2 * F), mid((size_t)N * F), ffn_out((size_t)N * D);

    std::vector<float> ap, a_pre, ac, a_raw, an, inv_a;
    if (cfg_.cell_kind == DICERNN_CELL_GENDELTA_VFIRST) {
        ap.resize((size_t)N * D); a_pre.resize((size_t)N * D); ac.resize((size_t)N * D);
        a_raw.resize((size_t)N * D); an.resize((size_t)N * D); inv_a.resize((size_t)N * H);
    }

    for (int l = 0; l < L; ++l) {
        const TrainBlock& blk = blocks_[(size_t)l];
        rmsnorm_fwd_bt(x.data(), blk.norm1_w->data.data(), h1.data(), rstd.data(), N, D, cfg_.rms_norm_eps);
        if (acts_out) acts_out->h1[(size_t)l] = h1;

        linear_fwd_bt(blk.q_proj, h1.data(), qp.data(), N);
        linear_fwd_bt(blk.k_proj, h1.data(), kp.data(), N);
        linear_fwd_bt(blk.v_proj, h1.data(), vp.data(), N);
        linear_fwd_bt(blk.g_proj, h1.data(), gp.data(), N);

        conv4_silu_fwd_bt(qp.data(), blk.conv_q, doc_ids.data(), cfg_.isolate_docs, q_pre.data(), qc.data(), B, T, D);
        conv4_silu_fwd_bt(kp.data(), blk.conv_k, doc_ids.data(), cfg_.isolate_docs, k_pre.data(), kc.data(), B, T, D);
        conv4_silu_fwd_bt(vp.data(), blk.conv_v, doc_ids.data(), cfg_.isolate_docs, v_pre.data(), vc.data(), B, T, D);
        for (size_t i = 0; i < (size_t)N * D; ++i) gp[i] = siluf_safe(gp[i]);

        if (cfg_.cell_kind == DICERNN_CELL_KDA) {
            v_flat = vc;
        } else if (l == 0) {
            v_first = vc;
            v_flat  = vc;
        } else {
            linear_fwd_bt(blk.vres_gate, h1.data(), v_flat.data(), N);
            for (size_t i = 0; i < (size_t)N * D; ++i) {
                float al = sigmoidf_safe(v_flat[i]);
                v_flat[i] = vc[i] + al * (v_first[i] - vc[i]);
            }
        }

        linear_fwd_bt(blk.gamma_down, h1.data(), gd.data(), N);
        for (float& g : gd) g = siluf_safe(g);
        linear_fwd_bt(blk.gamma_up, gd.data(), gamma.data(), N);
        for (float& g : gamma) g = sigmoidf_safe(g);

        l2norm_heads_fwd_bt(qc.data(), qn.data(), inv_q.data(), N, H, Dh, 1e-6f);
        l2norm_heads_fwd_bt(kc.data(), kn.data(), inv_k.data(), N, H, Dh, 1e-6f);

        if (cfg_.cell_kind == DICERNN_CELL_GENDELTA_VFIRST) {
            linear_fwd_bt(blk.a_proj, h1.data(), ap.data(), N);
            conv4_silu_fwd_bt(ap.data(), blk.conv_a, doc_ids.data(), cfg_.isolate_docs, a_pre.data(), ac.data(), B, T, D);
            const float* asc = blk.a_scale->data.data();
            for (int n = 0; n < N; ++n) {
                for (int d = 0; d < D; ++d) {
                    size_t idx = (size_t)n * D + d;
                    a_raw[idx] = kc[idx] + asc[d] * ac[idx];
                }
            }
            l2norm_heads_fwd_bt(a_raw.data(), an.data(), inv_a.data(), N, H, Dh, 1e-6f);

            std::vector<float> be((size_t)N * H), bw((size_t)N * H);
            linear_fwd_bt(blk.beta_e_proj, h1.data(), be.data(), N);
            linear_fwd_bt(blk.beta_w_proj, h1.data(), bw.data(), N);
            for (float& v : be) v = 2.0f * sigmoidf_safe(v);
            for (float& v : bw) v = 2.0f * sigmoidf_safe(v);

            pool_->parallel_for(B * H, [&](int bh0, int bh1) {
                std::vector<float> S((size_t)Dh * Dh);
                for (int bh = bh0; bh < bh1; ++bh) {
                    int b = bh / H, h = bh % H;
                    std::fill(S.begin(), S.end(), 0.0f);
                    for (int t = 0; t < T; ++t) {
                        if (reset_mask[(size_t)b * T + t]) std::fill(S.begin(), S.end(), 0.0f);
                        size_t off = ((size_t)b * T + t) * D + (size_t)h * Dh;
                        size_t sc  = ((size_t)b * T + t) * H + h;
                        dicernn_gendelta_head_step(
                            S.data(), qn.data() + off, kn.data() + off, an.data() + off,
                            v_flat.data() + off, gamma.data() + off, be[sc], bw[sc],
                            y_rec.data() + off, Dh
                        );
                    }
                }
            });
        } else if (cfg_.cell_kind == DICERNN_CELL_KDA) {
            std::vector<float> beta((size_t)N * H);
            linear_fwd_bt(blk.beta_proj, h1.data(), beta.data(), N);
            for (float& v : beta) v = 2.0f * sigmoidf_safe(v);
            pool_->parallel_for(B * H, [&](int bh0, int bh1) {
                std::vector<float> S((size_t)Dh * Dh);
                for (int bh = bh0; bh < bh1; ++bh) {
                    int b = bh / H, h = bh % H;
                    std::fill(S.begin(), S.end(), 0.0f);
                    for (int t = 0; t < T; ++t) {
                        if (reset_mask[(size_t)b * T + t]) std::fill(S.begin(), S.end(), 0.0f);
                        size_t off = ((size_t)b * T + t) * D + (size_t)h * Dh;
                        size_t sc  = ((size_t)b * T + t) * H + h;
                        dicernn_kda_head_step(
                            S.data(), qn.data() + off, kn.data() + off, v_flat.data() + off,
                            gamma.data() + off, beta[sc], y_rec.data() + off, Dh
                        );
                    }
                }
            });
        } else {
            std::vector<float> beta((size_t)N * H), eta((size_t)N * H);
            linear_fwd_bt(blk.beta_proj, h1.data(), beta.data(), N);
            linear_fwd_bt(blk.eta_proj,  h1.data(), eta.data(), N);
            for (float& v : beta) v = 2.0f * sigmoidf_safe(v);
            for (float& v : eta)  v = 0.85f * sigmoidf_safe(v);
            pool_->parallel_for(B * H, [&](int bh0, int bh1) {
                std::vector<float> S((size_t)Dh * Dh), M((size_t)Dh * Dh);
                for (int bh = bh0; bh < bh1; ++bh) {
                    int b = bh / H, h = bh % H;
                    std::fill(S.begin(), S.end(), 0.0f);
                    std::fill(M.begin(), M.end(), 0.0f);
                    for (int t = 0; t < T; ++t) {
                        if (reset_mask[(size_t)b * T + t]) {
                            std::fill(S.begin(), S.end(), 0.0f);
                            std::fill(M.begin(), M.end(), 0.0f);
                        }
                        size_t off = ((size_t)b * T + t) * D + (size_t)h * Dh;
                        size_t sc  = ((size_t)b * T + t) * H + h;
                        dicernn_titans_head_step(
                            S.data(), M.data(), qn.data() + off, kn.data() + off, v_flat.data() + off,
                            gamma.data() + off, beta[sc], eta[sc], y_rec.data() + off, Dh
                        );
                    }
                }
            });
        }

        std::vector<float> rstd_h((size_t)N * H);
        rmsnorm_fwd_bt(y_rec.data(), blk.head_norm_w->data.data(), yn.data(), rstd_h.data(), N * H, Dh, 1e-6f);
        for (size_t i = 0; i < (size_t)N * D; ++i) yn[i] *= gp[i];
        if (acts_out) acts_out->y_gated[(size_t)l] = yn;
        linear_fwd_bt(blk.o_proj, yn.data(), h_rec.data(), N);
        for (size_t i = 0; i < (size_t)N * D; ++i) x[i] += h_rec[i];

        rmsnorm_fwd_bt(x.data(), blk.norm2_w->data.data(), h2.data(), rstd.data(), N, D, cfg_.rms_norm_eps);
        if (acts_out) acts_out->h2[(size_t)l] = h2;
        linear_fwd_bt(blk.ffn_gate_up, h2.data(), gu.data(), N);
        for (int n = 0; n < N; ++n) {
            const float* gur = gu.data() + (size_t)n * 2 * F;
            float* mr = mid.data() + (size_t)n * F;
            for (int f = 0; f < F; ++f) mr[f] = siluf_safe(gur[f]) * gur[F + f];
        }
        if (acts_out) acts_out->ffn_mid[(size_t)l] = mid;
        linear_fwd_bt(blk.ffn_down, mid.data(), ffn_out.data(), N);
        for (size_t i = 0; i < (size_t)N * D; ++i) x[i] += ffn_out[i];
    }

    std::vector<float> h_final((size_t)N * D);
    rmsnorm_fwd_bt(x.data(), norm_f_w_->data.data(), h_final.data(), rstd.data(), N, D, cfg_.rms_norm_eps);
    if (acts_out) acts_out->h_final = h_final;

    std::vector<float> logits((size_t)N * V);
    linear_fwd_bt(lm_head_, h_final.data(), logits.data(), N);

    double total_loss = 0.0;
    double total_margin = 0.0;
    int correct = 0;
    int n_scored = 0;
    if (acts_out) {
        acts_out->scored_indices.clear();
        acts_out->err_logits.clear();
        acts_out->err_resid.clear();
    }
    for (int n = 0; n < N; ++n) {
        if (score_mask && score_mask[n] == 0) continue;
        const float* zr = logits.data() + (size_t)n * V;
        int32_t tgt = std::max(0, std::min(V - 1, y_ids[n]));
        float mx = zr[0];
        int argmax = 0;
        float second_other = -1e30f;
        for (int v = 0; v < V; ++v) {
            if (zr[v] > mx) { mx = zr[v]; argmax = v; }
            if (v != tgt && zr[v] > second_other) second_other = zr[v];
        }
        double sum_e = 0.0;
        for (int v = 0; v < V; ++v) sum_e += exp((double)(zr[v] - mx));
        double lse = (double)mx + log(sum_e);
        total_loss += (lse - (double)zr[tgt]);
        total_margin += (double)(zr[tgt] - second_other);
        if (argmax == tgt) correct++;
        if (acts_out) {
            acts_out->scored_indices.push_back(n);
            size_t base_e = acts_out->err_logits.size();
            acts_out->err_logits.resize(base_e + (size_t)V);
            float inv_s = (float)(1.0 / sum_e);
            for (int v = 0; v < V; ++v) {
                float prob = expf(zr[v] - mx) * inv_s;
                acts_out->err_logits[base_e + (size_t)v] = ((v == tgt) ? 1.0f : 0.0f) - prob;
            }
        }
        n_scored++;
    }
    if (acts_out && n_scored > 0) {
        float inv_ns = 1.0f / (float)n_scored;
        for (float& e : acts_out->err_logits) e *= inv_ns;
        acts_out->err_resid.assign((size_t)n_scored * D, 0.0f);
        /* Forward-only residual credit projection: err_resid[n_s, D] = err_logits[n_s, V] @ W_head[V, D] */
        gemm_mt(acts_out->err_logits.data(), lm_head_.weight->data.data(), acts_out->err_resid.data(),
                n_scored, D, V, 0, 0, 0);
    }
    ForwardEvalResult res{};
    res.n_scored = n_scored;
    if (n_scored > 0) {
        res.loss_f64    = total_loss / (double)n_scored;
        res.loss        = (float)res.loss_f64;
        res.accuracy    = (float)((double)correct / (double)n_scored);
        res.mean_margin = (float)(total_margin / (double)n_scored);
    }
    return res;
}

float TrainablePureRNN::forward_loss_cpu(
    const int32_t* x_ids,
    const int32_t* y_ids,
    int B, int T
) {
    return forward_eval_cpu(x_ids, y_ids, B, T, nullptr, nullptr).loss;
}

float TrainablePureRNN::forward_backward_cpu(
    const int32_t* x_ids,
    const int32_t* y_ids,
    int B, int T,
    float loss_scale
) {
    const int N  = B * T;
    const int V  = cfg_.vocab_size;
    const int D  = cfg_.d_model;
    const int H  = cfg_.n_heads;
    const int Dh = D / H;
    const int F  = cfg_.d_ff;
    const int L  = cfg_.n_layers;

    std::vector<int> doc_ids;
    std::vector<uint8_t> reset_mask;
    build_doc_reset_masks(x_ids, B, T, cfg_.eos_id, cfg_.isolate_docs, doc_ids, reset_mask);

    std::vector<LayerCache> caches((size_t)L);
    std::vector<float> x((size_t)N * D);
    for (int n = 0; n < N; ++n) {
        int32_t tid = std::max(0, std::min(V - 1, x_ids[n]));
        memcpy(x.data() + (size_t)n * D, tok_emb_->data.data() + (size_t)tid * D, (size_t)D * sizeof(float));
    }
    std::vector<float> v_first((size_t)N * D, 0.0f);

    /* ==================== FORWARD PASS ==================== */
    for (int l = 0; l < L; ++l) {
        const TrainBlock& blk = blocks_[(size_t)l];
        LayerCache& c = caches[(size_t)l];
        c.x_in = x;
        c.h1.resize((size_t)N * D);
        c.rstd1.resize((size_t)N);
        rmsnorm_fwd_bt(x.data(), blk.norm1_w->data.data(), c.h1.data(), c.rstd1.data(), N, D, cfg_.rms_norm_eps);

        c.qp.resize((size_t)N * D); c.kp.resize((size_t)N * D);
        c.vp.resize((size_t)N * D); c.gp.resize((size_t)N * D); c.gp_silu.resize((size_t)N * D);
        linear_fwd_bt(blk.q_proj, c.h1.data(), c.qp.data(), N);
        linear_fwd_bt(blk.k_proj, c.h1.data(), c.kp.data(), N);
        linear_fwd_bt(blk.v_proj, c.h1.data(), c.vp.data(), N);
        linear_fwd_bt(blk.g_proj, c.h1.data(), c.gp.data(), N);
        for (size_t i = 0; i < (size_t)N * D; ++i) c.gp_silu[i] = siluf_safe(c.gp[i]);

        c.q_pre.resize((size_t)N * D); c.k_pre.resize((size_t)N * D); c.v_pre.resize((size_t)N * D);
        c.qc.resize((size_t)N * D);    c.kc.resize((size_t)N * D);    c.vc.resize((size_t)N * D);
        conv4_silu_fwd_bt(c.qp.data(), blk.conv_q, doc_ids.data(), cfg_.isolate_docs, c.q_pre.data(), c.qc.data(), B, T, D);
        conv4_silu_fwd_bt(c.kp.data(), blk.conv_k, doc_ids.data(), cfg_.isolate_docs, c.k_pre.data(), c.kc.data(), B, T, D);
        conv4_silu_fwd_bt(c.vp.data(), blk.conv_v, doc_ids.data(), cfg_.isolate_docs, c.v_pre.data(), c.vc.data(), B, T, D);

        c.v_flat.resize((size_t)N * D);
        if (cfg_.cell_kind == DICERNN_CELL_KDA) {
            c.v_flat = c.vc;
        } else if (l == 0) {
            v_first  = c.vc;
            c.v_flat = c.vc;
        } else {
            c.vres_alpha.resize((size_t)N * D);
            linear_fwd_bt(blk.vres_gate, c.h1.data(), c.vres_alpha.data(), N);
            for (size_t i = 0; i < (size_t)N * D; ++i) {
                float al = sigmoidf_safe(c.vres_alpha[i]);
                c.vres_alpha[i] = al;
                c.v_flat[i] = c.vc[i] + al * (v_first[i] - c.vc[i]);
            }
        }

        c.gd_pre.resize((size_t)N * gamma_rank_);
        c.gd_silu.resize((size_t)N * gamma_rank_);
        c.gamma.resize((size_t)N * D);
        linear_fwd_bt(blk.gamma_down, c.h1.data(), c.gd_pre.data(), N);
        for (size_t i = 0; i < c.gd_pre.size(); ++i) c.gd_silu[i] = siluf_safe(c.gd_pre[i]);
        linear_fwd_bt(blk.gamma_up, c.gd_silu.data(), c.gamma.data(), N);
        for (float& g : c.gamma) g = sigmoidf_safe(g);

        c.qn.resize((size_t)N * D); c.inv_q.resize((size_t)N * H);
        c.kn.resize((size_t)N * D); c.inv_k.resize((size_t)N * H);
        l2norm_heads_fwd_bt(c.qc.data(), c.qn.data(), c.inv_q.data(), N, H, Dh, 1e-6f);
        l2norm_heads_fwd_bt(c.kc.data(), c.kn.data(), c.inv_k.data(), N, H, Dh, 1e-6f);

        c.y_rec.resize((size_t)N * D);
        c.S_hist.resize((size_t)B * H * T * Dh * Dh);

        if (cfg_.cell_kind == DICERNN_CELL_GENDELTA_VFIRST) {
            c.ap.resize((size_t)N * D); c.a_pre.resize((size_t)N * D); c.ac.resize((size_t)N * D);
            linear_fwd_bt(blk.a_proj, c.h1.data(), c.ap.data(), N);
            conv4_silu_fwd_bt(c.ap.data(), blk.conv_a, doc_ids.data(), cfg_.isolate_docs, c.a_pre.data(), c.ac.data(), B, T, D);

            std::vector<float> a_raw((size_t)N * D);
            const float* asc = blk.a_scale->data.data();
            for (int n = 0; n < N; ++n) {
                for (int d = 0; d < D; ++d) {
                    size_t idx = (size_t)n * D + d;
                    a_raw[idx] = c.kc[idx] + asc[d] * c.ac[idx];
                }
            }
            c.an.resize((size_t)N * D); c.inv_a.resize((size_t)N * H);
            l2norm_heads_fwd_bt(a_raw.data(), c.an.data(), c.inv_a.data(), N, H, Dh, 1e-6f);

            c.be.resize((size_t)N * H); c.bw.resize((size_t)N * H);
            linear_fwd_bt(blk.beta_e_proj, c.h1.data(), c.be.data(), N);
            linear_fwd_bt(blk.beta_w_proj, c.h1.data(), c.bw.data(), N);
            for (float& v : c.be) v = 2.0f * sigmoidf_safe(v);
            for (float& v : c.bw) v = 2.0f * sigmoidf_safe(v);

            pool_->parallel_for(B * H, [&](int bh0, int bh1) {
                std::vector<float> S((size_t)Dh * Dh);
                for (int bh = bh0; bh < bh1; ++bh) {
                    int b = bh / H, h = bh % H;
                    std::fill(S.begin(), S.end(), 0.0f);
                    for (int t = 0; t < T; ++t) {
                        if (reset_mask[(size_t)b * T + t]) std::fill(S.begin(), S.end(), 0.0f);
                        /* Save S_prev (post-reset!) for exact BPTT */
                        float* sh = c.S_hist.data() + ((size_t)bh * T + t) * Dh * Dh;
                        memcpy(sh, S.data(), (size_t)Dh * Dh * sizeof(float));
                        size_t off = ((size_t)b * T + t) * D + (size_t)h * Dh;
                        size_t sc  = ((size_t)b * T + t) * H + h;
                        dicernn_gendelta_head_step(
                            S.data(), c.qn.data() + off, c.kn.data() + off, c.an.data() + off,
                            c.v_flat.data() + off, c.gamma.data() + off, c.be[sc], c.bw[sc],
                            c.y_rec.data() + off, Dh
                        );
                    }
                }
            });
        } else if (cfg_.cell_kind == DICERNN_CELL_KDA) {
            c.be.resize((size_t)N * H);
            linear_fwd_bt(blk.beta_proj, c.h1.data(), c.be.data(), N);
            for (float& v : c.be) v = 2.0f * sigmoidf_safe(v);

            pool_->parallel_for(B * H, [&](int bh0, int bh1) {
                std::vector<float> S((size_t)Dh * Dh);
                for (int bh = bh0; bh < bh1; ++bh) {
                    int b = bh / H, h = bh % H;
                    std::fill(S.begin(), S.end(), 0.0f);
                    for (int t = 0; t < T; ++t) {
                        if (reset_mask[(size_t)b * T + t]) std::fill(S.begin(), S.end(), 0.0f);
                        float* sh = c.S_hist.data() + ((size_t)bh * T + t) * Dh * Dh;
                        memcpy(sh, S.data(), (size_t)Dh * Dh * sizeof(float));
                        size_t off = ((size_t)b * T + t) * D + (size_t)h * Dh;
                        size_t sc  = ((size_t)b * T + t) * H + h;
                        dicernn_kda_head_step(
                            S.data(), c.qn.data() + off, c.kn.data() + off, c.v_flat.data() + off,
                            c.gamma.data() + off, c.be[sc], c.y_rec.data() + off, Dh
                        );
                    }
                }
            });
        } else {
            c.be.resize((size_t)N * H);
            c.eta.resize((size_t)N * H);
            c.M_hist.resize((size_t)B * H * T * Dh * Dh);
            linear_fwd_bt(blk.beta_proj, c.h1.data(), c.be.data(), N);
            linear_fwd_bt(blk.eta_proj,  c.h1.data(), c.eta.data(), N);
            for (float& v : c.be)  v = 2.0f * sigmoidf_safe(v);
            for (float& v : c.eta) v = 0.85f * sigmoidf_safe(v);

            pool_->parallel_for(B * H, [&](int bh0, int bh1) {
                std::vector<float> S((size_t)Dh * Dh), M((size_t)Dh * Dh);
                for (int bh = bh0; bh < bh1; ++bh) {
                    int b = bh / H, h = bh % H;
                    std::fill(S.begin(), S.end(), 0.0f);
                    std::fill(M.begin(), M.end(), 0.0f);
                    for (int t = 0; t < T; ++t) {
                        if (reset_mask[(size_t)b * T + t]) {
                            std::fill(S.begin(), S.end(), 0.0f);
                            std::fill(M.begin(), M.end(), 0.0f);
                        }
                        float* sh = c.S_hist.data() + ((size_t)bh * T + t) * Dh * Dh;
                        float* mh = c.M_hist.data() + ((size_t)bh * T + t) * Dh * Dh;
                        memcpy(sh, S.data(), (size_t)Dh * Dh * sizeof(float));
                        memcpy(mh, M.data(), (size_t)Dh * Dh * sizeof(float));
                        size_t off = ((size_t)b * T + t) * D + (size_t)h * Dh;
                        size_t sc  = ((size_t)b * T + t) * H + h;
                        dicernn_titans_head_step(
                            S.data(), M.data(), c.qn.data() + off, c.kn.data() + off, c.v_flat.data() + off,
                            c.gamma.data() + off, c.be[sc], c.eta[sc], c.y_rec.data() + off, Dh
                        );
                    }
                }
            });
        }

        c.yn.resize((size_t)N * D);
        c.rstd_h.resize((size_t)N * H);
        c.y_gated.resize((size_t)N * D);
        rmsnorm_fwd_bt(c.y_rec.data(), blk.head_norm_w->data.data(), c.yn.data(), c.rstd_h.data(), N * H, Dh, 1e-6f);
        for (size_t i = 0; i < (size_t)N * D; ++i) c.y_gated[i] = c.yn[i] * c.gp_silu[i];

        std::vector<float> h_rec((size_t)N * D);
        linear_fwd_bt(blk.o_proj, c.y_gated.data(), h_rec.data(), N);
        for (size_t i = 0; i < (size_t)N * D; ++i) x[i] += h_rec[i];

        c.x_mid = x;
        c.h2.resize((size_t)N * D);
        c.rstd2.resize((size_t)N);
        rmsnorm_fwd_bt(c.x_mid.data(), blk.norm2_w->data.data(), c.h2.data(), c.rstd2.data(), N, D, cfg_.rms_norm_eps);

        c.gu.resize((size_t)N * 2 * F);
        c.ffn_mid.resize((size_t)N * F);
        linear_fwd_bt(blk.ffn_gate_up, c.h2.data(), c.gu.data(), N);
        for (int n = 0; n < N; ++n) {
            const float* gur = c.gu.data() + (size_t)n * 2 * F;
            float* mr = c.ffn_mid.data() + (size_t)n * F;
            for (int f = 0; f < F; ++f) mr[f] = siluf_safe(gur[f]) * gur[F + f];
        }
        std::vector<float> ffn_out((size_t)N * D);
        linear_fwd_bt(blk.ffn_down, c.ffn_mid.data(), ffn_out.data(), N);
        for (size_t i = 0; i < (size_t)N * D; ++i) x[i] += ffn_out[i];
    }

    /* Final Norm + LM Head + Fused Cross-Entropy Loss & dLogits */
    std::vector<float> h_final((size_t)N * D), rstd_f((size_t)N);
    rmsnorm_fwd_bt(x.data(), norm_f_w_->data.data(), h_final.data(), rstd_f.data(), N, D, cfg_.rms_norm_eps);

    std::vector<float> logits((size_t)N * V);
    linear_fwd_bt(lm_head_, h_final.data(), logits.data(), N);

    std::vector<float> tok_losses((size_t)N, 0.0f);
    std::vector<float> tok_weights((size_t)N, 1.0f);
    double total_loss = 0.0;
    double sum_w = 0.0;

    for (int n = 0; n < N; ++n) {
        float* zr = logits.data() + (size_t)n * V;
        int32_t tgt = std::max(0, std::min(V - 1, y_ids[n]));
        float mx = zr[0];
        for (int v = 1; v < V; ++v) if (zr[v] > mx) mx = zr[v];
        double sum_e = 0.0;
        for (int v = 0; v < V; ++v) {
            float e = expf(zr[v] - mx);
            zr[v] = e; /* overwrite logits in-place with unnormalized exp! */
            sum_e += (double)e;
        }
        float inv_s = (float)(1.0 / sum_e);
        float p_tgt = std::max(1e-30f, zr[tgt] * inv_s);
        float ell = -logf(p_tgt);
        tok_losses[n] = ell;
        total_loss += (double)ell;
        float w = (cfg_.hard_token_alpha > 0.0f)
                      ? (1.0f + cfg_.hard_token_alpha * std::min(10.0f, ell))
                      : 1.0f;
        tok_weights[n] = w;
        sum_w += (double)w;
        for (int v = 0; v < V; ++v) zr[v] *= inv_s;
        zr[tgt] -= 1.0f;
    }
    for (int n = 0; n < N; ++n) {
        float scale_n = loss_scale * tok_weights[n] / (float)sum_w;
        float* dz = logits.data() + (size_t)n * V;
        for (int v = 0; v < V; ++v) dz[v] *= scale_n;
    }
    const float mean_loss = (float)(total_loss / (double)N);

    /* ==================== BACKWARD PASS (BPTT) ==================== */
    std::vector<float> dh_final((size_t)N * D, 0.0f);
    linear_bwd_bt(lm_head_, h_final.data(), logits.data(), dh_final.data(), N, false);

    std::vector<float> dx((size_t)N * D, 0.0f);
    rmsnorm_bwd_bt(x.data(), norm_f_w_->data.data(), dh_final.data(), rstd_f.data(),
                   dx.data(), norm_f_w_->grad.data(), N, D, false);

    std::vector<float> d_v_first((size_t)N * D, 0.0f);

    for (int l = L - 1; l >= 0; --l) {
        const TrainBlock& blk = blocks_[(size_t)l];
        const LayerCache& c = caches[(size_t)l];

        /* 1. FFN Backward: x_out = x_mid + ffn_down(silu(gate)*up) */
        std::vector<float> d_mid((size_t)N * F, 0.0f);
        linear_bwd_bt(blk.ffn_down, c.ffn_mid.data(), dx.data(), d_mid.data(), N, false);

        std::vector<float> d_gu((size_t)N * 2 * F);
        for (int n = 0; n < N; ++n) {
            const float* gur = c.gu.data() + (size_t)n * 2 * F;
            const float* dmr = d_mid.data() + (size_t)n * F;
            float* dgur = d_gu.data() + (size_t)n * 2 * F;
            for (int f = 0; f < F; ++f) {
                float g = gur[f], u = gur[F + f], dm = dmr[f];
                dgur[f]     = dm * u * silu_deriv_safe(g);
                dgur[F + f] = dm * siluf_safe(g);
            }
        }
        std::vector<float> dh2((size_t)N * D, 0.0f);
        linear_bwd_bt(blk.ffn_gate_up, c.h2.data(), d_gu.data(), dh2.data(), N, false);

        /* Residual add into dx (now dL/dx_mid) */
        rmsnorm_bwd_bt(c.x_mid.data(), blk.norm2_w->data.data(), dh2.data(), c.rstd2.data(),
                       dx.data(), blk.norm2_w->grad.data(), N, D, true);

        /* 2. Output projection + gating + head_norm Backward */
        std::vector<float> d_ygated((size_t)N * D, 0.0f);
        linear_bwd_bt(blk.o_proj, c.y_gated.data(), dx.data(), d_ygated.data(), N, false);

        std::vector<float> d_yn((size_t)N * D), d_gp((size_t)N * D);
        for (size_t i = 0; i < (size_t)N * D; ++i) {
            d_yn[i] = d_ygated[i] * c.gp_silu[i];
            d_gp[i] = d_ygated[i] * c.yn[i] * silu_deriv_safe(c.gp[i]);
        }
        std::vector<float> d_yrec((size_t)N * D, 0.0f);
        rmsnorm_bwd_bt(c.y_rec.data(), blk.head_norm_w->data.data(), d_yn.data(), c.rstd_h.data(),
                       d_yrec.data(), blk.head_norm_w->grad.data(), N * H, Dh, false);

        /* 3. Exact Recurrent Cell BPTT Backward (parallel over B*H) */
        std::vector<float> d_qn((size_t)N * D, 0.0f);
        std::vector<float> d_kn((size_t)N * D, 0.0f);
        std::vector<float> d_an;
        std::vector<float> d_vflat((size_t)N * D, 0.0f);
        std::vector<float> d_gamma((size_t)N * D, 0.0f);
        std::vector<float> d_be((size_t)N * H, 0.0f);
        std::vector<float> d_bw, d_eta;

        if (cfg_.cell_kind == DICERNN_CELL_GENDELTA_VFIRST) {
            d_an.assign((size_t)N * D, 0.0f);
            d_bw.assign((size_t)N * H, 0.0f);

            pool_->parallel_for(B * H, [&](int bh0, int bh1) {
                std::vector<float> dS((size_t)Dh * Dh), pred((size_t)Dh), pw((size_t)Dh), pe((size_t)Dh);
                for (int bh = bh0; bh < bh1; ++bh) {
                    int b = bh / H, h = bh % H;
                    std::fill(dS.begin(), dS.end(), 0.0f);
                    for (int t = T - 1; t >= 0; --t) {
                        const uint8_t rst = reset_mask[(size_t)b * T + t];
                        const float* Sp   = c.S_hist.data() + ((size_t)bh * T + t) * Dh * Dh;
                        size_t off = ((size_t)b * T + t) * D + (size_t)h * Dh;
                        size_t sc  = ((size_t)b * T + t) * H + h;
                        const float* qt  = c.qn.data() + off;
                        const float* kt  = c.kn.data() + off;
                        const float* at  = c.an.data() + off;
                        const float* vt  = c.v_flat.data() + off;
                        const float* gt  = c.gamma.data() + off;
                        const float* dyt = d_yrec.data() + off;
                        float be_t = c.be[sc], bw_t = c.bw[sc];

                        std::fill(pred.begin(), pred.end(), 0.0f);
                        std::fill(pw.begin(),   pw.end(),   0.0f);
                        std::fill(pe.begin(),   pe.end(),   0.0f);
                        for (int r = 0; r < Dh; ++r) {
                            const float* sp_r = Sp + (size_t)r * Dh;
                            float* ds_r = dS.data() + (size_t)r * Dh;
                            float gr = gt[r], ar = at[r], kr = kt[r], qr = qt[r];
                            for (int j = 0; j < Dh; ++j) {
                                float s_dec = sp_r[j] * gr;
                                pred[j] += ar * s_dec;
                                float dst = ds_r[j] + qr * dyt[j];
                                ds_r[j] = dst;
                                pw[j] += kr * dst;
                                pe[j] += ar * dst;
                            }
                        }

                        float* dvt = d_vflat.data() + off;
                        float s_be = 0.0f, s_bw = 0.0f;
                        for (int j = 0; j < Dh; ++j) {
                            dvt[j] = bw_t * pw[j];
                            s_be  -= pred[j] * pe[j];
                            s_bw  += vt[j] * pw[j];
                        }
                        d_be[sc] = s_be;
                        d_bw[sc] = s_bw;

                        float* dqt = d_qn.data() + off;
                        float* dkt = d_kn.data() + off;
                        float* dat = d_an.data() + off;
                        float* dgt = d_gamma.data() + off;
                        for (int r = 0; r < Dh; ++r) {
                            const float* sp_r = Sp + (size_t)r * Dh;
                            float* ds_r = dS.data() + (size_t)r * Dh;
                            float gr = gt[r], ar = at[r], kr = kt[r];
                            float sq = 0.0f, sk = 0.0f, sa = 0.0f, sg = 0.0f;
                            for (int j = 0; j < Dh; ++j) {
                                float sp = sp_r[j];
                                float s_dec = sp * gr;
                                float erase_j = -be_t * pred[j];
                                float write_j =  bw_t * vt[j];
                                float dpred_j = -be_t * pe[j];
                                float s_new = s_dec + ar * erase_j + kr * write_j;
                                float dst = ds_r[j];
                                float ds_dec = dst + ar * dpred_j;
                                sq += s_new * dyt[j];
                                sk += dst * write_j;
                                sa += dst * erase_j + s_dec * dpred_j;
                                sg += ds_dec * sp;
                                ds_r[j] = rst ? 0.0f : (gr * ds_dec);
                            }
                            dqt[r] = sq; dkt[r] = sk; dat[r] = sa; dgt[r] = sg;
                        }
                    }
                }
            });
        } else if (cfg_.cell_kind == DICERNN_CELL_KDA) {
            pool_->parallel_for(B * H, [&](int bh0, int bh1) {
                std::vector<float> dS((size_t)Dh * Dh), pred((size_t)Dh), pk((size_t)Dh);
                for (int bh = bh0; bh < bh1; ++bh) {
                    int b = bh / H, h = bh % H;
                    std::fill(dS.begin(), dS.end(), 0.0f);
                    for (int t = T - 1; t >= 0; --t) {
                        const uint8_t rst = reset_mask[(size_t)b * T + t];
                        const float* Sp   = c.S_hist.data() + ((size_t)bh * T + t) * Dh * Dh;
                        size_t off = ((size_t)b * T + t) * D + (size_t)h * Dh;
                        size_t sc  = ((size_t)b * T + t) * H + h;
                        const float* qt  = c.qn.data() + off;
                        const float* kt  = c.kn.data() + off;
                        const float* vt  = c.v_flat.data() + off;
                        const float* gt  = c.gamma.data() + off;
                        const float* dyt = d_yrec.data() + off;
                        float beta_t = c.be[sc];

                        std::fill(pred.begin(), pred.end(), 0.0f);
                        std::fill(pk.begin(),   pk.end(),   0.0f);
                        for (int r = 0; r < Dh; ++r) {
                            const float* sp_r = Sp + (size_t)r * Dh;
                            float* ds_r = dS.data() + (size_t)r * Dh;
                            float gr = gt[r], kr = kt[r], qr = qt[r];
                            for (int j = 0; j < Dh; ++j) {
                                float s_dec = sp_r[j] * gr;
                                pred[j] += kr * s_dec;
                                float dst = ds_r[j] + qr * dyt[j];
                                ds_r[j] = dst;
                                pk[j] += kr * dst;
                            }
                        }

                        float* dvt = d_vflat.data() + off;
                        float s_beta = 0.0f;
                        for (int j = 0; j < Dh; ++j) {
                            float err_j = vt[j] - pred[j];
                            dvt[j]  = beta_t * pk[j];
                            s_beta += err_j * pk[j];
                        }
                        d_be[sc] = s_beta;

                        float* dqt = d_qn.data() + off;
                        float* dkt = d_kn.data() + off;
                        float* dgt = d_gamma.data() + off;
                        for (int r = 0; r < Dh; ++r) {
                            const float* sp_r = Sp + (size_t)r * Dh;
                            float* ds_r = dS.data() + (size_t)r * Dh;
                            float gr = gt[r], kr = kt[r];
                            float sq = 0.0f, sk = 0.0f, sg = 0.0f;
                            for (int j = 0; j < Dh; ++j) {
                                float sp = sp_r[j];
                                float s_dec = sp * gr;
                                float err_j = vt[j] - pred[j];
                                float s_new = s_dec + beta_t * kr * err_j;
                                float dst = ds_r[j];
                                float dpred_j = -beta_t * pk[j];
                                float ds_dec = dst + kr * dpred_j;
                                sq += s_new * dyt[j];
                                sk += dst * (beta_t * err_j) + s_dec * dpred_j;
                                sg += ds_dec * sp;
                                ds_r[j] = rst ? 0.0f : (gr * ds_dec);
                            }
                            dqt[r] = sq; dkt[r] = sk; dgt[r] = sg;
                        }
                    }
                }
            });
        } else {
            /* TitansMomentum exact BPTT */
            d_eta.assign((size_t)N * H, 0.0f);
            pool_->parallel_for(B * H, [&](int bh0, int bh1) {
                std::vector<float> dS((size_t)Dh * Dh), dM((size_t)Dh * Dh), pred((size_t)Dh), pk((size_t)Dh);
                for (int bh = bh0; bh < bh1; ++bh) {
                    int b = bh / H, h = bh % H;
                    std::fill(dS.begin(), dS.end(), 0.0f);
                    std::fill(dM.begin(), dM.end(), 0.0f);
                    for (int t = T - 1; t >= 0; --t) {
                        const uint8_t rst = reset_mask[(size_t)b * T + t];
                        const float* Sp   = c.S_hist.data() + ((size_t)bh * T + t) * Dh * Dh;
                        const float* Mp   = c.M_hist.data() + ((size_t)bh * T + t) * Dh * Dh;
                        size_t off = ((size_t)b * T + t) * D + (size_t)h * Dh;
                        size_t sc  = ((size_t)b * T + t) * H + h;
                        const float* qt  = c.qn.data() + off;
                        const float* kt  = c.kn.data() + off;
                        const float* vt  = c.v_flat.data() + off;
                        const float* gt  = c.gamma.data() + off;
                        const float* dyt = d_yrec.data() + off;
                        float beta_t = c.be[sc], eta_t = c.eta[sc];

                        std::fill(pred.begin(), pred.end(), 0.0f);
                        std::fill(pk.begin(),   pk.end(),   0.0f);
                        for (int r = 0; r < Dh; ++r) {
                            const float* sp_r = Sp + (size_t)r * Dh;
                            float* ds_r = dS.data() + (size_t)r * Dh;
                            float* dm_r = dM.data() + (size_t)r * Dh;
                            float gr = gt[r], kr = kt[r], qr = qt[r];
                            for (int j = 0; j < Dh; ++j) {
                                float s_dec = sp_r[j] * gr;
                                pred[j] += kr * s_dec;
                                float dst = ds_r[j] + qr * dyt[j];
                                ds_r[j] = dst;
                                float dmt = dm_r[j] + dst;
                                dm_r[j] = dmt;
                                pk[j] += kr * dmt;
                            }
                        }

                        float* dvt = d_vflat.data() + off;
                        float s_beta = 0.0f, s_eta = 0.0f;
                        for (int j = 0; j < Dh; ++j) {
                            float err_j = vt[j] - pred[j];
                            dvt[j]  = beta_t * pk[j];
                            s_beta += err_j * pk[j];
                        }
                        d_be[sc] = s_beta;

                        float* dqt = d_qn.data() + off;
                        float* dkt = d_kn.data() + off;
                        float* dgt = d_gamma.data() + off;
                        for (int r = 0; r < Dh; ++r) {
                            const float* sp_r = Sp + (size_t)r * Dh;
                            const float* mp_r = Mp + (size_t)r * Dh;
                            float* ds_r = dS.data() + (size_t)r * Dh;
                            float* dm_r = dM.data() + (size_t)r * Dh;
                            float gr = gt[r], kr = kt[r];
                            float sq = 0.0f, sk = 0.0f, sg = 0.0f;
                            for (int j = 0; j < Dh; ++j) {
                                float sp = sp_r[j], mp = mp_r[j];
                                float s_dec = sp * gr;
                                float err_j = vt[j] - pred[j];
                                float m_new = eta_t * mp + beta_t * kr * err_j;
                                float s_new = s_dec + m_new;
                                float dst = ds_r[j], dmt = dm_r[j];
                                float dpred_j = -beta_t * pk[j];
                                float ds_dec = dst + kr * dpred_j;
                                sq    += s_new * dyt[j];
                                sk    += dmt * (beta_t * err_j) + s_dec * dpred_j;
                                sg    += ds_dec * sp;
                                s_eta += dmt * mp;
                                ds_r[j] = rst ? 0.0f : (gr * ds_dec);
                                dm_r[j] = rst ? 0.0f : (eta_t * dmt);
                            }
                            dqt[r] = sq; dkt[r] = sk; dgt[r] = sg;
                        }
                        d_eta[sc] = s_eta;
                    }
                }
            });
        }

        /* 4. Backprop through L2Norm, a_scale, v_first, gamma, beta, Conv4+SiLU, Q/K/A/V/G */
        std::vector<float> dh1((size_t)N * D, 0.0f);
        linear_bwd_bt(blk.g_proj, c.h1.data(), d_gp.data(), dh1.data(), N, true);

        /* gamma = sigmoid(gamma_up(silu(gamma_down(h1)))) */
        for (size_t i = 0; i < (size_t)N * D; ++i) {
            d_gamma[i] *= c.gamma[i] * (1.0f - c.gamma[i]);
        }
        std::vector<float> d_gd((size_t)N * gamma_rank_, 0.0f);
        linear_bwd_bt(blk.gamma_up, c.gd_silu.data(), d_gamma.data(), d_gd.data(), N, false);
        for (size_t i = 0; i < d_gd.size(); ++i) d_gd[i] *= silu_deriv_safe(c.gd_pre[i]);
        linear_bwd_bt(blk.gamma_down, c.h1.data(), d_gd.data(), dh1.data(), N, true);

        /* beta / eta projections */
        if (cfg_.cell_kind == DICERNN_CELL_GENDELTA_VFIRST) {
            for (size_t i = 0; i < (size_t)N * H; ++i) {
                d_be[i] *= c.be[i] * (1.0f - 0.5f * c.be[i]);
                d_bw[i] *= c.bw[i] * (1.0f - 0.5f * c.bw[i]);
            }
            linear_bwd_bt(blk.beta_e_proj, c.h1.data(), d_be.data(), dh1.data(), N, true);
            linear_bwd_bt(blk.beta_w_proj, c.h1.data(), d_bw.data(), dh1.data(), N, true);
        } else if (cfg_.cell_kind == DICERNN_CELL_KDA) {
            for (size_t i = 0; i < (size_t)N * H; ++i) {
                d_be[i] *= c.be[i] * (1.0f - 0.5f * c.be[i]);
            }
            linear_bwd_bt(blk.beta_proj, c.h1.data(), d_be.data(), dh1.data(), N, true);
        } else {
            for (size_t i = 0; i < (size_t)N * H; ++i) {
                d_be[i]  *= c.be[i]  * (1.0f - 0.5f * c.be[i]);
                d_eta[i] *= c.eta[i] * (1.0f - c.eta[i] / 0.85f);
            }
            linear_bwd_bt(blk.beta_proj, c.h1.data(), d_be.data(),  dh1.data(), N, true);
            linear_bwd_bt(blk.eta_proj,  c.h1.data(), d_eta.data(), dh1.data(), N, true);
        }

        /* L2Norm backward for q, k, and (if GenDelta) a_raw = kc + a_scale * ac */
        std::vector<float> d_qc((size_t)N * D, 0.0f);
        std::vector<float> d_kc((size_t)N * D, 0.0f);
        l2norm_heads_bwd_bt(c.qn.data(), d_qn.data(), c.inv_q.data(), d_qc.data(), N, H, Dh, false);
        l2norm_heads_bwd_bt(c.kn.data(), d_kn.data(), c.inv_k.data(), d_kc.data(), N, H, Dh, false);

        if (cfg_.cell_kind == DICERNN_CELL_GENDELTA_VFIRST) {
            std::vector<float> d_araw((size_t)N * D, 0.0f);
            l2norm_heads_bwd_bt(c.an.data(), d_an.data(), c.inv_a.data(), d_araw.data(), N, H, Dh, false);

            std::vector<float> d_ac((size_t)N * D);
            const float* asc = blk.a_scale->data.data();
            float* d_asc = blk.a_scale->grad.data();
            for (int n = 0; n < N; ++n) {
                for (int d = 0; d < D; ++d) {
                    size_t idx = (size_t)n * D + d;
                    float da = d_araw[idx];
                    d_kc[idx] += da;
                    d_ac[idx]  = da * asc[d];
                    d_asc[d]  += da * c.ac[idx];
                }
            }
            std::vector<float> d_ap((size_t)N * D);
            conv4_silu_bwd_bt(c.ap.data(), c.a_pre.data(), d_ac.data(), blk.conv_a, doc_ids.data(), cfg_.isolate_docs, d_ap.data(), B, T, D);
            linear_bwd_bt(blk.a_proj, c.h1.data(), d_ap.data(), dh1.data(), N, true);
        }

        /* v_first cross-layer value residual backward */
        std::vector<float> d_vc((size_t)N * D);
        if (cfg_.cell_kind == DICERNN_CELL_KDA) {
            d_vc = d_vflat;
        } else if (l == 0) {
            for (size_t i = 0; i < (size_t)N * D; ++i) d_vc[i] = d_vflat[i] + d_v_first[i];
        } else {
            std::vector<float> d_vres((size_t)N * D);
            for (size_t i = 0; i < (size_t)N * D; ++i) {
                float al = c.vres_alpha[i];
                float dv = d_vflat[i];
                d_vc[i]       = dv * (1.0f - al);
                d_v_first[i] += dv * al;
                d_vres[i]     = dv * (v_first[i] - c.vc[i]) * al * (1.0f - al);
            }
            linear_bwd_bt(blk.vres_gate, c.h1.data(), d_vres.data(), dh1.data(), N, true);
        }

        /* Conv4+SiLU + Q/K/V projections backward */
        std::vector<float> d_qp((size_t)N * D), d_kp((size_t)N * D), d_vp((size_t)N * D);
        conv4_silu_bwd_bt(c.qp.data(), c.q_pre.data(), d_qc.data(), blk.conv_q, doc_ids.data(), cfg_.isolate_docs, d_qp.data(), B, T, D);
        conv4_silu_bwd_bt(c.kp.data(), c.k_pre.data(), d_kc.data(), blk.conv_k, doc_ids.data(), cfg_.isolate_docs, d_kp.data(), B, T, D);
        conv4_silu_bwd_bt(c.vp.data(), c.v_pre.data(), d_vc.data(), blk.conv_v, doc_ids.data(), cfg_.isolate_docs, d_vp.data(), B, T, D);

        linear_bwd_bt(blk.q_proj, c.h1.data(), d_qp.data(), dh1.data(), N, true);
        linear_bwd_bt(blk.k_proj, c.h1.data(), d_kp.data(), dh1.data(), N, true);
        linear_bwd_bt(blk.v_proj, c.h1.data(), d_vp.data(), dh1.data(), N, true);

        /* norm1 backward + residual into dx (now dL/dx_in) */
        rmsnorm_bwd_bt(c.x_in.data(), blk.norm1_w->data.data(), dh1.data(), c.rstd1.data(),
                       dx.data(), blk.norm1_w->grad.data(), N, D, true);
    }

    /* Embedding scatter-add backward */
    float* demb = tok_emb_->grad.data();
    for (int n = 0; n < N; ++n) {
        int32_t tid = std::max(0, std::min(V - 1, x_ids[n]));
        float* er = demb + (size_t)tid * D;
        const float* dxr = dx.data() + (size_t)n * D;
        for (int d = 0; d < D; ++d) er[d] += dxr[d];
    }

    return mean_loss;
}

/* ============================================================================
 * Gradient Clipping, WSD/Cosine LR Schedule, AdamW & Hybrid Muon NS5 (CPU)
 * ============================================================================ */

float TrainablePureRNN::clip_grad_norm(float max_norm) {
    double sum_sq = 0.0;
    for (const auto& up : params_) {
        for (float g : up->grad) sum_sq += (double)g * (double)g;
    }
    float gnorm = (float)sqrt(sum_sq);
    if (max_norm > 0.0f && gnorm > max_norm && std::isfinite(gnorm)) {
        float scale = max_norm / (gnorm + 1e-6f);
        for (auto& up : params_) {
            for (float& g : up->grad) g *= scale;
        }
    }
    return gnorm;
}

float TrainablePureRNN::compute_lr(int step) const {
    const float peak = cfg_.lr;
    const float min_lr = cfg_.lr * cfg_.min_lr_ratio;
    if (cfg_.warmup_steps > 0 && step < cfg_.warmup_steps) {
        return peak * (float)(step + 1) / (float)cfg_.warmup_steps;
    }
    const int total = std::max(1, cfg_.steps);
    if (cfg_.schedule == "cosine") {
        float prog = (float)(step - cfg_.warmup_steps) / (float)std::max(1, total - cfg_.warmup_steps);
        prog = std::max(0.0f, std::min(1.0f, prog));
        return min_lr + 0.5f * (peak - min_lr) * (1.0f + cosf(3.14159265358979323846f * prog));
    }
    /* WSD (Warmup-Stable-Decay with 1 - sqrt(t) cooldown!) */
    int decay_steps = std::max(1, (int)lroundf((float)total * cfg_.wsd_decay_frac));
    int decay_start = std::max(cfg_.warmup_steps, total - decay_steps);
    if (step < decay_start) return peak;
    float prog = (float)(step - decay_start) / (float)std::max(1, total - decay_start);
    prog = std::max(0.0f, std::min(1.0f, prog));
    float factor = 1.0f - sqrtf(prog);
    return min_lr + (peak - min_lr) * factor;
}

void TrainablePureRNN::optimizer_step_cpu(float lr) {
    opt_step_ += 1;
    const bool use_muon = (cfg_.optimizer == "muon");
    const float b1 = cfg_.beta1, b2 = cfg_.beta2, eps = cfg_.eps, wd = cfg_.weight_decay;
    const float bc1 = 1.0f - powf(b1, (float)opt_step_);
    const float bc2 = 1.0f - powf(b2, (float)opt_step_);

    constexpr float NS_A =  3.4445f;
    constexpr float NS_B = -4.7750f;
    constexpr float NS_C =  2.0315f;

    for (auto& up : params_) {
        TrainParam& p = *up;
        if (use_muon && p.is_2d_hidden && p.ndim == 2) {
            const int rows = p.shape[0];
            const int cols = p.shape[1];
            const size_t n = p.numel;
            const float mu = cfg_.muon_momentum;
            const float lr_m = lr * cfg_.muon_lr_mult;

            /* Nesterov momentum update: m = mu*m + g; U = g + mu*m */
            std::vector<float> U(n);
            double norm_sq = 0.0;
            for (size_t i = 0; i < n; ++i) {
                float gi = p.grad[i];
                float mi = mu * p.m[i] + gi;
                p.m[i] = mi;
                float ui = gi + mu * mi;
                U[i] = ui;
                norm_sq += (double)ui * (double)ui;
            }
            float inv_nrm = 1.0f / ((float)sqrt(norm_sq) + 1e-7f);

            /* Orient X as [R, C] with R <= C so Gram matrix A = X @ X^T is R x R */
            bool transposed = (rows > cols);
            int R = transposed ? cols : rows;
            int C = transposed ? rows : cols;
            std::vector<float> X(n);
            if (transposed) {
                for (int r = 0; r < rows; ++r)
                    for (int c = 0; c < cols; ++c)
                        X[(size_t)c * rows + r] = U[(size_t)r * cols + c] * inv_nrm;
            } else {
                for (size_t i = 0; i < n; ++i) X[i] = U[i] * inv_nrm;
            }

            std::vector<float> A((size_t)R * R), A2((size_t)R * R), Bmat((size_t)R * R), Xnew(n);
            for (int it = 0; it < cfg_.muon_ns_steps; ++it) {
                gemm_mt(X.data(), X.data(), A.data(), R, R, C, 0, 1, 0);
                gemm_mt(A.data(), A.data(), A2.data(), R, R, R, 0, 0, 0);
                for (size_t i = 0; i < (size_t)R * R; ++i) Bmat[i] = NS_B * A[i] + NS_C * A2[i];
                gemm_mt(Bmat.data(), X.data(), Xnew.data(), R, C, R, 0, 0, 0);
                for (size_t i = 0; i < n; ++i) X[i] = NS_A * X[i] + Xnew[i];
            }

            /* Moonlight RMS-matched scaling: 0.2 * sqrt(max(rows, cols)) */
            float rms_scale = 0.2f * sqrtf((float)std::max(rows, cols));
            float wd_factor = p.no_decay ? 1.0f : (1.0f - lr_m * wd);
            if (transposed) {
                for (int r = 0; r < rows; ++r) {
                    for (int c = 0; c < cols; ++c) {
                        size_t idx = (size_t)r * cols + c;
                        p.data[idx] = p.data[idx] * wd_factor - lr_m * rms_scale * X[(size_t)c * rows + r];
                    }
                }
            } else {
                for (size_t i = 0; i < n; ++i) {
                    p.data[i] = p.data[i] * wd_factor - lr_m * rms_scale * X[i];
                }
            }
        } else {
            /* Decoupled AdamW */
            const float wd_factor = p.no_decay ? 1.0f : (1.0f - lr * wd);
            const size_t n = p.numel;
            for (size_t i = 0; i < n; ++i) {
                float gi = p.grad[i];
                float mi = b1 * p.m[i] + (1.0f - b1) * gi;
                float vi = b2 * p.v[i] + (1.0f - b2) * gi * gi;
                p.m[i] = mi;
                p.v[i] = vi;
                float mh = mi / bc1;
                float vh = vi / bc2;
                p.data[i] = p.data[i] * wd_factor - lr * mh / (sqrtf(vh) + eps);
            }
        }
    }
}

/* ============================================================================
 * CPU-only fallback stubs when compiled without CUDA/HIP
 * ============================================================================ */
#if !defined(DICERNN_HAS_CUDA) && !defined(DICERNN_HAS_HIP)
bool gpu_training_available() { return false; }
std::string gpu_device_summary() { return "None (CPU-only build; enable -DDICERNN_ENABLE_CUDA=ON or HIP)"; }

struct GpuTrainer::Impl {};
GpuTrainer::GpuTrainer(TrainablePureRNN&) : impl_(std::make_unique<Impl>()) {
    fprintf(stderr, "[dicernn-train] Error: GPU backend not compiled into this binary.\n");
}
GpuTrainer::~GpuTrainer() = default;
void GpuTrainer::zero_grad() {}
float GpuTrainer::forward_backward(const int32_t*, const int32_t*, int, int, float) { return 0.0f; }
float GpuTrainer::optimizer_step(float) { return 0.0f; }
float GpuTrainer::train_step(const int32_t*, const int32_t*, int, int, int, float, float*) { return 0.0f; }
void GpuTrainer::sync_weights_to_host(TrainablePureRNN&) const {}
void GpuTrainer::sync_grads_to_host(TrainablePureRNN&) const {}
double GpuTrainer::allocated_vram_mb() const { return 0.0; }
double GpuTrainer::peak_vram_mb() const { return 0.0; }
#endif

} // namespace dicernn
