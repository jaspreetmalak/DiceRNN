#include "dicernn/model.hpp"
#include "dicernn/ops.h"
#include "threadpool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace dicernn {

namespace {

inline float sigmoidf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x >  80.0f) return 1.0f;
    return 1.0f / (1.0f + expf(-x));
}

inline float siluf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x >  80.0f) return x;
    return x / (1.0f + expf(-x));
}

/* ============================================================================
 * Model-Level Live Self-WSP Math Helpers (O(rank * D), 0 backprop, FWSP-safe)
 * ============================================================================ */
inline float wsp_dot(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += (double)a[i] * (double)b[i];
    return (float)s;
}

inline float wsp_norm(const float* a, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += (double)a[i] * (double)a[i];
    return (float)sqrt(s);
}

/* 2-pass Modified Gram-Schmidt projection orthogonal to orthonormal basis[k, D] */
void wsp_project_orth(float* v, int D, const float* basis, int k) {
    if (!basis || k <= 0) return;
    for (int pass = 0; pass < 2; ++pass) {
        for (int j = 0; j < k; ++j) {
            const float* u = basis + (size_t)j * (size_t)D;
            float c = wsp_dot(u, v, D);
            if (fabsf(c) > 1e-12f) {
                for (int i = 0; i < D; ++i) v[i] -= c * u[i];
            }
        }
    }
}

/* Additive low-rank patch: y += sum_{m=0}^{rank-1} (V[m] . x) * U[m] */
void wsp_add_lowrank(const float* x, float* y, const std::vector<float>& U, const std::vector<float>& V, int rank, int D) {
    if (rank <= 0 || (int)U.size() < rank * D || (int)V.size() < rank * D) return;
    for (int m = 0; m < rank; ++m) {
        const float* vm = V.data() + (size_t)m * (size_t)D;
        const float* um = U.data() + (size_t)m * (size_t)D;
        float coeff = wsp_dot(vm, x, D);
        if (fabsf(coeff) > 1e-12f) {
            for (int i = 0; i < D; ++i) y[i] += coeff * um[i];
        }
    }
}

/* Plateau-free retention-orthogonal rank-r online update:
 *   - Keeps ||V[m]||_2 == 1 and V[m] _|_ ret_basis identically!
 *   - Coherently merges when |cos(V[m], x_perp)| > 0.45, else recycles weakest slot
 *   - Trust-region clamps ||U[m]||_2 <= max_patch_norm (zero divergence!) */
bool wsp_update_lowrank_slot(
    std::vector<float>& U,
    std::vector<float>& V,
    int rank,
    int D,
    const float* x_in,
    const float* r_hat,
    const float* ret_basis,
    int ret_rank,
    float step_mag,
    float decay,
    float max_patch_norm,
    float& max_norm_out
) {
    if (rank <= 0 || (int)U.size() < rank * D || (int)V.size() < rank * D) return false;
    float x_n = wsp_norm(x_in, D);
    if (x_n < 1e-6f) return false;

    std::vector<float> x_perp(x_in, x_in + D);
    wsp_project_orth(x_perp.data(), D, ret_basis, ret_rank);
    float xp_n = wsp_norm(x_perp.data(), D);
    /* Nullspace safety guard: skip if input lies almost entirely in retention subspace */
    if (xp_n < 0.15f * x_n || xp_n < 1e-6f) return false;
    float inv_xp = 1.0f / xp_n;
    for (int i = 0; i < D; ++i) x_perp[i] *= inv_xp;

    /* Gentle decay on all slots prevents rank saturation / plateauing */
    int best_m = -1;
    float best_abs_cos = 0.0f;
    float best_cos = 0.0f;
    int min_m = 0;
    float min_unorm = 1e30f;

    for (int m = 0; m < rank; ++m) {
        float* um = U.data() + (size_t)m * (size_t)D;
        const float* vm = V.data() + (size_t)m * (size_t)D;
        for (int i = 0; i < D; ++i) um[i] *= decay;
        float un = wsp_norm(um, D);
        if (un < min_unorm) {
            min_unorm = un;
            min_m = m;
        }
        if (un > 1e-8f) {
            float c = wsp_dot(vm, x_perp.data(), D);
            if (fabsf(c) > best_abs_cos) {
                best_abs_cos = fabsf(c);
                best_cos = c;
                best_m = m;
            }
        }
    }

    int target_m = (best_m >= 0 && best_abs_cos > 0.45f) ? best_m : min_m;
    float* um = U.data() + (size_t)target_m * (size_t)D;
    float* vm = V.data() + (size_t)target_m * (size_t)D;

    if (best_m >= 0 && best_abs_cos > 0.45f) {
        float sgn = (best_cos >= 0.0f) ? 1.0f : -1.0f;
        for (int i = 0; i < D; ++i) vm[i] = 0.85f * vm[i] + 0.15f * sgn * x_perp[i];
        wsp_project_orth(vm, D, ret_basis, ret_rank);
        float vn = wsp_norm(vm, D);
        if (vn < 1e-6f) {
            memcpy(vm, x_perp.data(), (size_t)D * sizeof(float));
        } else {
            float inv_v = 1.0f / vn;
            for (int i = 0; i < D; ++i) vm[i] *= inv_v;
        }
        for (int i = 0; i < D; ++i) um[i] += sgn * step_mag * r_hat[i];
    } else {
        memcpy(vm, x_perp.data(), (size_t)D * sizeof(float));
        for (int i = 0; i < D; ++i) um[i] = step_mag * r_hat[i];
    }

    float un = wsp_norm(um, D);
    if (un > max_patch_norm && un > 1e-8f) {
        float sc = max_patch_norm / un;
        for (int i = 0; i < D; ++i) um[i] *= sc;
        un = max_patch_norm;
    }
    if (un > max_norm_out) max_norm_out = un;
    return true;
}

/* Deflated power iteration extracting top-K orthonormal right singular vectors of X[N, D] */
void wsp_extract_basis(
    const std::vector<float>& samples,
    int N,
    int D,
    int max_k,
    std::vector<float>& out_basis,
    int& out_rank
) {
    out_basis.clear();
    out_rank = 0;
    if (N <= 0 || D <= 0 || max_k <= 0) return;
    int K = std::min(max_k, std::min(N, D));
    out_basis.reserve((size_t)(K * D));

    std::vector<float> v((size_t)D), v_new((size_t)D), proj((size_t)N);
    for (int k = 0; k < K; ++k) {
        for (int i = 0; i < D; ++i) {
            v[i] = sinf((float)(k + 1) * 13.37f + (float)(i + 1) * 0.73f);
        }
        if (k < N) {
            const float* row = samples.data() + (size_t)k * (size_t)D;
            for (int i = 0; i < D; ++i) v[i] += row[i];
        }
        wsp_project_orth(v.data(), D, out_basis.data(), out_rank);
        float vn = wsp_norm(v.data(), D);
        if (vn < 1e-9f) break;
        for (int i = 0; i < D; ++i) v[i] /= vn;

        bool valid = false;
        for (int it = 0; it < 16; ++it) {
            for (int n = 0; n < N; ++n) {
                proj[n] = wsp_dot(samples.data() + (size_t)n * (size_t)D, v.data(), D);
            }
            std::fill(v_new.begin(), v_new.end(), 0.0f);
            for (int n = 0; n < N; ++n) {
                float p = proj[n];
                if (fabsf(p) < 1e-12f) continue;
                const float* row = samples.data() + (size_t)n * (size_t)D;
                for (int i = 0; i < D; ++i) v_new[i] += p * row[i];
            }
            wsp_project_orth(v_new.data(), D, out_basis.data(), out_rank);
            float nn = wsp_norm(v_new.data(), D);
            if (nn < 1e-9f) { valid = false; break; }
            float inv_n = 1.0f / nn;
            for (int i = 0; i < D; ++i) v[i] = v_new[i] * inv_n;
            valid = true;
        }
        if (!valid) break;
        wsp_project_orth(v.data(), D, out_basis.data(), out_rank);
        float fn = wsp_norm(v.data(), D);
        if (fn < 0.5f) break;
        for (int i = 0; i < D; ++i) v[i] /= fn;
        out_basis.insert(out_basis.end(), v.begin(), v.end());
        out_rank += 1;
    }
}

} // namespace

PureRnnModel::PureRnnModel() = default;
PureRnnModel::~PureRnnModel() { unload(); }

void PureRnnModel::unload() {
    blocks_.clear();
    tensor_dir_.clear();
    wsp_ret_out_ = nullptr;
    wsp_ret_out_rank_ = 0;
#ifdef _WIN32
    if (mmap_base_) { UnmapViewOfFile(mmap_base_); mmap_base_ = nullptr; }
    if (win_map_)   { CloseHandle((HANDLE)win_map_); win_map_ = nullptr; }
    if (win_file_)  { CloseHandle((HANDLE)win_file_); win_file_ = nullptr; }
#else
    if (mmap_base_) { munmap((void*)mmap_base_, file_size_); mmap_base_ = nullptr; }
    if (fd_ >= 0)   { close(fd_); fd_ = -1; }
#endif
    file_size_ = 0;
}

int PureRnnModel::num_threads() const {
    return pool_ ? pool_->num_threads() : 1;
}

bool PureRnnModel::load(const std::string& path, int n_threads) {
    unload();
    auto t0 = std::chrono::steady_clock::now();

    /* Extract filename */
    size_t sl = path.find_last_of("/\\");
    model_name_ = (sl == std::string::npos) ? path : path.substr(sl + 1);

#ifdef _WIN32
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "[dicernn] Failed to open %s\n", path.c_str());
        return false;
    }
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(fh, &fsz) || fsz.QuadPart < (LONGLONG)sizeof(DiceRnnHeader)) {
        CloseHandle(fh);
        return false;
    }
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) { CloseHandle(fh); return false; }
    const uint8_t* base = (const uint8_t*)MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!base) { CloseHandle(mh); CloseHandle(fh); return false; }
    win_file_  = (void*)fh;
    win_map_   = (void*)mh;
    mmap_base_ = base;
    file_size_ = (size_t)fsz.QuadPart;
#else
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(DiceRnnHeader)) { close(fd); return false; }
    void* base = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { close(fd); return false; }
    fd_ = fd;
    mmap_base_ = (const uint8_t*)base;
    file_size_ = (size_t)st.st_size;
#endif

    memcpy(&hdr_, mmap_base_, sizeof(hdr_));
    if (memcmp(hdr_.magic, DICERNN_MAGIC, 8) != 0 || hdr_.version != DICERNN_FORMAT_VER) {
        fprintf(stderr, "[dicernn] Invalid .dicernn header magic/version in %s\n", path.c_str());
        unload();
        return false;
    }

    /* Load embedded BPE tokenizer */
    if (hdr_.tok_bytes > 0) {
        if (hdr_.tok_offset + hdr_.tok_bytes > file_size_ ||
            !tok_.load_from_blob(mmap_base_ + hdr_.tok_offset, (size_t)hdr_.tok_bytes)) {
            fprintf(stderr, "[dicernn] Failed to load embedded tokenizer\n");
            unload();
            return false;
        }
    }

    /* Index tensor directory */
    if (hdr_.dir_offset + (uint64_t)hdr_.n_tensors * sizeof(DiceRnnTensorEntry) > file_size_) {
        unload();
        return false;
    }
    const auto* entries = (const DiceRnnTensorEntry*)(mmap_base_ + hdr_.dir_offset);
    tensor_dir_.reserve(hdr_.n_tensors * 2);
    for (uint32_t i = 0; i < hdr_.n_tensors; ++i) {
        std::string nm(entries[i].name, strnlen(entries[i].name, sizeof(entries[i].name)));
        tensor_dir_[nm] = &entries[i];
    }

    auto find_entry = [&](const std::string& name) -> const DiceRnnTensorEntry* {
        auto it = tensor_dir_.find(name);
        return (it == tensor_dir_.end()) ? nullptr : it->second;
    };
    auto get_f32 = [&](const std::string& name, bool required = true) -> const float* {
        const auto* e = find_entry(name);
        if (!e) {
            if (required) fprintf(stderr, "[dicernn] Missing required F32 tensor: %s\n", name.c_str());
            return nullptr;
        }
        return (const float*)(mmap_base_ + e->data_offset);
    };
    auto get_linear = [&](const std::string& prefix, bool required = true) -> LinearView {
        LinearView lv{};
        if (const auto* b = find_entry(prefix + ".bias")) {
            lv.bias = (const float*)(mmap_base_ + b->data_offset);
        }
        if (const auto* qw = find_entry(prefix + ".qweight")) {
            lv.dtype   = DICERNN_DTYPE_I8;
            lv.out_dim = (int)qw->shape[0];
            lv.in_dim  = (int)qw->shape[1];
            lv.w_i8    = (const int8_t*)(mmap_base_ + qw->data_offset);
            const auto* sc = find_entry(prefix + ".qscale");
            const auto* rs = find_entry(prefix + ".qrowsum");
            if (sc) lv.qscale  = (const float*)(mmap_base_ + sc->data_offset);
            if (rs) lv.qrowsum = (const int32_t*)(mmap_base_ + rs->data_offset);
            return lv;
        }
        if (const auto* w = find_entry(prefix + ".weight")) {
            lv.dtype   = w->dtype;
            lv.out_dim = (int)w->shape[0];
            lv.in_dim  = (int)w->shape[1];
            if (w->dtype == DICERNN_DTYPE_F16) {
                lv.w_f16 = (const uint16_t*)(mmap_base_ + w->data_offset);
            } else {
                lv.w_f32 = (const float*)(mmap_base_ + w->data_offset);
            }
            return lv;
        }
        if (required) fprintf(stderr, "[dicernn] Missing required Linear: %s\n", prefix.c_str());
        return lv;
    };
    auto get_conv = [&](const std::string& prefix) -> Conv1dView {
        Conv1dView cv{};
        const auto* w = find_entry(prefix + ".weight");
        const auto* b = find_entry(prefix + ".bias");
        if (w) {
            cv.dim = (int)w->shape[0];
            cv.k   = (int)w->shape[1];
            cv.weight = (const float*)(mmap_base_ + w->data_offset);
        }
        if (b) cv.bias = (const float*)(mmap_base_ + b->data_offset);
        return cv;
    };
    auto get_swiglu = [&](const std::string& prefix) -> SwiGLUView {
        SwiGLUView sw{};
        sw.w_gate_up = get_linear(prefix + ".w_gate_up");
        sw.w_down    = get_linear(prefix + ".w_down");
        return sw;
    };

    /* Embeddings & output head */
    const auto* emb_e = find_entry("tok_emb.weight");
    if (!emb_e) { unload(); return false; }
    tok_emb_dtype_ = emb_e->dtype;
    if (tok_emb_dtype_ == DICERNN_DTYPE_F16) tok_emb_f16_ = (const uint16_t*)(mmap_base_ + emb_e->data_offset);
    else                                     tok_emb_f32_ = (const float*)(mmap_base_ + emb_e->data_offset);

    norm_f_w_ = get_f32("norm_f.weight");
    if (hdr_.flags & DICERNN_FLAG_TIE_WEIGHTS) {
        lm_head_.dtype   = tok_emb_dtype_;
        lm_head_.out_dim = (int)hdr_.vocab_size;
        lm_head_.in_dim  = (int)hdr_.d_model;
        lm_head_.w_f16   = tok_emb_f16_;
        lm_head_.w_f32   = tok_emb_f32_;
    } else {
        lm_head_ = get_linear("lm_head");
    }

    /* Optional baked retention nullspace basis for Model-Level Live WSP */
    if (const auto* e = find_entry("wsp.ret_out")) {
        if (e->dtype == DICERNN_DTYPE_F32 && e->ndim == 2 && e->shape[1] == hdr_.d_model) {
            wsp_ret_out_ = (const float*)(mmap_base_ + e->data_offset);
            wsp_ret_out_rank_ = (int)e->shape[0];
        }
    }

    /* Looped depth metadata */
    is_looped_ = (hdr_.loop_iters > 1);
    p_end_   = is_looped_ ? (int)hdr_.loop_prelude_layers : 0;
    c_start_ = is_looped_ ? (int)(hdr_.n_layers - hdr_.loop_coda_layers) : (int)hdr_.n_layers;
    if (is_looped_) {
        const auto* se = find_entry("loop_step_emb.weight");
        if (se) { loop_step_emb_ = (const float*)(mmap_base_ + se->data_offset); loop_step_rows_ = (int)se->shape[0]; }
        loop_state_norm_w_ = get_f32("loop_state_norm.weight", false);
        loop_pre_norm_w_   = get_f32("loop_pre_norm.weight", false);
        if (hdr_.loop_inject_mode == DICERNN_LOOP_GATED || hdr_.loop_inject_mode == DICERNN_LOOP_RESIDUAL)
            loop_inject_gate_ = get_linear("loop_inject_gate", false);
        if (hdr_.loop_inject_mode == DICERNN_LOOP_ADAPTER) loop_adapter_     = get_linear("loop_adapter", false);
    }

    /* Load all blocks */
    blocks_.resize(hdr_.n_layers);
    for (uint32_t i = 0; i < hdr_.n_layers; ++i) {
        BlockWeights& blk = blocks_[i];
        blk.layer_idx = (int)i;
        std::string bp = "blocks." + std::to_string(i);
        blk.norm1_w = get_f32(bp + ".norm1.weight");
        blk.norm2_w = get_f32(bp + ".norm2.weight");

        std::string cp = bp + ".cell";
        blk.q_proj = get_linear(cp + ".q_proj");
        blk.k_proj = get_linear(cp + ".k_proj");
        blk.v_proj = get_linear(cp + ".v_proj");
        blk.g_proj = get_linear(cp + ".g_proj");
        blk.o_proj = get_linear(cp + ".o_proj");
        blk.conv_q = get_conv(cp + ".conv_q");
        blk.conv_k = get_conv(cp + ".conv_k");
        blk.conv_v = get_conv(cp + ".conv_v");
        blk.head_norm_w = get_f32(cp + ".head_norm.weight");

        if (i > 0 && hdr_.cell_kind != DICERNN_CELL_KDA) {
            blk.vres_gate = get_linear(cp + ".vres_gate");
        }

        if (hdr_.cell_kind == DICERNN_CELL_KDA) {
            blk.gamma_down = get_linear(cp + ".gamma_down");
            blk.gamma_up   = get_linear(cp + ".gamma_up");
            blk.beta_proj  = get_linear(cp + ".beta_proj");
        } else if (hdr_.cell_kind == DICERNN_CELL_GENDELTA_VFIRST) {
            blk.a_proj      = get_linear(cp + ".a_proj");
            blk.conv_a      = get_conv(cp + ".conv_a");
            blk.a_scale     = get_f32(cp + ".a_scale");
            blk.r_k         = get_f32(cp + ".r_k", false);
            blk.gamma_down  = get_linear(cp + ".gamma_down");
            blk.gamma_up    = get_linear(cp + ".gamma_up");
            blk.beta_e_proj = get_linear(cp + ".beta_e_proj");
            blk.beta_w_proj = get_linear(cp + ".beta_w_proj");
        } else if (hdr_.cell_kind == DICERNN_CELL_TITANS_MOMENTUM) {
            blk.gamma_down = get_linear(cp + ".gamma_down");
            blk.gamma_up   = get_linear(cp + ".gamma_up");
            blk.beta_proj  = get_linear(cp + ".beta_proj");
            blk.eta_proj   = get_linear(cp + ".eta_proj");
        } else if (hdr_.cell_kind == DICERNN_CELL_TTT_MLP) {
            blk.W1_init = get_f32(cp + ".W1_init");
            blk.W2_init = get_f32(cp + ".W2_init");
            blk.lr_proj = get_linear(cp + ".lr_proj");
            blk.wd_proj = get_linear(cp + ".wd_proj");
            blk.mom_proj = get_linear(cp + ".mom_proj");
            blk.fast_gamma_down = get_linear(cp + ".fast_gamma_down");
            blk.fast_gamma_up   = get_linear(cp + ".fast_gamma_up");
            blk.fast_beta_proj  = get_linear(cp + ".fast_beta_proj");
            blk.mem_mix         = get_f32(cp + ".mem_mix");
        } else if (hdr_.cell_kind == DICERNN_CELL_TITANS_TTT_MLP) {
            blk.W1_init = get_f32(cp + ".W1_init");
            blk.W2_init = get_f32(cp + ".W2_init");
            blk.lr_proj = get_linear(cp + ".lr_proj");
            blk.wd_proj = get_linear(cp + ".wd_proj");
            blk.mom_proj = get_linear(cp + ".mom_proj");
            blk.fast_gamma_down = get_linear(cp + ".fast_gamma_down");
            blk.fast_gamma_up   = get_linear(cp + ".fast_gamma_up");
            blk.fast_beta_proj  = get_linear(cp + ".fast_beta_proj");
            blk.fast_eta_proj   = get_linear(cp + ".fast_eta_proj");
            blk.mem_mix_proj    = get_linear(cp + ".mem_mix_proj");
        }

        /* FFN (dense SwiGLU or SparseMoE) */
        if (hdr_.moe_num_experts >= 2) {
            blk.ffn_moe.enabled     = true;
            blk.ffn_moe.n_experts   = (int)hdr_.moe_num_experts;
            blk.ffn_moe.top_k       = (int)hdr_.moe_top_k;
            blk.ffn_moe.router      = get_linear(bp + ".ffn.router");
            blk.ffn_moe.router_bias = get_f32(bp + ".ffn.router_bias", false);
            if (find_entry(bp + ".ffn.shared_expert.w_gate_up.weight") || find_entry(bp + ".ffn.shared_expert.w_gate_up.qweight")) {
                blk.ffn_moe.shared_expert = get_swiglu(bp + ".ffn.shared_expert");
                blk.ffn_moe.d_ff_shared   = blk.ffn_moe.shared_expert.w_down.in_dim;
            }
            blk.ffn_moe.experts.resize(hdr_.moe_num_experts);
            for (uint32_t e = 0; e < hdr_.moe_num_experts; ++e) {
                blk.ffn_moe.experts[e] = get_swiglu(bp + ".ffn.experts." + std::to_string(e));
            }
            blk.ffn_moe.d_ff_routed = blk.ffn_moe.experts[0].w_down.in_dim;
        } else {
            blk.ffn_dense = get_swiglu(bp + ".ffn");
        }

        /* Optional Layer-k CalcExpert */
        if ((int)i == hdr_.calc_expert_layer) {
            std::string ep = bp + ".calc_expert";
            const auto* wh_e = find_entry(ep + ".router.w_h.weight");
            const auto* ip_e = find_entry(ep + ".router.inst_proj.weight");
            if (wh_e && ip_e) {
                CalcExpertWeights cw{};
                cw.d_model    = (int)hdr_.d_model;
                cw.router_dim = (int)wh_e->shape[0];
                cw.inst_total = (int)ip_e->shape[0];
                cw.r_wh_w     = get_f32(ep + ".router.w_h.weight");
                cw.r_wh_b     = get_f32(ep + ".router.w_h.bias");
                cw.r_wc_w     = get_f32(ep + ".router.w_c.weight");
                cw.r_norm_w   = get_f32(ep + ".router.norm.weight");
                cw.r_norm_b   = get_f32(ep + ".router.norm.bias");
                cw.r_inst_w   = get_f32(ep + ".router.inst_proj.weight");
                cw.r_inst_b   = get_f32(ep + ".router.inst_proj.bias");
                cw.ctx_out_w  = get_f32(ep + ".ctx_out_proj.weight");
                cw.read_out_w = get_f32(ep + ".read_out_proj.weight");
                blk.calc_expert = std::make_unique<CalcExpert>((int)hdr_.d_model, (int)hdr_.calc_digits, cw);
            }
        }

        /* Optional Layer-k VMExpert */
        if ((int)i == hdr_.vm_expert_layer) {
            std::string ep = bp + ".vm_expert";
            const auto* wh_e = find_entry(ep + ".router.w_h.weight");
            if (wh_e) {
                VMExpertWeights vw{};
                vw.d_model    = (int)hdr_.d_model;
                vw.router_dim = (int)wh_e->shape[0];
                vw.r_wh_w     = get_f32(ep + ".router.w_h.weight");
                vw.r_wh_b     = get_f32(ep + ".router.w_h.bias");
                vw.r_wc_w     = get_f32(ep + ".router.w_c.weight");
                vw.r_norm_w   = get_f32(ep + ".router.norm.weight");
                vw.r_norm_b   = get_f32(ep + ".router.norm.bias");
                vw.r_inst_w   = get_f32(ep + ".router.inst_proj.weight");
                vw.r_inst_b   = get_f32(ep + ".router.inst_proj.bias");
                vw.ctx_out_w  = get_f32(ep + ".ctx_out_proj.weight");
                vw.read_out_w = get_f32(ep + ".read_out_proj.weight");
                blk.vm_expert = std::make_unique<VMExpert>((int)hdr_.d_model, (int)hdr_.calc_digits, (int)hdr_.vm_max_cycles, vw);
            }
        }

        /* Optional baked per-block retention nullspace bases [k, D] for Model-Level Live WSP */
        if (const auto* e = find_entry(bp + ".wsp.ret_o")) {
            if (e->dtype == DICERNN_DTYPE_F32 && e->ndim == 2 && e->shape[1] == hdr_.d_model) {
                blk.wsp_ret_o = (const float*)(mmap_base_ + e->data_offset);
                blk.wsp_ret_o_rank = (int)e->shape[0];
            }
        }
        if (const auto* e = find_entry(bp + ".wsp.ret_h2")) {
            if (e->dtype == DICERNN_DTYPE_F32 && e->ndim == 2 && e->shape[1] == hdr_.d_model) {
                blk.wsp_ret_h2 = (const float*)(mmap_base_ + e->data_offset);
                blk.wsp_ret_h2_rank = (int)e->shape[0];
            }
        }
    }

    pool_ = std::make_unique<ThreadPool>(n_threads);
    load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

int PureRnnModel::effective_layers(int num_loops) const {
    if (!is_looped_) return (int)hdr_.n_layers;
    int R = (num_loops > 0) ? num_loops : (int)hdr_.loop_iters;
    int n_core = c_start_ - p_end_;
    return p_end_ + R * n_core + ((int)hdr_.n_layers - c_start_);
}

double PureRnnModel::state_memory_kb(int num_loops) const {
    int dh = (int)(hdr_.d_model / hdr_.n_heads);
    int conv_f = 3 * (int)hdr_.d_model * ((int)hdr_.conv_kernel - 1);
    int mat_f  = (int)hdr_.n_heads * dh * dh;
    int per = mat_f + conv_f;
    if (hdr_.cell_kind == DICERNN_CELL_GENDELTA_VFIRST) {
        per = mat_f + 4 * (int)hdr_.d_model * ((int)hdr_.conv_kernel - 1);
    } else if (hdr_.cell_kind == DICERNN_CELL_TITANS_MOMENTUM) {
        per = 2 * mat_f + conv_f;
    } else if (hdr_.cell_kind == DICERNN_CELL_TTT_MLP) {
        int dm = dh * (int)hdr_.ttt_mlp_mult;
        per = mat_f + 4 * (int)hdr_.n_heads * dh * dm + conv_f;
    } else if (hdr_.cell_kind == DICERNN_CELL_TITANS_TTT_MLP) {
        int dm = dh * (int)hdr_.ttt_mlp_mult;
        per = 2 * mat_f + 4 * (int)hdr_.n_heads * dh * dm + conv_f;
    }
    int eff_l = effective_layers(num_loops);
    return std::round((double)(eff_l * per * 4) / 1024.0 * 100.0) / 100.0;
}

ModelState PureRnnModel::init_state(int num_loops) const {
    ModelState st{};
    int n_slots = effective_layers(num_loops);
    st.layers.resize((size_t)n_slots);
    const int D  = (int)hdr_.d_model;
    const int H  = (int)hdr_.n_heads;
    const int Dh = D / H;
    const int Dm = Dh * (int)hdr_.ttt_mlp_mult;
    const int km1 = (int)hdr_.conv_kernel - 1;

    auto init_slot = [&](int slot, int blk_idx) {
        LayerState& ls = st.layers[slot];
        ls.cq.assign((size_t)(D * km1), 0.0f);
        ls.ck.assign((size_t)(D * km1), 0.0f);
        ls.cv.assign((size_t)(D * km1), 0.0f);
        if (hdr_.cell_kind == DICERNN_CELL_GENDELTA_VFIRST) ls.ca.assign((size_t)(D * km1), 0.0f);
        ls.S.assign((size_t)(H * Dh * Dh), 0.0f);
        if (hdr_.cell_kind == DICERNN_CELL_TITANS_MOMENTUM || hdr_.cell_kind == DICERNN_CELL_TITANS_TTT_MLP) {
            ls.M.assign((size_t)(H * Dh * Dh), 0.0f);
        }
        if (hdr_.cell_kind == DICERNN_CELL_TTT_MLP || hdr_.cell_kind == DICERNN_CELL_TITANS_TTT_MLP) {
            const BlockWeights& blk = blocks_[blk_idx];
            size_t mlp_sz = (size_t)(H * Dh * Dm);
            ls.W1.assign(blk.W1_init, blk.W1_init + mlp_sz);
            ls.W2.assign(blk.W2_init, blk.W2_init + mlp_sz);
            ls.M1.assign(mlp_sz, 0.0f);
            ls.M2.assign(mlp_sz, 0.0f);
            int C = (int)hdr_.ttt_chunk_size;
            ls.bk.resize((size_t)(C * H * Dh));
            ls.bv.resize((size_t)(C * H * Dh));
            ls.blr.resize((size_t)(C * H));
            ls.bwd.resize((size_t)(C * H));
            ls.bmom.resize((size_t)(C * H));
            ls.brst.resize((size_t)C);
            ls.buf_len = 0;
        }
        if (blocks_[blk_idx].calc_expert) {
            ls.has_calc = true;
            ls.calc = blocks_[blk_idx].calc_expert->init_state();
        }
        if (blocks_[blk_idx].vm_expert) {
            ls.has_vm = true;
            ls.vm = blocks_[blk_idx].vm_expert->init_state();
        }
    };

    if (!is_looped_) {
        for (int i = 0; i < (int)hdr_.n_layers; ++i) init_slot(i, i);
    } else {
        int R = (num_loops > 0) ? num_loops : (int)hdr_.loop_iters;
        int slot = 0;
        for (int i = 0; i < p_end_; ++i) init_slot(slot++, i);
        for (int r = 0; r < R; ++r) {
            for (int i = p_end_; i < c_start_; ++i) init_slot(slot++, i);
        }
        for (int i = c_start_; i < (int)hdr_.n_layers; ++i) init_slot(slot++, i);
    }

    if (hdr_.flags & DICERNN_FLAG_MODEL_WSP) {
        ModelWspConfig wcfg{};
        wcfg.enabled = true;
        enable_wsp(st, wcfg);
    }
    return st;
}

/* ============================================================================
 * Model-Level Live Self-WSP Implementation (Inference-Agnostic, 0 Backprop)
 * ============================================================================ */

void PureRnnModel::get_lm_head_row(int32_t tid, float* out_row) const {
    const int D = (int)hdr_.d_model;
    if (tid < 0 || tid >= (int32_t)hdr_.vocab_size) {
        memset(out_row, 0, (size_t)D * sizeof(float));
        return;
    }
    if (lm_head_.dtype == DICERNN_DTYPE_F16 && lm_head_.w_f16) {
        dicernn_fp16_row_to_fp32(lm_head_.w_f16 + (size_t)tid * (size_t)D, out_row, D);
    } else if (lm_head_.dtype == DICERNN_DTYPE_F32 && lm_head_.w_f32) {
        memcpy(out_row, lm_head_.w_f32 + (size_t)tid * (size_t)D, (size_t)D * sizeof(float));
    } else if (lm_head_.dtype == DICERNN_DTYPE_I8 && lm_head_.w_i8) {
        const int8_t* row = lm_head_.w_i8 + (size_t)tid * (size_t)D;
        float sc = lm_head_.qscale ? lm_head_.qscale[tid] : 1.0f;
        for (int i = 0; i < D; ++i) out_row[i] = (float)row[i] * sc;
    } else {
        memset(out_row, 0, (size_t)D * sizeof(float));
    }
}

void PureRnnModel::enable_wsp(ModelState& st, const ModelWspConfig& cfg) const {
    const int D = (int)hdr_.d_model;
    const int L = (int)st.layers.size();
    ModelWspConfig c = cfg;
    c.enabled         = true;
    c.rank            = std::max(1, std::min(32, c.rank));
    c.lm_slots        = std::max(0, std::min(512, c.lm_slots));
    c.n_active_layers = std::max(1, std::min(L, c.n_active_layers));

    st.wsp.cfg          = c;
    st.wsp.adapting     = true;
    st.wsp.has_prev     = false;
    st.wsp.active_start = std::max(0, L - c.n_active_layers);

    st.wsp.U_out.assign((size_t)(c.rank * D), 0.0f);
    st.wsp.V_out.assign((size_t)(c.rank * D), 0.0f);
    st.wsp.prev_h_norm.assign((size_t)D, 0.0f);
    st.wsp.prev_logits.clear();

    st.wsp.lm_slots.clear();
    st.wsp.lm_slots.resize((size_t)c.lm_slots);
    for (auto& sl : st.wsp.lm_slots) {
        sl.token_id = -1;
        sl.hits     = 0;
        sl.delta.assign((size_t)D, 0.0f);
    }

    st.wsp.tokens_observed = 0;
    st.wsp.edits_applied   = 0;
    st.wsp.ema_surprise    = 0.0;
    st.wsp.last_surprise   = 0.0f;
    st.wsp.max_active_norm = 0.0f;

    for (int s = 0; s < L; ++s) {
        auto& lp = st.layers[s].wsp;
        if (s >= st.wsp.active_start) {
            lp.rank = c.rank;
            lp.dim  = D;
            lp.U_o.assign((size_t)(c.rank * D), 0.0f);
            lp.V_o.assign((size_t)(c.rank * D), 0.0f);
            lp.U_f.assign((size_t)(c.rank * D), 0.0f);
            lp.V_f.assign((size_t)(c.rank * D), 0.0f);
            lp.prev_y_gated.assign((size_t)D, 0.0f);
            lp.prev_h2.assign((size_t)D, 0.0f);
        } else {
            lp.rank = 0;
            lp.dim  = 0;
            lp.U_o.clear(); lp.V_o.clear();
            lp.U_f.clear(); lp.V_f.clear();
            lp.prev_y_gated.clear(); lp.prev_h2.clear();
        }
    }
}

void PureRnnModel::set_wsp_adapting(ModelState& st, bool adapting) const {
    st.wsp.adapting = adapting;
    if (!adapting) st.wsp.has_prev = false;
}

void PureRnnModel::clear_wsp_patches(ModelState& st) const {
    std::fill(st.wsp.U_out.begin(), st.wsp.U_out.end(), 0.0f);
    std::fill(st.wsp.V_out.begin(), st.wsp.V_out.end(), 0.0f);
    for (auto& sl : st.wsp.lm_slots) {
        sl.token_id = -1;
        sl.hits     = 0;
        std::fill(sl.delta.begin(), sl.delta.end(), 0.0f);
    }
    for (auto& ls : st.layers) {
        std::fill(ls.wsp.U_o.begin(), ls.wsp.U_o.end(), 0.0f);
        std::fill(ls.wsp.V_o.begin(), ls.wsp.V_o.end(), 0.0f);
        std::fill(ls.wsp.U_f.begin(), ls.wsp.U_f.end(), 0.0f);
        std::fill(ls.wsp.V_f.begin(), ls.wsp.V_f.end(), 0.0f);
    }
    st.wsp.has_prev        = false;
    st.wsp.tokens_observed = 0;
    st.wsp.edits_applied   = 0;
    st.wsp.ema_surprise    = 0.0;
    st.wsp.last_surprise   = 0.0f;
    st.wsp.max_active_norm = 0.0f;
}

void PureRnnModel::calibrate_wsp_retention(ModelState& st, const std::vector<std::string>& anchor_prompts) const {
    if (!st.wsp.cfg.enabled || anchor_prompts.empty()) return;
    const int D = (int)hdr_.d_model;
    const int L = (int)st.layers.size();
    const int a0 = st.wsp.active_start;
    const int n_act = std::max(0, L - a0);
    const int ret_k = std::max(1, std::min(32, st.wsp.cfg.ret_rank));

    std::vector<std::vector<float>> samp_o((size_t)n_act);
    std::vector<std::vector<float>> samp_h2((size_t)n_act);
    std::vector<float> samp_out;
    int n_samples = 0;

    /* Run anchor prompts through an unpatched scratch state in calibration-only mode (no lm_head GEMV!) */
    ModelWspConfig cal_cfg = st.wsp.cfg;
    cal_cfg.surprise_threshold = 1e9f; /* disables online weight edits & lm_head scan */
    cal_cfg.lm_slots = 0;

    const bool is_chatml = (hdr_.chat_format == DICERNN_CHAT_CHATML);
    for (const auto& raw_p : anchor_prompts) {
        if (raw_p.empty()) continue;
        std::string fmt = format_prompt(raw_p, "chat", {});
        auto ids = tok_.encode(fmt);
        if (ids.empty()) continue;

        ModelState tmp = init_state();
        enable_wsp(tmp, cal_cfg);
        tmp.wsp.adapting = true;

        for (size_t t = 0; t < ids.size(); ++t) {
            step(ids[t], tmp, nullptr, !is_chatml, nullptr);
            /* Skip template control tokens when building semantic retention subspace */
            int32_t tv = ids[t];
            if (tv == hdr_.eos_id || tv == hdr_.im_start_id || tv == hdr_.im_end_id) continue;
            if ((int)tmp.wsp.prev_h_norm.size() == D) {
                samp_out.insert(samp_out.end(), tmp.wsp.prev_h_norm.begin(), tmp.wsp.prev_h_norm.end());
                for (int j = 0; j < n_act; ++j) {
                    const auto& lp = tmp.layers[a0 + j].wsp;
                    samp_o[j].insert(samp_o[j].end(), lp.prev_y_gated.begin(), lp.prev_y_gated.end());
                    samp_h2[j].insert(samp_h2[j].end(), lp.prev_h2.begin(), lp.prev_h2.end());
                }
                n_samples += 1;
            }
        }
    }
    if (n_samples == 0) return;

    wsp_extract_basis(samp_out, n_samples, D, ret_k, st.wsp.ret_out, st.wsp.ret_out_rank);
    for (int j = 0; j < n_act; ++j) {
        auto& lp = st.layers[a0 + j].wsp;
        wsp_extract_basis(samp_o[j],  n_samples, D, ret_k, lp.ret_o,  lp.ret_o_rank);
        wsp_extract_basis(samp_h2[j], n_samples, D, ret_k, lp.ret_h2, lp.ret_h2_rank);
    }

    /* Re-orthogonalize any existing live patches against the newly calibrated retention bases */
    auto reorth_v = [&](std::vector<float>& V, int rank, const float* basis, int rk) {
        if (!basis || rk <= 0) return;
        for (int m = 0; m < rank; ++m) {
            float* vm = V.data() + (size_t)m * (size_t)D;
            float n0 = wsp_norm(vm, D);
            if (n0 < 1e-8f) continue;
            wsp_project_orth(vm, D, basis, rk);
            float n1 = wsp_norm(vm, D);
            if (n1 > 1e-6f) {
                for (int i = 0; i < D; ++i) vm[i] /= n1;
            }
        }
    };
    reorth_v(st.wsp.V_out, st.wsp.cfg.rank, st.wsp.ret_out.data(), st.wsp.ret_out_rank);
    for (auto& sl : st.wsp.lm_slots) {
        if (sl.token_id >= 0) wsp_project_orth(sl.delta.data(), D, st.wsp.ret_out.data(), st.wsp.ret_out_rank);
    }
    for (int j = 0; j < n_act; ++j) {
        auto& lp = st.layers[a0 + j].wsp;
        reorth_v(lp.V_o, lp.rank, lp.ret_o.data(),  lp.ret_o_rank);
        reorth_v(lp.V_f, lp.rank, lp.ret_h2.data(), lp.ret_h2_rank);
    }
}

bool PureRnnModel::save_wsp_patch(const ModelState& st, const std::string& path) const {
    if (!st.wsp.cfg.enabled) return false;
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;

    const uint32_t D = hdr_.d_model;
    const uint32_t L = (uint32_t)st.layers.size();
    const uint32_t a0 = (uint32_t)st.wsp.active_start;
    const uint32_t rank = (uint32_t)st.wsp.cfg.rank;
    const uint32_t max_lm = (uint32_t)st.wsp.lm_slots.size();
    uint32_t occ_lm = 0;
    for (const auto& sl : st.wsp.lm_slots) if (sl.token_id >= 0) ++occ_lm;

    uint32_t hdr_u32[10] = {
        DICERNN_WSP_SIDECAR_MAGIC, 1u, D, L, a0, rank, max_lm, occ_lm,
        (uint32_t)st.wsp.ret_out_rank, (uint32_t)st.wsp.cfg.ret_rank
    };
    float cfg_f32[6] = {
        st.wsp.cfg.surprise_threshold, st.wsp.cfg.lr_backbone, st.wsp.cfg.lr_lm_head,
        st.wsp.cfg.decay, st.wsp.cfg.max_patch_norm, st.wsp.cfg.max_lm_norm
    };
    uint64_t tel_u64[2] = { st.wsp.tokens_observed, st.wsp.edits_applied };
    double   tel_f64[3] = { st.wsp.ema_surprise, (double)st.wsp.last_surprise, (double)st.wsp.max_active_norm };

    bool ok = true;
    auto wr = [&](const void* p, size_t sz, size_t cnt) {
        if (ok && cnt > 0 && fwrite(p, sz, cnt, f) != cnt) ok = false;
    };
    wr(hdr_u32, sizeof(uint32_t), 10);
    wr(cfg_f32, sizeof(float), 6);
    wr(tel_u64, sizeof(uint64_t), 2);
    wr(tel_f64, sizeof(double), 3);

    wr(st.wsp.U_out.data(), sizeof(float), (size_t)rank * D);
    wr(st.wsp.V_out.data(), sizeof(float), (size_t)rank * D);
    wr(st.wsp.ret_out.data(), sizeof(float), (size_t)st.wsp.ret_out_rank * D);

    for (uint32_t s = a0; s < L; ++s) {
        const auto& lp = st.layers[s].wsp;
        uint32_t rr[2] = { (uint32_t)lp.ret_o_rank, (uint32_t)lp.ret_h2_rank };
        wr(rr, sizeof(uint32_t), 2);
        wr(lp.U_o.data(), sizeof(float), (size_t)rank * D);
        wr(lp.V_o.data(), sizeof(float), (size_t)rank * D);
        wr(lp.U_f.data(), sizeof(float), (size_t)rank * D);
        wr(lp.V_f.data(), sizeof(float), (size_t)rank * D);
        wr(lp.ret_o.data(), sizeof(float), (size_t)lp.ret_o_rank * D);
        wr(lp.ret_h2.data(), sizeof(float), (size_t)lp.ret_h2_rank * D);
    }
    for (const auto& sl : st.wsp.lm_slots) {
        if (sl.token_id < 0) continue;
        wr(&sl.token_id, sizeof(int32_t), 1);
        wr(&sl.hits,     sizeof(uint32_t), 1);
        wr(sl.delta.data(), sizeof(float), D);
    }
    fclose(f);
    return ok;
}

bool PureRnnModel::load_wsp_patch(ModelState& st, const std::string& path) const {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;

    uint32_t hdr_u32[10] = {};
    float    cfg_f32[6]  = {};
    uint64_t tel_u64[2]  = {};
    double   tel_f64[3]  = {};

    bool ok = true;
    auto rd = [&](void* p, size_t sz, size_t cnt) {
        if (ok && cnt > 0 && fread(p, sz, cnt, f) != cnt) ok = false;
    };
    rd(hdr_u32, sizeof(uint32_t), 10);
    rd(cfg_f32, sizeof(float), 6);
    rd(tel_u64, sizeof(uint64_t), 2);
    rd(tel_f64, sizeof(double), 3);

    const uint32_t D = hdr_.d_model;
    const uint32_t L = (uint32_t)st.layers.size();
    if (!ok || hdr_u32[0] != DICERNN_WSP_SIDECAR_MAGIC || hdr_u32[1] != 1u ||
        hdr_u32[2] != D || hdr_u32[3] != L || hdr_u32[4] >= L || hdr_u32[5] == 0 || hdr_u32[5] > 32) {
        fclose(f);
        return false;
    }

    const uint32_t a0     = hdr_u32[4];
    const uint32_t rank   = hdr_u32[5];
    const uint32_t max_lm = hdr_u32[6];
    const uint32_t occ_lm = hdr_u32[7];
    const uint32_t ro_rk  = hdr_u32[8];
    const uint32_t ret_rk = hdr_u32[9];

    ModelWspConfig cfg{};
    cfg.enabled            = true;
    cfg.rank               = (int)rank;
    cfg.lm_slots           = (int)std::max(max_lm, occ_lm);
    cfg.ret_rank           = (int)ret_rk;
    cfg.n_active_layers    = (int)(L - a0);
    cfg.surprise_threshold = cfg_f32[0];
    cfg.lr_backbone        = cfg_f32[1];
    cfg.lr_lm_head         = cfg_f32[2];
    cfg.decay              = cfg_f32[3];
    cfg.max_patch_norm     = cfg_f32[4];
    cfg.max_lm_norm        = cfg_f32[5];

    enable_wsp(st, cfg);
    st.wsp.tokens_observed = tel_u64[0];
    st.wsp.edits_applied   = tel_u64[1];
    st.wsp.ema_surprise    = tel_f64[0];
    st.wsp.last_surprise   = (float)tel_f64[1];
    st.wsp.max_active_norm = (float)tel_f64[2];

    rd(st.wsp.U_out.data(), sizeof(float), (size_t)rank * D);
    rd(st.wsp.V_out.data(), sizeof(float), (size_t)rank * D);
    st.wsp.ret_out_rank = (int)ro_rk;
    st.wsp.ret_out.resize((size_t)ro_rk * D);
    rd(st.wsp.ret_out.data(), sizeof(float), (size_t)ro_rk * D);

    for (uint32_t s = a0; s < L; ++s) {
        auto& lp = st.layers[s].wsp;
        uint32_t rr[2] = {};
        rd(rr, sizeof(uint32_t), 2);
        rd(lp.U_o.data(), sizeof(float), (size_t)rank * D);
        rd(lp.V_o.data(), sizeof(float), (size_t)rank * D);
        rd(lp.U_f.data(), sizeof(float), (size_t)rank * D);
        rd(lp.V_f.data(), sizeof(float), (size_t)rank * D);
        lp.ret_o_rank  = (int)rr[0];
        lp.ret_h2_rank = (int)rr[1];
        lp.ret_o.resize((size_t)rr[0] * D);
        lp.ret_h2.resize((size_t)rr[1] * D);
        rd(lp.ret_o.data(), sizeof(float), (size_t)rr[0] * D);
        rd(lp.ret_h2.data(), sizeof(float), (size_t)rr[1] * D);
    }

    for (uint32_t i = 0; i < occ_lm && i < (uint32_t)st.wsp.lm_slots.size(); ++i) {
        auto& sl = st.wsp.lm_slots[i];
        rd(&sl.token_id, sizeof(int32_t), 1);
        rd(&sl.hits,     sizeof(uint32_t), 1);
        rd(sl.delta.data(), sizeof(float), D);
    }
    fclose(f);
    return ok;
}

void PureRnnModel::apply_wsp_online_update(int32_t observed_tid, ModelState& st) const {
    if (!st.wsp.cfg.enabled || !st.wsp.adapting || !st.wsp.has_prev) return;
    if (st.wsp.cfg.surprise_threshold >= 1e8f) return; /* calibration-only mode */
    const int V = (int)hdr_.vocab_size;
    const int D = (int)hdr_.d_model;
    if (observed_tid < 0 || observed_tid >= V || (int)st.wsp.prev_logits.size() != V) return;

    /* 1. Exact next-token NLL surprise from previous step's forward logits */
    float z_tgt = st.wsp.prev_logits[(size_t)observed_tid];
    float nll   = std::max(0.0f, st.wsp.prev_lse - z_tgt);
    float p_tgt = expf(-std::min(40.0f, nll));

    st.wsp.tokens_observed += 1;
    st.wsp.last_surprise = nll;
    st.wsp.ema_surprise = (st.wsp.tokens_observed == 1)
        ? (double)nll
        : (0.95 * st.wsp.ema_surprise + 0.05 * (double)nll);

    /* Surprise Gate: skip tokens the model already predicts confidently */
    if (nll <= st.wsp.cfg.surprise_threshold) return;

    /* 2. Exact O(K*D) Forward-Only Residual Credit Vector (0 Backprop!) */
    std::vector<float> row_buf((size_t)D);
    std::vector<float> r_out((size_t)D, 0.0f);

    get_lm_head_row(observed_tid, row_buf.data());
    float pos_w = 1.0f - p_tgt;
    for (int i = 0; i < D; ++i) r_out[i] += pos_w * row_buf[i];

    int32_t top1_wrong = -1;
    float   top1_prob  = 0.0f;
    for (int k = 0; k < ModelWspState::TOP_K; ++k) {
        int32_t vid = st.wsp.prev_top_ids[k];
        float   pv  = st.wsp.prev_top_probs[k];
        if (vid < 0 || vid >= V || vid == observed_tid || pv <= 1e-5f) continue;
        if (top1_wrong < 0) { top1_wrong = vid; top1_prob = pv; }
        get_lm_head_row(vid, row_buf.data());
        for (int i = 0; i < D; ++i) r_out[i] -= pv * row_buf[i];
    }

    float r_out_n = wsp_norm(r_out.data(), D);
    if (r_out_n < 1e-6f) return;
    std::vector<float> r_out_hat((size_t)D);
    for (int i = 0; i < D; ++i) r_out_hat[i] = r_out[i] / r_out_n;

    /* Channel-aligned residual credit for backbone blocks (before norm_f) */
    std::vector<float> r_resid_hat((size_t)D);
    for (int i = 0; i < D; ++i) r_resid_hat[i] = r_out[i] * (norm_f_w_ ? norm_f_w_[i] : 1.0f);
    float r_res_n = wsp_norm(r_resid_hat.data(), D);
    if (r_res_n > 1e-6f) {
        for (int i = 0; i < D; ++i) r_resid_hat[i] /= r_res_n;
    } else {
        r_resid_hat = r_out_hat;
    }

    /* Bounded surprise scale factor */
    float excess = nll - st.wsp.cfg.surprise_threshold;
    float sf = std::min(2.5f, 0.5f + 0.5f * excess);
    bool any_edit = false;

    /* 3. Update Pre-Readout Low-Rank Patch (U_out, V_out _|_ ret_out) */
    const float* ro_ptr = (st.wsp.ret_out_rank > 0) ? st.wsp.ret_out.data() : wsp_ret_out_;
    int          ro_rk  = (st.wsp.ret_out_rank > 0) ? st.wsp.ret_out_rank   : wsp_ret_out_rank_;
    if (wsp_update_lowrank_slot(
            st.wsp.U_out, st.wsp.V_out, st.wsp.cfg.rank, D,
            st.wsp.prev_h_norm.data(), r_out_hat.data(),
            ro_ptr, ro_rk,
            st.wsp.cfg.lr_backbone * sf, st.wsp.cfg.decay, st.wsp.cfg.max_patch_norm,
            st.wsp.max_active_norm)) {
        any_edit = true;
    }

    /* 4. Update Top-N Backbone Blocks (o_proj & FFN h2, orthogonal to retention nullspace) */
    const int L = (int)st.layers.size();
    const int n_act = std::max(1, L - st.wsp.active_start);
    float step_blk = (st.wsp.cfg.lr_backbone * sf * 0.65f) / sqrtf((float)n_act);

    for (int s = st.wsp.active_start; s < L; ++s) {
        auto& lp = st.layers[s].wsp;
        if (lp.rank <= 0) continue;
        int bi = (s < (int)blocks_.size()) ? s : (int)blocks_.size() - 1;
        const float* rbo_ptr = (lp.ret_o_rank  > 0) ? lp.ret_o.data()  : blocks_[bi].wsp_ret_o;
        int          rbo_rk  = (lp.ret_o_rank  > 0) ? lp.ret_o_rank    : blocks_[bi].wsp_ret_o_rank;
        const float* rbh_ptr = (lp.ret_h2_rank > 0) ? lp.ret_h2.data() : blocks_[bi].wsp_ret_h2;
        int          rbh_rk  = (lp.ret_h2_rank > 0) ? lp.ret_h2_rank   : blocks_[bi].wsp_ret_h2_rank;

        if (wsp_update_lowrank_slot(
                lp.U_o, lp.V_o, lp.rank, D,
                lp.prev_y_gated.data(), r_resid_hat.data(),
                rbo_ptr, rbo_rk, step_blk, st.wsp.cfg.decay, st.wsp.cfg.max_patch_norm,
                st.wsp.max_active_norm)) {
            any_edit = true;
        }
        if (wsp_update_lowrank_slot(
                lp.U_f, lp.V_f, lp.rank, D,
                lp.prev_h2.data(), r_resid_hat.data(),
                rbh_ptr, rbh_rk, step_blk, st.wsp.cfg.decay, st.wsp.cfg.max_patch_norm,
                st.wsp.max_active_norm)) {
            any_edit = true;
        }
    }

    /* 5. Update Sparse O(1) Retention-Orthogonal lm_head Token-Row Patch Bank */
    if (!st.wsp.lm_slots.empty() && (int)st.wsp.prev_h_norm.size() == D) {
        float hn_l2 = wsp_norm(st.wsp.prev_h_norm.data(), D);
        std::vector<float> h_perp = st.wsp.prev_h_norm;
        wsp_project_orth(h_perp.data(), D, ro_ptr, ro_rk);
        float hp_l2 = wsp_norm(h_perp.data(), D);

        if (hn_l2 > 1e-6f && hp_l2 >= 0.15f * hn_l2 && hp_l2 > 1e-6f) {
            /* Gentle decay on all occupied lm_slots */
            for (auto& sl : st.wsp.lm_slots) {
                if (sl.token_id >= 0) {
                    for (int i = 0; i < D; ++i) sl.delta[i] *= st.wsp.cfg.decay;
                }
            }
            /* Scale-invariant step: (step_nats * h_perp / ||h_perp||^2) . prev_h_norm == step_nats! */
            float inv_hp2 = 1.0f / (hp_l2 * hp_l2 + 1e-4f);
            float max_delta_l2 = st.wsp.cfg.max_lm_norm / std::max(1.0f, hp_l2);

            auto find_or_alloc_slot = [&](int32_t tok) -> WspLmSlot* {
                int empty_idx = -1;
                int evict_idx = 0;
                float min_score = 1e30f;
                for (int i = 0; i < (int)st.wsp.lm_slots.size(); ++i) {
                    auto& sl = st.wsp.lm_slots[i];
                    if (sl.token_id == tok) { sl.hits += 1; return &sl; }
                    if (sl.token_id < 0 && empty_idx < 0) empty_idx = i;
                    if (sl.token_id >= 0) {
                        float sc = wsp_norm(sl.delta.data(), D) * (1.0f + 0.1f * (float)std::min(sl.hits, 100u));
                        if (sc < min_score) { min_score = sc; evict_idx = i; }
                    }
                }
                int pick = (empty_idx >= 0) ? empty_idx : evict_idx;
                auto& sl = st.wsp.lm_slots[pick];
                sl.token_id = tok;
                sl.hits = 1;
                std::fill(sl.delta.begin(), sl.delta.end(), 0.0f);
                return &sl;
            };

            auto apply_lm_delta = [&](WspLmSlot* sl, float nats_step) {
                float mult = nats_step * inv_hp2;
                for (int i = 0; i < D; ++i) sl->delta[i] += mult * h_perp[i];
                wsp_project_orth(sl->delta.data(), D, ro_ptr, ro_rk);
                float dn = wsp_norm(sl->delta.data(), D);
                if (dn > max_delta_l2 && dn > 1e-8f) {
                    float sc = max_delta_l2 / dn;
                    for (int i = 0; i < D; ++i) sl->delta[i] *= sc;
                }
            };

            WspLmSlot* pos_sl = find_or_alloc_slot(observed_tid);
            apply_lm_delta(pos_sl, st.wsp.cfg.lr_lm_head * pos_w * sf);
            if (top1_wrong >= 0 && top1_prob >= 0.05f) {
                WspLmSlot* neg_sl = find_or_alloc_slot(top1_wrong);
                apply_lm_delta(neg_sl, -0.5f * st.wsp.cfg.lr_lm_head * top1_prob * sf);
            }
            any_edit = true;
        }
    }

    if (any_edit) st.wsp.edits_applied += 1;
}

void PureRnnModel::clear_expert_states(ModelState& st) const {
    for (size_t i = 0; i < st.layers.size(); ++i) {
        if (st.layers[i].has_calc) {
            int bi = (int)i < (int)blocks_.size() ? (int)i : hdr_.calc_expert_layer;
            if (bi >= 0 && bi < (int)blocks_.size() && blocks_[bi].calc_expert) {
                st.layers[i].calc = blocks_[bi].calc_expert->init_state();
            }
        }
        if (st.layers[i].has_vm) {
            int bi = (int)i < (int)blocks_.size() ? (int)i : hdr_.vm_expert_layer;
            if (bi >= 0 && bi < (int)blocks_.size() && blocks_[bi].vm_expert) {
                st.layers[i].vm = blocks_[bi].vm_expert->init_state();
            }
        }
    }
}

bool PureRnnModel::is_expert_reading(const ModelState& st) const {
    for (const auto& ls : st.layers) {
        if (ls.has_calc && ls.calc.read_phase[2] > 0.5f) return true;
        if (ls.has_vm   && ls.vm.read_phase[2]   > 0.5f) return true;
    }
    return false;
}

void PureRnnModel::linear_fwd(const LinearView& lv, const float* x, float* y) const {
    if (lv.dtype == DICERNN_DTYPE_I8) {
        std::vector<uint8_t> x_q((size_t)lv.in_dim);
        int32_t x_zp = 0;
        float x_scale = dicernn_quantize_act_u8(x, lv.in_dim, x_q.data(), &x_zp);
        pool_->parallel_for_rows(lv.out_dim, [&](int r0, int r1) {
            dicernn_gemv_i8_u8_rows(x_q.data(), x_scale, x_zp, lv.w_i8, lv.qscale, lv.qrowsum, lv.bias, y, lv.in_dim, r0, r1);
        });
    } else if (lv.dtype == DICERNN_DTYPE_F16) {
        pool_->parallel_for_rows(lv.out_dim, [&](int r0, int r1) {
            dicernn_gemv_f16_rows(x, lv.w_f16, lv.bias, y, lv.in_dim, r0, r1);
        });
    } else {
        pool_->parallel_for_rows(lv.out_dim, [&](int r0, int r1) {
            dicernn_gemv_f32_rows(x, lv.w_f32, lv.bias, y, lv.in_dim, r0, r1);
        });
    }
}

void PureRnnModel::conv_step(const Conv1dView& cv, const float* x_t, std::vector<float>& hist, bool reset, float* out) const {
    const int D = cv.dim;
    const int k = cv.k;
    const int km1 = k - 1;
    if (reset) std::fill(hist.begin(), hist.end(), 0.0f);

    for (int d = 0; d < D; ++d) {
        float* hd = hist.data() + d * km1;
        const float* wd = cv.weight + d * k;
        float acc = cv.bias ? cv.bias[d] : 0.0f;
        for (int t = 0; t < km1; ++t) acc += hd[t] * wd[t];
        acc += x_t[d] * wd[km1];
        out[d] = acc;
        /* Shift history left and append x_t[d] */
        for (int t = 0; t + 1 < km1; ++t) hd[t] = hd[t + 1];
        if (km1 > 0) hd[km1 - 1] = x_t[d];
    }
}

void PureRnnModel::swiglu_fwd(const SwiGLUView& sw, const float* x, float* out) const {
    const int d_ff = sw.w_down.in_dim;
    std::vector<float> gu((size_t)(2 * d_ff));
    std::vector<float> mid((size_t)d_ff);
    linear_fwd(sw.w_gate_up, x, gu.data());
    dicernn_swiglu_mul(gu.data(), mid.data(), d_ff);
    linear_fwd(sw.w_down, mid.data(), out);
}

void PureRnnModel::ttt_mlp_read(const float* q, const float* W1, const float* W2, float* out, int dh, int dm) const {
    /* f_W(q) = q + SiLU(q @ W1) @ W2  where W1[dh, dm], W2[dm, dh] */
    std::vector<float> h1((size_t)dm, 0.0f);
    for (int i = 0; i < dh; ++i) {
        float qi = q[i];
        const float* w1r = W1 + i * dm;
        for (int j = 0; j < dm; ++j) h1[j] += qi * w1r[j];
    }
    dicernn_silu_inplace(h1.data(), dm);
    memcpy(out, q, (size_t)dh * sizeof(float));
    for (int j = 0; j < dm; ++j) {
        float hj = h1[j];
        const float* w2r = W2 + j * dh;
        for (int i = 0; i < dh; ++i) out[i] += hj * w2r[i];
    }
}

void PureRnnModel::ttt_mlp_update_head(
    const float* k_c, const float* v_c, const float* lr_c,
    float wd_c, float mom_c,
    float* W1, float* W2, float* M1, float* M2,
    const float* W1_0, const float* W2_0,
    int C, int dh, int dm
) const {
    /* Exact analytical chunked gradient descent matching TTTMLPMemoryCell::_mlp_update */
    std::vector<float> z1((size_t)(C * dm), 0.0f);
    std::vector<float> sig((size_t)(C * dm), 0.0f);
    std::vector<float> h1((size_t)(C * dm), 0.0f);
    std::vector<float> err((size_t)(C * dh), 0.0f);
    std::vector<float> gW1((size_t)(dh * dm), 0.0f);
    std::vector<float> gW2((size_t)(dm * dh), 0.0f);

    const float inv_c = 1.0f / sqrtf((float)C);

    for (int t = 0; t < C; ++t) {
        const float* kt = k_c + t * dh;
        const float* vt = v_c + t * dh;
        float* zt = z1.data() + t * dm;
        float* st = sig.data() + t * dm;
        float* ht = h1.data() + t * dm;
        float* et = err.data() + t * dh;

        for (int i = 0; i < dh; ++i) {
            float ki = kt[i];
            const float* w1r = W1 + i * dm;
            for (int j = 0; j < dm; ++j) zt[j] += ki * w1r[j];
        }
        for (int j = 0; j < dm; ++j) {
            float s = sigmoidf(zt[j]);
            st[j] = s;
            ht[j] = zt[j] * s;
        }
        for (int i = 0; i < dh; ++i) et[i] = kt[i] - vt[i];
        for (int j = 0; j < dm; ++j) {
            float hj = ht[j];
            const float* w2r = W2 + j * dh;
            for (int i = 0; i < dh; ++i) et[i] += hj * w2r[i];
        }
        float lrt = lr_c[t];
        for (int i = 0; i < dh; ++i) et[i] *= lrt;

        /* Accumulate gW2 += h1^T @ err * inv_c */
        for (int j = 0; j < dm; ++j) {
            float hj = ht[j] * inv_c;
            float* g2r = gW2.data() + j * dh;
            for (int i = 0; i < dh; ++i) g2r[i] += hj * et[i];
        }

        /* dh1 = err @ W2^T ; dz1 = dh1 * silu'(z1) ; gW1 += k^T @ dz1 * inv_c */
        for (int j = 0; j < dm; ++j) {
            const float* w2r = W2 + j * dh;
            float dh1 = 0.0f;
            for (int i = 0; i < dh; ++i) dh1 += et[i] * w2r[i];
            float s = st[j];
            float dz = dh1 * (s * (1.0f + zt[j] * (1.0f - s))) * inv_c;
            for (int i = 0; i < dh; ++i) gW1[i * dm + j] += kt[i] * dz;
        }
    }

    /* Clip gradients to [-2, 2], update momentum & decay toward meta-init */
    for (int idx = 0; idx < dh * dm; ++idx) {
        float g = std::max(-2.0f, std::min(2.0f, gW1[idx]));
        M1[idx] = mom_c * M1[idx] - g;
        W1[idx] = W1_0[idx] + wd_c * (W1[idx] - W1_0[idx]) + M1[idx];
    }
    for (int idx = 0; idx < dm * dh; ++idx) {
        float g = std::max(-2.0f, std::min(2.0f, gW2[idx]));
        M2[idx] = mom_c * M2[idx] - g;
        W2[idx] = W2_0[idx] + wd_c * (W2[idx] - W2_0[idx]) + M2[idx];
    }
}

void PureRnnModel::block_step(
    const BlockWeights& blk,
    LayerState& lst,
    float* x,
    std::vector<float>& v_first,
    bool reset,
    std::vector<ExpertEvent>* trace_log,
    bool wsp_active,
    bool wsp_record
) const {
    const int D  = (int)hdr_.d_model;
    const int H  = (int)hdr_.n_heads;
    const int Dh = D / H;
    const int Dm = Dh * (int)hdr_.ttt_mlp_mult;

    std::vector<float> h1((size_t)D);
    dicernn_rmsnorm(x, blk.norm1_w, h1.data(), D, hdr_.rms_norm_eps);

    /* Q, K, V, G projections + causal Conv1d(k=4) + SiLU */
    std::vector<float> qp((size_t)D), kp((size_t)D), vp((size_t)D), gp((size_t)D);
    std::vector<float> qc((size_t)D), kc((size_t)D), vc((size_t)D);
    linear_fwd(blk.q_proj, h1.data(), qp.data());
    linear_fwd(blk.k_proj, h1.data(), kp.data());
    linear_fwd(blk.v_proj, h1.data(), vp.data());
    linear_fwd(blk.g_proj, h1.data(), gp.data());

    conv_step(blk.conv_q, qp.data(), lst.cq, reset, qc.data());
    conv_step(blk.conv_k, kp.data(), lst.ck, reset, kc.data());
    conv_step(blk.conv_v, vp.data(), lst.cv, reset, vc.data());

    dicernn_silu_inplace(qc.data(), D);
    dicernn_silu_inplace(kc.data(), D);
    dicernn_silu_inplace(vc.data(), D);
    if (hdr_.flags & DICERNN_FLAG_SIGMOID_GATE) {
        for (int i = 0; i < D; ++i) gp[i] = sigmoidf(gp[i]);
    } else {
        dicernn_silu_inplace(gp.data(), D);
    }

    /* Cross-layer value residual (v_first) for all non-KDA frontier cells */
    std::vector<float> v_flat((size_t)D);
    if (hdr_.cell_kind == DICERNN_CELL_KDA) {
        v_flat = vc;
    } else if (blk.layer_idx == 0) {
        v_first = vc;
        v_flat  = vc;
    } else {
        std::vector<float> vr((size_t)D);
        linear_fwd(blk.vres_gate, h1.data(), vr.data());
        for (int i = 0; i < D; ++i) {
            float alpha = sigmoidf(vr[i]);
            v_flat[i] = vc[i] + alpha * (v_first[i] - vc[i]);
        }
    }

    std::vector<float> y((size_t)D, 0.0f);

    if (hdr_.cell_kind == DICERNN_CELL_GENDELTA_VFIRST) {
        std::vector<float> ap((size_t)D), ac((size_t)D), avec((size_t)D);
        linear_fwd(blk.a_proj, h1.data(), ap.data());
        conv_step(blk.conv_a, ap.data(), lst.ca, reset, ac.data());
        dicernn_silu_inplace(ac.data(), D);
        for (int i = 0; i < D; ++i) avec[i] = kc[i] + blk.a_scale[i] * ac[i];

        dicernn_l2norm_heads(qc.data(), H, Dh, 1e-6f);
        dicernn_l2norm_heads(kc.data(), H, Dh, 1e-6f);
        dicernn_l2norm_heads(avec.data(), H, Dh, 1e-6f);

        int rank = blk.gamma_down.out_dim;
        std::vector<float> gd((size_t)rank), gamma((size_t)D), be((size_t)H), bw((size_t)H);
        linear_fwd(blk.gamma_down, h1.data(), gd.data());
        dicernn_silu_inplace(gd.data(), rank);
        linear_fwd(blk.gamma_up, gd.data(), gamma.data());
        for (int i = 0; i < D; ++i) gamma[i] = sigmoidf(gamma[i]);
        linear_fwd(blk.beta_e_proj, h1.data(), be.data());
        linear_fwd(blk.beta_w_proj, h1.data(), bw.data());
        for (int h = 0; h < H; ++h) {
            be[h] = 2.0f * sigmoidf(be[h]);
            bw[h] = 2.0f * sigmoidf(bw[h]);
        }

        if (reset) std::fill(lst.S.begin(), lst.S.end(), 0.0f);
        for (int h = 0; h < H; ++h) {
            dicernn_gendelta_head_step(
                lst.S.data() + h * Dh * Dh,
                qc.data() + h * Dh, kc.data() + h * Dh, avec.data() + h * Dh,
                v_flat.data() + h * Dh, gamma.data() + h * Dh,
                be[h], bw[h], y.data() + h * Dh, Dh
            );
            if (blk.r_k) {
                const float* qh  = qc.data() + h * Dh;
                const float* kh  = kc.data() + h * Dh;
                const float* vh  = v_flat.data() + h * Dh;
                const float* rkh = blk.r_k + h * Dh;
                float* yh        = y.data() + h * Dh;
                float dot = 0.0f;
                for (int j = 0; j < Dh; ++j) dot += qh[j] * kh[j] * rkh[j];
                for (int j = 0; j < Dh; ++j) yh[j] += dot * vh[j];
            }
        }
    } else if (hdr_.cell_kind == DICERNN_CELL_KDA) {
        dicernn_l2norm_heads(qc.data(), H, Dh, 1e-6f);
        dicernn_l2norm_heads(kc.data(), H, Dh, 1e-6f);
        int rank = blk.gamma_down.out_dim;
        std::vector<float> gd((size_t)rank), gamma((size_t)D), beta((size_t)H);
        linear_fwd(blk.gamma_down, h1.data(), gd.data());
        dicernn_silu_inplace(gd.data(), rank);
        linear_fwd(blk.gamma_up, gd.data(), gamma.data());
        for (int i = 0; i < D; ++i) gamma[i] = sigmoidf(gamma[i]);
        linear_fwd(blk.beta_proj, h1.data(), beta.data());
        for (int h = 0; h < H; ++h) beta[h] = 2.0f * sigmoidf(beta[h]);
        if (reset) std::fill(lst.S.begin(), lst.S.end(), 0.0f);
        for (int h = 0; h < H; ++h) {
            dicernn_kda_head_step(
                lst.S.data() + h * Dh * Dh,
                qc.data() + h * Dh, kc.data() + h * Dh, v_flat.data() + h * Dh,
                gamma.data() + h * Dh, beta[h], y.data() + h * Dh, Dh
            );
        }
    } else if (hdr_.cell_kind == DICERNN_CELL_TITANS_MOMENTUM) {
        dicernn_l2norm_heads(qc.data(), H, Dh, 1e-6f);
        dicernn_l2norm_heads(kc.data(), H, Dh, 1e-6f);
        int rank = blk.gamma_down.out_dim;
        std::vector<float> gd((size_t)rank), gamma((size_t)D), beta((size_t)H), eta((size_t)H);
        linear_fwd(blk.gamma_down, h1.data(), gd.data());
        dicernn_silu_inplace(gd.data(), rank);
        linear_fwd(blk.gamma_up, gd.data(), gamma.data());
        for (int i = 0; i < D; ++i) gamma[i] = sigmoidf(gamma[i]);
        linear_fwd(blk.beta_proj, h1.data(), beta.data());
        linear_fwd(blk.eta_proj,  h1.data(), eta.data());
        for (int h = 0; h < H; ++h) {
            beta[h] = 2.0f * sigmoidf(beta[h]);
            eta[h]  = 0.85f * sigmoidf(eta[h]);
        }
        if (reset) {
            std::fill(lst.S.begin(), lst.S.end(), 0.0f);
            std::fill(lst.M.begin(), lst.M.end(), 0.0f);
        }
        for (int h = 0; h < H; ++h) {
            dicernn_titans_head_step(
                lst.S.data() + h * Dh * Dh, lst.M.data() + h * Dh * Dh,
                qc.data() + h * Dh, kc.data() + h * Dh, v_flat.data() + h * Dh,
                gamma.data() + h * Dh, beta[h], eta[h], y.data() + h * Dh, Dh
            );
        }
    } else {
        /* TTT-MLP or Titans-TTT-MLP */
        const bool is_titans = (hdr_.cell_kind == DICERNN_CELL_TITANS_TTT_MLP);
        float max_fg = 1.0f, max_fb = 2.0f, max_fe = 0.85f, max_lr = 0.50f, max_wd = 1.0f, max_mom = 0.80f;
        if (is_titans) {
            if (hdr_.gate_mode == DICERNN_GATE_LONG_STABLE) {
                max_fg = 0.9985f; max_fb = 1.80f; max_fe = 0.65f; max_lr = 0.35f; max_wd = 0.99f; max_mom = 0.65f;
            } else if (hdr_.flags & DICERNN_FLAG_STABLE_GATES) {
                max_fg = 0.985f;  max_fb = 1.50f; max_fe = 0.50f; max_lr = 0.25f; max_wd = 0.95f; max_mom = 0.50f;
            }
        }

        dicernn_l2norm_heads(qc.data(), H, Dh, 1e-6f);
        dicernn_l2norm_heads(kc.data(), H, Dh, 1e-6f);

        int rank = blk.fast_gamma_down.out_dim;
        std::vector<float> gd((size_t)rank), fg((size_t)D), fb((size_t)H), fe((size_t)H);
        linear_fwd(blk.fast_gamma_down, h1.data(), gd.data());
        dicernn_silu_inplace(gd.data(), rank);
        linear_fwd(blk.fast_gamma_up, gd.data(), fg.data());
        for (int i = 0; i < D; ++i) fg[i] = max_fg * sigmoidf(fg[i]);
        linear_fwd(blk.fast_beta_proj, h1.data(), fb.data());
        for (int h = 0; h < H; ++h) fb[h] = max_fb * sigmoidf(fb[h]);
        if (is_titans) {
            linear_fwd(blk.fast_eta_proj, h1.data(), fe.data());
            for (int h = 0; h < H; ++h) fe[h] = max_fe * sigmoidf(fe[h]);
        }

        if (reset) {
            std::fill(lst.S.begin(), lst.S.end(), 0.0f);
            if (is_titans) std::fill(lst.M.begin(), lst.M.end(), 0.0f);
            size_t mlp_sz = (size_t)(H * Dh * Dm);
            memcpy(lst.W1.data(), blk.W1_init, mlp_sz * sizeof(float));
            memcpy(lst.W2.data(), blk.W2_init, mlp_sz * sizeof(float));
            std::fill(lst.M1.begin(), lst.M1.end(), 0.0f);
            std::fill(lst.M2.begin(), lst.M2.end(), 0.0f);
        }

        std::vector<float> y_fast((size_t)D, 0.0f), y_mlp((size_t)D, 0.0f);
        for (int h = 0; h < H; ++h) {
            if (is_titans) {
                dicernn_titans_head_step(
                    lst.S.data() + h * Dh * Dh, lst.M.data() + h * Dh * Dh,
                    qc.data() + h * Dh, kc.data() + h * Dh, v_flat.data() + h * Dh,
                    fg.data() + h * Dh, fb[h], fe[h], y_fast.data() + h * Dh, Dh
                );
            } else {
                dicernn_kda_head_step(
                    lst.S.data() + h * Dh * Dh,
                    qc.data() + h * Dh, kc.data() + h * Dh, v_flat.data() + h * Dh,
                    fg.data() + h * Dh, fb[h], y_fast.data() + h * Dh, Dh
                );
            }
            ttt_mlp_read(
                qc.data() + h * Dh,
                lst.W1.data() + h * Dh * Dm, lst.W2.data() + h * Dm * Dh,
                y_mlp.data() + h * Dh, Dh, Dm
            );
        }

        /* Buffer token for chunked online TTT-MLP update */
        std::vector<float> lrv((size_t)H), wdv((size_t)H), momv((size_t)H);
        linear_fwd(blk.lr_proj,  h1.data(), lrv.data());
        linear_fwd(blk.wd_proj,  h1.data(), wdv.data());
        linear_fwd(blk.mom_proj, h1.data(), momv.data());
        for (int h = 0; h < H; ++h) {
            lrv[h]  = max_lr  * sigmoidf(lrv[h]);
            wdv[h]  = max_wd  * sigmoidf(wdv[h]);
            momv[h] = max_mom * sigmoidf(momv[h]);
        }

        int C = (int)hdr_.ttt_chunk_size;
        int pos = lst.buf_len;
        memcpy(lst.bk.data()   + pos * H * Dh, kc.data(),     (size_t)(H * Dh) * sizeof(float));
        memcpy(lst.bv.data()   + pos * H * Dh, v_flat.data(), (size_t)(H * Dh) * sizeof(float));
        memcpy(lst.blr.data()  + pos * H,      lrv.data(),    (size_t)H * sizeof(float));
        memcpy(lst.bwd.data()  + pos * H,      wdv.data(),    (size_t)H * sizeof(float));
        memcpy(lst.bmom.data() + pos * H,      momv.data(),   (size_t)H * sizeof(float));
        lst.brst[pos] = reset ? 1 : 0;
        lst.buf_len += 1;

        if (lst.buf_len == C) {
            /* Keep only tokens in the same doc as the last token in chunk (zero cross-doc leak!) */
            int last_rst = 0;
            for (int t = 0; t < C; ++t) if (lst.brst[t]) last_rst = t;
            std::vector<float> kc_h((size_t)(C * Dh)), vc_h((size_t)(C * Dh)), lrc_h((size_t)C);
            for (int h = 0; h < H; ++h) {
                float wd_sum = 0.0f, mom_sum = 0.0f, v_cnt = 0.0f;
                for (int t = 0; t < C; ++t) {
                    float valid = (t >= last_rst) ? 1.0f : 0.0f;
                    memcpy(kc_h.data() + t * Dh, lst.bk.data() + (t * H + h) * Dh, (size_t)Dh * sizeof(float));
                    memcpy(vc_h.data() + t * Dh, lst.bv.data() + (t * H + h) * Dh, (size_t)Dh * sizeof(float));
                    lrc_h[t] = lst.blr[t * H + h] * valid;
                    wd_sum  += lst.bwd[t * H + h] * valid;
                    mom_sum += lst.bmom[t * H + h] * valid;
                    v_cnt   += valid;
                }
                float inv_v = 1.0f / std::max(1.0f, v_cnt);
                ttt_mlp_update_head(
                    kc_h.data(), vc_h.data(), lrc_h.data(),
                    wd_sum * inv_v, mom_sum * inv_v,
                    lst.W1.data() + h * Dh * Dm, lst.W2.data() + h * Dm * Dh,
                    lst.M1.data() + h * Dh * Dm, lst.M2.data() + h * Dm * Dh,
                    blk.W1_init + h * Dh * Dm, blk.W2_init + h * Dm * Dh,
                    C, Dh, Dm
                );
            }
            lst.buf_len = 0;
        }

        std::vector<float> mix((size_t)H);
        if (is_titans) {
            linear_fwd(blk.mem_mix_proj, h1.data(), mix.data());
            for (int h = 0; h < H; ++h) mix[h] = sigmoidf(mix[h]);
        } else {
            for (int h = 0; h < H; ++h) mix[h] = sigmoidf(blk.mem_mix[h]);
        }
        for (int h = 0; h < H; ++h) {
            float m = mix[h];
            for (int j = 0; j < Dh; ++j) {
                int idx = h * Dh + j;
                y[idx] = (1.0f - m) * y_fast[idx] + m * y_mlp[idx];
            }
        }
    }

    /* Per-head RMSNorm + gate g * y + o_proj + Model-Level WSP patch + residual add */
    std::vector<float> yn((size_t)D), h_rec((size_t)D);
    for (int h = 0; h < H; ++h) {
        dicernn_rmsnorm(y.data() + h * Dh, blk.head_norm_w, yn.data() + h * Dh, Dh, 1e-6f);
    }
    for (int i = 0; i < D; ++i) yn[i] *= gp[i];
    linear_fwd(blk.o_proj, yn.data(), h_rec.data());
    if (wsp_active && lst.wsp.rank > 0) {
        wsp_add_lowrank(yn.data(), h_rec.data(), lst.wsp.U_o, lst.wsp.V_o, lst.wsp.rank, D);
    }
    if (wsp_record && lst.wsp.rank > 0 && (int)lst.wsp.prev_y_gated.size() == D) {
        memcpy(lst.wsp.prev_y_gated.data(), yn.data(), (size_t)D * sizeof(float));
    }
    for (int i = 0; i < D; ++i) x[i] += h_rec[i];

    /* Pre-Norm FFN (SwiGLU or DeepSeek-V3 SparseMoE) + Model-Level WSP + optional Layer-k Calc/VM Expert */
    std::vector<float> h2((size_t)D), delta((size_t)D, 0.0f);
    dicernn_rmsnorm(x, blk.norm2_w, h2.data(), D, hdr_.rms_norm_eps);

    if (blk.ffn_moe.enabled) {
        if (blk.ffn_moe.d_ff_shared > 0) {
            swiglu_fwd(blk.ffn_moe.shared_expert, h2.data(), delta.data());
        }
        const int E = blk.ffn_moe.n_experts;
        const int K = blk.ffn_moe.top_k;
        std::vector<float> scores((size_t)E), sel((size_t)E);
        linear_fwd(blk.ffn_moe.router, h2.data(), scores.data());
        for (int e = 0; e < E; ++e) {
            scores[e] = sigmoidf(scores[e]);
            sel[e] = scores[e] + (blk.ffn_moe.router_bias ? blk.ffn_moe.router_bias[e] : 0.0f);
        }
        std::vector<int> ord((size_t)E);
        std::iota(ord.begin(), ord.end(), 0);
        std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](int a, int b) { return sel[a] > sel[b]; });
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) wsum += scores[ord[k]];
        float inv_w = 1.0f / std::max(1e-6f, wsum);
        std::vector<float> ed((size_t)D);
        for (int k = 0; k < K; ++k) {
            int eid = ord[k];
            float wk = scores[eid] * inv_w;
            swiglu_fwd(blk.ffn_moe.experts[eid], h2.data(), ed.data());
            for (int i = 0; i < D; ++i) delta[i] += wk * ed[i];
        }
    } else {
        swiglu_fwd(blk.ffn_dense, h2.data(), delta.data());
    }

    if (wsp_active && lst.wsp.rank > 0) {
        wsp_add_lowrank(h2.data(), delta.data(), lst.wsp.U_f, lst.wsp.V_f, lst.wsp.rank, D);
    }
    if (wsp_record && lst.wsp.rank > 0 && (int)lst.wsp.prev_h2.size() == D) {
        memcpy(lst.wsp.prev_h2.data(), h2.data(), (size_t)D * sizeof(float));
    }

    if (blk.calc_expert || blk.vm_expert) {
        /* Exact RMS-equivariant expert injection against Pre-Norm Massive Activation spikes */
        std::vector<float> base_x((size_t)D);
        for (int i = 0; i < D; ++i) base_x[i] = x[i] + delta[i];
        float x_rms = dicernn_vec_rms(base_x.data(), D);
        float rms_scale = std::max(1.0f, std::min(8.0f, x_rms / 3.2f));

        std::vector<float> ed((size_t)D);
        if (blk.calc_expert) {
            blk.calc_expert->step(h2.data(), lst.calc, reset, ed.data(), trace_log);
            for (int i = 0; i < D; ++i) delta[i] += ed[i] * rms_scale;
        }
        if (blk.vm_expert) {
            blk.vm_expert->step(h2.data(), lst.vm, reset, ed.data(), trace_log);
            for (int i = 0; i < D; ++i) delta[i] += ed[i] * rms_scale;
        }
    }

    for (int i = 0; i < D; ++i) x[i] += delta[i];
}

void PureRnnModel::apply_loop_inject(float* x, const float* x_pre_norm, int loop_idx) const {
    const int D = (int)hdr_.d_model;
    int eidx = std::min(loop_idx, std::max(0, loop_step_rows_ - 1));
    const float* step_e = loop_step_emb_ + (size_t)eidx * (size_t)D;
    if (loop_idx == 0) {
        for (int i = 0; i < D; ++i) x[i] += step_e[i];
        return;
    }
    std::vector<float> xn((size_t)D);
    dicernn_rmsnorm(x, loop_state_norm_w_, xn.data(), D, hdr_.rms_norm_eps);
    if (hdr_.loop_inject_mode == DICERNN_LOOP_RESIDUAL && loop_inject_gate_.valid()) {
        std::vector<float> inp((size_t)D), g((size_t)D);
        for (int i = 0; i < D; ++i) inp[i] = xn[i] + step_e[i];
        linear_fwd(loop_inject_gate_, inp.data(), g.data());
        for (int i = 0; i < D; ++i) {
            float a = sigmoidf(g[i]);
            x[i] = x[i] + a * x_pre_norm[i] + step_e[i];
        }
    } else if (hdr_.loop_inject_mode == DICERNN_LOOP_GATED && loop_inject_gate_.valid()) {
        std::vector<float> g((size_t)D);
        linear_fwd(loop_inject_gate_, xn.data(), g.data());
        for (int i = 0; i < D; ++i) {
            float a = sigmoidf(g[i]);
            x[i] = (1.0f - a) * xn[i] + a * x_pre_norm[i] + step_e[i];
        }
    } else if (hdr_.loop_inject_mode == DICERNN_LOOP_ADAPTER && loop_adapter_.valid()) {
        std::vector<float> cat((size_t)(2 * D));
        memcpy(cat.data(),     xn.data(),  (size_t)D * sizeof(float));
        memcpy(cat.data() + D, x_pre_norm, (size_t)D * sizeof(float));
        linear_fwd(loop_adapter_, cat.data(), x);
        for (int i = 0; i < D; ++i) x[i] += step_e[i];
    } else {
        for (int i = 0; i < D; ++i) x[i] = xn[i] + step_e[i];
    }
}

void PureRnnModel::step(
    int32_t token_id,
    ModelState& st,
    float* logits_out,
    bool isolate_docs,
    std::vector<ExpertEvent>* trace_log,
    int num_loops
) const {
    const int D = (int)hdr_.d_model;
    const bool reset = isolate_docs && st.prev_eos;
    int32_t tid = std::max(0, std::min((int32_t)hdr_.vocab_size - 1, token_id));
    const bool is_ctrl_tok = (tid == hdr_.eos_id || tid == hdr_.im_start_id || tid == hdr_.im_end_id);

    /* Model-Level Live Self-WSP: observe exact next-token surprise & program low-rank patches (0 backprop!) */
    if (st.wsp.cfg.enabled && st.wsp.adapting) {
        if (reset || is_ctrl_tok) {
            st.wsp.has_prev = false;
        } else if (st.wsp.has_prev) {
            apply_wsp_online_update(tid, st);
        }
    }

    std::vector<float> x((size_t)D);
    if (tok_emb_dtype_ == DICERNN_DTYPE_F16) {
        dicernn_fp16_row_to_fp32(tok_emb_f16_ + (size_t)tid * (size_t)D, x.data(), D);
    } else {
        memcpy(x.data(), tok_emb_f32_ + (size_t)tid * (size_t)D, (size_t)D * sizeof(float));
    }

    const bool wsp_on    = st.wsp.cfg.enabled;
    const bool wsp_adapt = wsp_on && st.wsp.adapting;
    const int  a0        = st.wsp.active_start;

    std::vector<float> v_first;
    if (!is_looped_) {
        for (int i = 0; i < (int)hdr_.n_layers; ++i) {
            bool wa = wsp_on && (i >= a0);
            block_step(blocks_[i], st.layers[i], x.data(), v_first, reset, trace_log, wa, wa && wsp_adapt);
        }
    } else {
        int R = (num_loops > 0) ? num_loops : (int)hdr_.loop_iters;
        int slot = 0;
        for (int i = 0; i < p_end_; ++i) {
            bool wa = wsp_on && (slot >= a0);
            block_step(blocks_[i], st.layers[slot], x.data(), v_first, reset, trace_log, wa, wa && wsp_adapt);
            ++slot;
        }
        std::vector<float> x_pre_norm((size_t)D);
        if (hdr_.loop_inject_mode != DICERNN_LOOP_NONE) {
            dicernn_rmsnorm(x.data(), loop_pre_norm_w_, x_pre_norm.data(), D, hdr_.rms_norm_eps);
        }
        for (int r = 0; r < R; ++r) {
            apply_loop_inject(x.data(), x_pre_norm.data(), r);
            for (int i = p_end_; i < c_start_; ++i) {
                bool wa = wsp_on && (slot >= a0);
                block_step(blocks_[i], st.layers[slot], x.data(), v_first, reset, trace_log, wa, wa && wsp_adapt);
                ++slot;
            }
        }
        for (int i = c_start_; i < (int)hdr_.n_layers; ++i) {
            bool wa = wsp_on && (slot >= a0);
            block_step(blocks_[i], st.layers[slot], x.data(), v_first, reset, trace_log, wa, wa && wsp_adapt);
            ++slot;
        }
    }

    st.prev_eos = (tid == hdr_.eos_id);

    const bool wsp_cal_only = wsp_adapt && (st.wsp.cfg.surprise_threshold >= 1e8f);
    const bool need_h_norm  = (logits_out != nullptr) || wsp_adapt;
    const bool need_lm_head = (logits_out != nullptr) || (wsp_adapt && !wsp_cal_only);

    if (need_h_norm) {
        std::vector<float> h_norm((size_t)D);
        dicernn_rmsnorm(x.data(), norm_f_w_, h_norm.data(), D, hdr_.rms_norm_eps);
        if (wsp_adapt) {
            st.wsp.prev_h_norm = h_norm;
        }

        if (need_lm_head) {
            std::vector<float> h_eff = h_norm;
            if (wsp_on && st.wsp.cfg.rank > 0) {
                wsp_add_lowrank(h_norm.data(), h_eff.data(), st.wsp.U_out, st.wsp.V_out, st.wsp.cfg.rank, D);
            }

            const int V = (int)hdr_.vocab_size;
            float* target_logits = logits_out;
            if (!target_logits) {
                if ((int)st.wsp.prev_logits.size() != V) st.wsp.prev_logits.resize((size_t)V);
                target_logits = st.wsp.prev_logits.data();
            }
            linear_fwd(lm_head_, h_eff.data(), target_logits);

            /* Apply sparse O(1) retention-orthogonal lm_head token-row patches against base h_norm */
            if (wsp_on) {
                for (const auto& sl : st.wsp.lm_slots) {
                    if (sl.token_id >= 0 && sl.token_id < V) {
                        target_logits[sl.token_id] += wsp_dot(sl.delta.data(), h_norm.data(), D);
                    }
                }
            }

            if (wsp_adapt && !wsp_cal_only && !is_ctrl_tok) {
                if (logits_out) {
                    if ((int)st.wsp.prev_logits.size() != V) st.wsp.prev_logits.resize((size_t)V);
                    memcpy(st.wsp.prev_logits.data(), logits_out, (size_t)V * sizeof(float));
                }
                float mx = target_logits[0];
                for (int v = 1; v < V; ++v) if (target_logits[v] > mx) mx = target_logits[v];
                double sum_e = 0.0;
                float   top_z[ModelWspState::TOP_K];
                int32_t top_i[ModelWspState::TOP_K];
                for (int k = 0; k < ModelWspState::TOP_K; ++k) { top_z[k] = -1e30f; top_i[k] = -1; }
                float min_top = -1e30f;
                for (int v = 0; v < V; ++v) {
                    float zv = target_logits[v];
                    sum_e += (double)expf(zv - mx);
                    if (zv > min_top) {
                        int pos = ModelWspState::TOP_K - 1;
                        while (pos > 0 && zv > top_z[pos - 1]) {
                            top_z[pos] = top_z[pos - 1];
                            top_i[pos] = top_i[pos - 1];
                            --pos;
                        }
                        top_z[pos] = zv;
                        top_i[pos] = v;
                        min_top = top_z[ModelWspState::TOP_K - 1];
                    }
                }
                float lse = mx + (float)log(std::max(1e-30, sum_e));
                st.wsp.prev_max_logit = mx;
                st.wsp.prev_lse       = lse;
                for (int k = 0; k < ModelWspState::TOP_K; ++k) {
                    st.wsp.prev_top_ids[k]   = top_i[k];
                    st.wsp.prev_top_probs[k] = (top_i[k] >= 0) ? expf(top_z[k] - lse) : 0.0f;
                }
                st.wsp.has_prev = true;
            } else if (wsp_adapt && is_ctrl_tok) {
                st.wsp.has_prev = false;
            }
        }
    }
}

int32_t PureRnnModel::sample(
    const float* logits,
    const std::vector<int32_t>& recent_gen_tokens,
    const SampleParams& params,
    std::mt19937& rng,
    bool force_greedy
) const {
    const int V = (int)hdr_.vocab_size;
    std::vector<float> scores(logits, logits + V);

    if (!recent_gen_tokens.empty() && (params.repetition_penalty != 1.0f || params.presence_penalty != 0.0f)) {
        /* Last 64 generated tokens only (never prompt/history) */
        size_t start = (recent_gen_tokens.size() > 64) ? (recent_gen_tokens.size() - 64) : 0;
        std::vector<int32_t> uniq(recent_gen_tokens.begin() + start, recent_gen_tokens.end());
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        for (int32_t tid : uniq) {
            if (tid < 0 || tid >= V) continue;
            if (params.repetition_penalty != 1.0f) {
                scores[tid] = (scores[tid] > 0.0f)
                    ? (scores[tid] / params.repetition_penalty)
                    : (scores[tid] * params.repetition_penalty);
            }
            if (params.presence_penalty != 0.0f) {
                scores[tid] -= params.presence_penalty;
            }
        }
    }

    int32_t greedy_pick = 0;
    float mx = scores[0];
    for (int i = 1; i < V; ++i) {
        if (scores[i] > mx) { mx = scores[i]; greedy_pick = i; }
    }
    if (force_greedy || params.temperature <= 0.0f) return greedy_pick;

    float t_eff = params.temperature;
    if (params.adaptive_temp) {
        /* Softmax + top2 + entropy */
        double sum = 0.0;
        std::vector<float> p_raw((size_t)V);
        for (int i = 0; i < V; ++i) {
            float e = expf(scores[i] - mx);
            p_raw[i] = e;
            sum += (double)e;
        }
        float inv = (float)(1.0 / std::max(1e-30, sum));
        float p1 = 0.0f, p2 = 0.0f;
        double ent = 0.0;
        for (int i = 0; i < V; ++i) {
            float p = p_raw[i] * inv;
            if (p > p1) { p2 = p1; p1 = p; }
            else if (p > p2) { p2 = p; }
            if (p > 1e-12f) ent -= (double)p * log((double)p);
        }

        bool lock = (p1 >= params.greedy_conf) ||
                    (p1 >= params.greedy_ratio * p2) ||
                    ((float)ent <= params.greedy_entropy) ||
                    (tok_.digit_token_ids().count(greedy_pick) > 0);
        if (lock) return greedy_pick;

        float t_scale = std::max(0.25f, std::min(1.0f, ((float)ent - 0.50f) / 2.00f));
        t_eff = std::max(1e-4f, params.temperature * t_scale);
    }

    /* Temperature-scaled softmax + min_p + top_p */
    float inv_t = 1.0f / t_eff;
    double sum = 0.0;
    std::vector<float> probs((size_t)V);
    for (int i = 0; i < V; ++i) {
        float e = expf((scores[i] - mx) * inv_t);
        probs[i] = e;
        sum += (double)e;
    }
    float inv_s = (float)(1.0 / std::max(1e-30, sum));
    float p_max = 0.0f;
    for (int i = 0; i < V; ++i) {
        probs[i] *= inv_s;
        if (probs[i] > p_max) p_max = probs[i];
    }

    float min_thresh = (params.min_p > 0.0f) ? (params.min_p * p_max) : 0.0f;
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(256);
    for (int i = 0; i < V; ++i) {
        if (probs[i] >= min_thresh && probs[i] > 0.0f) {
            cand.emplace_back(probs[i], i);
        }
    }
    if (cand.empty()) return greedy_pick;
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    double cum = 0.0;
    size_t keep = cand.size();
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        for (size_t i = 0; i < cand.size(); ++i) {
            if (cum > (double)params.top_p && i > 0) {
                keep = i;
                break;
            }
            cum += cand[i].first;
        }
    } else {
        for (const auto& kv : cand) cum += kv.first;
    }

    double tot = 0.0;
    for (size_t i = 0; i < keep; ++i) tot += cand[i].first;
    std::uniform_real_distribution<double> uni(0.0, tot);
    double u = uni(rng);
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += cand[i].first;
        if (u <= acc) return cand[i].second;
    }
    return cand[keep - 1].second;
}

std::string PureRnnModel::format_prompt(const std::string& prompt, const std::string& mode, const std::vector<ChatMsg>& messages) const {
    if (mode != "chat") return prompt;
    std::vector<ChatMsg> msgs;
    for (const auto& m : messages) {
        if ((m.role == "user" || m.role == "assistant" || m.role == "system") && !m.content.empty()) {
            msgs.push_back(m);
        }
    }
    if (msgs.empty()) msgs.push_back(ChatMsg{"user", prompt});

    if (hdr_.chat_format == DICERNN_CHAT_CHATML) {
        std::string out;
        for (const auto& m : msgs) {
            out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        }
        out += "<|im_start|>assistant\n";
        return out;
    }
    if (prompt.find("### Instruction:") != std::string::npos) return prompt;
    std::string out;
    for (size_t i = 0; i + 1 < msgs.size(); ++i) {
        out += (msgs[i].role == "user" ? "### Instruction:\n" : "### Response:\n");
        out += msgs[i].content + "\n\n";
    }
    out += "### Instruction:\n" + msgs.back().content + "\n\n### Response:\n";
    return out;
}

bool PureRnnModel::is_stop_token(int32_t tid) const {
    for (uint32_t i = 0; i < hdr_.n_stop_ids && i < 8; ++i) {
        if (hdr_.stop_ids[i] == tid) return true;
    }
    return tid == hdr_.eos_id;
}

} // namespace dicernn
