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

} // namespace

PureRnnModel::PureRnnModel() = default;
PureRnnModel::~PureRnnModel() { unload(); }

void PureRnnModel::unload() {
    blocks_.clear();
    tensor_dir_.clear();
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

    /* Looped depth metadata */
    is_looped_ = (hdr_.loop_iters > 1);
    p_end_   = is_looped_ ? (int)hdr_.loop_prelude_layers : 0;
    c_start_ = is_looped_ ? (int)(hdr_.n_layers - hdr_.loop_coda_layers) : (int)hdr_.n_layers;
    if (is_looped_) {
        const auto* se = find_entry("loop_step_emb.weight");
        if (se) { loop_step_emb_ = (const float*)(mmap_base_ + se->data_offset); loop_step_rows_ = (int)se->shape[0]; }
        loop_state_norm_w_ = get_f32("loop_state_norm.weight", false);
        loop_pre_norm_w_   = get_f32("loop_pre_norm.weight", false);
        if (hdr_.loop_inject_mode == DICERNN_LOOP_GATED)   loop_inject_gate_ = get_linear("loop_inject_gate", false);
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
    return st;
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
    std::vector<ExpertEvent>* trace_log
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
    dicernn_silu_inplace(gp.data(), D);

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

    /* Per-head RMSNorm + gate g * y + o_proj + residual add */
    std::vector<float> yn((size_t)D), h_rec((size_t)D);
    for (int h = 0; h < H; ++h) {
        dicernn_rmsnorm(y.data() + h * Dh, blk.head_norm_w, yn.data() + h * Dh, Dh, 1e-6f);
    }
    for (int i = 0; i < D; ++i) yn[i] *= gp[i];
    linear_fwd(blk.o_proj, yn.data(), h_rec.data());
    for (int i = 0; i < D; ++i) x[i] += h_rec[i];

    /* Pre-Norm FFN (SwiGLU or DeepSeek-V3 SparseMoE) + optional Layer-k CalcExpert & VMExpert */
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
    if (hdr_.loop_inject_mode == DICERNN_LOOP_GATED && loop_inject_gate_.valid()) {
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

    std::vector<float> x((size_t)D);
    if (tok_emb_dtype_ == DICERNN_DTYPE_F16) {
        dicernn_fp16_row_to_fp32(tok_emb_f16_ + (size_t)tid * (size_t)D, x.data(), D);
    } else {
        memcpy(x.data(), tok_emb_f32_ + (size_t)tid * (size_t)D, (size_t)D * sizeof(float));
    }

    std::vector<float> v_first;
    if (!is_looped_) {
        for (int i = 0; i < (int)hdr_.n_layers; ++i) {
            block_step(blocks_[i], st.layers[i], x.data(), v_first, reset, trace_log);
        }
    } else {
        int R = (num_loops > 0) ? num_loops : (int)hdr_.loop_iters;
        int slot = 0;
        for (int i = 0; i < p_end_; ++i) {
            block_step(blocks_[i], st.layers[slot++], x.data(), v_first, reset, trace_log);
        }
        std::vector<float> x_pre_norm((size_t)D);
        if (hdr_.loop_inject_mode != DICERNN_LOOP_NONE) {
            dicernn_rmsnorm(x.data(), loop_pre_norm_w_, x_pre_norm.data(), D, hdr_.rms_norm_eps);
        }
        for (int r = 0; r < R; ++r) {
            apply_loop_inject(x.data(), x_pre_norm.data(), r);
            for (int i = p_end_; i < c_start_; ++i) {
                block_step(blocks_[i], st.layers[slot++], x.data(), v_first, reset, trace_log);
            }
        }
        for (int i = c_start_; i < (int)hdr_.n_layers; ++i) {
            block_step(blocks_[i], st.layers[slot++], x.data(), v_first, reset, trace_log);
        }
    }

    st.prev_eos = (tid == hdr_.eos_id);

    if (logits_out) {
        std::vector<float> h_norm((size_t)D);
        dicernn_rmsnorm(x.data(), norm_f_w_, h_norm.data(), D, hdr_.rms_norm_eps);
        linear_fwd(lm_head_, h_norm.data(), logits_out);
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
