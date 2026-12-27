#include "dicernn/pulse_rnn.hpp"
#include "dicernn/ops.h"
#include "threadpool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>

namespace dicernn {

const char* arch_name(TokenizerFreeArch a) {
    switch (a) {
        case ARCH_FLAT_BYTE:   return "FlatByte-RNN (MambaByte-style)";
        case ARCH_FIXED_PATCH: return "FixedPatch-RNN (MegaByte-style P=4)";
        case ARCH_HNET_COSINE: return "HNet-Cosine-RNN (H-Net-style)";
        case ARCH_BLT_ENTROPY: return "BLT-Entropy-RNN (BLT-style)";
        case ARCH_PULSE_RNN:   return "PulseRNN (PC-HRNN Discovered)";
        default:               return "Unknown";
    }
}

namespace {

inline float sigmoidf(float x) {
    if (x < -40.0f) return 0.0f;
    if (x >  40.0f) return 1.0f;
    return 1.0f / (1.0f + expf(-x));
}

inline float siluf(float x) {
    if (x < -40.0f) return 0.0f;
    if (x >  40.0f) return x;
    return x / (1.0f + expf(-x));
}

inline float silu_deriv(float x) {
    float s = sigmoidf(x);
    return s * (1.0f + x * (1.0f - s));
}

/* Deterministic FNV-1a causal rolling byte n-gram hash (0 tokenizer, 0 vocab!) */
inline uint32_t hash_ngram2(uint8_t b1, uint8_t b0, int buckets) {
    uint32_t h = 2166136261u;
    h = (h ^ b1) * 16777619u;
    h = (h ^ b0) * 16777619u;
    return (h ^ (h >> 13)) % (uint32_t)buckets;
}

inline uint32_t hash_ngram3(uint8_t b2, uint8_t b1, uint8_t b0, int buckets) {
    uint32_t h = 2166136261u;
    h = (h ^ b2) * 16777619u;
    h = (h ^ b1) * 16777619u;
    h = (h ^ b0) * 16777619u;
    return (h ^ (h >> 15)) % (uint32_t)buckets;
}

inline uint32_t hash_ngram4(uint8_t b3, uint8_t b2, uint8_t b1, uint8_t b0, int buckets) {
    uint32_t h = 2166136261u;
    h = (h ^ b3) * 16777619u;
    h = (h ^ b2) * 16777619u;
    h = (h ^ b1) * 16777619u;
    h = (h ^ b0) * 16777619u;
    return (h ^ (h >> 16)) % (uint32_t)buckets;
}

void init_param_normal(PulseParam& p, const std::string& name, int rows, int cols,
                       float std_val, bool decay, std::mt19937& rng, std::vector<PulseParam*>& reg) {
    p.name  = name;
    p.rows  = rows;
    p.cols  = cols;
    p.decay = decay;
    size_t n = (size_t)rows * (size_t)cols;
    p.data.resize(n);
    p.grad.assign(n, 0.0f);
    p.m.assign(n, 0.0f);
    p.v.assign(n, 0.0f);
    if (std_val > 0.0f) {
        std::normal_distribution<float> nd(0.0f, std_val);
        for (float& x : p.data) x = nd(rng);
    } else {
        std::fill(p.data.begin(), p.data.end(), 0.0f);
    }
    reg.push_back(&p);
}

void init_param_const(PulseParam& p, const std::string& name, int rows, int cols,
                      float val, bool decay, std::vector<PulseParam*>& reg) {
    p.name  = name;
    p.rows  = rows;
    p.cols  = cols;
    p.decay = decay;
    size_t n = (size_t)rows * (size_t)cols;
    p.data.assign(n, val);
    p.grad.assign(n, 0.0f);
    p.m.assign(n, 0.0f);
    p.v.assign(n, 0.0f);
    reg.push_back(&p);
}

void init_linear(PulseLinear& lin, const std::string& prefix, int out_dim, int in_dim,
                 bool has_bias, float scale_mult, float bias_init,
                 std::mt19937& rng, std::vector<PulseParam*>& reg) {
    lin.in_dim   = in_dim;
    lin.out_dim  = out_dim;
    lin.has_bias = has_bias;
    float std_v  = scale_mult / sqrtf((float)std::max(1, in_dim));
    init_param_normal(lin.weight, prefix + ".weight", out_dim, in_dim, std_v, true, rng, reg);
    if (has_bias) {
        init_param_const(lin.bias, prefix + ".bias", out_dim, 1, bias_init, false, reg);
    }
}

void linear_fwd_mat(const PulseLinear& lin, const float* x, float* y, int N, ThreadPool& pool) {
    if (N <= 0) return;
    const int O = lin.out_dim;
    const int I = lin.in_dim;
    pool.parallel_for_rows(N, [&](int r0, int r1) {
        dicernn_gemm_f32_rows(x, lin.weight.data.data(), y, N, O, I, 0, 1, 0, r0, r1);
        if (lin.has_bias) {
            const float* b = lin.bias.data.data();
            for (int n = r0; n < r1; ++n) {
                float* yn = y + (size_t)n * (size_t)O;
                for (int o = 0; o < O; ++o) yn[o] += b[o];
            }
        }
    });
}

void linear_bwd_mat(PulseLinear& lin, const float* x, const float* dy, float* dx,
                    int N, bool accum_dx, ThreadPool& pool) {
    if (N <= 0) return;
    const int O = lin.out_dim;
    const int I = lin.in_dim;
    if (dx) {
        pool.parallel_for_rows(N, [&](int r0, int r1) {
            dicernn_gemm_f32_rows(dy, lin.weight.data.data(), dx, N, I, O, 0, 0, accum_dx ? 1 : 0, r0, r1);
        });
    }
    pool.parallel_for_rows(O, [&](int r0, int r1) {
        dicernn_gemm_f32_rows(dy, x, lin.weight.grad.data(), O, I, N, 1, 0, 1, r0, r1);
        if (lin.has_bias) {
            float* db = lin.bias.grad.data();
            for (int o = r0; o < r1; ++o) {
                double s = 0.0;
                for (int n = 0; n < N; ++n) s += (double)dy[(size_t)n * (size_t)O + (size_t)o];
                db[o] += (float)s;
            }
        }
    });
}

void linear_fwd_vec(const PulseLinear& lin, const float* x, float* y) {
    dicernn_gemv_f32_rows(x, lin.weight.data.data(), lin.has_bias ? lin.bias.data.data() : nullptr,
                          y, lin.in_dim, 0, lin.out_dim);
}

void rmsnorm_fwd_batch(const float* x, const float* w, float* y, float* rstd, int N, int D, float eps) {
    for (int n = 0; n < N; ++n) {
        const float* xn = x + (size_t)n * (size_t)D;
        float* yn = y + (size_t)n * (size_t)D;
        double ss = 0.0;
        for (int d = 0; d < D; ++d) ss += (double)xn[d] * (double)xn[d];
        float r = 1.0f / sqrtf((float)(ss / (double)D) + eps);
        if (rstd) rstd[n] = r;
        for (int d = 0; d < D; ++d) yn[d] = xn[d] * r * w[d];
    }
}

void rmsnorm_bwd_batch(const float* x, const float* w, const float* rstd,
                       const float* dy, float* dx, float* dw, int N, int D, bool accum_dx) {
    for (int n = 0; n < N; ++n) {
        const float* xn  = x  + (size_t)n * (size_t)D;
        const float* dyn = dy + (size_t)n * (size_t)D;
        float* dxn       = dx + (size_t)n * (size_t)D;
        float r = rstd[n];
        double dot = 0.0;
        for (int d = 0; d < D; ++d) {
            float u = dyn[d] * w[d];
            dot += (double)u * (double)xn[d];
            dw[d] += dyn[d] * xn[d] * r;
        }
        float c = (float)(dot / (double)D) * r * r;
        if (accum_dx) {
            for (int d = 0; d < D; ++d) dxn[d] += r * (dyn[d] * w[d] - xn[d] * c);
        } else {
            for (int d = 0; d < D; ++d) dxn[d] = r * (dyn[d] * w[d] - xn[d] * c);
        }
    }
}

void conv1d_fwd_packed(const float* x, const float* w, const float* b, float* y,
                       const std::vector<int>& seg_offs, int D, int k) {
    const int B = (int)seg_offs.size() - 1;
    for (int bi = 0; bi < B; ++bi) {
        int s0 = seg_offs[bi], s1 = seg_offs[bi + 1];
        int L = s1 - s0;
        for (int t = 0; t < L; ++t) {
            float* yt = y + (size_t)(s0 + t) * (size_t)D;
            for (int d = 0; d < D; ++d) {
                const float* wd = w + (size_t)d * (size_t)k;
                float acc = b[d];
                for (int j = 0; j < k; ++j) {
                    int st = t - (k - 1 - j);
                    if (st >= 0) acc += x[(size_t)(s0 + st) * (size_t)D + (size_t)d] * wd[j];
                }
                yt[d] = acc;
            }
        }
    }
}

void conv1d_bwd_packed(const float* x, const float* w, const float* dy,
                       float* dx, float* dw, float* db,
                       const std::vector<int>& seg_offs, int D, int k) {
    const int B = (int)seg_offs.size() - 1;
    for (int bi = 0; bi < B; ++bi) {
        int s0 = seg_offs[bi], s1 = seg_offs[bi + 1];
        int L = s1 - s0;
        for (int t = 0; t < L; ++t) {
            const float* dyt = dy + (size_t)(s0 + t) * (size_t)D;
            for (int d = 0; d < D; ++d) {
                float g = dyt[d];
                db[d] += g;
                const float* wd = w + (size_t)d * (size_t)k;
                float* dwd = dw + (size_t)d * (size_t)k;
                for (int j = 0; j < k; ++j) {
                    int st = t - (k - 1 - j);
                    if (st >= 0) {
                        size_t src = (size_t)(s0 + st) * (size_t)D + (size_t)d;
                        dwd[j]  += g * x[src];
                        dx[src] += g * wd[j];
                    }
                }
            }
        }
    }
}

void conv1d_step_vec(const float* x, const float* w, const float* b,
                     std::vector<float>& hist, float* y, int D, int k) {
    int km1 = k - 1;
    for (int d = 0; d < D; ++d) {
        float* hd = hist.data() + (size_t)d * (size_t)km1;
        const float* wd = w + (size_t)d * (size_t)k;
        float acc = b[d];
        for (int t = 0; t < km1; ++t) acc += hd[t] * wd[t];
        acc += x[d] * wd[km1];
        y[d] = acc;
        for (int t = 0; t + 1 < km1; ++t) hd[t] = hd[t + 1];
        if (km1 > 0) hd[km1 - 1] = x[d];
    }
}

/* Exact cross-entropy loss + gradient on [N, 256] logits with targets y[N] */
double cross_entropy_256(const float* logits, const uint8_t* targets, int N,
                         float loss_scale, float* dlogits, int* correct_out = nullptr) {
    double sum_nll = 0.0;
    int correct = 0;
    float inv_n = loss_scale / (float)std::max(1, N);
    for (int n = 0; n < N; ++n) {
        const float* z = logits + (size_t)n * 256u;
        float mx = z[0];
        int argmax = 0;
        for (int v = 1; v < 256; ++v) {
            if (z[v] > mx) { mx = z[v]; argmax = v; }
        }
        if (argmax == (int)targets[n]) ++correct;
        double se = 0.0;
        double probs[256];
        for (int v = 0; v < 256; ++v) {
            double e = exp((double)z[v] - (double)mx);
            probs[v] = e;
            se += e;
        }
        double lse = (double)mx + log(std::max(1e-30, se));
        sum_nll += lse - (double)z[targets[n]];
        if (dlogits) {
            double inv_se = 1.0 / std::max(1e-30, se);
            float* dz = dlogits + (size_t)n * 256u;
            for (int v = 0; v < 256; ++v) dz[v] += (float)(probs[v] * inv_se) * inv_n;
            dz[targets[n]] -= inv_n;
        }
    }
    if (correct_out) *correct_out = correct;
    return sum_nll / (double)std::max(1, N);
}

} // namespace

/* ============================================================================
 * PulseGenDeltaBlock — Packed Variable-Length GenDeltaVFirst Forward & BPTT
 * ============================================================================ */

void PulseGenDeltaBlock::init(int d_model, int n_heads, int d_ff, int conv_k, float eps,
                              std::mt19937& rng, std::vector<PulseParam*>& reg, const std::string& prefix) {
    D = d_model;
    H = n_heads;
    Dh = D / H;
    F = d_ff;
    gr = std::max(16, D / 4);
    k = conv_k;
    rms_eps = eps;

    init_param_const(norm1_w,     prefix + ".norm1.weight",      D,  1, 1.0f, false, reg);
    init_param_const(norm2_w,     prefix + ".norm2.weight",      D,  1, 1.0f, false, reg);
    init_param_const(head_norm_w, prefix + ".head_norm.weight",  Dh, 1, 1.0f, false, reg);
    init_param_const(a_scale,     prefix + ".a_scale",           D,  1, 0.2f, false, reg);

    init_linear(q_proj, prefix + ".q_proj", D, D, false, 1.0f, 0.0f, rng, reg);
    init_linear(k_proj, prefix + ".k_proj", D, D, false, 1.0f, 0.0f, rng, reg);
    init_linear(a_proj, prefix + ".a_proj", D, D, false, 1.0f, 0.0f, rng, reg);
    init_linear(v_proj, prefix + ".v_proj", D, D, false, 1.0f, 0.0f, rng, reg);
    init_linear(g_proj, prefix + ".g_proj", D, D, false, 1.0f, 0.0f, rng, reg);
    init_linear(o_proj, prefix + ".o_proj", D, D, false, 0.5f, 0.0f, rng, reg);

    float cs = 0.25f / sqrtf((float)k);
    init_param_normal(conv_q_w, prefix + ".conv_q.w", D, k, cs, true,  rng, reg);
    init_param_const (conv_q_b, prefix + ".conv_q.b", D, 1, 0.0f, false, reg);
    init_param_normal(conv_k_w, prefix + ".conv_k.w", D, k, cs, true,  rng, reg);
    init_param_const (conv_k_b, prefix + ".conv_k.b", D, 1, 0.0f, false, reg);
    init_param_normal(conv_a_w, prefix + ".conv_a.w", D, k, cs, true,  rng, reg);
    init_param_const (conv_a_b, prefix + ".conv_a.b", D, 1, 0.0f, false, reg);
    init_param_normal(conv_v_w, prefix + ".conv_v.w", D, k, cs, true,  rng, reg);
    init_param_const (conv_v_b, prefix + ".conv_v.b", D, 1, 0.0f, false, reg);
    /* Bias conv last tap toward identity for smooth early gradient flow */
    for (int d = 0; d < D; ++d) {
        conv_q_w.data[(size_t)d * k + (k - 1)] += 0.8f;
        conv_k_w.data[(size_t)d * k + (k - 1)] += 0.8f;
        conv_a_w.data[(size_t)d * k + (k - 1)] += 0.8f;
        conv_v_w.data[(size_t)d * k + (k - 1)] += 0.8f;
    }

    init_linear(gamma_down,  prefix + ".gamma_down",  gr, D, false, 1.0f, 0.0f, rng, reg);
    init_linear(gamma_up,    prefix + ".gamma_up",    D,  gr, true, 0.5f, 2.0f, rng, reg);
    init_linear(beta_e_proj, prefix + ".beta_e_proj", H,  D,  true, 0.5f, -1.0f, rng, reg);
    init_linear(beta_w_proj, prefix + ".beta_w_proj", H,  D,  true, 0.5f, -0.5f, rng, reg);

    init_linear(w_gate_up, prefix + ".ffn.w_gate_up", 2 * F, D, false, 1.0f, 0.0f, rng, reg);
    init_linear(w_down,    prefix + ".ffn.w_down",    D,     F, false, 0.5f, 0.0f, rng, reg);
}

void PulseGenDeltaBlock::forward(const float* x_in, const std::vector<int>& seg_offs,
                                 float* x_out, Cache* cache, ThreadPool& pool) const {
    const int N = seg_offs.back();
    const int B = (int)seg_offs.size() - 1;
    if (N == 0) return;

    Cache local_c;
    Cache& c = cache ? *cache : local_c;
    c.N = N;
    c.seg_offs = seg_offs;
    if (cache) c.x_in.assign(x_in, x_in + (size_t)N * (size_t)D);

    c.h1.resize((size_t)N * D);
    c.h1_rstd.resize((size_t)N);
    rmsnorm_fwd_batch(x_in, norm1_w.data.data(), c.h1.data(), c.h1_rstd.data(), N, D, rms_eps);

    c.qp.resize((size_t)N * D); c.kp.resize((size_t)N * D);
    c.ap.resize((size_t)N * D); c.vp.resize((size_t)N * D);
    c.gp.resize((size_t)N * D);
    linear_fwd_mat(q_proj, c.h1.data(), c.qp.data(), N, pool);
    linear_fwd_mat(k_proj, c.h1.data(), c.kp.data(), N, pool);
    linear_fwd_mat(a_proj, c.h1.data(), c.ap.data(), N, pool);
    linear_fwd_mat(v_proj, c.h1.data(), c.vp.data(), N, pool);
    linear_fwd_mat(g_proj, c.h1.data(), c.gp.data(), N, pool);

    c.qc_pre.resize((size_t)N * D); c.kc_pre.resize((size_t)N * D);
    c.ac_pre.resize((size_t)N * D); c.vc_pre.resize((size_t)N * D);
    conv1d_fwd_packed(c.qp.data(), conv_q_w.data.data(), conv_q_b.data.data(), c.qc_pre.data(), seg_offs, D, k);
    conv1d_fwd_packed(c.kp.data(), conv_k_w.data.data(), conv_k_b.data.data(), c.kc_pre.data(), seg_offs, D, k);
    conv1d_fwd_packed(c.ap.data(), conv_a_w.data.data(), conv_a_b.data.data(), c.ac_pre.data(), seg_offs, D, k);
    conv1d_fwd_packed(c.vp.data(), conv_v_w.data.data(), conv_v_b.data.data(), c.vc_pre.data(), seg_offs, D, k);

    c.qc_silu.resize((size_t)N * D); c.kc_silu.resize((size_t)N * D);
    c.ac_silu.resize((size_t)N * D); c.vc_silu.resize((size_t)N * D);
    c.gp_silu.resize((size_t)N * D);
    c.a_raw.resize((size_t)N * D);
    for (int n = 0; n < N; ++n) {
        size_t off = (size_t)n * D;
        for (int d = 0; d < D; ++d) {
            c.qc_silu[off + d] = siluf(c.qc_pre[off + d]);
            c.kc_silu[off + d] = siluf(c.kc_pre[off + d]);
            c.ac_silu[off + d] = siluf(c.ac_pre[off + d]);
            c.vc_silu[off + d] = siluf(c.vc_pre[off + d]);
            c.gp_silu[off + d] = siluf(c.gp[off + d]);
            c.a_raw[off + d]   = c.kc_silu[off + d] + a_scale.data[d] * c.ac_silu[off + d];
        }
    }

    c.q_hat.resize((size_t)N * D); c.k_hat.resize((size_t)N * D); c.a_hat.resize((size_t)N * D);
    c.q_invn.resize((size_t)N * H); c.k_invn.resize((size_t)N * H); c.a_invn.resize((size_t)N * H);
    auto l2norm_heads = [&](const std::vector<float>& src, std::vector<float>& dst, std::vector<float>& invn) {
        for (int n = 0; n < N; ++n) {
            for (int h = 0; h < H; ++h) {
                const float* s = src.data() + (size_t)n * D + (size_t)h * Dh;
                float* d = dst.data() + (size_t)n * D + (size_t)h * Dh;
                double ss = 0.0;
                for (int i = 0; i < Dh; ++i) ss += (double)s[i] * (double)s[i];
                float in = 1.0f / sqrtf((float)ss + 1e-6f);
                invn[(size_t)n * H + h] = in;
                for (int i = 0; i < Dh; ++i) d[i] = s[i] * in;
            }
        }
    };
    l2norm_heads(c.qc_silu, c.q_hat, c.q_invn);
    l2norm_heads(c.kc_silu, c.k_hat, c.k_invn);
    l2norm_heads(c.a_raw,   c.a_hat, c.a_invn);

    c.gd_pre.resize((size_t)N * gr); c.gd_silu.resize((size_t)N * gr);
    c.gamma_pre.resize((size_t)N * D); c.gamma.resize((size_t)N * D);
    c.be_pre.resize((size_t)N * H); c.be.resize((size_t)N * H);
    c.bw_pre.resize((size_t)N * H); c.bw.resize((size_t)N * H);
    linear_fwd_mat(gamma_down, c.h1.data(), c.gd_pre.data(), N, pool);
    for (size_t i = 0; i < c.gd_pre.size(); ++i) c.gd_silu[i] = siluf(c.gd_pre[i]);
    linear_fwd_mat(gamma_up, c.gd_silu.data(), c.gamma_pre.data(), N, pool);
    for (size_t i = 0; i < c.gamma_pre.size(); ++i) c.gamma[i] = sigmoidf(c.gamma_pre[i]);
    linear_fwd_mat(beta_e_proj, c.h1.data(), c.be_pre.data(), N, pool);
    linear_fwd_mat(beta_w_proj, c.h1.data(), c.bw_pre.data(), N, pool);
    for (size_t i = 0; i < c.be_pre.size(); ++i) {
        c.be[i] = 2.0f * sigmoidf(c.be_pre[i]);
        c.bw[i] = 2.0f * sigmoidf(c.bw_pre[i]);
    }

    /* Packed per-segment GenDeltaVFirst recurrence (L1-hot per head!) */
    c.y_rec.assign((size_t)N * D, 0.0f);
    if (cache) c.S_hist.assign((size_t)N * H * Dh * Dh, 0.0f);

    pool.parallel_for_rows(B * H, [&](int bh0, int bh1) {
        std::vector<float> S((size_t)Dh * Dh);
        for (int bh = bh0; bh < bh1; ++bh) {
            int bi = bh / H;
            int h  = bh % H;
            int s0 = c.seg_offs[bi], s1 = c.seg_offs[bi + 1];
            std::fill(S.begin(), S.end(), 0.0f);
            for (int idx = s0; idx < s1; ++idx) {
                const float* q = c.q_hat.data()   + (size_t)idx * D + (size_t)h * Dh;
                const float* kk = c.k_hat.data()  + (size_t)idx * D + (size_t)h * Dh;
                const float* a = c.a_hat.data()   + (size_t)idx * D + (size_t)h * Dh;
                const float* v = c.vc_silu.data() + (size_t)idx * D + (size_t)h * Dh;
                const float* g = c.gamma.data()   + (size_t)idx * D + (size_t)h * Dh;
                float be = c.be[(size_t)idx * H + h];
                float bw = c.bw[(size_t)idx * H + h];
                float* yo = c.y_rec.data() + (size_t)idx * D + (size_t)h * Dh;
                dicernn_gendelta_head_step(S.data(), q, kk, a, v, g, be, bw, yo, Dh);
                if (cache) {
                    memcpy(c.S_hist.data() + ((size_t)idx * H + (size_t)h) * (size_t)(Dh * Dh),
                           S.data(), (size_t)(Dh * Dh) * sizeof(float));
                }
            }
        }
    });

    /* Per-head RMSNorm + SiLU gate + o_proj + residual */
    c.yn_norm.resize((size_t)N * D);
    c.yn_rstd.resize((size_t)N * H);
    c.yn_gated.resize((size_t)N * D);
    for (int n = 0; n < N; ++n) {
        for (int h = 0; h < H; ++h) {
            const float* yr = c.y_rec.data() + (size_t)n * D + (size_t)h * Dh;
            float* yn = c.yn_norm.data() + (size_t)n * D + (size_t)h * Dh;
            double ss = 0.0;
            for (int i = 0; i < Dh; ++i) ss += (double)yr[i] * (double)yr[i];
            float r = 1.0f / sqrtf((float)(ss / (double)Dh) + 1e-6f);
            c.yn_rstd[(size_t)n * H + h] = r;
            const float* gp = c.gp_silu.data() + (size_t)n * D + (size_t)h * Dh;
            float* yg = c.yn_gated.data() + (size_t)n * D + (size_t)h * Dh;
            for (int i = 0; i < Dh; ++i) {
                yn[i] = yr[i] * r * head_norm_w.data[i];
                yg[i] = yn[i] * gp[i];
            }
        }
    }

    c.x1.resize((size_t)N * D);
    linear_fwd_mat(o_proj, c.yn_gated.data(), c.x1.data(), N, pool);
    for (size_t i = 0; i < (size_t)N * D; ++i) c.x1[i] += x_in[i];

    /* Pre-Norm SwiGLU FFN + residual */
    c.h2.resize((size_t)N * D);
    c.h2_rstd.resize((size_t)N);
    rmsnorm_fwd_batch(c.x1.data(), norm2_w.data.data(), c.h2.data(), c.h2_rstd.data(), N, D, rms_eps);

    c.gu.resize((size_t)N * 2 * F);
    c.mid.resize((size_t)N * F);
    linear_fwd_mat(w_gate_up, c.h2.data(), c.gu.data(), N, pool);
    for (int n = 0; n < N; ++n) {
        dicernn_swiglu_mul(c.gu.data() + (size_t)n * 2 * F, c.mid.data() + (size_t)n * F, F);
    }
    linear_fwd_mat(w_down, c.mid.data(), x_out, N, pool);
    for (size_t i = 0; i < (size_t)N * D; ++i) x_out[i] += c.x1[i];
}

void PulseGenDeltaBlock::backward(const float* dx_out, const Cache& c, float* dx_in, ThreadPool& pool) {
    const int N = c.N;
    const int B = (int)c.seg_offs.size() - 1;
    if (N == 0) return;

    /* 1. FFN backward */
    std::vector<float> dmid((size_t)N * F, 0.0f);
    linear_bwd_mat(w_down, c.mid.data(), dx_out, dmid.data(), N, false, pool);

    std::vector<float> dgu((size_t)N * 2 * F, 0.0f);
    for (int n = 0; n < N; ++n) {
        const float* gu = c.gu.data() + (size_t)n * 2 * F;
        const float* dm = dmid.data() + (size_t)n * F;
        float* dg       = dgu.data()  + (size_t)n * 2 * F;
        for (int f = 0; f < F; ++f) {
            float gate = gu[f];
            float up   = gu[F + f];
            dg[f]     = dm[f] * up * silu_deriv(gate);
            dg[F + f] = dm[f] * siluf(gate);
        }
    }

    std::vector<float> dh2((size_t)N * D, 0.0f);
    linear_bwd_mat(w_gate_up, c.h2.data(), dgu.data(), dh2.data(), N, false, pool);

    std::vector<float> dx1(dx_out, dx_out + (size_t)N * D);
    rmsnorm_bwd_batch(c.x1.data(), norm2_w.data.data(), c.h2_rstd.data(),
                      dh2.data(), dx1.data(), norm2_w.grad.data(), N, D, true);

    /* 2. o_proj + gated head norm backward */
    std::vector<float> dyn_gated((size_t)N * D, 0.0f);
    linear_bwd_mat(o_proj, c.yn_gated.data(), dx1.data(), dyn_gated.data(), N, false, pool);

    std::vector<float> dy_rec((size_t)N * D, 0.0f);
    std::vector<float> dgp((size_t)N * D, 0.0f);
    for (int n = 0; n < N; ++n) {
        for (int h = 0; h < H; ++h) {
            size_t off = (size_t)n * D + (size_t)h * Dh;
            const float* yr  = c.y_rec.data()   + off;
            const float* yn  = c.yn_norm.data() + off;
            const float* gp  = c.gp.data()      + off;
            const float* gps = c.gp_silu.data() + off;
            const float* dyg = dyn_gated.data() + off;
            float r = c.yn_rstd[(size_t)n * H + h];
            double dot = 0.0;
            float dyn[128];
            for (int i = 0; i < Dh; ++i) {
                dgp[off + i] = dyg[i] * yn[i] * silu_deriv(gp[i]);
                dyn[i] = dyg[i] * gps[i];
                dot += (double)(dyn[i] * head_norm_w.data[i]) * (double)yr[i];
                head_norm_w.grad[i] += dyn[i] * yr[i] * r;
            }
            float cc = (float)(dot / (double)Dh) * r * r;
            for (int i = 0; i < Dh; ++i) {
                dy_rec[off + i] = r * (dyn[i] * head_norm_w.data[i] - yr[i] * cc);
            }
        }
    }

    /* 3. GenDeltaVFirst reverse-time BPTT over packed segments */
    std::vector<float> dq_hat((size_t)N * D, 0.0f), dk_hat((size_t)N * D, 0.0f), da_hat((size_t)N * D, 0.0f);
    std::vector<float> dvc_silu((size_t)N * D, 0.0f), dgamma((size_t)N * D, 0.0f);
    std::vector<float> dbe((size_t)N * H, 0.0f), dbw((size_t)N * H, 0.0f);

    pool.parallel_for_rows(B * H, [&](int bh0, int bh1) {
        std::vector<float> dS((size_t)Dh * Dh), Sd((size_t)Dh * Dh), dSd((size_t)Dh * Dh);
        std::vector<float> aSd((size_t)Dh), daSd((size_t)Dh);
        std::vector<float> zero_S((size_t)Dh * Dh, 0.0f);
        for (int bh = bh0; bh < bh1; ++bh) {
            int bi = bh / H;
            int h  = bh % H;
            int s0 = c.seg_offs[bi], s1 = c.seg_offs[bi + 1];
            std::fill(dS.begin(), dS.end(), 0.0f);

            for (int idx = s1 - 1; idx >= s0; --idx) {
                size_t hoff = (size_t)idx * D + (size_t)h * Dh;
                const float* q  = c.q_hat.data()   + hoff;
                const float* kk = c.k_hat.data()   + hoff;
                const float* a  = c.a_hat.data()   + hoff;
                const float* v  = c.vc_silu.data() + hoff;
                const float* g  = c.gamma.data()   + hoff;
                float be = c.be[(size_t)idx * H + h];
                float bw = c.bw[(size_t)idx * H + h];
                const float* dy = dy_rec.data() + hoff;

                const float* S_cur  = c.S_hist.data() + ((size_t)idx * H + (size_t)h) * (size_t)(Dh * Dh);
                const float* S_prev = (idx == s0)
                    ? zero_S.data()
                    : (c.S_hist.data() + ((size_t)(idx - 1) * H + (size_t)h) * (size_t)(Dh * Dh));

                /* y = q^T S */
                float* dq = dq_hat.data() + hoff;
                for (int i = 0; i < Dh; ++i) {
                    float s = 0.0f;
                    const float* Sr = S_cur + (size_t)i * Dh;
                    float* dSr      = dS.data() + (size_t)i * Dh;
                    float qi = q[i];
                    for (int j = 0; j < Dh; ++j) {
                        s += Sr[j] * dy[j];
                        dSr[j] += qi * dy[j];
                    }
                    dq[i] = s;
                }

                /* Recompute Sd = diag(g) * S_prev and aSd = a^T Sd */
                std::fill(aSd.begin(), aSd.end(), 0.0f);
                for (int i = 0; i < Dh; ++i) {
                    float gi = g[i], ai = a[i];
                    const float* Spr = S_prev + (size_t)i * Dh;
                    float* Sdr       = Sd.data() + (size_t)i * Dh;
                    for (int j = 0; j < Dh; ++j) {
                        float val = gi * Spr[j];
                        Sdr[j] = val;
                        aSd[j] += ai * val;
                    }
                }

                /* + bw * k * v^T and - be * a * aSd^T */
                float* dk = dk_hat.data() + hoff;
                float* dv = dvc_silu.data() + hoff;
                float* da = da_hat.data() + hoff;
                std::fill(daSd.begin(), daSd.end(), 0.0f);
                float g_bw = 0.0f, g_be = 0.0f;
                for (int i = 0; i < Dh; ++i) {
                    const float* dSr = dS.data() + (size_t)i * Dh;
                    float ki = kk[i], ai = a[i];
                    float s_k = 0.0f, s_a1 = 0.0f;
                    for (int j = 0; j < Dh; ++j) {
                        float dsv = dSr[j];
                        s_k  += dsv * v[j];
                        dv[j] += bw * ki * dsv;
                        s_a1 += dsv * aSd[j];
                        daSd[j] -= be * ai * dsv;
                    }
                    dk[i] = bw * s_k;
                    g_bw += ki * s_k;
                    da[i] = -be * s_a1;
                    g_be -= ai * s_a1;
                }
                dbe[(size_t)idx * H + h] = g_be;
                dbw[(size_t)idx * H + h] = g_bw;

                /* dSd = dS + a * daSd^T ; da += Sd * daSd ; dgamma & dS_prev */
                float* dg = dgamma.data() + hoff;
                for (int i = 0; i < Dh; ++i) {
                    float ai = a[i], gi = g[i];
                    const float* dSr = dS.data() + (size_t)i * Dh;
                    const float* Sdr = Sd.data() + (size_t)i * Dh;
                    const float* Spr = S_prev    + (size_t)i * Dh;
                    float* dSnext    = dS.data() + (size_t)i * Dh;
                    float sa2 = 0.0f, sg = 0.0f;
                    for (int j = 0; j < Dh; ++j) {
                        sa2 += Sdr[j] * daSd[j];
                        float dsdv = dSr[j] + ai * daSd[j];
                        sg += dsdv * Spr[j];
                        dSnext[j] = gi * dsdv;
                    }
                    da[i] += sa2;
                    dg[i]  = sg;
                }
            }
        }
    });

    /* 4. L2Norm + a_raw + SiLU + Conv1d backward */
    std::vector<float> dqc_silu((size_t)N * D, 0.0f), dkc_silu((size_t)N * D, 0.0f), da_raw((size_t)N * D, 0.0f);
    auto l2norm_bwd = [&](const std::vector<float>& y, const std::vector<float>& invn,
                          const std::vector<float>& dy, std::vector<float>& dx) {
        for (int n = 0; n < N; ++n) {
            for (int h = 0; h < H; ++h) {
                size_t off = (size_t)n * D + (size_t)h * Dh;
                float in = invn[(size_t)n * H + h];
                double dot = 0.0;
                for (int i = 0; i < Dh; ++i) dot += (double)dy[off + i] * (double)y[off + i];
                for (int i = 0; i < Dh; ++i) dx[off + i] = in * (dy[off + i] - y[off + i] * (float)dot);
            }
        }
    };
    l2norm_bwd(c.q_hat, c.q_invn, dq_hat, dqc_silu);
    l2norm_bwd(c.k_hat, c.k_invn, dk_hat, dkc_silu);
    l2norm_bwd(c.a_hat, c.a_invn, da_hat, da_raw);

    std::vector<float> dqc_pre((size_t)N * D), dkc_pre((size_t)N * D), dac_pre((size_t)N * D), dvc_pre((size_t)N * D);
    for (int n = 0; n < N; ++n) {
        size_t off = (size_t)n * D;
        for (int d = 0; d < D; ++d) {
            float dar = da_raw[off + d];
            a_scale.grad[d] += dar * c.ac_silu[off + d];
            float dkc = dkc_silu[off + d] + dar;
            float dac = dar * a_scale.data[d];
            dqc_pre[off + d] = dqc_silu[off + d] * silu_deriv(c.qc_pre[off + d]);
            dkc_pre[off + d] = dkc               * silu_deriv(c.kc_pre[off + d]);
            dac_pre[off + d] = dac               * silu_deriv(c.ac_pre[off + d]);
            dvc_pre[off + d] = dvc_silu[off + d] * silu_deriv(c.vc_pre[off + d]);
        }
    }

    std::vector<float> dqp((size_t)N * D, 0.0f), dkp((size_t)N * D, 0.0f), dap((size_t)N * D, 0.0f), dvp((size_t)N * D, 0.0f);
    conv1d_bwd_packed(c.qp.data(), conv_q_w.data.data(), dqc_pre.data(), dqp.data(), conv_q_w.grad.data(), conv_q_b.grad.data(), c.seg_offs, D, k);
    conv1d_bwd_packed(c.kp.data(), conv_k_w.data.data(), dkc_pre.data(), dkp.data(), conv_k_w.grad.data(), conv_k_b.grad.data(), c.seg_offs, D, k);
    conv1d_bwd_packed(c.ap.data(), conv_a_w.data.data(), dac_pre.data(), dap.data(), conv_a_w.grad.data(), conv_a_b.grad.data(), c.seg_offs, D, k);
    conv1d_bwd_packed(c.vp.data(), conv_v_w.data.data(), dvc_pre.data(), dvp.data(), conv_v_w.grad.data(), conv_v_b.grad.data(), c.seg_offs, D, k);

    /* 5. Gate projections backward */
    std::vector<float> dgamma_pre((size_t)N * D), dbe_pre((size_t)N * H), dbw_pre((size_t)N * H);
    for (size_t i = 0; i < dgamma.size(); ++i) dgamma_pre[i] = dgamma[i] * c.gamma[i] * (1.0f - c.gamma[i]);
    for (size_t i = 0; i < dbe.size(); ++i) {
        float se = 0.5f * c.be[i];
        float sw = 0.5f * c.bw[i];
        dbe_pre[i] = dbe[i] * 2.0f * se * (1.0f - se);
        dbw_pre[i] = dbw[i] * 2.0f * sw * (1.0f - sw);
    }

    std::vector<float> dgd_silu((size_t)N * gr, 0.0f), dgd_pre((size_t)N * gr);
    linear_bwd_mat(gamma_up, c.gd_silu.data(), dgamma_pre.data(), dgd_silu.data(), N, false, pool);
    for (size_t i = 0; i < dgd_pre.size(); ++i) dgd_pre[i] = dgd_silu[i] * silu_deriv(c.gd_pre[i]);

    std::vector<float> dh1((size_t)N * D, 0.0f);
    linear_bwd_mat(q_proj,      c.h1.data(), dqp.data(),     dh1.data(), N, true, pool);
    linear_bwd_mat(k_proj,      c.h1.data(), dkp.data(),     dh1.data(), N, true, pool);
    linear_bwd_mat(a_proj,      c.h1.data(), dap.data(),     dh1.data(), N, true, pool);
    linear_bwd_mat(v_proj,      c.h1.data(), dvp.data(),     dh1.data(), N, true, pool);
    linear_bwd_mat(g_proj,      c.h1.data(), dgp.data(),     dh1.data(), N, true, pool);
    linear_bwd_mat(gamma_down,  c.h1.data(), dgd_pre.data(), dh1.data(), N, true, pool);
    linear_bwd_mat(beta_e_proj, c.h1.data(), dbe_pre.data(), dh1.data(), N, true, pool);
    linear_bwd_mat(beta_w_proj, c.h1.data(), dbw_pre.data(), dh1.data(), N, true, pool);

    memcpy(dx_in, dx1.data(), (size_t)N * D * sizeof(float));
    rmsnorm_bwd_batch(c.x_in.data(), norm1_w.data.data(), c.h1_rstd.data(),
                      dh1.data(), dx_in, norm1_w.grad.data(), N, D, true);
}

void PulseGenDeltaBlock::step_infer(const float* x_in, PulseBlockState& st, float* x_out) const {
    std::vector<float> h1((size_t)D);
    dicernn_rmsnorm(x_in, norm1_w.data.data(), h1.data(), D, rms_eps);

    std::vector<float> qp((size_t)D), kp((size_t)D), ap((size_t)D), vp((size_t)D), gp((size_t)D);
    linear_fwd_vec(q_proj, h1.data(), qp.data());
    linear_fwd_vec(k_proj, h1.data(), kp.data());
    linear_fwd_vec(a_proj, h1.data(), ap.data());
    linear_fwd_vec(v_proj, h1.data(), vp.data());
    linear_fwd_vec(g_proj, h1.data(), gp.data());

    std::vector<float> qc((size_t)D), kc((size_t)D), ac((size_t)D), vc((size_t)D), araw((size_t)D);
    conv1d_step_vec(qp.data(), conv_q_w.data.data(), conv_q_b.data.data(), st.cq, qc.data(), D, k);
    conv1d_step_vec(kp.data(), conv_k_w.data.data(), conv_k_b.data.data(), st.ck, kc.data(), D, k);
    conv1d_step_vec(ap.data(), conv_a_w.data.data(), conv_a_b.data.data(), st.ca, ac.data(), D, k);
    conv1d_step_vec(vp.data(), conv_v_w.data.data(), conv_v_b.data.data(), st.cv, vc.data(), D, k);

    for (int d = 0; d < D; ++d) {
        qc[d] = siluf(qc[d]);
        kc[d] = siluf(kc[d]);
        ac[d] = siluf(ac[d]);
        vc[d] = siluf(vc[d]);
        gp[d] = siluf(gp[d]);
        araw[d] = kc[d] + a_scale.data[d] * ac[d];
    }
    dicernn_l2norm_heads(qc.data(),   H, Dh, 1e-6f);
    dicernn_l2norm_heads(kc.data(),   H, Dh, 1e-6f);
    dicernn_l2norm_heads(araw.data(), H, Dh, 1e-6f);

    std::vector<float> gd((size_t)gr), gamma((size_t)D), be((size_t)H), bw((size_t)H);
    linear_fwd_vec(gamma_down, h1.data(), gd.data());
    dicernn_silu_inplace(gd.data(), gr);
    linear_fwd_vec(gamma_up, gd.data(), gamma.data());
    for (int d = 0; d < D; ++d) gamma[d] = sigmoidf(gamma[d]);
    linear_fwd_vec(beta_e_proj, h1.data(), be.data());
    linear_fwd_vec(beta_w_proj, h1.data(), bw.data());
    for (int h = 0; h < H; ++h) {
        be[h] = 2.0f * sigmoidf(be[h]);
        bw[h] = 2.0f * sigmoidf(bw[h]);
    }

    std::vector<float> y((size_t)D, 0.0f), yn((size_t)D), h_rec((size_t)D);
    for (int h = 0; h < H; ++h) {
        dicernn_gendelta_head_step(
            st.S.data() + (size_t)h * Dh * Dh,
            qc.data() + (size_t)h * Dh, kc.data() + (size_t)h * Dh,
            araw.data() + (size_t)h * Dh, vc.data() + (size_t)h * Dh,
            gamma.data() + (size_t)h * Dh, be[h], bw[h], y.data() + (size_t)h * Dh, Dh);
        dicernn_rmsnorm(y.data() + (size_t)h * Dh, head_norm_w.data.data(), yn.data() + (size_t)h * Dh, Dh, 1e-6f);
    }
    for (int d = 0; d < D; ++d) yn[d] *= gp[d];
    linear_fwd_vec(o_proj, yn.data(), h_rec.data());

    std::vector<float> x1((size_t)D), h2((size_t)D), gu((size_t)2 * F), mid((size_t)F);
    for (int d = 0; d < D; ++d) x1[d] = x_in[d] + h_rec[d];
    dicernn_rmsnorm(x1.data(), norm2_w.data.data(), h2.data(), D, rms_eps);
    linear_fwd_vec(w_gate_up, h2.data(), gu.data());
    dicernn_swiglu_mul(gu.data(), mid.data(), F);
    linear_fwd_vec(w_down, mid.data(), x_out);
    for (int d = 0; d < D; ++d) x_out[d] += x1[d];
}

/* ============================================================================
 * PulseRnnModel — Complete Tokenizer-Free Architecture & Discovery Suite
 * ============================================================================ */

PulseRnnModel::PulseRnnModel(const PulseConfig& cfg, int n_threads)
    : cfg_(cfg), pool_(std::make_unique<ThreadPool>(n_threads)) {
    std::mt19937 rng(cfg_.seed);
    const bool is_flat = (cfg_.arch == ARCH_FLAT_BYTE);
    const int d_stem = is_flat ? cfg_.d_main : cfg_.d_byte;

    /* 1. Raw byte embedding + optional causal multi-scale hash n-gram stem (PulseRNN!) */
    init_param_normal(byte_emb_, "byte_emb", 256, d_stem, 0.04f, false, rng, params_);
    if (cfg_.arch == ARCH_PULSE_RNN && cfg_.use_hash_ngram) {
        init_param_normal(hash2_emb_, "hash2_emb", cfg_.hash2_buckets, d_stem, 0.02f, false, rng, params_);
        init_param_normal(hash3_emb_, "hash3_emb", cfg_.hash3_buckets, d_stem, 0.02f, false, rng, params_);
        init_param_normal(hash4_emb_, "hash4_emb", cfg_.hash4_buckets, d_stem, 0.02f, false, rng, params_);
        init_param_const(hash_alpha_, "hash_alpha", 3, 1, 0.5f, false, params_);
    }

    if (!is_flat) {
        /* 2. Fast Byte-Clock Encoder */
        enc_blocks_.resize((size_t)cfg_.enc_layers);
        for (int l = 0; l < cfg_.enc_layers; ++l) {
            enc_blocks_[l].init(cfg_.d_byte, cfg_.n_heads_byte, cfg_.d_ff_byte,
                                cfg_.conv_kernel, cfg_.rms_eps, rng, params_,
                                "enc." + std::to_string(l));
        }

        /* 3. Endogenous Predictive-Coding Fast Byte Sensor (BLT-Entropy & PulseRNN) */
        if (cfg_.arch == ARCH_BLT_ENTROPY || cfg_.arch == ARCH_PULSE_RNN) {
            init_param_const(fast_norm_w_, "fast_norm.w", cfg_.d_byte, 1, 1.0f, false, params_);
            init_linear(fast_head_, "fast_head", 256, cfg_.d_byte, true, 0.5f, 0.0f, rng, params_);
        }

        /* 4. Boundary Router (HNet-Cosine & PulseRNN) */
        if (cfg_.arch == ARCH_HNET_COSINE || cfg_.arch == ARCH_PULSE_RNN) {
            init_linear(router_q_, "router.q", cfg_.d_byte, cfg_.d_byte, false, 0.5f, 0.0f, rng, params_);
            init_linear(router_k_, "router.k", cfg_.d_byte, cfg_.d_byte, false, 0.5f, 0.0f, rng, params_);
        }
        if (cfg_.arch == ARCH_PULSE_RNN) {
            init_param_normal(router_wh_,  "router.wh",  cfg_.d_byte, 1, 0.02f, false, rng, params_);
            init_param_const (router_cfg_, "router.cfg", 4, 1, 0.0f, false, params_);
            /* [w_s, w_delta, w_tau, b_g]: calibrated for ~25-30% initial firing rate */
            router_cfg_.data[0] =  0.85f; /* endogenous surprise weight */
            router_cfg_.data[1] =  0.50f; /* cosine shift weight */
            router_cfg_.data[2] =  0.30f; /* log(1 + span) weight */
            router_cfg_.data[3] = -1.60f; /* bias */
        }

        /* 5. Intra-Chunk Folding & Up-Projection */
        init_param_const(up_norm_h_, "up_norm_h", cfg_.d_byte, 1, 1.0f, false, params_);
        init_linear(up_proj_h_, "up_proj_h", cfg_.d_main, cfg_.d_byte, false, 0.7f, 0.0f, rng, params_);

        const bool has_fold = (cfg_.arch == ARCH_PULSE_RNN && cfg_.use_chunk_folding);
        const bool has_pool = (cfg_.arch == ARCH_FIXED_PATCH || cfg_.arch == ARCH_BLT_ENTROPY);
        if (has_fold) {
            init_linear(fold_val_, "fold.val", cfg_.d_byte, cfg_.d_byte, false, 0.8f, 0.0f, rng, params_);
            init_linear(fold_lam_, "fold.lam", cfg_.d_byte, cfg_.d_byte, true,  0.5f, 0.5f, rng, params_);
        }
        if (has_fold || has_pool) {
            init_param_const(up_norm_c_, "up_norm_c", cfg_.d_byte, 1, 1.0f, false, params_);
            init_linear(up_proj_c_, "up_proj_c", cfg_.d_main, cfg_.d_byte, false, 0.7f, 0.0f, rng, params_);
        }
    }

    /* 6. Heavy Semantic Trunk (GenDeltaVFirst) */
    main_blocks_.resize((size_t)cfg_.main_layers);
    for (int l = 0; l < cfg_.main_layers; ++l) {
        main_blocks_[l].init(cfg_.d_main, cfg_.n_heads_main, cfg_.d_ff_main,
                             cfg_.conv_kernel, cfg_.rms_eps, rng, params_,
                             "main." + std::to_string(l));
    }

    if (!is_flat) {
        /* 7. Top-Down Broadcast -> FiLM / Additive + Byte-Offset + Fast Byte Decoder */
        init_param_const(z_norm_w_, "z_norm.w", cfg_.d_main, 1, 1.0f, false, params_);
        bool use_film = (cfg_.arch == ARCH_PULSE_RNN && cfg_.use_film_decoder);
        init_linear(down_film_, "down_film", use_film ? (2 * cfg_.d_byte) : cfg_.d_byte,
                    cfg_.d_main, false, 0.5f, 0.0f, rng, params_);
        if (use_film) {
            init_param_normal(off_emb_, "off_emb", 16, cfg_.d_byte, 0.02f, false, rng, params_);
        }
        dec_blocks_.resize((size_t)cfg_.dec_layers);
        for (int l = 0; l < cfg_.dec_layers; ++l) {
            dec_blocks_[l].init(cfg_.d_byte, cfg_.n_heads_byte, cfg_.d_ff_byte,
                                cfg_.conv_kernel, cfg_.rms_eps, rng, params_,
                                "dec." + std::to_string(l));
        }
    }

    /* 8. Final 256-Byte Readout Head */
    int d_out = is_flat ? cfg_.d_main : cfg_.d_byte;
    init_param_const(out_norm_w_, "out_norm.w", d_out, 1, 1.0f, false, params_);
    init_linear(out_head_, "out_head", 256, d_out, true, 0.5f, 0.0f, rng, params_);

    total_params_ = 0;
    for (const auto* p : params_) total_params_ += (uint64_t)p->data.size();
}

PulseRnnModel::~PulseRnnModel() = default;

uint64_t PulseRnnModel::active_params_per_byte() const {
    if (cfg_.arch == ARCH_FLAT_BYTE) return total_params_;
    uint64_t trunk_p = 0;
    for (const auto* p : params_) {
        if (p->name.rfind("main.", 0) == 0 || p->name.rfind("up_", 0) == 0) trunk_p += (uint64_t)p->data.size();
    }
    uint64_t hash_p = (uint64_t)(hash2_emb_.data.size() + hash3_emb_.data.size() + hash4_emb_.data.size());
    uint64_t byte_p = total_params_ - trunk_p - hash_p;
    double rate = (cfg_.arch == ARCH_FIXED_PATCH) ? (1.0 / (double)cfg_.fixed_patch_size) : (double)cfg_.target_pulse_rate;
    return byte_p + (uint64_t)((double)trunk_p * rate);
}

double PulseRnnModel::state_memory_kb() const {
    int km1 = cfg_.conv_kernel - 1;
    auto blk_floats = [&](int D, int H) {
        int Dh = D / H;
        return H * Dh * Dh + 4 * D * km1;
    };
    int tot = cfg_.main_layers * blk_floats(cfg_.d_main, cfg_.n_heads_main);
    if (cfg_.arch != ARCH_FLAT_BYTE) {
        tot += (cfg_.enc_layers + cfg_.dec_layers) * blk_floats(cfg_.d_byte, cfg_.n_heads_byte);
        tot += 2 * cfg_.d_byte + cfg_.d_main + 256;
    }
    return (double)(tot * 4) / 1024.0;
}

void PulseRnnModel::zero_grad() {
    for (auto* p : params_) std::fill(p->grad.begin(), p->grad.end(), 0.0f);
}

void PulseRnnModel::embed_bytes_fwd(const uint8_t* x_bytes, int B, int T, float* out,
                                    std::vector<uint32_t>* h2_idx,
                                    std::vector<uint32_t>* h3_idx,
                                    std::vector<uint32_t>* h4_idx) const {
    const int D = byte_emb_.cols;
    const bool use_hash = (cfg_.arch == ARCH_PULSE_RNN && cfg_.use_hash_ngram);
    const size_t N = (size_t)B * (size_t)T;
    if (use_hash && h2_idx) { h2_idx->resize(N); h3_idx->resize(N); h4_idx->resize(N); }

    const float a2 = use_hash ? hash_alpha_.data[0] : 0.0f;
    const float a3 = use_hash ? hash_alpha_.data[1] : 0.0f;
    const float a4 = use_hash ? hash_alpha_.data[2] : 0.0f;

    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            size_t idx = (size_t)b * T + (size_t)t;
            uint8_t b0 = x_bytes[idx];
            float* dst = out + idx * (size_t)D;
            memcpy(dst, byte_emb_.data.data() + (size_t)b0 * D, (size_t)D * sizeof(float));
            if (use_hash) {
                uint8_t b1 = (t >= 1) ? x_bytes[idx - 1] : 0;
                uint8_t b2 = (t >= 2) ? x_bytes[idx - 2] : 0;
                uint8_t b3 = (t >= 3) ? x_bytes[idx - 3] : 0;
                uint32_t i2 = hash_ngram2(b1, b0, cfg_.hash2_buckets);
                uint32_t i3 = hash_ngram3(b2, b1, b0, cfg_.hash3_buckets);
                uint32_t i4 = hash_ngram4(b3, b2, b1, b0, cfg_.hash4_buckets);
                if (h2_idx) { (*h2_idx)[idx] = i2; (*h3_idx)[idx] = i3; (*h4_idx)[idx] = i4; }
                const float* e2 = hash2_emb_.data.data() + (size_t)i2 * D;
                const float* e3 = hash3_emb_.data.data() + (size_t)i3 * D;
                const float* e4 = hash4_emb_.data.data() + (size_t)i4 * D;
                for (int d = 0; d < D; ++d) dst[d] += a2 * e2[d] + a3 * e3[d] + a4 * e4[d];
            }
        }
    }
}

void PulseRnnModel::embed_bytes_bwd(const float* dout, const uint8_t* x_bytes, int B, int T,
                                    const std::vector<uint32_t>& h2_idx,
                                    const std::vector<uint32_t>& h3_idx,
                                    const std::vector<uint32_t>& h4_idx) {
    const int D = byte_emb_.cols;
    const bool use_hash = (cfg_.arch == ARCH_PULSE_RNN && cfg_.use_hash_ngram);
    const float a2 = use_hash ? hash_alpha_.data[0] : 0.0f;
    const float a3 = use_hash ? hash_alpha_.data[1] : 0.0f;
    const float a4 = use_hash ? hash_alpha_.data[2] : 0.0f;
    double ga2 = 0.0, ga3 = 0.0, ga4 = 0.0;

    for (size_t idx = 0; idx < (size_t)B * (size_t)T; ++idx) {
        const float* g = dout + idx * (size_t)D;
        float* de1 = byte_emb_.grad.data() + (size_t)x_bytes[idx] * D;
        for (int d = 0; d < D; ++d) de1[d] += g[d];
        if (use_hash) {
            size_t o2 = (size_t)h2_idx[idx] * D;
            size_t o3 = (size_t)h3_idx[idx] * D;
            size_t o4 = (size_t)h4_idx[idx] * D;
            const float* e2 = hash2_emb_.data.data() + o2;
            const float* e3 = hash3_emb_.data.data() + o3;
            const float* e4 = hash4_emb_.data.data() + o4;
            float* de2 = hash2_emb_.grad.data() + o2;
            float* de3 = hash3_emb_.grad.data() + o3;
            float* de4 = hash4_emb_.grad.data() + o4;
            for (int d = 0; d < D; ++d) {
                float gd = g[d];
                ga2 += (double)gd * (double)e2[d];
                ga3 += (double)gd * (double)e3[d];
                ga4 += (double)gd * (double)e4[d];
                de2[d] += a2 * gd;
                de3[d] += a3 * gd;
                de4[d] += a4 * gd;
            }
        }
    }
    if (use_hash) {
        hash_alpha_.grad[0] += (float)ga2;
        hash_alpha_.grad[1] += (float)ga3;
        hash_alpha_.grad[2] += (float)ga4;
    }
}

PulseStepMetrics PulseRnnModel::forward_backward(const uint8_t* x_bytes, const uint8_t* y_bytes, int B, int T) {
    PulseStepMetrics met{};
    const int N = B * T;
    std::vector<int> full_offs((size_t)B + 1);
    for (int b = 0; b <= B; ++b) full_offs[b] = b * T;

    /* ---- Case A: Flat Byte-Level Pure-RNN (MambaByte-style Baseline) ---- */
    if (cfg_.arch == ARCH_FLAT_BYTE) {
        const int Dm = cfg_.d_main;
        std::vector<float> x((size_t)N * Dm);
        embed_bytes_fwd(x_bytes, B, T, x.data());

        std::vector<PulseGenDeltaBlock::Cache> caches((size_t)cfg_.main_layers);
        std::vector<float> cur = x, nxt((size_t)N * Dm);
        for (int l = 0; l < cfg_.main_layers; ++l) {
            main_blocks_[l].forward(cur.data(), full_offs, nxt.data(), &caches[l], *pool_);
            cur.swap(nxt);
        }

        std::vector<float> h_out((size_t)N * Dm), h_rstd((size_t)N), logits((size_t)N * 256u);
        rmsnorm_fwd_batch(cur.data(), out_norm_w_.data.data(), h_out.data(), h_rstd.data(), N, Dm, cfg_.rms_eps);
        linear_fwd_mat(out_head_, h_out.data(), logits.data(), N, *pool_);

        std::vector<float> dlogits((size_t)N * 256u, 0.0f);
        double nll = cross_entropy_256(logits.data(), y_bytes, N, 1.0f, dlogits.data());

        std::vector<float> dh_out((size_t)N * Dm, 0.0f), dcur((size_t)N * Dm, 0.0f);
        linear_bwd_mat(out_head_, h_out.data(), dlogits.data(), dh_out.data(), N, false, *pool_);
        rmsnorm_bwd_batch(cur.data(), out_norm_w_.data.data(), h_rstd.data(),
                          dh_out.data(), dcur.data(), out_norm_w_.grad.data(), N, Dm, false);

        std::vector<float> dprev((size_t)N * Dm);
        for (int l = cfg_.main_layers - 1; l >= 0; --l) {
            main_blocks_[l].backward(dcur.data(), caches[l], dprev.data(), *pool_);
            dcur.swap(dprev);
        }
        std::vector<uint32_t> empty_h;
        embed_bytes_bwd(dcur.data(), x_bytes, B, T, empty_h, empty_h, empty_h);

        met.total_loss      = nll;
        met.byte_nll        = (float)nll;
        met.byte_bpb        = (float)nll / 0.69314718f;
        met.fast_bpb        = met.byte_bpb;
        met.pulse_rate      = 1.0f;
        met.bytes_per_pulse = 1.0f;
        return met;
    }

    /* ---- Case B: Hierarchical Tokenizer-Free Pure-RNN Architectures ---- */
    const int Db = cfg_.d_byte;
    const int Dm = cfg_.d_main;
    const bool has_fast_sensor = (cfg_.arch == ARCH_BLT_ENTROPY || cfg_.arch == ARCH_PULSE_RNN);
    const bool has_cosine      = (cfg_.arch == ARCH_HNET_COSINE || cfg_.arch == ARCH_PULSE_RNN);
    const bool is_pulse        = (cfg_.arch == ARCH_PULSE_RNN);
    const bool has_fold        = (is_pulse && cfg_.use_chunk_folding);
    const bool has_pool        = (cfg_.arch == ARCH_FIXED_PATCH || cfg_.arch == ARCH_BLT_ENTROPY);
    const bool use_film        = (is_pulse && cfg_.use_film_decoder);
    const bool use_pc_resid    = (is_pulse && cfg_.use_pc_residual);
    const bool smooth_bcast    = (cfg_.arch == ARCH_HNET_COSINE || is_pulse);

    /* 1. Byte + Hash-Ngram Embedding Stem */
    std::vector<uint32_t> h2_idx, h3_idx, h4_idx;
    std::vector<float> x_emb((size_t)N * Db);
    embed_bytes_fwd(x_bytes, B, T, x_emb.data(), &h2_idx, &h3_idx, &h4_idx);

    /* 2. Fast Byte-Clock Encoder */
    std::vector<PulseGenDeltaBlock::Cache> enc_caches((size_t)cfg_.enc_layers);
    std::vector<float> h_enc = x_emb, enc_tmp((size_t)N * Db);
    for (int l = 0; l < cfg_.enc_layers; ++l) {
        enc_blocks_[l].forward(h_enc.data(), full_offs, enc_tmp.data(), &enc_caches[l], *pool_);
        h_enc.swap(enc_tmp);
    }

    /* 3. Endogenous Predictive-Coding Fast Byte Sensor */
    std::vector<float> fast_hn, fast_rstd, fast_logits;
    std::vector<float> surprise((size_t)N, 2.5f);
    if (has_fast_sensor) {
        fast_hn.resize((size_t)N * Db);
        fast_rstd.resize((size_t)N);
        fast_logits.resize((size_t)N * 256u);
        rmsnorm_fwd_batch(h_enc.data(), fast_norm_w_.data.data(), fast_hn.data(), fast_rstd.data(), N, Db, cfg_.rms_eps);
        linear_fwd_mat(fast_head_, fast_hn.data(), fast_logits.data(), N, *pool_);

        /* Compute exact causal surprise s_t = -log p_fast(b_t | b_{<t}) from step t-1 */
        for (int b = 0; b < B; ++b) {
            surprise[(size_t)b * T] = 4.0f; /* first byte of sequence */
            for (int t = 1; t < T; ++t) {
                size_t prev = (size_t)b * T + (size_t)(t - 1);
                const float* z = fast_logits.data() + prev * 256u;
                float mx = z[0];
                for (int v = 1; v < 256; ++v) if (z[v] > mx) mx = z[v];
                double se = 0.0;
                for (int v = 0; v < 256; ++v) se += (double)expf(z[v] - mx);
                float lse = mx + (float)log(std::max(1e-30, se));
                surprise[(size_t)b * T + (size_t)t] = std::max(0.0f, std::min(12.0f, lse - z[x_bytes[(size_t)b * T + (size_t)t]]));
            }
        }
    }

    /* 4. Event Boundary Router */
    std::vector<float> rq, rk, qh, kh, q_invn, k_invn, cos_val, delta_cos;
    if (has_cosine) {
        rq.resize((size_t)N * Db); rk.resize((size_t)N * Db);
        linear_fwd_mat(router_q_, h_enc.data(), rq.data(), N, *pool_);
        linear_fwd_mat(router_k_, h_enc.data(), rk.data(), N, *pool_);
        qh.resize((size_t)N * Db); kh.resize((size_t)N * Db);
        q_invn.resize((size_t)N); k_invn.resize((size_t)N);
        cos_val.assign((size_t)N, 0.0f);
        delta_cos.assign((size_t)N, 1.0f);
        for (int n = 0; n < N; ++n) {
            const float* qp = rq.data() + (size_t)n * Db;
            const float* kp = rk.data() + (size_t)n * Db;
            double sq = 0.0, sk = 0.0;
            for (int d = 0; d < Db; ++d) { sq += (double)qp[d] * qp[d]; sk += (double)kp[d] * kp[d]; }
            float iq = 1.0f / sqrtf((float)sq + 1e-6f);
            float ik = 1.0f / sqrtf((float)sk + 1e-6f);
            q_invn[n] = iq; k_invn[n] = ik;
            for (int d = 0; d < Db; ++d) { qh[(size_t)n * Db + d] = qp[d] * iq; kh[(size_t)n * Db + d] = kp[d] * ik; }
        }
        for (int b = 0; b < B; ++b) {
            delta_cos[(size_t)b * T] = 1.0f;
            for (int t = 1; t < T; ++t) {
                size_t cur = (size_t)b * T + (size_t)t;
                size_t prv = cur - 1;
                double dot = 0.0;
                for (int d = 0; d < Db; ++d) dot += (double)qh[cur * Db + d] * (double)kh[prv * Db + d];
                cos_val[cur]   = (float)dot;
                delta_cos[cur] = 1.0f - (float)dot;
            }
        }
    }

    std::vector<float> p_prob((size_t)N, 0.0f), r_logit((size_t)N, 0.0f), tau_feat((size_t)N, 0.0f);
    std::vector<uint8_t> mask((size_t)N, 0);
    std::vector<int> byte_off((size_t)N, 0);
    std::vector<int> pulse_to_byte;
    std::vector<int> byte_to_pulse((size_t)N, -1);
    std::vector<int> pulse_offs((size_t)B + 1, 0);
    pulse_to_byte.reserve((size_t)N / 2 + 16);

    for (int b = 0; b < B; ++b) {
        int span = 0;
        for (int t = 0; t < T; ++t) {
            size_t idx = (size_t)b * T + (size_t)t;
            tau_feat[idx] = logf(1.0f + (float)span) / 3.0f;
            bool fire = false;
            if (cfg_.arch == ARCH_FIXED_PATCH) {
                fire = (t == 0) || ((t % cfg_.fixed_patch_size) == 0);
                p_prob[idx] = fire ? 1.0f : 0.0f;
            } else if (cfg_.arch == ARCH_BLT_ENTROPY) {
                fire = (t == 0) || (surprise[idx] >= cfg_.blt_entropy_thresh) || (span >= cfg_.max_chunk_span);
                p_prob[idx] = fire ? 1.0f : 0.0f;
            } else if (cfg_.arch == ARCH_HNET_COSINE) {
                float p = (t == 0) ? 1.0f : (0.5f * delta_cos[idx]);
                p_prob[idx] = std::max(0.0f, std::min(1.0f, p));
                fire = (t == 0) || (p_prob[idx] >= 0.5f) || (span >= cfg_.max_chunk_span);
            } else { /* ARCH_PULSE_RNN */
                double wh_dot = 0.0;
                const float* he = h_enc.data() + idx * Db;
                for (int d = 0; d < Db; ++d) wh_dot += (double)router_wh_.data[d] * (double)he[d];
                float rl = router_cfg_.data[0] * (surprise[idx] - 2.0f)
                         + router_cfg_.data[1] * delta_cos[idx]
                         + router_cfg_.data[2] * tau_feat[idx]
                         + (float)wh_dot
                         + router_cfg_.data[3];
                r_logit[idx] = rl;
                p_prob[idx]  = (t == 0) ? 1.0f : sigmoidf(rl);
                fire = (t == 0) || (p_prob[idx] >= 0.5f) || (span >= cfg_.max_chunk_span);
            }
            mask[idx] = fire ? 1 : 0;
            if (fire) {
                byte_to_pulse[idx] = (int)pulse_to_byte.size();
                pulse_to_byte.push_back((int)idx);
                span = 0;
                byte_off[idx] = 0;
            } else {
                span += 1;
                byte_off[idx] = std::min(span, 15);
            }
        }
        pulse_offs[b + 1] = (int)pulse_to_byte.size();
    }
    const int Ktot = (int)pulse_to_byte.size();

    /* 5. Intra-Chunk Associative Folding / Mean Pool + Up-Projection to Heavy Trunk */
    std::vector<float> fold_f, fold_lam_pre, fold_lam, fold_c;
    std::vector<int> pool_start((size_t)Ktot, 0), pool_len((size_t)Ktot, 1);

    if (has_fold) {
        fold_f.resize((size_t)N * Db);
        fold_lam_pre.resize((size_t)N * Db);
        fold_lam.resize((size_t)N * Db);
        fold_c.assign((size_t)N * Db, 0.0f);
        linear_fwd_mat(fold_val_, h_enc.data(), fold_f.data(), N, *pool_);
        linear_fwd_mat(fold_lam_, h_enc.data(), fold_lam_pre.data(), N, *pool_);
        for (size_t i = 0; i < fold_lam.size(); ++i) fold_lam[i] = sigmoidf(fold_lam_pre[i]);
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                size_t idx = (size_t)b * T + (size_t)t;
                float keep = (t == 0 || mask[idx - 1]) ? 0.0f : 1.0f;
                const float* lam = fold_lam.data() + idx * Db;
                const float* fv  = fold_f.data()   + idx * Db;
                float* ct        = fold_c.data()   + idx * Db;
                const float* cp  = (t == 0) ? nullptr : (fold_c.data() + (idx - 1) * Db);
                for (int d = 0; d < Db; ++d) {
                    ct[d] = (cp ? (keep * lam[d] * cp[d]) : 0.0f) + (1.0f - lam[d]) * fv[d];
                }
            }
        }
    }

    std::vector<float> pulse_h((size_t)Ktot * Db), pulse_h_n((size_t)Ktot * Db), pulse_h_rstd((size_t)Ktot);
    std::vector<float> pulse_c, pulse_c_n, pulse_c_rstd;
    if (has_fold || has_pool) {
        pulse_c.assign((size_t)Ktot * Db, 0.0f);
        pulse_c_n.resize((size_t)Ktot * Db);
        pulse_c_rstd.resize((size_t)Ktot);
    }

    for (int b = 0; b < B; ++b) {
        int p0 = pulse_offs[b], p1 = pulse_offs[b + 1];
        int chunk_beg = b * T;
        for (int k = p0; k < p1; ++k) {
            int bi = pulse_to_byte[k];
            memcpy(pulse_h.data() + (size_t)k * Db, h_enc.data() + (size_t)bi * Db, (size_t)Db * sizeof(float));
            if (has_fold) {
                memcpy(pulse_c.data() + (size_t)k * Db, fold_c.data() + (size_t)bi * Db, (size_t)Db * sizeof(float));
            } else if (has_pool) {
                int len = bi - chunk_beg + 1;
                pool_start[k] = chunk_beg;
                pool_len[k]   = len;
                float inv_l = 1.0f / (float)len;
                float* pc = pulse_c.data() + (size_t)k * Db;
                for (int j = chunk_beg; j <= bi; ++j) {
                    const float* hj = h_enc.data() + (size_t)j * Db;
                    for (int d = 0; d < Db; ++d) pc[d] += hj[d] * inv_l;
                }
                chunk_beg = bi + 1;
            }
        }
    }

    rmsnorm_fwd_batch(pulse_h.data(), up_norm_h_.data.data(), pulse_h_n.data(), pulse_h_rstd.data(), Ktot, Db, cfg_.rms_eps);
    std::vector<float> u_trunk((size_t)Ktot * Dm, 0.0f);
    linear_fwd_mat(up_proj_h_, pulse_h_n.data(), u_trunk.data(), Ktot, *pool_);
    if (has_fold || has_pool) {
        rmsnorm_fwd_batch(pulse_c.data(), up_norm_c_.data.data(), pulse_c_n.data(), pulse_c_rstd.data(), Ktot, Db, cfg_.rms_eps);
        std::vector<float> uc((size_t)Ktot * Dm);
        linear_fwd_mat(up_proj_c_, pulse_c_n.data(), uc.data(), Ktot, *pool_);
        for (size_t i = 0; i < u_trunk.size(); ++i) u_trunk[i] += uc[i];
    }

    /* 6. Event-Driven Heavy Semantic Trunk (RUNS ONLY ON Ktot PULSES, NOT N BYTES!) */
    std::vector<PulseGenDeltaBlock::Cache> main_caches((size_t)cfg_.main_layers);
    std::vector<float> z_trunk = u_trunk, main_tmp((size_t)Ktot * Dm);
    for (int l = 0; l < cfg_.main_layers; ++l) {
        main_blocks_[l].forward(z_trunk.data(), pulse_offs, main_tmp.data(), &main_caches[l], *pool_);
        z_trunk.swap(main_tmp);
    }

    /* 7. Differentiable Broadcast Dechunker + Chunk-Conditioned FiLM + Offset Byte Decoder */
    std::vector<float> z_bar((size_t)N * Dm, 0.0f);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            size_t idx = (size_t)b * T + (size_t)t;
            float* zb = z_bar.data() + idx * Dm;
            if (mask[idx]) {
                int k = byte_to_pulse[idx];
                const float* zk = z_trunk.data() + (size_t)k * Dm;
                if (t == 0 || !smooth_bcast) {
                    memcpy(zb, zk, (size_t)Dm * sizeof(float));
                } else {
                    float pt = p_prob[idx];
                    const float* zp = z_bar.data() + (idx - 1) * Dm;
                    for (int d = 0; d < Dm; ++d) zb[d] = pt * zk[d] + (1.0f - pt) * zp[d];
                }
            } else {
                memcpy(zb, z_bar.data() + (idx - 1) * Dm, (size_t)Dm * sizeof(float));
            }
        }
    }

    std::vector<float> z_norm((size_t)N * Dm), z_rstd((size_t)N);
    rmsnorm_fwd_batch(z_bar.data(), z_norm_w_.data.data(), z_norm.data(), z_rstd.data(), N, Dm, cfg_.rms_eps);

    std::vector<float> film_raw((size_t)N * (size_t)down_film_.out_dim);
    linear_fwd_mat(down_film_, z_norm.data(), film_raw.data(), N, *pool_);

    std::vector<float> dec_in((size_t)N * Db);
    std::vector<float> film_th;
    if (use_film) {
        film_th.resize((size_t)N * Db);
        for (int n = 0; n < N; ++n) {
            const float* he = h_enc.data()    + (size_t)n * Db;
            const float* fg = film_raw.data() + (size_t)n * (2 * Db);
            const float* fb = fg + Db;
            const float* oe = off_emb_.data.data() + (size_t)byte_off[n] * Db;
            float* di = dec_in.data()  + (size_t)n * Db;
            float* ft = film_th.data() + (size_t)n * Db;
            for (int d = 0; d < Db; ++d) {
                float th = tanhf(fg[d]);
                ft[d] = th;
                di[d] = (1.0f + th) * he[d] + fb[d] + oe[d];
            }
        }
    } else {
        for (size_t i = 0; i < (size_t)N * Db; ++i) dec_in[i] = h_enc[i] + film_raw[i];
    }

    std::vector<PulseGenDeltaBlock::Cache> dec_caches((size_t)cfg_.dec_layers);
    std::vector<float> h_dec = dec_in, dec_tmp((size_t)N * Db);
    for (int l = 0; l < cfg_.dec_layers; ++l) {
        dec_blocks_[l].forward(h_dec.data(), full_offs, dec_tmp.data(), &dec_caches[l], *pool_);
        h_dec.swap(dec_tmp);
    }

    /* 8. Final 256-Byte Logits (Residual Predictive-Coding Head!) */
    std::vector<float> out_hn((size_t)N * Db), out_rstd((size_t)N), logits((size_t)N * 256u);
    rmsnorm_fwd_batch(h_dec.data(), out_norm_w_.data.data(), out_hn.data(), out_rstd.data(), N, Db, cfg_.rms_eps);
    linear_fwd_mat(out_head_, out_hn.data(), logits.data(), N, *pool_);
    if (use_pc_resid) {
        for (size_t i = 0; i < logits.size(); ++i) logits[i] += fast_logits[i];
    }

    /* 9. Losses: Main Byte CE + Fast Sensor Auxiliary CE + Soft Firing-Rate Regularizer */
    std::vector<float> dlogits((size_t)N * 256u, 0.0f);
    double byte_nll = cross_entropy_256(logits.data(), y_bytes, N, 1.0f, dlogits.data());

    std::vector<float> dfast_logits;
    double fast_nll = byte_nll;
    if (has_fast_sensor) {
        dfast_logits.assign((size_t)N * 256u, 0.0f);
        if (use_pc_resid) memcpy(dfast_logits.data(), dlogits.data(), dlogits.size() * sizeof(float));
        fast_nll = cross_entropy_256(fast_logits.data(), y_bytes, N, cfg_.lambda_fast_ce, dfast_logits.data());
    }

    double rate_loss = 0.0;
    std::vector<float> dp_prob((size_t)N, 0.0f);
    if (smooth_bcast && T > 1) {
        double p_sum = 0.0;
        int p_cnt = B * (T - 1);
        for (int b = 0; b < B; ++b) {
            for (int t = 1; t < T; ++t) p_sum += (double)p_prob[(size_t)b * T + (size_t)t];
        }
        double p_mean = p_sum / (double)p_cnt;
        double diff = p_mean - (double)cfg_.target_pulse_rate;
        rate_loss = (double)cfg_.lambda_rate * diff * diff;
        float g_rate = (float)(2.0 * (double)cfg_.lambda_rate * diff / (double)p_cnt);
        for (int b = 0; b < B; ++b) {
            for (int t = 1; t < T; ++t) dp_prob[(size_t)b * T + (size_t)t] += g_rate;
        }
    }

    /* ======================== EXACT ANALYTICAL BPTT BACKWARD ======================== */

    /* B1. Out head + Fast Byte Decoder backward */
    std::vector<float> dout_hn((size_t)N * Db, 0.0f), dh_dec((size_t)N * Db, 0.0f);
    linear_bwd_mat(out_head_, out_hn.data(), dlogits.data(), dout_hn.data(), N, false, *pool_);
    rmsnorm_bwd_batch(h_dec.data(), out_norm_w_.data.data(), out_rstd.data(),
                      dout_hn.data(), dh_dec.data(), out_norm_w_.grad.data(), N, Db, false);

    std::vector<float> ddec_tmp((size_t)N * Db);
    for (int l = cfg_.dec_layers - 1; l >= 0; --l) {
        dec_blocks_[l].backward(dh_dec.data(), dec_caches[l], ddec_tmp.data(), *pool_);
        dh_dec.swap(ddec_tmp);
    }

    /* B2. FiLM / Additive + Offset backward */
    std::vector<float> dh_enc((size_t)N * Db, 0.0f);
    std::vector<float> dfilm_raw((size_t)N * (size_t)down_film_.out_dim, 0.0f);
    if (use_film) {
        for (int n = 0; n < N; ++n) {
            const float* ddi = dh_dec.data()  + (size_t)n * Db;
            const float* he  = h_enc.data()   + (size_t)n * Db;
            const float* ft  = film_th.data() + (size_t)n * Db;
            float* dhe = dh_enc.data()    + (size_t)n * Db;
            float* dfg = dfilm_raw.data() + (size_t)n * (2 * Db);
            float* dfb = dfg + Db;
            float* doe = off_emb_.grad.data() + (size_t)byte_off[n] * Db;
            for (int d = 0; d < Db; ++d) {
                float g = ddi[d];
                dhe[d] += g * (1.0f + ft[d]);
                dfg[d]  = g * he[d] * (1.0f - ft[d] * ft[d]);
                dfb[d]  = g;
                doe[d] += g;
            }
        }
    } else {
        dh_enc = dh_dec;
        dfilm_raw = dh_dec;
    }

    std::vector<float> dz_norm((size_t)N * Dm, 0.0f), dz_bar((size_t)N * Dm, 0.0f);
    linear_bwd_mat(down_film_, z_norm.data(), dfilm_raw.data(), dz_norm.data(), N, false, *pool_);
    rmsnorm_bwd_batch(z_bar.data(), z_norm_w_.data.data(), z_rstd.data(),
                      dz_norm.data(), dz_bar.data(), z_norm_w_.grad.data(), N, Dm, false);

    /* B3. Broadcast Dechunker reverse-time backward (exact router gradient dp_prob!) */
    std::vector<float> dz_trunk((size_t)Ktot * Dm, 0.0f);
    for (int b = 0; b < B; ++b) {
        std::vector<float> dz_next((size_t)Dm, 0.0f);
        for (int t = T - 1; t >= 0; --t) {
            size_t idx = (size_t)b * T + (size_t)t;
            const float* dzb = dz_bar.data() + idx * Dm;
            for (int d = 0; d < Dm; ++d) dz_next[d] += dzb[d];
            if (mask[idx]) {
                int k = byte_to_pulse[idx];
                float* dzk = dz_trunk.data() + (size_t)k * Dm;
                if (t == 0 || !smooth_bcast) {
                    for (int d = 0; d < Dm; ++d) { dzk[d] += dz_next[d]; dz_next[d] = 0.0f; }
                } else {
                    float pt = p_prob[idx];
                    const float* zk = z_trunk.data() + (size_t)k * Dm;
                    const float* zp = z_bar.data()   + (idx - 1) * Dm;
                    double dp = 0.0;
                    for (int d = 0; d < Dm; ++d) {
                        float g = dz_next[d];
                        dzk[d] += pt * g;
                        dp += (double)g * (double)(zk[d] - zp[d]);
                        dz_next[d] = (1.0f - pt) * g;
                    }
                    dp_prob[idx] += (float)dp;
                }
            }
        }
    }

    /* B4. Heavy Semantic Trunk backward (ONLY Ktot pulses!) */
    std::vector<float> du_trunk = dz_trunk, dmain_tmp((size_t)Ktot * Dm);
    for (int l = cfg_.main_layers - 1; l >= 0; --l) {
        main_blocks_[l].backward(du_trunk.data(), main_caches[l], dmain_tmp.data(), *pool_);
        du_trunk.swap(dmain_tmp);
    }

    /* B5. Up-Projection & Intra-Chunk Folding / Mean-Pool backward */
    std::vector<float> dpulse_hn((size_t)Ktot * Db, 0.0f), dpulse_h((size_t)Ktot * Db, 0.0f);
    linear_bwd_mat(up_proj_h_, pulse_h_n.data(), du_trunk.data(), dpulse_hn.data(), Ktot, false, *pool_);
    rmsnorm_bwd_batch(pulse_h.data(), up_norm_h_.data.data(), pulse_h_rstd.data(),
                      dpulse_hn.data(), dpulse_h.data(), up_norm_h_.grad.data(), Ktot, Db, false);
    for (int k = 0; k < Ktot; ++k) {
        int bi = pulse_to_byte[k];
        float* dhe = dh_enc.data() + (size_t)bi * Db;
        const float* dph = dpulse_h.data() + (size_t)k * Db;
        for (int d = 0; d < Db; ++d) dhe[d] += dph[d];
    }

    if (has_fold || has_pool) {
        std::vector<float> dpulse_cn((size_t)Ktot * Db, 0.0f), dpulse_c((size_t)Ktot * Db, 0.0f);
        linear_bwd_mat(up_proj_c_, pulse_c_n.data(), du_trunk.data(), dpulse_cn.data(), Ktot, false, *pool_);
        rmsnorm_bwd_batch(pulse_c.data(), up_norm_c_.data.data(), pulse_c_rstd.data(),
                          dpulse_cn.data(), dpulse_c.data(), up_norm_c_.grad.data(), Ktot, Db, false);
        if (has_fold) {
            std::vector<float> dfold_f((size_t)N * Db, 0.0f), dfold_lam_pre((size_t)N * Db, 0.0f);
            for (int b = 0; b < B; ++b) {
                std::vector<float> dc_next((size_t)Db, 0.0f);
                for (int t = T - 1; t >= 0; --t) {
                    size_t idx = (size_t)b * T + (size_t)t;
                    if (mask[idx]) {
                        int k = byte_to_pulse[idx];
                        const float* dpc = dpulse_c.data() + (size_t)k * Db;
                        for (int d = 0; d < Db; ++d) dc_next[d] += dpc[d];
                    }
                    float keep = (t == 0 || mask[idx - 1]) ? 0.0f : 1.0f;
                    const float* lam = fold_lam.data() + idx * Db;
                    const float* fv  = fold_f.data()   + idx * Db;
                    const float* cp  = (t == 0) ? nullptr : (fold_c.data() + (idx - 1) * Db);
                    float* dff = dfold_f.data()       + idx * Db;
                    float* dlp = dfold_lam_pre.data() + idx * Db;
                    for (int d = 0; d < Db; ++d) {
                        float g = dc_next[d];
                        float cpv = cp ? cp[d] : 0.0f;
                        dff[d] = g * (1.0f - lam[d]);
                        float dlam = g * (keep * cpv - fv[d]);
                        dlp[d] = dlam * lam[d] * (1.0f - lam[d]);
                        dc_next[d] = g * keep * lam[d];
                    }
                }
            }
            linear_bwd_mat(fold_val_, h_enc.data(), dfold_f.data(),       dh_enc.data(), N, true, *pool_);
            linear_bwd_mat(fold_lam_, h_enc.data(), dfold_lam_pre.data(), dh_enc.data(), N, true, *pool_);
        } else { /* mean pool */
            for (int k = 0; k < Ktot; ++k) {
                float inv_l = 1.0f / (float)pool_len[k];
                const float* dpc = dpulse_c.data() + (size_t)k * Db;
                for (int j = pool_start[k]; j < pool_start[k] + pool_len[k]; ++j) {
                    float* dhe = dh_enc.data() + (size_t)j * Db;
                    for (int d = 0; d < Db; ++d) dhe[d] += dpc[d] * inv_l;
                }
            }
        }
    }

    /* B6. Event Boundary Router backward */
    if (has_cosine) {
        std::vector<float> ddelta_cos((size_t)N, 0.0f);
        if (cfg_.arch == ARCH_HNET_COSINE) {
            for (int b = 0; b < B; ++b) {
                for (int t = 1; t < T; ++t) {
                    size_t idx = (size_t)b * T + (size_t)t;
                    ddelta_cos[idx] = 0.5f * dp_prob[idx];
                }
            }
        } else { /* ARCH_PULSE_RNN */
            double gs = 0.0, gd = 0.0, gt = 0.0, gb = 0.0;
            for (int b = 0; b < B; ++b) {
                for (int t = 1; t < T; ++t) {
                    size_t idx = (size_t)b * T + (size_t)t;
                    float pt = p_prob[idx];
                    float dr = dp_prob[idx] * pt * (1.0f - pt);
                    gs += (double)dr * (double)(surprise[idx] - 2.0f);
                    gd += (double)dr * (double)delta_cos[idx];
                    gt += (double)dr * (double)tau_feat[idx];
                    gb += (double)dr;
                    ddelta_cos[idx] = dr * router_cfg_.data[1];

                    const float* he = h_enc.data() + idx * Db;
                    float* dhe = dh_enc.data() + idx * Db;
                    for (int d = 0; d < Db; ++d) {
                        router_wh_.grad[d] += dr * he[d];
                        dhe[d]             += dr * router_wh_.data[d];
                    }

                    /* Optional exact surprise chain-rule into fast_logits[t-1] (used in grad_check!) */
                    if (!cfg_.stop_grad_surprise && surprise[idx] > 0.0f && surprise[idx] < 11.99f) {
                        float ds = dr * router_cfg_.data[0];
                        size_t prev = idx - 1;
                        const float* z = fast_logits.data() + prev * 256u;
                        float mx = z[0];
                        for (int v = 1; v < 256; ++v) if (z[v] > mx) mx = z[v];
                        double se = 0.0;
                        float probs[256];
                        for (int v = 0; v < 256; ++v) { probs[v] = expf(z[v] - mx); se += (double)probs[v]; }
                        float inv_se = (float)(1.0 / std::max(1e-30, se));
                        float* dfz = dfast_logits.data() + prev * 256u;
                        for (int v = 0; v < 256; ++v) dfz[v] += ds * (probs[v] * inv_se);
                        dfz[x_bytes[idx]] -= ds;
                    }
                }
            }
            router_cfg_.grad[0] += (float)gs;
            router_cfg_.grad[1] += (float)gd;
            router_cfg_.grad[2] += (float)gt;
            router_cfg_.grad[3] += (float)gb;
        }

        std::vector<float> drq((size_t)N * Db, 0.0f), drk((size_t)N * Db, 0.0f);
        for (int b = 0; b < B; ++b) {
            for (int t = 1; t < T; ++t) {
                size_t cur = (size_t)b * T + (size_t)t;
                size_t prv = cur - 1;
                float dcos = -ddelta_cos[cur];
                if (fabsf(dcos) < 1e-12f) continue;
                float cv = cos_val[cur];
                float iq = q_invn[cur], ik = k_invn[prv];
                const float* qv = qh.data() + cur * Db;
                const float* kv = kh.data() + prv * Db;
                float* dq = drq.data() + cur * Db;
                float* dk = drk.data() + prv * Db;
                for (int d = 0; d < Db; ++d) {
                    dq[d] += iq * dcos * (kv[d] - cv * qv[d]);
                    dk[d] += ik * dcos * (qv[d] - cv * kv[d]);
                }
            }
        }
        linear_bwd_mat(router_q_, h_enc.data(), drq.data(), dh_enc.data(), N, true, *pool_);
        linear_bwd_mat(router_k_, h_enc.data(), drk.data(), dh_enc.data(), N, true, *pool_);
    }

    /* B7. Fast Byte Sensor backward */
    if (has_fast_sensor) {
        std::vector<float> dfast_hn((size_t)N * Db, 0.0f);
        linear_bwd_mat(fast_head_, fast_hn.data(), dfast_logits.data(), dfast_hn.data(), N, false, *pool_);
        rmsnorm_bwd_batch(h_enc.data(), fast_norm_w_.data.data(), fast_rstd.data(),
                          dfast_hn.data(), dh_enc.data(), fast_norm_w_.grad.data(), N, Db, true);
    }

    /* B8. Fast Byte Encoder + Stem backward */
    std::vector<float> denc_tmp((size_t)N * Db);
    for (int l = cfg_.enc_layers - 1; l >= 0; --l) {
        enc_blocks_[l].backward(dh_enc.data(), enc_caches[l], denc_tmp.data(), *pool_);
        dh_enc.swap(denc_tmp);
    }
    embed_bytes_bwd(dh_enc.data(), x_bytes, B, T, h2_idx, h3_idx, h4_idx);

    met.total_loss      = byte_nll + (has_fast_sensor ? (double)cfg_.lambda_fast_ce * fast_nll : 0.0) + rate_loss;
    met.byte_nll        = (float)byte_nll;
    met.byte_bpb        = (float)byte_nll / 0.69314718f;
    met.fast_bpb        = (float)fast_nll / 0.69314718f;
    met.pulse_rate      = (float)Ktot / (float)std::max(1, N);
    met.bytes_per_pulse = (float)N / (float)std::max(1, Ktot);
    return met;
}

PulseEvalResult PulseRnnModel::forward_eval(const uint8_t* x_bytes, const uint8_t* y_bytes,
                                            int B, int T, std::vector<uint8_t>* boundary_mask_out) const {
    PulseEvalResult res{};
    const int N = B * T;
    std::vector<int> full_offs((size_t)B + 1);
    for (int b = 0; b <= B; ++b) full_offs[b] = b * T;

    if (cfg_.arch == ARCH_FLAT_BYTE) {
        const int Dm = cfg_.d_main;
        std::vector<float> cur((size_t)N * Dm), nxt((size_t)N * Dm);
        embed_bytes_fwd(x_bytes, B, T, cur.data());
        for (int l = 0; l < cfg_.main_layers; ++l) {
            main_blocks_[l].forward(cur.data(), full_offs, nxt.data(), nullptr, *pool_);
            cur.swap(nxt);
        }
        std::vector<float> h_out((size_t)N * Dm), logits((size_t)N * 256u);
        rmsnorm_fwd_batch(cur.data(), out_norm_w_.data.data(), h_out.data(), nullptr, N, Dm, cfg_.rms_eps);
        linear_fwd_mat(out_head_, h_out.data(), logits.data(), N, *pool_);
        int corr = 0;
        float nll = (float)cross_entropy_256(logits.data(), y_bytes, N, 1.0f, nullptr, &corr);
        if (boundary_mask_out) boundary_mask_out->assign((size_t)N, 1);
        res.byte_nll = nll; res.byte_bpb = nll / 0.69314718f; res.fast_bpb = res.byte_bpb;
        res.accuracy = (float)corr / (float)std::max(1, N);
        res.pulse_rate = 1.0f; res.bytes_per_pulse = 1.0f; res.n_bytes = N; res.n_pulses = N;
        return res;
    }

    const int Db = cfg_.d_byte;
    const int Dm = cfg_.d_main;
    const bool has_fast_sensor = (cfg_.arch == ARCH_BLT_ENTROPY || cfg_.arch == ARCH_PULSE_RNN);
    const bool has_cosine      = (cfg_.arch == ARCH_HNET_COSINE || cfg_.arch == ARCH_PULSE_RNN);
    const bool is_pulse        = (cfg_.arch == ARCH_PULSE_RNN);
    const bool has_fold        = (is_pulse && cfg_.use_chunk_folding);
    const bool has_pool        = (cfg_.arch == ARCH_FIXED_PATCH || cfg_.arch == ARCH_BLT_ENTROPY);
    const bool use_film        = (is_pulse && cfg_.use_film_decoder);
    const bool use_pc_resid    = (is_pulse && cfg_.use_pc_residual);
    const bool smooth_bcast    = (cfg_.arch == ARCH_HNET_COSINE || is_pulse);

    std::vector<float> h_enc((size_t)N * Db), enc_tmp((size_t)N * Db);
    embed_bytes_fwd(x_bytes, B, T, h_enc.data());
    for (int l = 0; l < cfg_.enc_layers; ++l) {
        enc_blocks_[l].forward(h_enc.data(), full_offs, enc_tmp.data(), nullptr, *pool_);
        h_enc.swap(enc_tmp);
    }

    std::vector<float> fast_logits, surprise((size_t)N, 2.5f);
    float fast_nll = 0.0f;
    if (has_fast_sensor) {
        std::vector<float> fast_hn((size_t)N * Db);
        fast_logits.resize((size_t)N * 256u);
        rmsnorm_fwd_batch(h_enc.data(), fast_norm_w_.data.data(), fast_hn.data(), nullptr, N, Db, cfg_.rms_eps);
        linear_fwd_mat(fast_head_, fast_hn.data(), fast_logits.data(), N, *pool_);
        fast_nll = (float)cross_entropy_256(fast_logits.data(), y_bytes, N, 1.0f, nullptr);
        for (int b = 0; b < B; ++b) {
            surprise[(size_t)b * T] = 4.0f;
            for (int t = 1; t < T; ++t) {
                size_t prev = (size_t)b * T + (size_t)(t - 1);
                const float* z = fast_logits.data() + prev * 256u;
                float mx = z[0];
                for (int v = 1; v < 256; ++v) if (z[v] > mx) mx = z[v];
                double se = 0.0;
                for (int v = 0; v < 256; ++v) se += (double)expf(z[v] - mx);
                float lse = mx + (float)log(std::max(1e-30, se));
                surprise[(size_t)b * T + (size_t)t] = std::max(0.0f, std::min(12.0f, lse - z[x_bytes[(size_t)b * T + (size_t)t]]));
            }
        }
    }

    std::vector<float> delta_cos((size_t)N, 1.0f);
    if (has_cosine) {
        std::vector<float> rq((size_t)N * Db), rk((size_t)N * Db);
        linear_fwd_mat(router_q_, h_enc.data(), rq.data(), N, *pool_);
        linear_fwd_mat(router_k_, h_enc.data(), rk.data(), N, *pool_);
        for (int n = 0; n < N; ++n) {
            float* qp = rq.data() + (size_t)n * Db;
            float* kp = rk.data() + (size_t)n * Db;
            double sq = 0.0, sk = 0.0;
            for (int d = 0; d < Db; ++d) { sq += (double)qp[d] * qp[d]; sk += (double)kp[d] * kp[d]; }
            float iq = 1.0f / sqrtf((float)sq + 1e-6f);
            float ik = 1.0f / sqrtf((float)sk + 1e-6f);
            for (int d = 0; d < Db; ++d) { qp[d] *= iq; kp[d] *= ik; }
        }
        for (int b = 0; b < B; ++b) {
            for (int t = 1; t < T; ++t) {
                size_t cur = (size_t)b * T + (size_t)t;
                double dot = 0.0;
                for (int d = 0; d < Db; ++d) dot += (double)rq[cur * Db + d] * (double)rk[(cur - 1) * Db + d];
                delta_cos[cur] = 1.0f - (float)dot;
            }
        }
    }

    std::vector<float> p_prob((size_t)N, 0.0f);
    std::vector<uint8_t> mask((size_t)N, 0);
    std::vector<int> byte_off((size_t)N, 0), pulse_to_byte, byte_to_pulse((size_t)N, -1), pulse_offs((size_t)B + 1, 0);
    for (int b = 0; b < B; ++b) {
        int span = 0;
        for (int t = 0; t < T; ++t) {
            size_t idx = (size_t)b * T + (size_t)t;
            float tau = logf(1.0f + (float)span) / 3.0f;
            bool fire = false;
            if (cfg_.arch == ARCH_FIXED_PATCH) {
                fire = (t == 0) || ((t % cfg_.fixed_patch_size) == 0);
                p_prob[idx] = fire ? 1.0f : 0.0f;
            } else if (cfg_.arch == ARCH_BLT_ENTROPY) {
                fire = (t == 0) || (surprise[idx] >= cfg_.blt_entropy_thresh) || (span >= cfg_.max_chunk_span);
                p_prob[idx] = fire ? 1.0f : 0.0f;
            } else if (cfg_.arch == ARCH_HNET_COSINE) {
                p_prob[idx] = (t == 0) ? 1.0f : std::max(0.0f, std::min(1.0f, 0.5f * delta_cos[idx]));
                fire = (t == 0) || (p_prob[idx] >= 0.5f) || (span >= cfg_.max_chunk_span);
            } else {
                double wh_dot = 0.0;
                const float* he = h_enc.data() + idx * Db;
                for (int d = 0; d < Db; ++d) wh_dot += (double)router_wh_.data[d] * (double)he[d];
                float rl = router_cfg_.data[0] * (surprise[idx] - 2.0f)
                         + router_cfg_.data[1] * delta_cos[idx]
                         + router_cfg_.data[2] * tau
                         + (float)wh_dot
                         + router_cfg_.data[3];
                p_prob[idx] = (t == 0) ? 1.0f : sigmoidf(rl);
                fire = (t == 0) || (p_prob[idx] >= 0.5f) || (span >= cfg_.max_chunk_span);
            }
            mask[idx] = fire ? 1 : 0;
            if (fire) { byte_to_pulse[idx] = (int)pulse_to_byte.size(); pulse_to_byte.push_back((int)idx); span = 0; byte_off[idx] = 0; }
            else { span += 1; byte_off[idx] = std::min(span, 15); }
        }
        pulse_offs[b + 1] = (int)pulse_to_byte.size();
    }
    if (boundary_mask_out) *boundary_mask_out = mask;
    const int Ktot = (int)pulse_to_byte.size();

    std::vector<float> fold_c;
    if (has_fold) {
        std::vector<float> fv((size_t)N * Db), fl((size_t)N * Db);
        fold_c.assign((size_t)N * Db, 0.0f);
        linear_fwd_mat(fold_val_, h_enc.data(), fv.data(), N, *pool_);
        linear_fwd_mat(fold_lam_, h_enc.data(), fl.data(), N, *pool_);
        for (size_t i = 0; i < fl.size(); ++i) fl[i] = sigmoidf(fl[i]);
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                size_t idx = (size_t)b * T + (size_t)t;
                float keep = (t == 0 || mask[idx - 1]) ? 0.0f : 1.0f;
                for (int d = 0; d < Db; ++d) {
                    float lam = fl[idx * Db + d];
                    float cp = (t == 0) ? 0.0f : fold_c[(idx - 1) * Db + d];
                    fold_c[idx * Db + d] = keep * lam * cp + (1.0f - lam) * fv[idx * Db + d];
                }
            }
        }
    }

    std::vector<float> pulse_h((size_t)Ktot * Db), pulse_h_n((size_t)Ktot * Db), pulse_c, pulse_c_n;
    if (has_fold || has_pool) { pulse_c.assign((size_t)Ktot * Db, 0.0f); pulse_c_n.resize((size_t)Ktot * Db); }
    for (int b = 0; b < B; ++b) {
        int p0 = pulse_offs[b], p1 = pulse_offs[b + 1];
        int chunk_beg = b * T;
        for (int k = p0; k < p1; ++k) {
            int bi = pulse_to_byte[k];
            memcpy(pulse_h.data() + (size_t)k * Db, h_enc.data() + (size_t)bi * Db, (size_t)Db * sizeof(float));
            if (has_fold) memcpy(pulse_c.data() + (size_t)k * Db, fold_c.data() + (size_t)bi * Db, (size_t)Db * sizeof(float));
            else if (has_pool) {
                float inv_l = 1.0f / (float)(bi - chunk_beg + 1);
                float* pc = pulse_c.data() + (size_t)k * Db;
                for (int j = chunk_beg; j <= bi; ++j)
                    for (int d = 0; d < Db; ++d) pc[d] += h_enc[(size_t)j * Db + d] * inv_l;
                chunk_beg = bi + 1;
            }
        }
    }

    rmsnorm_fwd_batch(pulse_h.data(), up_norm_h_.data.data(), pulse_h_n.data(), nullptr, Ktot, Db, cfg_.rms_eps);
    std::vector<float> z_trunk((size_t)Ktot * Dm), main_tmp((size_t)Ktot * Dm);
    linear_fwd_mat(up_proj_h_, pulse_h_n.data(), z_trunk.data(), Ktot, *pool_);
    if (has_fold || has_pool) {
        rmsnorm_fwd_batch(pulse_c.data(), up_norm_c_.data.data(), pulse_c_n.data(), nullptr, Ktot, Db, cfg_.rms_eps);
        linear_fwd_mat(up_proj_c_, pulse_c_n.data(), main_tmp.data(), Ktot, *pool_);
        for (size_t i = 0; i < z_trunk.size(); ++i) z_trunk[i] += main_tmp[i];
    }
    for (int l = 0; l < cfg_.main_layers; ++l) {
        main_blocks_[l].forward(z_trunk.data(), pulse_offs, main_tmp.data(), nullptr, *pool_);
        z_trunk.swap(main_tmp);
    }

    std::vector<float> z_bar((size_t)N * Dm, 0.0f);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            size_t idx = (size_t)b * T + (size_t)t;
            float* zb = z_bar.data() + idx * Dm;
            if (mask[idx]) {
                const float* zk = z_trunk.data() + (size_t)byte_to_pulse[idx] * Dm;
                if (t == 0 || !smooth_bcast) memcpy(zb, zk, (size_t)Dm * sizeof(float));
                else {
                    float pt = p_prob[idx];
                    const float* zp = z_bar.data() + (idx - 1) * Dm;
                    for (int d = 0; d < Dm; ++d) zb[d] = pt * zk[d] + (1.0f - pt) * zp[d];
                }
            } else {
                memcpy(zb, z_bar.data() + (idx - 1) * Dm, (size_t)Dm * sizeof(float));
            }
        }
    }

    std::vector<float> z_norm((size_t)N * Dm), film_raw((size_t)N * (size_t)down_film_.out_dim);
    rmsnorm_fwd_batch(z_bar.data(), z_norm_w_.data.data(), z_norm.data(), nullptr, N, Dm, cfg_.rms_eps);
    linear_fwd_mat(down_film_, z_norm.data(), film_raw.data(), N, *pool_);

    std::vector<float> h_dec((size_t)N * Db), dec_tmp((size_t)N * Db);
    if (use_film) {
        for (int n = 0; n < N; ++n) {
            const float* fg = film_raw.data() + (size_t)n * (2 * Db);
            const float* fb = fg + Db;
            const float* oe = off_emb_.data.data() + (size_t)byte_off[n] * Db;
            for (int d = 0; d < Db; ++d) {
                h_dec[(size_t)n * Db + d] = (1.0f + tanhf(fg[d])) * h_enc[(size_t)n * Db + d] + fb[d] + oe[d];
            }
        }
    } else {
        for (size_t i = 0; i < (size_t)N * Db; ++i) h_dec[i] = h_enc[i] + film_raw[i];
    }
    for (int l = 0; l < cfg_.dec_layers; ++l) {
        dec_blocks_[l].forward(h_dec.data(), full_offs, dec_tmp.data(), nullptr, *pool_);
        h_dec.swap(dec_tmp);
    }

    std::vector<float> out_hn((size_t)N * Db), logits((size_t)N * 256u);
    rmsnorm_fwd_batch(h_dec.data(), out_norm_w_.data.data(), out_hn.data(), nullptr, N, Db, cfg_.rms_eps);
    linear_fwd_mat(out_head_, out_hn.data(), logits.data(), N, *pool_);
    if (use_pc_resid) {
        for (size_t i = 0; i < logits.size(); ++i) logits[i] += fast_logits[i];
    }

    int corr = 0;
    float byte_nll = (float)cross_entropy_256(logits.data(), y_bytes, N, 1.0f, nullptr, &corr);
    res.byte_nll        = byte_nll;
    res.byte_bpb        = byte_nll / 0.69314718f;
    res.fast_bpb        = (has_fast_sensor ? fast_nll : byte_nll) / 0.69314718f;
    res.accuracy        = (float)corr / (float)std::max(1, N);
    res.pulse_rate      = (float)Ktot / (float)std::max(1, N);
    res.bytes_per_pulse = (float)N / (float)std::max(1, Ktot);
    res.n_bytes         = N;
    res.n_pulses        = Ktot;
    return res;
}

float PulseRnnModel::clip_grad_norm(float max_norm) {
    double ss = 0.0;
    for (const auto* p : params_) {
        for (float g : p->grad) ss += (double)g * (double)g;
    }
    float norm = (float)sqrt(ss);
    if (norm > max_norm && norm > 1e-8f) {
        float sc = max_norm / norm;
        for (auto* p : params_) {
            for (float& g : p->grad) g *= sc;
        }
    }
    return norm;
}

void PulseRnnModel::optimizer_step(float lr) {
    opt_step_ += 1;
    const float b1 = cfg_.beta1, b2 = cfg_.beta2, eps = cfg_.eps;
    const float bc1 = 1.0f - powf(b1, (float)opt_step_);
    const float bc2 = 1.0f - powf(b2, (float)opt_step_);

    for (auto* p : params_) {
        const size_t n = p->data.size();
        const float wd = p->decay ? (lr * cfg_.weight_decay) : 0.0f;
        for (size_t i = 0; i < n; ++i) {
            float g = p->grad[i];
            float m = b1 * p->m[i] + (1.0f - b1) * g;
            float v = b2 * p->v[i] + (1.0f - b2) * g * g;
            p->m[i] = m;
            p->v[i] = v;
            float mh = m / bc1;
            float vh = v / bc2;
            p->data[i] -= wd * p->data[i] + lr * mh / (sqrtf(vh) + eps);
        }
    }
}

/* ============================================================================
 * Exact O(1) Streaming Byte-by-Byte Inference (0 KV Cache, 0 Tokenizer!)
 * ============================================================================ */

PulseInferState PulseRnnModel::init_infer_state() const {
    PulseInferState st{};
    const int km1 = cfg_.conv_kernel - 1;
    auto init_blk = [&](std::vector<PulseBlockState>& vec, int L, int D, int H) {
        int Dh = D / H;
        vec.resize((size_t)L);
        for (int l = 0; l < L; ++l) {
            vec[l].cq.assign((size_t)D * km1, 0.0f);
            vec[l].ck.assign((size_t)D * km1, 0.0f);
            vec[l].ca.assign((size_t)D * km1, 0.0f);
            vec[l].cv.assign((size_t)D * km1, 0.0f);
            vec[l].S.assign((size_t)H * Dh * Dh, 0.0f);
        }
    };
    init_blk(st.main_layers, cfg_.main_layers, cfg_.d_main, cfg_.n_heads_main);
    if (cfg_.arch != ARCH_FLAT_BYTE) {
        init_blk(st.enc_layers, cfg_.enc_layers, cfg_.d_byte, cfg_.n_heads_byte);
        init_blk(st.dec_layers, cfg_.dec_layers, cfg_.d_byte, cfg_.n_heads_byte);
        st.prev_fast_logits.assign(256u, 0.0f);
        st.prev_router_k.assign((size_t)cfg_.d_byte, 0.0f);
        st.fold_c.assign((size_t)cfg_.d_byte, 0.0f);
        st.z_bar.assign((size_t)cfg_.d_main, 0.0f);
    }
    return st;
}

void PulseRnnModel::step_infer(uint8_t byte_in, PulseInferState& st, float* logits_256_out) const {
    const int D_stem = byte_emb_.cols;
    std::vector<float> x((size_t)D_stem);
    memcpy(x.data(), byte_emb_.data.data() + (size_t)byte_in * D_stem, (size_t)D_stem * sizeof(float));

    if (cfg_.arch == ARCH_PULSE_RNN && cfg_.use_hash_ngram) {
        uint8_t b1 = (st.step_idx >= 1) ? st.prev_bytes[0] : 0;
        uint8_t b2 = (st.step_idx >= 2) ? st.prev_bytes[1] : 0;
        uint8_t b3 = (st.step_idx >= 3) ? st.prev_bytes[2] : 0;
        uint32_t i2 = hash_ngram2(b1, byte_in, cfg_.hash2_buckets);
        uint32_t i3 = hash_ngram3(b2, b1, byte_in, cfg_.hash3_buckets);
        uint32_t i4 = hash_ngram4(b3, b2, b1, byte_in, cfg_.hash4_buckets);
        const float* e2 = hash2_emb_.data.data() + (size_t)i2 * D_stem;
        const float* e3 = hash3_emb_.data.data() + (size_t)i3 * D_stem;
        const float* e4 = hash4_emb_.data.data() + (size_t)i4 * D_stem;
        float a2 = hash_alpha_.data[0], a3 = hash_alpha_.data[1], a4 = hash_alpha_.data[2];
        for (int d = 0; d < D_stem; ++d) x[d] += a2 * e2[d] + a3 * e3[d] + a4 * e4[d];
    }
    st.prev_bytes[2] = st.prev_bytes[1];
    st.prev_bytes[1] = st.prev_bytes[0];
    st.prev_bytes[0] = byte_in;
    st.total_bytes += 1;

    if (cfg_.arch == ARCH_FLAT_BYTE) {
        std::vector<float> nxt((size_t)cfg_.d_main);
        for (int l = 0; l < cfg_.main_layers; ++l) {
            main_blocks_[l].step_infer(x.data(), st.main_layers[l], nxt.data());
            x.swap(nxt);
        }
        std::vector<float> hn((size_t)cfg_.d_main);
        dicernn_rmsnorm(x.data(), out_norm_w_.data.data(), hn.data(), cfg_.d_main, cfg_.rms_eps);
        linear_fwd_vec(out_head_, hn.data(), logits_256_out);
        st.step_idx += 1;
        st.total_pulses += 1;
        return;
    }

    const int Db = cfg_.d_byte;
    const int Dm = cfg_.d_main;
    const bool has_fast_sensor = (cfg_.arch == ARCH_BLT_ENTROPY || cfg_.arch == ARCH_PULSE_RNN);
    const bool has_cosine      = (cfg_.arch == ARCH_HNET_COSINE || cfg_.arch == ARCH_PULSE_RNN);
    const bool is_pulse        = (cfg_.arch == ARCH_PULSE_RNN);
    const bool has_fold        = (is_pulse && cfg_.use_chunk_folding);
    const bool has_pool        = (cfg_.arch == ARCH_FIXED_PATCH || cfg_.arch == ARCH_BLT_ENTROPY);
    const bool use_film        = (is_pulse && cfg_.use_film_decoder);
    const bool use_pc_resid    = (is_pulse && cfg_.use_pc_residual);
    const bool smooth_bcast    = (cfg_.arch == ARCH_HNET_COSINE || is_pulse);

    /* 1. Fast Byte Encoder */
    std::vector<float> h_enc = x, enc_nxt((size_t)Db);
    for (int l = 0; l < cfg_.enc_layers; ++l) {
        enc_blocks_[l].step_infer(h_enc.data(), st.enc_layers[l], enc_nxt.data());
        h_enc.swap(enc_nxt);
    }

    /* 2. Endogenous Predictive-Coding Surprise */
    float surp = 4.0f;
    std::vector<float> fast_logits(256u, 0.0f);
    if (has_fast_sensor) {
        if (st.has_prev_fast) {
            const float* pz = st.prev_fast_logits.data();
            float mx = pz[0];
            for (int v = 1; v < 256; ++v) if (pz[v] > mx) mx = pz[v];
            double se = 0.0;
            for (int v = 0; v < 256; ++v) se += (double)expf(pz[v] - mx);
            float lse = mx + (float)log(std::max(1e-30, se));
            surp = std::max(0.0f, std::min(12.0f, lse - pz[byte_in]));
        }
        std::vector<float> fhn((size_t)Db);
        dicernn_rmsnorm(h_enc.data(), fast_norm_w_.data.data(), fhn.data(), Db, cfg_.rms_eps);
        linear_fwd_vec(fast_head_, fhn.data(), fast_logits.data());
        st.prev_fast_logits = fast_logits;
        st.has_prev_fast = true;
    }

    /* 3. Router */
    float dcos = 1.0f;
    if (has_cosine) {
        std::vector<float> rq((size_t)Db), rk((size_t)Db);
        linear_fwd_vec(router_q_, h_enc.data(), rq.data());
        linear_fwd_vec(router_k_, h_enc.data(), rk.data());
        double sq = 0.0, sk = 0.0;
        for (int d = 0; d < Db; ++d) { sq += (double)rq[d] * rq[d]; sk += (double)rk[d] * rk[d]; }
        float iq = 1.0f / sqrtf((float)sq + 1e-6f);
        float ik = 1.0f / sqrtf((float)sk + 1e-6f);
        for (int d = 0; d < Db; ++d) { rq[d] *= iq; rk[d] *= ik; }
        if (st.step_idx > 0) {
            double dot = 0.0;
            for (int d = 0; d < Db; ++d) dot += (double)rq[d] * (double)st.prev_router_k[d];
            dcos = 1.0f - (float)dot;
        }
        st.prev_router_k = rk;
    }

    float tau = logf(1.0f + (float)st.bytes_since_pulse) / 3.0f;
    float pt = 1.0f;
    bool fire = false;
    if (cfg_.arch == ARCH_FIXED_PATCH) {
        fire = (st.step_idx == 0) || ((st.step_idx % cfg_.fixed_patch_size) == 0);
        pt = fire ? 1.0f : 0.0f;
    } else if (cfg_.arch == ARCH_BLT_ENTROPY) {
        fire = (st.step_idx == 0) || (surp >= cfg_.blt_entropy_thresh) || (st.bytes_since_pulse >= cfg_.max_chunk_span);
        pt = fire ? 1.0f : 0.0f;
    } else if (cfg_.arch == ARCH_HNET_COSINE) {
        pt = (st.step_idx == 0) ? 1.0f : std::max(0.0f, std::min(1.0f, 0.5f * dcos));
        fire = (st.step_idx == 0) || (pt >= 0.5f) || (st.bytes_since_pulse >= cfg_.max_chunk_span);
    } else {
        double wh_dot = 0.0;
        for (int d = 0; d < Db; ++d) wh_dot += (double)router_wh_.data[d] * (double)h_enc[d];
        float rl = router_cfg_.data[0] * (surp - 2.0f)
                 + router_cfg_.data[1] * dcos
                 + router_cfg_.data[2] * tau
                 + (float)wh_dot
                 + router_cfg_.data[3];
        pt = (st.step_idx == 0) ? 1.0f : sigmoidf(rl);
        fire = (st.step_idx == 0) || (pt >= 0.5f) || (st.bytes_since_pulse >= cfg_.max_chunk_span);
    }

    /* 4. O(1) Intra-Chunk Folder */
    if (has_fold) {
        std::vector<float> fv((size_t)Db), fl((size_t)Db);
        linear_fwd_vec(fold_val_, h_enc.data(), fv.data());
        linear_fwd_vec(fold_lam_, h_enc.data(), fl.data());
        float keep = (st.step_idx == 0 || st.prev_pulsed) ? 0.0f : 1.0f;
        for (int d = 0; d < Db; ++d) {
            float lam = sigmoidf(fl[d]);
            st.fold_c[d] = keep * lam * st.fold_c[d] + (1.0f - lam) * fv[d];
        }
    } else if (has_pool) {
        if (st.step_idx == 0 || st.prev_pulsed) st.fold_c = h_enc;
        else for (int d = 0; d < Db; ++d) st.fold_c[d] += h_enc[d];
    }

    /* 5. Event-Driven Heavy Trunk (ONLY RUNS WHEN fire == true!) */
    int off_idx = 0;
    if (fire) {
        std::vector<float> hn((size_t)Db), u((size_t)Dm);
        dicernn_rmsnorm(h_enc.data(), up_norm_h_.data.data(), hn.data(), Db, cfg_.rms_eps);
        linear_fwd_vec(up_proj_h_, hn.data(), u.data());
        if (has_fold || has_pool) {
            std::vector<float> c_in = st.fold_c, cn((size_t)Db), uc((size_t)Dm);
            if (has_pool) {
                float inv_l = 1.0f / (float)(st.bytes_since_pulse + 1);
                for (int d = 0; d < Db; ++d) c_in[d] *= inv_l;
            }
            dicernn_rmsnorm(c_in.data(), up_norm_c_.data.data(), cn.data(), Db, cfg_.rms_eps);
            linear_fwd_vec(up_proj_c_, cn.data(), uc.data());
            for (int d = 0; d < Dm; ++d) u[d] += uc[d];
        }
        std::vector<float> znxt((size_t)Dm);
        for (int l = 0; l < cfg_.main_layers; ++l) {
            main_blocks_[l].step_infer(u.data(), st.main_layers[l], znxt.data());
            u.swap(znxt);
        }
        if (st.step_idx == 0 || !smooth_bcast) st.z_bar = u;
        else {
            for (int d = 0; d < Dm; ++d) st.z_bar[d] = pt * u[d] + (1.0f - pt) * st.z_bar[d];
        }
        st.bytes_since_pulse = 0;
        st.total_pulses += 1;
        off_idx = 0;
    } else {
        st.bytes_since_pulse += 1;
        off_idx = std::min(st.bytes_since_pulse, 15);
    }
    st.prev_pulsed = fire;
    st.step_idx += 1;

    /* 6. Top-Down FiLM + Offset + Fast Byte Decoder + Residual Readout */
    std::vector<float> zn((size_t)Dm), fr((size_t)down_film_.out_dim);
    dicernn_rmsnorm(st.z_bar.data(), z_norm_w_.data.data(), zn.data(), Dm, cfg_.rms_eps);
    linear_fwd_vec(down_film_, zn.data(), fr.data());

    std::vector<float> h_dec((size_t)Db), dec_nxt((size_t)Db);
    if (use_film) {
        const float* oe = off_emb_.data.data() + (size_t)off_idx * Db;
        for (int d = 0; d < Db; ++d) h_dec[d] = (1.0f + tanhf(fr[d])) * h_enc[d] + fr[Db + d] + oe[d];
    } else {
        for (int d = 0; d < Db; ++d) h_dec[d] = h_enc[d] + fr[d];
    }
    for (int l = 0; l < cfg_.dec_layers; ++l) {
        dec_blocks_[l].step_infer(h_dec.data(), st.dec_layers[l], dec_nxt.data());
        h_dec.swap(dec_nxt);
    }

    std::vector<float> ohn((size_t)Db);
    dicernn_rmsnorm(h_dec.data(), out_norm_w_.data.data(), ohn.data(), Db, cfg_.rms_eps);
    linear_fwd_vec(out_head_, ohn.data(), logits_256_out);
    if (use_pc_resid) {
        for (int v = 0; v < 256; ++v) logits_256_out[v] += fast_logits[v];
    }
}

std::string PulseRnnModel::visualize_boundaries(const std::string& text, float* out_rate) const {
    if (text.size() < 2) return text;
    int T = (int)text.size() - 1;
    std::vector<uint8_t> xb((size_t)T), yb((size_t)T);
    for (int t = 0; t < T; ++t) { xb[t] = (uint8_t)text[t]; yb[t] = (uint8_t)text[t + 1]; }
    std::vector<uint8_t> mask;
    auto ev = forward_eval(xb.data(), yb.data(), 1, T, &mask);
    if (out_rate) *out_rate = ev.pulse_rate;

    std::string out;
    out.reserve(text.size() * 2);
    for (int t = 0; t < T; ++t) {
        if (mask[t]) out.push_back('|');
        char c = text[t];
        if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    out.push_back(text.back());
    return out;
}

std::string PulseRnnModel::generate(const std::string& prompt, int max_bytes, float temperature, uint32_t seed) const {
    auto st = init_infer_state();
    float logits[256];
    for (char ch : prompt) step_infer((uint8_t)ch, st, logits);

    std::mt19937 rng(seed);
    std::string out;
    out.reserve((size_t)max_bytes);
    for (int i = 0; i < max_bytes; ++i) {
        int pick = 0;
        if (temperature <= 1e-4f) {
            float mx = logits[0];
            for (int v = 1; v < 256; ++v) if (logits[v] > mx) { mx = logits[v]; pick = v; }
        } else {
            float mx = logits[0];
            for (int v = 1; v < 256; ++v) if (logits[v] > mx) mx = logits[v];
            float inv_t = 1.0f / temperature;
            double se = 0.0;
            float p[256];
            for (int v = 0; v < 256; ++v) { p[v] = expf((logits[v] - mx) * inv_t); se += (double)p[v]; }
            std::uniform_real_distribution<double> u(0.0, se);
            double r = u(rng), acc = 0.0;
            pick = 255;
            for (int v = 0; v < 256; ++v) { acc += (double)p[v]; if (r <= acc) { pick = v; break; } }
        }
        out.push_back((char)(uint8_t)pick);
        step_infer((uint8_t)pick, st, logits);
    }
    return out;
}

PulseRnnModel::GradCheckResult PulseRnnModel::grad_check(int B, int T, float eps) {
    GradCheckResult res{};
    std::mt19937 rng(777);
    std::vector<uint8_t> xb((size_t)(B * T)), yb((size_t)(B * T));
    const char* sample = "The quick brown fox jumps over 12345 lazy dogs in C++20!";
    size_t slen = strlen(sample);
    for (int i = 0; i < B * T; ++i) {
        xb[i] = (uint8_t)sample[(size_t)(i * 3 + 1) % slen];
        yb[i] = (uint8_t)sample[(size_t)(i * 3 + 2) % slen];
    }

    /* Temporarily enable full exact surprise chain-rule so finite-diff matches analytically */
    bool saved_sg = cfg_.stop_grad_surprise;
    cfg_.stop_grad_surprise = false;

    /* Record baseline boundary mask to ensure perturbations stay away from hard threshold flips */
    std::vector<uint8_t> base_mask;
    (void)forward_eval(xb.data(), yb.data(), B, T, &base_mask);

    zero_grad();
    auto base_m = forward_backward(xb.data(), yb.data(), B, T);
    (void)base_m;

    /* Snapshot analytical grads before running finite-diff forward evaluations */
    std::vector<std::vector<float>> ana_grads(params_.size());
    for (size_t pi = 0; pi < params_.size(); ++pi) ana_grads[pi] = params_[pi]->grad;

    auto eval_total_loss = [&]() -> double {
        zero_grad();
        auto m = forward_backward(xb.data(), yb.data(), B, T);
        return m.total_loss;
    };

    for (size_t pi = 0; pi < params_.size(); ++pi) {
        PulseParam* p = params_[pi];
        int n_samp = std::min(3, (int)p->data.size());
        for (int s = 0; s < n_samp; ++s) {
            size_t idx = (p->data.size() <= 3) ? (size_t)s : ((size_t)rng() % p->data.size());
            float orig = p->data[idx];

            p->data[idx] = orig + eps;
            std::vector<uint8_t> m_plus;
            (void)forward_eval(xb.data(), yb.data(), B, T, &m_plus);
            double lp = eval_total_loss();

            p->data[idx] = orig - eps;
            std::vector<uint8_t> m_minus;
            (void)forward_eval(xb.data(), yb.data(), B, T, &m_minus);
            double lm = eval_total_loss();

            p->data[idx] = orig;

            /* Skip rare sample that crossed discrete hard pulse flip p=0.5 between +eps and -eps */
            if (m_plus != m_minus) continue;

            float num_g = (float)((lp - lm) / (2.0 * (double)eps));
            float ana_g = ana_grads[pi][idx];
            float abs_e = fabsf(num_g - ana_g);
            float denom = std::max(1e-3f, std::max(fabsf(num_g), fabsf(ana_g)));
            float rel_e = abs_e / denom;

            res.n_checked += 1;
            if (abs_e > res.max_abs_err) res.max_abs_err = abs_e;
            if (rel_e > res.max_rel_err) {
                res.max_rel_err = rel_e;
                res.worst_param = p->name;
            }
        }
    }

    cfg_.stop_grad_surprise = saved_sg;
    zero_grad();
    res.passed = (res.n_checked >= 20) && (res.max_rel_err < 2.5e-2f || res.max_abs_err < 5e-4f);
    return res;
}

} // namespace dicernn
