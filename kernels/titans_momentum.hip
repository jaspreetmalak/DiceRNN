/* Native Titans 2nd-Order Surprise Momentum (S_t, M_t) GPU Kernels (DH=64, CKPT_STRIDE=16) */
#include "dicernn_gpu_common.cuh"

#define DH 64
#define CKPT_STRIDE 16
#define NUM_WAVES 2

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

extern "C" __global__ void titans_fwd_kernel(
    const float* __restrict__ q,          // [BH, T, DH]
    const float* __restrict__ k,          // [BH, T, DH]
    const float* __restrict__ v,          // [BH, T, DH]
    const float* __restrict__ gamma,      // [BH, T, DH] memory retention
    const float* __restrict__ beta,       // [BH, T] surprise write rate in (0, 2)
    const float* __restrict__ eta,        // [BH, T] momentum decay in (0, 1)
    const unsigned char* __restrict__ reset_mask, // [B, T]
    float* __restrict__ y,                // [BH, T, DH]
    float* __restrict__ s_ckpt,           // [BH, num_chunks, DH, DH]
    float* __restrict__ m_ckpt,           // [BH, num_chunks, DH, DH]
    int H, int T, int num_chunks
) {
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int j = threadIdx.x;

    __shared__ float q_s[DH], k_s[DH], g_s[DH];
    float S[DH];
    float M[DH];
    #pragma unroll
    for (int r = 0; r < DH; ++r) { S[r] = 0.0f; M[r] = 0.0f; }

    const long long base_bh = (long long)bh * T * DH;
    const long long base_sc = (long long)bh * T;
    const long long base_rst = (long long)b * T;
    const long long base_ckpt = (long long)bh * num_chunks * DH * DH;

    for (int t = 0; t < T; ++t) {
        if ((t % CKPT_STRIDE) == 0) {
            const int c = t / CKPT_STRIDE;
            const long long ck_off = base_ckpt + (long long)c * DH * DH;
            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                s_ckpt[ck_off + r * DH + j] = S[r];
                m_ckpt[ck_off + r * DH + j] = M[r];
            }
        }
        if (reset_mask[base_rst + t] != 0) {
            #pragma unroll
            for (int r = 0; r < DH; ++r) { S[r] = 0.0f; M[r] = 0.0f; }
        }

        const long long off = base_bh + (long long)t * DH + j;
        q_s[j] = q[off];
        k_s[j] = k[off];
        g_s[j] = gamma[off];
        const float v_j = v[off];
        const float beta_t = beta[base_sc + t];
        const float eta_t = eta[base_sc + t];
        __syncthreads();

        float pred_j = 0.0f;
        #pragma unroll
        for (int r = 0; r < DH; ++r) {
            float s_dec = S[r] * g_s[r];
            S[r] = s_dec;
            pred_j = fmaf(k_s[r], s_dec, pred_j);
        }
        const float delta_j = beta_t * (v_j - pred_j);
        float y_j = 0.0f;
        #pragma unroll
        for (int r = 0; r < DH; ++r) {
            float m_new = fmaf(k_s[r], delta_j, eta_t * M[r]);
            M[r] = m_new;
            float s_new = S[r] + m_new;
            S[r] = s_new;
            y_j = fmaf(q_s[r], s_new, y_j);
        }
        y[off] = y_j;
        __syncthreads();
    }
}

extern "C" __global__ void titans_bwd_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ eta,
    const unsigned char* __restrict__ reset_mask,
    const float* __restrict__ dy,
    const float* __restrict__ s_ckpt,
    const float* __restrict__ m_ckpt,
    float* __restrict__ s_scratch,
    float* __restrict__ m_scratch,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta,
    float* __restrict__ deta,
    int H, int T, int num_chunks
) {
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int j = threadIdx.x;
    const int wave = j >> 5;
    const int lane = j & 31;

    __shared__ float q_s[DH], k_s[DH], g_s[DH];
    __shared__ float red_dq[NUM_WAVES][DH];
    __shared__ float red_dk[NUM_WAVES][DH];
    __shared__ float red_dg[NUM_WAVES][DH];
    __shared__ float red_db[NUM_WAVES];
    __shared__ float red_de[NUM_WAVES];

    // Keep only dS and dM persistently in registers (128 VGPRs for DH=64 -> zero spill!)
    float dS[DH];
    float dM[DH];
    #pragma unroll
    for (int r = 0; r < DH; ++r) { dS[r] = 0.0f; dM[r] = 0.0f; }

    const long long base_bh = (long long)bh * T * DH;
    const long long base_sc = (long long)bh * T;
    const long long base_rst = (long long)b * T;
    const long long base_ckpt = (long long)bh * num_chunks * DH * DH;
    const long long base_scr = (long long)bh * CKPT_STRIDE * DH * DH;

    for (int c = num_chunks - 1; c >= 0; --c) {
        const int t0 = c * CKPT_STRIDE;
        const int t1 = (t0 + CKPT_STRIDE < T) ? (t0 + CKPT_STRIDE) : T;
        const int L = t1 - t0;

        // 1. Replay chunk forward using L2-hot scratch (no extra persistent register arrays!)
        const long long ck_off = base_ckpt + (long long)c * DH * DH;
        for (int s = 0; s < L; ++s) {
            const int t = t0 + s;
            const unsigned char rst_t = reset_mask[base_rst + t];
            const long long scr_cur = base_scr + (long long)s * DH * DH;
            const long long scr_nxt = base_scr + (long long)(s + 1) * DH * DH;

            const long long off = base_bh + (long long)t * DH + j;
            k_s[j] = k[off];
            g_s[j] = gamma[off];
            const float v_j = v[off];
            const float beta_t = beta[base_sc + t];
            const float eta_t = eta[base_sc + t];
            __syncthreads();

            float pred_j = 0.0f;
            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                float sp = (s == 0) ? s_ckpt[ck_off + r * DH + j] : s_scratch[scr_cur + r * DH + j];
                float mp = (s == 0) ? m_ckpt[ck_off + r * DH + j] : m_scratch[scr_cur + r * DH + j];
                if (rst_t != 0) { sp = 0.0f; mp = 0.0f; }
                // Store post-reset S_prev, M_prev at slot s
                s_scratch[scr_cur + r * DH + j] = sp;
                m_scratch[scr_cur + r * DH + j] = mp;
                pred_j = fmaf(k_s[r], sp * g_s[r], pred_j);
            }
            const float delta_j = beta_t * (v_j - pred_j);
            if (s + 1 < L) {
                #pragma unroll
                for (int r = 0; r < DH; ++r) {
                    const float sp = s_scratch[scr_cur + r * DH + j];
                    const float mp = m_scratch[scr_cur + r * DH + j];
                    const float m_new = fmaf(k_s[r], delta_j, eta_t * mp);
                    const float s_new = sp * g_s[r] + m_new;
                    s_scratch[scr_nxt + r * DH + j] = s_new;
                    m_scratch[scr_nxt + r * DH + j] = m_new;
                }
            }
            __syncthreads();
        }

        // 2. Sweep chunk backwards
        for (int s = L - 1; s >= 0; --s) {
            const int t = t0 + s;
            const long long off = base_bh + (long long)t * DH + j;
            const long long scr_cur = base_scr + (long long)s * DH * DH;

            q_s[j] = q[off];
            k_s[j] = k[off];
            g_s[j] = gamma[off];
            const float v_j = v[off];
            const float dy_j = dy[off];
            const float beta_t = beta[base_sc + t];
            const float eta_t = eta[base_sc + t];
            const unsigned char rst_t = reset_mask[base_rst + t];
            __syncthreads();

            float pred_j = 0.0f;
            float ddelta_j = 0.0f;
            float deta_j = 0.0f;
            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                const float sp = s_scratch[scr_cur + r * DH + j];
                const float mp = m_scratch[scr_cur + r * DH + j];
                pred_j = fmaf(k_s[r], sp * g_s[r], pred_j);
                const float ds_t = fmaf(q_s[r], dy_j, dS[r]);
                const float dm_t = dM[r] + ds_t;
                dS[r] = ds_t;
                dM[r] = dm_t;
                ddelta_j = fmaf(k_s[r], dm_t, ddelta_j);
                deta_j = fmaf(dm_t, mp, deta_j);
            }

            const float err_j = v_j - pred_j;
            const float delta_j = beta_t * err_j;
            const float dv_j = beta_t * ddelta_j;
            const float dpred_j = -dv_j;
            dv[off] = dv_j;

            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                const float sp = s_scratch[scr_cur + r * DH + j];
                const float mp = m_scratch[scr_cur + r * DH + j];
                const float g_r = g_s[r];
                const float k_r = k_s[r];
                const float s_dec = sp * g_r;
                const float m_new = fmaf(k_r, delta_j, eta_t * mp);
                const float s_new = s_dec + m_new;
                const float ds_t = dS[r];
                const float dm_t = dM[r];
                const float ds_dec = fmaf(k_r, dpred_j, ds_t);

                float vq = wave32_sum(s_new * dy_j);
                float vk = wave32_sum(fmaf(dm_t, delta_j, s_dec * dpred_j));
                float vg = wave32_sum(ds_dec * sp);

                if (lane == 0) {
                    red_dq[wave][r] = vq;
                    red_dk[wave][r] = vk;
                    red_dg[wave][r] = vg;
                }

                dS[r] = (rst_t != 0) ? 0.0f : (g_r * ds_dec);
                dM[r] = (rst_t != 0) ? 0.0f : (eta_t * dm_t);
            }

            float vb = wave32_sum(err_j * ddelta_j);
            float ve = wave32_sum(deta_j);
            if (lane == 0) {
                red_db[wave] = vb;
                red_de[wave] = ve;
            }
            __syncthreads();

            float sq = red_dq[0][j], sk = red_dk[0][j], sg = red_dg[0][j];
            #if NUM_WAVES == 2
            sq += red_dq[1][j]; sk += red_dk[1][j]; sg += red_dg[1][j];
            #endif
            dq[off] = sq;
            dk[off] = sk;
            dgamma[off] = sg;

            if (j == 0) {
                float sb = red_db[0], se = red_de[0];
                #if NUM_WAVES == 2
                sb += red_db[1]; se += red_de[1];
                #endif
                dbeta[base_sc + t] = sb;
                deta[base_sc + t] = se;
            }
            __syncthreads();
        }
    }
}
