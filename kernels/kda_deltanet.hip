/* Native Wave32/Warp32 KDA-DeltaNet Forward & Backward GPU Kernels (DH=64, CKPT_STRIDE=16) */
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

extern "C" __global__ void kda_fwd_kernel(
    const float* __restrict__ q,          // [BH, T, DH]
    const float* __restrict__ k,          // [BH, T, DH]
    const float* __restrict__ v,          // [BH, T, DH]
    const float* __restrict__ gamma,      // [BH, T, DH]
    const float* __restrict__ beta,       // [BH, T]
    const unsigned char* __restrict__ reset_mask, // [B, T] (1 = reset state before step t)
    float* __restrict__ y,                // [BH, T, DH]
    float* __restrict__ s_ckpt,           // [BH, num_chunks, DH, DH]
    int H,
    int T,
    int num_chunks
) {
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int j = threadIdx.x; // owns column j of S[0..DH-1, j] in VGPR registers!

    __shared__ float q_s[DH];
    __shared__ float k_s[DH];
    __shared__ float g_s[DH];

    float S[DH];
    #pragma unroll
    for (int r = 0; r < DH; ++r) S[r] = 0.0f;

    const long long base_bh = (long long)bh * T * DH;
    const long long base_beta = (long long)bh * T;
    const long long base_rst = (long long)b * T;
    const long long base_ckpt = (long long)bh * num_chunks * DH * DH;

    for (int t = 0; t < T; ++t) {
        // Save checkpoint S at start of every CKPT_STRIDE steps (pre-reset!)
        if ((t % CKPT_STRIDE) == 0) {
            const int c = t / CKPT_STRIDE;
            const long long ck_off = base_ckpt + (long long)c * DH * DH;
            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                s_ckpt[ck_off + r * DH + j] = S[r];
            }
        }

        if (reset_mask[base_rst + t] != 0) {
            #pragma unroll
            for (int r = 0; r < DH; ++r) S[r] = 0.0f;
        }

        const long long off = base_bh + (long long)t * DH + j;
        q_s[j] = q[off];
        k_s[j] = k[off];
        g_s[j] = gamma[off];
        const float v_j = v[off];
        const float beta_t = beta[base_beta + t];
        __syncthreads();

        // Register-resident vector decay + key prediction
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
            float s_new = fmaf(k_s[r], delta_j, S[r]);
            S[r] = s_new;
            y_j = fmaf(q_s[r], s_new, y_j);
        }

        y[off] = y_j;
        __syncthreads();
    }
}

extern "C" __global__ void kda_bwd_kernel(
    const float* __restrict__ q,          // [BH, T, DH]
    const float* __restrict__ k,          // [BH, T, DH]
    const float* __restrict__ v,          // [BH, T, DH]
    const float* __restrict__ gamma,      // [BH, T, DH]
    const float* __restrict__ beta,       // [BH, T]
    const unsigned char* __restrict__ reset_mask, // [B, T]
    const float* __restrict__ dy,         // [BH, T, DH]
    const float* __restrict__ s_ckpt,     // [BH, num_chunks, DH, DH]
    float* __restrict__ s_scratch,        // [BH, CKPT_STRIDE, DH, DH]
    float* __restrict__ dq,               // [BH, T, DH]
    float* __restrict__ dk,               // [BH, T, DH]
    float* __restrict__ dv,               // [BH, T, DH]
    float* __restrict__ dgamma,           // [BH, T, DH]
    float* __restrict__ dbeta,            // [BH, T]
    int H,
    int T,
    int num_chunks
) {
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int j = threadIdx.x;
    const int wave = j >> 5;
    const int lane = j & 31;

    __shared__ float q_s[DH];
    __shared__ float k_s[DH];
    __shared__ float g_s[DH];
    __shared__ float red_dq[NUM_WAVES][DH];
    __shared__ float red_dk[NUM_WAVES][DH];
    __shared__ float red_dg[NUM_WAVES][DH];
    __shared__ float red_db[NUM_WAVES];

    float S[DH];
    float dS[DH];
    #pragma unroll
    for (int r = 0; r < DH; ++r) dS[r] = 0.0f;

    const long long base_bh = (long long)bh * T * DH;
    const long long base_beta = (long long)bh * T;
    const long long base_rst = (long long)b * T;
    const long long base_ckpt = (long long)bh * num_chunks * DH * DH;
    const long long base_scr = (long long)bh * CKPT_STRIDE * DH * DH;

    // Iterate chunks backwards from num_chunks - 1 down to 0
    for (int c = num_chunks - 1; c >= 0; --c) {
        const int t0 = c * CKPT_STRIDE;
        const int t1 = (t0 + CKPT_STRIDE < T) ? (t0 + CKPT_STRIDE) : T;
        const int L = t1 - t0;

        // 1. Load chunk-start checkpoint S into registers
        const long long ck_off = base_ckpt + (long long)c * DH * DH;
        #pragma unroll
        for (int r = 0; r < DH; ++r) {
            S[r] = s_ckpt[ck_off + r * DH + j];
        }

        // 2. Replay chunk forward, saving post-reset S_prev into L2-hot per-block scratch
        for (int s = 0; s < L; ++s) {
            const int t = t0 + s;
            if (reset_mask[base_rst + t] != 0) {
                #pragma unroll
                for (int r = 0; r < DH; ++r) S[r] = 0.0f;
            }
            const long long scr_off = base_scr + (long long)s * DH * DH;
            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                s_scratch[scr_off + r * DH + j] = S[r];
            }

            const long long off = base_bh + (long long)t * DH + j;
            k_s[j] = k[off];
            g_s[j] = gamma[off];
            const float v_j = v[off];
            const float beta_t = beta[base_beta + t];
            __syncthreads();

            float pred_j = 0.0f;
            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                float s_dec = S[r] * g_s[r];
                S[r] = s_dec;
                pred_j = fmaf(k_s[r], s_dec, pred_j);
            }
            const float delta_j = beta_t * (v_j - pred_j);
            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                S[r] = fmaf(k_s[r], delta_j, S[r]);
            }
            __syncthreads();
        }

        // 3. Sweep chunk backwards computing exact gradients with Wave32 __shfl_xor reductions
        for (int s = L - 1; s >= 0; --s) {
            const int t = t0 + s;
            const long long off = base_bh + (long long)t * DH + j;
            const long long scr_off = base_scr + (long long)s * DH * DH;

            q_s[j] = q[off];
            k_s[j] = k[off];
            g_s[j] = gamma[off];
            const float v_j = v[off];
            const float dy_j = dy[off];
            const float beta_t = beta[base_beta + t];
            const unsigned char rst_t = reset_mask[base_rst + t];
            __syncthreads();

            // Load S_prev into S[], compute pred_j, delta_j, update dS += q * dy, compute ddelta_j
            float pred_j = 0.0f;
            float ddelta_j = 0.0f;
            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                const float sp = s_scratch[scr_off + r * DH + j];
                S[r] = sp;
                const float s_dec = sp * g_s[r];
                pred_j = fmaf(k_s[r], s_dec, pred_j);
                const float ds_t = fmaf(q_s[r], dy_j, dS[r]);
                dS[r] = ds_t;
                ddelta_j = fmaf(k_s[r], ds_t, ddelta_j);
            }

            const float err_j = v_j - pred_j;
            const float delta_j = beta_t * err_j;
            const float dv_j = beta_t * ddelta_j;
            const float dpred_j = -dv_j;
            dv[off] = dv_j;

            // Wave32 butterfly reductions across j for dq[r], dk[r], dgamma[r], and propagate dS
            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                const float sp = S[r];
                const float g_r = g_s[r];
                const float k_r = k_s[r];
                const float s_dec = sp * g_r;
                const float s_new = fmaf(k_r, delta_j, s_dec);
                const float ds_t = dS[r];
                const float ds_dec = fmaf(k_r, dpred_j, ds_t);

                float vq = wave32_sum(s_new * dy_j);
                float vk = wave32_sum(fmaf(ds_t, delta_j, s_dec * dpred_j));
                float vg = wave32_sum(ds_dec * sp);

                if (lane == 0) {
                    red_dq[wave][r] = vq;
                    red_dk[wave][r] = vk;
                    red_dg[wave][r] = vg;
                }

                // Propagate dS backwards (zeroing cleanly if reset happened before step t)
                dS[r] = (rst_t != 0) ? 0.0f : (g_r * ds_dec);
            }

            float vb = wave32_sum(err_j * ddelta_j);
            if (lane == 0) red_db[wave] = vb;
            __syncthreads();

            float sq = red_dq[0][j];
            float sk = red_dk[0][j];
            float sg = red_dg[0][j];
            #if NUM_WAVES == 2
            sq += red_dq[1][j];
            sk += red_dk[1][j];
            sg += red_dg[1][j];
            #endif
            dq[off] = sq;
            dk[off] = sk;
            dgamma[off] = sg;

            if (j == 0) {
                float sb = red_db[0];
                #if NUM_WAVES == 2
                sb += red_db[1];
                #endif
                dbeta[base_beta + t] = sb;
            }
            __syncthreads();
        }
    }
}
