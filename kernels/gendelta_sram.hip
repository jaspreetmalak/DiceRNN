/* Native Zero-DRAM-Scratch SRAM BF16 GenDelta Decoupled Delta-Rule GPU Kernels (DH=64 or DH=128) */
#include "dicernn_gpu_common.cuh"

#ifndef DH
#define DH 64
#endif
#ifndef CKPT_STRIDE
#define CKPT_STRIDE 4
#endif
#ifndef NUM_WAVES
#define NUM_WAVES 2
#endif
#ifndef TY
#define TY 2
#endif
#ifndef RPT
#define RPT 32
#endif
#ifndef USE_BF16_STATE
#define USE_BF16_STATE 1
#endif

#if USE_BF16_STATE
typedef unsigned short state_t;
__device__ __forceinline__ state_t f32_to_state(float f) {
    unsigned int u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}
__device__ __forceinline__ float state_to_f32(state_t h) {
    return __uint_as_float(((unsigned int)h) << 16);
}
#else
typedef float state_t;
__device__ __forceinline__ state_t f32_to_state(float f) { return f; }
__device__ __forceinline__ float state_to_f32(state_t f) { return f; }
#endif

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ void wave32_sum4(float &v0, float &v1, float &v2, float &v3) {
    v0 += __shfl_xor(v0, 16, 32); v1 += __shfl_xor(v1, 16, 32); v2 += __shfl_xor(v2, 16, 32); v3 += __shfl_xor(v3, 16, 32);
    v0 += __shfl_xor(v0,  8, 32); v1 += __shfl_xor(v1,  8, 32); v2 += __shfl_xor(v2,  8, 32); v3 += __shfl_xor(v3,  8, 32);
    v0 += __shfl_xor(v0,  4, 32); v1 += __shfl_xor(v1,  4, 32); v2 += __shfl_xor(v2,  4, 32); v3 += __shfl_xor(v3,  4, 32);
    v0 += __shfl_xor(v0,  2, 32); v1 += __shfl_xor(v1,  2, 32); v2 += __shfl_xor(v2,  2, 32); v3 += __shfl_xor(v3,  2, 32);
    v0 += __shfl_xor(v0,  1, 32); v1 += __shfl_xor(v1,  1, 32); v2 += __shfl_xor(v2,  1, 32); v3 += __shfl_xor(v3,  1, 32);
}

extern "C" __global__ void gendelta_fwd_sram_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ a,
    const float* __restrict__ v,
    const float* __restrict__ gamma,
    const float* __restrict__ beta_e,
    const float* __restrict__ beta_w,
    const unsigned char* __restrict__ reset_mask,
    float* __restrict__ y,
    state_t* __restrict__ s_ckpt,
    int H, int T, int num_chunks
) {
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int j = threadIdx.x;
    const int ty = threadIdx.y;
    const int r0 = ty * RPT;

    __shared__ float q_s[DH], k_s[DH], a_s[DH], g_s[DH];
    __shared__ float red_pred[TY][DH];
    __shared__ float red_y[TY][DH];
    float S[RPT];
    #pragma unroll
    for (int rr = 0; rr < RPT; ++rr) S[rr] = 0.0f;

    const long long base_bh = (long long)bh * T * DH;
    const long long base_sc = (long long)bh * T;
    const long long base_rst = (long long)b * T;
    const long long base_ckpt = (long long)bh * num_chunks * DH * DH;

    for (int t = 0; t < T; ++t) {
        if ((t % CKPT_STRIDE) == 0) {
            const int c = t / CKPT_STRIDE;
            const long long ck_off = base_ckpt + (long long)c * DH * DH;
            #pragma unroll
            for (int rr = 0; rr < RPT; ++rr) s_ckpt[ck_off + (r0 + rr) * DH + j] = f32_to_state(S[rr]);
        }
        if (reset_mask[base_rst + t] != 0) {
            #pragma unroll
            for (int rr = 0; rr < RPT; ++rr) S[rr] = 0.0f;
        }

        const long long off = base_bh + (long long)t * DH + j;
        if (ty == 0) {
            q_s[j] = q[off];
            k_s[j] = k[off];
            a_s[j] = a[off];
            g_s[j] = gamma[off];
        }
        const float v_j = v[off];
        const float be = beta_e[base_sc + t];
        const float bw = beta_w[base_sc + t];
        __syncthreads();

        float p_part = 0.0f;
        #pragma unroll
        for (int rr = 0; rr < RPT; ++rr) {
            const int r = r0 + rr;
            float s_dec = S[rr] * g_s[r];
            S[rr] = s_dec;
            p_part = fmaf(a_s[r], s_dec, p_part);
        }
        #if TY > 1
        red_pred[ty][j] = p_part;
        __syncthreads();
        float pred_j = red_pred[0][j];
        #pragma unroll
        for (int u = 1; u < TY; ++u) pred_j += red_pred[u][j];
        #else
        float pred_j = p_part;
        #endif

        const float erase_j = -be * pred_j;
        const float write_j = bw * v_j;
        float y_part = 0.0f;
        #pragma unroll
        for (int rr = 0; rr < RPT; ++rr) {
            const int r = r0 + rr;
            float s_new = fmaf(k_s[r], write_j, fmaf(a_s[r], erase_j, S[rr]));
            S[rr] = s_new;
            y_part = fmaf(q_s[r], s_new, y_part);
        }
        #if TY > 1
        red_y[ty][j] = y_part;
        __syncthreads();
        if (ty == 0) {
            float y_j = red_y[0][j];
            #pragma unroll
            for (int u = 1; u < TY; ++u) y_j += red_y[u][j];
            y[off] = y_j;
        }
        #else
        y[off] = y_part;
        __syncthreads();
        #endif
    }
}

extern "C" __global__ void gendelta_bwd_sram_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ a,
    const float* __restrict__ v,
    const float* __restrict__ gamma,
    const float* __restrict__ beta_e,
    const float* __restrict__ beta_w,
    const unsigned char* __restrict__ reset_mask,
    const float* __restrict__ dy,
    const state_t* __restrict__ s_ckpt,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ da,
    float* __restrict__ dv,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta_e,
    float* __restrict__ dbeta_w,
    int H, int T, int num_chunks
) {
#if CKPT_STRIDE > 2
    extern __shared__ unsigned char smem_raw[];
    state_t* smem_s = reinterpret_cast<state_t*>(smem_raw);
#endif

    const int bh = blockIdx.x;
    const int b = bh / H;
    const int j = threadIdx.x;
    const int ty = threadIdx.y;
    const int r0 = ty * RPT;
    const int wave = j >> 5;
    const int lane = j & 31;

    __shared__ float q_s[DH], k_s[DH], a_s[DH], g_s[DH];
    __shared__ float red_col[3][TY][DH];
    __shared__ float red_dq[NUM_WAVES][DH];
    __shared__ float red_dk[NUM_WAVES][DH];
    __shared__ float red_da[NUM_WAVES][DH];
    __shared__ float red_dg[NUM_WAVES][DH];
    __shared__ float red_dbe[NUM_WAVES];
    __shared__ float red_dbw[NUM_WAVES];

    float S[RPT];
    float dS[RPT];
    #pragma unroll
    for (int rr = 0; rr < RPT; ++rr) dS[rr] = 0.0f;

    const long long base_bh = (long long)bh * T * DH;
    const long long base_sc = (long long)bh * T;
    const long long base_rst = (long long)b * T;
    const long long base_ckpt = (long long)bh * num_chunks * DH * DH;

    for (int c = num_chunks - 1; c >= 0; --c) {
        const int t0 = c * CKPT_STRIDE;
        const int t1 = (t0 + CKPT_STRIDE < T) ? (t0 + CKPT_STRIDE) : T;
        const int L = t1 - t0;

        const long long ck_off = base_ckpt + (long long)c * DH * DH;
        #pragma unroll
        for (int rr = 0; rr < RPT; ++rr) S[rr] = state_to_f32(s_ckpt[ck_off + (r0 + rr) * DH + j]);

        // Forward replay [0 .. L-1]: keep s==L-1 live in registers, store ONLY s in [1..L-2] in SRAM!
        for (int s = 0; s < L; ++s) {
            const int t = t0 + s;
            if (reset_mask[base_rst + t] != 0) {
                #pragma unroll
                for (int rr = 0; rr < RPT; ++rr) S[rr] = 0.0f;
            }
            if (s == L - 1) break;
#if CKPT_STRIDE > 2
            if (s >= 1) {
                const int sm_off = (s - 1) * DH * DH;
                #pragma unroll
                for (int rr = 0; rr < RPT; ++rr) smem_s[sm_off + (r0 + rr) * DH + j] = f32_to_state(S[rr]);
            }
#endif

            const long long off = base_bh + (long long)t * DH + j;
            if (ty == 0) {
                k_s[j] = k[off];
                a_s[j] = a[off];
                g_s[j] = gamma[off];
            }
            const float v_j = v[off];
            const float be = beta_e[base_sc + t];
            const float bw = beta_w[base_sc + t];
            __syncthreads();

            float p_part = 0.0f;
            #pragma unroll
            for (int rr = 0; rr < RPT; ++rr) {
                const int r = r0 + rr;
                float s_dec = S[rr] * g_s[r];
                S[rr] = s_dec;
                p_part = fmaf(a_s[r], s_dec, p_part);
            }
            #if TY > 1
            red_col[0][ty][j] = p_part;
            __syncthreads();
            float pred_j = red_col[0][0][j];
            #pragma unroll
            for (int u = 1; u < TY; ++u) pred_j += red_col[0][u][j];
            #else
            float pred_j = p_part;
            #endif

            const float erase_j = -be * pred_j;
            const float write_j = bw * v_j;
            #pragma unroll
            for (int rr = 0; rr < RPT; ++rr) {
                const int r = r0 + rr;
                S[rr] = fmaf(k_s[r], write_j, fmaf(a_s[r], erase_j, S[rr]));
            }
            __syncthreads();
        }

        // Backward sweep [L-1 .. 0]: ZERO global DRAM s_scratch reads!
        for (int s = L - 1; s >= 0; --s) {
            const int t = t0 + s;
            const long long off = base_bh + (long long)t * DH + j;
            const unsigned char rst_t = reset_mask[base_rst + t];

            if (ty == 0) {
                q_s[j] = q[off];
                k_s[j] = k[off];
                a_s[j] = a[off];
                g_s[j] = gamma[off];
            }
            const float v_j = v[off];
            const float dy_j = dy[off];
            const float be = beta_e[base_sc + t];
            const float bw = beta_w[base_sc + t];
            __syncthreads();

            if (s < L - 1) {
#if CKPT_STRIDE > 2
                if (s >= 1) {
                    const int sm_off = (s - 1) * DH * DH;
                    #pragma unroll
                    for (int rr = 0; rr < RPT; ++rr) S[rr] = state_to_f32(smem_s[sm_off + (r0 + rr) * DH + j]);
                } else
#endif
                {
                    if (rst_t != 0) {
                        #pragma unroll
                        for (int rr = 0; rr < RPT; ++rr) S[rr] = 0.0f;
                    } else {
                        #pragma unroll
                        for (int rr = 0; rr < RPT; ++rr) S[rr] = state_to_f32(s_ckpt[ck_off + (r0 + rr) * DH + j]);
                    }
                }
            }

            float p_pred = 0.0f;
            float p_w = 0.0f;
            float p_e = 0.0f;
            #pragma unroll
            for (int rr = 0; rr < RPT; ++rr) {
                const int r = r0 + rr;
                const float sp = S[rr];
                const float s_dec = sp * g_s[r];
                p_pred = fmaf(a_s[r], s_dec, p_pred);
                const float ds_t = fmaf(q_s[r], dy_j, dS[rr]);
                dS[rr] = ds_t;
                p_w = fmaf(k_s[r], ds_t, p_w);
                p_e = fmaf(a_s[r], ds_t, p_e);
            }
            #if TY > 1
            red_col[0][ty][j] = p_pred;
            red_col[1][ty][j] = p_w;
            red_col[2][ty][j] = p_e;
            __syncthreads();
            float pred_j = red_col[0][0][j];
            float p_write_j = red_col[1][0][j];
            float p_erase_j = red_col[2][0][j];
            #pragma unroll
            for (int u = 1; u < TY; ++u) {
                pred_j += red_col[0][u][j];
                p_write_j += red_col[1][u][j];
                p_erase_j += red_col[2][u][j];
            }
            #else
            float pred_j = p_pred;
            float p_write_j = p_w;
            float p_erase_j = p_e;
            #endif

            const float erase_j = -be * pred_j;
            const float write_j = bw * v_j;
            const float dpred_j = -be * p_erase_j;
            if (ty == 0) dv[off] = bw * p_write_j;

            #pragma unroll
            for (int rr = 0; rr < RPT; ++rr) {
                const int r = r0 + rr;
                const float sp = S[rr];
                const float g_r = g_s[r];
                const float a_r = a_s[r];
                const float k_r = k_s[r];
                const float s_dec = sp * g_r;
                const float s_new = fmaf(k_r, write_j, fmaf(a_r, erase_j, s_dec));
                const float ds_t = dS[rr];
                const float ds_dec = fmaf(a_r, dpred_j, ds_t);

                float vq = s_new * dy_j;
                float vk = ds_t * write_j;
                float va = fmaf(ds_t, erase_j, s_dec * dpred_j);
                float vg = ds_dec * sp;
                wave32_sum4(vq, vk, va, vg);

                if (lane == 0) {
                    red_dq[wave][r] = vq;
                    red_dk[wave][r] = vk;
                    red_da[wave][r] = va;
                    red_dg[wave][r] = vg;
                }
                dS[rr] = (rst_t != 0) ? 0.0f : (g_r * ds_dec);
            }

            if (ty == 0) {
                float vbe = wave32_sum(-pred_j * p_erase_j);
                float vbw = wave32_sum(v_j * p_write_j);
                if (lane == 0) {
                    red_dbe[wave] = vbe;
                    red_dbw[wave] = vbw;
                }
            }
            __syncthreads();

            if (ty == 0) {
                float sq = red_dq[0][j], sk = red_dk[0][j], sa = red_da[0][j], sg = red_dg[0][j];
                #pragma unroll
                for (int w = 1; w < NUM_WAVES; ++w) {
                    sq += red_dq[w][j]; sk += red_dk[w][j]; sa += red_da[w][j]; sg += red_dg[w][j];
                }
                dq[off] = sq;
                dk[off] = sk;
                da[off] = sa;
                dgamma[off] = sg;

                if (j == 0) {
                    float sbe = red_dbe[0], sbw = red_dbw[0];
                    #pragma unroll
                    for (int w = 1; w < NUM_WAVES; ++w) {
                        sbe += red_dbe[w]; sbw += red_dbw[w];
                    }
                    dbeta_e[base_sc + t] = sbe;
                    dbeta_w[base_sc + t] = sbw;
                }
            }
        }
    }
}
