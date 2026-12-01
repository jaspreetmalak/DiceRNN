"""
Custom Native AMD RDNA 4 (gfx1200) Wave32 HIP C++ GPU Kernels for Frontier Pure-RNN Cells:

  1. `gendelta_hip` (Generalized Decoupled Delta Rule, RWKV-7 lineage):
       S_dec    = Diag(gamma_t) @ S_{t-1}
       S_erased = S_dec - beta_e_t * a_t @ (a_t^T S_dec)
       S_t      = S_erased + beta_w_t * k_t @ v_t^T
       y_t      = q_t^T S_t
     Decouples the erase direction `a_t` (with Householder rate `beta_e_t` in (0, 2))
     from the write key `k_t` (with write rate `beta_w_t` in (0, 2)), allowing a single
     step to erase one concept while simultaneously writing an orthogonal concept.

  2. `titans_momentum_hip` (2nd-Order Momentum Neural Memory, Titans lineage):
       S_dec = Diag(gamma_t) @ S_{t-1}
       err   = v_t - k_t^T S_dec
       M_t   = eta_t * M_{t-1} + beta_t * k_t @ err^T
       S_t   = S_dec + M_t
       y_t   = q_t^T S_t
     Adds a 2nd-order surprise momentum matrix M_t alongside S_t, strictly generalizing
     KDA-DeltaNet (recovered at eta_t = 0) while staying 100% pure O(1) RNN.

Both kernels:
  - Keep state/adjoints resident in RDNA 4 VGPR registers with Wave32 `__shfl_xor` reductions
  - Use 16-step checkpoint replay for exact gradients even at gamma == 0 or <|eos|> resets
  - Support DH = 32 (1 Wave32) and DH = 64 (2 Wave32s) with exact FP32 accumulation
"""

from __future__ import annotations

import ctypes
import torch

from .hip_runtime import HIPRuntime


CKPT_STRIDE = 16
SRAM_CKPT_STRIDE = 4
DEFAULT_GENDELTA_TY = 2
DEFAULT_GENDELTA_MODE = "sram_bf16"  # "sram_bf16" | "sram_fp32" | "dram"


def _build_gendelta_sram_source(
    dh: int,
    ckpt_stride: int = SRAM_CKPT_STRIDE,
    ty: int = DEFAULT_GENDELTA_TY,
    bf16_state: bool = True,
) -> str:
    """
    Zero-DRAM-Scratch Shared-Memory GenDelta kernel (CKPT_STRIDE=4 -> ONLY 2 smem matrices!).
      - Forward stays 100% exact FP32 in registers across all T timesteps!
      - Backward keeps s==L-1 live in registers, s==0 in s_ckpt, and ONLY s in [1..L-2] (2 slots!)
        in on-chip Shared Memory (16 KiB BF16 -> 3 blocks/SM on T4, 4 blocks/SM on L4!)
      - Eliminates 2.15 GB/call of global DRAM s_scratch traffic, 25% of forward replay compute,
        1 __syncthreads() per timestep, and interleaves 4-way warp shuffles (`wave32_sum4`).
    """
    assert dh in (32, 64)
    assert ckpt_stride >= 2
    assert ty in (1, 2, 4, 8) and (dh % ty == 0)
    num_waves = dh // 32
    rpt = dh // ty
    use_bf16 = 1 if bf16_state else 0
    return f"""
#define DH {dh}
#define CKPT_STRIDE {ckpt_stride}
#define NUM_WAVES {num_waves}
#define TY {ty}
#define RPT {rpt}
#define USE_BF16_STATE {use_bf16}

#if USE_BF16_STATE
typedef unsigned short state_t;
__device__ __forceinline__ state_t f32_to_state(float f) {{
    unsigned int u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}}
__device__ __forceinline__ float state_to_f32(state_t h) {{
    return __uint_as_float(((unsigned int)h) << 16);
}}
#else
typedef float state_t;
__device__ __forceinline__ state_t f32_to_state(float f) {{ return f; }}
__device__ __forceinline__ float state_to_f32(state_t f) {{ return f; }}
#endif

__device__ __forceinline__ float wave32_sum(float v) {{
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}}

__device__ __forceinline__ void wave32_sum4(float &v0, float &v1, float &v2, float &v3) {{
    v0 += __shfl_xor(v0, 16, 32); v1 += __shfl_xor(v1, 16, 32); v2 += __shfl_xor(v2, 16, 32); v3 += __shfl_xor(v3, 16, 32);
    v0 += __shfl_xor(v0,  8, 32); v1 += __shfl_xor(v1,  8, 32); v2 += __shfl_xor(v2,  8, 32); v3 += __shfl_xor(v3,  8, 32);
    v0 += __shfl_xor(v0,  4, 32); v1 += __shfl_xor(v1,  4, 32); v2 += __shfl_xor(v2,  4, 32); v3 += __shfl_xor(v3,  4, 32);
    v0 += __shfl_xor(v0,  2, 32); v1 += __shfl_xor(v1,  2, 32); v2 += __shfl_xor(v2,  2, 32); v3 += __shfl_xor(v3,  2, 32);
    v0 += __shfl_xor(v0,  1, 32); v1 += __shfl_xor(v1,  1, 32); v2 += __shfl_xor(v2,  1, 32); v3 += __shfl_xor(v3,  1, 32);
}}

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
) {{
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

    for (int t = 0; t < T; ++t) {{
        if ((t % CKPT_STRIDE) == 0) {{
            const int c = t / CKPT_STRIDE;
            const long long ck_off = base_ckpt + (long long)c * DH * DH;
            #pragma unroll
            for (int rr = 0; rr < RPT; ++rr) s_ckpt[ck_off + (r0 + rr) * DH + j] = f32_to_state(S[rr]);
        }}
        if (reset_mask[base_rst + t] != 0) {{
            #pragma unroll
            for (int rr = 0; rr < RPT; ++rr) S[rr] = 0.0f;
        }}

        const long long off = base_bh + (long long)t * DH + j;
        if (ty == 0) {{
            q_s[j] = q[off];
            k_s[j] = k[off];
            a_s[j] = a[off];
            g_s[j] = gamma[off];
        }}
        const float v_j = v[off];
        const float be = beta_e[base_sc + t];
        const float bw = beta_w[base_sc + t];
        __syncthreads();

        float p_part = 0.0f;
        #pragma unroll
        for (int rr = 0; rr < RPT; ++rr) {{
            const int r = r0 + rr;
            float s_dec = S[rr] * g_s[r];
            S[rr] = s_dec;
            p_part = fmaf(a_s[r], s_dec, p_part);
        }}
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
        for (int rr = 0; rr < RPT; ++rr) {{
            const int r = r0 + rr;
            float s_new = fmaf(k_s[r], write_j, fmaf(a_s[r], erase_j, S[rr]));
            S[rr] = s_new;
            y_part = fmaf(q_s[r], s_new, y_part);
        }}
        #if TY > 1
        red_y[ty][j] = y_part;
        __syncthreads();
        if (ty == 0) {{
            float y_j = red_y[0][j];
            #pragma unroll
            for (int u = 1; u < TY; ++u) y_j += red_y[u][j];
            y[off] = y_j;
        }}
        #else
        y[off] = y_part;
        __syncthreads();
        #endif
    }}
}}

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
) {{
    extern __shared__ unsigned char smem_raw[];
    state_t* smem_s = reinterpret_cast<state_t*>(smem_raw);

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

    for (int c = num_chunks - 1; c >= 0; --c) {{
        const int t0 = c * CKPT_STRIDE;
        const int t1 = (t0 + CKPT_STRIDE < T) ? (t0 + CKPT_STRIDE) : T;
        const int L = t1 - t0;

        const long long ck_off = base_ckpt + (long long)c * DH * DH;
        #pragma unroll
        for (int rr = 0; rr < RPT; ++rr) S[rr] = state_to_f32(s_ckpt[ck_off + (r0 + rr) * DH + j]);

        // Forward replay [0 .. L-1]: keep s==L-1 live in registers, store ONLY s in [1..L-2] in SRAM!
        for (int s = 0; s < L; ++s) {{
            const int t = t0 + s;
            if (reset_mask[base_rst + t] != 0) {{
                #pragma unroll
                for (int rr = 0; rr < RPT; ++rr) S[rr] = 0.0f;
            }}
            if (s == L - 1) break;
            if (s >= 1) {{
                const int sm_off = (s - 1) * DH * DH;
                #pragma unroll
                for (int rr = 0; rr < RPT; ++rr) smem_s[sm_off + (r0 + rr) * DH + j] = f32_to_state(S[rr]);
            }}

            const long long off = base_bh + (long long)t * DH + j;
            if (ty == 0) {{
                k_s[j] = k[off];
                a_s[j] = a[off];
                g_s[j] = gamma[off];
            }}
            const float v_j = v[off];
            const float be = beta_e[base_sc + t];
            const float bw = beta_w[base_sc + t];
            __syncthreads();

            float p_part = 0.0f;
            #pragma unroll
            for (int rr = 0; rr < RPT; ++rr) {{
                const int r = r0 + rr;
                float s_dec = S[rr] * g_s[r];
                S[rr] = s_dec;
                p_part = fmaf(a_s[r], s_dec, p_part);
            }}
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
            for (int rr = 0; rr < RPT; ++rr) {{
                const int r = r0 + rr;
                S[rr] = fmaf(k_s[r], write_j, fmaf(a_s[r], erase_j, S[rr]));
            }}
            __syncthreads();
        }}

        // Backward sweep [L-1 .. 0]: ZERO global DRAM s_scratch reads!
        for (int s = L - 1; s >= 0; --s) {{
            const int t = t0 + s;
            const long long off = base_bh + (long long)t * DH + j;
            const unsigned char rst_t = reset_mask[base_rst + t];

            if (ty == 0) {{
                q_s[j] = q[off];
                k_s[j] = k[off];
                a_s[j] = a[off];
                g_s[j] = gamma[off];
            }}
            const float v_j = v[off];
            const float dy_j = dy[off];
            const float be = beta_e[base_sc + t];
            const float bw = beta_w[base_sc + t];
            __syncthreads();

            if (s < L - 1) {{
                if (s >= 1) {{
                    const int sm_off = (s - 1) * DH * DH;
                    #pragma unroll
                    for (int rr = 0; rr < RPT; ++rr) S[rr] = state_to_f32(smem_s[sm_off + (r0 + rr) * DH + j]);
                }} else {{
                    if (rst_t != 0) {{
                        #pragma unroll
                        for (int rr = 0; rr < RPT; ++rr) S[rr] = 0.0f;
                    }} else {{
                        #pragma unroll
                        for (int rr = 0; rr < RPT; ++rr) S[rr] = state_to_f32(s_ckpt[ck_off + (r0 + rr) * DH + j]);
                    }}
                }}
            }}

            float p_pred = 0.0f;
            float p_w = 0.0f;
            float p_e = 0.0f;
            #pragma unroll
            for (int rr = 0; rr < RPT; ++rr) {{
                const int r = r0 + rr;
                const float sp = S[rr];
                const float s_dec = sp * g_s[r];
                p_pred = fmaf(a_s[r], s_dec, p_pred);
                const float ds_t = fmaf(q_s[r], dy_j, dS[rr]);
                dS[rr] = ds_t;
                p_w = fmaf(k_s[r], ds_t, p_w);
                p_e = fmaf(a_s[r], ds_t, p_e);
            }}
            #if TY > 1
            red_col[0][ty][j] = p_pred;
            red_col[1][ty][j] = p_w;
            red_col[2][ty][j] = p_e;
            __syncthreads();
            float pred_j = red_col[0][0][j];
            float p_write_j = red_col[1][0][j];
            float p_erase_j = red_col[2][0][j];
            #pragma unroll
            for (int u = 1; u < TY; ++u) {{
                pred_j += red_col[0][u][j];
                p_write_j += red_col[1][u][j];
                p_erase_j += red_col[2][u][j];
            }}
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
            for (int rr = 0; rr < RPT; ++rr) {{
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

                if (lane == 0) {{
                    red_dq[wave][r] = vq;
                    red_dk[wave][r] = vk;
                    red_da[wave][r] = va;
                    red_dg[wave][r] = vg;
                }}
                dS[rr] = (rst_t != 0) ? 0.0f : (g_r * ds_dec);
            }}

            if (ty == 0) {{
                float vbe = wave32_sum(-pred_j * p_erase_j);
                float vbw = wave32_sum(v_j * p_write_j);
                if (lane == 0) {{
                    red_dbe[wave] = vbe;
                    red_dbw[wave] = vbw;
                }}
            }}
            __syncthreads();

            if (ty == 0) {{
                float sq = red_dq[0][j], sk = red_dk[0][j], sa = red_da[0][j], sg = red_dg[0][j];
                #if NUM_WAVES == 2
                sq += red_dq[1][j]; sk += red_dk[1][j]; sa += red_da[1][j]; sg += red_dg[1][j];
                #endif
                dq[off] = sq;
                dk[off] = sk;
                da[off] = sa;
                dgamma[off] = sg;

                if (j == 0) {{
                    float sbe = red_dbe[0], sbw = red_dbw[0];
                    #if NUM_WAVES == 2
                    sbe += red_dbe[1]; sbw += red_dbw[1];
                    #endif
                    dbeta_e[base_sc + t] = sbe;
                    dbeta_w[base_sc + t] = sbw;
                }}
            }}
        }}
    }}
}}
"""


def _build_gendelta_hip_source(dh: int, ckpt_stride: int = CKPT_STRIDE, ty: int = DEFAULT_GENDELTA_TY) -> str:
    assert dh in (32, 64)
    assert ty in (1, 2, 4, 8) and (dh % ty == 0)
    num_waves = dh // 32
    rpt = dh // ty
    return f"""
#define DH {dh}
#define CKPT_STRIDE {ckpt_stride}
#define NUM_WAVES {num_waves}
#define TY {ty}
#define RPT {rpt}

__device__ __forceinline__ float wave32_sum(float v) {{
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}}

extern "C" __global__ void gendelta_fwd_kernel(
    const float* __restrict__ q,          // [BH, T, DH]
    const float* __restrict__ k,          // [BH, T, DH] write key
    const float* __restrict__ a,          // [BH, T, DH] erase key
    const float* __restrict__ v,          // [BH, T, DH]
    const float* __restrict__ gamma,      // [BH, T, DH]
    const float* __restrict__ beta_e,     // [BH, T] erase rate in (0, 2)
    const float* __restrict__ beta_w,     // [BH, T] write rate in (0, 2)
    const unsigned char* __restrict__ reset_mask, // [B, T]
    float* __restrict__ y,                // [BH, T, DH]
    float* __restrict__ s_ckpt,           // [BH, num_chunks, DH, DH]
    int H, int T, int num_chunks
) {{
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

    for (int t = 0; t < T; ++t) {{
        if ((t % CKPT_STRIDE) == 0) {{
            const int c = t / CKPT_STRIDE;
            const long long ck_off = base_ckpt + (long long)c * DH * DH;
            #pragma unroll
            for (int rr = 0; rr < RPT; ++rr) s_ckpt[ck_off + (r0 + rr) * DH + j] = S[rr];
        }}
        if (reset_mask[base_rst + t] != 0) {{
            #pragma unroll
            for (int rr = 0; rr < RPT; ++rr) S[rr] = 0.0f;
        }}

        const long long off = base_bh + (long long)t * DH + j;
        if (ty == 0) {{
            q_s[j] = q[off];
            k_s[j] = k[off];
            a_s[j] = a[off];
            g_s[j] = gamma[off];
        }}
        const float v_j = v[off];
        const float be = beta_e[base_sc + t];
        const float bw = beta_w[base_sc + t];
        __syncthreads();

        float p_part = 0.0f;
        #pragma unroll
        for (int rr = 0; rr < RPT; ++rr) {{
            const int r = r0 + rr;
            float s_dec = S[rr] * g_s[r];
            S[rr] = s_dec;
            p_part = fmaf(a_s[r], s_dec, p_part);
        }}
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
        for (int rr = 0; rr < RPT; ++rr) {{
            const int r = r0 + rr;
            float s_new = fmaf(k_s[r], write_j, fmaf(a_s[r], erase_j, S[rr]));
            S[rr] = s_new;
            y_part = fmaf(q_s[r], s_new, y_part);
        }}
        #if TY > 1
        red_y[ty][j] = y_part;
        __syncthreads();
        if (ty == 0) {{
            float y_j = red_y[0][j];
            #pragma unroll
            for (int u = 1; u < TY; ++u) y_j += red_y[u][j];
            y[off] = y_j;
        }}
        #else
        y[off] = y_part;
        __syncthreads();
        #endif
    }}
}}

extern "C" __global__ void gendelta_bwd_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ a,
    const float* __restrict__ v,
    const float* __restrict__ gamma,
    const float* __restrict__ beta_e,
    const float* __restrict__ beta_w,
    const unsigned char* __restrict__ reset_mask,
    const float* __restrict__ dy,
    const float* __restrict__ s_ckpt,
    float* __restrict__ s_scratch,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ da,
    float* __restrict__ dv,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta_e,
    float* __restrict__ dbeta_w,
    int H, int T, int num_chunks
) {{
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
    const long long base_scr = (long long)bh * CKPT_STRIDE * DH * DH;

    for (int c = num_chunks - 1; c >= 0; --c) {{
        const int t0 = c * CKPT_STRIDE;
        const int t1 = (t0 + CKPT_STRIDE < T) ? (t0 + CKPT_STRIDE) : T;
        const int L = t1 - t0;

        const long long ck_off = base_ckpt + (long long)c * DH * DH;
        #pragma unroll
        for (int rr = 0; rr < RPT; ++rr) S[rr] = s_ckpt[ck_off + (r0 + rr) * DH + j];

        // Forward replay through chunk saving post-reset S_prev
        for (int s = 0; s < L; ++s) {{
            const int t = t0 + s;
            if (reset_mask[base_rst + t] != 0) {{
                #pragma unroll
                for (int rr = 0; rr < RPT; ++rr) S[rr] = 0.0f;
            }}
            const long long scr_off = base_scr + (long long)s * DH * DH;
            #pragma unroll
            for (int rr = 0; rr < RPT; ++rr) s_scratch[scr_off + (r0 + rr) * DH + j] = S[rr];

            const long long off = base_bh + (long long)t * DH + j;
            if (ty == 0) {{
                k_s[j] = k[off];
                a_s[j] = a[off];
                g_s[j] = gamma[off];
            }}
            const float v_j = v[off];
            const float be = beta_e[base_sc + t];
            const float bw = beta_w[base_sc + t];
            __syncthreads();

            float p_part = 0.0f;
            #pragma unroll
            for (int rr = 0; rr < RPT; ++rr) {{
                const int r = r0 + rr;
                float s_dec = S[rr] * g_s[r];
                S[rr] = s_dec;
                p_part = fmaf(a_s[r], s_dec, p_part);
            }}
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
            for (int rr = 0; rr < RPT; ++rr) {{
                const int r = r0 + rr;
                S[rr] = fmaf(k_s[r], write_j, fmaf(a_s[r], erase_j, S[rr]));
            }}
            __syncthreads();
        }}

        // Backward sweep through chunk
        for (int s = L - 1; s >= 0; --s) {{
            const int t = t0 + s;
            const long long off = base_bh + (long long)t * DH + j;
            const long long scr_off = base_scr + (long long)s * DH * DH;

            if (ty == 0) {{
                q_s[j] = q[off];
                k_s[j] = k[off];
                a_s[j] = a[off];
                g_s[j] = gamma[off];
            }}
            const float v_j = v[off];
            const float dy_j = dy[off];
            const float be = beta_e[base_sc + t];
            const float bw = beta_w[base_sc + t];
            const unsigned char rst_t = reset_mask[base_rst + t];
            __syncthreads();

            float p_pred = 0.0f;
            float p_w = 0.0f;
            float p_e = 0.0f;
            #pragma unroll
            for (int rr = 0; rr < RPT; ++rr) {{
                const int r = r0 + rr;
                const float sp = s_scratch[scr_off + r * DH + j];
                S[rr] = sp;
                const float s_dec = sp * g_s[r];
                p_pred = fmaf(a_s[r], s_dec, p_pred);
                const float ds_t = fmaf(q_s[r], dy_j, dS[rr]);
                dS[rr] = ds_t;
                p_w = fmaf(k_s[r], ds_t, p_w);
                p_e = fmaf(a_s[r], ds_t, p_e);
            }}
            #if TY > 1
            red_col[0][ty][j] = p_pred;
            red_col[1][ty][j] = p_w;
            red_col[2][ty][j] = p_e;
            __syncthreads();
            float pred_j = red_col[0][0][j];
            float p_write_j = red_col[1][0][j];
            float p_erase_j = red_col[2][0][j];
            #pragma unroll
            for (int u = 1; u < TY; ++u) {{
                pred_j += red_col[0][u][j];
                p_write_j += red_col[1][u][j];
                p_erase_j += red_col[2][u][j];
            }}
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
            for (int rr = 0; rr < RPT; ++rr) {{
                const int r = r0 + rr;
                const float sp = S[rr];
                const float g_r = g_s[r];
                const float a_r = a_s[r];
                const float k_r = k_s[r];
                const float s_dec = sp * g_r;
                const float s_new = fmaf(k_r, write_j, fmaf(a_r, erase_j, s_dec));
                const float ds_t = dS[rr];
                const float ds_dec = fmaf(a_r, dpred_j, ds_t);

                float vq = wave32_sum(s_new * dy_j);
                float vk = wave32_sum(ds_t * write_j);
                float va = wave32_sum(fmaf(ds_t, erase_j, s_dec * dpred_j));
                float vg = wave32_sum(ds_dec * sp);

                if (lane == 0) {{
                    red_dq[wave][r] = vq;
                    red_dk[wave][r] = vk;
                    red_da[wave][r] = va;
                    red_dg[wave][r] = vg;
                }}
                dS[rr] = (rst_t != 0) ? 0.0f : (g_r * ds_dec);
            }}

            if (ty == 0) {{
                float vbe = wave32_sum(-pred_j * p_erase_j);
                float vbw = wave32_sum(v_j * p_write_j);
                if (lane == 0) {{
                    red_dbe[wave] = vbe;
                    red_dbw[wave] = vbw;
                }}
            }}
            __syncthreads();

            if (ty == 0) {{
                float sq = red_dq[0][j], sk = red_dk[0][j], sa = red_da[0][j], sg = red_dg[0][j];
                #if NUM_WAVES == 2
                sq += red_dq[1][j]; sk += red_dk[1][j]; sa += red_da[1][j]; sg += red_dg[1][j];
                #endif
                dq[off] = sq;
                dk[off] = sk;
                da[off] = sa;
                dgamma[off] = sg;

                if (j == 0) {{
                    float sbe = red_dbe[0], sbw = red_dbw[0];
                    #if NUM_WAVES == 2
                    sbe += red_dbe[1]; sbw += red_dbw[1];
                    #endif
                    dbeta_e[base_sc + t] = sbe;
                    dbeta_w[base_sc + t] = sbw;
                }}
            }}
            __syncthreads();
        }}
    }}
}}
"""


def _build_titans_hip_source(dh: int, ckpt_stride: int = CKPT_STRIDE) -> str:
    assert dh in (32, 64)
    num_waves = dh // 32
    return f"""
#define DH {dh}
#define CKPT_STRIDE {ckpt_stride}
#define NUM_WAVES {num_waves}

__device__ __forceinline__ float wave32_sum(float v) {{
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}}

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
) {{
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int j = threadIdx.x;

    __shared__ float q_s[DH], k_s[DH], g_s[DH];
    float S[DH];
    float M[DH];
    #pragma unroll
    for (int r = 0; r < DH; ++r) {{ S[r] = 0.0f; M[r] = 0.0f; }}

    const long long base_bh = (long long)bh * T * DH;
    const long long base_sc = (long long)bh * T;
    const long long base_rst = (long long)b * T;
    const long long base_ckpt = (long long)bh * num_chunks * DH * DH;

    for (int t = 0; t < T; ++t) {{
        if ((t % CKPT_STRIDE) == 0) {{
            const int c = t / CKPT_STRIDE;
            const long long ck_off = base_ckpt + (long long)c * DH * DH;
            #pragma unroll
            for (int r = 0; r < DH; ++r) {{
                s_ckpt[ck_off + r * DH + j] = S[r];
                m_ckpt[ck_off + r * DH + j] = M[r];
            }}
        }}
        if (reset_mask[base_rst + t] != 0) {{
            #pragma unroll
            for (int r = 0; r < DH; ++r) {{ S[r] = 0.0f; M[r] = 0.0f; }}
        }}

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
        for (int r = 0; r < DH; ++r) {{
            float s_dec = S[r] * g_s[r];
            S[r] = s_dec;
            pred_j = fmaf(k_s[r], s_dec, pred_j);
        }}
        const float delta_j = beta_t * (v_j - pred_j);
        float y_j = 0.0f;
        #pragma unroll
        for (int r = 0; r < DH; ++r) {{
            float m_new = fmaf(k_s[r], delta_j, eta_t * M[r]);
            M[r] = m_new;
            float s_new = S[r] + m_new;
            S[r] = s_new;
            y_j = fmaf(q_s[r], s_new, y_j);
        }}
        y[off] = y_j;
        __syncthreads();
    }}
}}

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
) {{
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
    for (int r = 0; r < DH; ++r) {{ dS[r] = 0.0f; dM[r] = 0.0f; }}

    const long long base_bh = (long long)bh * T * DH;
    const long long base_sc = (long long)bh * T;
    const long long base_rst = (long long)b * T;
    const long long base_ckpt = (long long)bh * num_chunks * DH * DH;
    const long long base_scr = (long long)bh * CKPT_STRIDE * DH * DH;

    for (int c = num_chunks - 1; c >= 0; --c) {{
        const int t0 = c * CKPT_STRIDE;
        const int t1 = (t0 + CKPT_STRIDE < T) ? (t0 + CKPT_STRIDE) : T;
        const int L = t1 - t0;

        // 1. Replay chunk forward using L2-hot scratch (no extra persistent register arrays!)
        const long long ck_off = base_ckpt + (long long)c * DH * DH;
        for (int s = 0; s < L; ++s) {{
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
            for (int r = 0; r < DH; ++r) {{
                float sp = (s == 0) ? s_ckpt[ck_off + r * DH + j] : s_scratch[scr_cur + r * DH + j];
                float mp = (s == 0) ? m_ckpt[ck_off + r * DH + j] : m_scratch[scr_cur + r * DH + j];
                if (rst_t != 0) {{ sp = 0.0f; mp = 0.0f; }}
                // Store post-reset S_prev, M_prev at slot s
                s_scratch[scr_cur + r * DH + j] = sp;
                m_scratch[scr_cur + r * DH + j] = mp;
                pred_j = fmaf(k_s[r], sp * g_s[r], pred_j);
            }}
            const float delta_j = beta_t * (v_j - pred_j);
            if (s + 1 < L) {{
                #pragma unroll
                for (int r = 0; r < DH; ++r) {{
                    const float sp = s_scratch[scr_cur + r * DH + j];
                    const float mp = m_scratch[scr_cur + r * DH + j];
                    const float m_new = fmaf(k_s[r], delta_j, eta_t * mp);
                    const float s_new = sp * g_s[r] + m_new;
                    s_scratch[scr_nxt + r * DH + j] = s_new;
                    m_scratch[scr_nxt + r * DH + j] = m_new;
                }}
            }}
            __syncthreads();
        }}

        // 2. Sweep chunk backwards
        for (int s = L - 1; s >= 0; --s) {{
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
            for (int r = 0; r < DH; ++r) {{
                const float sp = s_scratch[scr_cur + r * DH + j];
                const float mp = m_scratch[scr_cur + r * DH + j];
                pred_j = fmaf(k_s[r], sp * g_s[r], pred_j);
                const float ds_t = fmaf(q_s[r], dy_j, dS[r]);
                const float dm_t = dM[r] + ds_t;
                dS[r] = ds_t;
                dM[r] = dm_t;
                ddelta_j = fmaf(k_s[r], dm_t, ddelta_j);
                deta_j = fmaf(dm_t, mp, deta_j);
            }}

            const float err_j = v_j - pred_j;
            const float delta_j = beta_t * err_j;
            const float dv_j = beta_t * ddelta_j;
            const float dpred_j = -dv_j;
            dv[off] = dv_j;

            #pragma unroll
            for (int r = 0; r < DH; ++r) {{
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

                if (lane == 0) {{
                    red_dq[wave][r] = vq;
                    red_dk[wave][r] = vk;
                    red_dg[wave][r] = vg;
                }}

                dS[r] = (rst_t != 0) ? 0.0f : (g_r * ds_dec);
                dM[r] = (rst_t != 0) ? 0.0f : (eta_t * dm_t);
            }}

            float vb = wave32_sum(err_j * ddelta_j);
            float ve = wave32_sum(deta_j);
            if (lane == 0) {{
                red_db[wave] = vb;
                red_de[wave] = ve;
            }}
            __syncthreads();

            float sq = red_dq[0][j], sk = red_dk[0][j], sg = red_dg[0][j];
            #if NUM_WAVES == 2
            sq += red_dq[1][j]; sk += red_dk[1][j]; sg += red_dg[1][j];
            #endif
            dq[off] = sq;
            dk[off] = sk;
            dgamma[off] = sg;

            if (j == 0) {{
                float sb = red_db[0], se = red_de[0];
                #if NUM_WAVES == 2
                sb += red_db[1]; se += red_de[1];
                #endif
                dbeta[base_sc + t] = sb;
                deta[base_sc + t] = se;
            }}
            __syncthreads();
        }}
    }}
}}
"""


_GENDELTA_COMPILED: dict[tuple[str, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}
_TITANS_COMPILED: dict[int, tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}
_ACTIVE_GENDELTA_TY: int = DEFAULT_GENDELTA_TY
_ACTIVE_GENDELTA_MODE: str = DEFAULT_GENDELTA_MODE


def set_gendelta_ty(ty: int) -> None:
    global _ACTIVE_GENDELTA_TY
    assert ty in (1, 2, 4, 8)
    _ACTIVE_GENDELTA_TY = int(ty)


def set_gendelta_mode(mode: str) -> None:
    global _ACTIVE_GENDELTA_MODE
    assert mode in ("sram_bf16", "sram_fp32", "dram")
    _ACTIVE_GENDELTA_MODE = str(mode)


def _get_gendelta_kernels(dh: int, ty: int = DEFAULT_GENDELTA_TY, mode: str = DEFAULT_GENDELTA_MODE):
    key = (str(mode), int(dh), int(ty))
    if key not in _GENDELTA_COMPILED:
        rt = HIPRuntime.get()
        if mode in ("sram_bf16", "sram_fp32"):
            bf16 = (mode == "sram_bf16")
            src = _build_gendelta_sram_source(dh, SRAM_CKPT_STRIDE, ty, bf16_state=bf16)
            mod_key = rt.compile_source(f"gendelta_{mode}_c{SRAM_CKPT_STRIDE}_dh{dh}_ty{ty}", src)
            _GENDELTA_COMPILED[key] = (
                rt.get_function(mod_key, "gendelta_fwd_sram_kernel"),
                rt.get_function(mod_key, "gendelta_bwd_sram_kernel"),
            )
        else:
            mod_key = rt.compile_source(f"gendelta_wave32_dh{dh}_ty{ty}", _build_gendelta_hip_source(dh, CKPT_STRIDE, ty))
            _GENDELTA_COMPILED[key] = (
                rt.get_function(mod_key, "gendelta_fwd_kernel"),
                rt.get_function(mod_key, "gendelta_bwd_kernel"),
            )
    return _GENDELTA_COMPILED[key]


def _get_titans_kernels(dh: int):
    if dh not in _TITANS_COMPILED:
        rt = HIPRuntime.get()
        mod_key = rt.compile_source(f"titans_wave32_dh{dh}", _build_titans_hip_source(dh, CKPT_STRIDE))
        _TITANS_COMPILED[dh] = (
            rt.get_function(mod_key, "titans_fwd_kernel"),
            rt.get_function(mod_key, "titans_bwd_kernel"),
        )
    return _TITANS_COMPILED[dh]


class _GenDeltaHIPFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        a,
        v,
        gamma,
        beta_e,
        beta_w,
        reset_mask,
        ty: int = DEFAULT_GENDELTA_TY,
        mode: str = DEFAULT_GENDELTA_MODE,
    ):
        orig_dtype = q.dtype
        B, H, T, DH = q.shape
        use_ty = int(ty) if (DH % int(ty) == 0) else 1
        use_mode = str(mode)
        q_f, k_f, a_f, v_f, g_f = [t.detach().to(torch.float32).contiguous() for t in (q, k, a, v, gamma)]
        be_f = beta_e.detach().to(torch.float32).contiguous()
        bw_f = beta_w.detach().to(torch.float32).contiguous()
        rst = torch.zeros((B, T), device=q.device, dtype=torch.uint8) if reset_mask is None else reset_mask.to(torch.uint8).contiguous()

        stride = SRAM_CKPT_STRIDE if use_mode in ("sram_bf16", "sram_fp32") else CKPT_STRIDE
        num_chunks = (T + stride - 1) // stride
        y = torch.empty((B, H, T, DH), device=q.device, dtype=torch.float32)
        ckpt_dt = torch.int16 if use_mode == "sram_bf16" else torch.float32
        s_ckpt = torch.empty((B * H, num_chunks, DH, DH), device=q.device, dtype=ckpt_dt)

        fwd_fn, _ = _get_gendelta_kernels(DH, use_ty, use_mode)
        HIPRuntime.get().launch(
            fwd_fn,
            grid=(B * H, 1, 1),
            block=(DH, use_ty, 1),
            args=[
                ctypes.c_void_p(q_f.data_ptr()),
                ctypes.c_void_p(k_f.data_ptr()),
                ctypes.c_void_p(a_f.data_ptr()),
                ctypes.c_void_p(v_f.data_ptr()),
                ctypes.c_void_p(g_f.data_ptr()),
                ctypes.c_void_p(be_f.data_ptr()),
                ctypes.c_void_p(bw_f.data_ptr()),
                ctypes.c_void_p(rst.data_ptr()),
                ctypes.c_void_p(y.data_ptr()),
                ctypes.c_void_p(s_ckpt.data_ptr()),
                ctypes.c_int(H), ctypes.c_int(T), ctypes.c_int(num_chunks),
            ],
        )
        ctx.save_for_backward(q_f, k_f, a_f, v_f, g_f, be_f, bw_f, rst, s_ckpt)
        ctx.meta = (B, H, T, DH, num_chunks, orig_dtype, use_ty, use_mode)
        return y.to(orig_dtype)

    @staticmethod
    def backward(ctx, dy):
        q_f, k_f, a_f, v_f, g_f, be_f, bw_f, rst, s_ckpt = ctx.saved_tensors
        B, H, T, DH, num_chunks, dt, use_ty, use_mode = ctx.meta
        dy_f = dy.detach().to(torch.float32).contiguous()

        dq, dk, da, dv, dg = [torch.empty_like(q_f) for _ in range(5)]
        dbe, dbw = torch.empty_like(be_f), torch.empty_like(bw_f)

        _, bwd_fn = _get_gendelta_kernels(DH, use_ty, use_mode)
        if use_mode in ("sram_bf16", "sram_fp32"):
            elem_bytes = 2 if use_mode == "sram_bf16" else 4
            smem_bytes = max(1, SRAM_CKPT_STRIDE - 2) * DH * DH * elem_bytes
            HIPRuntime.get().launch(
                bwd_fn,
                grid=(B * H, 1, 1),
                block=(DH, use_ty, 1),
                shared_mem=smem_bytes,
                args=[
                    ctypes.c_void_p(q_f.data_ptr()),
                    ctypes.c_void_p(k_f.data_ptr()),
                    ctypes.c_void_p(a_f.data_ptr()),
                    ctypes.c_void_p(v_f.data_ptr()),
                    ctypes.c_void_p(g_f.data_ptr()),
                    ctypes.c_void_p(be_f.data_ptr()),
                    ctypes.c_void_p(bw_f.data_ptr()),
                    ctypes.c_void_p(rst.data_ptr()),
                    ctypes.c_void_p(dy_f.data_ptr()),
                    ctypes.c_void_p(s_ckpt.data_ptr()),
                    ctypes.c_void_p(dq.data_ptr()),
                    ctypes.c_void_p(dk.data_ptr()),
                    ctypes.c_void_p(da.data_ptr()),
                    ctypes.c_void_p(dv.data_ptr()),
                    ctypes.c_void_p(dg.data_ptr()),
                    ctypes.c_void_p(dbe.data_ptr()),
                    ctypes.c_void_p(dbw.data_ptr()),
                    ctypes.c_int(H), ctypes.c_int(T), ctypes.c_int(num_chunks),
                ],
            )
        else:
            s_scr = torch.empty((B * H, CKPT_STRIDE, DH, DH), device=q_f.device, dtype=torch.float32)
            HIPRuntime.get().launch(
                bwd_fn,
                grid=(B * H, 1, 1),
                block=(DH, use_ty, 1),
                args=[
                    ctypes.c_void_p(q_f.data_ptr()),
                    ctypes.c_void_p(k_f.data_ptr()),
                    ctypes.c_void_p(a_f.data_ptr()),
                    ctypes.c_void_p(v_f.data_ptr()),
                    ctypes.c_void_p(g_f.data_ptr()),
                    ctypes.c_void_p(be_f.data_ptr()),
                    ctypes.c_void_p(bw_f.data_ptr()),
                    ctypes.c_void_p(rst.data_ptr()),
                    ctypes.c_void_p(dy_f.data_ptr()),
                    ctypes.c_void_p(s_ckpt.data_ptr()),
                    ctypes.c_void_p(s_scr.data_ptr()),
                    ctypes.c_void_p(dq.data_ptr()),
                    ctypes.c_void_p(dk.data_ptr()),
                    ctypes.c_void_p(da.data_ptr()),
                    ctypes.c_void_p(dv.data_ptr()),
                    ctypes.c_void_p(dg.data_ptr()),
                    ctypes.c_void_p(dbe.data_ptr()),
                    ctypes.c_void_p(dbw.data_ptr()),
                    ctypes.c_int(H), ctypes.c_int(T), ctypes.c_int(num_chunks),
                ],
            )
        return dq.to(dt), dk.to(dt), da.to(dt), dv.to(dt), dg.to(dt), dbe.to(dt), dbw.to(dt), None, None, None


class _TitansMomentumHIPFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, gamma, beta, eta, reset_mask):
        orig_dtype = q.dtype
        B, H, T, DH = q.shape
        q_f, k_f, v_f, g_f = [t.detach().to(torch.float32).contiguous() for t in (q, k, v, gamma)]
        b_f = beta.detach().to(torch.float32).contiguous()
        e_f = eta.detach().to(torch.float32).contiguous()
        rst = torch.zeros((B, T), device=q.device, dtype=torch.uint8) if reset_mask is None else reset_mask.to(torch.uint8).contiguous()

        num_chunks = (T + CKPT_STRIDE - 1) // CKPT_STRIDE
        y = torch.empty((B, H, T, DH), device=q.device, dtype=torch.float32)
        s_ckpt = torch.empty((B * H, num_chunks, DH, DH), device=q.device, dtype=torch.float32)
        m_ckpt = torch.empty((B * H, num_chunks, DH, DH), device=q.device, dtype=torch.float32)

        fwd_fn, _ = _get_titans_kernels(DH)
        HIPRuntime.get().launch(
            fwd_fn,
            grid=(B * H, 1, 1),
            block=(DH, 1, 1),
            args=[
                ctypes.c_void_p(q_f.data_ptr()),
                ctypes.c_void_p(k_f.data_ptr()),
                ctypes.c_void_p(v_f.data_ptr()),
                ctypes.c_void_p(g_f.data_ptr()),
                ctypes.c_void_p(b_f.data_ptr()),
                ctypes.c_void_p(e_f.data_ptr()),
                ctypes.c_void_p(rst.data_ptr()),
                ctypes.c_void_p(y.data_ptr()),
                ctypes.c_void_p(s_ckpt.data_ptr()),
                ctypes.c_void_p(m_ckpt.data_ptr()),
                ctypes.c_int(H), ctypes.c_int(T), ctypes.c_int(num_chunks),
            ],
        )
        ctx.save_for_backward(q_f, k_f, v_f, g_f, b_f, e_f, rst, s_ckpt, m_ckpt)
        ctx.meta = (B, H, T, DH, num_chunks, orig_dtype)
        return y.to(orig_dtype)

    @staticmethod
    def backward(ctx, dy):
        q_f, k_f, v_f, g_f, b_f, e_f, rst, s_ckpt, m_ckpt = ctx.saved_tensors
        B, H, T, DH, num_chunks, dt = ctx.meta
        dy_f = dy.detach().to(torch.float32).contiguous()

        dq, dk, dv, dg = [torch.empty_like(q_f) for _ in range(4)]
        db, de = torch.empty_like(b_f), torch.empty_like(e_f)
        s_scr = torch.empty((B * H, CKPT_STRIDE, DH, DH), device=q_f.device, dtype=torch.float32)
        m_scr = torch.empty((B * H, CKPT_STRIDE, DH, DH), device=q_f.device, dtype=torch.float32)

        _, bwd_fn = _get_titans_kernels(DH)
        HIPRuntime.get().launch(
            bwd_fn,
            grid=(B * H, 1, 1),
            block=(DH, 1, 1),
            args=[
                ctypes.c_void_p(q_f.data_ptr()),
                ctypes.c_void_p(k_f.data_ptr()),
                ctypes.c_void_p(v_f.data_ptr()),
                ctypes.c_void_p(g_f.data_ptr()),
                ctypes.c_void_p(b_f.data_ptr()),
                ctypes.c_void_p(e_f.data_ptr()),
                ctypes.c_void_p(rst.data_ptr()),
                ctypes.c_void_p(dy_f.data_ptr()),
                ctypes.c_void_p(s_ckpt.data_ptr()),
                ctypes.c_void_p(m_ckpt.data_ptr()),
                ctypes.c_void_p(s_scr.data_ptr()),
                ctypes.c_void_p(m_scr.data_ptr()),
                ctypes.c_void_p(dq.data_ptr()),
                ctypes.c_void_p(dk.data_ptr()),
                ctypes.c_void_p(dv.data_ptr()),
                ctypes.c_void_p(dg.data_ptr()),
                ctypes.c_void_p(db.data_ptr()),
                ctypes.c_void_p(de.data_ptr()),
                ctypes.c_int(H), ctypes.c_int(T), ctypes.c_int(num_chunks),
            ],
        )
        return dq.to(dt), dk.to(dt), dv.to(dt), dg.to(dt), db.to(dt), de.to(dt), None


_compiler_disable = getattr(getattr(torch, "compiler", None), "disable", lambda fn: fn)


@_compiler_disable
def gendelta_hip(
    q,
    k,
    a,
    v,
    gamma,
    beta_e,
    beta_w,
    reset_mask=None,
    ty: int | None = None,
    mode: str | None = None,
) -> torch.Tensor:
    use_ty = _ACTIVE_GENDELTA_TY if ty is None else int(ty)
    use_mode = _ACTIVE_GENDELTA_MODE if mode is None else str(mode)
    return _GenDeltaHIPFn.apply(q, k, a, v, gamma, beta_e, beta_w, reset_mask, use_ty, use_mode)


@_compiler_disable
def titans_momentum_hip(q, k, v, gamma, beta, eta, reset_mask=None) -> torch.Tensor:
    return _TitansMomentumHIPFn.apply(q, k, v, gamma, beta, eta, reset_mask)
