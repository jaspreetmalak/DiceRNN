/* Native Fused Chunked 2-Layer SiLU TTT-MLP Forward & Exact 2nd-Order SiLU'' Meta-Grad Backward GPU Kernels (DH=64, C=32) */
#include "dicernn_gpu_common.cuh"

#define DH 64
#define CHUNK_C 32
#define SP 65

__device__ __forceinline__ float clamp2(float x) {
    return fminf(2.0f, fmaxf(-2.0f, x));
}

// Forward kernel: 1 block of DH threads per (b, h).
// LDS usage (DH=64, C=32): 4 * 32 * 65 + 64 * 65 = 12,480 floats = 48.75 KB (< 64 KB RDNA 4 LDS!)
extern "C" __global__ void ttt_mlp_fwd_kernel(
    const float* __restrict__ q,          // [BH, T, DH]
    const float* __restrict__ k,          // [BH, T, DH]
    const float* __restrict__ v,          // [BH, T, DH]
    const float* __restrict__ lr,         // [BH, T]
    const float* __restrict__ wd,         // [BH, T]
    const float* __restrict__ mom,        // [BH, T]
    const float* __restrict__ w1_init,    // [H, DH, DH]
    const float* __restrict__ w2_init,    // [H, DH, DH]
    const unsigned char* __restrict__ reset_mask, // [B, T]
    float* __restrict__ y,                // [BH, T, DH]
    float* __restrict__ w1_ckpt,          // [BH, num_chunks, DH, DH]
    float* __restrict__ w2_ckpt,          // [BH, num_chunks, DH, DH]
    float* __restrict__ m1_ckpt,          // [BH, num_chunks, DH, DH]
    float* __restrict__ m2_ckpt,          // [BH, num_chunks, DH, DH]
    float* __restrict__ m_buf,            // [BH, 2, DH, DH] L2-hot working M1, M2
    int H, int T, int num_chunks
) {
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int h = bh % H;
    const int j = threadIdx.x;

    extern __shared__ float smem[];
    float (*buf0)[SP]  = (float (*)[SP])(smem);                              // q_c / k_c
    float (*buf1)[SP]  = (float (*)[SP])(smem + 1 * CHUNK_C * SP);           // z1 / dz1
    float (*buf2)[SP]  = (float (*)[SP])(smem + 2 * CHUNK_C * SP);           // h1
    float (*buf3)[SP]  = (float (*)[SP])(smem + 3 * CHUNK_C * SP);           // err
    float (*mat_s)[SP] = (float (*)[SP])(smem + 4 * CHUNK_C * SP);           // W2 transpose scratch

    // Keep W1[:, j] and W2[:, j] in registers (128 VGPRs for DH=64 -> zero spill!)
    float W1[DH];
    float W2[DH];

    const long long base_w0 = (long long)h * DH * DH;
    const long long base_bh = (long long)bh * T * DH;
    const long long base_sc = (long long)bh * T;
    const long long base_rst = (long long)b * T;
    const long long base_ckpt = (long long)bh * num_chunks * DH * DH;
    const long long base_m1 = (long long)bh * 2 * DH * DH;
    const long long base_m2 = base_m1 + DH * DH;

    #pragma unroll
    for (int r = 0; r < DH; ++r) {
        W1[r] = w1_init[base_w0 + r * DH + j];
        W2[r] = w2_init[base_w0 + r * DH + j];
        m_buf[base_m1 + r * DH + j] = 0.0f;
        m_buf[base_m2 + r * DH + j] = 0.0f;
    }

    for (int c = 0; c < num_chunks; ++c) {
        const int t0 = c * CHUNK_C;
        const int L = (t0 + CHUNK_C < T) ? CHUNK_C : (T - t0);
        const long long ck_off = base_ckpt + (long long)c * DH * DH;

        // 1. Save chunk-start checkpoints
        #pragma unroll
        for (int r = 0; r < DH; ++r) {
            w1_ckpt[ck_off + r * DH + j] = W1[r];
            w2_ckpt[ck_off + r * DH + j] = W2[r];
            m1_ckpt[ck_off + r * DH + j] = m_buf[base_m1 + r * DH + j];
            m2_ckpt[ck_off + r * DH + j] = m_buf[base_m2 + r * DH + j];
        }

        // 2. Locate first and last <|eos|> reset inside chunk [t0, t0+L)
        int first_rst = L;
        int last_rst = -1;
        for (int s = 0; s < L; ++s) {
            if (reset_mask[base_rst + t0 + s] != 0) {
                if (first_rst == L) first_rst = s;
                last_rst = s;
            }
        }

        // 3. Load q_c into buf0 and compute strictly causal readout y_c
        for (int s = 0; s < L; ++s) {
            buf0[s][j] = q[base_bh + (long long)(t0 + s) * DH + j];
        }
        __syncthreads();

        // 3a. Tokens before first_rst read from carried-over (W1, W2)
        for (int s = 0; s < first_rst; ++s) {
            float z = 0.0f;
            #pragma unroll
            for (int d = 0; d < DH; ++d) z = fmaf(buf0[s][d], W1[d], z);
            float sg = 1.0f / (1.0f + expf(-z));
            buf2[s][j] = z * sg;
        }
        __syncthreads();
        for (int s = 0; s < first_rst; ++s) {
            float out = buf0[s][j];
            #pragma unroll
            for (int m = 0; m < DH; ++m) out = fmaf(buf2[s][m], W2[m], out);
            y[base_bh + (long long)(t0 + s) * DH + j] = out;
        }

        // 3b. If a reset occurred in this chunk, reset (W1, W2, M1, M2) to meta-init and read remaining tokens
        if (last_rst >= 0) {
            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                W1[r] = w1_init[base_w0 + r * DH + j];
                W2[r] = w2_init[base_w0 + r * DH + j];
                m_buf[base_m1 + r * DH + j] = 0.0f;
                m_buf[base_m2 + r * DH + j] = 0.0f;
            }
            for (int s = first_rst; s < L; ++s) {
                float z = 0.0f;
                #pragma unroll
                for (int d = 0; d < DH; ++d) z = fmaf(buf0[s][d], W1[d], z);
                float sg = 1.0f / (1.0f + expf(-z));
                buf2[s][j] = z * sg;
            }
            __syncthreads();
            for (int s = first_rst; s < L; ++s) {
                float out = buf0[s][j];
                #pragma unroll
                for (int m = 0; m < DH; ++m) out = fmaf(buf2[s][m], W2[m], out);
                y[base_bh + (long long)(t0 + s) * DH + j] = out;
            }
        }
        __syncthreads();

        // 4. Online TTT-MLP chunk update over valid tokens s in [s_start, L)
        const int s_start = (last_rst >= 0) ? last_rst : 0;
        const int v_cnt = L - s_start;
        float wd_sum = 0.0f, mom_sum = 0.0f;
        for (int s = s_start; s < L; ++s) {
            wd_sum += wd[base_sc + t0 + s];
            mom_sum += mom[base_sc + t0 + s];
            buf0[s][j] = k[base_bh + (long long)(t0 + s) * DH + j];
        }
        const float wd_c = wd_sum / (float)v_cnt;
        const float mom_c = mom_sum / (float)v_cnt;
        const float inv_c = rsqrtf((float)L);
        __syncthreads();

        // 4a. z1 = k @ W1, h1 = SiLU(z1)
        for (int s = s_start; s < L; ++s) {
            float z = 0.0f;
            #pragma unroll
            for (int d = 0; d < DH; ++d) z = fmaf(buf0[s][d], W1[d], z);
            float sg = 1.0f / (1.0f + expf(-z));
            buf1[s][j] = z;
            buf2[s][j] = z * sg;
        }
        // Stage W2 into mat_s[m][j] for transpose access during dh1 = err @ W2^T
        #pragma unroll
        for (int m = 0; m < DH; ++m) mat_s[m][j] = W2[m];
        __syncthreads();

        // 4b. pred = k + h1 @ W2, err = (pred - v) * lr
        for (int s = s_start; s < L; ++s) {
            const long long off = base_bh + (long long)(t0 + s) * DH + j;
            float pr = buf0[s][j];
            #pragma unroll
            for (int m = 0; m < DH; ++m) pr = fmaf(buf2[s][m], W2[m], pr);
            const float lr_s = lr[base_sc + t0 + s];
            buf3[s][j] = (pr - v[off]) * lr_s;
        }
        __syncthreads();

        // 4c. dh1 = err @ W2^T, dz1 = dh1 * SiLU'(z1)  (thread j computes column m=j, ZERO shuffles!)
        for (int s = s_start; s < L; ++s) {
            float dh = 0.0f;
            #pragma unroll
            for (int col = 0; col < DH; ++col) dh = fmaf(buf3[s][col], mat_s[j][col], dh);
            const float z = buf1[s][j];
            const float sg = 1.0f / (1.0f + expf(-z));
            const float sd1 = sg * (1.0f + z * (1.0f - sg));
            buf1[s][j] = dh * sd1; // buf1 now holds dz1!
        }
        __syncthreads();

        // 4d. Update M1, W1 and M2, W2 (column j owned by thread j)
        #pragma unroll
        for (int r = 0; r < DH; ++r) {
            float gw1 = 0.0f;
            float gw2 = 0.0f;
            for (int s = s_start; s < L; ++s) {
                gw1 = fmaf(buf0[s][r], buf1[s][j], gw1);
                gw2 = fmaf(buf2[s][r], buf3[s][j], gw2);
            }
            gw1 = clamp2(gw1 * inv_c);
            gw2 = clamp2(gw2 * inv_c);

            const float m1_n = mom_c * m_buf[base_m1 + r * DH + j] - gw1;
            const float m2_n = mom_c * m_buf[base_m2 + r * DH + j] - gw2;
            m_buf[base_m1 + r * DH + j] = m1_n;
            m_buf[base_m2 + r * DH + j] = m2_n;

            const float w10 = w1_init[base_w0 + r * DH + j];
            const float w20 = w2_init[base_w0 + r * DH + j];
            W1[r] = w10 + wd_c * (W1[r] - w10) + m1_n;
            W2[r] = w20 + wd_c * (W2[r] - w20) + m2_n;
        }
        __syncthreads();
    }
}


// Exact analytical Backward kernel (including 2nd-order SiLU'' meta-gradients!)
// Uses 48.75 KB LDS + L2-hot per-block adjoint scratch [BH, 8, DH, DH] (~12 MB @ B=16, H=6, DH=64)
extern "C" __global__ void ttt_mlp_bwd_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ lr,
    const float* __restrict__ wd,
    const float* __restrict__ mom,
    const float* __restrict__ w1_init,
    const float* __restrict__ w2_init,
    const unsigned char* __restrict__ reset_mask,
    const float* __restrict__ dy,
    const float* __restrict__ w1_ckpt,
    const float* __restrict__ w2_ckpt,
    const float* __restrict__ m1_ckpt,
    const float* __restrict__ m2_ckpt,
    float* __restrict__ adj_buf,          // [BH, 8, DH, DH]: 0:dW1, 1:dW2, 2:dM1, 3:dM2, 4:dgW1, 5:dgW2, 6:dW1_0, 7:dW2_0
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    float* __restrict__ dlr,
    float* __restrict__ dwd,
    float* __restrict__ dmom,
    float* __restrict__ dw1_init_bh,      // [BH, DH, DH]
    float* __restrict__ dw2_init_bh,      // [BH, DH, DH]
    int H, int T, int num_chunks
) {
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int h = bh % H;
    const int j = threadIdx.x;

    extern __shared__ float smem[];
    float (*b_a)[SP]   = (float (*)[SP])(smem);                              // multi-purpose chunk matrix A
    float (*b_b)[SP]   = (float (*)[SP])(smem + 1 * CHUNK_C * SP);           // multi-purpose chunk matrix B
    float (*b_c)[SP]   = (float (*)[SP])(smem + 2 * CHUNK_C * SP);           // multi-purpose chunk matrix C
    float (*b_d)[SP]   = (float (*)[SP])(smem + 3 * CHUNK_C * SP);           // multi-purpose chunk matrix D
    float (*mat_s)[SP] = (float (*)[SP])(smem + 4 * CHUNK_C * SP);           // active DH x DH matrix in shared mem
    float *sc_red      = smem + 4 * CHUNK_C * SP + DH * SP;                  // scalar reduction scratch [DH]

    const long long base_w0 = (long long)h * DH * DH;
    const long long base_bh = (long long)bh * T * DH;
    const long long base_sc = (long long)bh * T;
    const long long base_rst = (long long)b * T;
    const long long base_ckpt = (long long)bh * num_chunks * DH * DH;
    const long long stride_mat = (long long)DH * DH;
    const long long base_adj = (long long)bh * 8 * stride_mat;

    float* dW1_g   = adj_buf + base_adj + 0 * stride_mat;
    float* dW2_g   = adj_buf + base_adj + 1 * stride_mat;
    float* dM1_g   = adj_buf + base_adj + 2 * stride_mat;
    float* dM2_g   = adj_buf + base_adj + 3 * stride_mat;
    float* dgW1_g  = adj_buf + base_adj + 4 * stride_mat;
    float* dgW2_g  = adj_buf + base_adj + 5 * stride_mat;
    float* dW1_0_g = adj_buf + base_adj + 6 * stride_mat;
    float* dW2_0_g = adj_buf + base_adj + 7 * stride_mat;

    #pragma unroll
    for (int r = 0; r < DH; ++r) {
        dW1_g[r * DH + j] = 0.0f;
        dW2_g[r * DH + j] = 0.0f;
        dM1_g[r * DH + j] = 0.0f;
        dM2_g[r * DH + j] = 0.0f;
        dW1_0_g[r * DH + j] = 0.0f;
        dW2_0_g[r * DH + j] = 0.0f;
    }

    // Working registers for chunk's W1_u, W2_u (128 VGPRs total -> zero spill!)
    float W1[DH];
    float W2[DH];

    for (int c = num_chunks - 1; c >= 0; --c) {
        const int t0 = c * CHUNK_C;
        const int L = (t0 + CHUNK_C < T) ? CHUNK_C : (T - t0);
        const long long ck_off = base_ckpt + (long long)c * stride_mat;

        int first_rst = L;
        int last_rst = -1;
        for (int s = 0; s < L; ++s) {
            if (reset_mask[base_rst + t0 + s] != 0) {
                if (first_rst == L) first_rst = s;
                last_rst = s;
            }
        }
        const int s_start = (last_rst >= 0) ? last_rst : 0;
        const int v_cnt = L - s_start;
        const float inv_c = rsqrtf((float)L);

        // Zero gradients for invalid pre-reset tokens in this chunk
        for (int s = 0; s < s_start; ++s) {
            const long long off = base_bh + (long long)(t0 + s) * DH + j;
            dk[off] = 0.0f;
            dv[off] = 0.0f;
            if (j == 0) {
                dlr[base_sc + t0 + s] = 0.0f;
                dwd[base_sc + t0 + s] = 0.0f;
                dmom[base_sc + t0 + s] = 0.0f;
            }
        }

        // Load post-reset (W1_u, W2_u) entering _mlp_update
        #pragma unroll
        for (int r = 0; r < DH; ++r) {
            W1[r] = (last_rst >= 0) ? w1_init[base_w0 + r * DH + j] : w1_ckpt[ck_off + r * DH + j];
            W2[r] = (last_rst >= 0) ? w2_init[base_w0 + r * DH + j] : w2_ckpt[ck_off + r * DH + j];
        }

        float wd_sum = 0.0f, mom_sum = 0.0f;
        for (int s = s_start; s < L; ++s) {
            wd_sum += wd[base_sc + t0 + s];
            mom_sum += mom[base_sc + t0 + s];
            b_a[s][j] = k[base_bh + (long long)(t0 + s) * DH + j]; // b_a = k_c
        }
        const float wd_c = wd_sum / (float)v_cnt;
        const float mom_c = mom_sum / (float)v_cnt;
        __syncthreads();

        // --- Recompute forward of _mlp_update ---
        // b_b = z1, b_c = h1, b_d = err
        for (int s = s_start; s < L; ++s) {
            float z = 0.0f;
            #pragma unroll
            for (int d = 0; d < DH; ++d) z = fmaf(b_a[s][d], W1[d], z);
            float sg = 1.0f / (1.0f + expf(-z));
            b_b[s][j] = z;
            b_c[s][j] = z * sg;
        }
        #pragma unroll
        for (int m = 0; m < DH; ++m) mat_s[m][j] = W2[m];
        __syncthreads();

        for (int s = s_start; s < L; ++s) {
            const long long off = base_bh + (long long)(t0 + s) * DH + j;
            float pr = b_a[s][j];
            #pragma unroll
            for (int m = 0; m < DH; ++m) pr = fmaf(b_c[s][m], W2[m], pr);
            b_d[s][j] = (pr - v[off]) * lr[base_sc + t0 + s];
        }
        __syncthreads();

        // Compute dh1, dz1 into registers/tmp; need raw gW1, gW2 for exact clamp mask!
        // Compute dh1[s][j] -> store dz1 in b_c? Wait: we still need h1 for gW2!
        // First compute gW2_raw, dgW2, d_wd_c, d_mom_c, dW2_u, dM2_u, dW1_0_g, dW2_0_g!
        float dwd_col = 0.0f;
        float dmom_col = 0.0f;
        #pragma unroll
        for (int r = 0; r < DH; ++r) {
            const int idx = r * DH + j;
            const float dw1_o = dW1_g[idx];
            const float dw2_o = dW2_g[idx];
            const float dm1_tot = dM1_g[idx] + dw1_o;
            const float dm2_tot = dM2_g[idx] + dw2_o;
            const float w10 = w1_init[base_w0 + idx];
            const float w20 = w2_init[base_w0 + idx];
            const float m1u = (last_rst >= 0) ? 0.0f : m1_ckpt[ck_off + idx];
            const float m2u = (last_rst >= 0) ? 0.0f : m2_ckpt[ck_off + idx];

            dwd_col  = fmaf(dw1_o, W1[r] - w10, dwd_col);
            dwd_col  = fmaf(dw2_o, W2[r] - w20, dwd_col);
            dmom_col = fmaf(dm1_tot, m1u, dmom_col);
            dmom_col = fmaf(dm2_tot, m2u, dmom_col);

            dW1_0_g[idx] += (1.0f - wd_c) * dw1_o;
            dW2_0_g[idx] += (1.0f - wd_c) * dw2_o;

            // gW2_raw[r, j]
            float gw2_r = 0.0f;
            for (int s = s_start; s < L; ++s) gw2_r = fmaf(b_c[s][r], b_d[s][j], gw2_r);
            gw2_r *= inv_c;
            dgW2_g[idx] = (gw2_r > -2.0f && gw2_r < 2.0f) ? (-dm2_tot) : 0.0f;

            // Temporarily store (-dm1_tot) in dgW1_g until we mask by gW1_raw below
            dgW1_g[idx] = -dm1_tot;

            // Initialize dW1_u, dW2_u, dM1_u, dM2_u
            dW1_g[idx] = wd_c * dw1_o;
            dW2_g[idx] = wd_c * dw2_o;
            dM1_g[idx] = mom_c * dm1_tot;
            dM2_g[idx] = mom_c * dm2_tot;
        }

        // Reduce dwd_col and dmom_col across DH threads
        sc_red[j] = dwd_col;
        __syncthreads();
        if (j == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int i = 0; i < DH; ++i) tot += sc_red[i];
            float per_tok = tot / (float)v_cnt;
            for (int s = s_start; s < L; ++s) dwd[base_sc + t0 + s] = per_tok;
        }
        __syncthreads();
        sc_red[j] = dmom_col;
        __syncthreads();
        if (j == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int i = 0; i < DH; ++i) tot += sc_red[i];
            float per_tok = tot / (float)v_cnt;
            for (int s = s_start; s < L; ++s) dmom[base_sc + t0 + s] = per_tok;
        }
        __syncthreads();

        // Compute dh1[s][j] and dz1[s][j] (using mat_s = W2), mask dgW1_g!
        // Keep b_a=k, b_b=z1, b_d=err; store dz1 into b_c ONLY AFTER we're done with h1!
        // First compute d_h1_from_gW2[s][m] and d_err_from_gW2[s][j] while b_c still holds h1!
        #pragma unroll
        for (int m = 0; m < DH; ++m) mat_s[m][j] = dgW2_g[m * DH + j];
        __syncthreads();

        // Save d_h1_from_gW2 and d_err_from_gW2 in registers per s (CHUNK_C <= 32 -> 32 floats!)
        float d_h1_acc[CHUNK_C];
        float d_err_acc[CHUNK_C];
        for (int s = s_start; s < L; ++s) {
            float dh1_gw2 = 0.0f;
            float derr_gw2 = 0.0f;
            #pragma unroll
            for (int col = 0; col < DH; ++col) {
                dh1_gw2 = fmaf(b_d[s][col], mat_s[j][col], dh1_gw2);
                derr_gw2 = fmaf(b_c[s][col], mat_s[col][j], derr_gw2);
            }
            d_h1_acc[s] = dh1_gw2 * inv_c;
            d_err_acc[s] = derr_gw2 * inv_c;
        }
        __syncthreads();

        // Now stage W2 into mat_s[m][j] and compute dh1[s][j] (in reg) and dz1[s][j] (in b_c, replacing h1 — we can recompute h1=z1*sig from b_b!)
        #pragma unroll
        for (int m = 0; m < DH; ++m) mat_s[m][j] = W2[m];
        __syncthreads();

        float dh1_reg[CHUNK_C];
        for (int s = s_start; s < L; ++s) {
            float dh = 0.0f;
            #pragma unroll
            for (int col = 0; col < DH; ++col) dh = fmaf(b_d[s][col], mat_s[j][col], dh);
            dh1_reg[s] = dh;
            const float z = b_b[s][j];
            const float sg = 1.0f / (1.0f + expf(-z));
            const float sd1 = sg * (1.0f + z * (1.0f - sg));
            b_c[s][j] = dh * sd1; // b_c = dz1!
        }
        __syncthreads();

        // Mask dgW1_g using exact gW1_raw = inv_c * k^T @ dz1 and stage dgW1 into mat_s[d][m]
        #pragma unroll
        for (int d = 0; d < DH; ++d) {
            float gw1_r = 0.0f;
            for (int s = s_start; s < L; ++s) gw1_r = fmaf(b_a[s][d], b_c[s][j], gw1_r);
            gw1_r *= inv_c;
            const float masked = (gw1_r > -2.0f && gw1_r < 2.0f) ? dgW1_g[d * DH + j] : 0.0f;
            dgW1_g[d * DH + j] = masked;
            mat_s[d][j] = masked;
        }
        __syncthreads();

        // Step B2: d_dz1[s][j] = inv_c * (k[s] @ dgW1)[j], dk_from_gW1[s][j] = inv_c * (dz1[s] @ dgW1^T)[j]
        float dk_acc[CHUNK_C];
        float d_z1_acc[CHUNK_C];
        float d_dh1_tmp[CHUNK_C];
        for (int s = s_start; s < L; ++s) {
            float ddz = 0.0f;
            float dk1 = 0.0f;
            #pragma unroll
            for (int col = 0; col < DH; ++col) {
                ddz = fmaf(b_a[s][col], mat_s[col][j], ddz);
                dk1 = fmaf(b_c[s][col], mat_s[j][col], dk1);
            }
            ddz *= inv_c;
            dk_acc[s] = dk1 * inv_c;

            // Step B3a: d_dh1 = d_dz1 * sd1; d_z1_from_sd1 = d_dz1 * dh1 * sd2
            const float z = b_b[s][j];
            const float sg = 1.0f / (1.0f + expf(-z));
            const float sd1 = sg * (1.0f + z * (1.0f - sg));
            const float sd2 = sg * (1.0f - sg) * (2.0f + z * (1.0f - 2.0f * sg));
            d_dh1_tmp[s] = ddz * sd1;
            d_z1_acc[s] = ddz * dh1_reg[s] * sd2;
        }
        __syncthreads();
        for (int s = s_start; s < L; ++s) b_c[s][j] = d_dh1_tmp[s]; // b_c now holds d_dh1 safely across waves!
        __syncthreads();

        // Step B3b: d_err += d_dh1 @ W2_u; dW2_u += d_dh1^T @ err
        #pragma unroll
        for (int m = 0; m < DH; ++m) {
            float add_dw2 = 0.0f;
            for (int s = s_start; s < L; ++s) add_dw2 = fmaf(b_c[s][m], b_d[s][j], add_dw2);
            dW2_g[m * DH + j] += add_dw2;
        }
        for (int s = s_start; s < L; ++s) {
            float derr_dh = 0.0f;
            #pragma unroll
            for (int m = 0; m < DH; ++m) derr_dh = fmaf(b_c[s][m], W2[m], derr_dh);
            d_err_acc[s] += derr_dh;
        }
        __syncthreads();

        // Step B5: dlr, dv, d_pred, dW2_u += h1^T @ d_pred, d_h1 += d_pred @ W2_u^T
        // Recompute h1 = z1 * sig from b_b into b_c, and put d_pred into b_d (overwriting err!)
        // First compute dlr using diff = err / lr? Wait: lr could be tiny -> recompute diff = pred - v = (k + h1 @ W2) - v cleanly!
        for (int s = s_start; s < L; ++s) {
            const float z = b_b[s][j];
            const float sg = 1.0f / (1.0f + expf(-z));
            b_c[s][j] = z * sg; // b_c = h1 again!
        }
        __syncthreads();

        for (int s = s_start; s < L; ++s) {
            const long long off = base_bh + (long long)(t0 + s) * DH + j;
            float pr = b_a[s][j];
            #pragma unroll
            for (int m = 0; m < DH; ++m) pr = fmaf(b_c[s][m], W2[m], pr);
            const float diff_j = pr - v[off];
            const float lr_s = lr[base_sc + t0 + s];
            const float dpred_j = d_err_acc[s] * lr_s;
            b_d[s][j] = dpred_j;         // b_d now holds d_pred!
            dv[off] = -dpred_j;
            dk_acc[s] += dpred_j;        // + k residual in pred!
            sc_red[j] = d_err_acc[s] * diff_j;
            __syncthreads();
            if (j == 0) {
                float s_lr = 0.0f;
                #pragma unroll
                for (int i = 0; i < DH; ++i) s_lr += sc_red[i];
                dlr[base_sc + t0 + s] = s_lr;
            }
            __syncthreads();
        }

        // dW2_u += h1^T @ d_pred; stage W2 into mat_s for d_h1 += d_pred @ W2^T
        #pragma unroll
        for (int m = 0; m < DH; ++m) {
            float add_dw2 = 0.0f;
            for (int s = s_start; s < L; ++s) add_dw2 = fmaf(b_c[s][m], b_d[s][j], add_dw2);
            dW2_g[m * DH + j] += add_dw2;
            mat_s[m][j] = W2[m];
        }
        __syncthreads();

        // Step B6: finish d_z1 -> b_c, then dW1_u += k^T @ d_z1, dk += d_z1 @ W1^T
        for (int s = s_start; s < L; ++s) {
            float dh_pr = 0.0f;
            #pragma unroll
            for (int col = 0; col < DH; ++col) dh_pr = fmaf(b_d[s][col], mat_s[j][col], dh_pr);
            const float dh_tot = d_h1_acc[s] + dh_pr;
            const float z = b_b[s][j];
            const float sg = 1.0f / (1.0f + expf(-z));
            const float sd1 = sg * (1.0f + z * (1.0f - sg));
            b_c[s][j] = d_z1_acc[s] + dh_tot * sd1; // b_c = final d_z1!
        }
        __syncthreads();
        #pragma unroll
        for (int d = 0; d < DH; ++d) mat_s[d][j] = W1[d];
        __syncthreads();

        #pragma unroll
        for (int d = 0; d < DH; ++d) {
            float add_dw1 = 0.0f;
            for (int s = s_start; s < L; ++s) add_dw1 = fmaf(b_a[s][d], b_c[s][j], add_dw1);
            dW1_g[d * DH + j] += add_dw1;
        }
        for (int s = s_start; s < L; ++s) {
            float dk_z = 0.0f;
            #pragma unroll
            for (int col = 0; col < DH; ++col) dk_z = fmaf(b_c[s][col], mat_s[j][col], dk_z);
            dk[base_bh + (long long)(t0 + s) * DH + j] = dk_acc[s] + dk_z;
        }
        __syncthreads();

        // Step B7: Route adjoints back across mid-chunk reset
        if (last_rst >= 0) {
            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                const int idx = r * DH + j;
                dW1_0_g[idx] += dW1_g[idx];
                dW2_0_g[idx] += dW2_g[idx];
                dW1_g[idx] = 0.0f;
                dW2_g[idx] = 0.0f;
                dM1_g[idx] = 0.0f;
                dM2_g[idx] = 0.0f;
            }
        }

        // Step B8: Backprop through readout y[s] = q[s] + SiLU(q[s] @ W1_r) @ W2_r
        // Load q_c -> b_a, dy_c -> b_d
        for (int s = 0; s < L; ++s) {
            const long long off = base_bh + (long long)(t0 + s) * DH + j;
            b_a[s][j] = q[off];
            b_d[s][j] = dy[off];
        }
        __syncthreads();

        // B8a. Pre-reset tokens [0, first_rst) read from (W1_ckpt, W2_ckpt) -> grads into (dW1_g, dW2_g)
        if (first_rst > 0) {
            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                W1[r] = w1_ckpt[ck_off + r * DH + j];
                W2[r] = w2_ckpt[ck_off + r * DH + j];
                mat_s[r][j] = W2[r];
            }
            __syncthreads();
            for (int s = 0; s < first_rst; ++s) {
                float z = 0.0f;
                #pragma unroll
                for (int d = 0; d < DH; ++d) z = fmaf(b_a[s][d], W1[d], z);
                const float sg = 1.0f / (1.0f + expf(-z));
                const float sd1 = sg * (1.0f + z * (1.0f - sg));
                b_b[s][j] = z * sg; // hq
                float dhq = 0.0f;
                #pragma unroll
                for (int col = 0; col < DH; ++col) dhq = fmaf(b_d[s][col], mat_s[j][col], dhq);
                b_c[s][j] = dhq * sd1; // dzq
            }
            __syncthreads();
            #pragma unroll
            for (int r = 0; r < DH; ++r) mat_s[r][j] = W1[r];
            __syncthreads();
            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                float a1 = 0.0f, a2 = 0.0f;
                for (int s = 0; s < first_rst; ++s) {
                    a1 = fmaf(b_a[s][r], b_c[s][j], a1);
                    a2 = fmaf(b_b[s][r], b_d[s][j], a2);
                }
                dW1_g[r * DH + j] += a1;
                dW2_g[r * DH + j] += a2;
            }
            for (int s = 0; s < first_rst; ++s) {
                float dq_z = b_d[s][j]; // + q residual
                #pragma unroll
                for (int col = 0; col < DH; ++col) dq_z = fmaf(b_c[s][col], mat_s[j][col], dq_z);
                dq[base_bh + (long long)(t0 + s) * DH + j] = dq_z;
            }
            __syncthreads();
        }

        // B8b. Post-reset tokens [first_rst, L) read from (W1_0, W2_0) -> grads into (dW1_0_g, dW2_0_g)
        if (first_rst < L) {
            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                W1[r] = w1_init[base_w0 + r * DH + j];
                W2[r] = w2_init[base_w0 + r * DH + j];
                mat_s[r][j] = W2[r];
            }
            __syncthreads();
            for (int s = first_rst; s < L; ++s) {
                float z = 0.0f;
                #pragma unroll
                for (int d = 0; d < DH; ++d) z = fmaf(b_a[s][d], W1[d], z);
                const float sg = 1.0f / (1.0f + expf(-z));
                const float sd1 = sg * (1.0f + z * (1.0f - sg));
                b_b[s][j] = z * sg;
                float dhq = 0.0f;
                #pragma unroll
                for (int col = 0; col < DH; ++col) dhq = fmaf(b_d[s][col], mat_s[j][col], dhq);
                b_c[s][j] = dhq * sd1;
            }
            __syncthreads();
            #pragma unroll
            for (int r = 0; r < DH; ++r) mat_s[r][j] = W1[r];
            __syncthreads();
            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                float a1 = 0.0f, a2 = 0.0f;
                for (int s = first_rst; s < L; ++s) {
                    a1 = fmaf(b_a[s][r], b_c[s][j], a1);
                    a2 = fmaf(b_b[s][r], b_d[s][j], a2);
                }
                dW1_0_g[r * DH + j] += a1;
                dW2_0_g[r * DH + j] += a2;
            }
            for (int s = first_rst; s < L; ++s) {
                float dq_z = b_d[s][j];
                #pragma unroll
                for (int col = 0; col < DH; ++col) dq_z = fmaf(b_c[s][col], mat_s[j][col], dq_z);
                dq[base_bh + (long long)(t0 + s) * DH + j] = dq_z;
            }
            __syncthreads();
        }
    }

    // Step B9: t=0 state came from (W1_0, W2_0); emit per-(b,h) meta-init gradients
    const long long out_w = (long long)bh * stride_mat;
    #pragma unroll
    for (int r = 0; r < DH; ++r) {
        const int idx = r * DH + j;
        dw1_init_bh[out_w + idx] = dW1_0_g[idx] + dW1_g[idx];
        dw2_init_bh[out_w + idx] = dW2_0_g[idx] + dW2_g[idx];
    }
}
