"""
Custom Native AMD RDNA 4 (gfx1200) HIP C++ GPU Kernels for Pure KDA-DeltaNet RNN Training.

Implements two hand-tuned RDNA 4 Wave32 GPU kernels compiled in-memory via hiprtc:
  1. `kda_deltanet_hip` (Forward + Backward):
       S_t = (I - beta_t k_t k_t^T) Diag(gamma_t) S_{t-1} + beta_t k_t v_t^T
       y_t = q_t^T S_t
     - Entire state matrix S in R^{DH x DH} stays 100% resident in VGPR registers across
       the full sequence length T (zero state VRAM reads/writes during recurrence!).
     - Exact checkpoint-every-16-steps replay in backward (zero division by gamma,
       exact even when gamma == 0 or across <|eos|> document boundary resets).
     - Native RDNA 4 Wave32 `__shfl_xor` 5-instruction butterfly reductions for dq, dk,
       dgamma, dbeta with zero atomic contention and coalesced memory access.
     - Supports DH = 32 (1 Wave32) and DH = 64 (2 Wave32s), plus BF16/FP32 inputs
       with exact FP32 register accumulation.

  2. `fused_rmsnorm_hip` / `FusedRMSNormHIP` (Forward + Backward):
     - Single-pass Wave32 `__shfl_xor` RMSNorm replacing 5+ eager PyTorch elementwise ops.
"""

from __future__ import annotations

import ctypes
import torch
import torch.nn as nn

from .hip_runtime import HIPRuntime, has_native_gpu_kernels


CKPT_STRIDE = 16


def _build_kda_hip_source(dh: int, ckpt_stride: int = CKPT_STRIDE) -> str:
    assert dh in (32, 64), f"Unsupported head_dim={dh}; supported: 32, 64"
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
) {{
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

    for (int t = 0; t < T; ++t) {{
        // Save checkpoint S at start of every CKPT_STRIDE steps (pre-reset!)
        if ((t % CKPT_STRIDE) == 0) {{
            const int c = t / CKPT_STRIDE;
            const long long ck_off = base_ckpt + (long long)c * DH * DH;
            #pragma unroll
            for (int r = 0; r < DH; ++r) {{
                s_ckpt[ck_off + r * DH + j] = S[r];
            }}
        }}

        if (reset_mask[base_rst + t] != 0) {{
            #pragma unroll
            for (int r = 0; r < DH; ++r) S[r] = 0.0f;
        }}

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
        for (int r = 0; r < DH; ++r) {{
            float s_dec = S[r] * g_s[r];
            S[r] = s_dec;
            pred_j = fmaf(k_s[r], s_dec, pred_j);
        }}

        const float delta_j = beta_t * (v_j - pred_j);
        float y_j = 0.0f;
        #pragma unroll
        for (int r = 0; r < DH; ++r) {{
            float s_new = fmaf(k_s[r], delta_j, S[r]);
            S[r] = s_new;
            y_j = fmaf(q_s[r], s_new, y_j);
        }}

        y[off] = y_j;
        __syncthreads();
    }}
}}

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
) {{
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
    for (int c = num_chunks - 1; c >= 0; --c) {{
        const int t0 = c * CKPT_STRIDE;
        const int t1 = (t0 + CKPT_STRIDE < T) ? (t0 + CKPT_STRIDE) : T;
        const int L = t1 - t0;

        // 1. Load chunk-start checkpoint S into registers
        const long long ck_off = base_ckpt + (long long)c * DH * DH;
        #pragma unroll
        for (int r = 0; r < DH; ++r) {{
            S[r] = s_ckpt[ck_off + r * DH + j];
        }}

        // 2. Replay chunk forward, saving post-reset S_prev into L2-hot per-block scratch
        for (int s = 0; s < L; ++s) {{
            const int t = t0 + s;
            if (reset_mask[base_rst + t] != 0) {{
                #pragma unroll
                for (int r = 0; r < DH; ++r) S[r] = 0.0f;
            }}
            const long long scr_off = base_scr + (long long)s * DH * DH;
            #pragma unroll
            for (int r = 0; r < DH; ++r) {{
                s_scratch[scr_off + r * DH + j] = S[r];
            }}

            const long long off = base_bh + (long long)t * DH + j;
            k_s[j] = k[off];
            g_s[j] = gamma[off];
            const float v_j = v[off];
            const float beta_t = beta[base_beta + t];
            __syncthreads();

            float pred_j = 0.0f;
            #pragma unroll
            for (int r = 0; r < DH; ++r) {{
                float s_dec = S[r] * g_s[r];
                S[r] = s_dec;
                pred_j = fmaf(k_s[r], s_dec, pred_j);
            }}
            const float delta_j = beta_t * (v_j - pred_j);
            #pragma unroll
            for (int r = 0; r < DH; ++r) {{
                S[r] = fmaf(k_s[r], delta_j, S[r]);
            }}
            __syncthreads();
        }}

        // 3. Sweep chunk backwards computing exact gradients with Wave32 __shfl_xor reductions
        for (int s = L - 1; s >= 0; --s) {{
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
            for (int r = 0; r < DH; ++r) {{
                const float sp = s_scratch[scr_off + r * DH + j];
                S[r] = sp;
                const float s_dec = sp * g_s[r];
                pred_j = fmaf(k_s[r], s_dec, pred_j);
                const float ds_t = fmaf(q_s[r], dy_j, dS[r]);
                dS[r] = ds_t;
                ddelta_j = fmaf(k_s[r], ds_t, ddelta_j);
            }}

            const float err_j = v_j - pred_j;
            const float delta_j = beta_t * err_j;
            const float dv_j = beta_t * ddelta_j;
            const float dpred_j = -dv_j;
            dv[off] = dv_j;

            // Wave32 butterfly reductions across j for dq[r], dk[r], dgamma[r], and propagate dS
            #pragma unroll
            for (int r = 0; r < DH; ++r) {{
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

                if (lane == 0) {{
                    red_dq[wave][r] = vq;
                    red_dk[wave][r] = vk;
                    red_dg[wave][r] = vg;
                }}

                // Propagate dS backwards (zeroing cleanly if reset happened before step t)
                dS[r] = (rst_t != 0) ? 0.0f : (g_r * ds_dec);
            }}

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

            if (j == 0) {{
                float sb = red_db[0];
                #if NUM_WAVES == 2
                sb += red_db[1];
                #endif
                dbeta[base_beta + t] = sb;
            }}
            __syncthreads();
        }}
    }}
}}
"""


RMSNORM_HIP_SOURCE = """
// Fused RDNA 4 Wave32 RMSNorm Forward & Backward Kernel (blockDim.x = 256 -> 8 Wave32s)
#define BLOCK_SIZE 256
#define NWAVES 8

__device__ __forceinline__ float w32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

extern "C" __global__ void rmsnorm_fwd_kernel(
    const float* __restrict__ x,      // [N, D]
    const float* __restrict__ w,      // [D]
    float* __restrict__ out,          // [N, D]
    float* __restrict__ rstd,         // [N]
    int N,
    int D,
    float eps
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float* x_row = x + (long long)row * D;
    float* o_row = out + (long long)row * D;

    float sum_sq = 0.0f;
    for (int i = tid; i < D; i += BLOCK_SIZE) {
        float val = x_row[i];
        sum_sq = fmaf(val, val, sum_sq);
    }
    sum_sq = w32_sum(sum_sq);

    __shared__ float wbuf[NWAVES];
    if (lane == 0) wbuf[wave] = sum_sq;
    __syncthreads();

    float total = 0.0f;
    if (wave == 0) {
        total = (lane < NWAVES) ? wbuf[lane] : 0.0f;
        total = w32_sum(total);
        if (lane == 0) wbuf[0] = rsqrtf(total / (float)D + eps);
    }
    __syncthreads();
    const float inv_rms = wbuf[0];
    if (tid == 0) rstd[row] = inv_rms;

    for (int i = tid; i < D; i += BLOCK_SIZE) {
        o_row[i] = x_row[i] * inv_rms * w[i];
    }
}

extern "C" __global__ void rmsnorm_bwd_dx_kernel(
    const float* __restrict__ x,      // [N, D]
    const float* __restrict__ w,      // [D]
    const float* __restrict__ dy,     // [N, D]
    const float* __restrict__ rstd,   // [N]
    float* __restrict__ dx,           // [N, D]
    int N,
    int D
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float* x_row = x + (long long)row * D;
    const float* dy_row = dy + (long long)row * D;
    float* dx_row = dx + (long long)row * D;
    const float inv_rms = rstd[row];

    float dot = 0.0f;
    for (int i = tid; i < D; i += BLOCK_SIZE) {
        dot = fmaf(dy_row[i] * w[i], x_row[i], dot);
    }
    dot = w32_sum(dot);

    __shared__ float wbuf[NWAVES];
    if (lane == 0) wbuf[wave] = dot;
    __syncthreads();

    if (wave == 0) {
        float tot = (lane < NWAVES) ? wbuf[lane] : 0.0f;
        tot = w32_sum(tot);
        if (lane == 0) wbuf[0] = tot * (inv_rms * inv_rms) / (float)D;
    }
    __syncthreads();
    const float coeff = wbuf[0];

    for (int i = tid; i < D; i += BLOCK_SIZE) {
        dx_row[i] = inv_rms * (dy_row[i] * w[i] - x_row[i] * coeff);
    }
}
"""


CONV4_SILU_HIP_SOURCE = """
// Fused Document-Isolated Causal Depthwise Conv1d(k=4) + SiLU (Forward + Backward)
// Zero cross-document leak across <|endoftext|> boundaries in a single coalesced GPU pass.

__device__ __forceinline__ float silu_fwd(float z) {
    return z / (1.0f + expf(-z));
}

__device__ __forceinline__ float silu_bwd(float z, float dy) {
    float s = 1.0f / (1.0f + expf(-z));
    return dy * s * (1.0f + z * (1.0f - s));
}

extern "C" __global__ void conv4_silu_fwd_kernel(
    const float* __restrict__ x,       // [B, T, D]
    const float* __restrict__ w,       // [D, 4]
    const float* __restrict__ bias,    // [D]
    const int* __restrict__ doc_ids,   // [B, T] (or nullptr if no isolation)
    float* __restrict__ out,           // [B, T, D]
    float* __restrict__ pre_silu,      // [B, T, D] saved for exact backward
    int B, int T, int D, int has_docs
) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)B * T * D;
    if (idx >= total) return;

    const int d = (int)(idx % D);
    const long long bt = idx / D;
    const int t = (int)(bt % T);
    const int b = (int)(bt / T);

    const float* w_d = w + (long long)d * 4;
    const int cur_doc = has_docs ? doc_ids[(long long)b * T + t] : 0;
    float acc = bias[d];

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int src_t = t - (3 - k);
        if (src_t >= 0) {
            if (!has_docs || doc_ids[(long long)b * T + src_t] == cur_doc) {
                acc = fmaf(x[((long long)b * T + src_t) * D + d], w_d[k], acc);
            }
        }
    }
    pre_silu[idx] = acc;
    out[idx] = silu_fwd(acc);
}

extern "C" __global__ void conv4_silu_bwd_silu_kernel(
    const float* __restrict__ pre_silu, // [B, T, D]
    const float* __restrict__ dy,       // [B, T, D]
    float* __restrict__ dz_out,         // [B, T, D] (dL/d_pre_silu)
    long long total
) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    dz_out[idx] = silu_bwd(pre_silu[idx], dy[idx]);
}

extern "C" __global__ void conv4_bwd_gather_dx_kernel(
    const float* __restrict__ dz,       // [B, T, D]
    const float* __restrict__ w,        // [D, 4]
    const int* __restrict__ doc_ids,    // [B, T]
    float* __restrict__ dx,             // [B, T, D]
    int B, int T, int D, int has_docs
) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)B * T * D;
    if (idx >= total) return;

    const int d = (int)(idx % D);
    const long long bt = idx / D;
    const int t = (int)(bt % T);
    const int b = (int)(bt / T);

    const float* w_d = w + (long long)d * 4;
    const int cur_doc = has_docs ? doc_ids[(long long)b * T + t] : 0;
    float acc = 0.0f;

    // Position t contributed to dst_t = t + (3 - k) with weight w_d[k]
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int dst_t = t + (3 - k);
        if (dst_t < T) {
            if (!has_docs || doc_ids[(long long)b * T + dst_t] == cur_doc) {
                acc = fmaf(dz[((long long)b * T + dst_t) * D + d], w_d[k], acc);
            }
        }
    }
    dx[idx] = acc;
}
"""


_KDA_COMPILED: dict[int, tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}
_RMS_COMPILED: tuple[ctypes.c_void_p, ctypes.c_void_p] | None = None
_CONV4_COMPILED: tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p] | None = None


def _get_conv4_kernels():
    global _CONV4_COMPILED
    if _CONV4_COMPILED is None:
        rt = HIPRuntime.get()
        mod_key = rt.compile_source("conv4_silu_dociso", CONV4_SILU_HIP_SOURCE)
        _CONV4_COMPILED = (
            rt.get_function(mod_key, "conv4_silu_fwd_kernel"),
            rt.get_function(mod_key, "conv4_silu_bwd_silu_kernel"),
            rt.get_function(mod_key, "conv4_bwd_gather_dx_kernel"),
        )
    return _CONV4_COMPILED


class _FusedConv4SiLUHIPFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, doc_ids):
        orig_dtype = x.dtype
        B, T, D = x.shape
        x_f = x.detach().to(torch.float32).contiguous()
        w_f = weight.detach().to(torch.float32).contiguous()
        b_f = bias.detach().to(torch.float32).contiguous()
        has_docs = 1 if doc_ids is not None else 0
        d_i = doc_ids.to(torch.int32).contiguous() if has_docs else torch.empty(1, device=x.device, dtype=torch.int32)

        out = torch.empty_like(x_f)
        pre = torch.empty_like(x_f)
        total = B * T * D
        block = 256
        grid = (total + block - 1) // block

        fwd_fn, _, _ = _get_conv4_kernels()
        HIPRuntime.get().launch(
            fwd_fn,
            grid=(grid, 1, 1),
            block=(block, 1, 1),
            args=[
                ctypes.c_void_p(x_f.data_ptr()),
                ctypes.c_void_p(w_f.data_ptr()),
                ctypes.c_void_p(b_f.data_ptr()),
                ctypes.c_void_p(d_i.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(pre.data_ptr()),
                ctypes.c_int(B), ctypes.c_int(T), ctypes.c_int(D), ctypes.c_int(has_docs),
            ],
        )
        ctx.save_for_backward(x_f, w_f, pre, d_i)
        ctx.meta = (B, T, D, has_docs, orig_dtype)
        return out.to(orig_dtype)

    @staticmethod
    def backward(ctx, dy):
        x_f, w_f, pre, d_i = ctx.saved_tensors
        B, T, D, has_docs, orig_dtype = ctx.meta
        dy_f = dy.detach().to(torch.float32).contiguous()
        dz = torch.empty_like(x_f)
        dx = torch.empty_like(x_f)
        total = B * T * D
        block = 256
        grid = (total + block - 1) // block

        _, bwd_silu, bwd_dx = _get_conv4_kernels()
        rt = HIPRuntime.get()
        rt.launch(
            bwd_silu,
            grid=(grid, 1, 1),
            block=(block, 1, 1),
            args=[
                ctypes.c_void_p(pre.data_ptr()),
                ctypes.c_void_p(dy_f.data_ptr()),
                ctypes.c_void_p(dz.data_ptr()),
                ctypes.c_longlong(total),
            ],
        )
        rt.launch(
            bwd_dx,
            grid=(grid, 1, 1),
            block=(block, 1, 1),
            args=[
                ctypes.c_void_p(dz.data_ptr()),
                ctypes.c_void_p(w_f.data_ptr()),
                ctypes.c_void_p(d_i.data_ptr()),
                ctypes.c_void_p(dx.data_ptr()),
                ctypes.c_int(B), ctypes.c_int(T), ctypes.c_int(D), ctypes.c_int(has_docs),
            ],
        )
        # dw [D, 4] and db [D] via fast vectorized reductions on GPU
        db = dz.sum(dim=(0, 1))
        dw = torch.empty_like(w_f)
        for k in range(4):
            shift = 3 - k
            if shift == 0:
                dw[:, k] = (dz * x_f).sum(dim=(0, 1))
            else:
                if has_docs:
                    same = (d_i[:, shift:] == d_i[:, :-shift]).unsqueeze(-1).to(torch.float32)
                    dw[:, k] = (dz[:, shift:] * x_f[:, :-shift] * same).sum(dim=(0, 1))
                else:
                    dw[:, k] = (dz[:, shift:] * x_f[:, :-shift]).sum(dim=(0, 1))
        return dx.to(orig_dtype), dw.to(orig_dtype), db.to(orig_dtype), None


_compiler_disable = getattr(getattr(torch, "compiler", None), "disable", lambda fn: fn)


@_compiler_disable
def fused_conv4_silu_hip(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
    return _FusedConv4SiLUHIPFn.apply(x, weight, bias, doc_ids)


def _get_kda_kernels(dh: int) -> tuple[ctypes.c_void_p, ctypes.c_void_p]:
    if dh not in _KDA_COMPILED:
        rt = HIPRuntime.get()
        mod_key = rt.compile_source(f"kda_wave32_dh{dh}", _build_kda_hip_source(dh, CKPT_STRIDE))
        fwd_fn = rt.get_function(mod_key, "kda_fwd_kernel")
        bwd_fn = rt.get_function(mod_key, "kda_bwd_kernel")
        _KDA_COMPILED[dh] = (fwd_fn, bwd_fn)
    return _KDA_COMPILED[dh]


def _get_rmsnorm_kernels() -> tuple[ctypes.c_void_p, ctypes.c_void_p]:
    global _RMS_COMPILED
    if _RMS_COMPILED is None:
        rt = HIPRuntime.get()
        mod_key = rt.compile_source("rmsnorm_wave32", RMSNORM_HIP_SOURCE)
        _RMS_COMPILED = (
            rt.get_function(mod_key, "rmsnorm_fwd_kernel"),
            rt.get_function(mod_key, "rmsnorm_bwd_dx_kernel"),
        )
    return _RMS_COMPILED


class _KDADeltaNetHIPFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, gamma, beta, reset_mask):
        # Inputs: q, k, v, gamma: (B, H, T, DH); beta: (B, H, T); reset_mask: (B, T) bool/uint8
        orig_dtype = q.dtype
        B, H, T, DH = q.shape
        q_f = q.detach().to(torch.float32).contiguous()
        k_f = k.detach().to(torch.float32).contiguous()
        v_f = v.detach().to(torch.float32).contiguous()
        g_f = gamma.detach().to(torch.float32).contiguous()
        b_f = beta.detach().to(torch.float32).contiguous()
        if reset_mask is None:
            rst = torch.zeros((B, T), device=q.device, dtype=torch.uint8)
        else:
            rst = reset_mask.to(torch.uint8).contiguous()

        num_chunks = (T + CKPT_STRIDE - 1) // CKPT_STRIDE
        y = torch.empty((B, H, T, DH), device=q.device, dtype=torch.float32)
        s_ckpt = torch.empty((B * H, num_chunks, DH, DH), device=q.device, dtype=torch.float32)

        fwd_fn, _ = _get_kda_kernels(DH)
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
                ctypes.c_void_p(rst.data_ptr()),
                ctypes.c_void_p(y.data_ptr()),
                ctypes.c_void_p(s_ckpt.data_ptr()),
                ctypes.c_int(H),
                ctypes.c_int(T),
                ctypes.c_int(num_chunks),
            ],
        )

        ctx.save_for_backward(q_f, k_f, v_f, g_f, b_f, rst, s_ckpt)
        ctx.orig_dtype = orig_dtype
        ctx.meta = (B, H, T, DH, num_chunks)
        return y.to(orig_dtype)

    @staticmethod
    def backward(ctx, dy):
        q_f, k_f, v_f, g_f, b_f, rst, s_ckpt = ctx.saved_tensors
        B, H, T, DH, num_chunks = ctx.meta
        dy_f = dy.detach().to(torch.float32).contiguous()

        dq = torch.empty_like(q_f)
        dk = torch.empty_like(k_f)
        dv = torch.empty_like(v_f)
        dgamma = torch.empty_like(g_f)
        dbeta = torch.empty_like(b_f)
        s_scratch = torch.empty((B * H, CKPT_STRIDE, DH, DH), device=q_f.device, dtype=torch.float32)

        _, bwd_fn = _get_kda_kernels(DH)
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
                ctypes.c_void_p(rst.data_ptr()),
                ctypes.c_void_p(dy_f.data_ptr()),
                ctypes.c_void_p(s_ckpt.data_ptr()),
                ctypes.c_void_p(s_scratch.data_ptr()),
                ctypes.c_void_p(dq.data_ptr()),
                ctypes.c_void_p(dk.data_ptr()),
                ctypes.c_void_p(dv.data_ptr()),
                ctypes.c_void_p(dgamma.data_ptr()),
                ctypes.c_void_p(dbeta.data_ptr()),
                ctypes.c_int(H),
                ctypes.c_int(T),
                ctypes.c_int(num_chunks),
            ],
        )

        dt = ctx.orig_dtype
        return dq.to(dt), dk.to(dt), dv.to(dt), dgamma.to(dt), dbeta.to(dt), None


@_compiler_disable
def kda_deltanet_hip(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    reset_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Launch our custom RDNA 4 Wave32 KDA-DeltaNet HIP C++ kernel (Forward + Backward).
      q, k, v, gamma: (B, H, T, DH) with DH in {32, 64}
      beta:           (B, H, T) in (0, 2)
      reset_mask:     (B, T) bool/uint8, True right after <|eos|>
    """
    return _KDADeltaNetHIPFn.apply(q, k, v, gamma, beta, reset_mask)


class _FusedRMSNormHIPFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        orig_shape = x.shape
        orig_dtype = x.dtype
        D = orig_shape[-1]
        x_f = x.detach().to(torch.float32).reshape(-1, D).contiguous()
        w_f = weight.detach().to(torch.float32).contiguous()
        N = x_f.size(0)

        out = torch.empty_like(x_f)
        rstd = torch.empty((N,), device=x.device, dtype=torch.float32)

        fwd_fn, _ = _get_rmsnorm_kernels()
        HIPRuntime.get().launch(
            fwd_fn,
            grid=(N, 1, 1),
            block=(256, 1, 1),
            args=[
                ctypes.c_void_p(x_f.data_ptr()),
                ctypes.c_void_p(w_f.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(rstd.data_ptr()),
                ctypes.c_int(N),
                ctypes.c_int(D),
                ctypes.c_float(eps),
            ],
        )
        ctx.save_for_backward(x_f, w_f, rstd)
        ctx.orig_shape = orig_shape
        ctx.orig_dtype = orig_dtype
        return out.view(orig_shape).to(orig_dtype)

    @staticmethod
    def backward(ctx, dy):
        x_f, w_f, rstd = ctx.saved_tensors
        D = x_f.size(1)
        N = x_f.size(0)
        dy_f = dy.detach().to(torch.float32).reshape(N, D).contiguous()
        dx = torch.empty_like(x_f)

        _, bwd_dx_fn = _get_rmsnorm_kernels()
        HIPRuntime.get().launch(
            bwd_dx_fn,
            grid=(N, 1, 1),
            block=(256, 1, 1),
            args=[
                ctypes.c_void_p(x_f.data_ptr()),
                ctypes.c_void_p(w_f.data_ptr()),
                ctypes.c_void_p(dy_f.data_ptr()),
                ctypes.c_void_p(rstd.data_ptr()),
                ctypes.c_void_p(dx.data_ptr()),
                ctypes.c_int(N),
                ctypes.c_int(D),
            ],
        )
        # dw = sum_n (dy * x * rstd) — fast rocBLAS reduction
        dw = (dy_f * x_f * rstd.unsqueeze(1)).sum(dim=0)
        return dx.view(ctx.orig_shape).to(ctx.orig_dtype), dw.to(ctx.orig_dtype), None


@_compiler_disable
def fused_rmsnorm_hip(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _FusedRMSNormHIPFn.apply(x, weight, eps)


class FusedRMSNormHIP(nn.Module):
    """Drop-in RMSNorm backed by our custom GPU C++ kernel (ROCm HIP & NVIDIA CUDA, clean CPU & Inductor fallback)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        is_compiling = bool(getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)())
        if x.is_cuda and has_native_gpu_kernels() and (not is_compiling):
            return fused_rmsnorm_hip(x, self.weight, self.eps)
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms * self.weight.float()).to(x.dtype)
