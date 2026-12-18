/* Native Fused Document-Isolated Conv1d(k=4)+SiLU & Wave32 RMSNorm Forward/Backward GPU Kernels */
#include "dicernn_gpu_common.cuh"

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
