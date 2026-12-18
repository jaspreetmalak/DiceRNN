/* ============================================================================
 * DiceRNN 100% Native C++/CUDA (+ ROCm HIP portable) GPU Training Engine
 * Zero Python, Zero PyTorch, Zero Autograd Overhead, Static VRAM Arena,
 * cuBLAS FP16 Tensor Cores + FP32 Master Weights + Custom SRAM GenDelta Kernels
 * ============================================================================ */

#include "dicernn/train.hpp"
#include "dicernn_gpu_common.cuh"

/* Include our standalone native forward+backward GPU kernels directly! */
#include "conv4_rmsnorm.hip"
#include "gendelta_sram.hip"

#if defined(DICERNN_GPU_HIP)
#include <rocblas/rocblas.h>
#define gpuMalloc            hipMalloc
#define gpuFree              hipFree
#define gpuMemcpy            hipMemcpy
#define gpuMemcpyAsync       hipMemcpyAsync
#define gpuMemset            hipMemset
#define gpuMemsetAsync       hipMemsetAsync
#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define gpuDeviceSynchronize hipDeviceSynchronize
#define gpuGetDeviceCount    hipGetDeviceCount
#define gpuGetDeviceProperties hipGetDeviceProperties
#define gpuDeviceProp        hipDeviceProp_t
#define gpuGetLastError      hipGetLastError
#define gpuGetErrorString    hipGetErrorString
#define gpuSuccess           hipSuccess
#define gpuMemGetInfo        hipMemGetInfo
#else
#include <cublas_v2.h>
#define gpuMalloc            cudaMalloc
#define gpuFree              cudaFree
#define gpuMemcpy            cudaMemcpy
#define gpuMemcpyAsync       cudaMemcpyAsync
#define gpuMemset            cudaMemset
#define gpuMemsetAsync       cudaMemsetAsync
#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
#define gpuDeviceSynchronize cudaDeviceSynchronize
#define gpuGetDeviceCount    cudaGetDeviceCount
#define gpuGetDeviceProperties cudaGetDeviceProperties
#define gpuDeviceProp        cudaDeviceProp
#define gpuGetLastError      cudaGetLastError
#define gpuGetErrorString    cudaGetErrorString
#define gpuSuccess           cudaSuccess
#define gpuMemGetInfo        cudaMemGetInfo
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

#define GPU_CHECK(call) do { \
    auto _err = (call); \
    if (_err != gpuSuccess) { \
        fprintf(stderr, "[dicernn-gpu] Fatal error %s:%d: %s\n", __FILE__, __LINE__, gpuGetErrorString(_err)); \
        std::abort(); \
    } \
} while (0)

#if defined(DICERNN_GPU_HIP)
#define ROCBLAS_CHECK(call) do { \
    rocblas_status _st = (call); \
    if (_st != rocblas_status_success) { \
        fprintf(stderr, "[dicernn-gpu] rocBLAS error %s:%d: code %d\n", __FILE__, __LINE__, (int)_st); \
        std::abort(); \
    } \
} while (0)
#else
#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _st = (call); \
    if (_st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[dicernn-gpu] cuBLAS error %s:%d: code %d\n", __FILE__, __LINE__, (int)_st); \
        std::abort(); \
    } \
} while (0)
#endif

namespace dicernn {

namespace {

constexpr float GPU_FP16_GRAD_SCALE = 1024.0f;

__device__ __forceinline__ float d_clamp80(float x) {
    return fminf(80.0f, fmaxf(-80.0f, x));
}
__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-d_clamp80(x)));
}
__device__ __forceinline__ float d_silu(float x) {
    return x * d_sigmoid(x);
}
__device__ __forceinline__ float d_silu_grad(float x) {
    float s = d_sigmoid(x);
    return s * (1.0f + x * (1.0f - s));
}

/* ---------------- Precision Cast & Simple Elementwise Kernels ---------------- */

__global__ void cast_f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void add_bias_rows_kernel(float* __restrict__ y, const float* __restrict__ bias, int N, int O) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * O;
    if (idx < total) y[idx] += bias[idx % O];
}

__global__ void reduce_bias_grad_kernel(const float* __restrict__ dy, float* __restrict__ db, int N, int O) {
    int o = blockIdx.x;
    if (o >= O) return;
    float sum = 0.0f;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        sum += dy[(size_t)n * O + o];
    }
    sum = w32_sum(sum);
    __shared__ float sm[8];
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) sm[w] = sum;
    __syncthreads();
    if (w == 0) {
        float tot = (l < (blockDim.x >> 5)) ? sm[l] : 0.0f;
        tot = w32_sum(tot);
        if (l == 0) db[o] += tot;
    }
}

__global__ void add_inplace_kernel(float* __restrict__ a, const float* __restrict__ b, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

__global__ void scale_inplace_kernel(float* __restrict__ a, float s, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] *= s;
}

__global__ void emb_fwd_kernel(const int32_t* __restrict__ ids, const float* __restrict__ emb, float* __restrict__ out, int N, int D, int V) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int n = (int)(idx / D);
    int d = (int)(idx % D);
    int tid = ids[n];
    if (tid < 0) tid = 0;
    if (tid >= V) tid = V - 1;
    out[idx] = emb[(size_t)tid * D + d];
}

__global__ void emb_bwd_kernel(const int32_t* __restrict__ ids, const float* __restrict__ dx, float* __restrict__ demb, int N, int D, int V) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int n = (int)(idx / D);
    int d = (int)(idx % D);
    int tid = ids[n];
    if (tid < 0) tid = 0;
    if (tid >= V) tid = V - 1;
    atomicAdd(&demb[(size_t)tid * D + d], dx[idx]);
}

/* RMSNorm weight gradient dw[D] += sum_n dy[n, d] * x[n, d] * rstd[n] */
__global__ void rmsnorm_bwd_dw_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dy,
    const float* __restrict__ rstd,
    float* __restrict__ dw,
    int N, int D
) {
    int d = blockIdx.x;
    if (d >= D) return;
    float acc = 0.0f;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        acc = fmaf(dy[(size_t)n * D + d] * x[(size_t)n * D + d], rstd[n], acc);
    }
    acc = w32_sum(acc);
    __shared__ float sm[8];
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) sm[w] = acc;
    __syncthreads();
    if (w == 0) {
        float tot = (l < (blockDim.x >> 5)) ? sm[l] : 0.0f;
        tot = w32_sum(tot);
        if (l == 0) dw[d] += tot;
    }
}

/* RMSNorm dx accumulation variant: dx += inv_rms * (dy * w - x * coeff) */
__global__ void rmsnorm_bwd_dx_accum_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ dy,
    const float* __restrict__ rstd,
    float* __restrict__ dx,
    int N, int D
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
        dx_row[i] += inv_rms * (dy_row[i] * w[i] - x_row[i] * coeff);
    }
}

/* Conv4 dw[D, 4] and db[D] backward reduction */
__global__ void conv4_bwd_dw_db_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dz,
    const int* __restrict__ doc_ids,
    float* __restrict__ dw,
    float* __restrict__ db,
    int B, int T, int D, int has_docs
) {
    int d = blockIdx.x;
    if (d >= D) return;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, sb = 0.0f;
    const int N = B * T;
    for (int bt = threadIdx.x; bt < N; bt += blockDim.x) {
        int b = bt / T;
        int t = bt % T;
        float dzv = dz[(size_t)bt * D + d];
        sb += dzv;
        int cur_doc = has_docs ? doc_ids[bt] : 0;
        if (t >= 3 && (!has_docs || doc_ids[bt - 3] == cur_doc)) s0 = fmaf(dzv, x[(size_t)(bt - 3) * D + d], s0);
        if (t >= 2 && (!has_docs || doc_ids[bt - 2] == cur_doc)) s1 = fmaf(dzv, x[(size_t)(bt - 2) * D + d], s1);
        if (t >= 1 && (!has_docs || doc_ids[bt - 1] == cur_doc)) s2 = fmaf(dzv, x[(size_t)(bt - 1) * D + d], s2);
        s3 = fmaf(dzv, x[(size_t)bt * D + d], s3);
    }
    s0 = w32_sum(s0); s1 = w32_sum(s1); s2 = w32_sum(s2); s3 = w32_sum(s3); sb = w32_sum(sb);
    __shared__ float sm[5][8];
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) { sm[0][w] = s0; sm[1][w] = s1; sm[2][w] = s2; sm[3][w] = s3; sm[4][w] = sb; }
    __syncthreads();
    if (w == 0) {
        int nw = blockDim.x >> 5;
        float t0 = (l < nw) ? sm[0][l] : 0.0f;
        float t1 = (l < nw) ? sm[1][l] : 0.0f;
        float t2 = (l < nw) ? sm[2][l] : 0.0f;
        float t3 = (l < nw) ? sm[3][l] : 0.0f;
        float tb = (l < nw) ? sm[4][l] : 0.0f;
        t0 = w32_sum(t0); t1 = w32_sum(t1); t2 = w32_sum(t2); t3 = w32_sum(t3); tb = w32_sum(tb);
        if (l == 0) {
            dw[(size_t)d * 4 + 0] += t0;
            dw[(size_t)d * 4 + 1] += t1;
            dw[(size_t)d * 4 + 2] += t2;
            dw[(size_t)d * 4 + 3] += t3;
            db[d] += tb;
        }
    }
}

/* ---------------- Fused L2Norm + Layout Transpose [B,T,H,Dh] <-> [B,H,T,Dh] ---------------- */

__global__ void l2norm_to_bhtd_fwd_kernel(
    const float* __restrict__ x_btd,
    float* __restrict__ y_bhtd,
    float* __restrict__ inv_nrm,
    int B, int T, int H, int Dh
) {
    int bh_t = blockIdx.x;
    int total_rows = B * T * H;
    if (bh_t >= total_rows) return;
    int h = bh_t % H;
    int bt = bh_t / H;
    int t = bt % T;
    int b = bt / T;

    const float* xr = x_btd + ((size_t)bt * H + h) * Dh;
    float* yr = y_bhtd + (((size_t)b * H + h) * T + t) * Dh;

    float ss = 0.0f;
    for (int j = threadIdx.x; j < Dh; j += blockDim.x) {
        float v = xr[j];
        ss = fmaf(v, v, ss);
    }
    ss = w32_sum(ss);
    __shared__ float sm[4];
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) sm[w] = ss;
    __syncthreads();
    if (w == 0) {
        float tot = (l < (blockDim.x >> 5)) ? sm[l] : 0.0f;
        tot = w32_sum(tot);
        if (l == 0) sm[0] = rsqrtf(tot + 1e-6f);
    }
    __syncthreads();
    float inv = sm[0];
    if (threadIdx.x == 0) inv_nrm[bh_t] = inv;
    for (int j = threadIdx.x; j < Dh; j += blockDim.x) {
        yr[j] = xr[j] * inv;
    }
}

__global__ void l2norm_from_bhtd_bwd_kernel(
    const float* __restrict__ y_bhtd,
    const float* __restrict__ dy_bhtd,
    const float* __restrict__ inv_nrm,
    float* __restrict__ dx_btd,
    int B, int T, int H, int Dh, int accum
) {
    int bh_t = blockIdx.x;
    int total_rows = B * T * H;
    if (bh_t >= total_rows) return;
    int h = bh_t % H;
    int bt = bh_t / H;
    int t = bt % T;
    int b = bt / T;

    const float* yr  = y_bhtd  + (((size_t)b * H + h) * T + t) * Dh;
    const float* dyr = dy_bhtd + (((size_t)b * H + h) * T + t) * Dh;
    float* dxr       = dx_btd  + ((size_t)bt * H + h) * Dh;
    float inv = inv_nrm[bh_t];

    float dot = 0.0f;
    for (int j = threadIdx.x; j < Dh; j += blockDim.x) {
        dot = fmaf(dyr[j], yr[j], dot);
    }
    dot = w32_sum(dot);
    __shared__ float sm[4];
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) sm[w] = dot;
    __syncthreads();
    if (w == 0) {
        float tot = (l < (blockDim.x >> 5)) ? sm[l] : 0.0f;
        tot = w32_sum(tot);
        if (l == 0) sm[0] = tot;
    }
    __syncthreads();
    float d = sm[0];
    for (int j = threadIdx.x; j < Dh; j += blockDim.x) {
        float g = inv * (dyr[j] - d * yr[j]);
        if (accum) dxr[j] += g;
        else       dxr[j]  = g;
    }
}

/* Fused a_raw = kc + a_scale * ac + L2Norm + transpose [B,T,H,Dh] -> [B,H,T,Dh] */
__global__ void a_combine_l2norm_to_bhtd_fwd_kernel(
    const float* __restrict__ kc,
    const float* __restrict__ ac,
    const float* __restrict__ a_scale,
    float* __restrict__ an_bhtd,
    float* __restrict__ inv_a,
    int B, int T, int H, int Dh
) {
    int bh_t = blockIdx.x;
    if (bh_t >= B * T * H) return;
    int h = bh_t % H;
    int bt = bh_t / H;
    int t = bt % T;
    int b = bt / T;

    const float* kcr = kc + ((size_t)bt * H + h) * Dh;
    const float* acr = ac + ((size_t)bt * H + h) * Dh;
    const float* scr = a_scale + (size_t)h * Dh;
    float* anr       = an_bhtd + (((size_t)b * H + h) * T + t) * Dh;

    float ss = 0.0f;
    for (int j = threadIdx.x; j < Dh; j += blockDim.x) {
        float v = fmaf(scr[j], acr[j], kcr[j]);
        ss = fmaf(v, v, ss);
    }
    ss = w32_sum(ss);
    __shared__ float sm[4];
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) sm[w] = ss;
    __syncthreads();
    if (w == 0) {
        float tot = (l < (blockDim.x >> 5)) ? sm[l] : 0.0f;
        tot = w32_sum(tot);
        if (l == 0) sm[0] = rsqrtf(tot + 1e-6f);
    }
    __syncthreads();
    float inv = sm[0];
    if (threadIdx.x == 0) inv_a[bh_t] = inv;
    for (int j = threadIdx.x; j < Dh; j += blockDim.x) {
        anr[j] = fmaf(scr[j], acr[j], kcr[j]) * inv;
    }
}

/* Split d_araw -> d_kc += d_araw, d_ac = d_araw * a_scale, d_a_scale += sum_n d_araw * ac */
__global__ void a_scale_bwd_kernel(
    const float* __restrict__ d_araw,
    const float* __restrict__ ac,
    const float* __restrict__ a_scale,
    float* __restrict__ d_kc,
    float* __restrict__ d_ac,
    float* __restrict__ d_a_scale,
    int N, int D
) {
    int d = blockIdx.x;
    if (d >= D) return;
    float sc = a_scale[d];
    float acc = 0.0f;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        size_t idx = (size_t)n * D + d;
        float da = d_araw[idx];
        d_kc[idx] += da;
        d_ac[idx]  = da * sc;
        acc = fmaf(da, ac[idx], acc);
    }
    acc = w32_sum(acc);
    __shared__ float sm[8];
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) sm[w] = acc;
    __syncthreads();
    if (w == 0) {
        float tot = (l < (blockDim.x >> 5)) ? sm[l] : 0.0f;
        tot = w32_sum(tot);
        if (l == 0) d_a_scale[d] += tot;
    }
}

/* Fused v_first residual + transpose [B,T,H,Dh] -> [B,H,T,Dh] */
__global__ void vres_to_bhtd_fwd_kernel(
    const float* __restrict__ vc,
    const float* __restrict__ v_first,
    float* __restrict__ vres_gate_io, /* in: pre-sigmoid; out: alpha=sigmoid */
    float* __restrict__ v_bhtd,
    int B, int T, int H, int Dh, int has_vres
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int D = H * Dh;
    size_t total = (size_t)B * T * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    int h = d / Dh;
    int j = d % Dh;
    size_t bt = idx / D;
    int t = (int)(bt % T);
    int b = (int)(bt / T);

    float vf = vc[idx];
    if (has_vres) {
        float al = d_sigmoid(vres_gate_io[idx]);
        vres_gate_io[idx] = al;
        vf = vf + al * (v_first[idx] - vf);
    }
    v_bhtd[(((size_t)b * H + h) * T + t) * Dh + j] = vf;
}

__global__ void vres_from_bhtd_bwd_kernel(
    const float* __restrict__ dv_bhtd,
    const float* __restrict__ vc,
    const float* __restrict__ v_first,
    const float* __restrict__ vres_alpha,
    float* __restrict__ d_vc,
    float* __restrict__ d_v_first,
    float* __restrict__ d_vres_pre,
    int B, int T, int H, int Dh, int mode /* 0=plain, 1=layer0(add d_v_first), 2=layer>0(vres) */
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int D = H * Dh;
    size_t total = (size_t)B * T * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    int h = d / Dh;
    int j = d % Dh;
    size_t bt = idx / D;
    int t = (int)(bt % T);
    int b = (int)(bt / T);

    float dv = dv_bhtd[(((size_t)b * H + h) * T + t) * Dh + j];
    if (mode == 0) {
        d_vc[idx] = dv;
    } else if (mode == 1) {
        d_vc[idx] = dv + d_v_first[idx];
    } else {
        float al = vres_alpha[idx];
        d_vc[idx]       = dv * (1.0f - al);
        d_v_first[idx] += dv * al;
        d_vres_pre[idx] = dv * (v_first[idx] - vc[idx]) * al * (1.0f - al);
    }
}

/* Fused gamma = sigmoid(gamma_pre) + transpose [B,T,H,Dh] <-> [B,H,T,Dh] */
__global__ void gamma_sig_to_bhtd_fwd_kernel(
    const float* __restrict__ gamma_pre_btd,
    float* __restrict__ gamma_bhtd,
    int B, int T, int H, int Dh
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int D = H * Dh;
    size_t total = (size_t)B * T * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    int h = d / Dh, j = d % Dh;
    size_t bt = idx / D;
    int t = (int)(bt % T), b = (int)(bt / T);
    gamma_bhtd[(((size_t)b * H + h) * T + t) * Dh + j] = d_sigmoid(gamma_pre_btd[idx]);
}

__global__ void gamma_sig_from_bhtd_bwd_kernel(
    const float* __restrict__ dgamma_bhtd,
    const float* __restrict__ gamma_bhtd,
    float* __restrict__ dgamma_pre_btd,
    int B, int T, int H, int Dh
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int D = H * Dh;
    size_t total = (size_t)B * T * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    int h = d / Dh, j = d % Dh;
    size_t bt = idx / D;
    int t = (int)(bt % T), b = (int)(bt / T);
    size_t bh_off = (((size_t)b * H + h) * T + t) * Dh + j;
    float g = gamma_bhtd[bh_off];
    dgamma_pre_btd[idx] = dgamma_bhtd[bh_off] * g * (1.0f - g);
}

/* Fused scalar gate scale*sigmoid(x) + transpose [B,T,H] <-> [B,H,T] */
__global__ void gate_scale_sig_to_bht_fwd_kernel(
    const float* __restrict__ pre_bth,
    float* __restrict__ out_bht,
    float scale, int B, int T, int H
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * T * H;
    if (idx >= total) return;
    int h = (int)(idx % H);
    size_t bt = idx / H;
    int t = (int)(bt % T), b = (int)(bt / T);
    out_bht[((size_t)b * H + h) * T + t] = scale * d_sigmoid(pre_bth[idx]);
}

__global__ void gate_scale_sig_from_bht_bwd_kernel(
    const float* __restrict__ dout_bht,
    const float* __restrict__ out_bht,
    float* __restrict__ dpre_bth,
    float scale, int B, int T, int H
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * T * H;
    if (idx >= total) return;
    int h = (int)(idx % H);
    size_t bt = idx / H;
    int t = (int)(bt % T), b = (int)(bt / T);
    size_t off = ((size_t)b * H + h) * T + t;
    float v = out_bht[off];
    dpre_bth[idx] = dout_bht[off] * v * (1.0f - v / scale);
}

/* Transpose y_rec [B,H,T,Dh] <-> [B,T,H,Dh] */
__global__ void transpose_bhtd_to_btd_kernel(
    const float* __restrict__ src_bhtd,
    float* __restrict__ dst_btd,
    int B, int T, int H, int Dh
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int D = H * Dh;
    size_t total = (size_t)B * T * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    int h = d / Dh, j = d % Dh;
    size_t bt = idx / D;
    int t = (int)(bt % T), b = (int)(bt / T);
    dst_btd[idx] = src_bhtd[(((size_t)b * H + h) * T + t) * Dh + j];
}

__global__ void transpose_btd_to_bhtd_kernel(
    const float* __restrict__ src_btd,
    float* __restrict__ dst_bhtd,
    int B, int T, int H, int Dh
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int D = H * Dh;
    size_t total = (size_t)B * T * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    int h = d / Dh, j = d % Dh;
    size_t bt = idx / D;
    int t = (int)(bt % T), b = (int)(bt / T);
    dst_bhtd[(((size_t)b * H + h) * T + t) * Dh + j] = src_btd[idx];
}

__global__ void silu_fwd_kernel(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = d_silu(x[i]);
}

__global__ void silu_bwd_inplace_kernel(const float* __restrict__ x, float* __restrict__ dy, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dy[i] *= d_silu_grad(x[i]);
}

/* Fused y_gated = yn * silu(gp) & backward */
__global__ void gate_silu_mul_fwd_kernel(
    const float* __restrict__ yn,
    const float* __restrict__ gp,
    float* __restrict__ y_gated,
    size_t n
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y_gated[i] = yn[i] * d_silu(gp[i]);
}

__global__ void gate_silu_mul_bwd_kernel(
    const float* __restrict__ yn,
    const float* __restrict__ gp,
    const float* __restrict__ d_ygated,
    float* __restrict__ d_yn,
    float* __restrict__ d_gp,
    size_t n
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float dg = d_ygated[i];
        float g  = gp[i];
        d_yn[i] = dg * d_silu(g);
        d_gp[i] = dg * yn[i] * d_silu_grad(g);
    }
}

/* Fused SwiGLU forward/backward: gu[N, 2*F] -> mid[N, F] */
__global__ void swiglu_fwd_kernel(const float* __restrict__ gu, float* __restrict__ mid, int N, int F) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * F;
    if (idx >= total) return;
    int n = (int)(idx / F);
    int f = (int)(idx % F);
    const float* gur = gu + (size_t)n * 2 * F;
    mid[idx] = d_silu(gur[f]) * gur[F + f];
}

__global__ void swiglu_bwd_kernel(
    const float* __restrict__ gu,
    const float* __restrict__ d_mid,
    float* __restrict__ d_gu,
    int N, int F
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * F;
    if (idx >= total) return;
    int n = (int)(idx / F);
    int f = (int)(idx % F);
    const float* gur = gu + (size_t)n * 2 * F;
    float* dgur = d_gu + (size_t)n * 2 * F;
    float g = gur[f], u = gur[F + f], dm = d_mid[idx];
    dgur[f]     = dm * u * d_silu_grad(g);
    dgur[F + f] = dm * d_silu(g);
}

/* ---------------- Generic Dynamic-Dh Recurrent GPU Kernels (for Dh != 64, KDA, Titans, or exact FP32!) ---------------- */
/* One block per (b, h), blockDim.x = Dh (supports any Dh <= 128). Exact FP32 state history in global DRAM. */
__global__ void gendelta_generic_fwd_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ a, const float* __restrict__ v,
    const float* __restrict__ gamma, const float* __restrict__ be,
    const float* __restrict__ bw, const unsigned char* __restrict__ rst,
    float* __restrict__ y, float* __restrict__ s_hist,
    int H, int T, int Dh
) {
    const int bh = blockIdx.x;
    const int b  = bh / H;
    const int j  = threadIdx.x;
    if (j >= Dh) return;

    extern __shared__ float smem[];
    float* qs = smem;
    float* ks = smem + Dh;
    float* as = smem + 2 * Dh;
    float* gs = smem + 3 * Dh;

    float S[128];
    for (int r = 0; r < Dh; ++r) S[r] = 0.0f;

    const size_t base_bh = (size_t)bh * T * Dh;
    const size_t base_sc = (size_t)bh * T;
    const size_t base_rst = (size_t)b * T;
    const size_t base_sh = (size_t)bh * T * Dh * Dh;

    for (int t = 0; t < T; ++t) {
        if (rst[base_rst + t]) {
            for (int r = 0; r < Dh; ++r) S[r] = 0.0f;
        }
        size_t sh_off = base_sh + (size_t)t * Dh * Dh;
        for (int r = 0; r < Dh; ++r) s_hist[sh_off + (size_t)r * Dh + j] = S[r];

        size_t off = base_bh + (size_t)t * Dh + j;
        qs[j] = q[off]; ks[j] = k[off]; as[j] = a[off]; gs[j] = gamma[off];
        float vj = v[off];
        float be_t = be[base_sc + t], bw_t = bw[base_sc + t];
        __syncthreads();

        float pred = 0.0f;
        for (int r = 0; r < Dh; ++r) {
            float sd = S[r] * gs[r];
            S[r] = sd;
            pred = fmaf(as[r], sd, pred);
        }
        float erase = -be_t * pred;
        float write =  bw_t * vj;
        float yj = 0.0f;
        for (int r = 0; r < Dh; ++r) {
            float sn = fmaf(ks[r], write, fmaf(as[r], erase, S[r]));
            S[r] = sn;
            yj = fmaf(qs[r], sn, yj);
        }
        y[off] = yj;
        __syncthreads();
    }
}

__global__ void gendelta_generic_bwd_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ a, const float* __restrict__ v,
    const float* __restrict__ gamma, const float* __restrict__ be,
    const float* __restrict__ bw, const unsigned char* __restrict__ rst,
    const float* __restrict__ dy, const float* __restrict__ s_hist,
    float* __restrict__ dq, float* __restrict__ dk, float* __restrict__ da,
    float* __restrict__ dv, float* __restrict__ dgamma,
    float* __restrict__ dbe, float* __restrict__ dbw,
    int H, int T, int Dh
) {
    const int bh = blockIdx.x;
    const int b  = bh / H;
    const int j  = threadIdx.x;
    if (j >= Dh) return;

    extern __shared__ float smem[];
    float* qs = smem;
    float* ks = smem + Dh;
    float* as = smem + 2 * Dh;
    float* gs = smem + 3 * Dh;
    float* red = smem + 4 * Dh; /* [Dh] scratch for warp/block reduction */

    float dS[128];
    for (int r = 0; r < Dh; ++r) dS[r] = 0.0f;

    const size_t base_bh = (size_t)bh * T * Dh;
    const size_t base_sc = (size_t)bh * T;
    const size_t base_rst = (size_t)b * T;
    const size_t base_sh = (size_t)bh * T * Dh * Dh;

    for (int t = T - 1; t >= 0; --t) {
        size_t off = base_bh + (size_t)t * Dh + j;
        size_t sh_off = base_sh + (size_t)t * Dh * Dh;
        unsigned char rst_t = rst[base_rst + t];

        qs[j] = q[off]; ks[j] = k[off]; as[j] = a[off]; gs[j] = gamma[off];
        float vj = v[off], dyj = dy[off];
        float be_t = be[base_sc + t], bw_t = bw[base_sc + t];
        __syncthreads();

        float pred = 0.0f, pw = 0.0f, pe = 0.0f;
        for (int r = 0; r < Dh; ++r) {
            float sp = s_hist[sh_off + (size_t)r * Dh + j];
            pred = fmaf(as[r], sp * gs[r], pred);
            float dst = fmaf(qs[r], dyj, dS[r]);
            dS[r] = dst;
            pw = fmaf(ks[r], dst, pw);
            pe = fmaf(as[r], dst, pe);
        }
        dv[off] = bw_t * pw;
        float erase = -be_t * pred;
        float write =  bw_t * vj;
        float dpred = -be_t * pe;

        /* Reduce dbe & dbw across j */
        red[j] = -pred * pe;
        __syncthreads();
        if (j == 0) {
            float s = 0.0f; for (int c = 0; c < Dh; ++c) s += red[c];
            dbe[base_sc + t] = s;
        }
        __syncthreads();
        red[j] = vj * pw;
        __syncthreads();
        if (j == 0) {
            float s = 0.0f; for (int c = 0; c < Dh; ++c) s += red[c];
            dbw[base_sc + t] = s;
        }
        __syncthreads();

        for (int r = 0; r < Dh; ++r) {
            float sp = s_hist[sh_off + (size_t)r * Dh + j];
            float gr = gs[r], ar = as[r], kr = ks[r];
            float s_dec = sp * gr;
            float s_new = fmaf(kr, write, fmaf(ar, erase, s_dec));
            float dst = dS[r];
            float ds_dec = fmaf(ar, dpred, dst);
            dS[r] = rst_t ? 0.0f : (gr * ds_dec);

            /* 4 row reductions across j using shared red[Dh] */
            red[j] = s_new * dyj; __syncthreads();
            if (j == 0) { float s = 0.0f; for (int c = 0; c < Dh; ++c) s += red[c]; dq[base_bh + (size_t)t * Dh + r] = s; }
            __syncthreads();

            red[j] = dst * write; __syncthreads();
            if (j == 0) { float s = 0.0f; for (int c = 0; c < Dh; ++c) s += red[c]; dk[base_bh + (size_t)t * Dh + r] = s; }
            __syncthreads();

            red[j] = fmaf(dst, erase, s_dec * dpred); __syncthreads();
            if (j == 0) { float s = 0.0f; for (int c = 0; c < Dh; ++c) s += red[c]; da[base_bh + (size_t)t * Dh + r] = s; }
            __syncthreads();

            red[j] = ds_dec * sp; __syncthreads();
            if (j == 0) { float s = 0.0f; for (int c = 0; c < Dh; ++c) s += red[c]; dgamma[base_bh + (size_t)t * Dh + r] = s; }
            __syncthreads();
        }
    }
}

/* Generic KDA + TitansMomentum GPU kernels (supports any Dh <= 128) */
__global__ void kda_titans_fwd_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ gamma,
    const float* __restrict__ beta, const float* __restrict__ eta, /* nullptr for KDA */
    const unsigned char* __restrict__ rst,
    float* __restrict__ y, float* __restrict__ s_hist, float* __restrict__ m_hist,
    int H, int T, int Dh, int is_titans
) {
    const int bh = blockIdx.x;
    const int b  = bh / H;
    const int j  = threadIdx.x;
    if (j >= Dh) return;

    extern __shared__ float smem[];
    float* qs = smem;
    float* ks = smem + Dh;
    float* gs = smem + 2 * Dh;

    float S[128], M[128];
    for (int r = 0; r < Dh; ++r) { S[r] = 0.0f; M[r] = 0.0f; }

    const size_t base_bh = (size_t)bh * T * Dh;
    const size_t base_sc = (size_t)bh * T;
    const size_t base_rst = (size_t)b * T;
    const size_t base_sh = (size_t)bh * T * Dh * Dh;

    for (int t = 0; t < T; ++t) {
        if (rst[base_rst + t]) {
            for (int r = 0; r < Dh; ++r) { S[r] = 0.0f; M[r] = 0.0f; }
        }
        size_t sh_off = base_sh + (size_t)t * Dh * Dh;
        for (int r = 0; r < Dh; ++r) {
            s_hist[sh_off + (size_t)r * Dh + j] = S[r];
            if (is_titans) m_hist[sh_off + (size_t)r * Dh + j] = M[r];
        }
        size_t off = base_bh + (size_t)t * Dh + j;
        qs[j] = q[off]; ks[j] = k[off]; gs[j] = gamma[off];
        float vj = v[off];
        float bt = beta[base_sc + t];
        float et = is_titans ? eta[base_sc + t] : 0.0f;
        __syncthreads();

        float pred = 0.0f;
        for (int r = 0; r < Dh; ++r) {
            float sd = S[r] * gs[r];
            S[r] = sd;
            pred = fmaf(ks[r], sd, pred);
        }
        float b_err = bt * (vj - pred);
        float yj = 0.0f;
        for (int r = 0; r < Dh; ++r) {
            float sn;
            if (is_titans) {
                float mn = fmaf(et, M[r], ks[r] * b_err);
                M[r] = mn;
                sn = S[r] + mn;
            } else {
                sn = fmaf(ks[r], b_err, S[r]);
            }
            S[r] = sn;
            yj = fmaf(qs[r], sn, yj);
        }
        y[off] = yj;
        __syncthreads();
    }
}

__global__ void kda_titans_bwd_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ gamma,
    const float* __restrict__ beta, const float* __restrict__ eta,
    const unsigned char* __restrict__ rst, const float* __restrict__ dy,
    const float* __restrict__ s_hist, const float* __restrict__ m_hist,
    float* __restrict__ dq, float* __restrict__ dk, float* __restrict__ dv,
    float* __restrict__ dgamma, float* __restrict__ dbeta, float* __restrict__ deta,
    int H, int T, int Dh, int is_titans
) {
    const int bh = blockIdx.x;
    const int b  = bh / H;
    const int j  = threadIdx.x;
    if (j >= Dh) return;

    extern __shared__ float smem[];
    float* qs = smem;
    float* ks = smem + Dh;
    float* gs = smem + 2 * Dh;
    float* red = smem + 3 * Dh;

    float dS[128], dM[128];
    for (int r = 0; r < Dh; ++r) { dS[r] = 0.0f; dM[r] = 0.0f; }

    const size_t base_bh = (size_t)bh * T * Dh;
    const size_t base_sc = (size_t)bh * T;
    const size_t base_rst = (size_t)b * T;
    const size_t base_sh = (size_t)bh * T * Dh * Dh;

    for (int t = T - 1; t >= 0; --t) {
        size_t off = base_bh + (size_t)t * Dh + j;
        size_t sh_off = base_sh + (size_t)t * Dh * Dh;
        unsigned char rst_t = rst[base_rst + t];

        qs[j] = q[off]; ks[j] = k[off]; gs[j] = gamma[off];
        float vj = v[off], dyj = dy[off];
        float bt = beta[base_sc + t];
        float et = is_titans ? eta[base_sc + t] : 0.0f;
        __syncthreads();

        float pred = 0.0f, pk = 0.0f;
        for (int r = 0; r < Dh; ++r) {
            float sp = s_hist[sh_off + (size_t)r * Dh + j];
            pred = fmaf(ks[r], sp * gs[r], pred);
            float dst = fmaf(qs[r], dyj, dS[r]);
            dS[r] = dst;
            float dmt = is_titans ? (dM[r] + dst) : dst;
            if (is_titans) dM[r] = dmt;
            pk = fmaf(ks[r], dmt, pk);
        }
        float err = vj - pred;
        dv[off] = bt * pk;
        float dpred = -bt * pk;

        red[j] = err * pk; __syncthreads();
        if (j == 0) { float s = 0.0f; for (int c = 0; c < Dh; ++c) s += red[c]; dbeta[base_sc + t] = s; }
        __syncthreads();

        float eta_j = 0.0f;
        for (int r = 0; r < Dh; ++r) {
            float sp = s_hist[sh_off + (size_t)r * Dh + j];
            float mp = is_titans ? m_hist[sh_off + (size_t)r * Dh + j] : 0.0f;
            float gr = gs[r], kr = ks[r];
            float s_dec = sp * gr;
            float s_new = is_titans ? (s_dec + et * mp + bt * kr * err) : fmaf(bt * kr, err, s_dec);
            float dst = dS[r];
            float dmt = is_titans ? dM[r] : dst;
            float ds_dec = fmaf(kr, dpred, dst);
            if (is_titans) eta_j = fmaf(dmt, mp, eta_j);
            dS[r] = rst_t ? 0.0f : (gr * ds_dec);
            if (is_titans) dM[r] = rst_t ? 0.0f : (et * dmt);

            red[j] = s_new * dyj; __syncthreads();
            if (j == 0) { float s = 0.0f; for (int c = 0; c < Dh; ++c) s += red[c]; dq[base_bh + (size_t)t * Dh + r] = s; }
            __syncthreads();

            red[j] = fmaf(dmt, bt * err, s_dec * dpred); __syncthreads();
            if (j == 0) { float s = 0.0f; for (int c = 0; c < Dh; ++c) s += red[c]; dk[base_bh + (size_t)t * Dh + r] = s; }
            __syncthreads();

            red[j] = ds_dec * sp; __syncthreads();
            if (j == 0) { float s = 0.0f; for (int c = 0; c < Dh; ++c) s += red[c]; dgamma[base_bh + (size_t)t * Dh + r] = s; }
            __syncthreads();
        }
        if (is_titans) {
            red[j] = eta_j; __syncthreads();
            if (j == 0) { float s = 0.0f; for (int c = 0; c < Dh; ++c) s += red[c]; deta[base_sc + t] = s; }
            __syncthreads();
        }
    }
}

/* ---------------- Fused Online Cross-Entropy Forward + In-Place Backward ---------------- */
__global__ void fused_ce_fwd_bwd_kernel(
    float* __restrict__ logits,       /* [M, V] overwritten in-place with dLogits! */
    const int32_t* __restrict__ y_ids,/* [M] */
    float* __restrict__ loss_sum_out, /* scalar atomicAdd */
    int M, int V, float grad_scale
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    float* zr = logits + (size_t)row * V;
    int tgt = y_ids[row];
    if (tgt < 0) tgt = 0;
    if (tgt >= V) tgt = V - 1;

    float mx = -1e30f;
    for (int v = tid; v < V; v += BLOCK_SIZE) {
        mx = fmaxf(mx, zr[v]);
    }
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    __shared__ float sm[NWAVES];
    if (lane == 0) sm[wave] = mx;
    __syncthreads();
    if (wave == 0) {
        float m = (lane < NWAVES) ? sm[lane] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
        if (lane == 0) sm[0] = m;
    }
    __syncthreads();
    float row_max = sm[0];

    float sum_e = 0.0f;
    for (int v = tid; v < V; v += BLOCK_SIZE) {
        sum_e += expf(zr[v] - row_max);
    }
    sum_e = w32_sum(sum_e);
    if (lane == 0) sm[wave] = sum_e;
    __syncthreads();
    if (wave == 0) {
        float s = (lane < NWAVES) ? sm[lane] : 0.0f;
        s = w32_sum(s);
        if (lane == 0) sm[0] = s;
    }
    __syncthreads();
    float row_sum = sm[0];
    float inv_s = 1.0f / row_sum;

    if (tid == 0) {
        float loss_i = (row_max + logf(row_sum)) - zr[tgt];
        atomicAdd(loss_sum_out, loss_i);
    }
    for (int v = tid; v < V; v += BLOCK_SIZE) {
        float p = expf(zr[v] - row_max) * inv_s;
        float g = (v == tgt) ? (p - 1.0f) : p;
        zr[v] = g * grad_scale;
    }
}

/* ---------------- Optimizer Kernels (Grad Norm, AdamW, Muon Nesterov + NS5) ---------------- */
__global__ void sum_sq_kernel(const float* __restrict__ x, float* __restrict__ out_sum, size_t n) {
    float acc = 0.0f;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        float v = x[i];
        acc = fmaf(v, v, acc);
    }
    acc = w32_sum(acc);
    __shared__ float sm[8];
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) sm[w] = acc;
    __syncthreads();
    if (w == 0) {
        float tot = (l < (blockDim.x >> 5)) ? sm[l] : 0.0f;
        tot = w32_sum(tot);
        if (l == 0) atomicAdd(out_sum, tot);
    }
}

__global__ void adamw_step_kernel(
    float* __restrict__ w,
    __half* __restrict__ w_f16, /* optional FP16 cache refresh fused in! */
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    size_t n,
    float lr, float b1, float b2, float bc1, float bc2, float eps, float wd_factor, float grad_inv_scale
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] * grad_inv_scale;
    float mi = b1 * m[i] + (1.0f - b1) * gi;
    float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float wi = w[i] * wd_factor - lr * (mi / bc1) / (sqrtf(vi / bc2) + eps);
    w[i] = wi;
    if (w_f16) w_f16[i] = __float2half(wi);
}

__global__ void muon_nesterov_kernel(
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ u_out,
    float* __restrict__ norm_sq_out,
    size_t n, float mu, float grad_inv_scale
) {
    float acc = 0.0f;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gi = g[i] * grad_inv_scale;
        float mi = mu * m[i] + gi;
        m[i] = mi;
        float ui = gi + mu * mi;
        u_out[i] = ui;
        acc = ui * ui;
    }
    acc = w32_sum(acc);
    __shared__ float sm[8];
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) sm[w] = acc;
    __syncthreads();
    if (w == 0) {
        float tot = (l < (blockDim.x >> 5)) ? sm[l] : 0.0f;
        tot = w32_sum(tot);
        if (l == 0) atomicAdd(norm_sq_out, tot);
    }
}

__global__ void muon_orient_norm_kernel(
    const float* __restrict__ u_in,
    float* __restrict__ x_out,
    const float* __restrict__ norm_sq_ptr,
    int rows, int cols, int transpose
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n = (size_t)rows * cols;
    if (i >= n) return;
    float inv_n = 1.0f / (sqrtf(*norm_sq_ptr) + 1e-7f);
    if (!transpose) {
        x_out[i] = u_in[i] * inv_n;
    } else {
        int r = (int)(i / cols);
        int c = (int)(i % cols);
        x_out[(size_t)c * rows + r] = u_in[i] * inv_n;
    }
}

__global__ void muon_lincomb_kernel(
    const float* __restrict__ A,
    const float* __restrict__ A2,
    float* __restrict__ B,
    float c1, float c2, size_t n
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) B[i] = c1 * A[i] + c2 * A2[i];
}

__global__ void muon_apply_kernel(
    float* __restrict__ w,
    __half* __restrict__ w_f16,
    const float* __restrict__ x_orth,
    int rows, int cols, int transposed,
    float wd_factor, float step_scale
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n = (size_t)rows * cols;
    if (i >= n) return;
    float xo;
    if (!transposed) {
        xo = x_orth[i];
    } else {
        int r = (int)(i / cols);
        int c = (int)(i % cols);
        xo = x_orth[(size_t)c * rows + r];
    }
    float wi = w[i] * wd_factor - step_scale * xo;
    w[i] = wi;
    if (w_f16) w_f16[i] = __float2half(wi);
}

/* ---------------- Device Buffer & Parameter Structs ---------------- */

struct GpuParam {
    TrainParam* host = nullptr;
    float*  data  = nullptr;
    float*  grad  = nullptr;
    float*  m     = nullptr;
    float*  v     = nullptr;
    __half* data_f16 = nullptr; /* FP16 weight cache for Tensor Core GEMMs */
    size_t  numel = 0;
    int     rows  = 0;
    int     cols  = 0;
    bool    is_2d_hidden = false;
    bool    no_decay = false;
};

struct GpuLinear {
    GpuParam* weight = nullptr;
    GpuParam* bias   = nullptr;
    int out_dim = 0, in_dim = 0;
};

struct GpuConv1d {
    GpuParam* weight = nullptr;
    GpuParam* bias   = nullptr;
    int dim = 0, k = 4;
};

struct GpuBlock {
    int layer_idx = 0;
    GpuParam* norm1_w = nullptr;
    GpuParam* norm2_w = nullptr;
    GpuLinear q_proj, k_proj, a_proj, v_proj, g_proj, o_proj;
    GpuConv1d conv_q, conv_k, conv_a, conv_v;
    GpuParam* a_scale = nullptr;
    GpuLinear vres_gate;
    GpuLinear gamma_down, gamma_up;
    GpuLinear beta_proj, beta_e_proj, beta_w_proj, eta_proj;
    GpuParam* head_norm_w = nullptr;
    GpuLinear ffn_gate_up, ffn_down;
};

struct GpuLayerSaved {
    float *x_in = nullptr, *h1 = nullptr, *rstd1 = nullptr;
    float *qp = nullptr, *kp = nullptr, *ap = nullptr, *vp = nullptr, *gp = nullptr;
    float *q_pre = nullptr, *k_pre = nullptr, *a_pre = nullptr, *v_pre = nullptr;
    float *qc = nullptr, *kc = nullptr, *ac = nullptr, *vc = nullptr;
    float *vres_alpha = nullptr, *v_bhtd = nullptr;
    float *qn_bhtd = nullptr, *kn_bhtd = nullptr, *an_bhtd = nullptr;
    float *inv_q = nullptr, *inv_k = nullptr, *inv_a = nullptr;
    float *gd_pre = nullptr, *gd_silu = nullptr, *gamma_bhtd = nullptr;
    float *be_bht = nullptr, *bw_bht = nullptr, *eta_bht = nullptr;
    /* Either SRAM BF16 checkpoints (GenDelta Dh=64) OR full FP32 history (generic/KDA/Titans) */
    state_t* s_ckpt = nullptr;
    float*   s_hist = nullptr;
    float*   m_hist = nullptr;
    float *y_rec = nullptr, *yn = nullptr, *rstd_h = nullptr, *y_gated = nullptr;
    float *x_mid = nullptr, *h2 = nullptr, *rstd2 = nullptr;
    float *gu = nullptr, *ffn_mid = nullptr;
};

} // namespace

/* ============================================================================
 * GpuTrainer::Impl
 * ============================================================================ */

struct GpuTrainer::Impl {
    TrainConfig cfg;
    int gamma_rank = 64;
    int opt_step = 0;
    bool use_fp16 = true;
    bool use_sram_gendelta = false;

#if defined(DICERNN_GPU_HIP)
    rocblas_handle rocblas = nullptr;
#else
    cublasHandle_t cublas = nullptr;
#endif

    std::vector<GpuParam> params;
    GpuParam* tok_emb = nullptr;
    GpuParam* norm_f_w = nullptr;
    GpuLinear lm_head;
    std::vector<GpuBlock> blocks;

    /* Dynamic shape cache (reallocated ONLY if B or T changes) */
    int alloc_B = 0, alloc_T = 0;
    int32_t* d_x_ids = nullptr;
    int32_t* d_y_ids = nullptr;
    int*     d_doc_ids = nullptr;
    unsigned char* d_reset_mask = nullptr;

    std::vector<GpuLayerSaved> saved;
    float *d_x = nullptr, *d_v_first = nullptr, *d_h_final = nullptr, *d_rstd_f = nullptr;
    float *d_dx = nullptr, *d_d_v_first = nullptr, *d_dh_final = nullptr;

    /* Shared scratch buffers across all layers (zero per-layer duplication!) */
    float *s_tmp1 = nullptr, *s_tmp2 = nullptr, *s_tmp3 = nullptr, *s_tmp4 = nullptr;
    float *s_d_qn = nullptr, *s_d_kn = nullptr, *s_d_an = nullptr, *s_d_v = nullptr;
    float *s_d_gamma = nullptr, *s_d_be = nullptr, *s_d_bw = nullptr, *s_d_eta = nullptr;
    float *s_d_gu = nullptr, *s_d_mid = nullptr, *s_dh1 = nullptr, *s_dh2 = nullptr;
    float *s_d_gd = nullptr, *s_y_bhtd = nullptr, *s_dy_bhtd = nullptr;
    float *s_logits = nullptr; /* [chunk_N, V] chunked LM head logits! */
    int    ce_chunk_N = 1024;
    __half *s_f16_a = nullptr, *s_f16_b = nullptr, *s_h1_f16 = nullptr; /* FP16 GEMM cast scratch */
    size_t  s_f16_cap = 0;
    float  *s_muon_u = nullptr, *s_muon_x = nullptr, *s_muon_x2 = nullptr;
    float  *s_muon_a = nullptr, *s_muon_a2 = nullptr, *s_muon_b = nullptr;
    size_t  muon_max_numel = 0, muon_max_r = 0;
    float  *d_scalar = nullptr; /* single FP32 device accumulator */

    size_t base_alloc_bytes  = 0;
    size_t total_alloc_bytes = 0;
    size_t peak_alloc_bytes  = 0;
    std::vector<void*> owned_ptrs;

    template <typename T>
    T* alloc_dev(size_t count, bool track_owned = true) {
        if (count == 0) return nullptr;
        T* ptr = nullptr;
        size_t bytes = count * sizeof(T);
        GPU_CHECK(gpuMalloc(&ptr, bytes));
        total_alloc_bytes += bytes;
        base_alloc_bytes  += bytes;
        if (total_alloc_bytes > peak_alloc_bytes) peak_alloc_bytes = total_alloc_bytes;
        if (track_owned) owned_ptrs.push_back(ptr);
        return ptr;
    }

    std::vector<void*> batch_ptrs;
    template <typename T>
    T* alloc_batch(size_t count) {
        if (count == 0) return nullptr;
        T* ptr = nullptr;
        size_t bytes = count * sizeof(T);
        GPU_CHECK(gpuMalloc(&ptr, bytes));
        total_alloc_bytes += bytes;
        if (total_alloc_bytes > peak_alloc_bytes) peak_alloc_bytes = total_alloc_bytes;
        batch_ptrs.push_back(ptr);
        return ptr;
    }

    void free_batch() {
        for (void* p : batch_ptrs) if (p) (void)gpuFree(p);
        batch_ptrs.clear();
        total_alloc_bytes = base_alloc_bytes;
        alloc_B = 0; alloc_T = 0;
    }

    ~Impl() {
        free_batch();
        for (void* p : owned_ptrs) if (p) (void)gpuFree(p);
        owned_ptrs.clear();
#if defined(DICERNN_GPU_HIP)
        if (rocblas) rocblas_destroy_handle(rocblas);
#else
        if (cublas) cublasDestroy(cublas);
#endif
    }

    void ensure_f16_scratch(size_t need_a, size_t need_b) {
        size_t need = std::max(need_a, need_b);
        if (need <= s_f16_cap) return;
        s_f16_cap = need;
        s_f16_a = alloc_batch<__half>(need);
        s_f16_b = alloc_batch<__half>(need);
    }

    /* Row-major GEMM: C[M, N] = (accum?C:0) + op(A)[M, K] * op(B)[K, N]
     * If A_f16 or B_f16 is pre-cached, skips FP32->FP16 cast! */
    void gemm(
        const float* A, const __half* A_f16_pre,
        const float* B, const __half* B_f16_pre,
        float* C,
        int M, int N, int K,
        int transA, int transB, bool accum
    ) {
        float alpha = 1.0f;
        float beta  = accum ? 1.0f : 0.0f;
        int ldb = transB ? K : N;
        int lda = transA ? M : K;
        int ldc = N;

#if defined(DICERNN_GPU_HIP)
        rocblas_operation opB = transB ? rocblas_operation_transpose : rocblas_operation_none;
        rocblas_operation opA = transA ? rocblas_operation_transpose : rocblas_operation_none;

        if (use_fp16 && M >= 8 && N >= 8 && K >= 8) {
            size_t szA = (size_t)M * K;
            size_t szB = (size_t)K * N;
            const __half* hA = A_f16_pre;
            const __half* hB = B_f16_pre;
            if (!hA || !hB) ensure_f16_scratch(szA, szB);
            if (!hA) {
                cast_f32_to_f16_kernel<<<(int)((szA + 255) / 256), 256>>>(A, s_f16_a, szA);
                hA = s_f16_a;
            }
            if (!hB) {
                cast_f32_to_f16_kernel<<<(int)((szB + 255) / 256), 256>>>(B, s_f16_b, szB);
                hB = s_f16_b;
            }
            ROCBLAS_CHECK(rocblas_gemm_ex(
                rocblas, opB, opA, N, M, K,
                &alpha,
                hB, rocblas_datatype_f16_r, ldb,
                hA, rocblas_datatype_f16_r, lda,
                &beta,
                C,  rocblas_datatype_f32_r, ldc,
                C,  rocblas_datatype_f32_r, ldc,
                rocblas_datatype_f32_r,
                rocblas_gemm_algo_standard,
                0, 0
            ));
        } else {
            ROCBLAS_CHECK(rocblas_sgemm(
                rocblas, opB, opA, N, M, K,
                &alpha, B, ldb, A, lda, &beta, C, ldc
            ));
        }
#else
        cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;

        if (use_fp16 && M >= 8 && N >= 8 && K >= 8) {
            size_t szA = (size_t)M * K;
            size_t szB = (size_t)K * N;
            const __half* hA = A_f16_pre;
            const __half* hB = B_f16_pre;
            if (!hA || !hB) ensure_f16_scratch(szA, szB);
            if (!hA) {
                cast_f32_to_f16_kernel<<<(int)((szA + 255) / 256), 256>>>(A, s_f16_a, szA);
                hA = s_f16_a;
            }
            if (!hB) {
                cast_f32_to_f16_kernel<<<(int)((szB + 255) / 256), 256>>>(B, s_f16_b, szB);
                hB = s_f16_b;
            }
            CUBLAS_CHECK(cublasGemmEx(
                cublas, opB, opA, N, M, K,
                &alpha,
                hB, CUDA_R_16F, ldb,
                hA, CUDA_R_16F, lda,
                &beta,
                C,  CUDA_R_32F, ldc,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            ));
        } else {
            CUBLAS_CHECK(cublasSgemm(
                cublas, opB, opA, N, M, K,
                &alpha, B, ldb, A, lda, &beta, C, ldc
            ));
        }
#endif
    }

    void linear_fwd(const GpuLinear& lin, const float* X, float* Y, int N, const __half* X_f16 = nullptr) {
        gemm(X, X_f16, lin.weight->data, lin.weight->data_f16, Y, N, lin.out_dim, lin.in_dim, 0, 1, false);
        if (lin.bias) {
            size_t tot = (size_t)N * lin.out_dim;
            add_bias_rows_kernel<<<(int)((tot + 255) / 256), 256>>>(Y, lin.bias->data, N, lin.out_dim);
        }
    }

    void linear_bwd(const GpuLinear& lin, const float* X, const float* dY, float* dX, int N, bool accum_dx, const __half* X_f16 = nullptr) {
        int O = lin.out_dim, I = lin.in_dim;
        /* dW[O, I] += dY[N, O]^T * X[N, I] */
        gemm(dY, nullptr, X, X_f16, lin.weight->grad, O, I, N, 1, 0, true);
        if (lin.bias) {
            reduce_bias_grad_kernel<<<O, 256>>>(dY, lin.bias->grad, N, O);
        }
        if (dX) {
            gemm(dY, nullptr, lin.weight->data, lin.weight->data_f16, dX, N, I, O, 0, 0, accum_dx);
        }
    }

    void ensure_batch_buffers(int B, int T) {
        if (B == alloc_B && T == alloc_T) return;
        free_batch();
        alloc_B = B; alloc_T = T;

        const int N  = B * T;
        const int V  = cfg.vocab_size;
        const int D  = cfg.d_model;
        const int H  = cfg.n_heads;
        const int Dh = D / H;
        const int F  = cfg.d_ff;
        const int L  = cfg.n_layers;
        const int GR = gamma_rank;

        use_sram_gendelta = (cfg.cell_kind == DICERNN_CELL_GENDELTA_VFIRST && Dh == 64 && use_fp16);
        int num_chunks = (T + CKPT_STRIDE - 1) / CKPT_STRIDE;

        d_x_ids      = alloc_batch<int32_t>((size_t)N);
        d_y_ids      = alloc_batch<int32_t>((size_t)N);
        d_doc_ids    = alloc_batch<int>((size_t)N);
        d_reset_mask = alloc_batch<unsigned char>((size_t)N);

        d_x        = alloc_batch<float>((size_t)N * D);
        d_v_first  = alloc_batch<float>((size_t)N * D);
        d_h_final  = alloc_batch<float>((size_t)N * D);
        d_rstd_f   = alloc_batch<float>((size_t)N);
        d_dx       = alloc_batch<float>((size_t)N * D);
        d_d_v_first = alloc_batch<float>((size_t)N * D);
        d_dh_final = alloc_batch<float>((size_t)N * D);

        /* Shared backward scratch */
        s_tmp1   = alloc_batch<float>((size_t)N * D);
        s_tmp2   = alloc_batch<float>((size_t)N * D);
        s_tmp3   = alloc_batch<float>((size_t)N * D);
        s_tmp4   = alloc_batch<float>((size_t)N * D);
        s_d_qn   = alloc_batch<float>((size_t)N * D);
        s_d_kn   = alloc_batch<float>((size_t)N * D);
        if (cfg.cell_kind == DICERNN_CELL_GENDELTA_VFIRST) {
            s_d_an = alloc_batch<float>((size_t)N * D);
            s_d_bw = alloc_batch<float>((size_t)N * H);
        }
        s_d_v     = alloc_batch<float>((size_t)N * D);
        s_d_gamma = alloc_batch<float>((size_t)N * D);
        s_d_be    = alloc_batch<float>((size_t)N * H);
        if (cfg.cell_kind == DICERNN_CELL_TITANS_MOMENTUM) {
            s_d_eta = alloc_batch<float>((size_t)N * H);
        }
        s_d_gu   = alloc_batch<float>((size_t)N * 2 * F);
        s_d_mid  = alloc_batch<float>((size_t)N * F);
        s_dh1    = alloc_batch<float>((size_t)N * D);
        s_dh2    = alloc_batch<float>((size_t)N * D);
        s_d_gd   = alloc_batch<float>((size_t)N * GR);
        s_y_bhtd = alloc_batch<float>((size_t)N * D);
        s_dy_bhtd = alloc_batch<float>((size_t)N * D);

        ce_chunk_N = std::min(N, (V > 32768) ? 512 : 1024);
        s_logits = alloc_batch<float>((size_t)ce_chunk_N * V);

        size_t f16_need = std::max<size_t>(std::max<size_t>((size_t)N * 2 * F, (size_t)ce_chunk_N * V), muon_max_numel);
        s_f16_cap = f16_need;
        s_f16_a  = alloc_batch<__half>(f16_need);
        s_f16_b  = alloc_batch<__half>(f16_need);
        s_h1_f16 = alloc_batch<__half>((size_t)N * D);

        saved.assign((size_t)L, GpuLayerSaved{});
        for (int l = 0; l < L; ++l) {
            auto& s = saved[(size_t)l];
            s.x_in   = alloc_batch<float>((size_t)N * D);
            s.h1     = alloc_batch<float>((size_t)N * D);
            s.rstd1  = alloc_batch<float>((size_t)N);
            s.qp     = alloc_batch<float>((size_t)N * D);
            s.kp     = alloc_batch<float>((size_t)N * D);
            s.vp     = alloc_batch<float>((size_t)N * D);
            s.gp     = alloc_batch<float>((size_t)N * D);
            s.q_pre  = alloc_batch<float>((size_t)N * D);
            s.k_pre  = alloc_batch<float>((size_t)N * D);
            s.v_pre  = alloc_batch<float>((size_t)N * D);
            s.qc     = alloc_batch<float>((size_t)N * D);
            s.kc     = alloc_batch<float>((size_t)N * D);
            s.vc     = alloc_batch<float>((size_t)N * D);
            if (l > 0 && cfg.cell_kind != DICERNN_CELL_KDA) {
                s.vres_alpha = alloc_batch<float>((size_t)N * D);
            }
            s.v_bhtd  = alloc_batch<float>((size_t)N * D);
            s.qn_bhtd = alloc_batch<float>((size_t)N * D);
            s.kn_bhtd = alloc_batch<float>((size_t)N * D);
            s.inv_q   = alloc_batch<float>((size_t)N * H);
            s.inv_k   = alloc_batch<float>((size_t)N * H);
            s.gd_pre  = alloc_batch<float>((size_t)N * GR);
            s.gd_silu = alloc_batch<float>((size_t)N * GR);
            s.gamma_bhtd = alloc_batch<float>((size_t)N * D);
            s.be_bht  = alloc_batch<float>((size_t)N * H);

            if (cfg.cell_kind == DICERNN_CELL_GENDELTA_VFIRST) {
                s.ap      = alloc_batch<float>((size_t)N * D);
                s.a_pre   = alloc_batch<float>((size_t)N * D);
                s.ac      = alloc_batch<float>((size_t)N * D);
                s.an_bhtd = alloc_batch<float>((size_t)N * D);
                s.inv_a   = alloc_batch<float>((size_t)N * H);
                s.bw_bht  = alloc_batch<float>((size_t)N * H);
            }
            if (cfg.cell_kind == DICERNN_CELL_TITANS_MOMENTUM) {
                s.eta_bht = alloc_batch<float>((size_t)N * H);
            }
            if (use_sram_gendelta) {
                s.s_ckpt = alloc_batch<state_t>((size_t)B * H * num_chunks * 64 * 64);
            } else {
                s.s_hist = alloc_batch<float>((size_t)B * H * T * Dh * Dh);
                if (cfg.cell_kind == DICERNN_CELL_TITANS_MOMENTUM) {
                    s.m_hist = alloc_batch<float>((size_t)B * H * T * Dh * Dh);
                }
            }
            s.y_rec   = alloc_batch<float>((size_t)N * D);
            s.yn      = alloc_batch<float>((size_t)N * D);
            s.rstd_h  = alloc_batch<float>((size_t)N * H);
            s.y_gated = alloc_batch<float>((size_t)N * D);
            s.x_mid   = alloc_batch<float>((size_t)N * D);
            s.h2      = alloc_batch<float>((size_t)N * D);
            s.rstd2   = alloc_batch<float>((size_t)N);
            s.gu      = alloc_batch<float>((size_t)N * 2 * F);
            s.ffn_mid = alloc_batch<float>((size_t)N * F);
        }
    }
};

/* ============================================================================
 * GpuTrainer Public Methods
 * ============================================================================ */

bool gpu_training_available() {
    int count = 0;
    auto err = gpuGetDeviceCount(&count);
    return (err == gpuSuccess && count > 0);
}

std::string gpu_device_summary() {
    int count = 0;
    if (gpuGetDeviceCount(&count) != gpuSuccess || count <= 0) return "None";
    gpuDeviceProp prop{};
    if (gpuGetDeviceProperties(&prop, 0) != gpuSuccess) return "None";
    char buf[256];
#if defined(DICERNN_GPU_HIP)
    snprintf(buf, sizeof(buf), "%s (%s, %.1f GB VRAM, ROCm HIP)",
             prop.name, prop.gcnArchName,
             (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
#else
    snprintf(buf, sizeof(buf), "%s (SM %d.%d, %.1f GB VRAM, CUDA)",
             prop.name, prop.major, prop.minor,
             (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
#endif
    return std::string(buf);
}

GpuTrainer::GpuTrainer(TrainablePureRNN& model) : impl_(std::make_unique<Impl>()) {
    auto& I = *impl_;
    I.cfg = model.config();
    I.gamma_rank = model.gamma_rank();
    I.use_fp16 = I.cfg.gpu_fp16_tc;

#if defined(DICERNN_GPU_HIP)
    ROCBLAS_CHECK(rocblas_create_handle(&I.rocblas));
#else
    CUBLAS_CHECK(cublasCreate(&I.cublas));
    if (I.use_fp16) {
        CUBLAS_CHECK(cublasSetMathMode(I.cublas, CUBLAS_TENSOR_OP_MATH));
    }
#endif

    const auto& hp_list = model.params();
    I.params.resize(hp_list.size());
    std::unordered_map<const TrainParam*, GpuParam*> map_p;

    for (size_t idx = 0; idx < hp_list.size(); ++idx) {
        TrainParam* hp = hp_list[idx].get();
        GpuParam& gp = I.params[idx];
        gp.host = hp;
        gp.numel = hp->numel;
        gp.rows = hp->shape[0];
        gp.cols = (hp->ndim >= 2) ? hp->shape[1] : 1;
        gp.is_2d_hidden = hp->is_2d_hidden;
        gp.no_decay = hp->no_decay;

        gp.data = I.alloc_dev<float>(gp.numel);
        gp.grad = I.alloc_dev<float>(gp.numel);
        gp.m    = I.alloc_dev<float>(gp.numel);
        if (!(I.cfg.optimizer == "muon" && gp.is_2d_hidden)) {
            gp.v = I.alloc_dev<float>(gp.numel);
            GPU_CHECK(gpuMemset(gp.v, 0, gp.numel * sizeof(float)));
        }
        GPU_CHECK(gpuMemcpy(gp.data, hp->data.data(), gp.numel * sizeof(float), gpuMemcpyHostToDevice));
        GPU_CHECK(gpuMemset(gp.grad, 0, gp.numel * sizeof(float)));
        GPU_CHECK(gpuMemset(gp.m, 0, gp.numel * sizeof(float)));

        if (I.use_fp16 && hp->ndim == 2 && gp.rows >= 8 && gp.cols >= 8) {
            gp.data_f16 = I.alloc_dev<__half>(gp.numel);
            cast_f32_to_f16_kernel<<<(int)((gp.numel + 255) / 256), 256>>>(gp.data, gp.data_f16, gp.numel);
        }
        if (I.cfg.optimizer == "muon" && gp.is_2d_hidden) {
            I.muon_max_numel = std::max(I.muon_max_numel, gp.numel);
            I.muon_max_r     = std::max(I.muon_max_r, (size_t)std::min(gp.rows, gp.cols));
        }
        map_p[hp] = &gp;
    }

    auto bind_lin = [&](const TrainLinear& hl) -> GpuLinear {
        GpuLinear gl{};
        gl.weight  = hl.weight ? map_p[hl.weight] : nullptr;
        gl.bias    = hl.bias   ? map_p[hl.bias]   : nullptr;
        gl.out_dim = hl.out_dim;
        gl.in_dim  = hl.in_dim;
        return gl;
    };
    auto bind_conv = [&](const TrainConv1d& hc) -> GpuConv1d {
        GpuConv1d gc{};
        gc.weight = hc.weight ? map_p[hc.weight] : nullptr;
        gc.bias   = hc.bias   ? map_p[hc.bias]   : nullptr;
        gc.dim    = hc.dim;
        gc.k      = hc.k;
        return gc;
    };

    I.tok_emb  = map_p[model.tok_emb()];
    I.norm_f_w = map_p[model.norm_f_w()];
    I.lm_head  = bind_lin(model.lm_head());

    I.blocks.resize((size_t)I.cfg.n_layers);
    for (int l = 0; l < I.cfg.n_layers; ++l) {
        const TrainBlock& hb = model.blocks()[(size_t)l];
        GpuBlock& gb = I.blocks[(size_t)l];
        gb.layer_idx   = l;
        gb.norm1_w     = map_p[hb.norm1_w];
        gb.norm2_w     = map_p[hb.norm2_w];
        gb.q_proj      = bind_lin(hb.q_proj);
        gb.k_proj      = bind_lin(hb.k_proj);
        gb.a_proj      = bind_lin(hb.a_proj);
        gb.v_proj      = bind_lin(hb.v_proj);
        gb.g_proj      = bind_lin(hb.g_proj);
        gb.o_proj      = bind_lin(hb.o_proj);
        gb.conv_q      = bind_conv(hb.conv_q);
        gb.conv_k      = bind_conv(hb.conv_k);
        gb.conv_a      = bind_conv(hb.conv_a);
        gb.conv_v      = bind_conv(hb.conv_v);
        gb.a_scale     = hb.a_scale ? map_p[hb.a_scale] : nullptr;
        gb.vres_gate   = bind_lin(hb.vres_gate);
        gb.gamma_down  = bind_lin(hb.gamma_down);
        gb.gamma_up    = bind_lin(hb.gamma_up);
        gb.beta_proj   = bind_lin(hb.beta_proj);
        gb.beta_e_proj = bind_lin(hb.beta_e_proj);
        gb.beta_w_proj = bind_lin(hb.beta_w_proj);
        gb.eta_proj    = bind_lin(hb.eta_proj);
        gb.head_norm_w = map_p[hb.head_norm_w];
        gb.ffn_gate_up = bind_lin(hb.ffn_gate_up);
        gb.ffn_down    = bind_lin(hb.ffn_down);
    }

    if (I.muon_max_numel > 0) {
        I.s_muon_u  = I.alloc_dev<float>(I.muon_max_numel);
        I.s_muon_x  = I.alloc_dev<float>(I.muon_max_numel);
        I.s_muon_x2 = I.alloc_dev<float>(I.muon_max_numel);
        I.s_muon_a  = I.alloc_dev<float>(I.muon_max_r * I.muon_max_r);
        I.s_muon_a2 = I.alloc_dev<float>(I.muon_max_r * I.muon_max_r);
        I.s_muon_b  = I.alloc_dev<float>(I.muon_max_r * I.muon_max_r);
    }
    I.d_scalar = I.alloc_dev<float>(1);
    GPU_CHECK(gpuDeviceSynchronize());
}

GpuTrainer::~GpuTrainer() = default;

void GpuTrainer::zero_grad() {
    auto& I = *impl_;
    for (auto& gp : I.params) {
        GPU_CHECK(gpuMemsetAsync(gp.grad, 0, gp.numel * sizeof(float)));
    }
}

float GpuTrainer::forward_backward(
    const int32_t* x_ids,
    const int32_t* y_ids,
    int B, int T,
    float loss_scale
) {
    auto& I = *impl_;
    I.ensure_batch_buffers(B, T);

    const int N  = B * T;
    const int V  = I.cfg.vocab_size;
    const int D  = I.cfg.d_model;
    const int H  = I.cfg.n_heads;
    const int Dh = D / H;
    const int F  = I.cfg.d_ff;
    const int L  = I.cfg.n_layers;
    const int GR = I.gamma_rank;
    const int has_docs = I.cfg.isolate_docs ? 1 : 0;

    std::vector<int> h_docs((size_t)N, 0);
    std::vector<unsigned char> h_rst((size_t)N, 0);
    if (I.cfg.isolate_docs) {
        for (int b = 0; b < B; ++b) {
            int doc = 0;
            for (int t = 0; t < T; ++t) {
                if (t > 0 && x_ids[(size_t)b * T + t - 1] == I.cfg.eos_id) {
                    doc += 1;
                    h_rst[(size_t)b * T + t] = 1;
                }
                h_docs[(size_t)b * T + t] = doc;
            }
        }
    }

    GPU_CHECK(gpuMemcpyAsync(I.d_x_ids, x_ids, (size_t)N * sizeof(int32_t), gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpyAsync(I.d_y_ids, y_ids, (size_t)N * sizeof(int32_t), gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpyAsync(I.d_doc_ids, h_docs.data(), (size_t)N * sizeof(int), gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpyAsync(I.d_reset_mask, h_rst.data(), (size_t)N, gpuMemcpyHostToDevice));

    const size_t ND = (size_t)N * D;
    const int grid_ND = (int)((ND + 255) / 256);
    const int grid_NH = (int)(((size_t)N * H + 255) / 256);
    const int grid_NF = (int)(((size_t)N * F + 255) / 256);
    const int l2_blk  = (Dh <= 32) ? 32 : ((Dh <= 64) ? 64 : 128);
    const int num_chunks = (T + CKPT_STRIDE - 1) / CKPT_STRIDE;

    /* Embedding lookup */
    emb_fwd_kernel<<<grid_ND, 256>>>(I.d_x_ids, I.tok_emb->data, I.d_x, N, D, V);

    /* ==================== FORWARD PASS ==================== */
    for (int l = 0; l < L; ++l) {
        const GpuBlock& blk = I.blocks[(size_t)l];
        GpuLayerSaved& s    = I.saved[(size_t)l];

        GPU_CHECK(gpuMemcpyAsync(s.x_in, I.d_x, ND * sizeof(float), gpuMemcpyDeviceToDevice));
        rmsnorm_fwd_kernel<<<N, BLOCK_SIZE>>>(s.x_in, blk.norm1_w->data, s.h1, s.rstd1, N, D, I.cfg.rms_norm_eps);
        const __half* h1_f16 = nullptr;
        if (I.use_fp16) {
            cast_f32_to_f16_kernel<<<grid_ND, 256>>>(s.h1, I.s_h1_f16, ND);
            h1_f16 = I.s_h1_f16;
        }

        I.linear_fwd(blk.q_proj, s.h1, s.qp, N, h1_f16);
        I.linear_fwd(blk.k_proj, s.h1, s.kp, N, h1_f16);
        I.linear_fwd(blk.v_proj, s.h1, s.vp, N, h1_f16);
        I.linear_fwd(blk.g_proj, s.h1, s.gp, N, h1_f16);

        conv4_silu_fwd_kernel<<<grid_ND, 256>>>(s.qp, blk.conv_q.weight->data, blk.conv_q.bias->data, I.d_doc_ids, s.qc, s.q_pre, B, T, D, has_docs);
        conv4_silu_fwd_kernel<<<grid_ND, 256>>>(s.kp, blk.conv_k.weight->data, blk.conv_k.bias->data, I.d_doc_ids, s.kc, s.k_pre, B, T, D, has_docs);
        conv4_silu_fwd_kernel<<<grid_ND, 256>>>(s.vp, blk.conv_v.weight->data, blk.conv_v.bias->data, I.d_doc_ids, s.vc, s.v_pre, B, T, D, has_docs);

        if (I.cfg.cell_kind != DICERNN_CELL_KDA && l == 0) {
            GPU_CHECK(gpuMemcpyAsync(I.d_v_first, s.vc, ND * sizeof(float), gpuMemcpyDeviceToDevice));
        }
        int has_vres = (l > 0 && I.cfg.cell_kind != DICERNN_CELL_KDA) ? 1 : 0;
        if (has_vres) {
            I.linear_fwd(blk.vres_gate, s.h1, s.vres_alpha, N, h1_f16);
        }
        vres_to_bhtd_fwd_kernel<<<grid_ND, 256>>>(s.vc, I.d_v_first, s.vres_alpha, s.v_bhtd, B, T, H, Dh, has_vres);

        /* gamma = sigmoid(gamma_up(silu(gamma_down(h1)))) -> [B, H, T, Dh] */
        I.linear_fwd(blk.gamma_down, s.h1, s.gd_pre, N, h1_f16);
        silu_fwd_kernel<<<(int)(((size_t)N * GR + 255) / 256), 256>>>(s.gd_pre, s.gd_silu, (size_t)N * GR);
        I.linear_fwd(blk.gamma_up, s.gd_silu, I.s_tmp1, N);
        gamma_sig_to_bhtd_fwd_kernel<<<grid_ND, 256>>>(I.s_tmp1, s.gamma_bhtd, B, T, H, Dh);

        /* L2Norm + transpose Q, K -> [B, H, T, Dh] */
        l2norm_to_bhtd_fwd_kernel<<<N * H, l2_blk>>>(s.qc, s.qn_bhtd, s.inv_q, B, T, H, Dh);
        l2norm_to_bhtd_fwd_kernel<<<N * H, l2_blk>>>(s.kc, s.kn_bhtd, s.inv_k, B, T, H, Dh);

        if (I.cfg.cell_kind == DICERNN_CELL_GENDELTA_VFIRST) {
            I.linear_fwd(blk.a_proj, s.h1, s.ap, N, h1_f16);
            conv4_silu_fwd_kernel<<<grid_ND, 256>>>(s.ap, blk.conv_a.weight->data, blk.conv_a.bias->data, I.d_doc_ids, s.ac, s.a_pre, B, T, D, has_docs);
            a_combine_l2norm_to_bhtd_fwd_kernel<<<N * H, l2_blk>>>(s.kc, s.ac, blk.a_scale->data, s.an_bhtd, s.inv_a, B, T, H, Dh);

            I.linear_fwd(blk.beta_e_proj, s.h1, I.s_tmp1, N, h1_f16);
            I.linear_fwd(blk.beta_w_proj, s.h1, I.s_tmp2, N, h1_f16);
            gate_scale_sig_to_bht_fwd_kernel<<<grid_NH, 256>>>(I.s_tmp1, s.be_bht, 2.0f, B, T, H);
            gate_scale_sig_to_bht_fwd_kernel<<<grid_NH, 256>>>(I.s_tmp2, s.bw_bht, 2.0f, B, T, H);

            if (I.use_sram_gendelta) {
                dim3 blk_gd(64, TY);
                gendelta_fwd_sram_kernel<<<B * H, blk_gd>>>(
                    s.qn_bhtd, s.kn_bhtd, s.an_bhtd, s.v_bhtd,
                    s.gamma_bhtd, s.be_bht, s.bw_bht, I.d_reset_mask,
                    I.s_y_bhtd, s.s_ckpt, H, T, num_chunks
                );
            } else {
                gendelta_generic_fwd_kernel<<<B * H, Dh, (size_t)(4 * Dh) * sizeof(float)>>>(
                    s.qn_bhtd, s.kn_bhtd, s.an_bhtd, s.v_bhtd,
                    s.gamma_bhtd, s.be_bht, s.bw_bht, I.d_reset_mask,
                    I.s_y_bhtd, s.s_hist, H, T, Dh
                );
            }
        } else if (I.cfg.cell_kind == DICERNN_CELL_KDA) {
            I.linear_fwd(blk.beta_proj, s.h1, I.s_tmp1, N);
            gate_scale_sig_to_bht_fwd_kernel<<<grid_NH, 256>>>(I.s_tmp1, s.be_bht, 2.0f, B, T, H);
            kda_titans_fwd_kernel<<<B * H, Dh, (size_t)(3 * Dh) * sizeof(float)>>>(
                s.qn_bhtd, s.kn_bhtd, s.v_bhtd, s.gamma_bhtd, s.be_bht, nullptr,
                I.d_reset_mask, I.s_y_bhtd, s.s_hist, nullptr, H, T, Dh, 0
            );
        } else {
            I.linear_fwd(blk.beta_proj, s.h1, I.s_tmp1, N);
            I.linear_fwd(blk.eta_proj,  s.h1, I.s_tmp2, N);
            gate_scale_sig_to_bht_fwd_kernel<<<grid_NH, 256>>>(I.s_tmp1, s.be_bht,  2.0f,  B, T, H);
            gate_scale_sig_to_bht_fwd_kernel<<<grid_NH, 256>>>(I.s_tmp2, s.eta_bht, 0.85f, B, T, H);
            kda_titans_fwd_kernel<<<B * H, Dh, (size_t)(3 * Dh) * sizeof(float)>>>(
                s.qn_bhtd, s.kn_bhtd, s.v_bhtd, s.gamma_bhtd, s.be_bht, s.eta_bht,
                I.d_reset_mask, I.s_y_bhtd, s.s_hist, s.m_hist, H, T, Dh, 1
            );
        }

        /* Transpose y [B,H,T,Dh] -> [B,T,D], head RMSNorm, gate * silu(gp), o_proj + residual */
        transpose_bhtd_to_btd_kernel<<<grid_ND, 256>>>(I.s_y_bhtd, s.y_rec, B, T, H, Dh);
        rmsnorm_fwd_kernel<<<N * H, BLOCK_SIZE>>>(s.y_rec, blk.head_norm_w->data, s.yn, s.rstd_h, N * H, Dh, 1e-6f);
        gate_silu_mul_fwd_kernel<<<grid_ND, 256>>>(s.yn, s.gp, s.y_gated, ND);
        I.linear_fwd(blk.o_proj, s.y_gated, I.s_tmp1, N);
        add_inplace_kernel<<<grid_ND, 256>>>(I.d_x, I.s_tmp1, ND);

        /* Pre-Norm SwiGLU FFN + residual */
        GPU_CHECK(gpuMemcpyAsync(s.x_mid, I.d_x, ND * sizeof(float), gpuMemcpyDeviceToDevice));
        rmsnorm_fwd_kernel<<<N, BLOCK_SIZE>>>(s.x_mid, blk.norm2_w->data, s.h2, s.rstd2, N, D, I.cfg.rms_norm_eps);
        I.linear_fwd(blk.ffn_gate_up, s.h2, s.gu, N);
        swiglu_fwd_kernel<<<grid_NF, 256>>>(s.gu, s.ffn_mid, N, F);
        I.linear_fwd(blk.ffn_down, s.ffn_mid, I.s_tmp1, N);
        add_inplace_kernel<<<grid_ND, 256>>>(I.d_x, I.s_tmp1, ND);
    }

    /* Final RMSNorm */
    rmsnorm_fwd_kernel<<<N, BLOCK_SIZE>>>(I.d_x, I.norm_f_w->data, I.d_h_final, I.d_rstd_f, N, D, I.cfg.rms_norm_eps);

    /* Chunked LM Head + Fused Cross-Entropy Forward & Backward (low VRAM even for V=151,936!) */
    GPU_CHECK(gpuMemsetAsync(I.d_scalar, 0, sizeof(float)));
    const float gs = (loss_scale / (float)N) * (I.use_fp16 ? GPU_FP16_GRAD_SCALE : 1.0f);
    for (int off = 0; off < N; off += I.ce_chunk_N) {
        int M = std::min(I.ce_chunk_N, N - off);
        const float* h_chunk = I.d_h_final + (size_t)off * D;
        float* dh_chunk      = I.d_dh_final + (size_t)off * D;
        I.linear_fwd(I.lm_head, h_chunk, I.s_logits, M);
        fused_ce_fwd_bwd_kernel<<<M, BLOCK_SIZE>>>(I.s_logits, I.d_y_ids + off, I.d_scalar, M, V, gs);
        I.linear_bwd(I.lm_head, h_chunk, I.s_logits, dh_chunk, M, false);
    }

    /* Final RMSNorm Backward */
    rmsnorm_bwd_dx_kernel<<<N, BLOCK_SIZE>>>(I.d_x, I.norm_f_w->data, I.d_dh_final, I.d_rstd_f, I.d_dx, N, D);
    rmsnorm_bwd_dw_kernel<<<D, 256>>>(I.d_x, I.d_dh_final, I.d_rstd_f, I.norm_f_w->grad, N, D);

    GPU_CHECK(gpuMemsetAsync(I.d_d_v_first, 0, ND * sizeof(float)));

    /* ==================== BACKWARD PASS (BPTT) ==================== */
    for (int l = L - 1; l >= 0; --l) {
        const GpuBlock& blk    = I.blocks[(size_t)l];
        const GpuLayerSaved& s = I.saved[(size_t)l];

        /* 1. SwiGLU FFN Backward */
        I.linear_bwd(blk.ffn_down, s.ffn_mid, I.d_dx, I.s_d_mid, N, false);
        swiglu_bwd_kernel<<<grid_NF, 256>>>(s.gu, I.s_d_mid, I.s_d_gu, N, F);
        I.linear_bwd(blk.ffn_gate_up, s.h2, I.s_d_gu, I.s_dh2, N, false);

        rmsnorm_bwd_dx_accum_kernel<<<N, BLOCK_SIZE>>>(s.x_mid, blk.norm2_w->data, I.s_dh2, s.rstd2, I.d_dx, N, D);
        rmsnorm_bwd_dw_kernel<<<D, 256>>>(s.x_mid, I.s_dh2, s.rstd2, blk.norm2_w->grad, N, D);

        /* 2. o_proj + gating + head_norm Backward */
        I.linear_bwd(blk.o_proj, s.y_gated, I.d_dx, I.s_tmp1, N, false); /* s_tmp1 = d_ygated */
        gate_silu_mul_bwd_kernel<<<grid_ND, 256>>>(s.yn, s.gp, I.s_tmp1, I.s_tmp2, I.s_tmp3, ND); /* s_tmp2=d_yn, s_tmp3=d_gp */

        rmsnorm_bwd_dx_kernel<<<N * H, BLOCK_SIZE>>>(s.y_rec, blk.head_norm_w->data, I.s_tmp2, s.rstd_h, I.s_tmp1, N * H, Dh);
        rmsnorm_bwd_dw_kernel<<<Dh, 256>>>(s.y_rec, I.s_tmp2, s.rstd_h, blk.head_norm_w->grad, N * H, Dh);
        transpose_btd_to_bhtd_kernel<<<grid_ND, 256>>>(I.s_tmp1, I.s_dy_bhtd, B, T, H, Dh);

        /* 3. Recurrent Cell BPTT Backward */
        if (I.cfg.cell_kind == DICERNN_CELL_GENDELTA_VFIRST) {
            if (I.use_sram_gendelta) {
                dim3 blk_gd(64, TY);
                size_t smem_bwd = (size_t)(CKPT_STRIDE - 2) * 64 * 64 * sizeof(state_t);
                gendelta_bwd_sram_kernel<<<B * H, blk_gd, smem_bwd>>>(
                    s.qn_bhtd, s.kn_bhtd, s.an_bhtd, s.v_bhtd,
                    s.gamma_bhtd, s.be_bht, s.bw_bht, I.d_reset_mask,
                    I.s_dy_bhtd, s.s_ckpt,
                    I.s_d_qn, I.s_d_kn, I.s_d_an, I.s_d_v, I.s_d_gamma, I.s_d_be, I.s_d_bw,
                    H, T, num_chunks
                );
            } else {
                gendelta_generic_bwd_kernel<<<B * H, Dh, (size_t)(5 * Dh) * sizeof(float)>>>(
                    s.qn_bhtd, s.kn_bhtd, s.an_bhtd, s.v_bhtd,
                    s.gamma_bhtd, s.be_bht, s.bw_bht, I.d_reset_mask,
                    I.s_dy_bhtd, s.s_hist,
                    I.s_d_qn, I.s_d_kn, I.s_d_an, I.s_d_v, I.s_d_gamma, I.s_d_be, I.s_d_bw,
                    H, T, Dh
                );
            }
        } else if (I.cfg.cell_kind == DICERNN_CELL_KDA) {
            kda_titans_bwd_kernel<<<B * H, Dh, (size_t)(4 * Dh) * sizeof(float)>>>(
                s.qn_bhtd, s.kn_bhtd, s.v_bhtd, s.gamma_bhtd, s.be_bht, nullptr,
                I.d_reset_mask, I.s_dy_bhtd, s.s_hist, nullptr,
                I.s_d_qn, I.s_d_kn, I.s_d_v, I.s_d_gamma, I.s_d_be, nullptr, H, T, Dh, 0
            );
        } else {
            kda_titans_bwd_kernel<<<B * H, Dh, (size_t)(4 * Dh) * sizeof(float)>>>(
                s.qn_bhtd, s.kn_bhtd, s.v_bhtd, s.gamma_bhtd, s.be_bht, s.eta_bht,
                I.d_reset_mask, I.s_dy_bhtd, s.s_hist, s.m_hist,
                I.s_d_qn, I.s_d_kn, I.s_d_v, I.s_d_gamma, I.s_d_be, I.s_d_eta, H, T, Dh, 1
            );
        }

        /* 4. Gate, gamma, beta, L2Norm, a_scale, v_first, Conv4+SiLU, Q/K/A/V/G backward */
        const __half* h1_f16 = nullptr;
        if (I.use_fp16) {
            cast_f32_to_f16_kernel<<<grid_ND, 256>>>(s.h1, I.s_h1_f16, ND);
            h1_f16 = I.s_h1_f16;
        }
        /* s_tmp3 still holds d_gp! */
        I.linear_bwd(blk.g_proj, s.h1, I.s_tmp3, I.s_dh1, N, false, h1_f16); /* initialize s_dh1! */

        /* gamma backward */
        gamma_sig_from_bhtd_bwd_kernel<<<grid_ND, 256>>>(I.s_d_gamma, s.gamma_bhtd, I.s_tmp1, B, T, H, Dh);
        I.linear_bwd(blk.gamma_up, s.gd_silu, I.s_tmp1, I.s_d_gd, N, false);
        silu_bwd_inplace_kernel<<<(int)(((size_t)N * GR + 255) / 256), 256>>>(s.gd_pre, I.s_d_gd, (size_t)N * GR);
        I.linear_bwd(blk.gamma_down, s.h1, I.s_d_gd, I.s_dh1, N, true, h1_f16);

        /* beta / eta backward */
        if (I.cfg.cell_kind == DICERNN_CELL_GENDELTA_VFIRST) {
            gate_scale_sig_from_bht_bwd_kernel<<<grid_NH, 256>>>(I.s_d_be, s.be_bht, I.s_tmp1, 2.0f, B, T, H);
            gate_scale_sig_from_bht_bwd_kernel<<<grid_NH, 256>>>(I.s_d_bw, s.bw_bht, I.s_tmp2, 2.0f, B, T, H);
            I.linear_bwd(blk.beta_e_proj, s.h1, I.s_tmp1, I.s_dh1, N, true, h1_f16);
            I.linear_bwd(blk.beta_w_proj, s.h1, I.s_tmp2, I.s_dh1, N, true, h1_f16);
        } else if (I.cfg.cell_kind == DICERNN_CELL_KDA) {
            gate_scale_sig_from_bht_bwd_kernel<<<grid_NH, 256>>>(I.s_d_be, s.be_bht, I.s_tmp1, 2.0f, B, T, H);
            I.linear_bwd(blk.beta_proj, s.h1, I.s_tmp1, I.s_dh1, N, true, h1_f16);
        } else {
            gate_scale_sig_from_bht_bwd_kernel<<<grid_NH, 256>>>(I.s_d_be,  s.be_bht,  I.s_tmp1, 2.0f,  B, T, H);
            gate_scale_sig_from_bht_bwd_kernel<<<grid_NH, 256>>>(I.s_d_eta, s.eta_bht, I.s_tmp2, 0.85f, B, T, H);
            I.linear_bwd(blk.beta_proj, s.h1, I.s_tmp1, I.s_dh1, N, true, h1_f16);
            I.linear_bwd(blk.eta_proj,  s.h1, I.s_tmp2, I.s_dh1, N, true, h1_f16);
        }

        /* L2Norm backward: s_tmp1 = d_qc, s_tmp2 = d_kc */
        l2norm_from_bhtd_bwd_kernel<<<N * H, l2_blk>>>(s.qn_bhtd, I.s_d_qn, s.inv_q, I.s_tmp1, B, T, H, Dh, 0);
        l2norm_from_bhtd_bwd_kernel<<<N * H, l2_blk>>>(s.kn_bhtd, I.s_d_kn, s.inv_k, I.s_tmp2, B, T, H, Dh, 0);

        if (I.cfg.cell_kind == DICERNN_CELL_GENDELTA_VFIRST) {
            /* s_tmp3 = d_araw -> split into s_tmp2 (d_kc +=), s_tmp4 (d_ac), d_a_scale */
            l2norm_from_bhtd_bwd_kernel<<<N * H, l2_blk>>>(s.an_bhtd, I.s_d_an, s.inv_a, I.s_tmp3, B, T, H, Dh, 0);
            a_scale_bwd_kernel<<<D, 256>>>(I.s_tmp3, s.ac, blk.a_scale->data, I.s_tmp2, I.s_tmp4, blk.a_scale->grad, N, D);
            /* conv_a + a_proj backward (reuse s_tmp3 for dz, s_tmp4 for d_ap) */
            conv4_silu_bwd_silu_kernel<<<grid_ND, 256>>>(s.a_pre, I.s_tmp4, I.s_tmp3, (long long)ND);
            conv4_bwd_dw_db_kernel<<<D, 256>>>(s.ap, I.s_tmp3, I.d_doc_ids, blk.conv_a.weight->grad, blk.conv_a.bias->grad, B, T, D, has_docs);
            conv4_bwd_gather_dx_kernel<<<grid_ND, 256>>>(I.s_tmp3, blk.conv_a.weight->data, I.d_doc_ids, I.s_tmp4, B, T, D, has_docs);
            I.linear_bwd(blk.a_proj, s.h1, I.s_tmp4, I.s_dh1, N, true, h1_f16);
        }

        /* conv_q + q_proj backward */
        conv4_silu_bwd_silu_kernel<<<grid_ND, 256>>>(s.q_pre, I.s_tmp1, I.s_tmp3, (long long)ND);
        conv4_bwd_dw_db_kernel<<<D, 256>>>(s.qp, I.s_tmp3, I.d_doc_ids, blk.conv_q.weight->grad, blk.conv_q.bias->grad, B, T, D, has_docs);
        conv4_bwd_gather_dx_kernel<<<grid_ND, 256>>>(I.s_tmp3, blk.conv_q.weight->data, I.d_doc_ids, I.s_tmp4, B, T, D, has_docs);
        I.linear_bwd(blk.q_proj, s.h1, I.s_tmp4, I.s_dh1, N, true, h1_f16);

        /* conv_k + k_proj backward */
        conv4_silu_bwd_silu_kernel<<<grid_ND, 256>>>(s.k_pre, I.s_tmp2, I.s_tmp3, (long long)ND);
        conv4_bwd_dw_db_kernel<<<D, 256>>>(s.kp, I.s_tmp3, I.d_doc_ids, blk.conv_k.weight->grad, blk.conv_k.bias->grad, B, T, D, has_docs);
        conv4_bwd_gather_dx_kernel<<<grid_ND, 256>>>(I.s_tmp3, blk.conv_k.weight->data, I.d_doc_ids, I.s_tmp4, B, T, D, has_docs);
        I.linear_bwd(blk.k_proj, s.h1, I.s_tmp4, I.s_dh1, N, true, h1_f16);

        /* v_first residual + conv_v + v_proj backward */
        int vmode = (I.cfg.cell_kind == DICERNN_CELL_KDA) ? 0 : ((l == 0) ? 1 : 2);
        vres_from_bhtd_bwd_kernel<<<grid_ND, 256>>>(
            I.s_d_v, s.vc, I.d_v_first, s.vres_alpha,
            I.s_tmp1, I.d_d_v_first, I.s_tmp2, B, T, H, Dh, vmode
        );
        if (vmode == 2) {
            I.linear_bwd(blk.vres_gate, s.h1, I.s_tmp2, I.s_dh1, N, true, h1_f16);
        }
        conv4_silu_bwd_silu_kernel<<<grid_ND, 256>>>(s.v_pre, I.s_tmp1, I.s_tmp3, (long long)ND);
        conv4_bwd_dw_db_kernel<<<D, 256>>>(s.vp, I.s_tmp3, I.d_doc_ids, blk.conv_v.weight->grad, blk.conv_v.bias->grad, B, T, D, has_docs);
        conv4_bwd_gather_dx_kernel<<<grid_ND, 256>>>(I.s_tmp3, blk.conv_v.weight->data, I.d_doc_ids, I.s_tmp4, B, T, D, has_docs);
        I.linear_bwd(blk.v_proj, s.h1, I.s_tmp4, I.s_dh1, N, true, h1_f16);

        /* norm1 backward + residual into d_dx */
        rmsnorm_bwd_dx_accum_kernel<<<N, BLOCK_SIZE>>>(s.x_in, blk.norm1_w->data, I.s_dh1, s.rstd1, I.d_dx, N, D);
        rmsnorm_bwd_dw_kernel<<<D, 256>>>(s.x_in, I.s_dh1, s.rstd1, blk.norm1_w->grad, N, D);
    }

    /* Embedding scatter-add backward */
    emb_bwd_kernel<<<grid_ND, 256>>>(I.d_x_ids, I.d_dx, I.tok_emb->grad, N, D, V);

    float h_loss_sum = 0.0f;
    GPU_CHECK(gpuMemcpy(&h_loss_sum, I.d_scalar, sizeof(float), gpuMemcpyDeviceToHost));
    return h_loss_sum / (float)N;
}

float GpuTrainer::optimizer_step(float lr) {
    auto& I = *impl_;
    I.opt_step += 1;

    /* 1. Compute global L2 grad norm (unscaled!) */
    GPU_CHECK(gpuMemsetAsync(I.d_scalar, 0, sizeof(float)));
    for (const auto& gp : I.params) {
        int blocks = std::min(1024, (int)((gp.numel + 255) / 256));
        sum_sq_kernel<<<blocks, 256>>>(gp.grad, I.d_scalar, gp.numel);
    }
    float h_sum_sq = 0.0f;
    GPU_CHECK(gpuMemcpy(&h_sum_sq, I.d_scalar, sizeof(float), gpuMemcpyDeviceToHost));
    float inv_gscale = I.use_fp16 ? (1.0f / GPU_FP16_GRAD_SCALE) : 1.0f;
    float gnorm = sqrtf(h_sum_sq) * inv_gscale;

    float eff_grad_scale = inv_gscale;
    if (I.cfg.grad_clip > 0.0f && gnorm > I.cfg.grad_clip && std::isfinite(gnorm)) {
        eff_grad_scale *= (I.cfg.grad_clip / (gnorm + 1e-6f));
    }

    const bool use_muon = (I.cfg.optimizer == "muon");
    const float b1 = I.cfg.beta1, b2 = I.cfg.beta2, eps = I.cfg.eps, wd = I.cfg.weight_decay;
    const float bc1 = 1.0f - powf(b1, (float)I.opt_step);
    const float bc2 = 1.0f - powf(b2, (float)I.opt_step);

    constexpr float NS_A =  3.4445f;
    constexpr float NS_B = -4.7750f;
    constexpr float NS_C =  2.0315f;

    for (auto& gp : I.params) {
        int grid = (int)((gp.numel + 255) / 256);
        if (use_muon && gp.is_2d_hidden) {
            int rows = gp.rows, cols = gp.cols;
            int transposed = (rows > cols) ? 1 : 0;
            int R = transposed ? cols : rows;
            int C = transposed ? rows : cols;

            GPU_CHECK(gpuMemsetAsync(I.d_scalar, 0, sizeof(float)));
            muon_nesterov_kernel<<<grid, 256>>>(gp.grad, gp.m, I.s_muon_u, I.d_scalar, gp.numel, I.cfg.muon_momentum, eff_grad_scale);
            muon_orient_norm_kernel<<<grid, 256>>>(I.s_muon_u, I.s_muon_x, I.d_scalar, rows, cols, transposed);

            size_t RR = (size_t)R * R;
            int grid_RR = (int)((RR + 255) / 256);
            for (int it = 0; it < I.cfg.muon_ns_steps; ++it) {
                I.gemm(I.s_muon_x, nullptr, I.s_muon_x, nullptr, I.s_muon_a, R, R, C, 0, 1, false);
                I.gemm(I.s_muon_a, nullptr, I.s_muon_a, nullptr, I.s_muon_a2, R, R, R, 0, 0, false);
                muon_lincomb_kernel<<<grid_RR, 256>>>(I.s_muon_a, I.s_muon_a2, I.s_muon_b, NS_B, NS_C, RR);
                I.gemm(I.s_muon_b, nullptr, I.s_muon_x, nullptr, I.s_muon_x2, R, C, R, 0, 0, false);
                muon_lincomb_kernel<<<grid, 256>>>(I.s_muon_x, I.s_muon_x2, I.s_muon_x, NS_A, 1.0f, gp.numel);
            }

            float lr_m = lr * I.cfg.muon_lr_mult;
            float rms_scale = 0.2f * sqrtf((float)std::max(rows, cols));
            float wd_factor = gp.no_decay ? 1.0f : (1.0f - lr_m * wd);
            muon_apply_kernel<<<grid, 256>>>(gp.data, gp.data_f16, I.s_muon_x, rows, cols, transposed, wd_factor, lr_m * rms_scale);
        } else {
            float wd_factor = gp.no_decay ? 1.0f : (1.0f - lr * wd);
            adamw_step_kernel<<<grid, 256>>>(
                gp.data, gp.data_f16, gp.grad, gp.m, gp.v,
                gp.numel, lr, b1, b2, bc1, bc2, eps, wd_factor, eff_grad_scale
            );
        }
    }
    return gnorm;
}

float GpuTrainer::train_step(
    const int32_t* x_batches,
    const int32_t* y_batches,
    int B, int T, int grad_accum,
    float lr,
    float* out_gnorm
) {
    zero_grad();
    double loss_acc = 0.0;
    float lscale = 1.0f / (float)std::max(1, grad_accum);
    const size_t stride = (size_t)B * T;
    for (int a = 0; a < grad_accum; ++a) {
        loss_acc += (double)forward_backward(x_batches + a * stride, y_batches + a * stride, B, T, lscale);
    }
    float gn = optimizer_step(lr);
    GPU_CHECK(gpuDeviceSynchronize());
    if (out_gnorm) *out_gnorm = gn;
    return (float)(loss_acc / (double)std::max(1, grad_accum));
}

void GpuTrainer::sync_weights_to_host(TrainablePureRNN& model) const {
    const auto& I = *impl_;
    GPU_CHECK(gpuDeviceSynchronize());
    for (const auto& gp : I.params) {
        GPU_CHECK(gpuMemcpy(gp.host->data.data(), gp.data, gp.numel * sizeof(float), gpuMemcpyDeviceToHost));
    }
}

void GpuTrainer::sync_grads_to_host(TrainablePureRNN& model) const {
    const auto& I = *impl_;
    GPU_CHECK(gpuDeviceSynchronize());
    float inv_gs = I.use_fp16 ? (1.0f / GPU_FP16_GRAD_SCALE) : 1.0f;
    for (const auto& gp : I.params) {
        GPU_CHECK(gpuMemcpy(gp.host->grad.data(), gp.grad, gp.numel * sizeof(float), gpuMemcpyDeviceToHost));
        if (I.use_fp16) {
            for (float& g : gp.host->grad) g *= inv_gs;
        }
    }
}

double GpuTrainer::allocated_vram_mb() const {
    return (double)impl_->total_alloc_bytes / (1024.0 * 1024.0);
}

double GpuTrainer::peak_vram_mb() const {
    return (double)impl_->peak_alloc_bytes / (1024.0 * 1024.0);
}

} // namespace dicernn
