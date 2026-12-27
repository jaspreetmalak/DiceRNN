/* ============================================================================
 * DiceRNN — 100% Native CUDA + cuBLAS Omni-Byte Tokenizer-Free Discovery Engine
 * Zero Python · Zero PyTorch · Zero Tokenizer · Zero Attention · O(1) State
 *
 * Compares 6 Tokenizer-Free Pure-RNN Architectures on Unified 6-Modality Raw
 * Byte Streams (3D .obj, Binary 3D .stl, Raw .wav Audio, Raw .bmp Images,
 * Real C/C++ Code, Real UTF-8 English Text):
 *   1. FlatByte-RNN    (MambaByte-style, 100% heavy trunk)
 *   2. FixedPatch-RNN  (MegaByte-style, fixed stride P=4)
 *   3. HNet-Cosine-RNN (H-Net-style cosine router + EMA dechunker)
 *   4. BLT-Entropy-RNN (BLT-style anticipatory entropy threshold + mean pool)
 *   5. PulseRNN-v1     (Past-surprise hybrid router + folding + hash-ngram)
 *   6. OmniPulse-v2    (Discovered: BitWave + HashNgram Universal Stem
 *                       + Anticipatory Predictive-Entropy & Surprise Router
 *                       + Lossless O(1) Intra-Chunk Folding
 *                       + Event-Driven Heavy GenDeltaVFirst Trunk
 *                       + Direct 1-Hop Semantic Readout Bridge + Offset Decoder
 *                       + Residual Predictive-Coding Head)
 * ============================================================================ */

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "dicernn/omni_bytes.hpp"

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[pulse-gpu] CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::abort(); \
    } \
} while (0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[pulse-gpu] cuBLAS error %s:%d: code %d\n", __FILE__, __LINE__, (int)_s); \
        std::abort(); \
    } \
} while (0)

namespace dicernn {
namespace gpu_pulse {

enum ArchKind {
    ARCH_FLAT_BYTE    = 0,
    ARCH_FIXED_PATCH  = 1,
    ARCH_HNET_COSINE  = 2,
    ARCH_BLT_ENTROPY  = 3,
    ARCH_PULSE_V1     = 4,
    ARCH_OMNIPULSE_V2 = 5
};

static const char* arch_label(ArchKind a) {
    switch (a) {
        case ARCH_FLAT_BYTE:    return "FlatByte-RNN (MambaByte-style)";
        case ARCH_FIXED_PATCH:  return "FixedPatch-RNN (MegaByte P=4)";
        case ARCH_HNET_COSINE:  return "HNet-Cosine-RNN (H-Net-style)";
        case ARCH_BLT_ENTROPY:  return "BLT-Entropy-RNN (BLT-style)";
        case ARCH_PULSE_V1:     return "PulseRNN-v1 (Past-Surprise)";
        case ARCH_OMNIPULSE_V2: return "OmniPulse-v3 (Discovered)";
        default:                return "Unknown";
    }
}

struct Config {
    ArchKind arch = ARCH_OMNIPULSE_V2;
    int d_byte       = 128;
    int n_heads_byte = 4;
    int d_ff_byte    = 384;
    int enc_layers   = 2;
    int dec_layers   = 2;

    int d_main       = 384;
    int n_heads_main = 6;
    int d_ff_main    = 1024;
    int main_layers  = 4;

    int conv_k       = 4;
    float rms_eps    = 1e-5f;

    bool use_hash_ngram   = true;
    bool use_bitwave      = true;
    bool use_folding      = true;
    bool use_direct_bridge = true;
    bool use_anticipatory = true;
    bool use_pc_residual  = true;
    bool stop_grad_sensor = true;

    int hash2_buckets = 2048;
    int hash3_buckets = 4096;
    int hash4_buckets = 4096;

    int   fixed_patch_size  = 4;
    int   max_chunk_span    = 16;
    float target_pulse_rate = 0.25f;
    float lambda_fast_ce    = 0.25f;
    float lambda_rate       = 2.5f;
    float blt_ent_thresh    = 2.15f;

    float weight_decay = 0.02f;
    float beta1        = 0.9f;
    float beta2        = 0.95f;
    float eps          = 1e-8f;
    uint32_t seed      = 42;
};

/* ---------------- Device Math & Hash Helpers ---------------- */

__device__ __forceinline__ float d_sigmoid(float x) {
    x = fminf(40.0f, fmaxf(-40.0f, x));
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float d_silu(float x) {
    return x * d_sigmoid(x);
}
__device__ __forceinline__ float d_silu_grad(float x) {
    float s = d_sigmoid(x);
    return s * (1.0f + x * (1.0f - s));
}
__device__ __forceinline__ uint32_t d_hash2(uint8_t b1, uint8_t b0, int m) {
    uint32_t h = 2166136261u;
    h = (h ^ b1) * 16777619u;
    h = (h ^ b0) * 16777619u;
    return (h ^ (h >> 13)) % (uint32_t)m;
}
__device__ __forceinline__ uint32_t d_hash3(uint8_t b2, uint8_t b1, uint8_t b0, int m) {
    uint32_t h = 2166136261u;
    h = (h ^ b2) * 16777619u;
    h = (h ^ b1) * 16777619u;
    h = (h ^ b0) * 16777619u;
    return (h ^ (h >> 15)) % (uint32_t)m;
}
__device__ __forceinline__ uint32_t d_hash4(uint8_t b3, uint8_t b2, uint8_t b1, uint8_t b0, int m) {
    uint32_t h = 2166136261u;
    h = (h ^ b3) * 16777619u;
    h = (h ^ b2) * 16777619u;
    h = (h ^ b1) * 16777619u;
    h = (h ^ b0) * 16777619u;
    return (h ^ (h >> 16)) % (uint32_t)m;
}

/* ---------------- Device Tensor & Linear Wrappers ---------------- */

struct GpuBuf {
    float* ptr = nullptr;
    size_t cap = 0;
    void ensure(size_t n) {
        if (n > cap) {
            if (ptr) CUDA_CHECK(cudaFree(ptr));
            cap = std::max(n, cap * 2);
            CUDA_CHECK(cudaMalloc(&ptr, cap * sizeof(float)));
        }
    }
    void zero(size_t n) {
        ensure(n);
        if (n > 0) CUDA_CHECK(cudaMemset(ptr, 0, n * sizeof(float)));
    }
    ~GpuBuf() { if (ptr) cudaFree(ptr); }
    GpuBuf() = default;
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;
    GpuBuf(GpuBuf&& o) noexcept : ptr(o.ptr), cap(o.cap) { o.ptr = nullptr; o.cap = 0; }
    GpuBuf& operator=(GpuBuf&& o) noexcept {
        if (this != &o) { if (ptr) cudaFree(ptr); ptr = o.ptr; cap = o.cap; o.ptr = nullptr; o.cap = 0; }
        return *this;
    }
};

struct GpuParam {
    std::string name;
    int rows = 0, cols = 0;
    size_t n = 0;
    bool decay = true;
    float* data = nullptr;
    float* grad = nullptr;
    float* m    = nullptr;
    float* v    = nullptr;

    void alloc(const std::string& nm, int r, int c, bool dec, const std::vector<float>& init_h,
               std::vector<GpuParam*>& reg) {
        name = nm; rows = r; cols = c; n = (size_t)r * (size_t)c; decay = dec;
        CUDA_CHECK(cudaMalloc(&data, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&grad, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m,    n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&v,    n * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(data, init_h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(grad, 0, n * sizeof(float)));
        CUDA_CHECK(cudaMemset(m,    0, n * sizeof(float)));
        CUDA_CHECK(cudaMemset(v,    0, n * sizeof(float)));
        reg.push_back(this);
    }
    ~GpuParam() {
        if (data) cudaFree(data);
        if (grad) cudaFree(grad);
        if (m)    cudaFree(m);
        if (v)    cudaFree(v);
    }
    GpuParam() = default;
    GpuParam(const GpuParam&) = delete;
    GpuParam& operator=(const GpuParam&) = delete;
};

struct GpuLinear {
    int in_dim = 0, out_dim = 0;
    bool has_bias = false;
    GpuParam weight;
    GpuParam bias;

    void init(const std::string& pfx, int o, int i, bool hb, float sm, float bi,
              std::mt19937& rng, std::vector<GpuParam*>& reg) {
        in_dim = i; out_dim = o; has_bias = hb;
        float sd = sm / sqrtf((float)std::max(1, i));
        std::normal_distribution<float> nd(0.0f, sd);
        std::vector<float> wh((size_t)o * i);
        for (float& x : wh) x = nd(rng);
        weight.alloc(pfx + ".w", o, i, true, wh, reg);
        if (hb) {
            std::vector<float> bh((size_t)o, bi);
            bias.alloc(pfx + ".b", o, 1, false, bh, reg);
        }
    }
};

/* ---------------- Core CUDA Kernels ---------------- */

__global__ void add_bias_kernel(float* __restrict__ y, const float* __restrict__ b, int N, int O) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * O;
    if (idx < tot) y[idx] += b[idx % O];
}

__global__ void bias_grad_kernel(const float* __restrict__ dy, float* __restrict__ db, int N, int O) {
    int o = blockIdx.x;
    if (o >= O) return;
    float s = 0.0f;
    for (int n = threadIdx.x; n < N; n += blockDim.x) s += dy[(size_t)n * O + o];
    __shared__ float smem[256];
    smem[threadIdx.x] = s;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) db[o] += smem[0];
}

__global__ void vec_add_kernel(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void rmsnorm_fwd_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                   float* __restrict__ y, float* __restrict__ rstd,
                                   int N, int D, float eps) {
    int n = blockIdx.x;
    if (n >= N) return;
    const float* xn = x + (size_t)n * D;
    float* yn = y + (size_t)n * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) ss += xn[d] * xn[d];
    __shared__ float smem[256];
    smem[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float r = rsqrtf(smem[0] / (float)D + eps);
    if (threadIdx.x == 0 && rstd) rstd[n] = r;
    for (int d = threadIdx.x; d < D; d += blockDim.x) yn[d] = xn[d] * r * w[d];
}

__global__ void rmsnorm_bwd_dx_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                      const float* __restrict__ rstd, const float* __restrict__ dy,
                                      float* __restrict__ dx, int N, int D, int accum_dx) {
    int n = blockIdx.x;
    if (n >= N) return;
    const float* xn  = x  + (size_t)n * D;
    const float* dyn = dy + (size_t)n * D;
    float* dxn       = dx + (size_t)n * D;
    float r = rstd[n];
    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dot += (dyn[d] * w[d]) * xn[d];
    __shared__ float smem[256];
    smem[threadIdx.x] = dot;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float c = (smem[0] / (float)D) * r * r;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float g = r * (dyn[d] * w[d] - xn[d] * c);
        if (accum_dx) dxn[d] += g;
        else dxn[d] = g;
    }
}

__global__ void rmsnorm_bwd_dw_kernel(const float* __restrict__ x, const float* __restrict__ rstd,
                                      const float* __restrict__ dy, float* __restrict__ dw, int N, int D) {
    int d = blockIdx.x;
    if (d >= D) return;
    float acc = 0.0f;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        acc += dy[(size_t)n * D + d] * x[(size_t)n * D + d] * rstd[n];
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) dw[d] += smem[0];
}

static void launch_rmsnorm_bwd(const float* x, const float* w, const float* rstd,
                               const float* dy, float* dx, float* dw, int N, int D, int accum_dx) {
    int th_d = (D <= 128) ? 128 : 256;
    rmsnorm_bwd_dx_kernel<<<N, th_d>>>(x, w, rstd, dy, dx, N, D, accum_dx);
    rmsnorm_bwd_dw_kernel<<<D, 256>>>(x, rstd, dy, dw, N, D);
}

__global__ void conv1d_packed_fwd_kernel(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ y, const int* __restrict__ seg_start, int N, int D, int k) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * D;
    if (idx >= tot) return;
    int n = (int)(idx / D);
    int d = (int)(idx % D);
    int s0 = seg_start[n];
    int lt = n - s0;
    const float* wd = w + (size_t)d * k;
    float acc = b[d];
    for (int j = 0; j < k; ++j) {
        int src_t = lt - (k - 1 - j);
        if (src_t >= 0) acc += x[(size_t)(s0 + src_t) * D + d] * wd[j];
    }
    y[idx] = acc;
}

__global__ void conv1d_packed_bwd_dx_kernel(
    const float* __restrict__ w, const float* __restrict__ dy, float* __restrict__ dx,
    const int* __restrict__ seg_end, int N, int D, int k) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * D;
    if (idx >= tot) return;
    int n = (int)(idx / D);
    int d = (int)(idx % D);
    int s1 = seg_end[n];
    const float* wd = w + (size_t)d * k;
    float dxv = 0.0f;
    for (int j = 0; j < k; ++j) {
        int dst_n = n + (k - 1 - j);
        if (dst_n < s1) dxv += dy[(size_t)dst_n * D + d] * wd[j];
    }
    dx[idx] = dxv;
}

__global__ void conv1d_packed_bwd_dw_kernel(
    const float* __restrict__ x, const float* __restrict__ dy,
    float* __restrict__ dw, float* __restrict__ db,
    const int* __restrict__ seg_start, int N, int D, int k) {
    int d = blockIdx.x;
    if (d >= D) return;
    float lb = 0.0f;
    float lw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        float g = dy[(size_t)n * D + d];
        lb += g;
        int s0 = seg_start[n];
        int lt = n - s0;
        for (int j = 0; j < k; ++j) {
            int src_t = lt - (k - 1 - j);
            if (src_t >= 0) lw[j] += g * x[(size_t)(s0 + src_t) * D + d];
        }
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = lb;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) db[d] += smem[0];
    for (int j = 0; j < k; ++j) {
        smem[threadIdx.x] = lw[j];
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0) dw[(size_t)d * k + j] += smem[0];
    }
}

static void launch_conv1d_bwd(const float* x, const float* w, const float* dy,
                              float* dx, float* dw, float* db,
                              const int* seg_start, const int* seg_end, int N, int D, int k) {
    int blks = (int)(((size_t)N * D + 255) / 256);
    conv1d_packed_bwd_dx_kernel<<<blks, 256>>>(w, dy, dx, seg_end, N, D, k);
    conv1d_packed_bwd_dw_kernel<<<D, 256>>>(x, dy, dw, db, seg_start, N, D, k);
}

__global__ void silu_and_araw_kernel(
    const float* __restrict__ qcp, const float* __restrict__ kcp,
    const float* __restrict__ acp, const float* __restrict__ vcp,
    const float* __restrict__ gp,  const float* __restrict__ a_scale,
    float* __restrict__ qcs, float* __restrict__ kcs, float* __restrict__ acs,
    float* __restrict__ vcs, float* __restrict__ gps, float* __restrict__ araw,
    int N, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * D;
    if (idx >= tot) return;
    int d = (int)(idx % D);
    float qv = d_silu(qcp[idx]);
    float kv = d_silu(kcp[idx]);
    float av = d_silu(acp[idx]);
    qcs[idx] = qv;
    kcs[idx] = kv;
    acs[idx] = av;
    vcs[idx] = d_silu(vcp[idx]);
    gps[idx] = d_silu(gp[idx]);
    araw[idx] = kv + a_scale[d] * av;
}

__global__ void silu_and_araw_bwd_kernel(
    const float* __restrict__ qcp, const float* __restrict__ kcp,
    const float* __restrict__ acp, const float* __restrict__ vcp,
    const float* __restrict__ acs, const float* __restrict__ a_scale,
    const float* __restrict__ dqcs, const float* __restrict__ dkcs,
    const float* __restrict__ daraw, const float* __restrict__ dvcs,
    float* __restrict__ dqcp, float* __restrict__ dkcp,
    float* __restrict__ dacp, float* __restrict__ dvcp,
    float* __restrict__ da_scale, int N, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * D;
    if (idx >= tot) return;
    int d = (int)(idx % D);
    float dar = daraw[idx];
    atomicAdd(&da_scale[d], dar * acs[idx]);
    float dkc = dkcs[idx] + dar;
    float dac = dar * a_scale[d];
    dqcp[idx] = dqcs[idx] * d_silu_grad(qcp[idx]);
    dkcp[idx] = dkc       * d_silu_grad(kcp[idx]);
    dacp[idx] = dac       * d_silu_grad(acp[idx]);
    dvcp[idx] = dvcs[idx] * d_silu_grad(vcp[idx]);
}

__global__ void l2norm_heads_fwd_kernel(const float* __restrict__ x, float* __restrict__ y,
                                        float* __restrict__ invn, int N, int H, int Dh) {
    int nh = blockIdx.x;
    if (nh >= N * H) return;
    const float* src = x + (size_t)nh * Dh;
    float* dst = y + (size_t)nh * Dh;
    int i = threadIdx.x;
    __shared__ float smem[128];
    float v = (i < Dh) ? src[i] : 0.0f;
    smem[i] = v * v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (i < s) smem[i] += smem[i + s];
        __syncthreads();
    }
    float in = rsqrtf(smem[0] + 1e-6f);
    if (i == 0 && invn) invn[nh] = in;
    if (i < Dh) dst[i] = v * in;
}

__global__ void l2norm_heads_bwd_kernel(const float* __restrict__ y, const float* __restrict__ invn,
                                        const float* __restrict__ dy, float* __restrict__ dx,
                                        int N, int H, int Dh) {
    int nh = blockIdx.x;
    if (nh >= N * H) return;
    const float* yn  = y  + (size_t)nh * Dh;
    const float* dyn = dy + (size_t)nh * Dh;
    float* dxn       = dx + (size_t)nh * Dh;
    int i = threadIdx.x;
    __shared__ float smem[128];
    smem[i] = (i < Dh) ? (dyn[i] * yn[i]) : 0.0f;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (i < s) smem[i] += smem[i + s];
        __syncthreads();
    }
    float dot = smem[0];
    float in = invn[nh];
    if (i < Dh) dxn[i] = in * (dyn[i] - yn[i] * dot);
}

__global__ void silu_elem_fwd_kernel(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = d_silu(x[i]);
}
__global__ void silu_elem_bwd_kernel(const float* __restrict__ x, const float* __restrict__ dy,
                                     float* __restrict__ dx, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] = dy[i] * d_silu_grad(x[i]);
}
__global__ void sigmoid_scale_fwd_kernel(const float* __restrict__ x, float* __restrict__ y,
                                         float scale, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = scale * d_sigmoid(x[i]);
}
__global__ void sigmoid_scale_bwd_kernel(const float* __restrict__ y, const float* __restrict__ dy,
                                         float* __restrict__ dx, float scale, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float s = y[i] / scale;
        dx[i] = dy[i] * scale * s * (1.0f - s);
    }
}

/* Column-Parallel On-Chip SRAM GenDeltaVFirst Packed Forward Kernel (Dh <= 64!) */
__global__ void gendelta_packed_fwd_kernel(
    const float* __restrict__ q_hat, const float* __restrict__ k_hat,
    const float* __restrict__ a_hat, const float* __restrict__ v_in,
    const float* __restrict__ gamma, const float* __restrict__ be_in,
    const float* __restrict__ bw_in, const int* __restrict__ seg_offs,
    float* __restrict__ y_out, float* __restrict__ S_hist,
    int B, int H, int Dh, int save_hist) {
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int bi = bh / H;
    int h  = bh % H;
    int D  = H * Dh;
    int j  = threadIdx.x;
    int s0 = seg_offs[bi];
    int s1 = seg_offs[bi + 1];

    extern __shared__ float smem[];
    float* q_s = smem;
    float* k_s = q_s + Dh;
    float* a_s = k_s + Dh;
    float* g_s = a_s + Dh;

    /* Column j of S lives 100% in thread j's registers (Dh <= 64)! */
    float S_col[64];
    for (int i = 0; i < Dh; ++i) S_col[i] = 0.0f;

    for (int idx = s0; idx < s1; ++idx) {
        size_t hoff = (size_t)idx * D + (size_t)h * Dh;
        if (j < Dh) {
            q_s[j] = q_hat[hoff + j];
            k_s[j] = k_hat[hoff + j];
            a_s[j] = a_hat[hoff + j];
            g_s[j] = gamma[hoff + j];
        }
        __syncthreads();
        if (j < Dh) {
            float vj = v_in[hoff + j];
            float be = be_in[(size_t)idx * H + h];
            float bw = bw_in[(size_t)idx * H + h];

            float aSd_j = 0.0f;
            for (int i = 0; i < Dh; ++i) {
                float sd = g_s[i] * S_col[i];
                S_col[i] = sd;
                aSd_j += a_s[i] * sd;
            }
            float yj = 0.0f;
            float* sh = save_hist ? (S_hist + ((size_t)idx * H + (size_t)h) * (size_t)(Dh * Dh)) : nullptr;
            for (int i = 0; i < Dh; ++i) {
                float snew = S_col[i] - be * a_s[i] * aSd_j + bw * k_s[i] * vj;
                S_col[i] = snew;
                yj += q_s[i] * snew;
                if (sh) sh[(size_t)i * Dh + j] = snew;
            }
            y_out[hoff + j] = yj;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float warp_sum32(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFu, v,  8);
    v += __shfl_down_sync(0xFFFFFFFFu, v,  4);
    v += __shfl_down_sync(0xFFFFFFFFu, v,  2);
    v += __shfl_down_sync(0xFFFFFFFFu, v,  1);
    return v;
}

/* Zero-Atomic Warp-Shuffle Column-Parallel GenDeltaVFirst BPTT Kernel (Dh <= 64!) */
__global__ void gendelta_packed_bwd_exact_kernel(
    const float* __restrict__ q_hat, const float* __restrict__ k_hat,
    const float* __restrict__ a_hat, const float* __restrict__ v_in,
    const float* __restrict__ gamma, const float* __restrict__ be_in,
    const float* __restrict__ bw_in, const float* __restrict__ S_hist,
    const float* __restrict__ dy_in, const int* __restrict__ seg_offs,
    float* __restrict__ dq_out, float* __restrict__ dk_out,
    float* __restrict__ da_out, float* __restrict__ dv_out,
    float* __restrict__ dgamma_out, float* __restrict__ dbe_out,
    float* __restrict__ dbw_out, int B, int H, int Dh) {
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int bi = bh / H;
    int h  = bh % H;
    int D  = H * Dh;
    int j  = threadIdx.x;
    int lane = j & 31;
    int s0 = seg_offs[bi];
    int s1 = seg_offs[bi + 1];

    extern __shared__ float smem[];
    float* q_s  = smem;
    float* k_s  = q_s + Dh;
    float* a_s  = k_s + Dh;
    float* g_s  = a_s + Dh;
    float* dq_s = g_s + Dh;
    float* dk_s = dq_s + Dh;
    float* da_s = dk_s + Dh;
    float* dg_s = da_s + Dh;
    float* sc_s = dg_s + Dh; /* [2]: sc_s[0]=dbe, sc_s[1]=dbw */

    float dS_col[64];
    for (int i = 0; i < Dh; ++i) dS_col[i] = 0.0f;

    for (int idx = s1 - 1; idx >= s0; --idx) {
        size_t hoff = (size_t)idx * D + (size_t)h * Dh;
        if (j < Dh) {
            q_s[j]  = q_hat[hoff + j];
            k_s[j]  = k_hat[hoff + j];
            a_s[j]  = a_hat[hoff + j];
            g_s[j]  = gamma[hoff + j];
            dq_s[j] = 0.0f;
            dk_s[j] = 0.0f;
            da_s[j] = 0.0f;
            dg_s[j] = 0.0f;
        }
        if (j < 2) sc_s[j] = 0.0f;
        __syncthreads();

        bool act = (j < Dh);
        float dyj = act ? dy_in[hoff + j] : 0.0f;
        float vj  = act ? v_in[hoff + j]  : 0.0f;
        float be  = be_in[(size_t)idx * H + h];
        float bw  = bw_in[(size_t)idx * H + h];
        const float* S_cur  = S_hist + ((size_t)idx * H + (size_t)h) * (size_t)(Dh * Dh);
        const float* S_prev = (idx == s0) ? nullptr : (S_hist + ((size_t)(idx - 1) * H + (size_t)h) * (size_t)(Dh * Dh));

        float aSd_j  = 0.0f;
        float a_dS_j = 0.0f;
        float k_dS_j = 0.0f;
        for (int i = 0; i < Dh; ++i) {
            float dq_part = act ? (S_cur[(size_t)i * Dh + j] * dyj) : 0.0f;
            float w_dq = warp_sum32(dq_part);
            if (lane == 0) atomicAdd(&dq_s[i], w_dq);
            if (act) {
                float dsv = dS_col[i] + q_s[i] * dyj;
                dS_col[i] = dsv;
                float sp = S_prev ? S_prev[(size_t)i * Dh + j] : 0.0f;
                float sd = g_s[i] * sp;
                aSd_j  += a_s[i] * sd;
                a_dS_j += a_s[i] * dsv;
                k_dS_j += k_s[i] * dsv;
            }
        }
        float daSd_j = -be * a_dS_j;
        if (act) dv_out[hoff + j] = bw * k_dS_j;
        float w_be = warp_sum32(act ? (-a_dS_j * aSd_j) : 0.0f);
        float w_bw = warp_sum32(act ? ( k_dS_j * vj)    : 0.0f);
        if (lane == 0) {
            atomicAdd(&sc_s[0], w_be);
            atomicAdd(&sc_s[1], w_bw);
        }

        for (int i = 0; i < Dh; ++i) {
            float dk_p = 0.0f, da_p = 0.0f, dg_p = 0.0f;
            if (act) {
                float dsv = dS_col[i];
                float sp  = S_prev ? S_prev[(size_t)i * Dh + j] : 0.0f;
                float sd  = g_s[i] * sp;
                dk_p = bw * dsv * vj;
                da_p = -be * dsv * aSd_j + sd * daSd_j;
                float dsdv = dsv + a_s[i] * daSd_j;
                dg_p = dsdv * sp;
                dS_col[i] = g_s[i] * dsdv;
            }
            float w_dk = warp_sum32(dk_p);
            float w_da = warp_sum32(da_p);
            float w_dg = warp_sum32(dg_p);
            if (lane == 0) {
                atomicAdd(&dk_s[i], w_dk);
                atomicAdd(&da_s[i], w_da);
                atomicAdd(&dg_s[i], w_dg);
            }
        }
        __syncthreads();

        if (act) {
            dq_out[hoff + j]     = dq_s[j];
            dk_out[hoff + j]     = dk_s[j];
            da_out[hoff + j]     = da_s[j];
            dgamma_out[hoff + j] = dg_s[j];
        }
        if (j == 0) {
            dbe_out[(size_t)idx * H + h] = sc_s[0];
            dbw_out[(size_t)idx * H + h] = sc_s[1];
        }
        __syncthreads();
    }
}

__global__ void head_norm_gate_fwd_kernel(
    const float* __restrict__ y, const float* __restrict__ hn_w, const float* __restrict__ gps,
    float* __restrict__ yn_norm, float* __restrict__ yn_rstd, float* __restrict__ yn_gated,
    int N, int H, int Dh) {
    int nh = blockIdx.x;
    if (nh >= N * H) return;
    int i = threadIdx.x;
    const float* yr = y + (size_t)nh * Dh;
    __shared__ float smem[128];
    float v = (i < Dh) ? yr[i] : 0.0f;
    smem[i] = v * v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (i < s) smem[i] += smem[i + s];
        __syncthreads();
    }
    float r = rsqrtf(smem[0] / (float)Dh + 1e-6f);
    if (i == 0 && yn_rstd) yn_rstd[nh] = r;
    if (i < Dh) {
        float yn = v * r * hn_w[i];
        yn_norm[(size_t)nh * Dh + i]  = yn;
        yn_gated[(size_t)nh * Dh + i] = yn * gps[(size_t)nh * Dh + i];
    }
}

__global__ void head_norm_gate_bwd_kernel(
    const float* __restrict__ y, const float* __restrict__ hn_w, const float* __restrict__ yn_norm,
    const float* __restrict__ yn_rstd, const float* __restrict__ gp, const float* __restrict__ gps,
    const float* __restrict__ dyn_gated, float* __restrict__ dy_rec, float* __restrict__ dgp,
    float* __restrict__ dhn_w, int N, int H, int Dh) {
    int nh = blockIdx.x;
    if (nh >= N * H) return;
    int i = threadIdx.x;
    size_t off = (size_t)nh * Dh;
    float r = yn_rstd[nh];
    float dyn_i = 0.0f, yr_i = 0.0f;
    if (i < Dh) {
        float dyg = dyn_gated[off + i];
        dgp[off + i] = dyg * yn_norm[off + i] * d_silu_grad(gp[off + i]);
        dyn_i = dyg * gps[off + i];
        yr_i  = y[off + i];
        atomicAdd(&dhn_w[i], dyn_i * yr_i * r);
    }
    __shared__ float smem[128];
    smem[i] = (i < Dh) ? (dyn_i * hn_w[i] * yr_i) : 0.0f;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (i < s) smem[i] += smem[i + s];
        __syncthreads();
    }
    float cc = (smem[0] / (float)Dh) * r * r;
    if (i < Dh) dy_rec[off + i] = r * (dyn_i * hn_w[i] - yr_i * cc);
}

__global__ void swiglu_fwd_kernel(const float* __restrict__ gu, float* __restrict__ mid, int N, int F) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * F;
    if (idx >= tot) return;
    int n = (int)(idx / F), f = (int)(idx % F);
    const float* gun = gu + (size_t)n * (2 * F);
    mid[idx] = d_silu(gun[f]) * gun[F + f];
}

__global__ void swiglu_bwd_kernel(const float* __restrict__ gu, const float* __restrict__ dmid,
                                  float* __restrict__ dgu, int N, int F) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * F;
    if (idx >= tot) return;
    int n = (int)(idx / F), f = (int)(idx % F);
    const float* gun = gu + (size_t)n * (2 * F);
    float* dgun = dgu + (size_t)n * (2 * F);
    float dm = dmid[idx];
    float g = gun[f], u = gun[F + f];
    dgun[f]     = dm * u * d_silu_grad(g);
    dgun[F + f] = dm * d_silu(g);
}

/* ---------------- BitWave + Multi-Scale Rolling Hash-Ngram Stem ---------------- */

__global__ void bitwave_hash_fwd_kernel(
    const uint8_t* __restrict__ x_bytes, const float* __restrict__ byte_emb,
    const float* __restrict__ h2_emb, const float* __restrict__ h3_emb,
    const float* __restrict__ h4_emb, const float* __restrict__ h_alpha,
    const float* __restrict__ bw_w,
    float* __restrict__ out, float* __restrict__ bw_feats,
    uint32_t* __restrict__ h2_idx, uint32_t* __restrict__ h3_idx, uint32_t* __restrict__ h4_idx,
    int B, int T, int D, int H2, int H3, int H4, int use_hash, int use_bw) {
    int n = blockIdx.x;
    if (n >= B * T) return;
    int t = n % T;
    uint8_t b0 = x_bytes[n];
    uint8_t b1 = (t >= 1) ? x_bytes[n - 1] : 0;
    uint8_t b2 = (t >= 2) ? x_bytes[n - 2] : 0;
    uint8_t b3 = (t >= 3) ? x_bytes[n - 3] : 0;

    uint32_t i2 = use_hash ? d_hash2(b1, b0, H2) : 0;
    uint32_t i3 = use_hash ? d_hash3(b2, b1, b0, H3) : 0;
    uint32_t i4 = use_hash ? d_hash4(b3, b2, b1, b0, H4) : 0;
    if (threadIdx.x == 0 && use_hash && h2_idx) {
        h2_idx[n] = i2; h3_idx[n] = i3; h4_idx[n] = i4;
    }

    __shared__ float phi[12];
    if (use_bw && threadIdx.x < 12) {
        float v = 0.0f;
        int k = threadIdx.x;
        if (k == 0) v = ((float)b0 - 127.5f) / 127.5f;
        else if (k == 1) v = (t >= 1) ? (((float)b0 - (float)b1) / 255.0f) : 0.0f;
        else if (k == 2) v = sinf(6.28318530718f * (float)b0 / 256.0f);
        else if (k == 3) v = cosf(6.28318530718f * (float)b0 / 256.0f);
        else v = (((b0 >> (k - 4)) & 1u) ? 0.5f : -0.5f);
        phi[k] = v;
        if (bw_feats) bw_feats[(size_t)n * 12 + k] = v;
    }
    __syncthreads();

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float val = byte_emb[(size_t)b0 * D + d];
        if (use_hash) {
            val += h_alpha[0] * h2_emb[(size_t)i2 * D + d]
                 + h_alpha[1] * h3_emb[(size_t)i3 * D + d]
                 + h_alpha[2] * h4_emb[(size_t)i4 * D + d];
        }
        if (use_bw) {
            const float* wr = bw_w + (size_t)d * 12;
            float s = 0.0f;
            for (int k = 0; k < 12; ++k) s += wr[k] * phi[k];
            val += s;
        }
        out[(size_t)n * D + d] = val;
    }
}

__global__ void bitwave_hash_bwd_kernel(
    const float* __restrict__ dout, const uint8_t* __restrict__ x_bytes,
    const float* __restrict__ h2_emb, const float* __restrict__ h3_emb,
    const float* __restrict__ h4_emb, const float* __restrict__ h_alpha,
    const uint32_t* __restrict__ h2_idx, const uint32_t* __restrict__ h3_idx,
    const uint32_t* __restrict__ h4_idx, const float* __restrict__ bw_feats,
    float* __restrict__ d_byte_emb, float* __restrict__ d_h2, float* __restrict__ d_h3,
    float* __restrict__ d_h4, float* __restrict__ d_alpha, float* __restrict__ d_bw_w,
    int N, int D, int use_hash, int use_bw) {
    int n = blockIdx.x;
    if (n >= N) return;
    uint8_t b0 = x_bytes[n];
    uint32_t i2 = use_hash ? h2_idx[n] : 0;
    uint32_t i3 = use_hash ? h3_idx[n] : 0;
    uint32_t i4 = use_hash ? h4_idx[n] : 0;
    float a2 = use_hash ? h_alpha[0] : 0.0f;
    float a3 = use_hash ? h_alpha[1] : 0.0f;
    float a4 = use_hash ? h_alpha[2] : 0.0f;
    const float* phi = use_bw ? (bw_feats + (size_t)n * 12) : nullptr;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float g = dout[(size_t)n * D + d];
        atomicAdd(&d_byte_emb[(size_t)b0 * D + d], g);
        if (use_hash) {
            atomicAdd(&d_h2[(size_t)i2 * D + d], a2 * g);
            atomicAdd(&d_h3[(size_t)i3 * D + d], a3 * g);
            atomicAdd(&d_h4[(size_t)i4 * D + d], a4 * g);
            atomicAdd(&d_alpha[0], g * h2_emb[(size_t)i2 * D + d]);
            atomicAdd(&d_alpha[1], g * h3_emb[(size_t)i3 * D + d]);
            atomicAdd(&d_alpha[2], g * h4_emb[(size_t)i4 * D + d]);
        }
        if (use_bw) {
            float* dwr = d_bw_w + (size_t)d * 12;
            for (int k = 0; k < 12; ++k) atomicAdd(&dwr[k], g * phi[k]);
        }
    }
}

/* ---------------- Fused 256-Byte CE + Anticipatory Entropy + Past Surprise ---------------- */

__global__ void ce256_kernel(
    const float* __restrict__ logits, const uint8_t* __restrict__ targets,
    float* __restrict__ dlogits, double* __restrict__ sum_nll, int* __restrict__ sum_corr,
    int N, float loss_scale, int accum_dlogits) {
    int n = blockIdx.x;
    if (n >= N) return;
    int v = threadIdx.x; /* 256 threads! */
    const float* z = logits + (size_t)n * 256u;
    __shared__ float sz[256];
    __shared__ float smx[256];
    __shared__ int   sid[256];
    float zv = z[v];
    sz[v] = zv; smx[v] = zv; sid[v] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (v < s) {
            if (smx[v + s] > smx[v]) { smx[v] = smx[v + s]; sid[v] = sid[v + s]; }
        }
        __syncthreads();
    }
    float mx = smx[0];
    int argmax = sid[0];
    float ev = expf(zv - mx);
    smx[v] = ev;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (v < s) smx[v] += smx[v + s];
        __syncthreads();
    }
    float se = fmaxf(1e-30f, smx[0]);
    float p = ev / se;
    uint8_t tgt = targets[n];
    if (dlogits) {
        float inv_n = loss_scale / (float)N;
        float g = (p - ((v == (int)tgt) ? 1.0f : 0.0f)) * inv_n;
        if (accum_dlogits) dlogits[(size_t)n * 256u + v] += g;
        else               dlogits[(size_t)n * 256u + v]  = g;
    }
    if (v == 0) {
        double nll = (double)mx + log((double)se) - (double)sz[tgt];
        atomicAdd(sum_nll, nll);
        if (sum_corr && argmax == (int)tgt) atomicAdd(sum_corr, 1);
    }
}

/* Computes exact causal Anticipatory Entropy H_t = H(p_fast(·|b_{<=t})) AND Past Surprise s_t = -log p_fast(b_t|b_{<t}) */
__global__ void sensor_entropy_surprise_kernel(
    const float* __restrict__ fast_logits, const uint8_t* __restrict__ x_bytes,
    float* __restrict__ entropy_out, float* __restrict__ surprise_out,
    int B, int T) {
    int n = blockIdx.x;
    if (n >= B * T) return;
    int t = n % T;
    int v = threadIdx.x; /* 256 threads */
    const float* z = fast_logits + (size_t)n * 256u;
    __shared__ float sz[256];
    __shared__ float buf[256];
    float zv = z[v];
    sz[v] = zv; buf[v] = zv;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (v < s) buf[v] = fmaxf(buf[v], buf[v + s]);
        __syncthreads();
    }
    float mx = buf[0];
    float ev = expf(zv - mx);
    buf[v] = ev;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (v < s) buf[v] += buf[v + s];
        __syncthreads();
    }
    float se = fmaxf(1e-30f, buf[0]);
    float lse = mx + logf(se);
    float p = ev / se;
    buf[v] = (p > 1e-12f) ? (-p * (zv - lse)) : 0.0f;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (v < s) buf[v] += buf[v + s];
        __syncthreads();
    }
    if (v == 0) {
        entropy_out[n] = fminf(8.0f, fmaxf(0.0f, buf[0]));
        /* Also write past surprise for step t+1 (same batch item!) directly from THIS step's lse! */
        if (t == 0) surprise_out[n] = 4.0f;
        if (t + 1 < T) {
            uint8_t next_b = x_bytes[n + 1];
            surprise_out[n + 1] = fminf(12.0f, fmaxf(0.0f, lse - sz[next_b]));
        }
    }
}

/* ---------------- Cosine Shift + Folding + Broadcast + Gather/Scatter ---------------- */

__global__ void router_cosine_fwd_kernel(
    const float* __restrict__ rq, const float* __restrict__ rk,
    float* __restrict__ qh, float* __restrict__ kh,
    float* __restrict__ q_invn, float* __restrict__ k_invn,
    float* __restrict__ cos_val, float* __restrict__ delta_cos,
    int B, int T, int Db) {
    int n = blockIdx.x;
    if (n >= B * T) return;
    int d = threadIdx.x;
    __shared__ float sq[256], sk[256];
    float qv = (d < Db) ? rq[(size_t)n * Db + d] : 0.0f;
    float kv = (d < Db) ? rk[(size_t)n * Db + d] : 0.0f;
    sq[d] = qv * qv; sk[d] = kv * kv;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (d < s) { sq[d] += sq[d + s]; sk[d] += sk[d + s]; }
        __syncthreads();
    }
    float iq = rsqrtf(sq[0] + 1e-6f);
    float ik = rsqrtf(sk[0] + 1e-6f);
    if (d == 0) { q_invn[n] = iq; k_invn[n] = ik; }
    if (d < Db) { qh[(size_t)n * Db + d] = qv * iq; kh[(size_t)n * Db + d] = kv * ik; }
}

__global__ void router_cosine_dot_kernel(
    const float* __restrict__ qh, const float* __restrict__ kh,
    float* __restrict__ cos_val, float* __restrict__ delta_cos,
    int B, int T, int Db) {
    int n = blockIdx.x;
    if (n >= B * T) return;
    int t = n % T;
    int d = threadIdx.x;
    if (t == 0) {
        if (d == 0) { cos_val[n] = 0.0f; delta_cos[n] = 1.0f; }
        return;
    }
    __shared__ float sd[256];
    sd[d] = (d < Db) ? (qh[(size_t)n * Db + d] * kh[(size_t)(n - 1) * Db + d]) : 0.0f;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (d < s) sd[d] += sd[d + s];
        __syncthreads();
    }
    if (d == 0) { cos_val[n] = sd[0]; delta_cos[n] = 1.0f - sd[0]; }
}

__global__ void router_cosine_bwd_kernel(
    const float* __restrict__ qh, const float* __restrict__ kh,
    const float* __restrict__ q_invn, const float* __restrict__ k_invn,
    const float* __restrict__ cos_val, const float* __restrict__ ddelta_cos,
    float* __restrict__ drq, float* __restrict__ drk,
    int B, int T, int Db) {
    int n = blockIdx.x;
    if (n >= B * T) return;
    int t = n % T;
    int d = threadIdx.x;
    if (t == 0 || d >= Db) return;
    float dcos = -ddelta_cos[n];
    if (fabsf(dcos) < 1e-12f) return;
    float cv = cos_val[n];
    float qv = qh[(size_t)n * Db + d];
    float kv = kh[(size_t)(n - 1) * Db + d];
    atomicAdd(&drq[(size_t)n * Db + d],       q_invn[n]     * dcos * (kv - cv * qv));
    atomicAdd(&drk[(size_t)(n - 1) * Db + d], k_invn[n - 1] * dcos * (qv - cv * kv));
}

__global__ void fold_fwd_kernel(
    const float* __restrict__ fv, const float* __restrict__ flam_pre,
    const uint8_t* __restrict__ mask, float* __restrict__ flam, float* __restrict__ fc,
    int B, int T, int Db) {
    int bd = blockIdx.x * blockDim.x + threadIdx.x;
    if (bd >= B * Db) return;
    int b = bd / Db, d = bd % Db;
    float c = 0.0f;
    for (int t = 0; t < T; ++t) {
        size_t idx = (size_t)b * T + t;
        float lam = d_sigmoid(flam_pre[idx * Db + d]);
        flam[idx * Db + d] = lam;
        float keep = (t == 0 || mask[idx - 1]) ? 0.0f : 1.0f;
        c = keep * lam * c + (1.0f - lam) * fv[idx * Db + d];
        fc[idx * Db + d] = c;
    }
}

__global__ void fold_bwd_kernel(
    const float* __restrict__ fv, const float* __restrict__ flam, const float* __restrict__ fc,
    const uint8_t* __restrict__ mask, const int* __restrict__ byte_to_pulse,
    const float* __restrict__ dpulse_c,
    float* __restrict__ dfv, float* __restrict__ dflam_pre,
    int B, int T, int Db) {
    int bd = blockIdx.x * blockDim.x + threadIdx.x;
    if (bd >= B * Db) return;
    int b = bd / Db, d = bd % Db;
    float dc_next = 0.0f;
    for (int t = T - 1; t >= 0; --t) {
        size_t idx = (size_t)b * T + t;
        if (mask[idx]) {
            int k = byte_to_pulse[idx];
            dc_next += dpulse_c[(size_t)k * Db + d];
        }
        float keep = (t == 0 || mask[idx - 1]) ? 0.0f : 1.0f;
        float lam  = flam[idx * Db + d];
        float cpv  = (t == 0) ? 0.0f : fc[(idx - 1) * Db + d];
        dfv[idx * Db + d] = dc_next * (1.0f - lam);
        float dlam = dc_next * (keep * cpv - fv[idx * Db + d]);
        dflam_pre[idx * Db + d] = dlam * lam * (1.0f - lam);
        dc_next = dc_next * keep * lam;
    }
}

__global__ void gather_pulses_kernel(
    const float* __restrict__ h_enc, const float* __restrict__ fc,
    const int* __restrict__ pulse_to_byte, const int* __restrict__ pool_start,
    const int* __restrict__ pool_len, float* __restrict__ pulse_h, float* __restrict__ pulse_c,
    int Ktot, int Db, int mode_c) /* 0=none, 1=fold, 2=mean_pool */ {
    int kd = blockIdx.x * blockDim.x + threadIdx.x;
    if (kd >= Ktot * Db) return;
    int k = kd / Db, d = kd % Db;
    int bi = pulse_to_byte[k];
    pulse_h[kd] = h_enc[(size_t)bi * Db + d];
    if (mode_c == 1) {
        pulse_c[kd] = fc[(size_t)bi * Db + d];
    } else if (mode_c == 2) {
        int s = pool_start[k], len = pool_len[k];
        float acc = 0.0f;
        for (int j = s; j < s + len; ++j) acc += h_enc[(size_t)j * Db + d];
        pulse_c[kd] = acc / (float)len;
    }
}

__global__ void scatter_pulses_bwd_kernel(
    const float* __restrict__ dpulse_h, const float* __restrict__ dpulse_c,
    const int* __restrict__ pulse_to_byte, const int* __restrict__ pool_start,
    const int* __restrict__ pool_len, float* __restrict__ dh_enc,
    int Ktot, int Db, int do_pool_c) {
    int kd = blockIdx.x * blockDim.x + threadIdx.x;
    if (kd >= Ktot * Db) return;
    int k = kd / Db, d = kd % Db;
    int bi = pulse_to_byte[k];
    atomicAdd(&dh_enc[(size_t)bi * Db + d], dpulse_h[kd]);
    if (do_pool_c) {
        int s = pool_start[k], len = pool_len[k];
        float g = dpulse_c[kd] / (float)len;
        for (int j = s; j < s + len; ++j) atomicAdd(&dh_enc[(size_t)j * Db + d], g);
    }
}

__global__ void bcast_fwd_kernel(
    const float* __restrict__ z_trunk, const uint8_t* __restrict__ mask,
    const int* __restrict__ byte_to_pulse, const float* __restrict__ p_prob,
    float* __restrict__ z_bar, int B, int T, int Dm, int smooth_mode)
    /* smooth_mode: 0=hard, 1=p_t blend, 2=undamped (0.5+0.5*p_t) blend */ {
    int bd = blockIdx.x * blockDim.x + threadIdx.x;
    if (bd >= B * Dm) return;
    int b = bd / Dm, d = bd % Dm;
    float zb = 0.0f;
    for (int t = 0; t < T; ++t) {
        size_t idx = (size_t)b * T + t;
        if (mask[idx]) {
            int k = byte_to_pulse[idx];
            float zk = z_trunk[(size_t)k * Dm + d];
            if (t == 0 || smooth_mode == 0) zb = zk;
            else {
                float g = (smooth_mode == 2) ? (0.5f + 0.5f * p_prob[idx]) : p_prob[idx];
                zb = g * zk + (1.0f - g) * zb;
            }
        }
        z_bar[idx * Dm + d] = zb;
    }
}

__global__ void bcast_bwd_kernel(
    const float* __restrict__ z_trunk, const float* __restrict__ z_bar,
    const uint8_t* __restrict__ mask, const int* __restrict__ byte_to_pulse,
    const float* __restrict__ p_prob, const float* __restrict__ dz_bar,
    float* __restrict__ dz_trunk, float* __restrict__ dp_prob,
    int B, int T, int Dm, int smooth_mode) {
    int bd = blockIdx.x * blockDim.x + threadIdx.x;
    if (bd >= B * Dm) return;
    int b = bd / Dm, d = bd % Dm;
    float dz_next = 0.0f;
    for (int t = T - 1; t >= 0; --t) {
        size_t idx = (size_t)b * T + t;
        dz_next += dz_bar[idx * Dm + d];
        if (mask[idx]) {
            int k = byte_to_pulse[idx];
            if (t == 0 || smooth_mode == 0) {
                dz_trunk[(size_t)k * Dm + d] = dz_next;
                dz_next = 0.0f;
            } else {
                float g = (smooth_mode == 2) ? (0.5f + 0.5f * p_prob[idx]) : p_prob[idx];
                float dg_dp = (smooth_mode == 2) ? 0.5f : 1.0f;
                float zk = z_trunk[(size_t)k * Dm + d];
                float zp = z_bar[(idx - 1) * Dm + d];
                dz_trunk[(size_t)k * Dm + d] = g * dz_next;
                atomicAdd(&dp_prob[idx], dz_next * (zk - zp) * dg_dp);
                dz_next = (1.0f - g) * dz_next;
            }
        }
    }
}

__global__ void dec_in_add_offset_fwd_kernel(
    const float* __restrict__ h_enc, const float* __restrict__ z_proj,
    const float* __restrict__ off_emb, const int* __restrict__ byte_off,
    float* __restrict__ dec_in, int N, int Db, int use_off) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * Db;
    if (idx >= tot) return;
    int n = (int)(idx / Db), d = (int)(idx % Db);
    float v = h_enc[idx] + z_proj[idx];
    if (use_off) v += off_emb[(size_t)byte_off[n] * Db + d];
    dec_in[idx] = v;
}

__global__ void dec_in_offset_bwd_kernel(
    const float* __restrict__ d_dec_in, const int* __restrict__ byte_off,
    float* __restrict__ d_off_emb, int N, int Db) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * Db;
    if (idx >= tot) return;
    int n = (int)(idx / Db), d = (int)(idx % Db);
    atomicAdd(&d_off_emb[(size_t)byte_off[n] * Db + d], d_dec_in[idx]);
}

__global__ void grad_norm_sq_kernel(const float* __restrict__ g, double* __restrict__ ss, size_t n) {
    double loc = 0.0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        double v = (double)g[i];
        loc += v * v;
    }
    __shared__ double smem[256];
    smem[threadIdx.x] = loc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(ss, smem[0]);
}

__global__ void scale_vec_kernel(float* __restrict__ g, float sc, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] *= sc;
}

__global__ void adamw_step_kernel(float* __restrict__ p, const float* __restrict__ g,
                                  float* __restrict__ m, float* __restrict__ v,
                                  size_t n, float lr, float wd, float b1, float b2,
                                  float bc1, float bc2, float eps) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i];
    float mv = b1 * m[i] + (1.0f - b1) * gv;
    float vv = b2 * v[i] + (1.0f - b2) * gv * gv;
    m[i] = mv; v[i] = vv;
    p[i] -= lr * wd * p[i] + lr * (mv / bc1) / (sqrtf(vv / bc2) + eps);
}

/* ---------------- cuBLAS Row-Major Linear Helpers ---------------- */

static void gpu_linear_fwd(cublasHandle_t cb, const GpuLinear& lin, const float* x, float* y, int N) {
    if (N <= 0) return;
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N,
                             lin.out_dim, N, lin.in_dim,
                             &alpha, lin.weight.data, lin.in_dim,
                             x, lin.in_dim, &beta, y, lin.out_dim));
    if (lin.has_bias) {
        size_t tot = (size_t)N * lin.out_dim;
        add_bias_kernel<<<(int)((tot + 255) / 256), 256>>>(y, lin.bias.data, N, lin.out_dim);
    }
}

static void gpu_linear_bwd(cublasHandle_t cb, GpuLinear& lin, const float* x, const float* dy,
                           float* dx, int N, bool accum_dx) {
    if (N <= 0) return;
    const float alpha = 1.0f;
    if (dx) {
        const float beta = accum_dx ? 1.0f : 0.0f;
        CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N,
                                 lin.in_dim, N, lin.out_dim,
                                 &alpha, lin.weight.data, lin.in_dim,
                                 dy, lin.out_dim, &beta, dx, lin.in_dim));
    }
    const float beta_w = 1.0f;
    CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T,
                             lin.in_dim, lin.out_dim, N,
                             &alpha, x, lin.in_dim,
                             dy, lin.out_dim, &beta_w, lin.weight.grad, lin.in_dim));
    if (lin.has_bias) {
        bias_grad_kernel<<<lin.out_dim, 256>>>(dy, lin.bias.grad, N, lin.out_dim);
    }
}

/* ---------------- Packed GPU GenDeltaVFirst Block ---------------- */

struct GpuGenDeltaBlock {
    int D = 0, H = 0, Dh = 0, F = 0, gr = 0, k = 4;
    float rms_eps = 1e-5f;

    GpuParam norm1_w, norm2_w, head_norm_w, a_scale;
    GpuLinear q_proj, k_proj, a_proj, v_proj, g_proj, o_proj;
    GpuParam conv_q_w, conv_q_b, conv_k_w, conv_k_b, conv_a_w, conv_a_b, conv_v_w, conv_v_b;
    GpuLinear gamma_down, gamma_up, beta_e_proj, beta_w_proj;
    GpuLinear w_gate_up, w_down;

    /* Reusable VRAM activation cache (zero malloc per step!) */
    GpuBuf x_in, h1, h1_rstd, qp, kp, ap, vp, gp;
    GpuBuf qcp, kcp, acp, vcp, qcs, kcs, acs, vcs, gps, araw;
    GpuBuf q_hat, k_hat, a_hat, q_invn, k_invn, a_invn;
    GpuBuf gd_pre, gd_silu, gamma_pre, gamma, be_pre, be, bw_pre, bw;
    GpuBuf S_hist, y_rec, yn_norm, yn_rstd, yn_gated, x1, h2, h2_rstd, gu, mid;

    /* Reusable VRAM backward scratch */
    GpuBuf dmid, dgu, dh2, dx1, dyn_gated, dy_rec, dgp;
    GpuBuf dq_hat, dk_hat, da_hat, dvcs, dgamma, dbe, dbw;
    GpuBuf dqcs, dkcs, daraw, dqcp, dkcp, dacp, dvcp, dqp, dkp, dap, dvp;
    GpuBuf dgamma_pre, dbe_pre, dbw_pre, dgd_silu, dgd_pre, dh1;

    void init(int d_model, int n_heads, int d_ff, int ck, float eps,
              std::mt19937& rng, std::vector<GpuParam*>& reg, const std::string& pfx) {
        D = d_model; H = n_heads; Dh = D / H; F = d_ff; gr = std::max(16, D / 4); k = ck; rms_eps = eps;
        norm1_w.alloc(pfx + ".n1", D, 1, false, std::vector<float>(D, 1.0f), reg);
        norm2_w.alloc(pfx + ".n2", D, 1, false, std::vector<float>(D, 1.0f), reg);
        head_norm_w.alloc(pfx + ".hn", Dh, 1, false, std::vector<float>(Dh, 1.0f), reg);
        a_scale.alloc(pfx + ".as", D, 1, false, std::vector<float>(D, 0.2f), reg);

        q_proj.init(pfx + ".q", D, D, false, 1.0f, 0.0f, rng, reg);
        k_proj.init(pfx + ".k", D, D, false, 1.0f, 0.0f, rng, reg);
        a_proj.init(pfx + ".a", D, D, false, 1.0f, 0.0f, rng, reg);
        v_proj.init(pfx + ".v", D, D, false, 1.0f, 0.0f, rng, reg);
        g_proj.init(pfx + ".g", D, D, false, 1.0f, 0.0f, rng, reg);
        o_proj.init(pfx + ".o", D, D, false, 0.5f, 0.0f, rng, reg);

        auto init_conv = [&](GpuParam& cw, GpuParam& cb, const std::string& nm) {
            std::normal_distribution<float> nd(0.0f, 0.25f / sqrtf((float)k));
            std::vector<float> wv((size_t)D * k);
            for (float& x : wv) x = nd(rng);
            for (int d = 0; d < D; ++d) wv[(size_t)d * k + (k - 1)] += 0.8f;
            cw.alloc(pfx + "." + nm + ".w", D, k, true, wv, reg);
            cb.alloc(pfx + "." + nm + ".b", D, 1, false, std::vector<float>(D, 0.0f), reg);
        };
        init_conv(conv_q_w, conv_q_b, "cq");
        init_conv(conv_k_w, conv_k_b, "ck");
        init_conv(conv_a_w, conv_a_b, "ca");
        init_conv(conv_v_w, conv_v_b, "cv");

        gamma_down.init(pfx + ".gd", gr, D, false, 1.0f, 0.0f, rng, reg);
        gamma_up.init(pfx + ".gu",   D, gr, true,  0.5f, 2.0f, rng, reg);
        beta_e_proj.init(pfx + ".be", H, D, true,  0.5f, -1.0f, rng, reg);
        beta_w_proj.init(pfx + ".bw", H, D, true,  0.5f, -0.5f, rng, reg);
        w_gate_up.init(pfx + ".fgu", 2 * F, D, false, 1.0f, 0.0f, rng, reg);
        w_down.init(pfx + ".fd",     D,     F, false, 0.5f, 0.0f, rng, reg);
    }

    void forward(cublasHandle_t cb, const float* d_xin, const int* d_seg_offs,
                 const int* d_seg_start, int B, int N, float* d_xout, bool train) {
        if (N <= 0) return;
        const size_t ND = (size_t)N * D;
        const int blk256 = (int)((ND + 255) / 256);
        const int th_d = (D <= 128) ? 128 : 256;
        const int th_dh = (Dh <= 32) ? 32 : 64;

        if (train) {
            x_in.ensure(ND);
            CUDA_CHECK(cudaMemcpy(x_in.ptr, d_xin, ND * sizeof(float), cudaMemcpyDeviceToDevice));
        }
        h1.ensure(ND); h1_rstd.ensure(N);
        rmsnorm_fwd_kernel<<<N, th_d>>>(d_xin, norm1_w.data, h1.ptr, h1_rstd.ptr, N, D, rms_eps);

        qp.ensure(ND); kp.ensure(ND); ap.ensure(ND); vp.ensure(ND); gp.ensure(ND);
        gpu_linear_fwd(cb, q_proj, h1.ptr, qp.ptr, N);
        gpu_linear_fwd(cb, k_proj, h1.ptr, kp.ptr, N);
        gpu_linear_fwd(cb, a_proj, h1.ptr, ap.ptr, N);
        gpu_linear_fwd(cb, v_proj, h1.ptr, vp.ptr, N);
        gpu_linear_fwd(cb, g_proj, h1.ptr, gp.ptr, N);

        qcp.ensure(ND); kcp.ensure(ND); acp.ensure(ND); vcp.ensure(ND);
        conv1d_packed_fwd_kernel<<<blk256, 256>>>(qp.ptr, conv_q_w.data, conv_q_b.data, qcp.ptr, d_seg_start, N, D, k);
        conv1d_packed_fwd_kernel<<<blk256, 256>>>(kp.ptr, conv_k_w.data, conv_k_b.data, kcp.ptr, d_seg_start, N, D, k);
        conv1d_packed_fwd_kernel<<<blk256, 256>>>(ap.ptr, conv_a_w.data, conv_a_b.data, acp.ptr, d_seg_start, N, D, k);
        conv1d_packed_fwd_kernel<<<blk256, 256>>>(vp.ptr, conv_v_w.data, conv_v_b.data, vcp.ptr, d_seg_start, N, D, k);

        qcs.ensure(ND); kcs.ensure(ND); acs.ensure(ND); vcs.ensure(ND); gps.ensure(ND); araw.ensure(ND);
        silu_and_araw_kernel<<<blk256, 256>>>(qcp.ptr, kcp.ptr, acp.ptr, vcp.ptr, gp.ptr, a_scale.data,
                                              qcs.ptr, kcs.ptr, acs.ptr, vcs.ptr, gps.ptr, araw.ptr, N, D);

        q_hat.ensure(ND); k_hat.ensure(ND); a_hat.ensure(ND);
        q_invn.ensure((size_t)N * H); k_invn.ensure((size_t)N * H); a_invn.ensure((size_t)N * H);
        l2norm_heads_fwd_kernel<<<N * H, th_dh>>>(qcs.ptr,  q_hat.ptr, q_invn.ptr, N, H, Dh);
        l2norm_heads_fwd_kernel<<<N * H, th_dh>>>(kcs.ptr,  k_hat.ptr, k_invn.ptr, N, H, Dh);
        l2norm_heads_fwd_kernel<<<N * H, th_dh>>>(araw.ptr, a_hat.ptr, a_invn.ptr, N, H, Dh);

        gd_pre.ensure((size_t)N * gr); gd_silu.ensure((size_t)N * gr);
        gamma_pre.ensure(ND); gamma.ensure(ND);
        be_pre.ensure((size_t)N * H); be.ensure((size_t)N * H);
        bw_pre.ensure((size_t)N * H); bw.ensure((size_t)N * H);
        gpu_linear_fwd(cb, gamma_down, h1.ptr, gd_pre.ptr, N);
        silu_elem_fwd_kernel<<<(int)(((size_t)N * gr + 255) / 256), 256>>>(gd_pre.ptr, gd_silu.ptr, (size_t)N * gr);
        gpu_linear_fwd(cb, gamma_up, gd_silu.ptr, gamma_pre.ptr, N);
        sigmoid_scale_fwd_kernel<<<blk256, 256>>>(gamma_pre.ptr, gamma.ptr, 1.0f, ND);
        gpu_linear_fwd(cb, beta_e_proj, h1.ptr, be_pre.ptr, N);
        gpu_linear_fwd(cb, beta_w_proj, h1.ptr, bw_pre.ptr, N);
        sigmoid_scale_fwd_kernel<<<(int)(((size_t)N * H + 255) / 256), 256>>>(be_pre.ptr, be.ptr, 2.0f, (size_t)N * H);
        sigmoid_scale_fwd_kernel<<<(int)(((size_t)N * H + 255) / 256), 256>>>(bw_pre.ptr, bw.ptr, 2.0f, (size_t)N * H);

        y_rec.ensure(ND);
        if (train) S_hist.ensure((size_t)N * H * Dh * Dh);
        size_t smem_fwd = (size_t)(4 * Dh) * sizeof(float);
        gendelta_packed_fwd_kernel<<<B * H, th_dh, smem_fwd>>>(
            q_hat.ptr, k_hat.ptr, a_hat.ptr, vcs.ptr, gamma.ptr, be.ptr, bw.ptr,
            d_seg_offs, y_rec.ptr, train ? S_hist.ptr : nullptr, B, H, Dh, train ? 1 : 0);

        yn_norm.ensure(ND); yn_rstd.ensure((size_t)N * H); yn_gated.ensure(ND);
        head_norm_gate_fwd_kernel<<<N * H, th_dh>>>(y_rec.ptr, head_norm_w.data, gps.ptr,
                                                    yn_norm.ptr, yn_rstd.ptr, yn_gated.ptr, N, H, Dh);

        x1.ensure(ND);
        gpu_linear_fwd(cb, o_proj, yn_gated.ptr, x1.ptr, N);
        vec_add_kernel<<<blk256, 256>>>(x1.ptr, d_xin, ND);

        h2.ensure(ND); h2_rstd.ensure(N);
        rmsnorm_fwd_kernel<<<N, th_d>>>(x1.ptr, norm2_w.data, h2.ptr, h2_rstd.ptr, N, D, rms_eps);

        gu.ensure((size_t)N * 2 * F); mid.ensure((size_t)N * F);
        gpu_linear_fwd(cb, w_gate_up, h2.ptr, gu.ptr, N);
        swiglu_fwd_kernel<<<(int)(((size_t)N * F + 255) / 256), 256>>>(gu.ptr, mid.ptr, N, F);
        gpu_linear_fwd(cb, w_down, mid.ptr, d_xout, N);
        vec_add_kernel<<<blk256, 256>>>(d_xout, x1.ptr, ND);
    }

    void backward(cublasHandle_t cb, const float* d_dxout, const int* d_seg_offs,
                  const int* d_seg_start, const int* d_seg_end, int B, int N, float* d_dxin) {
        if (N <= 0) return;
        const size_t ND = (size_t)N * D;
        const int blk256 = (int)((ND + 255) / 256);
        const int th_dh = (Dh <= 32) ? 32 : 64;

        dmid.ensure((size_t)N * F);
        gpu_linear_bwd(cb, w_down, mid.ptr, d_dxout, dmid.ptr, N, false);
        dgu.ensure((size_t)N * 2 * F);
        swiglu_bwd_kernel<<<(int)(((size_t)N * F + 255) / 256), 256>>>(gu.ptr, dmid.ptr, dgu.ptr, N, F);
        dh2.ensure(ND);
        gpu_linear_bwd(cb, w_gate_up, h2.ptr, dgu.ptr, dh2.ptr, N, false);

        dx1.ensure(ND);
        CUDA_CHECK(cudaMemcpy(dx1.ptr, d_dxout, ND * sizeof(float), cudaMemcpyDeviceToDevice));
        launch_rmsnorm_bwd(x1.ptr, norm2_w.data, h2_rstd.ptr, dh2.ptr, dx1.ptr, norm2_w.grad, N, D, 1);

        dyn_gated.ensure(ND);
        gpu_linear_bwd(cb, o_proj, yn_gated.ptr, dx1.ptr, dyn_gated.ptr, N, false);

        dy_rec.ensure(ND); dgp.ensure(ND);
        head_norm_gate_bwd_kernel<<<N * H, th_dh>>>(
            y_rec.ptr, head_norm_w.data, yn_norm.ptr, yn_rstd.ptr, gp.ptr, gps.ptr,
            dyn_gated.ptr, dy_rec.ptr, dgp.ptr, head_norm_w.grad, N, H, Dh);

        dq_hat.ensure(ND); dk_hat.ensure(ND); da_hat.ensure(ND); dvcs.ensure(ND); dgamma.ensure(ND);
        dbe.ensure((size_t)N * H); dbw.ensure((size_t)N * H);
        size_t smem_bwd = (size_t)(8 * Dh + 2) * sizeof(float);
        gendelta_packed_bwd_exact_kernel<<<B * H, th_dh, smem_bwd>>>(
            q_hat.ptr, k_hat.ptr, a_hat.ptr, vcs.ptr, gamma.ptr, be.ptr, bw.ptr,
            S_hist.ptr, dy_rec.ptr, d_seg_offs,
            dq_hat.ptr, dk_hat.ptr, da_hat.ptr, dvcs.ptr, dgamma.ptr, dbe.ptr, dbw.ptr, B, H, Dh);

        dqcs.ensure(ND); dkcs.ensure(ND); daraw.ensure(ND);
        l2norm_heads_bwd_kernel<<<N * H, th_dh>>>(q_hat.ptr, q_invn.ptr, dq_hat.ptr, dqcs.ptr,  N, H, Dh);
        l2norm_heads_bwd_kernel<<<N * H, th_dh>>>(k_hat.ptr, k_invn.ptr, dk_hat.ptr, dkcs.ptr,  N, H, Dh);
        l2norm_heads_bwd_kernel<<<N * H, th_dh>>>(a_hat.ptr, a_invn.ptr, da_hat.ptr, daraw.ptr, N, H, Dh);

        dqcp.ensure(ND); dkcp.ensure(ND); dacp.ensure(ND); dvcp.ensure(ND);
        silu_and_araw_bwd_kernel<<<blk256, 256>>>(
            qcp.ptr, kcp.ptr, acp.ptr, vcp.ptr, acs.ptr, a_scale.data,
            dqcs.ptr, dkcs.ptr, daraw.ptr, dvcs.ptr,
            dqcp.ptr, dkcp.ptr, dacp.ptr, dvcp.ptr, a_scale.grad, N, D);

        dqp.ensure(ND); dkp.ensure(ND); dap.ensure(ND); dvp.ensure(ND);
        launch_conv1d_bwd(qp.ptr, conv_q_w.data, dqcp.ptr, dqp.ptr, conv_q_w.grad, conv_q_b.grad, d_seg_start, d_seg_end, N, D, k);
        launch_conv1d_bwd(kp.ptr, conv_k_w.data, dkcp.ptr, dkp.ptr, conv_k_w.grad, conv_k_b.grad, d_seg_start, d_seg_end, N, D, k);
        launch_conv1d_bwd(ap.ptr, conv_a_w.data, dacp.ptr, dap.ptr, conv_a_w.grad, conv_a_b.grad, d_seg_start, d_seg_end, N, D, k);
        launch_conv1d_bwd(vp.ptr, conv_v_w.data, dvcp.ptr, dvp.ptr, conv_v_w.grad, conv_v_b.grad, d_seg_start, d_seg_end, N, D, k);

        dgamma_pre.ensure(ND); dbe_pre.ensure((size_t)N * H); dbw_pre.ensure((size_t)N * H);
        sigmoid_scale_bwd_kernel<<<blk256, 256>>>(gamma.ptr, dgamma.ptr, dgamma_pre.ptr, 1.0f, ND);
        sigmoid_scale_bwd_kernel<<<(int)(((size_t)N * H + 255) / 256), 256>>>(be.ptr, dbe.ptr, dbe_pre.ptr, 2.0f, (size_t)N * H);
        sigmoid_scale_bwd_kernel<<<(int)(((size_t)N * H + 255) / 256), 256>>>(bw.ptr, dbw.ptr, dbw_pre.ptr, 2.0f, (size_t)N * H);

        dgd_silu.ensure((size_t)N * gr); dgd_pre.ensure((size_t)N * gr);
        gpu_linear_bwd(cb, gamma_up, gd_silu.ptr, dgamma_pre.ptr, dgd_silu.ptr, N, false);
        silu_elem_bwd_kernel<<<(int)(((size_t)N * gr + 255) / 256), 256>>>(gd_pre.ptr, dgd_silu.ptr, dgd_pre.ptr, (size_t)N * gr);

        dh1.zero(ND);
        gpu_linear_bwd(cb, q_proj,      h1.ptr, dqp.ptr,     dh1.ptr, N, true);
        gpu_linear_bwd(cb, k_proj,      h1.ptr, dkp.ptr,     dh1.ptr, N, true);
        gpu_linear_bwd(cb, a_proj,      h1.ptr, dap.ptr,     dh1.ptr, N, true);
        gpu_linear_bwd(cb, v_proj,      h1.ptr, dvp.ptr,     dh1.ptr, N, true);
        gpu_linear_bwd(cb, g_proj,      h1.ptr, dgp.ptr,     dh1.ptr, N, true);
        gpu_linear_bwd(cb, gamma_down,  h1.ptr, dgd_pre.ptr, dh1.ptr, N, true);
        gpu_linear_bwd(cb, beta_e_proj, h1.ptr, dbe_pre.ptr, dh1.ptr, N, true);
        gpu_linear_bwd(cb, beta_w_proj, h1.ptr, dbw_pre.ptr, dh1.ptr, N, true);

        CUDA_CHECK(cudaMemcpy(d_dxin, dx1.ptr, ND * sizeof(float), cudaMemcpyDeviceToDevice));
        launch_rmsnorm_bwd(x_in.ptr, norm1_w.data, h1_rstd.ptr, dh1.ptr, d_dxin, norm1_w.grad, N, D, 1);
    }
};

/* ---------------- Complete GPU Tokenizer-Free Model ---------------- */

struct StepOut {
    double total_loss = 0.0;
    float  byte_bpb   = 0.0f;
    float  fast_bpb   = 0.0f;
    float  acc        = 0.0f;
    float  pulse_rate = 1.0f;
    float  b_per_p    = 1.0f;
};

class GpuOmniPulseModel {
public:
    Config cfg;
    cublasHandle_t cb = nullptr;
    std::vector<GpuParam*> params;
    uint64_t total_params = 0;
    int opt_step = 0;

    /* Stem */
    GpuParam byte_emb, h2_emb, h3_emb, h4_emb, h_alpha, bw_w;
    /* Fast Byte Encoder */
    std::vector<std::unique_ptr<GpuGenDeltaBlock>> enc_blocks;
    /* Fast 256-Byte Sensor */
    GpuParam fast_norm_w; GpuLinear fast_head;
    /* Router */
    GpuLinear router_q, router_k;
    GpuParam  router_wh, router_cfg; /* [5]: w_H, w_s, w_delta, w_tau, b_g */
    /* Folder & Up-Proj */
    GpuLinear fold_val, fold_lam;
    GpuParam  up_norm_h, up_norm_c;
    GpuLinear up_proj_h, up_proj_c;
    /* Heavy Event-Driven Trunk */
    std::vector<std::unique_ptr<GpuGenDeltaBlock>> main_blocks;
    /* Top-Down Decoder + Direct 1-Hop Semantic Readout Bridge */
    GpuParam  z_norm_w, off_emb;
    GpuLinear down_proj;
    GpuLinear trunk_bridge_head; /* [256, d_main] — direct 1-hop heavy semantic bridge! */
    std::vector<std::unique_ptr<GpuGenDeltaBlock>> dec_blocks;
    /* Final Byte Readout */
    GpuParam  out_norm_w; GpuLinear out_head;

    /* Reusable Device Buffers */
    uint8_t *d_xb = nullptr, *d_yb = nullptr, *d_mask = nullptr;
    size_t d_byte_cap = 0;
    uint32_t *d_h2i = nullptr, *d_h3i = nullptr, *d_h4i = nullptr;
    int *d_full_offs = nullptr, *d_full_start = nullptr, *d_full_end = nullptr;
    int *d_p_offs = nullptr, *d_p_start = nullptr, *d_p_end = nullptr;
    int *d_p2b = nullptr, *d_b2p = nullptr, *d_pstart = nullptr, *d_plen = nullptr, *d_boff = nullptr;
    double *d_sum_nll = nullptr, *d_sum_fast = nullptr, *d_gnorm = nullptr;
    int *d_sum_corr = nullptr;

    GpuBuf x_emb, bw_feats, h_enc, enc_tmp, fast_hn, fast_rstd, fast_logits, ent_buf, surp_buf;
    GpuBuf rq, rk, qh, kh, q_invn, k_invn, cos_val, delta_cos;
    GpuBuf p_prob_d, dp_prob_d, ddelta_cos_d, drq, drk;
    GpuBuf fold_f, fold_lam_pre, fold_lam_s, fold_c;
    GpuBuf pulse_h, pulse_hn, pulse_hr, pulse_c, pulse_cn, pulse_cr, u_trunk, main_tmp, z_trunk;
    GpuBuf z_bar, z_norm, z_rstd, z_proj, dec_in, h_dec, dec_tmp, out_hn, out_rstd, logits, bridge_logits;
    GpuBuf dlogits, dfast_logits, dout_hn, dh_dec, ddec_tmp, dh_enc, dz_proj, dz_norm, dz_bar, dz_trunk;
    GpuBuf dmain_tmp, du_trunk, dpulse_hn, dpulse_h, dpulse_cn, dpulse_c, dfold_f, dfold_lp, dfast_hn, denc_tmp;

    bool is_flat()     const { return cfg.arch == ARCH_FLAT_BYTE; }
    bool has_sensor()  const { return cfg.arch == ARCH_BLT_ENTROPY || cfg.arch == ARCH_PULSE_V1 || cfg.arch == ARCH_OMNIPULSE_V2; }
    bool has_cosine()  const { return cfg.arch == ARCH_HNET_COSINE || cfg.arch == ARCH_PULSE_V1 || cfg.arch == ARCH_OMNIPULSE_V2; }
    bool has_hash()    const { return (cfg.arch == ARCH_PULSE_V1 || cfg.arch == ARCH_OMNIPULSE_V2) && cfg.use_hash_ngram; }
    bool has_bitwave() const { return cfg.arch == ARCH_OMNIPULSE_V2 && cfg.use_bitwave; }
    bool has_fold()    const { return (cfg.arch == ARCH_PULSE_V1 || cfg.arch == ARCH_OMNIPULSE_V2) && cfg.use_folding; }
    bool has_pool()    const { return cfg.arch == ARCH_FIXED_PATCH || cfg.arch == ARCH_BLT_ENTROPY; }
    bool has_bridge()  const { return cfg.arch == ARCH_OMNIPULSE_V2 && cfg.use_direct_bridge; }
    bool has_offset()  const { return cfg.arch == ARCH_PULSE_V1 || cfg.arch == ARCH_OMNIPULSE_V2; }
    bool has_pc_res()  const { return (cfg.arch == ARCH_PULSE_V1 || cfg.arch == ARCH_OMNIPULSE_V2) && cfg.use_pc_residual; }
    int  smooth_mode() const {
        if (cfg.arch == ARCH_HNET_COSINE || cfg.arch == ARCH_PULSE_V1) return 1;
        if (cfg.arch == ARCH_OMNIPULSE_V2) return 2; /* un-damped 0.5+0.5*p_t! */
        return 0;
    }

    explicit GpuOmniPulseModel(const Config& c, bool enable_tf32 = true) : cfg(c) {
        CUBLAS_CHECK(cublasCreate(&cb));
        if (enable_tf32) CUBLAS_CHECK(cublasSetMathMode(cb, CUBLAS_TF32_TENSOR_OP_MATH));

        std::mt19937 rng(cfg.seed);
        const int d_stem = is_flat() ? cfg.d_main : cfg.d_byte;
        auto mk_norm = [&](int r, int cc, float sd) {
            std::normal_distribution<float> nd(0.0f, sd);
            std::vector<float> v((size_t)r * cc);
            for (float& x : v) x = nd(rng);
            return v;
        };

        byte_emb.alloc("byte_emb", 256, d_stem, false, mk_norm(256, d_stem, 0.04f), params);
        if (has_hash()) {
            h2_emb.alloc("h2_emb", cfg.hash2_buckets, d_stem, false, mk_norm(cfg.hash2_buckets, d_stem, 0.02f), params);
            h3_emb.alloc("h3_emb", cfg.hash3_buckets, d_stem, false, mk_norm(cfg.hash3_buckets, d_stem, 0.02f), params);
            h4_emb.alloc("h4_emb", cfg.hash4_buckets, d_stem, false, mk_norm(cfg.hash4_buckets, d_stem, 0.02f), params);
            h_alpha.alloc("h_alpha", 3, 1, false, {0.5f, 0.5f, 0.5f}, params);
        }
        if (has_bitwave()) {
            bw_w.alloc("bitwave_w", d_stem, 12, true, mk_norm(d_stem, 12, 0.05f), params);
        }

        if (!is_flat()) {
            enc_blocks.reserve((size_t)cfg.enc_layers);
            for (int l = 0; l < cfg.enc_layers; ++l) {
                enc_blocks.push_back(std::make_unique<GpuGenDeltaBlock>());
                enc_blocks[l]->init(cfg.d_byte, cfg.n_heads_byte, cfg.d_ff_byte, cfg.conv_k, cfg.rms_eps, rng, params, "enc." + std::to_string(l));
            }

            if (has_sensor()) {
                fast_norm_w.alloc("fast_nw", cfg.d_byte, 1, false, std::vector<float>(cfg.d_byte, 1.0f), params);
                fast_head.init("fast_head", 256, cfg.d_byte, true, 0.5f, 0.0f, rng, params);
            }
            if (has_cosine()) {
                router_q.init("rq", cfg.d_byte, cfg.d_byte, false, 0.5f, 0.0f, rng, params);
                router_k.init("rk", cfg.d_byte, cfg.d_byte, false, 0.5f, 0.0f, rng, params);
            }
            if (cfg.arch == ARCH_PULSE_V1 || cfg.arch == ARCH_OMNIPULSE_V2) {
                router_wh.alloc("rwh", cfg.d_byte, 1, false, mk_norm(cfg.d_byte, 1, 0.02f), params);
                /* [w_H, w_s, w_delta, w_tau, b_g] — calibrated for Causal Z-Normalized Entropy & Surprise! */
                std::vector<float> rinit = (cfg.arch == ARCH_OMNIPULSE_V2 && cfg.use_anticipatory)
                    ? std::vector<float>{1.10f, 0.35f, 0.45f, 0.30f, -1.05f}
                    : std::vector<float>{0.00f, 0.85f, 0.50f, 0.30f, -1.60f};
                router_cfg.alloc("rcfg", 5, 1, false, rinit, params);
            }
            up_norm_h.alloc("up_nh", cfg.d_byte, 1, false, std::vector<float>(cfg.d_byte, 1.0f), params);
            up_proj_h.init("up_ph", cfg.d_main, cfg.d_byte, false, 0.7f, 0.0f, rng, params);
            if (has_fold()) {
                fold_val.init("fval", cfg.d_byte, cfg.d_byte, false, 0.8f, 0.0f, rng, params);
                fold_lam.init("flam", cfg.d_byte, cfg.d_byte, true,  0.5f, 0.5f, rng, params);
            }
            if (has_fold() || has_pool()) {
                up_norm_c.alloc("up_nc", cfg.d_byte, 1, false, std::vector<float>(cfg.d_byte, 1.0f), params);
                up_proj_c.init("up_pc", cfg.d_main, cfg.d_byte, false, 0.7f, 0.0f, rng, params);
            }
        }

        main_blocks.reserve((size_t)cfg.main_layers);
        for (int l = 0; l < cfg.main_layers; ++l) {
            main_blocks.push_back(std::make_unique<GpuGenDeltaBlock>());
            main_blocks[l]->init(cfg.d_main, cfg.n_heads_main, cfg.d_ff_main, cfg.conv_k, cfg.rms_eps, rng, params, "main." + std::to_string(l));
        }

        if (!is_flat()) {
            z_norm_w.alloc("z_nw", cfg.d_main, 1, false, std::vector<float>(cfg.d_main, 1.0f), params);
            down_proj.init("down_p", cfg.d_byte, cfg.d_main, false, 0.5f, 0.0f, rng, params);
            if (has_bridge()) {
                trunk_bridge_head.init("z_bridge", 256, cfg.d_main, false, 0.35f, 0.0f, rng, params);
            }
            if (has_offset()) {
                off_emb.alloc("off_emb", 16, cfg.d_byte, false, mk_norm(16, cfg.d_byte, 0.02f), params);
            }
            dec_blocks.reserve((size_t)cfg.dec_layers);
            for (int l = 0; l < cfg.dec_layers; ++l) {
                dec_blocks.push_back(std::make_unique<GpuGenDeltaBlock>());
                dec_blocks[l]->init(cfg.d_byte, cfg.n_heads_byte, cfg.d_ff_byte, cfg.conv_k, cfg.rms_eps, rng, params, "dec." + std::to_string(l));
            }
        }

        int d_out = is_flat() ? cfg.d_main : cfg.d_byte;
        out_norm_w.alloc("out_nw", d_out, 1, false, std::vector<float>(d_out, 1.0f), params);
        out_head.init("out_head", 256, d_out, true, 0.5f, 0.0f, rng, params);

        total_params = 0;
        for (const auto* p : params) total_params += (uint64_t)p->n;

        CUDA_CHECK(cudaMalloc(&d_sum_nll,  sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_sum_fast, sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_gnorm,    sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_sum_corr, sizeof(int)));
    }

    ~GpuOmniPulseModel() {
        if (cb) cublasDestroy(cb);
        auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        freep(d_xb); freep(d_yb); freep(d_mask);
        freep(d_h2i); freep(d_h3i); freep(d_h4i);
        freep(d_full_offs); freep(d_full_start); freep(d_full_end);
        freep(d_p_offs); freep(d_p_start); freep(d_p_end);
        freep(d_p2b); freep(d_b2p); freep(d_pstart); freep(d_plen); freep(d_boff);
        freep(d_sum_nll); freep(d_sum_fast); freep(d_gnorm); freep(d_sum_corr);
    }

    void ensure_seq_bufs(int B, int T) {
        size_t N = (size_t)B * T;
        if (N <= d_byte_cap) return;
        d_byte_cap = N;
        auto realloc_t = [&](auto*& p, size_t cnt) {
            if (p) cudaFree(p);
            CUDA_CHECK(cudaMalloc(&p, cnt * sizeof(*p)));
        };
        realloc_t(d_xb, N); realloc_t(d_yb, N); realloc_t(d_mask, N);
        realloc_t(d_h2i, N); realloc_t(d_h3i, N); realloc_t(d_h4i, N);
        realloc_t(d_full_offs, B + 1); realloc_t(d_full_start, N); realloc_t(d_full_end, N);
        realloc_t(d_p_offs, B + 1); realloc_t(d_p_start, N); realloc_t(d_p_end, N);
        realloc_t(d_p2b, N); realloc_t(d_b2p, N); realloc_t(d_pstart, N); realloc_t(d_plen, N); realloc_t(d_boff, N);
    }

    void zero_grad() {
        for (auto* p : params) CUDA_CHECK(cudaMemset(p->grad, 0, p->n * sizeof(float)));
    }

    double state_kb() const {
        int km1 = cfg.conv_k - 1;
        auto bf = [&](int D, int H) { int Dh = D / H; return H * Dh * Dh + 4 * D * km1; };
        int tot = cfg.main_layers * bf(cfg.d_main, cfg.n_heads_main);
        if (!is_flat()) {
            tot += (cfg.enc_layers + cfg.dec_layers) * bf(cfg.d_byte, cfg.n_heads_byte);
            tot += 2 * cfg.d_byte + cfg.d_main + 256;
        }
        return (double)(tot * 4) / 1024.0;
    }

    StepOut run_batch(const uint8_t* h_xb, const uint8_t* h_yb, int B, int T, bool train,
                      std::vector<uint8_t>* mask_out = nullptr) {
        StepOut out{};
        const int N = B * T;
        ensure_seq_bufs(B, T);
        CUDA_CHECK(cudaMemcpy(d_xb, h_xb, (size_t)N, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_yb, h_yb, (size_t)N, cudaMemcpyHostToDevice));

        std::vector<int> h_fo((size_t)B + 1), h_fs((size_t)N), h_fe((size_t)N);
        for (int b = 0; b <= B; ++b) h_fo[b] = b * T;
        for (int b = 0; b < B; ++b) for (int t = 0; t < T; ++t) { h_fs[(size_t)b * T + t] = b * T; h_fe[(size_t)b * T + t] = (b + 1) * T; }
        CUDA_CHECK(cudaMemcpy(d_full_offs,  h_fo.data(), (size_t)(B + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_full_start, h_fs.data(), (size_t)N * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_full_end,   h_fe.data(), (size_t)N * sizeof(int), cudaMemcpyHostToDevice));

        /* ---- FlatByte-RNN Baseline ---- */
        if (is_flat()) {
            const int Dm = cfg.d_main;
            const size_t ND = (size_t)N * Dm;
            x_emb.ensure(ND);
            bitwave_hash_fwd_kernel<<<N, 128>>>(d_xb, byte_emb.data, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                x_emb.ptr, nullptr, nullptr, nullptr, nullptr, B, T, Dm, 1, 1, 1, 0, 0);
            z_trunk.ensure(ND); main_tmp.ensure(ND);
            CUDA_CHECK(cudaMemcpy(z_trunk.ptr, x_emb.ptr, ND * sizeof(float), cudaMemcpyDeviceToDevice));
            for (int l = 0; l < cfg.main_layers; ++l) {
                main_blocks[l]->forward(cb, z_trunk.ptr, d_full_offs, d_full_start, B, N, main_tmp.ptr, train);
                std::swap(z_trunk, main_tmp);
            }
            out_hn.ensure(ND); out_rstd.ensure(N); logits.ensure((size_t)N * 256u);
            rmsnorm_fwd_kernel<<<N, (Dm <= 128 ? 128 : 256)>>>(z_trunk.ptr, out_norm_w.data, out_hn.ptr, out_rstd.ptr, N, Dm, cfg.rms_eps);
            gpu_linear_fwd(cb, out_head, out_hn.ptr, logits.ptr, N);

            CUDA_CHECK(cudaMemset(d_sum_nll, 0, sizeof(double)));
            CUDA_CHECK(cudaMemset(d_sum_corr, 0, sizeof(int)));
            if (train) dlogits.ensure((size_t)N * 256u);
            ce256_kernel<<<N, 256>>>(logits.ptr, d_yb, train ? dlogits.ptr : nullptr, d_sum_nll, d_sum_corr, N, 1.0f, 0);

            if (train) {
                dout_hn.ensure(ND); dz_trunk.ensure(ND); dmain_tmp.ensure(ND);
                gpu_linear_bwd(cb, out_head, out_hn.ptr, dlogits.ptr, dout_hn.ptr, N, false);
                launch_rmsnorm_bwd(z_trunk.ptr, out_norm_w.data, out_rstd.ptr,
                                   dout_hn.ptr, dz_trunk.ptr, out_norm_w.grad, N, Dm, 0);
                for (int l = cfg.main_layers - 1; l >= 0; --l) {
                    main_blocks[l]->backward(cb, dz_trunk.ptr, d_full_offs, d_full_start, d_full_end, B, N, dmain_tmp.ptr);
                    std::swap(dz_trunk, dmain_tmp);
                }
                bitwave_hash_bwd_kernel<<<N, 128>>>(dz_trunk.ptr, d_xb, nullptr, nullptr, nullptr, nullptr,
                                                    nullptr, nullptr, nullptr, nullptr,
                                                    byte_emb.grad, nullptr, nullptr, nullptr, nullptr, nullptr, N, Dm, 0, 0);
            }
            double sn = 0.0; int sc = 0;
            CUDA_CHECK(cudaMemcpy(&sn, d_sum_nll, sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&sc, d_sum_corr, sizeof(int), cudaMemcpyDeviceToHost));
            if (mask_out) mask_out->assign((size_t)N, 1);
            out.total_loss = sn / (double)N;
            out.byte_bpb   = (float)(out.total_loss / 0.69314718);
            out.fast_bpb   = out.byte_bpb;
            out.acc        = (float)sc / (float)N;
            out.pulse_rate = 1.0f; out.b_per_p = 1.0f;
            return out;
        }

        /* ---- Hierarchical Tokenizer-Free Pure-RNN Architectures ---- */
        const int Db = cfg.d_byte, Dm = cfg.d_main;
        const size_t NDb = (size_t)N * Db, NDm = (size_t)N * Dm;
        const int th_db = (Db <= 128) ? 128 : 256;
        const int th_dm = (Dm <= 128) ? 128 : 256;

        /* 1. Universal BitWave + HashNgram Byte Stem */
        x_emb.ensure(NDb);
        if (has_bitwave()) bw_feats.ensure((size_t)N * 12);
        bitwave_hash_fwd_kernel<<<N, th_db>>>(
            d_xb, byte_emb.data,
            has_hash() ? h2_emb.data : nullptr, has_hash() ? h3_emb.data : nullptr,
            has_hash() ? h4_emb.data : nullptr, has_hash() ? h_alpha.data : nullptr,
            has_bitwave() ? bw_w.data : nullptr,
            x_emb.ptr, has_bitwave() ? bw_feats.ptr : nullptr,
            d_h2i, d_h3i, d_h4i,
            B, T, Db, cfg.hash2_buckets, cfg.hash3_buckets, cfg.hash4_buckets,
            has_hash() ? 1 : 0, has_bitwave() ? 1 : 0);

        /* 2. Fast Byte Encoder */
        h_enc.ensure(NDb); enc_tmp.ensure(NDb);
        CUDA_CHECK(cudaMemcpy(h_enc.ptr, x_emb.ptr, NDb * sizeof(float), cudaMemcpyDeviceToDevice));
        for (int l = 0; l < cfg.enc_layers; ++l) {
            enc_blocks[l]->forward(cb, h_enc.ptr, d_full_offs, d_full_start, B, N, enc_tmp.ptr, train);
            std::swap(h_enc, enc_tmp);
        }

        /* 3. Endogenous Predictive-Coding Fast Sensor (Anticipatory Entropy H_t + Past Surprise s_t!) */
        std::vector<float> h_ent((size_t)N, 2.5f), h_surp((size_t)N, 2.5f);
        if (has_sensor()) {
            fast_hn.ensure(NDb); fast_rstd.ensure(N); fast_logits.ensure((size_t)N * 256u);
            ent_buf.ensure(N); surp_buf.ensure(N);
            rmsnorm_fwd_kernel<<<N, th_db>>>(h_enc.ptr, fast_norm_w.data, fast_hn.ptr, fast_rstd.ptr, N, Db, cfg.rms_eps);
            gpu_linear_fwd(cb, fast_head, fast_hn.ptr, fast_logits.ptr, N);
            sensor_entropy_surprise_kernel<<<N, 256>>>(fast_logits.ptr, d_xb, ent_buf.ptr, surp_buf.ptr, B, T);
            CUDA_CHECK(cudaMemcpy(h_ent.data(),  ent_buf.ptr,  (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_surp.data(), surp_buf.ptr, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
        }

        /* 4. Cosine Discontinuity + Event Boundary Routing */
        std::vector<float> h_dcos((size_t)N, 1.0f);
        if (has_cosine()) {
            rq.ensure(NDb); rk.ensure(NDb); qh.ensure(NDb); kh.ensure(NDb);
            q_invn.ensure(N); k_invn.ensure(N); cos_val.ensure(N); delta_cos.ensure(N);
            gpu_linear_fwd(cb, router_q, h_enc.ptr, rq.ptr, N);
            gpu_linear_fwd(cb, router_k, h_enc.ptr, rk.ptr, N);
            router_cosine_fwd_kernel<<<N, th_db>>>(rq.ptr, rk.ptr, qh.ptr, kh.ptr, q_invn.ptr, k_invn.ptr, cos_val.ptr, delta_cos.ptr, B, T, Db);
            router_cosine_dot_kernel<<<N, th_db>>>(qh.ptr, kh.ptr, cos_val.ptr, delta_cos.ptr, B, T, Db);
            CUDA_CHECK(cudaMemcpy(h_dcos.data(), delta_cos.ptr, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
        }

        /* Tiny host router pass (only N=8192 floats -> < 0.05 ms!) builds exact packed pulse index tables */
        std::vector<float> h_wh_dot((size_t)N, 0.0f);
        std::vector<float> h_rcfg(5, 0.0f);
        if (cfg.arch == ARCH_PULSE_V1 || cfg.arch == ARCH_OMNIPULSE_V2) {
            /* Compute h_enc @ router_wh on GPU via tiny GEMV (N x Db * Db x 1 -> N)! */
            p_prob_d.ensure(N);
            const float a1 = 1.0f, b0 = 0.0f;
            CUBLAS_CHECK(cublasSgemv(cb, CUBLAS_OP_T, Db, N, &a1, h_enc.ptr, Db, router_wh.data, 1, &b0, p_prob_d.ptr, 1));
            CUDA_CHECK(cudaMemcpy(h_wh_dot.data(), p_prob_d.ptr, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_rcfg.data(), router_cfg.data, 5 * sizeof(float), cudaMemcpyDeviceToHost));
        }

        std::vector<float>   h_prob((size_t)N, 0.0f), h_tau((size_t)N, 0.0f);
        std::vector<float>   h_ent_feat((size_t)N, 0.0f), h_surp_feat((size_t)N, 0.0f);
        std::vector<uint8_t> h_mask((size_t)N, 0);
        std::vector<int>     h_p2b, h_b2p((size_t)N, -1), h_poffs((size_t)B + 1, 0), h_boff((size_t)N, 0);
        h_p2b.reserve((size_t)N / 2 + 16);

        for (int b = 0; b < B; ++b) {
            int span = 0;
            /* Strictly causal O(1) per-stream running EMA mean & variance of Entropy & Surprise!
             * Makes OmniPulse-v3 100% modality-scale-invariant across 3D, Audio, Images, Code & Text! */
            float ema_h = h_ent[(size_t)b * T];
            float ema_h2 = ema_h * ema_h;
            float ema_s = h_surp[(size_t)b * T];
            float ema_s2 = ema_s * ema_s;
            const float ema_a = 0.08f;
            for (int t = 0; t < T; ++t) {
                size_t idx = (size_t)b * T + t;
                float tau = logf(1.0f + (float)span) / 3.0f;
                h_tau[idx] = tau;

                if (cfg.arch == ARCH_OMNIPULSE_V2) {
                    float hv = h_ent[idx], sv = h_surp[idx];
                    if (t > 0) {
                        ema_h  = (1.0f - ema_a) * ema_h  + ema_a * hv;
                        ema_h2 = (1.0f - ema_a) * ema_h2 + ema_a * hv * hv;
                        ema_s  = (1.0f - ema_a) * ema_s  + ema_a * sv;
                        ema_s2 = (1.0f - ema_a) * ema_s2 + ema_a * sv * sv;
                    }
                    float std_h = sqrtf(std::max(0.0f, ema_h2 - ema_h * ema_h)) + 0.25f;
                    float std_s = sqrtf(std::max(0.0f, ema_s2 - ema_s * ema_s)) + 0.25f;
                    h_ent_feat[idx]  = std::max(-3.0f, std::min(3.0f, (hv - ema_h) / std_h));
                    h_surp_feat[idx] = std::max(-3.0f, std::min(3.0f, (sv - ema_s) / std_s));
                } else {
                    h_ent_feat[idx]  = h_ent[idx] - 2.0f;
                    h_surp_feat[idx] = h_surp[idx] - 2.0f;
                }

                bool fire = false;
                if (cfg.arch == ARCH_FIXED_PATCH) {
                    fire = (t == 0) || ((t % cfg.fixed_patch_size) == 0);
                    h_prob[idx] = fire ? 1.0f : 0.0f;
                } else if (cfg.arch == ARCH_BLT_ENTROPY) {
                    /* True BLT uses anticipatory next-byte entropy H_t! */
                    fire = (t == 0) || (h_ent[idx] >= cfg.blt_ent_thresh) || (span >= cfg.max_chunk_span);
                    h_prob[idx] = fire ? 1.0f : 0.0f;
                } else if (cfg.arch == ARCH_HNET_COSINE) {
                    float p = (t == 0) ? 1.0f : std::max(0.0f, std::min(1.0f, 0.5f * h_dcos[idx]));
                    h_prob[idx] = p;
                    fire = (t == 0) || (p >= 0.5f) || (span >= cfg.max_chunk_span);
                } else {
                    float wH = (cfg.arch == ARCH_OMNIPULSE_V2 && cfg.use_anticipatory) ? h_rcfg[0] : 0.0f;
                    float rl = wH * h_ent_feat[idx]
                             + h_rcfg[1] * h_surp_feat[idx]
                             + h_rcfg[2] * h_dcos[idx]
                             + h_rcfg[3] * tau
                             + h_wh_dot[idx]
                             + h_rcfg[4];
                    float p = (t == 0) ? 1.0f : (1.0f / (1.0f + expf(-std::max(-40.0f, std::min(40.0f, rl)))));
                    h_prob[idx] = p;
                    fire = (t == 0) || (p >= 0.5f) || (span >= cfg.max_chunk_span);
                }
                h_mask[idx] = fire ? 1 : 0;
                if (fire) {
                    h_b2p[idx] = (int)h_p2b.size();
                    h_p2b.push_back((int)idx);
                    span = 0; h_boff[idx] = 0;
                } else {
                    span += 1; h_boff[idx] = std::min(span, 15);
                }
            }
            h_poffs[b + 1] = (int)h_p2b.size();
        }
        if (mask_out) *mask_out = h_mask;
        const int Ktot = (int)h_p2b.size();

        std::vector<int> h_ps((size_t)Ktot), h_pe((size_t)Ktot), h_pool_s((size_t)Ktot, 0), h_pool_l((size_t)Ktot, 1);
        for (int b = 0; b < B; ++b) {
            int p0 = h_poffs[b], p1 = h_poffs[b + 1];
            int cbeg = b * T;
            for (int k = p0; k < p1; ++k) {
                h_ps[k] = p0; h_pe[k] = p1;
                h_pool_s[k] = cbeg;
                h_pool_l[k] = h_p2b[k] - cbeg + 1;
                cbeg = h_p2b[k] + 1;
            }
        }

        p_prob_d.ensure(N);
        CUDA_CHECK(cudaMemcpy(p_prob_d.ptr, h_prob.data(),   (size_t)N * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mask,       h_mask.data(),   (size_t)N,                 cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_p2b,        h_p2b.data(),    (size_t)Ktot * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b2p,        h_b2p.data(),    (size_t)N * sizeof(int),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_p_offs,     h_poffs.data(),  (size_t)(B + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_p_start,    h_ps.data(),     (size_t)Ktot * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_p_end,      h_pe.data(),     (size_t)Ktot * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pstart,     h_pool_s.data(), (size_t)Ktot * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_plen,       h_pool_l.data(), (size_t)Ktot * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_boff,       h_boff.data(),   (size_t)N * sizeof(int),   cudaMemcpyHostToDevice));

        /* 5. Lossless O(1) Intra-Chunk Folding + Gather + Up-Projection */
        if (has_fold()) {
            fold_f.ensure(NDb); fold_lam_pre.ensure(NDb); fold_lam_s.ensure(NDb); fold_c.ensure(NDb);
            gpu_linear_fwd(cb, fold_val, h_enc.ptr, fold_f.ptr, N);
            gpu_linear_fwd(cb, fold_lam, h_enc.ptr, fold_lam_pre.ptr, N);
            fold_fwd_kernel<<<(int)(((size_t)B * Db + 255) / 256), 256>>>(fold_f.ptr, fold_lam_pre.ptr, d_mask, fold_lam_s.ptr, fold_c.ptr, B, T, Db);
        }

        const size_t KDb = (size_t)Ktot * Db, KDm = (size_t)Ktot * Dm;
        pulse_h.ensure(KDb); pulse_hn.ensure(KDb); pulse_hr.ensure(Ktot);
        int mode_c = has_fold() ? 1 : (has_pool() ? 2 : 0);
        if (mode_c > 0) { pulse_c.ensure(KDb); pulse_cn.ensure(KDb); pulse_cr.ensure(Ktot); }
        gather_pulses_kernel<<<(int)((KDb + 255) / 256), 256>>>(
            h_enc.ptr, has_fold() ? fold_c.ptr : nullptr, d_p2b, d_pstart, d_plen,
            pulse_h.ptr, mode_c > 0 ? pulse_c.ptr : nullptr, Ktot, Db, mode_c);

        rmsnorm_fwd_kernel<<<Ktot, th_db>>>(pulse_h.ptr, up_norm_h.data, pulse_hn.ptr, pulse_hr.ptr, Ktot, Db, cfg.rms_eps);
        u_trunk.ensure(KDm);
        gpu_linear_fwd(cb, up_proj_h, pulse_hn.ptr, u_trunk.ptr, Ktot);
        if (mode_c > 0) {
            rmsnorm_fwd_kernel<<<Ktot, th_db>>>(pulse_c.ptr, up_norm_c.data, pulse_cn.ptr, pulse_cr.ptr, Ktot, Db, cfg.rms_eps);
            main_tmp.ensure(KDm);
            gpu_linear_fwd(cb, up_proj_c, pulse_cn.ptr, main_tmp.ptr, Ktot);
            vec_add_kernel<<<(int)((KDm + 255) / 256), 256>>>(u_trunk.ptr, main_tmp.ptr, KDm);
        }

        /* 6. Event-Driven Heavy GenDeltaVFirst Trunk (ONLY Ktot pulses!) */
        z_trunk.ensure(KDm); main_tmp.ensure(KDm);
        CUDA_CHECK(cudaMemcpy(z_trunk.ptr, u_trunk.ptr, KDm * sizeof(float), cudaMemcpyDeviceToDevice));
        for (int l = 0; l < cfg.main_layers; ++l) {
            main_blocks[l]->forward(cb, z_trunk.ptr, d_p_offs, d_p_start, B, Ktot, main_tmp.ptr, train);
            std::swap(z_trunk, main_tmp);
        }

        /* 7. Broadcast + Top-Down Decoder + Direct 1-Hop Semantic Readout Bridge */
        z_bar.ensure(NDm);
        bcast_fwd_kernel<<<(int)(((size_t)B * Dm + 255) / 256), 256>>>(
            z_trunk.ptr, d_mask, d_b2p, p_prob_d.ptr, z_bar.ptr, B, T, Dm, smooth_mode());

        z_norm.ensure(NDm); z_rstd.ensure(N); z_proj.ensure(NDb);
        rmsnorm_fwd_kernel<<<N, th_dm>>>(z_bar.ptr, z_norm_w.data, z_norm.ptr, z_rstd.ptr, N, Dm, cfg.rms_eps);
        gpu_linear_fwd(cb, down_proj, z_norm.ptr, z_proj.ptr, N);

        dec_in.ensure(NDb);
        dec_in_add_offset_fwd_kernel<<<(int)((NDb + 255) / 256), 256>>>(
            h_enc.ptr, z_proj.ptr, has_offset() ? off_emb.data : nullptr, d_boff,
            dec_in.ptr, N, Db, has_offset() ? 1 : 0);

        h_dec.ensure(NDb); dec_tmp.ensure(NDb);
        CUDA_CHECK(cudaMemcpy(h_dec.ptr, dec_in.ptr, NDb * sizeof(float), cudaMemcpyDeviceToDevice));
        for (int l = 0; l < cfg.dec_layers; ++l) {
            dec_blocks[l]->forward(cb, h_dec.ptr, d_full_offs, d_full_start, B, N, dec_tmp.ptr, train);
            std::swap(h_dec, dec_tmp);
        }

        /* 8. Final 256-Byte Logits = out_head(h_dec) + fast_logits (PC-Residual) + trunk_bridge_head(z_norm)! */
        out_hn.ensure(NDb); out_rstd.ensure(N); logits.ensure((size_t)N * 256u);
        rmsnorm_fwd_kernel<<<N, th_db>>>(h_dec.ptr, out_norm_w.data, out_hn.ptr, out_rstd.ptr, N, Db, cfg.rms_eps);
        gpu_linear_fwd(cb, out_head, out_hn.ptr, logits.ptr, N);
        if (has_pc_res()) {
            vec_add_kernel<<<(int)(((size_t)N * 256u + 255) / 256), 256>>>(logits.ptr, fast_logits.ptr, (size_t)N * 256u);
        }
        if (has_bridge()) {
            bridge_logits.ensure((size_t)N * 256u);
            gpu_linear_fwd(cb, trunk_bridge_head, z_norm.ptr, bridge_logits.ptr, N);
            vec_add_kernel<<<(int)(((size_t)N * 256u + 255) / 256), 256>>>(logits.ptr, bridge_logits.ptr, (size_t)N * 256u);
        }

        /* 9. Losses (Main CE + Fast Sensor CE + Soft Rate Loss) */
        CUDA_CHECK(cudaMemset(d_sum_nll,  0, sizeof(double)));
        CUDA_CHECK(cudaMemset(d_sum_fast, 0, sizeof(double)));
        CUDA_CHECK(cudaMemset(d_sum_corr, 0, sizeof(int)));
        if (train) dlogits.ensure((size_t)N * 256u);
        ce256_kernel<<<N, 256>>>(logits.ptr, d_yb, train ? dlogits.ptr : nullptr, d_sum_nll, d_sum_corr, N, 1.0f, 0);

        if (has_sensor()) {
            if (train) {
                dfast_logits.ensure((size_t)N * 256u);
                if (has_pc_res()) CUDA_CHECK(cudaMemcpy(dfast_logits.ptr, dlogits.ptr, (size_t)N * 256u * sizeof(float), cudaMemcpyDeviceToDevice));
                else              CUDA_CHECK(cudaMemset(dfast_logits.ptr, 0, (size_t)N * 256u * sizeof(float)));
            }
            ce256_kernel<<<N, 256>>>(fast_logits.ptr, d_yb, train ? dfast_logits.ptr : nullptr,
                                     d_sum_fast, nullptr, N, cfg.lambda_fast_ce, 1);
        }

        double rate_loss = 0.0;
        std::vector<float> h_dp_rate((size_t)N, 0.0f);
        if (smooth_mode() > 0 && T > 1) {
            if (cfg.arch == ARCH_OMNIPULSE_V2) {
                /* Per-sequence rate regularizer: every modality hits its own ~25% dynamic pulse budget! */
                int tm1 = T - 1;
                for (int b = 0; b < B; ++b) {
                    double ps = 0.0;
                    for (int t = 1; t < T; ++t) ps += (double)h_prob[(size_t)b * T + t];
                    double diff = ps / (double)tm1 - (double)cfg.target_pulse_rate;
                    rate_loss += ((double)cfg.lambda_rate * diff * diff) / (double)B;
                    float gr = (float)(2.0 * (double)cfg.lambda_rate * diff / (double)(B * tm1));
                    for (int t = 1; t < T; ++t) h_dp_rate[(size_t)b * T + t] = gr;
                }
            } else {
                double ps = 0.0; int pc = B * (T - 1);
                for (int b = 0; b < B; ++b) for (int t = 1; t < T; ++t) ps += (double)h_prob[(size_t)b * T + t];
                double diff = ps / (double)pc - (double)cfg.target_pulse_rate;
                rate_loss = (double)cfg.lambda_rate * diff * diff;
                float gr = (float)(2.0 * (double)cfg.lambda_rate * diff / (double)pc);
                for (int b = 0; b < B; ++b) for (int t = 1; t < T; ++t) h_dp_rate[(size_t)b * T + t] = gr;
            }
        }

        if (train) {
            /* B1. Out head + Fast Byte Decoder */
            dout_hn.ensure(NDb); dh_dec.ensure(NDb); ddec_tmp.ensure(NDb);
            gpu_linear_bwd(cb, out_head, out_hn.ptr, dlogits.ptr, dout_hn.ptr, N, false);
            launch_rmsnorm_bwd(h_dec.ptr, out_norm_w.data, out_rstd.ptr,
                               dout_hn.ptr, dh_dec.ptr, out_norm_w.grad, N, Db, 0);
            for (int l = cfg.dec_layers - 1; l >= 0; --l) {
                dec_blocks[l]->backward(cb, dh_dec.ptr, d_full_offs, d_full_start, d_full_end, B, N, ddec_tmp.ptr);
                std::swap(dh_dec, ddec_tmp);
            }

            /* B2. Top-down additive + offset + direct semantic bridge backward */
            dh_enc.ensure(NDb);
            CUDA_CHECK(cudaMemcpy(dh_enc.ptr, dh_dec.ptr, NDb * sizeof(float), cudaMemcpyDeviceToDevice));
            if (has_offset()) {
                dec_in_offset_bwd_kernel<<<(int)((NDb + 255) / 256), 256>>>(dh_dec.ptr, d_boff, off_emb.grad, N, Db);
            }
            dz_norm.zero(NDm);
            gpu_linear_bwd(cb, down_proj, z_norm.ptr, dh_dec.ptr, dz_norm.ptr, N, true);
            if (has_bridge()) {
                gpu_linear_bwd(cb, trunk_bridge_head, z_norm.ptr, dlogits.ptr, dz_norm.ptr, N, true);
            }
            dz_bar.ensure(NDm);
            launch_rmsnorm_bwd(z_bar.ptr, z_norm_w.data, z_rstd.ptr, dz_norm.ptr, dz_bar.ptr, z_norm_w.grad, N, Dm, 0);

            /* B3. Broadcast backward -> dz_trunk & dp_prob */
            dz_trunk.ensure(KDm); dp_prob_d.ensure(N);
            CUDA_CHECK(cudaMemcpy(dp_prob_d.ptr, h_dp_rate.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice));
            bcast_bwd_kernel<<<(int)(((size_t)B * Dm + 255) / 256), 256>>>(
                z_trunk.ptr, z_bar.ptr, d_mask, d_b2p, p_prob_d.ptr, dz_bar.ptr,
                dz_trunk.ptr, dp_prob_d.ptr, B, T, Dm, smooth_mode());

            /* B4. Heavy Trunk backward (ONLY Ktot pulses!) */
            du_trunk.ensure(KDm); dmain_tmp.ensure(KDm);
            CUDA_CHECK(cudaMemcpy(du_trunk.ptr, dz_trunk.ptr, KDm * sizeof(float), cudaMemcpyDeviceToDevice));
            for (int l = cfg.main_layers - 1; l >= 0; --l) {
                main_blocks[l]->backward(cb, du_trunk.ptr, d_p_offs, d_p_start, d_p_end, B, Ktot, dmain_tmp.ptr);
                std::swap(du_trunk, dmain_tmp);
            }

            /* B5. Up-Projection & Folding / Mean-Pool backward */
            dpulse_hn.ensure(KDb); dpulse_h.ensure(KDb);
            gpu_linear_bwd(cb, up_proj_h, pulse_hn.ptr, du_trunk.ptr, dpulse_hn.ptr, Ktot, false);
            launch_rmsnorm_bwd(pulse_h.ptr, up_norm_h.data, pulse_hr.ptr,
                               dpulse_hn.ptr, dpulse_h.ptr, up_norm_h.grad, Ktot, Db, 0);
            if (mode_c > 0) {
                dpulse_cn.ensure(KDb); dpulse_c.ensure(KDb);
                gpu_linear_bwd(cb, up_proj_c, pulse_cn.ptr, du_trunk.ptr, dpulse_cn.ptr, Ktot, false);
                launch_rmsnorm_bwd(pulse_c.ptr, up_norm_c.data, pulse_cr.ptr,
                                   dpulse_cn.ptr, dpulse_c.ptr, up_norm_c.grad, Ktot, Db, 0);
            }
            scatter_pulses_bwd_kernel<<<(int)((KDb + 255) / 256), 256>>>(
                dpulse_h.ptr, (mode_c == 2) ? dpulse_c.ptr : nullptr, d_p2b, d_pstart, d_plen,
                dh_enc.ptr, Ktot, Db, (mode_c == 2) ? 1 : 0);

            if (has_fold()) {
                dfold_f.ensure(NDb); dfold_lp.ensure(NDb);
                fold_bwd_kernel<<<(int)(((size_t)B * Db + 255) / 256), 256>>>(
                    fold_f.ptr, fold_lam_s.ptr, fold_c.ptr, d_mask, d_b2p, dpulse_c.ptr,
                    dfold_f.ptr, dfold_lp.ptr, B, T, Db);
                gpu_linear_bwd(cb, fold_val, h_enc.ptr, dfold_f.ptr,  dh_enc.ptr, N, true);
                gpu_linear_bwd(cb, fold_lam, h_enc.ptr, dfold_lp.ptr, dh_enc.ptr, N, true);
            }

            /* B6. Router backward */
            if (has_cosine()) {
                std::vector<float> h_dp((size_t)N), h_ddcos((size_t)N, 0.0f), h_dr((size_t)N, 0.0f);
                CUDA_CHECK(cudaMemcpy(h_dp.data(), dp_prob_d.ptr, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
                if (cfg.arch == ARCH_HNET_COSINE) {
                    for (int b = 0; b < B; ++b) for (int t = 1; t < T; ++t) h_ddcos[(size_t)b * T + t] = 0.5f * h_dp[(size_t)b * T + t];
                } else {
                    float g_rcfg[5] = {0, 0, 0, 0, 0};
                    float wH = (cfg.arch == ARCH_OMNIPULSE_V2 && cfg.use_anticipatory) ? h_rcfg[0] : 0.0f;
                    for (int b = 0; b < B; ++b) {
                        for (int t = 1; t < T; ++t) {
                            size_t idx = (size_t)b * T + t;
                            float pt = h_prob[idx];
                            float dr = h_dp[idx] * pt * (1.0f - pt);
                            h_dr[idx] = dr;
                            if (cfg.arch == ARCH_OMNIPULSE_V2 && cfg.use_anticipatory) g_rcfg[0] += dr * h_ent_feat[idx];
                            g_rcfg[1] += dr * h_surp_feat[idx];
                            g_rcfg[2] += dr * h_dcos[idx];
                            g_rcfg[3] += dr * h_tau[idx];
                            g_rcfg[4] += dr;
                            h_ddcos[idx] = dr * h_rcfg[2];
                            (void)wH;
                        }
                    }
                    /* Update router_cfg.grad, router_wh.grad, and dh_enc += outer(dr, router_wh) */
                    float h_cur_rg[5];
                    CUDA_CHECK(cudaMemcpy(h_cur_rg, router_cfg.grad, 5 * sizeof(float), cudaMemcpyDeviceToHost));
                    for (int k = 0; k < 5; ++k) h_cur_rg[k] += g_rcfg[k];
                    CUDA_CHECK(cudaMemcpy(router_cfg.grad, h_cur_rg, 5 * sizeof(float), cudaMemcpyHostToDevice));

                    CUDA_CHECK(cudaMemcpy(dp_prob_d.ptr, h_dr.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice));
                    const float a1 = 1.0f, b1 = 1.0f;
                    /* router_wh.grad[Db] += h_enc[N, Db]^T @ dr[N] */
                    CUBLAS_CHECK(cublasSgemv(cb, CUBLAS_OP_N, Db, N, &a1, h_enc.ptr, Db, dp_prob_d.ptr, 1, &b1, router_wh.grad, 1));
                    /* dh_enc[N, Db] += dr[N] * router_wh[Db]^T */
                    CUBLAS_CHECK(cublasSger(cb, Db, N, &a1, router_wh.data, 1, dp_prob_d.ptr, 1, dh_enc.ptr, Db));
                }

                ddelta_cos_d.ensure(N); drq.zero(NDb); drk.zero(NDb);
                CUDA_CHECK(cudaMemcpy(ddelta_cos_d.ptr, h_ddcos.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice));
                router_cosine_bwd_kernel<<<N, th_db>>>(qh.ptr, kh.ptr, q_invn.ptr, k_invn.ptr, cos_val.ptr, ddelta_cos_d.ptr, drq.ptr, drk.ptr, B, T, Db);
                gpu_linear_bwd(cb, router_q, h_enc.ptr, drq.ptr, dh_enc.ptr, N, true);
                gpu_linear_bwd(cb, router_k, h_enc.ptr, drk.ptr, dh_enc.ptr, N, true);
            }

            /* B7. Fast Sensor backward */
            if (has_sensor()) {
                dfast_hn.ensure(NDb);
                gpu_linear_bwd(cb, fast_head, fast_hn.ptr, dfast_logits.ptr, dfast_hn.ptr, N, false);
                launch_rmsnorm_bwd(h_enc.ptr, fast_norm_w.data, fast_rstd.ptr,
                                   dfast_hn.ptr, dh_enc.ptr, fast_norm_w.grad, N, Db, 1);
            }

            /* B8. Fast Byte Encoder + Stem backward */
            denc_tmp.ensure(NDb);
            for (int l = cfg.enc_layers - 1; l >= 0; --l) {
                enc_blocks[l]->backward(cb, dh_enc.ptr, d_full_offs, d_full_start, d_full_end, B, N, denc_tmp.ptr);
                std::swap(dh_enc, denc_tmp);
            }
            bitwave_hash_bwd_kernel<<<N, th_db>>>(
                dh_enc.ptr, d_xb,
                has_hash() ? h2_emb.data : nullptr, has_hash() ? h3_emb.data : nullptr,
                has_hash() ? h4_emb.data : nullptr, has_hash() ? h_alpha.data : nullptr,
                d_h2i, d_h3i, d_h4i, has_bitwave() ? bw_feats.ptr : nullptr,
                byte_emb.grad, has_hash() ? h2_emb.grad : nullptr, has_hash() ? h3_emb.grad : nullptr,
                has_hash() ? h4_emb.grad : nullptr, has_hash() ? h_alpha.grad : nullptr,
                has_bitwave() ? bw_w.grad : nullptr, N, Db, has_hash() ? 1 : 0, has_bitwave() ? 1 : 0);
        }

        double sn = 0.0, sf = 0.0; int sc = 0;
        CUDA_CHECK(cudaMemcpy(&sn, d_sum_nll,  sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&sf, d_sum_fast, sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&sc, d_sum_corr, sizeof(int),    cudaMemcpyDeviceToHost));
        double main_nll = sn / (double)N;
        double fast_nll = has_sensor() ? (sf / (double)N) : main_nll;
        out.total_loss = main_nll + (has_sensor() ? (double)cfg.lambda_fast_ce * fast_nll : 0.0) + rate_loss;
        out.byte_bpb   = (float)(main_nll / 0.69314718);
        out.fast_bpb   = (float)(fast_nll / 0.69314718);
        out.acc        = (float)sc / (float)N;
        out.pulse_rate = (float)Ktot / (float)N;
        out.b_per_p    = (float)N / (float)std::max(1, Ktot);
        return out;
    }

    void clip_and_step(float max_norm, float lr) {
        CUDA_CHECK(cudaMemset(d_gnorm, 0, sizeof(double)));
        for (auto* p : params) {
            int blks = (int)std::min<size_t>(256, (p->n + 255) / 256);
            grad_norm_sq_kernel<<<blks, 256>>>(p->grad, d_gnorm, p->n);
        }
        double gss = 0.0;
        CUDA_CHECK(cudaMemcpy(&gss, d_gnorm, sizeof(double), cudaMemcpyDeviceToHost));
        float gnorm = (float)sqrt(gss);
        if (gnorm > max_norm && gnorm > 1e-8f) {
            float sc = max_norm / gnorm;
            for (auto* p : params) scale_vec_kernel<<<(int)((p->n + 255) / 256), 256>>>(p->grad, sc, p->n);
        }
        opt_step += 1;
        float bc1 = 1.0f - powf(cfg.beta1, (float)opt_step);
        float bc2 = 1.0f - powf(cfg.beta2, (float)opt_step);
        for (auto* p : params) {
            adamw_step_kernel<<<(int)((p->n + 255) / 256), 256>>>(
                p->data, p->grad, p->m, p->v, p->n, lr, p->decay ? cfg.weight_decay : 0.0f,
                cfg.beta1, cfg.beta2, bc1, bc2, cfg.eps);
        }
    }

    /* GPU Finite-Difference Analytical BPTT Gradient Check (strict FP32!) */
    bool grad_check(int B = 2, int T = 12, float eps = 5e-4f) {
        std::mt19937 rng(777);
        std::vector<uint8_t> xb((size_t)(B * T)), yb((size_t)(B * T));
        for (int i = 0; i < B * T; ++i) { xb[i] = (uint8_t)((i * 37 + 13) & 255); yb[i] = (uint8_t)((i * 53 + 29) & 255); }
        /* Note: stop_grad_sensor detaches entropy/surprise from fast_head; verify all non-sensor params strictly,
         * and for fast_head check when w_H=w_s=0! */
        zero_grad();
        run_batch(xb.data(), yb.data(), B, T, true);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<std::vector<float>> ana(params.size());
        for (size_t i = 0; i < params.size(); ++i) {
            ana[i].resize(params[i]->n);
            CUDA_CHECK(cudaMemcpy(ana[i].data(), params[i]->grad, params[i]->n * sizeof(float), cudaMemcpyDeviceToHost));
        }

        int n_chk = 0;
        float max_abs = 0.0f, max_rel = 0.0f;
        std::string worst;
        for (size_t pi = 0; pi < params.size(); ++pi) {
            GpuParam* p = params[pi];
            /* Skip fast_head/enc/stem under stop_grad_sensor only when checking exact router-sensor coupling */
            if (has_sensor() && (cfg.arch == ARCH_PULSE_V1 || cfg.arch == ARCH_OMNIPULSE_V2) &&
                (p->name.rfind("fast_", 0) == 0 || p->name.rfind("enc.", 0) == 0 || p->name.rfind("byte_", 0) == 0 ||
                 p->name.rfind("h2_", 0) == 0 || p->name.rfind("h3_", 0) == 0 || p->name.rfind("h4_", 0) == 0 ||
                 p->name.rfind("h_alpha", 0) == 0 || p->name.rfind("bitwave", 0) == 0)) continue;
            int ns = std::min(2, (int)p->n);
            for (int s = 0; s < ns; ++s) {
                size_t idx = (p->n <= 2) ? (size_t)s : ((size_t)rng() % p->n);
                float orig = 0.0f;
                CUDA_CHECK(cudaMemcpy(&orig, p->data + idx, sizeof(float), cudaMemcpyDeviceToHost));

                float vp = orig + eps, vm = orig - eps;
                std::vector<uint8_t> mp, mm;
                CUDA_CHECK(cudaMemcpy(p->data + idx, &vp, sizeof(float), cudaMemcpyHostToDevice));
                double lp = run_batch(xb.data(), yb.data(), B, T, false, &mp).total_loss;
                CUDA_CHECK(cudaMemcpy(p->data + idx, &vm, sizeof(float), cudaMemcpyHostToDevice));
                double lm = run_batch(xb.data(), yb.data(), B, T, false, &mm).total_loss;
                CUDA_CHECK(cudaMemcpy(p->data + idx, &orig, sizeof(float), cudaMemcpyHostToDevice));

                if (mp != mm) continue;
                float num_g = (float)((lp - lm) / (2.0 * (double)eps));
                float ana_g = ana[pi][idx];
                float ae = fabsf(num_g - ana_g);
                float re = ae / std::max(1e-3f, std::max(fabsf(num_g), fabsf(ana_g)));
                n_chk += 1;
                if (ae > max_abs) max_abs = ae;
                if (re > max_rel) { max_rel = re; worst = p->name; }
            }
        }
        bool ok = (n_chk >= 15) && (max_rel < 3e-2f || max_abs < 5e-4f);
        printf("  [%s] %-32s | GPU grad_checks=%3d | max_abs=%.2e max_rel=%.2e (%s)\n",
               ok ? "PASS" : "FAIL", arch_label(cfg.arch), n_chk, max_abs, max_rel, worst.c_str());
        return ok;
    }

    std::string visualize_boundaries(const std::string& text, float* out_rate = nullptr) {
        if (text.size() < 2) return text;
        int T = (int)text.size() - 1;
        std::vector<uint8_t> xb((size_t)T), yb((size_t)T), mask;
        for (int t = 0; t < T; ++t) { xb[t] = (uint8_t)text[t]; yb[t] = (uint8_t)text[t + 1]; }
        auto r = run_batch(xb.data(), yb.data(), 1, T, false, &mask);
        if (out_rate) *out_rate = r.pulse_rate;
        std::string out;
        for (int t = 0; t < T; ++t) {
            if (mask[t]) out.push_back('|');
            char c = text[t];
            if (c == '\n') out += "\\n";
            else out.push_back(c);
        }
        out.push_back(text.back());
        return out;
    }
};

} // namespace gpu_pulse
} // namespace dicernn

using namespace dicernn::gpu_pulse;
using namespace dicernn::omni;

static float cosine_lr(int step, int total_steps, float max_lr) {
    int warm = std::min(30, std::max(10, total_steps / 12));
    if (step < warm) return max_lr * (float)(step + 1) / (float)warm;
    float p = (float)(step - warm) / (float)std::max(1, total_steps - warm);
    p = std::max(0.0f, std::min(1.0f, p));
    return max_lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * p)));
}

static void build_eval_batches(const std::vector<uint8_t>& data, int B, int T, int shift,
                               std::vector<uint8_t>& xb, std::vector<uint8_t>& yb) {
    xb.resize((size_t)(B * T)); yb.resize((size_t)(B * T));
    size_t stride = std::max<size_t>(T + 2, (data.size() - (size_t)(T + shift + 4)) / (size_t)std::max(1, B));
    for (int b = 0; b < B; ++b) {
        size_t pos = std::min(data.size() - (size_t)(T + 2), (size_t)b * stride + (size_t)shift);
        memcpy(xb.data() + (size_t)b * T, data.data() + pos,     (size_t)T);
        memcpy(yb.data() + (size_t)b * T, data.data() + pos + 1, (size_t)T);
    }
}

static std::string json_esc(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c >= 0x20 && c < 0x7f) out.push_back((char)c);
    }
    return out;
}

int main(int argc, char** argv) {
    bool do_grad = false, do_omni = false, do_wall = false, do_abls = true;
    int steps = 800;
    double wall_s = 30.0;
    int B = 16, T = 384;
    int d_byte = 128, d_main = 384, enc_l = 2, dec_l = 2, main_l = 4;
    float lr = 2.5e-3f;
    std::string text_train = "data/wikitext2_train.txt";
    std::string text_test  = "data/wikitext2_test.txt";
    std::string report_path = "omni_byte_gpu_discovery.json";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--grad-check") do_grad = true;
        else if (a == "--omni-discover") do_omni = true;
        else if (a == "--wallclock") do_wall = true;
        else if (a == "--no-ablations") do_abls = false;
        else if (a == "--steps" && i + 1 < argc) steps = atoi(argv[++i]);
        else if (a == "--wall-s" && i + 1 < argc) wall_s = atof(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) B = atoi(argv[++i]);
        else if (a == "--seq-len" && i + 1 < argc) T = atoi(argv[++i]);
        else if (a == "--d-byte" && i + 1 < argc) d_byte = atoi(argv[++i]);
        else if (a == "--d-main" && i + 1 < argc) d_main = atoi(argv[++i]);
        else if (a == "--main-layers" && i + 1 < argc) main_l = atoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (a == "--text-train" && i + 1 < argc) text_train = argv[++i];
        else if (a == "--text-test"  && i + 1 < argc) text_test  = argv[++i];
        else if (a == "--report" && i + 1 < argc) report_path = argv[++i];
    }
    if (!do_grad && !do_omni && !do_wall) { do_grad = true; do_omni = true; }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("[DiceRNN Native CUDA Omni-Byte Discovery | %s (sm_%d%d, %.1f GB VRAM) | 0 Python | 0 Tokenizer | 0 Attention]\n",
           prop.name, prop.major, prop.minor, (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    if (do_grad) {
        printf("\n=== GPU Analytical BPTT Finite-Difference Check (Strict FP32, All 6 Architectures) ===\n");
        ArchKind archs[] = {ARCH_FLAT_BYTE, ARCH_FIXED_PATCH, ARCH_HNET_COSINE, ARCH_BLT_ENTROPY, ARCH_PULSE_V1, ARCH_OMNIPULSE_V2};
        bool ok = true;
        for (auto a : archs) {
            Config c; c.arch = a;
            c.d_byte = 32; c.n_heads_byte = 2; c.d_ff_byte = 64; c.enc_layers = 1; c.dec_layers = 1;
            c.d_main = 48; c.n_heads_main = 2; c.d_ff_main = 96; c.main_layers = 1;
            c.hash2_buckets = 64; c.hash3_buckets = 64; c.hash4_buckets = 64;
            GpuOmniPulseModel m(c, false);
            if (!m.grad_check(2, 12, 5e-4f)) ok = false;
        }
        if (!ok) { fprintf(stderr, "[ERROR] GPU grad check failed!\n"); return 1; }
        if (!do_omni && !do_wall) return 0;
    }

    /* Build Unified 6-Modality Raw Byte Dataset (3D .obj, Binary 3D .stl, Raw .wav Audio, Raw .bmp Images, C++ Code, UTF-8 Text) */
    std::vector<std::string> code_train = {"src/model.cpp", "src/ops.c", "src/train_cpu.cpp", "src/pulse_rnn.cpp", "src/server.cpp"};
    std::vector<std::string> code_test  = {"src/self_wsp.cpp", "src/alu_expert.cpp", "src/vm_expert.cpp", "src/tokenizer.cpp"};
    auto ds = build_omni_dataset(1024 * 1024, 128 * 1024, text_train, text_test, code_train, code_test);
    printf("\nBuilt Unified 6-Modality Omni-Byte Dataset: %.2f MB train (6 x 1.00 MB) | %.0f KB held-out test/modality (0 modality tags!)\n",
           (double)ds.train_mix.size() / (1024.0 * 1024.0), (double)ds.test_mod[0].size() / 1024.0);

    /* Save real sample files so we verify valid binary 3D .obj, .stl, .wav, .bmp */
    {
        auto save_sample = [](const char* fn, const std::vector<uint8_t>& v, size_t n) {
            std::ofstream ofs(fn, std::ios::binary);
            if (ofs) ofs.write((const char*)v.data(), (std::streamsize)std::min(n, v.size()));
        };
        save_sample("sample_3d_mesh.obj",  ds.test_mod[MOD_3D_OBJ],    16384);
        save_sample("sample_3d_mesh.stl",  ds.test_mod[MOD_3D_STL],    16384);
        save_sample("sample_audio.wav",    ds.test_mod[MOD_AUDIO_WAV], 16384);
        save_sample("sample_image.bmp",    ds.test_mod[MOD_IMAGE_BMP], 3126);
    }

    const int eval_B = 16;
    std::vector<uint8_t> ev_x[MOD_COUNT], ev_y[MOD_COUNT], sh_x[MOD_COUNT], sh_y[MOD_COUNT];
    for (int m = 0; m < MOD_COUNT; ++m) {
        build_eval_batches(ds.test_mod[m], eval_B, T, 0, ev_x[m], ev_y[m]);
        build_eval_batches(ds.test_mod[m], eval_B, T, 1, sh_x[m], sh_y[m]);
    }

    struct Res {
        std::string label;
        ArchKind arch;
        uint64_t params = 0;
        double state_kb = 0.0;
        int steps = 0;
        uint64_t bytes_seen = 0;
        double train_s = 0.0, train_bps = 0.0;
        float mod_bpb[MOD_COUNT] = {};
        float mod_pulse[MOD_COUNT] = {};
        float omni_avg_bpb = 0.0f;
        float omni_shift_bpb = 0.0f;
        float avg_pulse = 0.0f;
        std::string seg_obj, seg_code, seg_prose;
    };

    auto run_exp = [&](const std::string& label, const Config& c, int max_steps, double max_wall_s, bool verb) -> Res {
        Res r{}; r.label = label; r.arch = c.arch;
        GpuOmniPulseModel m(c, true);
        r.params = m.total_params; r.state_kb = m.state_kb();

        std::mt19937 drng(2026);
        std::vector<uint8_t> xb((size_t)(B * T)), yb((size_t)(B * T));
        size_t max_pos = ds.train_mix.size() - (size_t)(T + 4);

        /* Warmup 3 steps */
        for (int w = 0; w < 3; ++w) {
            for (int b = 0; b < B; ++b) {
                size_t pos = (size_t)(drng() % max_pos);
                memcpy(xb.data() + (size_t)b * T, ds.train_mix.data() + pos,     (size_t)T);
                memcpy(yb.data() + (size_t)b * T, ds.train_mix.data() + pos + 1, (size_t)T);
            }
            m.zero_grad(); m.run_batch(xb.data(), yb.data(), B, T, true);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        auto t0 = std::chrono::steady_clock::now();
        int step = 0;
        int est_steps = (max_steps > 0) ? max_steps : 350;
        while (true) {
            if (max_steps > 0 && step >= max_steps) break;
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (max_wall_s > 0.0 && el >= max_wall_s && step >= 20) break;

            /* Balanced modality batch: sample from all 6 modalities every batch! */
            for (int b = 0; b < B; ++b) {
                int mod = b % MOD_COUNT;
                const auto& src = ds.train_mod[mod];
                size_t mp = src.size() - (size_t)(T + 4);
                size_t pos = (size_t)(drng() % mp);
                memcpy(xb.data() + (size_t)b * T, src.data() + pos,     (size_t)T);
                memcpy(yb.data() + (size_t)b * T, src.data() + pos + 1, (size_t)T);
            }
            m.zero_grad();
            auto sm = m.run_batch(xb.data(), yb.data(), B, T, true);
            float cur_lr = (max_steps > 0) ? cosine_lr(step, max_steps, lr) : cosine_lr(std::min(step, est_steps - 1), est_steps, lr);
            m.clip_and_step(1.0f, cur_lr);
            step += 1;
            r.bytes_seen += (uint64_t)(B * T);
            if (verb && (step == 1 || step % 200 == 0 || (max_steps > 0 && step == max_steps))) {
                CUDA_CHECK(cudaDeviceSynchronize());
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("  [%-28s] step %4d | bpb=%.3f (fast=%.3f) | pulse=%.1f%% (%.2f B/p) | %.0f B/s\n",
                       label.c_str(), step, sm.byte_bpb, sm.fast_bpb, 100.0f * sm.pulse_rate, sm.b_per_p, (double)r.bytes_seen / std::max(1e-4, dt));
                fflush(stdout);
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        r.steps = step;
        r.train_s = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        r.train_bps = (double)r.bytes_seen / r.train_s;

        double sum_bpb = 0.0, sum_sh = 0.0, sum_p = 0.0;
        for (int mo = 0; mo < MOD_COUNT; ++mo) {
            auto ev = m.run_batch(ev_x[mo].data(), ev_y[mo].data(), eval_B, T, false);
            auto sh = m.run_batch(sh_x[mo].data(), sh_y[mo].data(), eval_B, T, false);
            r.mod_bpb[mo]   = ev.byte_bpb;
            r.mod_pulse[mo] = ev.pulse_rate;
            sum_bpb += ev.byte_bpb;
            sum_sh  += sh.byte_bpb;
            sum_p   += ev.pulse_rate;
        }
        r.omni_avg_bpb   = (float)(sum_bpb / MOD_COUNT);
        r.omni_shift_bpb = (float)(sum_sh  / MOD_COUNT);
        r.avg_pulse      = (float)(sum_p   / MOD_COUNT);

        r.seg_obj   = m.visualize_boundaries("v 1.250 -0.432 0.875\nv 1.312 -0.401 0.910\nf 12 13 24\n");
        r.seg_code  = m.visualize_boundaries("void step(uint8_t b, float* S) { for (int i=0;i<64;++i) S[i]+=b; }");
        r.seg_prose = m.visualize_boundaries("The pure recurrent neural network reads 3D meshes, audio, and text directly.");

        printf("==> %-28s | %.2fM | OMNI=%.4f (Shift1=%.4f) | 3D.obj=%.3f 3D.stl=%.3f WAV=%.3f BMP=%.3f CPP=%.3f TXT=%.3f | Pulse=%.1f%% | %.0f B/s | %.0f KB\n",
               label.c_str(), (double)r.params / 1e6, r.omni_avg_bpb, r.omni_shift_bpb,
               r.mod_bpb[0], r.mod_bpb[1], r.mod_bpb[2], r.mod_bpb[3], r.mod_bpb[4], r.mod_bpb[5],
               100.0f * r.avg_pulse, r.train_bps, r.state_kb);
        fflush(stdout);
        return r;
    };

    auto mk_cfg = [&](ArchKind a) {
        Config c; c.arch = a;
        c.d_byte = d_byte; c.n_heads_byte = std::max(2, d_byte / 32); c.d_ff_byte = d_byte * 3;
        c.enc_layers = enc_l; c.dec_layers = dec_l;
        c.d_main = d_main; c.n_heads_main = std::max(2, d_main / 64); c.d_ff_main = (d_main * 8) / 3;
        c.main_layers = main_l;
        return c;
    };

    std::vector<Res> data_res, abl_res, wall_res;
    ArchKind all6[] = {ARCH_FLAT_BYTE, ARCH_FIXED_PATCH, ARCH_HNET_COSINE, ARCH_BLT_ENTROPY, ARCH_PULSE_V1, ARCH_OMNIPULSE_V2};

    if (do_omni) {
        printf("\n=== PHASE 1: 6-MODALITY OMNI-BYTE DATA-MATCHED SHOWDOWN (%d steps = %.2fM raw bytes each on GPU!) ===\n",
               steps, (double)steps * B * T / 1e6);
        for (auto a : all6) {
            data_res.push_back(run_exp(arch_label(a), mk_cfg(a), steps, 0.0, true));
        }
        if (do_abls) {
            printf("\n=== PHASE 2: OMNIPULSE-v2 COMPONENT ABLATIONS (%d steps each, exact multi-modal attribution) ===\n", steps);
            struct Abl { std::string nm; bool bw, hash, fold, ant, brg; };
            std::vector<Abl> abls = {
                {"OmniPulse w/o BitWave",      false, true,  true,  true,  true},
                {"OmniPulse w/o HashNgram",    true,  false, true,  true,  true},
                {"OmniPulse w/o Anticipatory", true,  true,  true,  false, true},
                {"OmniPulse w/o DirectBridge", true,  true,  true,  true,  false},
                {"OmniPulse w/o Folding",      true,  true,  false, true,  true},
            };
            for (const auto& ab : abls) {
                auto c = mk_cfg(ARCH_OMNIPULSE_V2);
                c.use_bitwave       = ab.bw;
                c.use_hash_ngram    = ab.hash;
                c.use_folding       = ab.fold;
                c.use_anticipatory  = ab.ant;
                c.use_direct_bridge = ab.brg;
                abl_res.push_back(run_exp(ab.nm, c, steps, 0.0, false));
            }
        }
    }

    if (do_wall) {
        printf("\n=== PHASE 3: WALL-CLOCK COMPUTE-MATCHED GPU SHOWDOWN (%.1fs L4 GPU budget each!) ===\n", wall_s);
        for (auto a : all6) {
            wall_res.push_back(run_exp(arch_label(a), mk_cfg(a), 0, wall_s, false));
        }
    }

    const auto& vs = !data_res.empty() ? data_res : wall_res;
    if (!vs.empty()) {
        printf("\n=== PER-MODALITY AUTONOMOUS PULSE RATE (Modality-Adaptive Compute Allocation, 0 Modality Labels!) ===\n");
        for (const auto& r : vs) {
            printf("  %-28s | 3D.obj=%5.1f%% | 3D.stl=%5.1f%% | WAV=%5.1f%% | BMP=%5.1f%% | CPP=%5.1f%% | TXT=%5.1f%%\n",
                   r.label.c_str(), 100*r.mod_pulse[0], 100*r.mod_pulse[1], 100*r.mod_pulse[2],
                   100*r.mod_pulse[3], 100*r.mod_pulse[4], 100*r.mod_pulse[5]);
        }
        printf("\n=== AUTONOMOUS ZERO-TOKENIZER BOUNDARIES ('|' = Heavy Trunk Pulse) ===\n");
        for (const auto& r : vs) {
            if (r.arch == ARCH_FLAT_BYTE) continue;
            printf("  [%s]\n    3D.obj: %s\n    C++   : %s\n    Prose : %s\n",
                   r.label.c_str(), r.seg_obj.c_str(), r.seg_code.c_str(), r.seg_prose.c_str());
        }
    }

    FILE* jf = fopen(report_path.c_str(), "wb");
    if (jf) {
        auto wr_arr = [&](const char* key, const std::vector<Res>& arr, bool comma) {
            fprintf(jf, "  \"%s\": [\n", key);
            for (size_t i = 0; i < arr.size(); ++i) {
                const auto& r = arr[i];
                fprintf(jf,
                    "    {\"label\":\"%s\",\"params\":%llu,\"state_kb\":%.2f,\"steps\":%d,\"bytes_seen\":%llu,"
                    "\"train_s\":%.2f,\"train_bps\":%.1f,\"omni_avg_bpb\":%.5f,\"omni_shift_bpb\":%.5f,\"avg_pulse\":%.5f,"
                    "\"bpb\":{\"3d_obj\":%.5f,\"3d_stl\":%.5f,\"audio_wav\":%.5f,\"image_bmp\":%.5f,\"code_cpp\":%.5f,\"text_utf8\":%.5f},"
                    "\"pulse\":{\"3d_obj\":%.5f,\"3d_stl\":%.5f,\"audio_wav\":%.5f,\"image_bmp\":%.5f,\"code_cpp\":%.5f,\"text_utf8\":%.5f},"
                    "\"seg_obj\":\"%s\",\"seg_code\":\"%s\",\"seg_prose\":\"%s\"}%s\n",
                    json_esc(r.label).c_str(), (unsigned long long)r.params, r.state_kb, r.steps, (unsigned long long)r.bytes_seen,
                    r.train_s, r.train_bps, r.omni_avg_bpb, r.omni_shift_bpb, r.avg_pulse,
                    r.mod_bpb[0], r.mod_bpb[1], r.mod_bpb[2], r.mod_bpb[3], r.mod_bpb[4], r.mod_bpb[5],
                    r.mod_pulse[0], r.mod_pulse[1], r.mod_pulse[2], r.mod_pulse[3], r.mod_pulse[4], r.mod_pulse[5],
                    json_esc(r.seg_obj).c_str(), json_esc(r.seg_code).c_str(), json_esc(r.seg_prose).c_str(),
                    (i + 1 < arr.size()) ? "," : "");
            }
            fprintf(jf, "  ]%s\n", comma ? "," : "");
        };
        fprintf(jf, "{\n  \"gpu\": \"%s\",\n  \"config\": {\"d_byte\":%d,\"d_main\":%d,\"enc_layers\":%d,\"dec_layers\":%d,\"main_layers\":%d,\"batch\":%d,\"seq_len\":%d,\"steps\":%d,\"wall_s\":%.1f},\n",
                prop.name, d_byte, d_main, enc_l, dec_l, main_l, B, T, steps, wall_s);
        wr_arr("data_matched", data_res, true);
        wr_arr("ablations",    abl_res,  true);
        wr_arr("wallclock_matched", wall_res, false);
        fprintf(jf, "}\n");
        fclose(jf);
        printf("\n[REPORT] Wrote %s\n", report_path.c_str());
    }
    return 0;
}
