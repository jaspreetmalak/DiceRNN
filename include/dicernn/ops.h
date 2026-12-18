#ifndef DICERNN_OPS_H
#define DICERNN_OPS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Half-precision IEEE-754 float16 <-> float32 conversions */
float    dicernn_fp16_to_fp32(uint16_t h);
uint16_t dicernn_fp32_to_fp16(float f);
void     dicernn_fp16_row_to_fp32(const uint16_t* src, float* dst, int n);

/* Quantize float32 activation vector x[n] into PyTorch fbgemm-compatible quint8:
 *   x_q[j] = clamp(nearbyint(x[j] / scale) + zp, 0, 255)
 * Returns activation scale and writes zero-point to *out_zp. */
float dicernn_quantize_act_u8(const float* x, int n, uint8_t* x_q, int32_t* out_zp);

/* SIMD-accelerated Row-Range GEMV kernels (thread-safe, caller partitions rows [row_begin, row_end)): */

/* 1. Per-Channel / Per-Tensor Symmetric INT8 GEMV matching PyTorch dynamic qint8 linear:
 *    y[i] = (dot(x_q, w_q[i]) - x_zp * w_rowsum[i]) * x_scale * w_scale[i] + (bias ? bias[i] : 0) */
void dicernn_gemv_i8_u8_rows(
    const uint8_t* x_q,
    float          x_scale,
    int32_t        x_zp,
    const int8_t*  w_q,
    const float*   w_scale,
    const int32_t* w_rowsum,
    const float*   bias,
    float*         y,
    int            in_dim,
    int            row_begin,
    int            row_end
);

/* 2. FP16 GEMV (for lm_head and FP16 layers) with AVX-512 / AVX2+F16C+FMA */
void dicernn_gemv_f16_rows(
    const float*    x,
    const uint16_t* w_f16,
    const float*    bias,
    float*          y,
    int             in_dim,
    int             row_begin,
    int             row_end
);

/* 3. FP32 GEMV (for CalcRouter, VMRouter, Base10LinearALU, FP32 checkpoints) */
void dicernn_gemv_f32_rows(
    const float* x,
    const float* w_f32,
    const float* bias,
    float*       y,
    int          in_dim,
    int          row_begin,
    int          row_end
);

/* 4. FP32 Batched GEMM for Training Forward & Backward (row-major):
 *    C[M, N] = (accum ? C[M, N] : 0) + op(A)[M, K] * op(B)[K, N]
 *    Caller partitions rows [m_begin, m_end) across threads! */
void dicernn_gemm_f32_rows(
    const float* A,
    const float* B,
    float*       C,
    int M, int N, int K,
    int transA, int transB, int accum,
    int m_begin, int m_end
);

/* Normalization & elementwise activations */
void  dicernn_rmsnorm(const float* x, const float* w, float* out, int n, float eps);
void  dicernn_layernorm(const float* x, const float* w, const float* b, float* out, int n, float eps);
void  dicernn_l2norm_heads(float* x, int n_heads, int head_dim, float eps);
void  dicernn_silu_inplace(float* x, int n);
void  dicernn_swiglu_mul(const float* gate_up, float* out, int d_ff);
void  dicernn_softmax(const float* x, float* out, int n);
float dicernn_vec_rms(const float* x, int n);

/* Pure-RNN per-head state matrix step kernels (Dh x Dh FP32 in L1 cache, AVX2/AVX-512 FMA): */

/* GenDeltaVFirst: S = diag(gamma)*S - be * a*(a^T (diag(gamma)*S)) + bw * k*v^T ; y = q^T S */
void dicernn_gendelta_head_step(
    float*       S,       /* [Dh, Dh] row-major */
    const float* q,       /* [Dh] */
    const float* k,       /* [Dh] */
    const float* a,       /* [Dh] */
    const float* v,       /* [Dh] */
    const float* gamma,   /* [Dh] */
    float        be,
    float        bw,
    float*       y_out,   /* [Dh] */
    int          dh
);

/* KDA-DeltaNet: Sd = diag(gamma)*S; S = Sd + beta * k*(v - k^T Sd)^T; y = q^T S */
void dicernn_kda_head_step(
    float*       S,
    const float* q,
    const float* k,
    const float* v,
    const float* gamma,
    float        beta,
    float*       y_out,
    int          dh
);

/* Titans 2nd-Order Momentum: Sd = diag(gamma)*S; M = eta*M + beta*k*(v - k^T Sd)^T; S = Sd + M; y = q^T S */
void dicernn_titans_head_step(
    float*       S,
    float*       M,
    const float* q,
    const float* k,
    const float* v,
    const float* gamma,
    float        beta,
    float        eta,
    float*       y_out,
    int          dh
);

/* Query active SIMD backend string ("AVX-512 VNNI+FMA", "AVX2+FMA+F16C", or "Scalar C11") */
const char* dicernn_simd_info(void);

#ifdef __cplusplus
}
#endif

#endif /* DICERNN_OPS_H */
