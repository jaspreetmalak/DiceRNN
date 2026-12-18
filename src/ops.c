#include "dicernn/ops.h"

#include <math.h>
#include <string.h>

#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#define DICERNN_USE_AVX512 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define DICERNN_USE_AVX2 1
#endif

const char* dicernn_simd_info(void) {
#if defined(DICERNN_USE_AVX512)
    return "AVX-512F+BW+FMA+F16C (C11)";
#elif defined(DICERNN_USE_AVX2)
    return "AVX2+FMA+F16C (C11)";
#else
    return "Scalar C11";
#endif
}

/* --------------------------------------------------------------------------
 * IEEE-754 Float16 <-> Float32
 * -------------------------------------------------------------------------- */

float dicernn_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            /* Subnormal */
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t dicernn_fp32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        return (uint16_t)(sign | (mant >> shift));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
}

void dicernn_fp16_row_to_fp32(const uint16_t* src, float* dst, int n) {
    int i = 0;
#if defined(DICERNN_USE_AVX512)
    for (; i + 16 <= n; i += 16) {
        __m256i vh = _mm256_loadu_si256((const __m256i*)(src + i));
        __m512  vf = _mm512_cvtph_ps(vh);
        _mm512_storeu_ps(dst + i, vf);
    }
#elif defined(DICERNN_USE_AVX2)
    for (; i + 8 <= n; i += 8) {
        __m128i vh = _mm_loadu_si128((const __m128i*)(src + i));
        __m256  vf = _mm256_cvtph_ps(vh);
        _mm256_storeu_ps(dst + i, vf);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = dicernn_fp16_to_fp32(src[i]);
    }
}

/* --------------------------------------------------------------------------
 * Dynamic Activation Quantization (PyTorch fbgemm quint8 parity)
 * -------------------------------------------------------------------------- */

float dicernn_quantize_act_u8(const float* x, int n, uint8_t* x_q, int32_t* out_zp) {
    float xmin = 0.0f;
    float xmax = 0.0f;
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        if (v < xmin) xmin = v;
        if (v > xmax) xmax = v;
    }
    float span = xmax - xmin;
    float scale = (span > 1e-8f) ? (span / 255.0f) : 1.0f;
    float inv_scale = 1.0f / scale;
    int32_t zp = (int32_t)lrintf(-xmin * inv_scale);
    if (zp < 0) zp = 0;
    if (zp > 255) zp = 255;
    *out_zp = zp;

    for (int i = 0; i < n; ++i) {
        int32_t q = (int32_t)lrintf(x[i] * inv_scale) + zp;
        if (q < 0) q = 0;
        if (q > 255) q = 255;
        x_q[i] = (uint8_t)q;
    }
    return scale;
}

/* --------------------------------------------------------------------------
 * SIMD Horizontal Sum Helpers
 * -------------------------------------------------------------------------- */

#if defined(DICERNN_USE_AVX2) || defined(DICERNN_USE_AVX512)
static inline int32_t hsum_epi32_256(__m256i v) {
    __m128i vlow  = _mm256_castsi256_si128(v);
    __m128i vhigh = _mm256_extracti128_si256(v, 1);
    vlow = _mm_add_epi32(vlow, vhigh);
    __m128i shuf = _mm_shuffle_epi32(vlow, _MM_SHUFFLE(1, 0, 3, 2));
    vlow = _mm_add_epi32(vlow, shuf);
    shuf = _mm_shuffle_epi32(vlow, _MM_SHUFFLE(2, 3, 0, 1));
    vlow = _mm_add_epi32(vlow, shuf);
    return _mm_cvtsi128_si32(vlow);
}

static inline float hsum_ps_256(__m256 v) {
    __m128 vlow  = _mm256_castps256_ps128(v);
    __m128 vhigh = _mm256_extractf128_ps(v, 1);
    vlow = _mm_add_ps(vlow, vhigh);
    __m128 shuf = _mm_movehdup_ps(vlow);
    vlow = _mm_add_ps(vlow, shuf);
    shuf = _mm_movehl_ps(shuf, vlow);
    vlow = _mm_add_ss(vlow, shuf);
    return _mm_cvtss_f32(vlow);
}
#endif

/* --------------------------------------------------------------------------
 * 1. Exact Per-Channel / Per-Tensor INT8 x UINT8 GEMV (4-row unrolled SIMD!)
 * -------------------------------------------------------------------------- */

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
) {
    int r = row_begin;

#if defined(DICERNN_USE_AVX512)
    /* 4-row unrolled AVX-512BW exact int32 dot product (zero saturation, 32 MACs/inst!) */
    for (; r + 4 <= row_end; r += 4) {
        const int8_t* w0 = w_q + (size_t)(r + 0) * (size_t)in_dim;
        const int8_t* w1 = w_q + (size_t)(r + 1) * (size_t)in_dim;
        const int8_t* w2 = w_q + (size_t)(r + 2) * (size_t)in_dim;
        const int8_t* w3 = w_q + (size_t)(r + 3) * (size_t)in_dim;

        __m512i acc0 = _mm512_setzero_si512();
        __m512i acc1 = _mm512_setzero_si512();
        __m512i acc2 = _mm512_setzero_si512();
        __m512i acc3 = _mm512_setzero_si512();

        int j = 0;
        for (; j + 32 <= in_dim; j += 32) {
            __m512i xv = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(x_q + j)));
            __m512i b0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(w0 + j)));
            __m512i b1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(w1 + j)));
            __m512i b2 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(w2 + j)));
            __m512i b3 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(w3 + j)));
            acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(xv, b0));
            acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(xv, b1));
            acc2 = _mm512_add_epi32(acc2, _mm512_madd_epi16(xv, b2));
            acc3 = _mm512_add_epi32(acc3, _mm512_madd_epi16(xv, b3));
        }

        int32_t s0 = _mm512_reduce_add_epi32(acc0);
        int32_t s1 = _mm512_reduce_add_epi32(acc1);
        int32_t s2 = _mm512_reduce_add_epi32(acc2);
        int32_t s3 = _mm512_reduce_add_epi32(acc3);

        for (; j < in_dim; ++j) {
            int32_t xv = (int32_t)x_q[j];
            s0 += xv * (int32_t)w0[j];
            s1 += xv * (int32_t)w1[j];
            s2 += xv * (int32_t)w2[j];
            s3 += xv * (int32_t)w3[j];
        }

        y[r + 0] = (float)(s0 - x_zp * w_rowsum[r + 0]) * (x_scale * w_scale[r + 0]) + (bias ? bias[r + 0] : 0.0f);
        y[r + 1] = (float)(s1 - x_zp * w_rowsum[r + 1]) * (x_scale * w_scale[r + 1]) + (bias ? bias[r + 1] : 0.0f);
        y[r + 2] = (float)(s2 - x_zp * w_rowsum[r + 2]) * (x_scale * w_scale[r + 2]) + (bias ? bias[r + 2] : 0.0f);
        y[r + 3] = (float)(s3 - x_zp * w_rowsum[r + 3]) * (x_scale * w_scale[r + 3]) + (bias ? bias[r + 3] : 0.0f);
    }
    for (; r < row_end; ++r) {
        const int8_t* w0 = w_q + (size_t)r * (size_t)in_dim;
        __m512i acc0 = _mm512_setzero_si512();
        int j = 0;
        for (; j + 32 <= in_dim; j += 32) {
            __m512i xv = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(x_q + j)));
            __m512i b0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(w0 + j)));
            acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(xv, b0));
        }
        int32_t s0 = _mm512_reduce_add_epi32(acc0);
        for (; j < in_dim; ++j) s0 += (int32_t)x_q[j] * (int32_t)w0[j];
        y[r] = (float)(s0 - x_zp * w_rowsum[r]) * (x_scale * w_scale[r]) + (bias ? bias[r] : 0.0f);
    }
#elif defined(DICERNN_USE_AVX2)
    /* 4-row unrolled AVX2 exact int32 dot product (zero saturation!) */
    for (; r + 4 <= row_end; r += 4) {
        const int8_t* w0 = w_q + (size_t)(r + 0) * (size_t)in_dim;
        const int8_t* w1 = w_q + (size_t)(r + 1) * (size_t)in_dim;
        const int8_t* w2 = w_q + (size_t)(r + 2) * (size_t)in_dim;
        const int8_t* w3 = w_q + (size_t)(r + 3) * (size_t)in_dim;

        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256();
        __m256i acc3 = _mm256_setzero_si256();

        int j = 0;
        for (; j + 16 <= in_dim; j += 16) {
            __m256i xv = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(x_q + j)));
            __m256i b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(w0 + j)));
            __m256i b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(w1 + j)));
            __m256i b2 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(w2 + j)));
            __m256i b3 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(w3 + j)));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(xv, b0));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(xv, b1));
            acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(xv, b2));
            acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(xv, b3));
        }

        int32_t s0 = hsum_epi32_256(acc0);
        int32_t s1 = hsum_epi32_256(acc1);
        int32_t s2 = hsum_epi32_256(acc2);
        int32_t s3 = hsum_epi32_256(acc3);

        for (; j < in_dim; ++j) {
            int32_t xv = (int32_t)x_q[j];
            s0 += xv * (int32_t)w0[j];
            s1 += xv * (int32_t)w1[j];
            s2 += xv * (int32_t)w2[j];
            s3 += xv * (int32_t)w3[j];
        }

        y[r + 0] = (float)(s0 - x_zp * w_rowsum[r + 0]) * (x_scale * w_scale[r + 0]) + (bias ? bias[r + 0] : 0.0f);
        y[r + 1] = (float)(s1 - x_zp * w_rowsum[r + 1]) * (x_scale * w_scale[r + 1]) + (bias ? bias[r + 1] : 0.0f);
        y[r + 2] = (float)(s2 - x_zp * w_rowsum[r + 2]) * (x_scale * w_scale[r + 2]) + (bias ? bias[r + 2] : 0.0f);
        y[r + 3] = (float)(s3 - x_zp * w_rowsum[r + 3]) * (x_scale * w_scale[r + 3]) + (bias ? bias[r + 3] : 0.0f);
    }
    for (; r < row_end; ++r) {
        const int8_t* w0 = w_q + (size_t)r * (size_t)in_dim;
        __m256i acc0 = _mm256_setzero_si256();
        int j = 0;
        for (; j + 16 <= in_dim; j += 16) {
            __m256i xv = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(x_q + j)));
            __m256i b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(w0 + j)));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(xv, b0));
        }
        int32_t s0 = hsum_epi32_256(acc0);
        for (; j < in_dim; ++j) s0 += (int32_t)x_q[j] * (int32_t)w0[j];
        y[r] = (float)(s0 - x_zp * w_rowsum[r]) * (x_scale * w_scale[r]) + (bias ? bias[r] : 0.0f);
    }
#else
    for (; r < row_end; ++r) {
        const int8_t* w0 = w_q + (size_t)r * (size_t)in_dim;
        int32_t s0 = 0;
        for (int j = 0; j < in_dim; ++j) {
            s0 += (int32_t)x_q[j] * (int32_t)w0[j];
        }
        y[r] = (float)(s0 - x_zp * w_rowsum[r]) * (x_scale * w_scale[r]) + (bias ? bias[r] : 0.0f);
    }
#endif
}

/* --------------------------------------------------------------------------
 * 2. FP16 GEMV (4-row unrolled AVX-512 / AVX2+F16C+FMA — fast lm_head!)
 * -------------------------------------------------------------------------- */

void dicernn_gemv_f16_rows(
    const float*    x,
    const uint16_t* w_f16,
    const float*    bias,
    float*          y,
    int             in_dim,
    int             row_begin,
    int             row_end
) {
    int r = row_begin;
#if defined(DICERNN_USE_AVX512)
    for (; r + 4 <= row_end; r += 4) {
        const uint16_t* w0 = w_f16 + (size_t)(r + 0) * (size_t)in_dim;
        const uint16_t* w1 = w_f16 + (size_t)(r + 1) * (size_t)in_dim;
        const uint16_t* w2 = w_f16 + (size_t)(r + 2) * (size_t)in_dim;
        const uint16_t* w3 = w_f16 + (size_t)(r + 3) * (size_t)in_dim;

        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();

        int j = 0;
        for (; j + 16 <= in_dim; j += 16) {
            __m512 xv = _mm512_loadu_ps(x + j);
            a0 = _mm512_fmadd_ps(xv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(w0 + j))), a0);
            a1 = _mm512_fmadd_ps(xv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(w1 + j))), a1);
            a2 = _mm512_fmadd_ps(xv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(w2 + j))), a2);
            a3 = _mm512_fmadd_ps(xv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(w3 + j))), a3);
        }
        float s0 = _mm512_reduce_add_ps(a0);
        float s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2);
        float s3 = _mm512_reduce_add_ps(a3);
        for (; j < in_dim; ++j) {
            float xv = x[j];
            s0 += xv * dicernn_fp16_to_fp32(w0[j]);
            s1 += xv * dicernn_fp16_to_fp32(w1[j]);
            s2 += xv * dicernn_fp16_to_fp32(w2[j]);
            s3 += xv * dicernn_fp16_to_fp32(w3[j]);
        }
        y[r + 0] = s0 + (bias ? bias[r + 0] : 0.0f);
        y[r + 1] = s1 + (bias ? bias[r + 1] : 0.0f);
        y[r + 2] = s2 + (bias ? bias[r + 2] : 0.0f);
        y[r + 3] = s3 + (bias ? bias[r + 3] : 0.0f);
    }
    for (; r < row_end; ++r) {
        const uint16_t* w0 = w_f16 + (size_t)r * (size_t)in_dim;
        __m512 a0 = _mm512_setzero_ps();
        int j = 0;
        for (; j + 16 <= in_dim; j += 16) {
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(x + j), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(w0 + j))), a0);
        }
        float s0 = _mm512_reduce_add_ps(a0);
        for (; j < in_dim; ++j) s0 += x[j] * dicernn_fp16_to_fp32(w0[j]);
        y[r] = s0 + (bias ? bias[r] : 0.0f);
    }
#elif defined(DICERNN_USE_AVX2)
    for (; r + 4 <= row_end; r += 4) {
        const uint16_t* w0 = w_f16 + (size_t)(r + 0) * (size_t)in_dim;
        const uint16_t* w1 = w_f16 + (size_t)(r + 1) * (size_t)in_dim;
        const uint16_t* w2 = w_f16 + (size_t)(r + 2) * (size_t)in_dim;
        const uint16_t* w3 = w_f16 + (size_t)(r + 3) * (size_t)in_dim;

        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();

        int j = 0;
        for (; j + 8 <= in_dim; j += 8) {
            __m256 xv = _mm256_loadu_ps(x + j);
            a0 = _mm256_fmadd_ps(xv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w0 + j))), a0);
            a1 = _mm256_fmadd_ps(xv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w1 + j))), a1);
            a2 = _mm256_fmadd_ps(xv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w2 + j))), a2);
            a3 = _mm256_fmadd_ps(xv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w3 + j))), a3);
        }
        float s0 = hsum_ps_256(a0);
        float s1 = hsum_ps_256(a1);
        float s2 = hsum_ps_256(a2);
        float s3 = hsum_ps_256(a3);
        for (; j < in_dim; ++j) {
            float xv = x[j];
            s0 += xv * dicernn_fp16_to_fp32(w0[j]);
            s1 += xv * dicernn_fp16_to_fp32(w1[j]);
            s2 += xv * dicernn_fp16_to_fp32(w2[j]);
            s3 += xv * dicernn_fp16_to_fp32(w3[j]);
        }
        y[r + 0] = s0 + (bias ? bias[r + 0] : 0.0f);
        y[r + 1] = s1 + (bias ? bias[r + 1] : 0.0f);
        y[r + 2] = s2 + (bias ? bias[r + 2] : 0.0f);
        y[r + 3] = s3 + (bias ? bias[r + 3] : 0.0f);
    }
    for (; r < row_end; ++r) {
        const uint16_t* w0 = w_f16 + (size_t)r * (size_t)in_dim;
        __m256 a0 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= in_dim; j += 8) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + j), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w0 + j))), a0);
        }
        float s0 = hsum_ps_256(a0);
        for (; j < in_dim; ++j) s0 += x[j] * dicernn_fp16_to_fp32(w0[j]);
        y[r] = s0 + (bias ? bias[r] : 0.0f);
    }
#else
    for (; r < row_end; ++r) {
        const uint16_t* w0 = w_f16 + (size_t)r * (size_t)in_dim;
        float s0 = 0.0f;
        for (int j = 0; j < in_dim; ++j) s0 += x[j] * dicernn_fp16_to_fp32(w0[j]);
        y[r] = s0 + (bias ? bias[r] : 0.0f);
    }
#endif
}

/* --------------------------------------------------------------------------
 * 3. FP32 GEMV (4-row unrolled AVX-512 / AVX2+FMA)
 * -------------------------------------------------------------------------- */

void dicernn_gemv_f32_rows(
    const float* x,
    const float* w_f32,
    const float* bias,
    float*       y,
    int          in_dim,
    int          row_begin,
    int          row_end
) {
    int r = row_begin;
#if defined(DICERNN_USE_AVX512)
    for (; r + 4 <= row_end; r += 4) {
        const float* w0 = w_f32 + (size_t)(r + 0) * (size_t)in_dim;
        const float* w1 = w_f32 + (size_t)(r + 1) * (size_t)in_dim;
        const float* w2 = w_f32 + (size_t)(r + 2) * (size_t)in_dim;
        const float* w3 = w_f32 + (size_t)(r + 3) * (size_t)in_dim;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        int j = 0;
        for (; j + 16 <= in_dim; j += 16) {
            __m512 xv = _mm512_loadu_ps(x + j);
            a0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(w0 + j), a0);
            a1 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(w1 + j), a1);
            a2 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(w2 + j), a2);
            a3 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(w3 + j), a3);
        }
        float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
        for (; j < in_dim; ++j) {
            float xv = x[j];
            s0 += xv * w0[j]; s1 += xv * w1[j]; s2 += xv * w2[j]; s3 += xv * w3[j];
        }
        y[r + 0] = s0 + (bias ? bias[r + 0] : 0.0f);
        y[r + 1] = s1 + (bias ? bias[r + 1] : 0.0f);
        y[r + 2] = s2 + (bias ? bias[r + 2] : 0.0f);
        y[r + 3] = s3 + (bias ? bias[r + 3] : 0.0f);
    }
    for (; r < row_end; ++r) {
        const float* w0 = w_f32 + (size_t)r * (size_t)in_dim;
        __m512 a0 = _mm512_setzero_ps();
        int j = 0;
        for (; j + 16 <= in_dim; j += 16) a0 = _mm512_fmadd_ps(_mm512_loadu_ps(x + j), _mm512_loadu_ps(w0 + j), a0);
        float s0 = _mm512_reduce_add_ps(a0);
        for (; j < in_dim; ++j) s0 += x[j] * w0[j];
        y[r] = s0 + (bias ? bias[r] : 0.0f);
    }
#elif defined(DICERNN_USE_AVX2)
    for (; r + 4 <= row_end; r += 4) {
        const float* w0 = w_f32 + (size_t)(r + 0) * (size_t)in_dim;
        const float* w1 = w_f32 + (size_t)(r + 1) * (size_t)in_dim;
        const float* w2 = w_f32 + (size_t)(r + 2) * (size_t)in_dim;
        const float* w3 = w_f32 + (size_t)(r + 3) * (size_t)in_dim;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= in_dim; j += 8) {
            __m256 xv = _mm256_loadu_ps(x + j);
            a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w0 + j), a0);
            a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w1 + j), a1);
            a2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w2 + j), a2);
            a3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w3 + j), a3);
        }
        float s0 = hsum_ps_256(a0), s1 = hsum_ps_256(a1), s2 = hsum_ps_256(a2), s3 = hsum_ps_256(a3);
        for (; j < in_dim; ++j) {
            float xv = x[j];
            s0 += xv * w0[j]; s1 += xv * w1[j]; s2 += xv * w2[j]; s3 += xv * w3[j];
        }
        y[r + 0] = s0 + (bias ? bias[r + 0] : 0.0f);
        y[r + 1] = s1 + (bias ? bias[r + 1] : 0.0f);
        y[r + 2] = s2 + (bias ? bias[r + 2] : 0.0f);
        y[r + 3] = s3 + (bias ? bias[r + 3] : 0.0f);
    }
    for (; r < row_end; ++r) {
        const float* w0 = w_f32 + (size_t)r * (size_t)in_dim;
        __m256 a0 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= in_dim; j += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + j), _mm256_loadu_ps(w0 + j), a0);
        float s0 = hsum_ps_256(a0);
        for (; j < in_dim; ++j) s0 += x[j] * w0[j];
        y[r] = s0 + (bias ? bias[r] : 0.0f);
    }
#else
    for (; r < row_end; ++r) {
        const float* w0 = w_f32 + (size_t)r * (size_t)in_dim;
        float s0 = 0.0f;
        for (int j = 0; j < in_dim; ++j) s0 += x[j] * w0[j];
        y[r] = s0 + (bias ? bias[r] : 0.0f);
    }
#endif
}

/* --------------------------------------------------------------------------
 * 4. FP32 GEMM (Training Forward & Backward, AVX-512 / AVX2 + FMA)
 *    C[M, N] = (accum ? C : 0) + op(A)[M, K] * op(B)[K, N]
 * -------------------------------------------------------------------------- */

void dicernn_gemm_f32_rows(
    const float* A,
    const float* B,
    float*       C,
    int M, int N, int K,
    int transA, int transB, int accum,
    int m_begin, int m_end
) {
    (void)M;
    if (!transA && transB) {
        /* Common NN Forward & dW: A[M, K] @ B^T[K, N] where B is [N, K] */
        for (int i = m_begin; i < m_end; ++i) {
            const float* ai = A + (size_t)i * (size_t)K;
            float* ci = C + (size_t)i * (size_t)N;
            if (!accum) {
                dicernn_gemv_f32_rows(ai, B, NULL, ci, K, 0, N);
            } else {
                for (int j = 0; j < N; ++j) {
                    const float* bj = B + (size_t)j * (size_t)K;
                    int k = 0;
#if defined(DICERNN_USE_AVX512)
                    __m512 acc = _mm512_setzero_ps();
                    for (; k + 16 <= K; k += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(ai + k), _mm512_loadu_ps(bj + k), acc);
                    float s = _mm512_reduce_add_ps(acc);
#elif defined(DICERNN_USE_AVX2)
                    __m256 acc = _mm256_setzero_ps();
                    for (; k + 8 <= K; k += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(ai + k), _mm256_loadu_ps(bj + k), acc);
                    float s = hsum_ps_256(acc);
#else
                    float s = 0.0f;
#endif
                    for (; k < K; ++k) s += ai[k] * bj[k];
                    ci[j] += s;
                }
            }
        }
        return;
    }

    if (!transA && !transB) {
        /* Common NN Backward dX: A[M, K] @ B[K, N] -> outer-product row streaming (L1-optimal SIMD!) */
        for (int i = m_begin; i < m_end; ++i) {
            const float* ai = A + (size_t)i * (size_t)K;
            float* ci = C + (size_t)i * (size_t)N;
            if (!accum) memset(ci, 0, (size_t)N * sizeof(float));
            for (int k = 0; k < K; ++k) {
                float aik = ai[k];
                const float* bk = B + (size_t)k * (size_t)N;
                int j = 0;
#if defined(DICERNN_USE_AVX512)
                __m512 va = _mm512_set1_ps(aik);
                for (; j + 16 <= N; j += 16) {
                    _mm512_storeu_ps(ci + j, _mm512_fmadd_ps(va, _mm512_loadu_ps(bk + j), _mm512_loadu_ps(ci + j)));
                }
#elif defined(DICERNN_USE_AVX2)
                __m256 va = _mm256_set1_ps(aik);
                for (; j + 8 <= N; j += 8) {
                    _mm256_storeu_ps(ci + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(bk + j), _mm256_loadu_ps(ci + j)));
                }
#endif
                for (; j < N; ++j) ci[j] += aik * bk[j];
            }
        }
        return;
    }

    if (transA && !transB) {
        /* Common NN Backward dW: A^T[M, K] @ B[K, N] where A is [K, M] -> streaming over K! */
        for (int i = m_begin; i < m_end; ++i) {
            float* ci = C + (size_t)i * (size_t)N;
            if (!accum) memset(ci, 0, (size_t)N * sizeof(float));
        }
        for (int k = 0; k < K; ++k) {
            const float* ak = A + (size_t)k * (size_t)M;
            const float* bk = B + (size_t)k * (size_t)N;
            for (int i = m_begin; i < m_end; ++i) {
                float aki = ak[i];
                float* ci = C + (size_t)i * (size_t)N;
                int j = 0;
#if defined(DICERNN_USE_AVX512)
                __m512 va = _mm512_set1_ps(aki);
                for (; j + 16 <= N; j += 16) {
                    _mm512_storeu_ps(ci + j, _mm512_fmadd_ps(va, _mm512_loadu_ps(bk + j), _mm512_loadu_ps(ci + j)));
                }
#elif defined(DICERNN_USE_AVX2)
                __m256 va = _mm256_set1_ps(aki);
                for (; j + 8 <= N; j += 8) {
                    _mm256_storeu_ps(ci + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(bk + j), _mm256_loadu_ps(ci + j)));
                }
#endif
                for (; j < N; ++j) ci[j] += aki * bk[j];
            }
        }
        return;
    }

    /* transA && transB */
    for (int i = m_begin; i < m_end; ++i) {
        float* ci = C + (size_t)i * (size_t)N;
        for (int j = 0; j < N; ++j) {
            float s = accum ? ci[j] : 0.0f;
            for (int k = 0; k < K; ++k) s += A[(size_t)k * (size_t)M + i] * B[(size_t)j * (size_t)K + k];
            ci[j] = s;
        }
    }
}

/* --------------------------------------------------------------------------
 * Normalization & Elementwise Ops
 * -------------------------------------------------------------------------- */

void dicernn_rmsnorm(const float* x, const float* w, float* out, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    if (w) {
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv;
    }
}

void dicernn_layernorm(const float* x, const float* w, const float* b, float* out, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += (double)x[i];
    double mean = sum / (double)n;
    double var = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = (double)x[i] - mean;
        var += d * d;
    }
    float inv = 1.0f / sqrtf((float)(var / (double)n) + eps);
    for (int i = 0; i < n; ++i) {
        float v = (x[i] - (float)mean) * inv;
        if (w) v *= w[i];
        if (b) v += b[i];
        out[i] = v;
    }
}

void dicernn_l2norm_heads(float* x, int n_heads, int head_dim, float eps) {
    for (int h = 0; h < n_heads; ++h) {
        float* ptr = x + h * head_dim;
        float ss = 0.0f;
        for (int i = 0; i < head_dim; ++i) ss += ptr[i] * ptr[i];
        float inv = 1.0f / sqrtf(ss + eps);
        for (int i = 0; i < head_dim; ++i) ptr[i] *= inv;
    }
}

void dicernn_silu_inplace(float* x, int n) {
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        if (v < -80.0f) {
            x[i] = 0.0f;
        } else if (v > 80.0f) {
            x[i] = v;
        } else {
            x[i] = v / (1.0f + expf(-v));
        }
    }
}

void dicernn_swiglu_mul(const float* gate_up, float* out, int d_ff) {
    const float* up = gate_up + d_ff;
    for (int i = 0; i < d_ff; ++i) {
        float g = gate_up[i];
        float sg = (g < -80.0f) ? 0.0f : ((g > 80.0f) ? g : (g / (1.0f + expf(-g))));
        out[i] = sg * up[i];
    }
}

void dicernn_softmax(const float* x, float* out, int n) {
    float mx = x[0];
    for (int i = 1; i < n; ++i) if (x[i] > mx) mx = x[i];
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        float e = expf(x[i] - mx);
        out[i] = e;
        sum += (double)e;
    }
    float inv = (float)(1.0 / (sum > 1e-30 ? sum : 1e-30));
    for (int i = 0; i < n; ++i) out[i] *= inv;
}

float dicernn_vec_rms(const float* x, int n) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    return sqrtf((float)(ss / (double)n));
}

/* --------------------------------------------------------------------------
 * Pure-RNN Per-Head Recurrent State Step Kernels (Dh x Dh in L1 cache!)
 * -------------------------------------------------------------------------- */

void dicernn_gendelta_head_step(
    float*       S,
    const float* q,
    const float* k,
    const float* a,
    const float* v,
    const float* gamma,
    float        be,
    float        bw,
    float*       y_out,
    int          dh
) {
    float pr[256];
    memset(pr, 0, (size_t)dh * sizeof(float));
    memset(y_out, 0, (size_t)dh * sizeof(float));

    /* Pass 1: Sd = diag(gamma)*S ; pr = a^T Sd */
    for (int r = 0; r < dh; ++r) {
        float* row = S + r * dh;
        float  gr  = gamma[r];
        float  ar  = a[r];
        int c = 0;
#if defined(DICERNN_USE_AVX512)
        __m512 vgr = _mm512_set1_ps(gr);
        __m512 var = _mm512_set1_ps(ar);
        for (; c + 16 <= dh; c += 16) {
            __m512 sv = _mm512_mul_ps(_mm512_loadu_ps(row + c), vgr);
            _mm512_storeu_ps(row + c, sv);
            _mm512_storeu_ps(pr + c, _mm512_fmadd_ps(var, sv, _mm512_loadu_ps(pr + c)));
        }
#elif defined(DICERNN_USE_AVX2)
        __m256 vgr = _mm256_set1_ps(gr);
        __m256 var = _mm256_set1_ps(ar);
        for (; c + 8 <= dh; c += 8) {
            __m256 sv = _mm256_mul_ps(_mm256_loadu_ps(row + c), vgr);
            _mm256_storeu_ps(row + c, sv);
            _mm256_storeu_ps(pr + c, _mm256_fmadd_ps(var, sv, _mm256_loadu_ps(pr + c)));
        }
#endif
        for (; c < dh; ++c) {
            float sv = row[c] * gr;
            row[c] = sv;
            pr[c] += ar * sv;
        }
    }

    /* Pass 2: S = Sd - (be*a)*pr^T + (bw*k)*v^T ; y = q^T S */
    for (int r = 0; r < dh; ++r) {
        float* row = S + r * dh;
        float  ae  = -be * a[r];
        float  kw  = bw * k[r];
        float  qr  = q[r];
        int c = 0;
#if defined(DICERNN_USE_AVX512)
        __m512 vae = _mm512_set1_ps(ae);
        __m512 vkw = _mm512_set1_ps(kw);
        __m512 vqr = _mm512_set1_ps(qr);
        for (; c + 16 <= dh; c += 16) {
            __m512 sv = _mm512_loadu_ps(row + c);
            sv = _mm512_fmadd_ps(vae, _mm512_loadu_ps(pr + c), sv);
            sv = _mm512_fmadd_ps(vkw, _mm512_loadu_ps(v + c), sv);
            _mm512_storeu_ps(row + c, sv);
            _mm512_storeu_ps(y_out + c, _mm512_fmadd_ps(vqr, sv, _mm512_loadu_ps(y_out + c)));
        }
#elif defined(DICERNN_USE_AVX2)
        __m256 vae = _mm256_set1_ps(ae);
        __m256 vkw = _mm256_set1_ps(kw);
        __m256 vqr = _mm256_set1_ps(qr);
        for (; c + 8 <= dh; c += 8) {
            __m256 sv = _mm256_loadu_ps(row + c);
            sv = _mm256_fmadd_ps(vae, _mm256_loadu_ps(pr + c), sv);
            sv = _mm256_fmadd_ps(vkw, _mm256_loadu_ps(v + c), sv);
            _mm256_storeu_ps(row + c, sv);
            _mm256_storeu_ps(y_out + c, _mm256_fmadd_ps(vqr, sv, _mm256_loadu_ps(y_out + c)));
        }
#endif
        for (; c < dh; ++c) {
            float sv = row[c] + ae * pr[c] + kw * v[c];
            row[c] = sv;
            y_out[c] += qr * sv;
        }
    }
}

void dicernn_kda_head_step(
    float*       S,
    const float* q,
    const float* k,
    const float* v,
    const float* gamma,
    float        beta,
    float*       y_out,
    int          dh
) {
    float pr[256];
    float dl[256];
    memset(pr, 0, (size_t)dh * sizeof(float));
    memset(y_out, 0, (size_t)dh * sizeof(float));

    for (int r = 0; r < dh; ++r) {
        float* row = S + r * dh;
        float gr = gamma[r], kr = k[r];
        for (int c = 0; c < dh; ++c) {
            float sv = row[c] * gr;
            row[c] = sv;
            pr[c] += kr * sv;
        }
    }
    for (int c = 0; c < dh; ++c) dl[c] = beta * (v[c] - pr[c]);
    for (int r = 0; r < dh; ++r) {
        float* row = S + r * dh;
        float kr = k[r], qr = q[r];
        for (int c = 0; c < dh; ++c) {
            float sv = row[c] + kr * dl[c];
            row[c] = sv;
            y_out[c] += qr * sv;
        }
    }
}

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
) {
    float pr[256];
    float dl[256];
    memset(pr, 0, (size_t)dh * sizeof(float));
    memset(y_out, 0, (size_t)dh * sizeof(float));

    for (int r = 0; r < dh; ++r) {
        float* row = S + r * dh;
        float gr = gamma[r], kr = k[r];
        for (int c = 0; c < dh; ++c) {
            float sv = row[c] * gr;
            row[c] = sv;
            pr[c] += kr * sv;
        }
    }
    for (int c = 0; c < dh; ++c) dl[c] = beta * (v[c] - pr[c]);
    for (int r = 0; r < dh; ++r) {
        float* srow = S + r * dh;
        float* mrow = M + r * dh;
        float kr = k[r], qr = q[r];
        for (int c = 0; c < dh; ++c) {
            float mv = eta * mrow[c] + kr * dl[c];
            float sv = srow[c] + mv;
            mrow[c] = mv;
            srow[c] = sv;
            y_out[c] += qr * sv;
        }
    }
}
