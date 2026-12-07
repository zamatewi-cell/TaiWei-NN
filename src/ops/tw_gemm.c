/**
 * @file tw_gemm.c
 * @brief 【太微算核 / TaiWei-NN】INT8 全整数向量点积与量化矩阵乘法三档加速内核
 *
 * 本文件实现 tw_ops.h 声明的 6 个核心计算原语：
 *   - tw_dot_i8_scalar  / tw_dot_i8_fast  / tw_dot_i8_simd
 *   - tw_gemm_i8_i32_scalar / tw_gemm_i8_i32_fast / tw_gemm_i8_i32_simd
 *
 * 核心设计保证：
 *   1. 纯 C99（兼顾 MSVC C11 /W4 /WX 与 GCC/Clang -std=c99 -Wall -Wextra -Werror），零第三方依赖；
 *   2. 全程零动态内存分配（零 malloc/free）、零 VLA、零浮点运算、零有符号整数溢出 UB；
 *   3. 三档后端（SCALAR / FAST / SIMD）数学严格等价，输出逐 bit 100% 完全一致：
 *      - SCALAR：清晰可读的纯标量参考实现，直接适用于任意裸机 MCU；
 *      - FAST  ：4x4 寄存器分块 GEMM + 预计算权重行和（零点补偿外提）+ 4 路循环展开；
 *      - SIMD  ：自动检测 __AVX2__（使用 _mm256_cvtepi8_epi16 + _mm256_madd_epi16 精确无饱和累加，
 *                2x4 与 1x4 寄存器微内核）及 __ARM_NEON（vmull_s8 + vpadalq_s16）；无 SIMD 时回退 FAST。
 */

#include <stddef.h>
#include <stdint.h>

#include "tw_ops.h"

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

/* =========================================================================
 * 内部辅助函数：量化结果写回、权重行和预计算、SIMD 水平归约
 * ========================================================================= */

/** 将单个 int32 累加值重缩放、加输出零点并融合激活截断为 int8 */
static inline int8_t tw_gemm_finalize_i8(
    int32_t                  acc,
    const tw_requant_param_t *rq,
    int32_t                  out_zp,
    int8_t                   act_min,
    int8_t                   act_max) {
    int32_t q = tw_requantize_q31(acc, rq->mult, rq->shift) + out_zp;
    return tw_clamp_i8(q, act_min, act_max);
}

/** 内部标量计算单行权重元素和 sum_{k=0..K-1}(row[k])，用于零点补偿外提 */
static int32_t tw_row_sum_i8_fast(const int8_t *row, int32_t len) {
    int32_t s0 = 0;
    int32_t s1 = 0;
    int32_t s2 = 0;
    int32_t s3 = 0;
    int32_t k  = 0;

    for (; k + 4 <= len; k += 4) {
        s0 += (int32_t)row[k];
        s1 += (int32_t)row[k + 1];
        s2 += (int32_t)row[k + 2];
        s3 += (int32_t)row[k + 3];
    }
    for (; k < len; ++k) {
        s0 += (int32_t)row[k];
    }
    return (s0 + s1) + (s2 + s3);
}

/** 根据 bias 与权重行和计算 64 位等效偏置（防止中间项 32 位溢出 UB） */
static inline int64_t tw_make_eff_bias64(
    const int32_t *bias,
    int32_t        col,
    int32_t        a_zp,
    int32_t        b_sum) {
    int64_t b0 = (bias != NULL) ? (int64_t)bias[col] : 0LL;
    return b0 - (int64_t)a_zp * (int64_t)b_sum;
}

#if defined(__AVX2__)

/** AVX2 辅助：将单个 __m256i（8 个 int32）精确水平求和为 int32 */
static inline int32_t tw_avx2_hsum_epi32(__m256i v) {
    __m128i lo  = _mm256_castsi256_si128(v);
    __m128i hi  = _mm256_extracti128_si256(v, 1);
    __m128i s4  = _mm_add_epi32(lo, hi);
    __m128i s2  = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
    __m128i s1  = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
    return _mm_cvtsi128_si32(s1);
}

/**
 * @brief AVX2 辅助：将 4 个 __m256i 累加器并行水平归约并输出到 4 元数组 out[0..3]
 *
 * 等价于 out[i] = tw_avx2_hsum_epi32(c_i) (i = 0..3)，仅需 3 次 hadd + 1 次 128 位加法。
 */
static inline void tw_avx2_hsum4_epi32(
    __m256i c0,
    __m256i c1,
    __m256i c2,
    __m256i c3,
    int32_t out[4]) {
    __m256i t01   = _mm256_hadd_epi32(c0, c1);
    __m256i t23   = _mm256_hadd_epi32(c2, c3);
    __m256i t0123 = _mm256_hadd_epi32(t01, t23);
    __m128i lo    = _mm256_castsi256_si128(t0123);
    __m128i hi    = _mm256_extracti128_si256(t0123, 1);
    __m128i sum4  = _mm_add_epi32(lo, hi);
    _mm_storeu_si128((__m128i *)(void *)out, sum4);
}

/**
 * @brief SSE 辅助：将 4 个 __m128i（各含 4 个 int32）并行水平归约并累加至 sum[0..3]
 *
 * 兼容全部 GCC/Clang/MSVC 版本，避免依赖较新编译器才提供的 _mm256_zextsi128_si256。
 */
static inline void tw_sse_hsum4_add_epi32(
    __m128i p0,
    __m128i p1,
    __m128i p2,
    __m128i p3,
    int32_t sum[4]) {
    __m128i t01   = _mm_hadd_epi32(p0, p1);
    __m128i t23   = _mm_hadd_epi32(p2, p3);
    __m128i t0123 = _mm_hadd_epi32(t01, t23);
    __m128i cur   = _mm_loadu_si128((const __m128i *)(const void *)sum);
    _mm_storeu_si128((__m128i *)(void *)sum, _mm_add_epi32(cur, t0123));
}

/** AVX2 加速计算单行 int8 元素之和 */
static int32_t tw_row_sum_i8_avx2(const int8_t *row, int32_t len) {
    __m256i v_ones = _mm256_set1_epi16(1);
    __m256i v_acc  = _mm256_setzero_si256();
    int32_t k      = 0;
    int32_t sum;

    for (; k + 16 <= len; k += 16) {
        __m128i raw  = _mm_loadu_si128((const __m128i *)(const void *)(row + k));
        __m256i v16  = _mm256_cvtepi8_epi16(raw);
        __m256i pair = _mm256_madd_epi16(v16, v_ones);
        v_acc = _mm256_add_epi32(v_acc, pair);
    }

    sum = tw_avx2_hsum_epi32(v_acc);
    for (; k < len; ++k) {
        sum += (int32_t)row[k];
    }
    return sum;
}

#elif defined(__ARM_NEON) || defined(__ARM_NEON__)

/** ARM NEON 辅助：将 int32x4_t 水平求和（兼容 ARMv7 与 AArch64） */
static inline int32_t tw_neon_hsum_s32(int32x4_t v) {
    int32x2_t lo = vget_low_s32(v);
    int32x2_t hi = vget_high_s32(v);
    int32x2_t s2 = vadd_s32(lo, hi);
    int32x2_t s1 = vpadd_s32(s2, s2);
    return vget_lane_s32(s1, 0);
}

/** ARM NEON 加速计算单行 int8 元素之和 */
static int32_t tw_row_sum_i8_neon(const int8_t *row, int32_t len) {
    int32x4_t v_acc = vdupq_n_s32(0);
    int32_t   k     = 0;
    int32_t   sum;

    for (; k + 16 <= len; k += 16) {
        int8x16_t raw = vld1q_s8(row + k);
        int16x8_t p16 = vpaddlq_s8(raw);
        v_acc = vpadalq_s16(v_acc, p16);
    }

    sum = tw_neon_hsum_s32(v_acc);
    for (; k < len; ++k) {
        sum += (int32_t)row[k];
    }
    return sum;
}

#endif /* SIMD 辅助函数结束 */

/* =========================================================================
 * 一、INT8 向量点积原语（SCALAR / FAST / SIMD 三档严格逐 bit 一致）
 * ========================================================================= */

int32_t tw_dot_i8_scalar(const int8_t *a, const int8_t *b, int32_t len, int32_t a_zp) {
    int64_t acc = 0LL;
    int32_t i;

    if (a == NULL || b == NULL || len <= 0) {
        return 0;
    }

    for (i = 0; i < len; ++i) {
        acc += (int64_t)((int32_t)a[i] - a_zp) * (int64_t)b[i];
    }
    return (int32_t)acc;
}

int32_t tw_dot_i8_fast(const int8_t *a, const int8_t *b, int32_t len, int32_t a_zp) {
    int32_t dot0  = 0;
    int32_t dot1  = 0;
    int32_t dot2  = 0;
    int32_t dot3  = 0;
    int32_t bsum0 = 0;
    int32_t bsum1 = 0;
    int32_t bsum2 = 0;
    int32_t bsum3 = 0;
    int32_t i     = 0;
    int64_t total_dot;
    int64_t total_bsum;

    if (a == NULL || b == NULL || len <= 0) {
        return 0;
    }

    if (a_zp == 0) {
        for (; i + 4 <= len; i += 4) {
            dot0 += (int32_t)a[i]     * (int32_t)b[i];
            dot1 += (int32_t)a[i + 1] * (int32_t)b[i + 1];
            dot2 += (int32_t)a[i + 2] * (int32_t)b[i + 2];
            dot3 += (int32_t)a[i + 3] * (int32_t)b[i + 3];
        }
        for (; i < len; ++i) {
            dot0 += (int32_t)a[i] * (int32_t)b[i];
        }
        return (dot0 + dot1) + (dot2 + dot3);
    }

    for (; i + 4 <= len; i += 4) {
        int32_t b0 = (int32_t)b[i];
        int32_t b1 = (int32_t)b[i + 1];
        int32_t b2 = (int32_t)b[i + 2];
        int32_t b3 = (int32_t)b[i + 3];

        dot0  += (int32_t)a[i]     * b0;
        dot1  += (int32_t)a[i + 1] * b1;
        dot2  += (int32_t)a[i + 2] * b2;
        dot3  += (int32_t)a[i + 3] * b3;
        bsum0 += b0;
        bsum1 += b1;
        bsum2 += b2;
        bsum3 += b3;
    }
    for (; i < len; ++i) {
        int32_t bv = (int32_t)b[i];
        dot0  += (int32_t)a[i] * bv;
        bsum0 += bv;
    }

    total_dot  = (int64_t)(dot0 + dot1) + (int64_t)(dot2 + dot3);
    total_bsum = (int64_t)(bsum0 + bsum1) + (int64_t)(bsum2 + bsum3);
    return (int32_t)(total_dot - (int64_t)a_zp * total_bsum);
}

int32_t tw_dot_i8_simd(const int8_t *a, const int8_t *b, int32_t len, int32_t a_zp) {
    if (a == NULL || b == NULL || len <= 0) {
        return 0;
    }

#if defined(__AVX2__)
    {
        /*
         * 使用 _mm256_cvtepi8_epi16 符号扩展后调用 _mm256_madd_epi16：
         * 单项乘积值域 [-16256, 16384]，两项之和 [-32512, 32768] 远小于 int32 范围，
         * 100% 杜绝 _mm256_maddubs_epi16 风格的 16 位饱和误差。
         */
        __m256i v_dot  = _mm256_setzero_si256();
        __m256i v_bsum = _mm256_setzero_si256();
        __m256i v_ones = _mm256_set1_epi16(1);
        int32_t i      = 0;
        int64_t dot_ab;
        int64_t b_sum;

        if (a_zp == 0) {
            for (; i + 16 <= len; i += 16) {
                __m256i va = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(a + i)));
                __m256i vb = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b + i)));
                v_dot = _mm256_add_epi32(v_dot, _mm256_madd_epi16(va, vb));
            }
            dot_ab = (int64_t)tw_avx2_hsum_epi32(v_dot);

            if (i + 8 <= len) {
                __m128i va8  = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(const void *)(a + i)));
                __m128i vb8  = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(const void *)(b + i)));
                __m128i p4   = _mm_madd_epi16(va8, vb8);
                __m128i s2   = _mm_add_epi32(p4, _mm_srli_si128(p4, 8));
                __m128i s1   = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
                dot_ab += (int64_t)_mm_cvtsi128_si32(s1);
                i += 8;
            }
            for (; i < len; ++i) {
                dot_ab += (int64_t)((int32_t)a[i] * (int32_t)b[i]);
            }
            return (int32_t)dot_ab;
        }

        for (; i + 16 <= len; i += 16) {
            __m256i va = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(a + i)));
            __m256i vb = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b + i)));
            v_dot  = _mm256_add_epi32(v_dot,  _mm256_madd_epi16(va, vb));
            v_bsum = _mm256_add_epi32(v_bsum, _mm256_madd_epi16(vb, v_ones));
        }

        dot_ab = (int64_t)tw_avx2_hsum_epi32(v_dot);
        b_sum  = (int64_t)tw_avx2_hsum_epi32(v_bsum);

        if (i + 8 <= len) {
            __m128i va8    = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(const void *)(a + i)));
            __m128i vb8    = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(const void *)(b + i)));
            __m128i ones8  = _mm_set1_epi16(1);
            __m128i p4     = _mm_madd_epi16(va8, vb8);
            __m128i bs4    = _mm_madd_epi16(vb8, ones8);
            __m128i p2     = _mm_add_epi32(p4, _mm_srli_si128(p4, 8));
            __m128i bs2    = _mm_add_epi32(bs4, _mm_srli_si128(bs4, 8));
            dot_ab += (int64_t)_mm_cvtsi128_si32(_mm_add_epi32(p2, _mm_srli_si128(p2, 4)));
            b_sum  += (int64_t)_mm_cvtsi128_si32(_mm_add_epi32(bs2, _mm_srli_si128(bs2, 4)));
            i += 8;
        }
        for (; i < len; ++i) {
            int32_t bv = (int32_t)b[i];
            dot_ab += (int64_t)((int32_t)a[i] * bv);
            b_sum  += (int64_t)bv;
        }

        return (int32_t)(dot_ab - (int64_t)a_zp * b_sum);
    }
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    {
        int32x4_t v_dot  = vdupq_n_s32(0);
        int32x4_t v_bsum = vdupq_n_s32(0);
        int32_t   i      = 0;
        int64_t   dot_ab;
        int64_t   b_sum;

        for (; i + 16 <= len; i += 16) {
            int8x16_t va  = vld1q_s8(a + i);
            int8x16_t vb  = vld1q_s8(b + i);
            int16x8_t plo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
            int16x8_t phi = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
            v_dot = vpadalq_s16(v_dot, plo);
            v_dot = vpadalq_s16(v_dot, phi);
            if (a_zp != 0) {
                v_bsum = vpadalq_s16(v_bsum, vpaddlq_s8(vb));
            }
        }
        if (i + 8 <= len) {
            int8x8_t  va8 = vld1_s8(a + i);
            int8x8_t  vb8 = vld1_s8(b + i);
            int16x8_t p16 = vmull_s8(va8, vb8);
            v_dot = vpadalq_s16(v_dot, p16);
            if (a_zp != 0) {
                int16x4_t s16 = vpaddl_s8(vb8);
                v_bsum = vaddq_s32(v_bsum, vmovl_s16(s16));
            }
            i += 8;
        }

        dot_ab = (int64_t)tw_neon_hsum_s32(v_dot);
        b_sum  = (int64_t)tw_neon_hsum_s32(v_bsum);

        for (; i < len; ++i) {
            int32_t bv = (int32_t)b[i];
            dot_ab += (int64_t)((int32_t)a[i] * bv);
            b_sum  += (int64_t)bv;
        }

        return (int32_t)(dot_ab - (int64_t)a_zp * b_sum);
    }
#else
    return tw_dot_i8_fast(a, b, len, a_zp);
#endif
}

/* =========================================================================
 * 二、INT8 量化矩阵乘法 GEMM 原语（SCALAR / FAST / SIMD 三档逐 bit 一致）
 * ========================================================================= */

void tw_gemm_i8_i32_scalar(
    int32_t M, int32_t N, int32_t K,
    const int8_t *A, int32_t lda, int32_t a_zp,
    const int8_t *B, int32_t ldb,
    const int32_t *bias,
    const tw_requant_param_t *rq,
    int32_t out_zp, int8_t act_min, int8_t act_max,
    int8_t *C, int32_t ldc) {
    int32_t m;
    int32_t n;
    int32_t k;

    if (M <= 0 || N <= 0 || K < 0 ||
        A == NULL || B == NULL || rq == NULL || C == NULL) {
        return;
    }

    for (m = 0; m < M; ++m) {
        const int8_t *a_row = A + (size_t)m * (size_t)lda;
        int8_t       *c_row = C + (size_t)m * (size_t)ldc;

        for (n = 0; n < N; ++n) {
            const int8_t *b_row = B + (size_t)n * (size_t)ldb;
            int64_t       acc   = (bias != NULL) ? (int64_t)bias[n] : 0LL;

            for (k = 0; k < K; ++k) {
                acc += (int64_t)((int32_t)a_row[k] - a_zp) * (int64_t)b_row[k];
            }

            c_row[n] = tw_gemm_finalize_i8((int32_t)acc, &rq[n], out_zp, act_min, act_max);
        }
    }
}

void tw_gemm_i8_i32_fast(
    int32_t M, int32_t N, int32_t K,
    const int8_t *A, int32_t lda, int32_t a_zp,
    const int8_t *B, int32_t ldb,
    const int32_t *bias,
    const tw_requant_param_t *rq,
    int32_t out_zp, int8_t act_min, int8_t act_max,
    int8_t *C, int32_t ldc) {
    int32_t n = 0;

    if (M <= 0 || N <= 0 || K < 0 ||
        A == NULL || B == NULL || rq == NULL || C == NULL) {
        return;
    }

    /* 主循环：N 方向每次 4 列一组，将权重行和零点补偿外提到 M 循环之外 */
    for (; n + 4 <= N; n += 4) {
        const int8_t *b0 = B + (size_t)(n + 0) * (size_t)ldb;
        const int8_t *b1 = B + (size_t)(n + 1) * (size_t)ldb;
        const int8_t *b2 = B + (size_t)(n + 2) * (size_t)ldb;
        const int8_t *b3 = B + (size_t)(n + 3) * (size_t)ldb;
        int64_t       eff_b0;
        int64_t       eff_b1;
        int64_t       eff_b2;
        int64_t       eff_b3;
        int32_t       m = 0;

        if (a_zp != 0) {
            eff_b0 = tw_make_eff_bias64(bias, n + 0, a_zp, tw_row_sum_i8_fast(b0, K));
            eff_b1 = tw_make_eff_bias64(bias, n + 1, a_zp, tw_row_sum_i8_fast(b1, K));
            eff_b2 = tw_make_eff_bias64(bias, n + 2, a_zp, tw_row_sum_i8_fast(b2, K));
            eff_b3 = tw_make_eff_bias64(bias, n + 3, a_zp, tw_row_sum_i8_fast(b3, K));
        } else {
            eff_b0 = (bias != NULL) ? (int64_t)bias[n + 0] : 0LL;
            eff_b1 = (bias != NULL) ? (int64_t)bias[n + 1] : 0LL;
            eff_b2 = (bias != NULL) ? (int64_t)bias[n + 2] : 0LL;
            eff_b3 = (bias != NULL) ? (int64_t)bias[n + 3] : 0LL;
        }

        /* 4x4 寄存器分块微内核：每读取 4 个 A + 4 个 B 完成 16 次乘加，显著降低 L1 缓存缺失 */
        for (; m + 4 <= M; m += 4) {
            const int8_t *a0 = A + (size_t)(m + 0) * (size_t)lda;
            const int8_t *a1 = A + (size_t)(m + 1) * (size_t)lda;
            const int8_t *a2 = A + (size_t)(m + 2) * (size_t)lda;
            const int8_t *a3 = A + (size_t)(m + 3) * (size_t)lda;

            int32_t c00 = 0, c01 = 0, c02 = 0, c03 = 0;
            int32_t c10 = 0, c11 = 0, c12 = 0, c13 = 0;
            int32_t c20 = 0, c21 = 0, c22 = 0, c23 = 0;
            int32_t c30 = 0, c31 = 0, c32 = 0, c33 = 0;
            int32_t k   = 0;

            for (; k + 2 <= K; k += 2) {
                int32_t av0_0 = (int32_t)a0[k],     av0_1 = (int32_t)a0[k + 1];
                int32_t av1_0 = (int32_t)a1[k],     av1_1 = (int32_t)a1[k + 1];
                int32_t av2_0 = (int32_t)a2[k],     av2_1 = (int32_t)a2[k + 1];
                int32_t av3_0 = (int32_t)a3[k],     av3_1 = (int32_t)a3[k + 1];

                int32_t bv0_0 = (int32_t)b0[k],     bv0_1 = (int32_t)b0[k + 1];
                int32_t bv1_0 = (int32_t)b1[k],     bv1_1 = (int32_t)b1[k + 1];
                int32_t bv2_0 = (int32_t)b2[k],     bv2_1 = (int32_t)b2[k + 1];
                int32_t bv3_0 = (int32_t)b3[k],     bv3_1 = (int32_t)b3[k + 1];

                c00 += av0_0 * bv0_0 + av0_1 * bv0_1;
                c01 += av0_0 * bv1_0 + av0_1 * bv1_1;
                c02 += av0_0 * bv2_0 + av0_1 * bv2_1;
                c03 += av0_0 * bv3_0 + av0_1 * bv3_1;

                c10 += av1_0 * bv0_0 + av1_1 * bv0_1;
                c11 += av1_0 * bv1_0 + av1_1 * bv1_1;
                c12 += av1_0 * bv2_0 + av1_1 * bv2_1;
                c13 += av1_0 * bv3_0 + av1_1 * bv3_1;

                c20 += av2_0 * bv0_0 + av2_1 * bv0_1;
                c21 += av2_0 * bv1_0 + av2_1 * bv1_1;
                c22 += av2_0 * bv2_0 + av2_1 * bv2_1;
                c23 += av2_0 * bv3_0 + av2_1 * bv3_1;

                c30 += av3_0 * bv0_0 + av3_1 * bv0_1;
                c31 += av3_0 * bv1_0 + av3_1 * bv1_1;
                c32 += av3_0 * bv2_0 + av3_1 * bv2_1;
                c33 += av3_0 * bv3_0 + av3_1 * bv3_1;
            }
            if (k < K) {
                int32_t av0 = (int32_t)a0[k];
                int32_t av1 = (int32_t)a1[k];
                int32_t av2 = (int32_t)a2[k];
                int32_t av3 = (int32_t)a3[k];
                int32_t bv0 = (int32_t)b0[k];
                int32_t bv1 = (int32_t)b1[k];
                int32_t bv2 = (int32_t)b2[k];
                int32_t bv3 = (int32_t)b3[k];

                c00 += av0 * bv0; c01 += av0 * bv1; c02 += av0 * bv2; c03 += av0 * bv3;
                c10 += av1 * bv0; c11 += av1 * bv1; c12 += av1 * bv2; c13 += av1 * bv3;
                c20 += av2 * bv0; c21 += av2 * bv1; c22 += av2 * bv2; c23 += av2 * bv3;
                c30 += av3 * bv0; c31 += av3 * bv1; c32 += av3 * bv2; c33 += av3 * bv3;
            }

            {
                int8_t *r0 = C + (size_t)(m + 0) * (size_t)ldc + (size_t)n;
                int8_t *r1 = C + (size_t)(m + 1) * (size_t)ldc + (size_t)n;
                int8_t *r2 = C + (size_t)(m + 2) * (size_t)ldc + (size_t)n;
                int8_t *r3 = C + (size_t)(m + 3) * (size_t)ldc + (size_t)n;

                r0[0] = tw_gemm_finalize_i8((int32_t)(eff_b0 + (int64_t)c00), &rq[n + 0], out_zp, act_min, act_max);
                r0[1] = tw_gemm_finalize_i8((int32_t)(eff_b1 + (int64_t)c01), &rq[n + 1], out_zp, act_min, act_max);
                r0[2] = tw_gemm_finalize_i8((int32_t)(eff_b2 + (int64_t)c02), &rq[n + 2], out_zp, act_min, act_max);
                r0[3] = tw_gemm_finalize_i8((int32_t)(eff_b3 + (int64_t)c03), &rq[n + 3], out_zp, act_min, act_max);

                r1[0] = tw_gemm_finalize_i8((int32_t)(eff_b0 + (int64_t)c10), &rq[n + 0], out_zp, act_min, act_max);
                r1[1] = tw_gemm_finalize_i8((int32_t)(eff_b1 + (int64_t)c11), &rq[n + 1], out_zp, act_min, act_max);
                r1[2] = tw_gemm_finalize_i8((int32_t)(eff_b2 + (int64_t)c12), &rq[n + 2], out_zp, act_min, act_max);
                r1[3] = tw_gemm_finalize_i8((int32_t)(eff_b3 + (int64_t)c13), &rq[n + 3], out_zp, act_min, act_max);

                r2[0] = tw_gemm_finalize_i8((int32_t)(eff_b0 + (int64_t)c20), &rq[n + 0], out_zp, act_min, act_max);
                r2[1] = tw_gemm_finalize_i8((int32_t)(eff_b1 + (int64_t)c21), &rq[n + 1], out_zp, act_min, act_max);
                r2[2] = tw_gemm_finalize_i8((int32_t)(eff_b2 + (int64_t)c22), &rq[n + 2], out_zp, act_min, act_max);
                r2[3] = tw_gemm_finalize_i8((int32_t)(eff_b3 + (int64_t)c23), &rq[n + 3], out_zp, act_min, act_max);

                r3[0] = tw_gemm_finalize_i8((int32_t)(eff_b0 + (int64_t)c30), &rq[n + 0], out_zp, act_min, act_max);
                r3[1] = tw_gemm_finalize_i8((int32_t)(eff_b1 + (int64_t)c31), &rq[n + 1], out_zp, act_min, act_max);
                r3[2] = tw_gemm_finalize_i8((int32_t)(eff_b2 + (int64_t)c32), &rq[n + 2], out_zp, act_min, act_max);
                r3[3] = tw_gemm_finalize_i8((int32_t)(eff_b3 + (int64_t)c33), &rq[n + 3], out_zp, act_min, act_max);
            }
        }

        /* 1x4 尾行微内核（亦服务于 FC 单样本 N=1 的 4 路并行输出通道加速） */
        for (; m < M; ++m) {
            const int8_t *a0 = A + (size_t)m * (size_t)lda;
            int8_t       *r0 = C + (size_t)m * (size_t)ldc + (size_t)n;
            int32_t       c0 = 0;
            int32_t       c1 = 0;
            int32_t       c2 = 0;
            int32_t       c3 = 0;
            int32_t       k  = 0;

            for (; k + 4 <= K; k += 4) {
                int32_t av0 = (int32_t)a0[k];
                int32_t av1 = (int32_t)a0[k + 1];
                int32_t av2 = (int32_t)a0[k + 2];
                int32_t av3 = (int32_t)a0[k + 3];

                c0 += av0 * (int32_t)b0[k] + av1 * (int32_t)b0[k + 1] + av2 * (int32_t)b0[k + 2] + av3 * (int32_t)b0[k + 3];
                c1 += av0 * (int32_t)b1[k] + av1 * (int32_t)b1[k + 1] + av2 * (int32_t)b1[k + 2] + av3 * (int32_t)b1[k + 3];
                c2 += av0 * (int32_t)b2[k] + av1 * (int32_t)b2[k + 1] + av2 * (int32_t)b2[k + 2] + av3 * (int32_t)b2[k + 3];
                c3 += av0 * (int32_t)b3[k] + av1 * (int32_t)b3[k + 1] + av2 * (int32_t)b3[k + 2] + av3 * (int32_t)b3[k + 3];
            }
            for (; k < K; ++k) {
                int32_t av = (int32_t)a0[k];
                c0 += av * (int32_t)b0[k];
                c1 += av * (int32_t)b1[k];
                c2 += av * (int32_t)b2[k];
                c3 += av * (int32_t)b3[k];
            }

            r0[0] = tw_gemm_finalize_i8((int32_t)(eff_b0 + (int64_t)c0), &rq[n + 0], out_zp, act_min, act_max);
            r0[1] = tw_gemm_finalize_i8((int32_t)(eff_b1 + (int64_t)c1), &rq[n + 1], out_zp, act_min, act_max);
            r0[2] = tw_gemm_finalize_i8((int32_t)(eff_b2 + (int64_t)c2), &rq[n + 2], out_zp, act_min, act_max);
            r0[3] = tw_gemm_finalize_i8((int32_t)(eff_b3 + (int64_t)c3), &rq[n + 3], out_zp, act_min, act_max);
        }
    }

    /* N 方向剩余不足 4 列的尾块 */
    for (; n < N; ++n) {
        const int8_t *b_row = B + (size_t)n * (size_t)ldb;
        int64_t       eff_b;
        int32_t       m;

        if (a_zp != 0) {
            eff_b = tw_make_eff_bias64(bias, n, a_zp, tw_row_sum_i8_fast(b_row, K));
        } else {
            eff_b = (bias != NULL) ? (int64_t)bias[n] : 0LL;
        }

        for (m = 0; m < M; ++m) {
            const int8_t *a_row = A + (size_t)m * (size_t)lda;
            int32_t       dot   = tw_dot_i8_fast(a_row, b_row, K, 0);
            C[(size_t)m * (size_t)ldc + (size_t)n] =
                tw_gemm_finalize_i8((int32_t)(eff_b + (int64_t)dot), &rq[n], out_zp, act_min, act_max);
        }
    }
}

void tw_gemm_i8_i32_simd(
    int32_t M, int32_t N, int32_t K,
    const int8_t *A, int32_t lda, int32_t a_zp,
    const int8_t *B, int32_t ldb,
    const int32_t *bias,
    const tw_requant_param_t *rq,
    int32_t out_zp, int8_t act_min, int8_t act_max,
    int8_t *C, int32_t ldc) {
    if (M <= 0 || N <= 0 || K < 0 ||
        A == NULL || B == NULL || rq == NULL || C == NULL) {
        return;
    }

#if defined(__AVX2__)
    {
        int32_t n = 0;

        /* N 方向 4 列一组，利用 2x4 与 1x4 AVX2 零寄存器溢出微内核 */
        for (; n + 4 <= N; n += 4) {
            const int8_t *b0 = B + (size_t)(n + 0) * (size_t)ldb;
            const int8_t *b1 = B + (size_t)(n + 1) * (size_t)ldb;
            const int8_t *b2 = B + (size_t)(n + 2) * (size_t)ldb;
            const int8_t *b3 = B + (size_t)(n + 3) * (size_t)ldb;
            int64_t       eff_b0;
            int64_t       eff_b1;
            int64_t       eff_b2;
            int64_t       eff_b3;
            int32_t       m = 0;

            if (a_zp != 0) {
                eff_b0 = tw_make_eff_bias64(bias, n + 0, a_zp, tw_row_sum_i8_avx2(b0, K));
                eff_b1 = tw_make_eff_bias64(bias, n + 1, a_zp, tw_row_sum_i8_avx2(b1, K));
                eff_b2 = tw_make_eff_bias64(bias, n + 2, a_zp, tw_row_sum_i8_avx2(b2, K));
                eff_b3 = tw_make_eff_bias64(bias, n + 3, a_zp, tw_row_sum_i8_avx2(b3, K));
            } else {
                eff_b0 = (bias != NULL) ? (int64_t)bias[n + 0] : 0LL;
                eff_b1 = (bias != NULL) ? (int64_t)bias[n + 1] : 0LL;
                eff_b2 = (bias != NULL) ? (int64_t)bias[n + 2] : 0LL;
                eff_b3 = (bias != NULL) ? (int64_t)bias[n + 3] : 0LL;
            }

            /* 2x4 AVX2 微内核：8 个 YMM 累加器 + 2 个 A + 1 个 B，严格装入 16 个 YMM 零溢出 */
            for (; m + 2 <= M; m += 2) {
                const int8_t *a0   = A + (size_t)(m + 0) * (size_t)lda;
                const int8_t *a1   = A + (size_t)(m + 1) * (size_t)lda;
                int8_t       *r0   = C + (size_t)(m + 0) * (size_t)ldc + (size_t)n;
                int8_t       *r1   = C + (size_t)(m + 1) * (size_t)ldc + (size_t)n;

                __m256i c00 = _mm256_setzero_si256();
                __m256i c01 = _mm256_setzero_si256();
                __m256i c02 = _mm256_setzero_si256();
                __m256i c03 = _mm256_setzero_si256();
                __m256i c10 = _mm256_setzero_si256();
                __m256i c11 = _mm256_setzero_si256();
                __m256i c12 = _mm256_setzero_si256();
                __m256i c13 = _mm256_setzero_si256();
                int32_t sum0[4];
                int32_t sum1[4];
                int32_t k = 0;

                for (; k + 16 <= K; k += 16) {
                    __m256i va0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(a0 + k)));
                    __m256i va1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(a1 + k)));
                    __m256i vb;

                    vb  = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b0 + k)));
                    c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(va0, vb));
                    c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(va1, vb));

                    vb  = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b1 + k)));
                    c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(va0, vb));
                    c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(va1, vb));

                    vb  = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b2 + k)));
                    c02 = _mm256_add_epi32(c02, _mm256_madd_epi16(va0, vb));
                    c12 = _mm256_add_epi32(c12, _mm256_madd_epi16(va1, vb));

                    vb  = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b3 + k)));
                    c03 = _mm256_add_epi32(c03, _mm256_madd_epi16(va0, vb));
                    c13 = _mm256_add_epi32(c13, _mm256_madd_epi16(va1, vb));
                }

                tw_avx2_hsum4_epi32(c00, c01, c02, c03, sum0);
                tw_avx2_hsum4_epi32(c10, c11, c12, c13, sum1);

                /* 8 元素 SSE 尾块加速（覆盖 K=9 等 3x3x1 首层小卷积核） */
                if (k + 8 <= K) {
                    __m128i va0_8 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(const void *)(a0 + k)));
                    __m128i va1_8 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(const void *)(a1 + k)));
                    __m128i vb0_8 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(const void *)(b0 + k)));
                    __m128i vb1_8 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(const void *)(b1 + k)));
                    __m128i vb2_8 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(const void *)(b2 + k)));
                    __m128i vb3_8 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(const void *)(b3 + k)));

                    tw_sse_hsum4_add_epi32(
                        _mm_madd_epi16(va0_8, vb0_8),
                        _mm_madd_epi16(va0_8, vb1_8),
                        _mm_madd_epi16(va0_8, vb2_8),
                        _mm_madd_epi16(va0_8, vb3_8),
                        sum0);
                    tw_sse_hsum4_add_epi32(
                        _mm_madd_epi16(va1_8, vb0_8),
                        _mm_madd_epi16(va1_8, vb1_8),
                        _mm_madd_epi16(va1_8, vb2_8),
                        _mm_madd_epi16(va1_8, vb3_8),
                        sum1);
                    k += 8;
                }

                /* 不足 8 元素的标量尾循环 */
                for (; k < K; ++k) {
                    int32_t av0 = (int32_t)a0[k];
                    int32_t av1 = (int32_t)a1[k];
                    int32_t bv0 = (int32_t)b0[k];
                    int32_t bv1 = (int32_t)b1[k];
                    int32_t bv2 = (int32_t)b2[k];
                    int32_t bv3 = (int32_t)b3[k];

                    sum0[0] += av0 * bv0; sum0[1] += av0 * bv1; sum0[2] += av0 * bv2; sum0[3] += av0 * bv3;
                    sum1[0] += av1 * bv0; sum1[1] += av1 * bv1; sum1[2] += av1 * bv2; sum1[3] += av1 * bv3;
                }

                r0[0] = tw_gemm_finalize_i8((int32_t)(eff_b0 + (int64_t)sum0[0]), &rq[n + 0], out_zp, act_min, act_max);
                r0[1] = tw_gemm_finalize_i8((int32_t)(eff_b1 + (int64_t)sum0[1]), &rq[n + 1], out_zp, act_min, act_max);
                r0[2] = tw_gemm_finalize_i8((int32_t)(eff_b2 + (int64_t)sum0[2]), &rq[n + 2], out_zp, act_min, act_max);
                r0[3] = tw_gemm_finalize_i8((int32_t)(eff_b3 + (int64_t)sum0[3]), &rq[n + 3], out_zp, act_min, act_max);

                r1[0] = tw_gemm_finalize_i8((int32_t)(eff_b0 + (int64_t)sum1[0]), &rq[n + 0], out_zp, act_min, act_max);
                r1[1] = tw_gemm_finalize_i8((int32_t)(eff_b1 + (int64_t)sum1[1]), &rq[n + 1], out_zp, act_min, act_max);
                r1[2] = tw_gemm_finalize_i8((int32_t)(eff_b2 + (int64_t)sum1[2]), &rq[n + 2], out_zp, act_min, act_max);
                r1[3] = tw_gemm_finalize_i8((int32_t)(eff_b3 + (int64_t)sum1[3]), &rq[n + 3], out_zp, act_min, act_max);
            }

            /* 1x4 AVX2 尾行微内核（单样本 FC 推理主路径） */
            for (; m < M; ++m) {
                const int8_t *a0   = A + (size_t)m * (size_t)lda;
                int8_t       *r0   = C + (size_t)m * (size_t)ldc + (size_t)n;
                __m256i       c0   = _mm256_setzero_si256();
                __m256i       c1   = _mm256_setzero_si256();
                __m256i       c2   = _mm256_setzero_si256();
                __m256i       c3   = _mm256_setzero_si256();
                int32_t       sum0[4];
                int32_t       k = 0;

                for (; k + 16 <= K; k += 16) {
                    __m256i va = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(a0 + k)));
                    c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b0 + k)))));
                    c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b1 + k)))));
                    c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b2 + k)))));
                    c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b3 + k)))));
                }

                tw_avx2_hsum4_epi32(c0, c1, c2, c3, sum0);

                if (k + 8 <= K) {
                    __m128i va8   = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(const void *)(a0 + k)));
                    __m128i vb0_8 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(const void *)(b0 + k)));
                    __m128i vb1_8 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(const void *)(b1 + k)));
                    __m128i vb2_8 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(const void *)(b2 + k)));
                    __m128i vb3_8 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(const void *)(b3 + k)));

                    tw_sse_hsum4_add_epi32(
                        _mm_madd_epi16(va8, vb0_8),
                        _mm_madd_epi16(va8, vb1_8),
                        _mm_madd_epi16(va8, vb2_8),
                        _mm_madd_epi16(va8, vb3_8),
                        sum0);
                    k += 8;
                }

                for (; k < K; ++k) {
                    int32_t av = (int32_t)a0[k];
                    sum0[0] += av * (int32_t)b0[k];
                    sum0[1] += av * (int32_t)b1[k];
                    sum0[2] += av * (int32_t)b2[k];
                    sum0[3] += av * (int32_t)b3[k];
                }

                r0[0] = tw_gemm_finalize_i8((int32_t)(eff_b0 + (int64_t)sum0[0]), &rq[n + 0], out_zp, act_min, act_max);
                r0[1] = tw_gemm_finalize_i8((int32_t)(eff_b1 + (int64_t)sum0[1]), &rq[n + 1], out_zp, act_min, act_max);
                r0[2] = tw_gemm_finalize_i8((int32_t)(eff_b2 + (int64_t)sum0[2]), &rq[n + 2], out_zp, act_min, act_max);
                r0[3] = tw_gemm_finalize_i8((int32_t)(eff_b3 + (int64_t)sum0[3]), &rq[n + 3], out_zp, act_min, act_max);
            }
        }

        /* N 方向剩余 1..3 列尾块 */
        for (; n < N; ++n) {
            const int8_t *b_row = B + (size_t)n * (size_t)ldb;
            int64_t       eff_b;
            int32_t       m;

            if (a_zp != 0) {
                eff_b = tw_make_eff_bias64(bias, n, a_zp, tw_row_sum_i8_avx2(b_row, K));
            } else {
                eff_b = (bias != NULL) ? (int64_t)bias[n] : 0LL;
            }

            for (m = 0; m < M; ++m) {
                const int8_t *a_row = A + (size_t)m * (size_t)lda;
                int32_t       dot   = tw_dot_i8_simd(a_row, b_row, K, 0);
                C[(size_t)m * (size_t)ldc + (size_t)n] =
                    tw_gemm_finalize_i8((int32_t)(eff_b + (int64_t)dot), &rq[n], out_zp, act_min, act_max);
            }
        }
    }
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    {
        int32_t n = 0;

        /* ARM NEON：N 方向 4 列一组，利用 vmull_s8 + vpadalq_s16 做 2x4 与 1x4 加速 */
        for (; n + 4 <= N; n += 4) {
            const int8_t *b0 = B + (size_t)(n + 0) * (size_t)ldb;
            const int8_t *b1 = B + (size_t)(n + 1) * (size_t)ldb;
            const int8_t *b2 = B + (size_t)(n + 2) * (size_t)ldb;
            const int8_t *b3 = B + (size_t)(n + 3) * (size_t)ldb;
            int64_t       eff_b0;
            int64_t       eff_b1;
            int64_t       eff_b2;
            int64_t       eff_b3;
            int32_t       m = 0;

            if (a_zp != 0) {
                eff_b0 = tw_make_eff_bias64(bias, n + 0, a_zp, tw_row_sum_i8_neon(b0, K));
                eff_b1 = tw_make_eff_bias64(bias, n + 1, a_zp, tw_row_sum_i8_neon(b1, K));
                eff_b2 = tw_make_eff_bias64(bias, n + 2, a_zp, tw_row_sum_i8_neon(b2, K));
                eff_b3 = tw_make_eff_bias64(bias, n + 3, a_zp, tw_row_sum_i8_neon(b3, K));
            } else {
                eff_b0 = (bias != NULL) ? (int64_t)bias[n + 0] : 0LL;
                eff_b1 = (bias != NULL) ? (int64_t)bias[n + 1] : 0LL;
                eff_b2 = (bias != NULL) ? (int64_t)bias[n + 2] : 0LL;
                eff_b3 = (bias != NULL) ? (int64_t)bias[n + 3] : 0LL;
            }

            for (; m < M; ++m) {
                const int8_t *a0 = A + (size_t)m * (size_t)lda;
                int8_t       *r0 = C + (size_t)m * (size_t)ldc + (size_t)n;
                int32x4_t     c0 = vdupq_n_s32(0);
                int32x4_t     c1 = vdupq_n_s32(0);
                int32x4_t     c2 = vdupq_n_s32(0);
                int32x4_t     c3 = vdupq_n_s32(0);
                int32_t       s0, s1, s2, s3;
                int32_t       k = 0;

                for (; k + 16 <= K; k += 16) {
                    int8x16_t va   = vld1q_s8(a0 + k);
                    int8x8_t  valo = vget_low_s8(va);
                    int8x8_t  vahi = vget_high_s8(va);
                    int8x16_t vb;

                    vb = vld1q_s8(b0 + k);
                    c0 = vpadalq_s16(c0, vmull_s8(valo, vget_low_s8(vb)));
                    c0 = vpadalq_s16(c0, vmull_s8(vahi, vget_high_s8(vb)));

                    vb = vld1q_s8(b1 + k);
                    c1 = vpadalq_s16(c1, vmull_s8(valo, vget_low_s8(vb)));
                    c1 = vpadalq_s16(c1, vmull_s8(vahi, vget_high_s8(vb)));

                    vb = vld1q_s8(b2 + k);
                    c2 = vpadalq_s16(c2, vmull_s8(valo, vget_low_s8(vb)));
                    c2 = vpadalq_s16(c2, vmull_s8(vahi, vget_high_s8(vb)));

                    vb = vld1q_s8(b3 + k);
                    c3 = vpadalq_s16(c3, vmull_s8(valo, vget_low_s8(vb)));
                    c3 = vpadalq_s16(c3, vmull_s8(vahi, vget_high_s8(vb)));
                }

                s0 = tw_neon_hsum_s32(c0);
                s1 = tw_neon_hsum_s32(c1);
                s2 = tw_neon_hsum_s32(c2);
                s3 = tw_neon_hsum_s32(c3);

                for (; k < K; ++k) {
                    int32_t av = (int32_t)a0[k];
                    s0 += av * (int32_t)b0[k];
                    s1 += av * (int32_t)b1[k];
                    s2 += av * (int32_t)b2[k];
                    s3 += av * (int32_t)b3[k];
                }

                r0[0] = tw_gemm_finalize_i8((int32_t)(eff_b0 + (int64_t)s0), &rq[n + 0], out_zp, act_min, act_max);
                r0[1] = tw_gemm_finalize_i8((int32_t)(eff_b1 + (int64_t)s1), &rq[n + 1], out_zp, act_min, act_max);
                r0[2] = tw_gemm_finalize_i8((int32_t)(eff_b2 + (int64_t)s2), &rq[n + 2], out_zp, act_min, act_max);
                r0[3] = tw_gemm_finalize_i8((int32_t)(eff_b3 + (int64_t)s3), &rq[n + 3], out_zp, act_min, act_max);
            }
        }

        for (; n < N; ++n) {
            const int8_t *b_row = B + (size_t)n * (size_t)ldb;
            int64_t       eff_b;
            int32_t       m;

            if (a_zp != 0) {
                eff_b = tw_make_eff_bias64(bias, n, a_zp, tw_row_sum_i8_neon(b_row, K));
            } else {
                eff_b = (bias != NULL) ? (int64_t)bias[n] : 0LL;
            }

            for (m = 0; m < M; ++m) {
                const int8_t *a_row = A + (size_t)m * (size_t)lda;
                int32_t       dot   = tw_dot_i8_simd(a_row, b_row, K, 0);
                C[(size_t)m * (size_t)ldc + (size_t)n] =
                    tw_gemm_finalize_i8((int32_t)(eff_b + (int64_t)dot), &rq[n], out_zp, act_min, act_max);
            }
        }
    }
#else
    /* 无硬件 SIMD 支持时自动优雅回退至 FAST 后端 */
    tw_gemm_i8_i32_fast(M, N, K, A, lda, a_zp, B, ldb, bias, rq, out_zp, act_min, act_max, C, ldc);
#endif
}
