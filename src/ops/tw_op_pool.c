/**
 * @file tw_op_pool.c
 * @brief 【太微算核 / TaiWei-NN】全整数池化算子族（MAXPOOL2D / AVGPOOL2D / GLOBAL_AVGPOOL）
 *
 * 精确整数语义（零浮点、零 malloc、三档后端逐 bit 100% 一致）：
 *   1. MAXPOOL2D      ：仅统计有效输入区域 [0, IH) x [0, IW) 内像素最大值（不含 padding）；
 *   2. AVGPOOL2D      ：累加有效输入区域像素和 sum 与有效计数 count，使用 tw_div_round_i32(sum, count)
 *                       对称远离零四舍五入并截断到 [-128, 127]；
 *   3. GLOBAL_AVGPOOL ：对单样本全部 IH*IW 空间像素逐通道求和后执行 tw_div_round_i32(sum, IH*IW)，
 *                       兼容 4D 输出 [N, 1, 1, C] 与 2D 展平输出 [N, C, 1, 1]。
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "tw_ops.h"

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

/* =========================================================================
 * 一、MAXPOOL2D 实现（SCALAR / FAST / SIMD）
 * ========================================================================= */

tw_status_t tw_op_maxpool2d(tw_ctx_t *ctx, const tw_op_desc_t *op) {
    const tw_tensor_desc_t *in_desc;
    const tw_tensor_desc_t *out_desc;
    const int8_t           *in_data;
    int8_t                 *out_data;
    tw_pool2d_param_t       param;
    int32_t                 N, IH, IW, C;
    int32_t                 OH, OW;
    int32_t                 kh, kw, sh, sw, ph, pw;
    int8_t                  fallback_val;
    int32_t                 n, oh, ow;

    if (ctx == NULL || op == NULL || ctx->model == NULL) {
        return TW_ERR_NULL_PTR;
    }
    if (op->num_inputs != 1U || op->param_size < sizeof(tw_pool2d_param_t)) {
        return TW_ERR_INVALID_GRAPH;
    }

    in_desc  = tw_model_get_tensor_desc(ctx->model, op->inputs[0]);
    out_desc = tw_model_get_tensor_desc(ctx->model, op->output);
    if (in_desc == NULL || out_desc == NULL ||
        in_desc->dtype != TW_DTYPE_INT8 || out_desc->dtype != TW_DTYPE_INT8) {
        return TW_ERR_INVALID_GRAPH;
    }

    memcpy(&param, ctx->model->param_pool + op->param_offset, sizeof(param));
    if (param.kernel_h == 0U || param.kernel_w == 0U ||
        param.stride_h == 0U || param.stride_w == 0U) {
        return TW_ERR_INVALID_GRAPH;
    }

    N  = in_desc->dims[0];
    IH = in_desc->dims[1];
    IW = in_desc->dims[2];
    C  = in_desc->dims[3];
    OH = out_desc->dims[1];
    OW = out_desc->dims[2];

    if (N <= 0 || IH <= 0 || IW <= 0 || C <= 0 || OH <= 0 || OW <= 0 ||
        out_desc->dims[0] != N || out_desc->dims[3] != C) {
        return TW_ERR_INVALID_GRAPH;
    }

    in_data  = (const int8_t *)tw_get_tensor_const_data(ctx, op->inputs[0]);
    out_data = (int8_t *)tw_get_tensor_data(ctx, op->output);
    if (in_data == NULL || out_data == NULL) {
        return TW_ERR_INVALID_GRAPH;
    }

    kh           = (int32_t)param.kernel_h;
    kw           = (int32_t)param.kernel_w;
    sh           = (int32_t)param.stride_h;
    sw           = (int32_t)param.stride_w;
    ph           = (int32_t)param.pad_h;
    pw           = (int32_t)param.pad_w;
    fallback_val = tw_clamp_i8(in_desc->zero_point, -128, 127);

    for (n = 0; n < N; ++n) {
        const int8_t *in_batch  = in_data  + (size_t)n * (size_t)IH * (size_t)IW * (size_t)C;
        int8_t       *out_batch = out_data + (size_t)n * (size_t)OH * (size_t)OW * (size_t)C;

        for (oh = 0; oh < OH; ++oh) {
            int32_t h0 = oh * sh - ph;
            int32_t h1 = h0 + kh;
            if (h0 < 0) {
                h0 = 0;
            }
            if (h1 > IH) {
                h1 = IH;
            }

            for (ow = 0; ow < OW; ++ow) {
                int32_t w0        = ow * sw - pw;
                int32_t w1        = w0 + kw;
                int8_t *out_pixel = out_batch + ((size_t)oh * (size_t)OW + (size_t)ow) * (size_t)C;

                if (w0 < 0) {
                    w0 = 0;
                }
                if (w1 > IW) {
                    w1 = IW;
                }

                if (h0 >= h1 || w0 >= w1) {
                    /* 防御性处理：窗口完全落在输入外时填入输入零点 */
                    memset(out_pixel, (int)(uint8_t)fallback_val, (size_t)C);
                    continue;
                }

                if (ctx->backend == TW_BACKEND_SCALAR) {
                    int32_t c;
                    for (c = 0; c < C; ++c) {
                        int8_t  max_v = -128;
                        int32_t ih, iw;
                        for (ih = h0; ih < h1; ++ih) {
                            for (iw = w0; iw < w1; ++iw) {
                                int8_t v = in_batch[((size_t)ih * (size_t)IW + (size_t)iw) * (size_t)C + (size_t)c];
                                if (v > max_v) {
                                    max_v = v;
                                }
                            }
                        }
                        out_pixel[c] = max_v;
                    }
                } else {
                    /* FAST / SIMD 路径：先拷贝窗口首像素，再逐像素沿连续通道维并行取最大值 */
                    int32_t ih, iw;
                    memcpy(out_pixel,
                           in_batch + ((size_t)h0 * (size_t)IW + (size_t)w0) * (size_t)C,
                           (size_t)C);

                    for (ih = h0; ih < h1; ++ih) {
                        const int8_t *in_row = in_batch + (size_t)ih * (size_t)IW * (size_t)C;
                        for (iw = w0; iw < w1; ++iw) {
                            const int8_t *src;
                            int32_t       c = 0;

                            if (ih == h0 && iw == w0) {
                                continue;
                            }
                            src = in_row + (size_t)iw * (size_t)C;

                            if (ctx->backend == TW_BACKEND_SIMD) {
#if defined(__AVX2__)
                                for (; c + 32 <= C; c += 32) {
                                    __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(out_pixel + c));
                                    __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(src + c));
                                    _mm256_storeu_si256((__m256i *)(void *)(out_pixel + c), _mm256_max_epi8(va, vb));
                                }
                                if (c + 16 <= C) {
                                    __m128i va = _mm_loadu_si128((const __m128i *)(const void *)(out_pixel + c));
                                    __m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(src + c));
                                    _mm_storeu_si128((__m128i *)(void *)(out_pixel + c), _mm_max_epi8(va, vb));
                                    c += 16;
                                }
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
                                for (; c + 16 <= C; c += 16) {
                                    int8x16_t va = vld1q_s8(out_pixel + c);
                                    int8x16_t vb = vld1q_s8(src + c);
                                    vst1q_s8(out_pixel + c, vmaxq_s8(va, vb));
                                }
#endif
                            }

                            for (; c + 4 <= C; c += 4) {
                                if (src[c + 0] > out_pixel[c + 0]) { out_pixel[c + 0] = src[c + 0]; }
                                if (src[c + 1] > out_pixel[c + 1]) { out_pixel[c + 1] = src[c + 1]; }
                                if (src[c + 2] > out_pixel[c + 2]) { out_pixel[c + 2] = src[c + 2]; }
                                if (src[c + 3] > out_pixel[c + 3]) { out_pixel[c + 3] = src[c + 3]; }
                            }
                            for (; c < C; ++c) {
                                if (src[c] > out_pixel[c]) {
                                    out_pixel[c] = src[c];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    return TW_OK;
}

/* =========================================================================
 * 二、AVGPOOL2D 实现（全整数对称远离零四舍五入，零浮点）
 * ========================================================================= */

tw_status_t tw_op_avgpool2d(tw_ctx_t *ctx, const tw_op_desc_t *op) {
    const tw_tensor_desc_t *in_desc;
    const tw_tensor_desc_t *out_desc;
    const int8_t           *in_data;
    int8_t                 *out_data;
    tw_pool2d_param_t       param;
    int32_t                 N, IH, IW, C;
    int32_t                 OH, OW;
    int32_t                 kh, kw, sh, sw, ph, pw;
    int8_t                  fallback_val;
    int32_t                 n, oh, ow;

    if (ctx == NULL || op == NULL || ctx->model == NULL) {
        return TW_ERR_NULL_PTR;
    }
    if (op->num_inputs != 1U || op->param_size < sizeof(tw_pool2d_param_t)) {
        return TW_ERR_INVALID_GRAPH;
    }

    in_desc  = tw_model_get_tensor_desc(ctx->model, op->inputs[0]);
    out_desc = tw_model_get_tensor_desc(ctx->model, op->output);
    if (in_desc == NULL || out_desc == NULL ||
        in_desc->dtype != TW_DTYPE_INT8 || out_desc->dtype != TW_DTYPE_INT8) {
        return TW_ERR_INVALID_GRAPH;
    }

    memcpy(&param, ctx->model->param_pool + op->param_offset, sizeof(param));
    if (param.kernel_h == 0U || param.kernel_w == 0U ||
        param.stride_h == 0U || param.stride_w == 0U) {
        return TW_ERR_INVALID_GRAPH;
    }

    N  = in_desc->dims[0];
    IH = in_desc->dims[1];
    IW = in_desc->dims[2];
    C  = in_desc->dims[3];
    OH = out_desc->dims[1];
    OW = out_desc->dims[2];

    if (N <= 0 || IH <= 0 || IW <= 0 || C <= 0 || OH <= 0 || OW <= 0 ||
        out_desc->dims[0] != N || out_desc->dims[3] != C) {
        return TW_ERR_INVALID_GRAPH;
    }

    in_data  = (const int8_t *)tw_get_tensor_const_data(ctx, op->inputs[0]);
    out_data = (int8_t *)tw_get_tensor_data(ctx, op->output);
    if (in_data == NULL || out_data == NULL) {
        return TW_ERR_INVALID_GRAPH;
    }

    kh           = (int32_t)param.kernel_h;
    kw           = (int32_t)param.kernel_w;
    sh           = (int32_t)param.stride_h;
    sw           = (int32_t)param.stride_w;
    ph           = (int32_t)param.pad_h;
    pw           = (int32_t)param.pad_w;
    fallback_val = tw_clamp_i8(in_desc->zero_point, -128, 127);

    for (n = 0; n < N; ++n) {
        const int8_t *in_batch  = in_data  + (size_t)n * (size_t)IH * (size_t)IW * (size_t)C;
        int8_t       *out_batch = out_data + (size_t)n * (size_t)OH * (size_t)OW * (size_t)C;

        for (oh = 0; oh < OH; ++oh) {
            int32_t h0 = oh * sh - ph;
            int32_t h1 = h0 + kh;
            if (h0 < 0) {
                h0 = 0;
            }
            if (h1 > IH) {
                h1 = IH;
            }

            for (ow = 0; ow < OW; ++ow) {
                int32_t w0        = ow * sw - pw;
                int32_t w1        = w0 + kw;
                int8_t *out_pixel = out_batch + ((size_t)oh * (size_t)OW + (size_t)ow) * (size_t)C;
                int32_t count;

                if (w0 < 0) {
                    w0 = 0;
                }
                if (w1 > IW) {
                    w1 = IW;
                }

                if (h0 >= h1 || w0 >= w1) {
                    memset(out_pixel, (int)(uint8_t)fallback_val, (size_t)C);
                    continue;
                }

                count = (h1 - h0) * (w1 - w0);

                if (ctx->backend == TW_BACKEND_SCALAR) {
                    int32_t c;
                    for (c = 0; c < C; ++c) {
                        int32_t sum = 0;
                        int32_t ih, iw;
                        for (ih = h0; ih < h1; ++ih) {
                            for (iw = w0; iw < w1; ++iw) {
                                sum += (int32_t)in_batch[((size_t)ih * (size_t)IW + (size_t)iw) * (size_t)C + (size_t)c];
                            }
                        }
                        out_pixel[c] = tw_clamp_i8(tw_div_round_i32(sum, count), -128, 127);
                    }
                } else {
                    int32_t c = 0;

                    if (ctx->backend == TW_BACKEND_SIMD) {
#if defined(__AVX2__)
                        for (; c + 8 <= C; c += 8) {
                            __m256i v_sum = _mm256_setzero_si256();
                            int32_t buf[8];
                            int32_t ih, iw, j;

                            for (ih = h0; ih < h1; ++ih) {
                                const int8_t *in_row = in_batch + (size_t)ih * (size_t)IW * (size_t)C;
                                for (iw = w0; iw < w1; ++iw) {
                                    const int8_t *src = in_row + (size_t)iw * (size_t)C + (size_t)c;
                                    __m256i       v32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)src));
                                    v_sum = _mm256_add_epi32(v_sum, v32);
                                }
                            }
                            _mm256_storeu_si256((__m256i *)(void *)buf, v_sum);
                            for (j = 0; j < 8; ++j) {
                                out_pixel[c + j] = tw_clamp_i8(tw_div_round_i32(buf[j], count), -128, 127);
                            }
                        }
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
                        for (; c + 8 <= C; c += 8) {
                            int32x4_t s_lo = vdupq_n_s32(0);
                            int32x4_t s_hi = vdupq_n_s32(0);
                            int32_t   buf[8];
                            int32_t   ih, iw, j;

                            for (ih = h0; ih < h1; ++ih) {
                                const int8_t *in_row = in_batch + (size_t)ih * (size_t)IW * (size_t)C;
                                for (iw = w0; iw < w1; ++iw) {
                                    const int8_t *src = in_row + (size_t)iw * (size_t)C + (size_t)c;
                                    int16x8_t     v16 = vmovl_s8(vld1_s8(src));
                                    s_lo = vaddw_s16(s_lo, vget_low_s16(v16));
                                    s_hi = vaddw_s16(s_hi, vget_high_s16(v16));
                                }
                            }
                            vst1q_s32(buf, s_lo);
                            vst1q_s32(buf + 4, s_hi);
                            for (j = 0; j < 8; ++j) {
                                out_pixel[c + j] = tw_clamp_i8(tw_div_round_i32(buf[j], count), -128, 127);
                            }
                        }
#endif
                    }

                    /* FAST 4 通道并行累加 */
                    for (; c + 4 <= C; c += 4) {
                        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                        int32_t ih, iw;

                        for (ih = h0; ih < h1; ++ih) {
                            const int8_t *in_row = in_batch + (size_t)ih * (size_t)IW * (size_t)C;
                            for (iw = w0; iw < w1; ++iw) {
                                const int8_t *src = in_row + (size_t)iw * (size_t)C + (size_t)c;
                                s0 += (int32_t)src[0];
                                s1 += (int32_t)src[1];
                                s2 += (int32_t)src[2];
                                s3 += (int32_t)src[3];
                            }
                        }
                        out_pixel[c + 0] = tw_clamp_i8(tw_div_round_i32(s0, count), -128, 127);
                        out_pixel[c + 1] = tw_clamp_i8(tw_div_round_i32(s1, count), -128, 127);
                        out_pixel[c + 2] = tw_clamp_i8(tw_div_round_i32(s2, count), -128, 127);
                        out_pixel[c + 3] = tw_clamp_i8(tw_div_round_i32(s3, count), -128, 127);
                    }

                    /* 尾通道收尾 */
                    for (; c < C; ++c) {
                        int32_t sum = 0;
                        int32_t ih, iw;
                        for (ih = h0; ih < h1; ++ih) {
                            for (iw = w0; iw < w1; ++iw) {
                                sum += (int32_t)in_batch[((size_t)ih * (size_t)IW + (size_t)iw) * (size_t)C + (size_t)c];
                            }
                        }
                        out_pixel[c] = tw_clamp_i8(tw_div_round_i32(sum, count), -128, 127);
                    }
                }
            }
        }
    }

    return TW_OK;
}

/* =========================================================================
 * 三、GLOBAL_AVGPOOL 实现（空间 HxW 归约至 1x1，全整数舍入除法）
 * ========================================================================= */

tw_status_t tw_op_global_avgpool(tw_ctx_t *ctx, const tw_op_desc_t *op) {
    const tw_tensor_desc_t *in_desc;
    const tw_tensor_desc_t *out_desc;
    const int8_t           *in_data;
    int8_t                 *out_data;
    int32_t                 N, IH, IW, C;
    int32_t                 spatial;
    int32_t                 n;

    if (ctx == NULL || op == NULL || ctx->model == NULL) {
        return TW_ERR_NULL_PTR;
    }
    if (op->num_inputs != 1U) {
        return TW_ERR_INVALID_GRAPH;
    }

    in_desc  = tw_model_get_tensor_desc(ctx->model, op->inputs[0]);
    out_desc = tw_model_get_tensor_desc(ctx->model, op->output);
    if (in_desc == NULL || out_desc == NULL ||
        in_desc->dtype != TW_DTYPE_INT8 || out_desc->dtype != TW_DTYPE_INT8) {
        return TW_ERR_INVALID_GRAPH;
    }

    N  = in_desc->dims[0];
    IH = in_desc->dims[1];
    IW = in_desc->dims[2];
    C  = in_desc->dims[3];

    if (N <= 0 || IH <= 0 || IW <= 0 || C <= 0) {
        return TW_ERR_INVALID_GRAPH;
    }
    if ((uint64_t)IH * (uint64_t)IW > (uint64_t)INT32_MAX) {
        return TW_ERR_INVALID_GRAPH;
    }
    /* 同时兼容 4D [N, 1, 1, C] 与 2D [N, C, 1, 1] 输出布局 */
    if (tw_tensor_numel(out_desc) != (size_t)N * (size_t)C) {
        return TW_ERR_INVALID_GRAPH;
    }

    in_data  = (const int8_t *)tw_get_tensor_const_data(ctx, op->inputs[0]);
    out_data = (int8_t *)tw_get_tensor_data(ctx, op->output);
    if (in_data == NULL || out_data == NULL) {
        return TW_ERR_INVALID_GRAPH;
    }

    spatial = IH * IW;

    for (n = 0; n < N; ++n) {
        const int8_t *in_batch  = in_data  + (size_t)n * (size_t)spatial * (size_t)C;
        int8_t       *out_batch = out_data + (size_t)n * (size_t)C;

        if (ctx->backend == TW_BACKEND_SCALAR) {
            int32_t c;
            for (c = 0; c < C; ++c) {
                int32_t sum = 0;
                int32_t p;
                for (p = 0; p < spatial; ++p) {
                    sum += (int32_t)in_batch[(size_t)p * (size_t)C + (size_t)c];
                }
                out_batch[c] = tw_clamp_i8(tw_div_round_i32(sum, spatial), -128, 127);
            }
        } else {
            int32_t c = 0;

            if (ctx->backend == TW_BACKEND_SIMD) {
#if defined(__AVX2__)
                for (; c + 8 <= C; c += 8) {
                    __m256i v_sum = _mm256_setzero_si256();
                    int32_t buf[8];
                    int32_t p, j;

                    for (p = 0; p < spatial; ++p) {
                        const int8_t *src = in_batch + (size_t)p * (size_t)C + (size_t)c;
                        __m256i       v32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)src));
                        v_sum = _mm256_add_epi32(v_sum, v32);
                    }
                    _mm256_storeu_si256((__m256i *)(void *)buf, v_sum);
                    for (j = 0; j < 8; ++j) {
                        out_batch[c + j] = tw_clamp_i8(tw_div_round_i32(buf[j], spatial), -128, 127);
                    }
                }
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
                for (; c + 8 <= C; c += 8) {
                    int32x4_t s_lo = vdupq_n_s32(0);
                    int32x4_t s_hi = vdupq_n_s32(0);
                    int32_t   buf[8];
                    int32_t   p, j;

                    for (p = 0; p < spatial; ++p) {
                        const int8_t *src = in_batch + (size_t)p * (size_t)C + (size_t)c;
                        int16x8_t     v16 = vmovl_s8(vld1_s8(src));
                        s_lo = vaddw_s16(s_lo, vget_low_s16(v16));
                        s_hi = vaddw_s16(s_hi, vget_high_s16(v16));
                    }
                    vst1q_s32(buf, s_lo);
                    vst1q_s32(buf + 4, s_hi);
                    for (j = 0; j < 8; ++j) {
                        out_batch[c + j] = tw_clamp_i8(tw_div_round_i32(buf[j], spatial), -128, 127);
                    }
                }
#endif
            }

            /* FAST 4 通道并行累加 */
            for (; c + 4 <= C; c += 4) {
                int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                int32_t p;

                for (p = 0; p < spatial; ++p) {
                    const int8_t *src = in_batch + (size_t)p * (size_t)C + (size_t)c;
                    s0 += (int32_t)src[0];
                    s1 += (int32_t)src[1];
                    s2 += (int32_t)src[2];
                    s3 += (int32_t)src[3];
                }
                out_batch[c + 0] = tw_clamp_i8(tw_div_round_i32(s0, spatial), -128, 127);
                out_batch[c + 1] = tw_clamp_i8(tw_div_round_i32(s1, spatial), -128, 127);
                out_batch[c + 2] = tw_clamp_i8(tw_div_round_i32(s2, spatial), -128, 127);
                out_batch[c + 3] = tw_clamp_i8(tw_div_round_i32(s3, spatial), -128, 127);
            }

            /* 尾通道收尾 */
            for (; c < C; ++c) {
                int32_t sum = 0;
                int32_t p;
                for (p = 0; p < spatial; ++p) {
                    sum += (int32_t)in_batch[(size_t)p * (size_t)C + (size_t)c];
                }
                out_batch[c] = tw_clamp_i8(tw_div_round_i32(sum, spatial), -128, 127);
            }
        }
    }

    return TW_OK;
}
