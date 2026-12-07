/**
 * @file tw_op_dwconv2d.c
 * @brief 【太微算核 / TaiWei-NN】全整数深度可分离卷积（DWConv2D，含 H=1 一维深度卷积）算子实现
 *
 * 布局契约：
 *   - 输入激活：NHWC [N, IH, IW, C]（INT8，零点 in_zp）
 *   - 卷积权重：[1, KH, KW, C]（对称 INT8，零点 0，通道 C 连续排布）
 *   - 偏置向量：[C]（INT32）
 *   - 重缩放  ：[C, 2]（tw_requant_param_t[C]）
 *   - 输出激活：NHWC [N, OH, OW, C]（INT8，零点 out_zp）
 *
 * 三档加速设计（零 malloc、零 scratch 需求、逐 bit 100% 一致）：
 *   - SCALAR：逐像素逐通道纯标量参考实现；
 *   - FAST  ：通道维 4 路并行寄存器累加，共享空间边界判断，减少循环控制开销；
 *   - SIMD  ：AVX2 下 8/16 通道并行 32 位向量乘加，NEON 下 8 通道并行宽乘累加，余数走 FAST/标量。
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

/** 单通道结果写回辅助 */
static inline int8_t tw_dw_finalize_i8(
    int32_t                   acc,
    const tw_requant_param_t *rq,
    int32_t                   out_zp,
    int8_t                    act_min,
    int8_t                    act_max) {
    int32_t q = tw_requantize_q31(acc, rq->mult, rq->shift) + out_zp;
    return tw_clamp_i8(q, act_min, act_max);
}

/** SCALAR 后端：清晰直观的逐通道标量深度卷积 */
static void tw_dwconv2d_scalar_impl(
    const int8_t             *in_data,
    int32_t                   N,
    int32_t                   IH,
    int32_t                   IW,
    int32_t                   C,
    int32_t                   in_zp,
    const int8_t             *w_data,
    int32_t                   KH,
    int32_t                   KW,
    const int32_t            *bias,
    const tw_requant_param_t *rq,
    const tw_conv2d_param_t  *p,
    int32_t                   OH,
    int32_t                   OW,
    int32_t                   out_zp,
    int8_t                   *out_data) {
    int32_t stride_h = (int32_t)p->stride_h;
    int32_t stride_w = (int32_t)p->stride_w;
    int32_t pad_h    = (int32_t)p->pad_h;
    int32_t pad_w    = (int32_t)p->pad_w;
    int32_t dil_h    = (int32_t)p->dilation_h;
    int32_t dil_w    = (int32_t)p->dilation_w;
    int32_t n, oh, ow, c, kh, kw;

    for (n = 0; n < N; ++n) {
        const int8_t *in_batch  = in_data  + (size_t)n * (size_t)IH * (size_t)IW * (size_t)C;
        int8_t       *out_batch = out_data + (size_t)n * (size_t)OH * (size_t)OW * (size_t)C;

        for (oh = 0; oh < OH; ++oh) {
            int32_t ih_base = oh * stride_h - pad_h;

            for (ow = 0; ow < OW; ++ow) {
                int32_t iw_base   = ow * stride_w - pad_w;
                int8_t *out_pixel = out_batch + ((size_t)oh * (size_t)OW + (size_t)ow) * (size_t)C;

                for (c = 0; c < C; ++c) {
                    int64_t acc = (int64_t)bias[c];

                    for (kh = 0; kh < KH; ++kh) {
                        int32_t ih = ih_base + kh * dil_h;
                        if (ih < 0 || ih >= IH) {
                            continue;
                        }
                        for (kw = 0; kw < KW; ++kw) {
                            int32_t iw = iw_base + kw * dil_w;
                            if (iw < 0 || iw >= IW) {
                                continue;
                            }
                            {
                                int32_t iv = (int32_t)in_batch[((size_t)ih * (size_t)IW + (size_t)iw) * (size_t)C + (size_t)c];
                                int32_t wv = (int32_t)w_data[((size_t)kh * (size_t)KW + (size_t)kw) * (size_t)C + (size_t)c];
                                acc += (int64_t)(iv - in_zp) * (int64_t)wv;
                            }
                        }
                    }

                    out_pixel[c] = tw_dw_finalize_i8((int32_t)acc, &rq[c], out_zp, p->act_min, p->act_max);
                }
            }
        }
    }
}

/** FAST 后端：通道维 4 路并行寄存器累加（共享空间有效坐标计算） */
static void tw_dwconv2d_fast_impl(
    const int8_t             *in_data,
    int32_t                   N,
    int32_t                   IH,
    int32_t                   IW,
    int32_t                   C,
    int32_t                   in_zp,
    const int8_t             *w_data,
    int32_t                   KH,
    int32_t                   KW,
    const int32_t            *bias,
    const tw_requant_param_t *rq,
    const tw_conv2d_param_t  *p,
    int32_t                   OH,
    int32_t                   OW,
    int32_t                   out_zp,
    int8_t                   *out_data) {
    int32_t stride_h = (int32_t)p->stride_h;
    int32_t stride_w = (int32_t)p->stride_w;
    int32_t pad_h    = (int32_t)p->pad_h;
    int32_t pad_w    = (int32_t)p->pad_w;
    int32_t dil_h    = (int32_t)p->dilation_h;
    int32_t dil_w    = (int32_t)p->dilation_w;
    int32_t n, oh, ow;

    for (n = 0; n < N; ++n) {
        const int8_t *in_batch  = in_data  + (size_t)n * (size_t)IH * (size_t)IW * (size_t)C;
        int8_t       *out_batch = out_data + (size_t)n * (size_t)OH * (size_t)OW * (size_t)C;

        for (oh = 0; oh < OH; ++oh) {
            int32_t ih_base = oh * stride_h - pad_h;

            for (ow = 0; ow < OW; ++ow) {
                int32_t iw_base   = ow * stride_w - pad_w;
                int8_t *out_pixel = out_batch + ((size_t)oh * (size_t)OW + (size_t)ow) * (size_t)C;
                int32_t c         = 0;

                /* 每次并行累加 4 个连续通道 */
                for (; c + 4 <= C; c += 4) {
                    int32_t a0 = bias[c + 0];
                    int32_t a1 = bias[c + 1];
                    int32_t a2 = bias[c + 2];
                    int32_t a3 = bias[c + 3];
                    int32_t kh;

                    for (kh = 0; kh < KH; ++kh) {
                        int32_t ih = ih_base + kh * dil_h;
                        int32_t kw;
                        if (ih < 0 || ih >= IH) {
                            continue;
                        }
                        for (kw = 0; kw < KW; ++kw) {
                            int32_t       iw = iw_base + kw * dil_w;
                            const int8_t *ip;
                            const int8_t *wp;

                            if (iw < 0 || iw >= IW) {
                                continue;
                            }
                            ip = in_batch + ((size_t)ih * (size_t)IW + (size_t)iw) * (size_t)C + (size_t)c;
                            wp = w_data   + ((size_t)kh * (size_t)KW + (size_t)kw) * (size_t)C + (size_t)c;

                            a0 += ((int32_t)ip[0] - in_zp) * (int32_t)wp[0];
                            a1 += ((int32_t)ip[1] - in_zp) * (int32_t)wp[1];
                            a2 += ((int32_t)ip[2] - in_zp) * (int32_t)wp[2];
                            a3 += ((int32_t)ip[3] - in_zp) * (int32_t)wp[3];
                        }
                    }

                    out_pixel[c + 0] = tw_dw_finalize_i8(a0, &rq[c + 0], out_zp, p->act_min, p->act_max);
                    out_pixel[c + 1] = tw_dw_finalize_i8(a1, &rq[c + 1], out_zp, p->act_min, p->act_max);
                    out_pixel[c + 2] = tw_dw_finalize_i8(a2, &rq[c + 2], out_zp, p->act_min, p->act_max);
                    out_pixel[c + 3] = tw_dw_finalize_i8(a3, &rq[c + 3], out_zp, p->act_min, p->act_max);
                }

                /* 剩余不足 4 通道尾块 */
                for (; c < C; ++c) {
                    int32_t acc = bias[c];
                    int32_t kh;

                    for (kh = 0; kh < KH; ++kh) {
                        int32_t ih = ih_base + kh * dil_h;
                        int32_t kw;
                        if (ih < 0 || ih >= IH) {
                            continue;
                        }
                        for (kw = 0; kw < KW; ++kw) {
                            int32_t iw = iw_base + kw * dil_w;
                            if (iw < 0 || iw >= IW) {
                                continue;
                            }
                            {
                                int32_t iv = (int32_t)in_batch[((size_t)ih * (size_t)IW + (size_t)iw) * (size_t)C + (size_t)c];
                                int32_t wv = (int32_t)w_data[((size_t)kh * (size_t)KW + (size_t)kw) * (size_t)C + (size_t)c];
                                acc += (iv - in_zp) * wv;
                            }
                        }
                    }

                    out_pixel[c] = tw_dw_finalize_i8(acc, &rq[c], out_zp, p->act_min, p->act_max);
                }
            }
        }
    }
}

#if defined(__AVX2__) || defined(__ARM_NEON) || defined(__ARM_NEON__)

/** SIMD 后端：通道维 8/16 路硬件 SIMD 并行深度卷积 */
static void tw_dwconv2d_simd_impl(
    const int8_t             *in_data,
    int32_t                   N,
    int32_t                   IH,
    int32_t                   IW,
    int32_t                   C,
    int32_t                   in_zp,
    const int8_t             *w_data,
    int32_t                   KH,
    int32_t                   KW,
    const int32_t            *bias,
    const tw_requant_param_t *rq,
    const tw_conv2d_param_t  *p,
    int32_t                   OH,
    int32_t                   OW,
    int32_t                   out_zp,
    int8_t                   *out_data) {
    int32_t stride_h = (int32_t)p->stride_h;
    int32_t stride_w = (int32_t)p->stride_w;
    int32_t pad_h    = (int32_t)p->pad_h;
    int32_t pad_w    = (int32_t)p->pad_w;
    int32_t dil_h    = (int32_t)p->dilation_h;
    int32_t dil_w    = (int32_t)p->dilation_w;
    int32_t n, oh, ow;

#if defined(__AVX2__)
    __m256i v_zp = _mm256_set1_epi32(in_zp);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    int16x8_t v_zp16 = vdupq_n_s16((int16_t)in_zp);
#endif

    for (n = 0; n < N; ++n) {
        const int8_t *in_batch  = in_data  + (size_t)n * (size_t)IH * (size_t)IW * (size_t)C;
        int8_t       *out_batch = out_data + (size_t)n * (size_t)OH * (size_t)OW * (size_t)C;

        for (oh = 0; oh < OH; ++oh) {
            int32_t ih_base = oh * stride_h - pad_h;

            for (ow = 0; ow < OW; ++ow) {
                int32_t iw_base   = ow * stride_w - pad_w;
                int8_t *out_pixel = out_batch + ((size_t)oh * (size_t)OW + (size_t)ow) * (size_t)C;
                int32_t c         = 0;

#if defined(__AVX2__)
                /* AVX2 主块：16 通道并行（2 个 YMM 累加器） */
                for (; c + 16 <= C; c += 16) {
                    __m256i acc0 = _mm256_loadu_si256((const __m256i *)(const void *)(bias + c));
                    __m256i acc1 = _mm256_loadu_si256((const __m256i *)(const void *)(bias + c + 8));
                    int32_t buf[16];
                    int32_t kh, j;

                    for (kh = 0; kh < KH; ++kh) {
                        int32_t ih = ih_base + kh * dil_h;
                        int32_t kw;
                        if (ih < 0 || ih >= IH) {
                            continue;
                        }
                        for (kw = 0; kw < KW; ++kw) {
                            int32_t       iw = iw_base + kw * dil_w;
                            const int8_t *ip;
                            const int8_t *wp;
                            __m256i       vi0, vw0, vi1, vw1;

                            if (iw < 0 || iw >= IW) {
                                continue;
                            }
                            ip = in_batch + ((size_t)ih * (size_t)IW + (size_t)iw) * (size_t)C + (size_t)c;
                            wp = w_data   + ((size_t)kh * (size_t)KW + (size_t)kw) * (size_t)C + (size_t)c;

                            vi0  = _mm256_sub_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)ip)), v_zp);
                            vw0  = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)wp));
                            acc0 = _mm256_add_epi32(acc0, _mm256_mullo_epi32(vi0, vw0));

                            vi1  = _mm256_sub_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)(ip + 8))), v_zp);
                            vw1  = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)(wp + 8)));
                            acc1 = _mm256_add_epi32(acc1, _mm256_mullo_epi32(vi1, vw1));
                        }
                    }

                    _mm256_storeu_si256((__m256i *)(void *)buf, acc0);
                    _mm256_storeu_si256((__m256i *)(void *)(buf + 8), acc1);
                    for (j = 0; j < 16; ++j) {
                        out_pixel[c + j] = tw_dw_finalize_i8(buf[j], &rq[c + j], out_zp, p->act_min, p->act_max);
                    }
                }

                /* AVX2 次块：8 通道并行 */
                for (; c + 8 <= C; c += 8) {
                    __m256i acc0 = _mm256_loadu_si256((const __m256i *)(const void *)(bias + c));
                    int32_t buf[8];
                    int32_t kh, j;

                    for (kh = 0; kh < KH; ++kh) {
                        int32_t ih = ih_base + kh * dil_h;
                        int32_t kw;
                        if (ih < 0 || ih >= IH) {
                            continue;
                        }
                        for (kw = 0; kw < KW; ++kw) {
                            int32_t       iw = iw_base + kw * dil_w;
                            const int8_t *ip;
                            const int8_t *wp;
                            __m256i       vi0, vw0;

                            if (iw < 0 || iw >= IW) {
                                continue;
                            }
                            ip = in_batch + ((size_t)ih * (size_t)IW + (size_t)iw) * (size_t)C + (size_t)c;
                            wp = w_data   + ((size_t)kh * (size_t)KW + (size_t)kw) * (size_t)C + (size_t)c;

                            vi0  = _mm256_sub_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)ip)), v_zp);
                            vw0  = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)wp));
                            acc0 = _mm256_add_epi32(acc0, _mm256_mullo_epi32(vi0, vw0));
                        }
                    }

                    _mm256_storeu_si256((__m256i *)(void *)buf, acc0);
                    for (j = 0; j < 8; ++j) {
                        out_pixel[c + j] = tw_dw_finalize_i8(buf[j], &rq[c + j], out_zp, p->act_min, p->act_max);
                    }
                }
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
                /* ARM NEON：8 通道并行（仅当 in_zp 在 int16 安全范围时启用向量路径） */
                if (in_zp >= -128 && in_zp <= 127) {
                    for (; c + 8 <= C; c += 8) {
                        int32x4_t acc_lo = vld1q_s32(bias + c);
                        int32x4_t acc_hi = vld1q_s32(bias + c + 4);
                        int32_t   buf[8];
                        int32_t   kh, j;

                        for (kh = 0; kh < KH; ++kh) {
                            int32_t ih = ih_base + kh * dil_h;
                            int32_t kw;
                            if (ih < 0 || ih >= IH) {
                                continue;
                            }
                            for (kw = 0; kw < KW; ++kw) {
                                int32_t       iw = iw_base + kw * dil_w;
                                const int8_t *ip;
                                const int8_t *wp;
                                int16x8_t     vi16, vw16;

                                if (iw < 0 || iw >= IW) {
                                    continue;
                                }
                                ip = in_batch + ((size_t)ih * (size_t)IW + (size_t)iw) * (size_t)C + (size_t)c;
                                wp = w_data   + ((size_t)kh * (size_t)KW + (size_t)kw) * (size_t)C + (size_t)c;

                                vi16   = vsubq_s16(vmovl_s8(vld1_s8(ip)), v_zp16);
                                vw16   = vmovl_s8(vld1_s8(wp));
                                acc_lo = vmlal_s16(acc_lo, vget_low_s16(vi16), vget_low_s16(vw16));
                                acc_hi = vmlal_s16(acc_hi, vget_high_s16(vi16), vget_high_s16(vw16));
                            }
                        }

                        vst1q_s32(buf, acc_lo);
                        vst1q_s32(buf + 4, acc_hi);
                        for (j = 0; j < 8; ++j) {
                            out_pixel[c + j] = tw_dw_finalize_i8(buf[j], &rq[c + j], out_zp, p->act_min, p->act_max);
                        }
                    }
                }
#endif

                /* 剩余不足 8 通道使用标量收尾 */
                for (; c < C; ++c) {
                    int32_t acc = bias[c];
                    int32_t kh;

                    for (kh = 0; kh < KH; ++kh) {
                        int32_t ih = ih_base + kh * dil_h;
                        int32_t kw;
                        if (ih < 0 || ih >= IH) {
                            continue;
                        }
                        for (kw = 0; kw < KW; ++kw) {
                            int32_t iw = iw_base + kw * dil_w;
                            if (iw < 0 || iw >= IW) {
                                continue;
                            }
                            {
                                int32_t iv = (int32_t)in_batch[((size_t)ih * (size_t)IW + (size_t)iw) * (size_t)C + (size_t)c];
                                int32_t wv = (int32_t)w_data[((size_t)kh * (size_t)KW + (size_t)kw) * (size_t)C + (size_t)c];
                                acc += (iv - in_zp) * wv;
                            }
                        }
                    }

                    out_pixel[c] = tw_dw_finalize_i8(acc, &rq[c], out_zp, p->act_min, p->act_max);
                }
            }
        }
    }
}

#endif /* SIMD DWConv2D */

tw_status_t tw_op_dwconv2d(tw_ctx_t *ctx, const tw_op_desc_t *op) {
    const tw_tensor_desc_t   *in_desc;
    const tw_tensor_desc_t   *w_desc;
    const tw_tensor_desc_t   *bias_desc;
    const tw_tensor_desc_t   *rq_desc;
    const tw_tensor_desc_t   *out_desc;
    const int8_t             *in_data;
    const int8_t             *w_data;
    const int32_t            *bias_data;
    const tw_requant_param_t *rq_data;
    int8_t                   *out_data;
    tw_conv2d_param_t         param;
    int32_t                   N, IH, IW, C;
    int32_t                   KH, KW;
    int32_t                   OH, OW;

    if (ctx == NULL || op == NULL || ctx->model == NULL) {
        return TW_ERR_NULL_PTR;
    }
    if (op->num_inputs != 4U || op->param_size < sizeof(tw_conv2d_param_t)) {
        return TW_ERR_INVALID_GRAPH;
    }

    in_desc   = tw_model_get_tensor_desc(ctx->model, op->inputs[0]);
    w_desc    = tw_model_get_tensor_desc(ctx->model, op->inputs[1]);
    bias_desc = tw_model_get_tensor_desc(ctx->model, op->inputs[2]);
    rq_desc   = tw_model_get_tensor_desc(ctx->model, op->inputs[3]);
    out_desc  = tw_model_get_tensor_desc(ctx->model, op->output);

    if (in_desc == NULL || w_desc == NULL || bias_desc == NULL ||
        rq_desc == NULL || out_desc == NULL) {
        return TW_ERR_INVALID_GRAPH;
    }
    if (in_desc->dtype != TW_DTYPE_INT8 || w_desc->dtype != TW_DTYPE_INT8 ||
        bias_desc->dtype != TW_DTYPE_INT32 || rq_desc->dtype != TW_DTYPE_INT32 ||
        out_desc->dtype != TW_DTYPE_INT8) {
        return TW_ERR_INVALID_GRAPH;
    }

    memcpy(&param, ctx->model->param_pool + op->param_offset, sizeof(param));
    if (param.stride_h == 0U || param.stride_w == 0U ||
        param.dilation_h == 0U || param.dilation_w == 0U) {
        return TW_ERR_INVALID_GRAPH;
    }

    N  = in_desc->dims[0];
    IH = in_desc->dims[1];
    IW = in_desc->dims[2];
    C  = in_desc->dims[3];

    KH = w_desc->dims[1];
    KW = w_desc->dims[2];

    OH = out_desc->dims[1];
    OW = out_desc->dims[2];

    if (N <= 0 || IH <= 0 || IW <= 0 || C <= 0 ||
        KH <= 0 || KW <= 0 || OH <= 0 || OW <= 0) {
        return TW_ERR_INVALID_GRAPH;
    }
    if (w_desc->dims[0] != 1 || w_desc->dims[3] != C ||
        out_desc->dims[0] != N || out_desc->dims[3] != C) {
        return TW_ERR_INVALID_GRAPH;
    }
    if ((size_t)bias_desc->byte_size < (size_t)C * sizeof(int32_t) ||
        (size_t)rq_desc->byte_size < (size_t)C * sizeof(tw_requant_param_t)) {
        return TW_ERR_INVALID_GRAPH;
    }

    in_data   = (const int8_t *)tw_get_tensor_const_data(ctx, op->inputs[0]);
    w_data    = (const int8_t *)tw_get_tensor_const_data(ctx, op->inputs[1]);
    bias_data = (const int32_t *)tw_get_tensor_const_data(ctx, op->inputs[2]);
    rq_data   = (const tw_requant_param_t *)tw_get_tensor_const_data(ctx, op->inputs[3]);
    out_data  = (int8_t *)tw_get_tensor_data(ctx, op->output);

    if (in_data == NULL || w_data == NULL || bias_data == NULL ||
        rq_data == NULL || out_data == NULL) {
        return TW_ERR_INVALID_GRAPH;
    }

    if (ctx->backend == TW_BACKEND_SCALAR) {
        tw_dwconv2d_scalar_impl(
            in_data, N, IH, IW, C, in_desc->zero_point,
            w_data, KH, KW, bias_data, rq_data, &param,
            OH, OW, out_desc->zero_point, out_data);
    } else if (ctx->backend == TW_BACKEND_SIMD) {
#if defined(__AVX2__) || defined(__ARM_NEON) || defined(__ARM_NEON__)
        tw_dwconv2d_simd_impl(
            in_data, N, IH, IW, C, in_desc->zero_point,
            w_data, KH, KW, bias_data, rq_data, &param,
            OH, OW, out_desc->zero_point, out_data);
#else
        tw_dwconv2d_fast_impl(
            in_data, N, IH, IW, C, in_desc->zero_point,
            w_data, KH, KW, bias_data, rq_data, &param,
            OH, OW, out_desc->zero_point, out_data);
#endif
    } else {
        tw_dwconv2d_fast_impl(
            in_data, N, IH, IW, C, in_desc->zero_point,
            w_data, KH, KW, bias_data, rq_data, &param,
            OH, OW, out_desc->zero_point, out_data);
    }

    return TW_OK;
}
