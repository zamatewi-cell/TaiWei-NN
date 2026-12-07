/**
 * @file tw_op_conv2d.c
 * @brief 【太微算核 / TaiWei-NN】全整数标准二维卷积（Conv2D，含 H=1 一维时序卷积）算子实现
 *
 * 支持特性：
 *   1. 完整支持任意 stride、pad、dilation、NHWC 输入/输出、OHWI 对称 INT8 权重、逐通道重缩放与融合激活；
 *   2. 三档加速后端逐 bit 100% 一致：
 *      - TW_BACKEND_SCALAR：纯 C99 标量直接卷积（零临时缓冲，适合任意裸机 MCU）；
 *      - TW_BACKEND_FAST  ：1x1 点卷积零拷贝直通 FAST GEMM；常规卷积走分块 im2col + 4x4 FAST GEMM；
 *      - TW_BACKEND_SIMD  ：1x1 点卷积零拷贝直通 SIMD GEMM；常规卷积走分块 im2col + AVX2/NEON SIMD GEMM；
 *   3. 严格零 malloc：im2col 仅使用外部静态 ctx->scratch_buf；若 scratch_buf 为 NULL 或容量不足 1 行，
 *      自动优雅回退至无 scratch 的直接点积卷积路径，绝不崩溃或越界！
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "tw_ops.h"

/** 限制单次 im2col 分块最大行数，确保展平矩阵常驻 L1 数据缓存 */
#define TW_CONV_IM2COL_MAX_TILE_M 64

/**
 * @brief 标量直接卷积参考实现（SCALAR 后端，同时作为极端 scratch 不足时的安全参考）
 */
static void tw_conv2d_scalar_impl(
    const int8_t             *in_data,
    int32_t                   N,
    int32_t                   IH,
    int32_t                   IW,
    int32_t                   IC,
    int32_t                   in_zp,
    const int8_t             *w_data,
    int32_t                   OC,
    int32_t                   KH,
    int32_t                   KW,
    const int32_t            *bias,
    const tw_requant_param_t *rq,
    const tw_conv2d_param_t  *p,
    int32_t                   OH,
    int32_t                   OW,
    int32_t                   out_zp,
    int8_t                   *out_data) {
    int32_t stride_h   = (int32_t)p->stride_h;
    int32_t stride_w   = (int32_t)p->stride_w;
    int32_t pad_h      = (int32_t)p->pad_h;
    int32_t pad_w      = (int32_t)p->pad_w;
    int32_t dil_h      = (int32_t)p->dilation_h;
    int32_t dil_w      = (int32_t)p->dilation_w;
    size_t  w_oc_step  = (size_t)KH * (size_t)KW * (size_t)IC;
    int32_t n, oh, ow, oc, kh, kw, ic;

    for (n = 0; n < N; ++n) {
        const int8_t *in_batch  = in_data  + (size_t)n * (size_t)IH * (size_t)IW * (size_t)IC;
        int8_t       *out_batch = out_data + (size_t)n * (size_t)OH * (size_t)OW * (size_t)OC;

        for (oh = 0; oh < OH; ++oh) {
            int32_t ih_base = oh * stride_h - pad_h;

            for (ow = 0; ow < OW; ++ow) {
                int32_t iw_base   = ow * stride_w - pad_w;
                int8_t *out_pixel = out_batch + ((size_t)oh * (size_t)OW + (size_t)ow) * (size_t)OC;

                for (oc = 0; oc < OC; ++oc) {
                    const int8_t *w_oc = w_data + (size_t)oc * w_oc_step;
                    int64_t       acc  = (int64_t)bias[oc];

                    for (kh = 0; kh < KH; ++kh) {
                        int32_t ih = ih_base + kh * dil_h;
                        if (ih < 0 || ih >= IH) {
                            /* 越界填充区语义值为 in_zp，(in_zp - in_zp) * w == 0，直接跳过 */
                            continue;
                        }
                        for (kw = 0; kw < KW; ++kw) {
                            int32_t       iw = iw_base + kw * dil_w;
                            const int8_t *in_ptr;
                            const int8_t *w_ptr;

                            if (iw < 0 || iw >= IW) {
                                continue;
                            }
                            in_ptr = in_batch + ((size_t)ih * (size_t)IW + (size_t)iw) * (size_t)IC;
                            w_ptr  = w_oc + ((size_t)kh * (size_t)KW + (size_t)kw) * (size_t)IC;

                            for (ic = 0; ic < IC; ++ic) {
                                acc += (int64_t)((int32_t)in_ptr[ic] - in_zp) * (int64_t)w_ptr[ic];
                            }
                        }
                    }

                    {
                        int32_t q = tw_requantize_q31((int32_t)acc, rq[oc].mult, rq[oc].shift) + out_zp;
                        out_pixel[oc] = tw_clamp_i8(q, p->act_min, p->act_max);
                    }
                }
            }
        }
    }
}

/**
 * @brief 无 scratch 优雅回退路径：按有效核位置复用 FAST/SIMD 向量点积原语
 *
 * 当调用者传入 scratch_buf == NULL 或 scratch_cap < KH*KW*IC 时启用，全程零 malloc、零崩溃。
 */
static void tw_conv2d_direct_dot_fallback(
    tw_backend_t              backend,
    const int8_t             *in_data,
    int32_t                   N,
    int32_t                   IH,
    int32_t                   IW,
    int32_t                   IC,
    int32_t                   in_zp,
    const int8_t             *w_data,
    int32_t                   OC,
    int32_t                   KH,
    int32_t                   KW,
    const int32_t            *bias,
    const tw_requant_param_t *rq,
    const tw_conv2d_param_t  *p,
    int32_t                   OH,
    int32_t                   OW,
    int32_t                   out_zp,
    int8_t                   *out_data) {
    int32_t stride_h  = (int32_t)p->stride_h;
    int32_t stride_w  = (int32_t)p->stride_w;
    int32_t pad_h     = (int32_t)p->pad_h;
    int32_t pad_w     = (int32_t)p->pad_w;
    int32_t dil_h     = (int32_t)p->dilation_h;
    int32_t dil_w     = (int32_t)p->dilation_w;
    size_t  w_oc_step = (size_t)KH * (size_t)KW * (size_t)IC;
    int32_t n, oh, ow, oc, kh, kw;

    for (n = 0; n < N; ++n) {
        const int8_t *in_batch  = in_data  + (size_t)n * (size_t)IH * (size_t)IW * (size_t)IC;
        int8_t       *out_batch = out_data + (size_t)n * (size_t)OH * (size_t)OW * (size_t)OC;

        for (oh = 0; oh < OH; ++oh) {
            int32_t ih_base = oh * stride_h - pad_h;

            for (ow = 0; ow < OW; ++ow) {
                int32_t iw_base   = ow * stride_w - pad_w;
                int8_t *out_pixel = out_batch + ((size_t)oh * (size_t)OW + (size_t)ow) * (size_t)OC;

                for (oc = 0; oc < OC; ++oc) {
                    const int8_t *w_oc = w_data + (size_t)oc * w_oc_step;
                    int64_t       acc  = (int64_t)bias[oc];

                    for (kh = 0; kh < KH; ++kh) {
                        int32_t ih = ih_base + kh * dil_h;
                        if (ih < 0 || ih >= IH) {
                            continue;
                        }
                        for (kw = 0; kw < KW; ++kw) {
                            int32_t       iw = iw_base + kw * dil_w;
                            const int8_t *in_ptr;
                            const int8_t *w_ptr;
                            int32_t       partial;

                            if (iw < 0 || iw >= IW) {
                                continue;
                            }
                            in_ptr = in_batch + ((size_t)ih * (size_t)IW + (size_t)iw) * (size_t)IC;
                            w_ptr  = w_oc + ((size_t)kh * (size_t)KW + (size_t)kw) * (size_t)IC;

                            if (backend == TW_BACKEND_SIMD) {
                                partial = tw_dot_i8_simd(in_ptr, w_ptr, IC, in_zp);
                            } else {
                                partial = tw_dot_i8_fast(in_ptr, w_ptr, IC, in_zp);
                            }
                            acc += (int64_t)partial;
                        }
                    }

                    {
                        int32_t q = tw_requantize_q31((int32_t)acc, rq[oc].mult, rq[oc].shift) + out_zp;
                        out_pixel[oc] = tw_clamp_i8(q, p->act_min, p->act_max);
                    }
                }
            }
        }
    }
}

/**
 * @brief 分块 im2col 打包函数：将 [m_start, m_start + tile_m) 对应感受野连续展开到 dst[tile_m, K]
 *
 * 越界 padding 区域填入 (int8_t)in_zp，进入 GEMM 后与 (-in_zp) 抵消为精确 0，保证与标量完全等价。
 */
static void tw_im2col_tile_i8(
    const int8_t            *in_batch,
    int32_t                  IH,
    int32_t                  IW,
    int32_t                  IC,
    int8_t                   pad_val,
    int32_t                  KH,
    int32_t                  KW,
    const tw_conv2d_param_t *p,
    int32_t                  OW,
    int32_t                  m_start,
    int32_t                  tile_m,
    int8_t                  *dst) {
    int32_t stride_h = (int32_t)p->stride_h;
    int32_t stride_w = (int32_t)p->stride_w;
    int32_t pad_h    = (int32_t)p->pad_h;
    int32_t pad_w    = (int32_t)p->pad_w;
    int32_t dil_h    = (int32_t)p->dilation_h;
    int32_t dil_w    = (int32_t)p->dilation_w;
    size_t  ic_bytes = (size_t)IC;
    size_t  k_bytes  = (size_t)KH * (size_t)KW * ic_bytes;
    int32_t t;

    for (t = 0; t < tile_m; ++t) {
        int32_t m_idx   = m_start + t;
        int32_t oh      = m_idx / OW;
        int32_t ow      = m_idx - oh * OW;
        int32_t ih_base = oh * stride_h - pad_h;
        int32_t iw_base = ow * stride_w - pad_w;
        int8_t *row_dst = dst + (size_t)t * k_bytes;
        int32_t kh;

        for (kh = 0; kh < KH; ++kh) {
            int32_t ih = ih_base + kh * dil_h;

            if (ih < 0 || ih >= IH) {
                memset(row_dst, (int)(uint8_t)pad_val, (size_t)KW * ic_bytes);
                row_dst += (size_t)KW * ic_bytes;
            } else {
                const int8_t *in_row = in_batch + (size_t)ih * (size_t)IW * ic_bytes;
                int32_t       kw;

                for (kw = 0; kw < KW; ++kw) {
                    int32_t iw = iw_base + kw * dil_w;
                    if (iw < 0 || iw >= IW) {
                        memset(row_dst, (int)(uint8_t)pad_val, ic_bytes);
                    } else {
                        memcpy(row_dst, in_row + (size_t)iw * ic_bytes, ic_bytes);
                    }
                    row_dst += ic_bytes;
                }
            }
        }
    }
}

tw_status_t tw_op_conv2d(tw_ctx_t *ctx, const tw_op_desc_t *op) {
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
    int32_t                   N, IH, IW, IC;
    int32_t                   OC, KH, KW;
    int32_t                   OH, OW;
    int32_t                   in_zp, out_zp;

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
    IC = in_desc->dims[3];

    OC = w_desc->dims[0];
    KH = w_desc->dims[1];
    KW = w_desc->dims[2];

    OH = out_desc->dims[1];
    OW = out_desc->dims[2];

    if (N <= 0 || IH <= 0 || IW <= 0 || IC <= 0 ||
        OC <= 0 || KH <= 0 || KW <= 0 || OH <= 0 || OW <= 0) {
        return TW_ERR_INVALID_GRAPH;
    }
    if (out_desc->dims[0] != N || out_desc->dims[3] != OC || w_desc->dims[3] != IC) {
        return TW_ERR_INVALID_GRAPH;
    }
    if ((size_t)bias_desc->byte_size < (size_t)OC * sizeof(int32_t) ||
        (size_t)rq_desc->byte_size < (size_t)OC * sizeof(tw_requant_param_t)) {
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

    in_zp  = in_desc->zero_point;
    out_zp = out_desc->zero_point;

    /* 分支 1：SCALAR 纯标量参考后端 */
    if (ctx->backend == TW_BACKEND_SCALAR) {
        tw_conv2d_scalar_impl(
            in_data, N, IH, IW, IC, in_zp,
            w_data, OC, KH, KW,
            bias_data, rq_data, &param,
            OH, OW, out_zp, out_data);
        return TW_OK;
    }

    /* 分支 2：1x1 点卷积（stride=1, pad=0）零拷贝直通 GEMM，完全不消耗 scratch_buf */
    if (KH == 1 && KW == 1 &&
        param.stride_h == 1U && param.stride_w == 1U &&
        param.pad_h == 0U && param.pad_w == 0U &&
        OH == IH && OW == IW) {
        int32_t M_total = N * OH * OW;
        if (ctx->backend == TW_BACKEND_SIMD) {
            tw_gemm_i8_i32_simd(
                M_total, OC, IC,
                in_data, IC, in_zp,
                w_data, IC,
                bias_data, rq_data,
                out_zp, param.act_min, param.act_max,
                out_data, OC);
        } else {
            tw_gemm_i8_i32_fast(
                M_total, OC, IC,
                in_data, IC, in_zp,
                w_data, IC,
                bias_data, rq_data,
                out_zp, param.act_min, param.act_max,
                out_data, OC);
        }
        return TW_OK;
    }

    /* 分支 3：通用 Conv2D 分块 im2col + GEMM（仅使用静态 ctx->scratch_buf） */
    {
        uint64_t k_u64 = (uint64_t)KH * (uint64_t)KW * (uint64_t)IC;
        int32_t  K;
        size_t   max_rows;

        if (k_u64 > (uint64_t)INT32_MAX || in_zp < -128 || in_zp > 127) {
            tw_conv2d_direct_dot_fallback(
                ctx->backend,
                in_data, N, IH, IW, IC, in_zp,
                w_data, OC, KH, KW,
                bias_data, rq_data, &param,
                OH, OW, out_zp, out_data);
            return TW_OK;
        }

        K = (int32_t)k_u64;
        max_rows = (ctx->scratch_buf != NULL && K > 0) ? (ctx->scratch_cap / (size_t)K) : 0U;

        if (max_rows == 0U) {
            /* scratch 容量不足 1 行时优雅回退至无 scratch 直接点积卷积，绝不崩溃或 malloc */
            tw_conv2d_direct_dot_fallback(
                ctx->backend,
                in_data, N, IH, IW, IC, in_zp,
                w_data, OC, KH, KW,
                bias_data, rq_data, &param,
                OH, OW, out_zp, out_data);
            return TW_OK;
        }

        {
            int32_t tile_m_cap = (max_rows > (size_t)TW_CONV_IM2COL_MAX_TILE_M)
                                     ? TW_CONV_IM2COL_MAX_TILE_M
                                     : (int32_t)max_rows;
            int8_t *im2col_buf = (int8_t *)ctx->scratch_buf;
            int32_t M_spatial  = OH * OW;
            int32_t n;

            for (n = 0; n < N; ++n) {
                const int8_t *in_batch  = in_data  + (size_t)n * (size_t)IH * (size_t)IW * (size_t)IC;
                int8_t       *out_batch = out_data + (size_t)n * (size_t)M_spatial * (size_t)OC;
                int32_t       m_start   = 0;

                while (m_start < M_spatial) {
                    int32_t remain = M_spatial - m_start;
                    int32_t cur_m  = (remain < tile_m_cap) ? remain : tile_m_cap;
                    int8_t *out_tile = out_batch + (size_t)m_start * (size_t)OC;

                    tw_im2col_tile_i8(
                        in_batch, IH, IW, IC, (int8_t)in_zp,
                        KH, KW, &param, OW,
                        m_start, cur_m, im2col_buf);

                    if (ctx->backend == TW_BACKEND_SIMD) {
                        tw_gemm_i8_i32_simd(
                            cur_m, OC, K,
                            im2col_buf, K, in_zp,
                            w_data, K,
                            bias_data, rq_data,
                            out_zp, param.act_min, param.act_max,
                            out_tile, OC);
                    } else {
                        tw_gemm_i8_i32_fast(
                            cur_m, OC, K,
                            im2col_buf, K, in_zp,
                            w_data, K,
                            bias_data, rq_data,
                            out_zp, param.act_min, param.act_max,
                            out_tile, OC);
                    }

                    m_start += cur_m;
                }
            }
        }
    }

    return TW_OK;
}
