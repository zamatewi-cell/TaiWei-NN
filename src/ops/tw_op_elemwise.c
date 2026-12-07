/**
 * @file tw_op_elemwise.c
 * @brief 【太微算核 / TaiWei-NN】全整数逐元素与形状算子族（ADD / SOFTMAX / RESHAPE）
 *
 * 严格遵循 tw_ops.h 精确全整数契约（零浮点、零 malloc、零 VLA、三档后端逐 bit 100% 一致）：
 *   1. ADD     ：残差连接逐元素加法，两分支先按 (1 << TW_ADD_LEFT_SHIFT) 对齐至高精定点域，
 *                分别调用 tw_requantize_q31 后相加，再重缩放至输出量化域并执行融合激活截断；
 *   2. SOFTMAX ：纯整数最大值平移 + tw_exp_neg_q8_to_q16 分解查表指数 + 64 位整数舍入归一化，
 *                输出标准 INT8 概率（scale=1/256, zero_point=-128），单调且总和近似 1；
 *   3. RESHAPE ：同偏移零拷贝直返，异偏移安全 memmove 拷贝。
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "tw_ops.h"

/** Softmax 栈上指数缓存最大类别数（超出时自动切换两遍无分配遍历） */
#define TW_SOFTMAX_STACK_CACHE_MAX 256

/* =========================================================================
 * 一、ADD 算子（残差跳连定点逐元素加法 + 融合激活）
 * ========================================================================= */

/** 单个元素的精确 7 步定点加法内联核心 */
static inline int8_t tw_add_elem_i8(
    int8_t                va,
    int8_t                vb,
    int32_t               zp_a,
    int32_t               zp_b,
    int32_t               zp_out,
    const tw_add_param_t *p) {
    /* 使用乘法替代对可能为负的有符号数左移，彻底杜绝 C99 未定义行为 */
    int32_t raw_a    = ((int32_t)va - zp_a) * (1 << TW_ADD_LEFT_SHIFT);
    int32_t raw_b    = ((int32_t)vb - zp_b) * (1 << TW_ADD_LEFT_SHIFT);
    int32_t scaled_a = tw_requantize_q31(raw_a, p->input_a_mult, p->input_a_shift);
    int32_t scaled_b = tw_requantize_q31(raw_b, p->input_b_mult, p->input_b_shift);
    int32_t raw_sum  = scaled_a + scaled_b;
    int32_t out_val  = tw_requantize_q31(raw_sum, p->out_mult, p->out_shift) + zp_out;
    return tw_clamp_i8(out_val, p->act_min, p->act_max);
}

tw_status_t tw_op_add(tw_ctx_t *ctx, const tw_op_desc_t *op) {
    const tw_tensor_desc_t *a_desc;
    const tw_tensor_desc_t *b_desc;
    const tw_tensor_desc_t *out_desc;
    const int8_t           *a_data;
    const int8_t           *b_data;
    int8_t                 *out_data;
    tw_add_param_t          param;
    size_t                  numel;
    int32_t                 zp_a, zp_b, zp_out;
    size_t                  i = 0U;

    if (ctx == NULL || op == NULL || ctx->model == NULL) {
        return TW_ERR_NULL_PTR;
    }
    if (op->num_inputs != 2U || op->param_size < sizeof(tw_add_param_t)) {
        return TW_ERR_INVALID_GRAPH;
    }

    a_desc   = tw_model_get_tensor_desc(ctx->model, op->inputs[0]);
    b_desc   = tw_model_get_tensor_desc(ctx->model, op->inputs[1]);
    out_desc = tw_model_get_tensor_desc(ctx->model, op->output);
    if (a_desc == NULL || b_desc == NULL || out_desc == NULL) {
        return TW_ERR_INVALID_GRAPH;
    }
    if (a_desc->dtype != TW_DTYPE_INT8 ||
        b_desc->dtype != TW_DTYPE_INT8 ||
        out_desc->dtype != TW_DTYPE_INT8) {
        return TW_ERR_INVALID_GRAPH;
    }

    numel = tw_tensor_numel(a_desc);
    if (numel == 0U ||
        numel != tw_tensor_numel(b_desc) ||
        numel != tw_tensor_numel(out_desc)) {
        return TW_ERR_INVALID_GRAPH;
    }

    a_data   = (const int8_t *)tw_get_tensor_const_data(ctx, op->inputs[0]);
    b_data   = (const int8_t *)tw_get_tensor_const_data(ctx, op->inputs[1]);
    out_data = (int8_t *)tw_get_tensor_data(ctx, op->output);
    if (a_data == NULL || b_data == NULL || out_data == NULL) {
        return TW_ERR_INVALID_GRAPH;
    }

    memcpy(&param, ctx->model->param_pool + op->param_offset, sizeof(param));
    zp_a   = a_desc->zero_point;
    zp_b   = b_desc->zero_point;
    zp_out = out_desc->zero_point;

    if (ctx->backend == TW_BACKEND_SCALAR) {
        for (i = 0U; i < numel; ++i) {
            out_data[i] = tw_add_elem_i8(a_data[i], b_data[i], zp_a, zp_b, zp_out, &param);
        }
    } else {
        /* FAST / SIMD 路径：4 路展开提升指令级并行，调用完全一致的定点原语保证逐 bit 零误差 */
        for (; i + 4U <= numel; i += 4U) {
            out_data[i + 0U] = tw_add_elem_i8(a_data[i + 0U], b_data[i + 0U], zp_a, zp_b, zp_out, &param);
            out_data[i + 1U] = tw_add_elem_i8(a_data[i + 1U], b_data[i + 1U], zp_a, zp_b, zp_out, &param);
            out_data[i + 2U] = tw_add_elem_i8(a_data[i + 2U], b_data[i + 2U], zp_a, zp_b, zp_out, &param);
            out_data[i + 3U] = tw_add_elem_i8(a_data[i + 3U], b_data[i + 3U], zp_a, zp_b, zp_out, &param);
        }
        for (; i < numel; ++i) {
            out_data[i] = tw_add_elem_i8(a_data[i], b_data[i], zp_a, zp_b, zp_out, &param);
        }
    }

    return TW_OK;
}

/* =========================================================================
 * 二、SOFTMAX 算子（纯整数分解查表指数 + 64 位定点归一化）
 * ========================================================================= */

/** 内部辅助：计算单个输入与行最大值之差对应的 Q0.16 指数值 */
static inline uint32_t tw_softmax_eval_exp(
    int8_t                    x_val,
    int8_t                    max_val,
    const tw_softmax_param_t *p) {
    int32_t diff = (int32_t)x_val - (int32_t)max_val; /* 严格落在 [-255, 0] */
    int32_t q8;

    if (diff < p->diff_min) {
        return 0U;
    }
    q8 = tw_requantize_q31(-diff, p->input_mult, p->input_shift);
    return tw_exp_neg_q8_to_q16((q8 < 0) ? 0U : (uint32_t)q8);
}

tw_status_t tw_op_softmax(tw_ctx_t *ctx, const tw_op_desc_t *op) {
    const tw_tensor_desc_t *in_desc;
    const tw_tensor_desc_t *out_desc;
    const int8_t           *in_data;
    int8_t                 *out_data;
    tw_softmax_param_t      param;
    size_t                  numel;
    int32_t                 axis_len;
    size_t                  num_rows;
    size_t                  r;

    if (ctx == NULL || op == NULL || ctx->model == NULL) {
        return TW_ERR_NULL_PTR;
    }
    if (op->num_inputs != 1U || op->param_size < sizeof(tw_softmax_param_t)) {
        return TW_ERR_INVALID_GRAPH;
    }

    in_desc  = tw_model_get_tensor_desc(ctx->model, op->inputs[0]);
    out_desc = tw_model_get_tensor_desc(ctx->model, op->output);
    if (in_desc == NULL || out_desc == NULL ||
        in_desc->dtype != TW_DTYPE_INT8 || out_desc->dtype != TW_DTYPE_INT8) {
        return TW_ERR_INVALID_GRAPH;
    }

    numel = tw_tensor_numel(in_desc);
    if (numel == 0U || numel != tw_tensor_numel(out_desc)) {
        return TW_ERR_INVALID_GRAPH;
    }

    axis_len = in_desc->dims[in_desc->ndim - 1U];
    if (axis_len <= 0 || (numel % (size_t)axis_len) != 0U) {
        return TW_ERR_INVALID_GRAPH;
    }
    num_rows = numel / (size_t)axis_len;

    in_data  = (const int8_t *)tw_get_tensor_const_data(ctx, op->inputs[0]);
    out_data = (int8_t *)tw_get_tensor_data(ctx, op->output);
    if (in_data == NULL || out_data == NULL) {
        return TW_ERR_INVALID_GRAPH;
    }

    memcpy(&param, ctx->model->param_pool + op->param_offset, sizeof(param));

    for (r = 0U; r < num_rows; ++r) {
        const int8_t *x_row   = in_data  + r * (size_t)axis_len;
        int8_t       *y_row   = out_data + r * (size_t)axis_len;
        int8_t        max_val = x_row[0];
        uint64_t      sum_exp = 0ULL;
        int32_t       c;

        /* 第 1 步：求当前行最大值（数值稳定平移，保证 diff <= 0） */
        for (c = 1; c < axis_len; ++c) {
            if (x_row[c] > max_val) {
                max_val = x_row[c];
            }
        }

        if (axis_len <= TW_SOFTMAX_STACK_CACHE_MAX) {
            /* 常见分类数 <= 256：使用固定小栈缓存避免重复查表，全程零 malloc 无 VLA */
            uint32_t exp_cache[TW_SOFTMAX_STACK_CACHE_MAX];

            for (c = 0; c < axis_len; ++c) {
                uint32_t ev = tw_softmax_eval_exp(x_row[c], max_val, &param);
                exp_cache[c] = ev;
                sum_exp += (uint64_t)ev;
            }

            if (sum_exp == 0ULL) {
                memset(y_row, (int)(uint8_t)(int8_t)(-128), (size_t)axis_len);
            } else {
                uint64_t half = sum_exp >> 1;
                for (c = 0; c < axis_len; ++c) {
                    uint32_t prob_q8 = (uint32_t)(((uint64_t)exp_cache[c] * 256ULL + half) / sum_exp);
                    y_row[c] = tw_clamp_i8((int32_t)prob_q8 - 128, -128, 127);
                }
            }
        } else {
            /* 超大类别数（> 256）：采用两遍遍历策略，严格零动态分配 */
            for (c = 0; c < axis_len; ++c) {
                sum_exp += (uint64_t)tw_softmax_eval_exp(x_row[c], max_val, &param);
            }

            if (sum_exp == 0ULL) {
                memset(y_row, (int)(uint8_t)(int8_t)(-128), (size_t)axis_len);
            } else {
                uint64_t half = sum_exp >> 1;
                for (c = 0; c < axis_len; ++c) {
                    uint32_t ev      = tw_softmax_eval_exp(x_row[c], max_val, &param);
                    uint32_t prob_q8 = (uint32_t)(((uint64_t)ev * 256ULL + half) / sum_exp);
                    y_row[c] = tw_clamp_i8((int32_t)prob_q8 - 128, -128, 127);
                }
            }
        }
    }

    return TW_OK;
}

/* =========================================================================
 * 三、RESHAPE 算子（零拷贝或安全 memmove）
 * ========================================================================= */

tw_status_t tw_op_reshape(tw_ctx_t *ctx, const tw_op_desc_t *op) {
    const tw_tensor_desc_t *in_desc;
    const tw_tensor_desc_t *out_desc;
    const void             *src;
    void                   *dst;

    if (ctx == NULL || op == NULL || ctx->model == NULL) {
        return TW_ERR_NULL_PTR;
    }
    if (op->num_inputs != 1U) {
        return TW_ERR_INVALID_GRAPH;
    }

    in_desc  = tw_model_get_tensor_desc(ctx->model, op->inputs[0]);
    out_desc = tw_model_get_tensor_desc(ctx->model, op->output);
    if (in_desc == NULL || out_desc == NULL) {
        return TW_ERR_INVALID_GRAPH;
    }
    if (in_desc->dtype != out_desc->dtype || in_desc->byte_size != out_desc->byte_size) {
        return TW_ERR_INVALID_GRAPH;
    }

    src = tw_get_tensor_const_data(ctx, op->inputs[0]);
    dst = tw_get_tensor_data(ctx, op->output);
    if (src == NULL || dst == NULL) {
        return TW_ERR_INVALID_GRAPH;
    }

    /* 若静态内存规划器将输入输出映射到同一 Arena 偏移，直接零拷贝返回 */
    if (dst == src || in_desc->byte_size == 0U) {
        return TW_OK;
    }

    /* 使用 memmove 确保即使静态 Arena 区域存在部分重叠也绝对安全 */
    memmove(dst, src, (size_t)in_desc->byte_size);
    return TW_OK;
}
