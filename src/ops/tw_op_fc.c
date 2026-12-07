/**
 * @file tw_op_fc.c
 * @brief 【太微算核 / TaiWei-NN】全整数全连接层（Fully Connected / Dense）算子实现
 *
 * 布局与语义契约：
 *   - inputs[0]：输入激活（INT8），支持 2D [N, IC, 1, 1]、4D [N, H, W, C]（自动按 IC = H*W*C 展平）
 *                以及单样本 1D [IC, 1, 1, 1]；
 *   - inputs[1]：权重矩阵（对称 INT8，zero_point=0），布局 [OC, IC, 1, 1]；
 *   - inputs[2]：偏置向量（INT32，长度 OC）；
 *   - inputs[3]：逐通道重缩放参数（INT32，dims=[OC, 2, 1, 1]，即 tw_requant_param_t[OC]）；
 *   - output   ：输出激活（INT8），总元素数 N * OC（兼容 [N, OC, 1, 1] 或 [N, 1, 1, OC]）。
 *
 * 三档后端直接复用 tw_gemm.c 经严格验证的矩阵乘法内核：
 *   - SCALAR：tw_gemm_i8_i32_scalar（纯标量参考实现）；
 *   - FAST  ：tw_gemm_i8_i32_fast（单样本 1x4 通道 4 路展开累加 / 多样本 4x4 寄存器分块）；
 *   - SIMD  ：tw_gemm_i8_i32_simd（AVX2 / ARM NEON 向量点积加速微内核，无 SIMD 自动回退 FAST）。
 * 全程零 malloc、零浮点、三档输出逐 bit 100% 一致。
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "tw_ops.h"

tw_status_t tw_op_fc(tw_ctx_t *ctx, const tw_op_desc_t *op) {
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
    tw_fc_param_t             param;
    int32_t                   N;
    int32_t                   OC;
    int32_t                   IC;
    size_t                    in_numel;
    size_t                    out_numel;

    if (ctx == NULL || op == NULL || ctx->model == NULL) {
        return TW_ERR_NULL_PTR;
    }
    if (op->num_inputs != 4U || op->param_size < sizeof(tw_fc_param_t)) {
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

    OC = w_desc->dims[0];
    IC = w_desc->dims[1];
    N  = (in_desc->ndim == 1U) ? 1 : in_desc->dims[0];

    if (N <= 0 || OC <= 0 || IC <= 0) {
        return TW_ERR_INVALID_GRAPH;
    }

    in_numel  = tw_tensor_numel(in_desc);
    out_numel = tw_tensor_numel(out_desc);
    if (in_numel != (size_t)N * (size_t)IC || out_numel != (size_t)N * (size_t)OC) {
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

    switch (ctx->backend) {
        case TW_BACKEND_SCALAR:
            tw_gemm_i8_i32_scalar(
                N, OC, IC,
                in_data, IC, in_desc->zero_point,
                w_data, IC,
                bias_data, rq_data,
                out_desc->zero_point, param.act_min, param.act_max,
                out_data, OC);
            break;
        case TW_BACKEND_SIMD:
            tw_gemm_i8_i32_simd(
                N, OC, IC,
                in_data, IC, in_desc->zero_point,
                w_data, IC,
                bias_data, rq_data,
                out_desc->zero_point, param.act_min, param.act_max,
                out_data, OC);
            break;
        case TW_BACKEND_FAST:
        default:
            tw_gemm_i8_i32_fast(
                N, OC, IC,
                in_data, IC, in_desc->zero_point,
                w_data, IC,
                bias_data, rq_data,
                out_desc->zero_point, param.act_min, param.act_max,
                out_data, OC);
            break;
    }

    return TW_OK;
}
