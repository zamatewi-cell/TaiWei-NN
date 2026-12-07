/**
 * @file tw_dispatch.c
 * @brief 【太微算核 / TaiWei-NN】算子统一调度分发器实现
 *
 * 根据算子描述符中的 op_type 将执行请求零开销路由至对应算子内核。
 */

#include <stddef.h>

#include "tw_ops.h"

tw_status_t tw_dispatch_op(tw_ctx_t *ctx, const tw_op_desc_t *op) {
    if (ctx == NULL || op == NULL || ctx->model == NULL) {
        return TW_ERR_NULL_PTR;
    }

    switch (op->op_type) {
        case TW_OP_CONV2D:
            return tw_op_conv2d(ctx, op);
        case TW_OP_DWCONV2D:
            return tw_op_dwconv2d(ctx, op);
        case TW_OP_FC:
            return tw_op_fc(ctx, op);
        case TW_OP_MAXPOOL2D:
            return tw_op_maxpool2d(ctx, op);
        case TW_OP_AVGPOOL2D:
            return tw_op_avgpool2d(ctx, op);
        case TW_OP_GLOBAL_AVGPOOL:
            return tw_op_global_avgpool(ctx, op);
        case TW_OP_ADD:
            return tw_op_add(ctx, op);
        case TW_OP_SOFTMAX:
            return tw_op_softmax(ctx, op);
        case TW_OP_RESHAPE:
            return tw_op_reshape(ctx, op);
        default:
            return TW_ERR_UNSUPPORTED_OP;
    }
}
