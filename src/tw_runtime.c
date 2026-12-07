/**
 * @file tw_runtime.c
 * @brief 【太微算核 / TaiWei-NN】静态内存推理运行时与逐层微秒级 Profiler 实现
 *
 * 铁律：本文件全程严格禁止调用 malloc / calloc / realloc / free，所有状态与激活张量均托管于
 * 外部预分配静态缓冲区（arena_buf / scratch_buf），确保可原封不动运行于无操作系统的 MCU 裸机环境。
 */

#if !defined(_WIN32) && (defined(__unix__) || defined(__linux__) || defined(__APPLE__))
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 199309L
#endif
#endif

#include <string.h>

#include "tw_ops.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#elif defined(__unix__) || defined(__linux__) || defined(__APPLE__)
#include <time.h>
#endif

/* =========================================================================
 * 基础状态名称、后端查询与高精度微秒计时实现
 * ========================================================================= */

const char *tw_status_str(tw_status_t status) {
    switch (status) {
        case TW_OK:                  return "执行成功 (TW_OK)";
        case TW_ERR_NULL_PTR:        return "空指针参数 (TW_ERR_NULL_PTR)";
        case TW_ERR_INVALID_ARG:     return "非法参数或长度不匹配 (TW_ERR_INVALID_ARG)";
        case TW_ERR_INVALID_MAGIC:   return "模型魔数校验失败 (TW_ERR_INVALID_MAGIC)";
        case TW_ERR_UNSUPPORTED_VER: return "不支持的模型格式版本 (TW_ERR_UNSUPPORTED_VER)";
        case TW_ERR_CRC_MISMATCH:    return "CRC32 完整性校验失败 (TW_ERR_CRC_MISMATCH)";
        case TW_ERR_TRUNCATED:       return "模型数据截断或表段越界 (TW_ERR_TRUNCATED)";
        case TW_ERR_INVALID_GRAPH:   return "计算图结构描述非法 (TW_ERR_INVALID_GRAPH)";
        case TW_ERR_ARENA_TOO_SMALL: return "静态 Arena 内存池容量不足 (TW_ERR_ARENA_TOO_SMALL)";
        case TW_ERR_UNSUPPORTED_OP:  return "不支持的算子类型 (TW_ERR_UNSUPPORTED_OP)";
        case TW_ERR_IO:              return "文件读写或映射失败 (TW_ERR_IO)";
        case TW_ERR_NO_MEM:          return "宿主机加载内存不足 (TW_ERR_NO_MEM)";
        case TW_ERR_INTERNAL:        return "内部运行时错误 (TW_ERR_INTERNAL)";
        default:                     return "未知状态码";
    }
}

const char *tw_op_type_name(uint16_t op_type) {
    switch (op_type) {
        case TW_OP_CONV2D:         return "CONV2D";
        case TW_OP_DWCONV2D:       return "DWCONV2D";
        case TW_OP_FC:             return "FC";
        case TW_OP_MAXPOOL2D:      return "MAXPOOL2D";
        case TW_OP_AVGPOOL2D:      return "AVGPOOL2D";
        case TW_OP_GLOBAL_AVGPOOL: return "GLOBAL_AVGPOOL";
        case TW_OP_ADD:            return "ADD";
        case TW_OP_SOFTMAX:        return "SOFTMAX";
        case TW_OP_RESHAPE:        return "RESHAPE";
        default:                   return "UNKNOWN";
    }
}

const char *tw_backend_name(tw_backend_t backend) {
    switch (backend) {
        case TW_BACKEND_SCALAR: return "SCALAR";
        case TW_BACKEND_FAST:   return "FAST";
        case TW_BACKEND_SIMD:   return "SIMD";
        default:                return "UNKNOWN";
    }
}

int tw_backend_has_simd(void) {
#if defined(__AVX2__) || defined(__ARM_NEON) || defined(__ARM_NEON__)
    return 1;
#else
    return 0;
#endif
}

uint64_t tw_time_us(void) {
#if defined(_WIN32)
    LARGE_INTEGER freq;
    LARGE_INTEGER cnt;
    uint64_t      q;
    uint64_t      f;
    if (!QueryPerformanceFrequency(&freq) || freq.QuadPart <= 0) {
        return 0ULL;
    }
    if (!QueryPerformanceCounter(&cnt)) {
        return 0ULL;
    }
    q = (uint64_t)cnt.QuadPart;
    f = (uint64_t)freq.QuadPart;
    /* 纯 64 位整除防大计数溢出 */
    return (q / f) * 1000000ULL + ((q % f) * 1000000ULL) / f;
#elif defined(__unix__) || defined(__linux__) || defined(__APPLE__)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
#else
    /* 裸机 MCU 环境请通过 tw_set_timer_fn 接入 DWT->CYCCNT 或硬件定时器 */
    return 0ULL;
#endif
}

/** 内部辅助：读取上下文当前有效计时器（优先用户注入回调） */
static uint64_t tw_ctx_now_us(const tw_ctx_t *ctx) {
    if (ctx != NULL && ctx->timer_fn != NULL) {
        return ctx->timer_fn(ctx->timer_user);
    }
    return tw_time_us();
}

/** 内部辅助：估算单层算子的理论乘加次数 MACs（供 Profiler 展示算力占比） */
static uint64_t tw_estimate_op_macs(const tw_model_t *model, const tw_op_desc_t *op) {
    const tw_tensor_desc_t *out_desc;
    const tw_tensor_desc_t *w_desc;
    uint64_t                out_elems;

    if (model == NULL || op == NULL) {
        return 0ULL;
    }

    out_desc  = &model->tensors[op->output];
    out_elems = (uint64_t)tw_tensor_numel(out_desc);

    switch (op->op_type) {
        case TW_OP_CONV2D:
            /* 权重 [OC, KH, KW, IC]，每个输出点做 KH*KW*IC 次乘加 */
            w_desc = &model->tensors[op->inputs[1]];
            return out_elems * (uint64_t)w_desc->dims[1] * (uint64_t)w_desc->dims[2] * (uint64_t)w_desc->dims[3];
        case TW_OP_DWCONV2D:
            /* 权重 [1, KH, KW, C]，每个输出点做 KH*KW 次乘加 */
            w_desc = &model->tensors[op->inputs[1]];
            return out_elems * (uint64_t)w_desc->dims[1] * (uint64_t)w_desc->dims[2];
        case TW_OP_FC:
            /* 权重 [OC, IC, 1, 1]，每个输出点做 IC 次乘加 */
            w_desc = &model->tensors[op->inputs[1]];
            return out_elems * (uint64_t)w_desc->dims[1];
        case TW_OP_ADD:
        case TW_OP_SOFTMAX:
        case TW_OP_MAXPOOL2D:
        case TW_OP_AVGPOOL2D:
        case TW_OP_GLOBAL_AVGPOOL:
            return out_elems;
        default:
            return 0ULL;
    }
}

/* =========================================================================
 * 运行时初始化与配置接口（全程零 malloc）
 * ========================================================================= */

tw_status_t tw_runtime_init(
    tw_ctx_t         *ctx,
    const tw_model_t *model,
    uint8_t          *arena_buf,
    size_t            arena_cap,
    uint8_t          *scratch_buf,
    size_t            scratch_cap) {
    if (ctx == NULL || model == NULL || model->header == NULL) {
        return TW_ERR_NULL_PTR;
    }

    if (model->header->arena_size > 0U) {
        if (arena_buf == NULL) {
            return TW_ERR_NULL_PTR;
        }
        if (arena_cap < (size_t)model->header->arena_size) {
            return TW_ERR_ARENA_TOO_SMALL;
        }
    }

    memset(ctx, 0, sizeof(*ctx));
    ctx->model       = model;
    ctx->arena_buf   = arena_buf;
    ctx->arena_cap   = arena_cap;
    ctx->scratch_buf = scratch_buf;
    ctx->scratch_cap = (scratch_buf != NULL) ? scratch_cap : 0U;
    ctx->backend     = tw_backend_has_simd() ? TW_BACKEND_SIMD : TW_BACKEND_FAST;
    ctx->profile     = NULL;
    ctx->timer_fn    = NULL;
    ctx->timer_user  = NULL;
    ctx->last_run_us = 0ULL;

    /* 确定性初始化 Arena 内存，防止首次读到未定义脏数据 */
    if (arena_buf != NULL && model->header->arena_size > 0U) {
        memset(arena_buf, 0, (size_t)model->header->arena_size);
    }

    return TW_OK;
}

tw_status_t tw_set_backend(tw_ctx_t *ctx, tw_backend_t backend) {
    if (ctx == NULL) {
        return TW_ERR_NULL_PTR;
    }
    if (backend != TW_BACKEND_SCALAR &&
        backend != TW_BACKEND_FAST &&
        backend != TW_BACKEND_SIMD) {
        return TW_ERR_INVALID_ARG;
    }
    ctx->backend = backend;
    return TW_OK;
}

tw_backend_t tw_get_backend(const tw_ctx_t *ctx) {
    if (ctx == NULL) {
        return TW_BACKEND_SCALAR;
    }
    return ctx->backend;
}

void tw_set_profile(tw_ctx_t *ctx, tw_profile_t *profile) {
    if (ctx == NULL) {
        return;
    }
    ctx->profile = profile;
}

void tw_profile_reset(tw_profile_t *profile) {
    if (profile == NULL) {
        return;
    }
    memset(profile, 0, sizeof(*profile));
}

void tw_set_timer_fn(tw_ctx_t *ctx, tw_timer_us_fn fn, void *user_data) {
    if (ctx == NULL) {
        return;
    }
    ctx->timer_fn   = fn;
    ctx->timer_user = user_data;
}

/* =========================================================================
 * 张量数据访问与边界量化/反量化辅助接口
 * ========================================================================= */

void *tw_get_tensor_data(const tw_ctx_t *ctx, uint16_t tensor_idx) {
    const tw_tensor_desc_t *desc;

    if (ctx == NULL || ctx->model == NULL || ctx->model->header == NULL) {
        return NULL;
    }
    if ((uint32_t)tensor_idx >= ctx->model->header->num_tensors) {
        return NULL;
    }

    desc = &ctx->model->tensors[tensor_idx];
    if (desc->mem_type != TW_MEM_ARENA || ctx->arena_buf == NULL) {
        return NULL;
    }
    if ((size_t)desc->data_offset + (size_t)desc->byte_size > ctx->arena_cap) {
        return NULL;
    }

    return (void *)(ctx->arena_buf + desc->data_offset);
}

const void *tw_get_tensor_const_data(const tw_ctx_t *ctx, uint16_t tensor_idx) {
    const tw_tensor_desc_t *desc;

    if (ctx == NULL || ctx->model == NULL || ctx->model->header == NULL) {
        return NULL;
    }
    if ((uint32_t)tensor_idx >= ctx->model->header->num_tensors) {
        return NULL;
    }

    desc = &ctx->model->tensors[tensor_idx];
    if (desc->mem_type == TW_MEM_ARENA) {
        if (ctx->arena_buf == NULL ||
            (size_t)desc->data_offset + (size_t)desc->byte_size > ctx->arena_cap) {
            return NULL;
        }
        return (const void *)(ctx->arena_buf + desc->data_offset);
    } else {
        if (ctx->model->weight_pool == NULL ||
            (size_t)desc->data_offset + (size_t)desc->byte_size > ctx->model->weight_pool_size) {
            return NULL;
        }
        return (const void *)(ctx->model->weight_pool + desc->data_offset);
    }
}

int8_t *tw_get_input_ptr(const tw_ctx_t *ctx, const tw_tensor_desc_t **out_desc) {
    uint16_t idx;

    if (ctx == NULL || ctx->model == NULL || ctx->model->header == NULL) {
        return NULL;
    }

    idx = ctx->model->header->input_tensor_idx;
    if (out_desc != NULL) {
        *out_desc = &ctx->model->tensors[idx];
    }
    return (int8_t *)tw_get_tensor_data(ctx, idx);
}

const int8_t *tw_get_output_ptr(const tw_ctx_t *ctx, const tw_tensor_desc_t **out_desc) {
    uint16_t idx;

    if (ctx == NULL || ctx->model == NULL || ctx->model->header == NULL) {
        return NULL;
    }

    idx = ctx->model->header->output_tensor_idx;
    if (out_desc != NULL) {
        *out_desc = &ctx->model->tensors[idx];
    }
    return (const int8_t *)tw_get_tensor_const_data(ctx, idx);
}

tw_status_t tw_set_input_i8(tw_ctx_t *ctx, const int8_t *data, size_t len) {
    const tw_tensor_desc_t *desc = NULL;
    int8_t                 *dst;

    if (ctx == NULL || data == NULL) {
        return TW_ERR_NULL_PTR;
    }

    dst = tw_get_input_ptr(ctx, &desc);
    if (dst == NULL || desc == NULL) {
        return TW_ERR_INVALID_GRAPH;
    }
    if (len != (size_t)desc->byte_size) {
        return TW_ERR_INVALID_ARG;
    }

    memcpy(dst, data, len);
    return TW_OK;
}

tw_status_t tw_get_output_i8(const tw_ctx_t *ctx, int8_t *out, size_t len) {
    const tw_tensor_desc_t *desc = NULL;
    const int8_t           *src;

    if (ctx == NULL || out == NULL) {
        return TW_ERR_NULL_PTR;
    }

    src = tw_get_output_ptr(ctx, &desc);
    if (src == NULL || desc == NULL) {
        return TW_ERR_INVALID_GRAPH;
    }
    if (len != (size_t)desc->byte_size) {
        return TW_ERR_INVALID_ARG;
    }

    memcpy(out, src, len);
    return TW_OK;
}

tw_status_t tw_quantize_input_f32(tw_ctx_t *ctx, const float *src, size_t count) {
    const tw_tensor_desc_t *desc = NULL;
    int8_t                 *dst;
    float                   inv_scale;
    int32_t                 zp;
    size_t                  i;

    if (ctx == NULL || src == NULL) {
        return TW_ERR_NULL_PTR;
    }

    dst = tw_get_input_ptr(ctx, &desc);
    if (dst == NULL || desc == NULL) {
        return TW_ERR_INVALID_GRAPH;
    }
    if (count != (size_t)desc->byte_size || desc->scale <= 0.0f) {
        return TW_ERR_INVALID_ARG;
    }

    inv_scale = 1.0f / desc->scale;
    zp        = desc->zero_point;

    /* 零 <math.h> 依赖的四舍五入量化（仅用于模型输入边界转换） */
    for (i = 0U; i < count; ++i) {
        float   scaled = src[i] * inv_scale;
        int32_t q;
        if (scaled >= 0.0f) {
            q = (int32_t)(scaled + 0.5f) + zp;
        } else {
            q = (int32_t)(scaled - 0.5f) + zp;
        }
        dst[i] = tw_clamp_i8(q, -128, 127);
    }

    return TW_OK;
}

tw_status_t tw_dequantize_output_f32(const tw_ctx_t *ctx, float *dst, size_t count) {
    const tw_tensor_desc_t *desc = NULL;
    const int8_t           *src;
    float                   scale;
    int32_t                 zp;
    size_t                  i;

    if (ctx == NULL || dst == NULL) {
        return TW_ERR_NULL_PTR;
    }

    src = tw_get_output_ptr(ctx, &desc);
    if (src == NULL || desc == NULL) {
        return TW_ERR_INVALID_GRAPH;
    }
    if (count != (size_t)desc->byte_size) {
        return TW_ERR_INVALID_ARG;
    }

    scale = desc->scale;
    zp    = desc->zero_point;
    for (i = 0U; i < count; ++i) {
        dst[i] = (float)((int32_t)src[i] - zp) * scale;
    }

    return TW_OK;
}

/* =========================================================================
 * 核心推理执行引擎（逐算子拓扑调度 + 可选微秒级逐层剖析）
 * ========================================================================= */

tw_status_t tw_run(tw_ctx_t *ctx) {
    const tw_model_t *model;
    uint32_t          num_ops;
    uint32_t          i;
    uint64_t          t_start;
    uint64_t          t_end;
    tw_status_t       st;

    if (ctx == NULL || ctx->model == NULL || ctx->model->header == NULL) {
        return TW_ERR_NULL_PTR;
    }

    model   = ctx->model;
    num_ops = model->header->num_ops;

    if (ctx->profile != NULL) {
        uint32_t cap = (num_ops < TW_MAX_PROFILE_OPS) ? num_ops : TW_MAX_PROFILE_OPS;
        if (ctx->profile->num_ops == 0U) {
            ctx->profile->num_ops = cap;
            for (i = 0U; i < cap; ++i) {
                ctx->profile->ops[i].op_idx  = (uint16_t)i;
                ctx->profile->ops[i].op_type = model->ops[i].op_type;
                ctx->profile->ops[i].macs    = tw_estimate_op_macs(model, &model->ops[i]);
            }
        }
    }

    t_start = tw_ctx_now_us(ctx);

    for (i = 0U; i < num_ops; ++i) {
        const tw_op_desc_t *op = &model->ops[i];

        if (ctx->profile != NULL && i < TW_MAX_PROFILE_OPS) {
            uint64_t op_t0 = tw_ctx_now_us(ctx);
            uint64_t op_t1;

            st = tw_dispatch_op(ctx, op);
            if (st != TW_OK) {
                return st;
            }

            op_t1 = tw_ctx_now_us(ctx);
            ctx->profile->ops[i].time_us += (op_t1 >= op_t0) ? (op_t1 - op_t0) : 0ULL;
            ctx->profile->ops[i].call_count += 1ULL;
        } else {
            st = tw_dispatch_op(ctx, op);
            if (st != TW_OK) {
                return st;
            }
        }
    }

    t_end = tw_ctx_now_us(ctx);
    ctx->last_run_us = (t_end >= t_start) ? (t_end - t_start) : 0ULL;

    if (ctx->profile != NULL) {
        ctx->profile->total_runs += 1U;
        ctx->profile->total_us   += ctx->last_run_us;
    }

    return TW_OK;
}
