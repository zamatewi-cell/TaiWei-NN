/**
 * @file test_ops.c
 * @brief 【太微算核 / TaiWei-NN】核心算子单元测试、防御性校验测试与三档后端逐 bit 一致性验证
 *
 * 测试覆盖范围：
 *   1. 基础工具与精确整数数学原语：CRC32、tw_requantize_q31、tw_div_round_i32、tw_exp_neg_q8_to_q16；
 *   2. 底层向量点积与量化 GEMM 原语（SCALAR / FAST / SIMD 三档在对齐/非对齐/极值下逐 bit 一致）；
 *   3. 防御性错误拦截：空指针、坏 Magic、非法版本、截断缓冲、CRC32 篡改检测、Arena 容量不足、零 Scratch 回退；
 *   4. 全部 9 大核心算子（Conv2D / DWConv2D / FC / MaxPool2D / AvgPool2D / GlobalAvgPool / Add / Softmax / Reshape）
 *      的边界场景、独立参考对拍以及 SCALAR vs FAST vs SIMD 逐 bit 100% 一致性断言；
 *   5. 端到端迷你残差网络（含跳连 Add + 静态内存复用 + 逐层 Profiler + 浮点边界量化/反量化）。
 */

#ifdef _MSC_VER
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#endif

#include <inttypes.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "taiwei.h"
#include "tw_format.h"
#include "tw_ops.h"
#include "unit_all_ops_model.h"

/* =========================================================================
 * 轻量级测试框架与确定性伪随机工具
 * ========================================================================= */

static int g_total_checks = 0;
static int g_failed_checks = 0;
static int g_total_cases = 0;
static int g_failed_cases = 0;

static void check_cond(int cond, const char *expr, const char *msg, int line) {
    g_total_checks++;
    if (!cond) {
        g_failed_checks++;
        printf("  [失败] 行 %d: %s （条件: %s）\n", line, msg, expr);
    }
}

static void check_eq_i32(int32_t actual, int32_t expected, const char *msg, int line) {
    g_total_checks++;
    if (actual != expected) {
        g_failed_checks++;
        printf("  [失败] 行 %d: %s （实际=%" PRId32 ", 期望=%" PRId32 "）\n",
               line, msg, actual, expected);
    }
}

static void check_eq_u32(uint32_t actual, uint32_t expected, const char *msg, int line) {
    g_total_checks++;
    if (actual != expected) {
        g_failed_checks++;
        printf("  [失败] 行 %d: %s （实际=0x%08" PRIX32 ", 期望=0x%08" PRIX32 "）\n",
               line, msg, actual, expected);
    }
}

static void check_eq_i8_buf(const int8_t *actual, const int8_t *expected,
                            size_t len, const char *msg, int line) {
    size_t i;
    int mismatch_cnt = 0;
    size_t first_idx = 0;
    int32_t max_abs_err = 0;

    g_total_checks++;
    for (i = 0; i < len; ++i) {
        int32_t diff = (int32_t)actual[i] - (int32_t)expected[i];
        int32_t adiff = diff < 0 ? -diff : diff;
        if (adiff > 0) {
            if (mismatch_cnt == 0) {
                first_idx = i;
            }
            mismatch_cnt++;
            if (adiff > max_abs_err) {
                max_abs_err = adiff;
            }
        }
    }
    if (mismatch_cnt > 0) {
        g_failed_checks++;
        printf("  [失败] 行 %d: %s （共 %d/%" PRIu64 " 处不一致，最大误差=%" PRId32
               "，首个差异下标 %" PRIu64 ": 实际=%d 期望=%d）\n",
               line, msg, mismatch_cnt, (uint64_t)len, max_abs_err,
               (uint64_t)first_idx, (int)actual[first_idx], (int)expected[first_idx]);
    }
}

#define EXPECT_TRUE(cond, msg)      check_cond((cond) ? 1 : 0, #cond, (msg), __LINE__)
#define EXPECT_EQ_I32(a, b, msg)    check_eq_i32((int32_t)(a), (int32_t)(b), (msg), __LINE__)
#define EXPECT_EQ_U32(a, b, msg)    check_eq_u32((uint32_t)(a), (uint32_t)(b), (msg), __LINE__)
#define EXPECT_EQ_I8(a, b, n, msg)  check_eq_i8_buf((a), (b), (n), (msg), __LINE__)

typedef void (*test_case_fn)(void);

static void run_test_case(const char *name, test_case_fn fn) {
    int prev_failed = g_failed_checks;
    g_total_cases++;
    printf("[测试 %02d] %s ...\n", g_total_cases, name);
    fn();
    if (g_failed_checks == prev_failed) {
        printf("  -> 通过\n");
    } else {
        g_failed_cases++;
        printf("  -> 未通过（新增 %d 个失败断言）\n", g_failed_checks - prev_failed);
    }
}

/* 确定性 Xorshift32 伪随机数生成器，保证每次运行复现完全相同的测试数据 */
static uint32_t g_rng_state = 0x20261207U;

static void rng_seed(uint32_t seed) {
    g_rng_state = (seed == 0U) ? 1U : seed;
}

static uint32_t rng_next_u32(void) {
    uint32_t x = g_rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng_state = x;
    return x;
}

static int8_t rng_range_i8(int32_t lo, int32_t hi) {
    uint32_t span = (uint32_t)(hi - lo + 1);
    return (int8_t)(lo + (int32_t)(rng_next_u32() % span));
}

static int32_t rng_range_i32(int32_t lo, int32_t hi) {
    uint32_t span = (uint32_t)(hi - lo + 1);
    return lo + (int32_t)(rng_next_u32() % span);
}

static void fill_random_i8(int8_t *buf, size_t n, int32_t lo, int32_t hi) {
    size_t i;
    for (i = 0; i < n; ++i) {
        buf[i] = rng_range_i8(lo, hi);
    }
}

static void fill_random_i32(int32_t *buf, size_t n, int32_t lo, int32_t hi) {
    size_t i;
    for (i = 0; i < n; ++i) {
        buf[i] = rng_range_i32(lo, hi);
    }
}

static uint32_t align_up_u32(uint32_t val, uint32_t align) {
    return (val + align - 1U) & ~(align - 1U);
}

/* 辅助：根据浮点实数乘子生成与编译器契约一致的 (mult, shift)，零 libm 依赖 */
static tw_requant_param_t make_requant_param(double real_mult) {
    tw_requant_param_t p;
    int exp_val = 0;
    double mantissa = real_mult;
    int64_t q;

    if (real_mult <= 0.0) {
        p.mult = 0;
        p.shift = 0;
        return p;
    }
    while (mantissa >= 1.0) {
        mantissa *= 0.5;
        exp_val += 1;
    }
    while (mantissa < 0.5) {
        mantissa *= 2.0;
        exp_val -= 1;
    }
    q = (int64_t)(mantissa * 2147483648.0 + 0.5);
    if (q >= 2147483648LL) {
        q = 1073741824LL;
        exp_val += 1;
    }
    p.mult = (int32_t)q;
    p.shift = (int32_t)(-exp_val);
    return p;
}

/* =========================================================================
 * 内存中 .twnn 二进制模型构建器（纯静态内存，零 malloc，严格对齐 tw_format.h）
 * ========================================================================= */

#define BUILDER_MAX_TENSORS     32U
#define BUILDER_MAX_OPS         16U
#define BUILDER_MAX_PARAM_POOL  2048U
#define BUILDER_MAX_WEIGHT_POOL 65536U
#define BUILDER_MAX_MODEL_BYTES 81920U

typedef struct tw_test_builder {
    tw_tensor_desc_t tensors[BUILDER_MAX_TENSORS];
    uint32_t         num_tensors;
    tw_op_desc_t     ops[BUILDER_MAX_OPS];
    uint32_t         num_ops;
    uint8_t          param_pool[BUILDER_MAX_PARAM_POOL];
    uint32_t         param_size;
    uint8_t          weight_pool[BUILDER_MAX_WEIGHT_POOL];
    uint32_t         weight_size;
    uint32_t         arena_peak;
    uint32_t         naive_arena_sum;
} tw_test_builder_t;

static tw_test_builder_t g_builder;
TW_ALIGN16 static uint8_t g_model_buf[BUILDER_MAX_MODEL_BYTES];
static uint8_t g_arena_buf[65536];
static uint8_t g_scratch_buf[65536];

static void builder_init(tw_test_builder_t *b) {
    memset(b, 0, sizeof(*b));
}

static uint16_t builder_add_arena_tensor(
    tw_test_builder_t *b,
    uint8_t dtype,
    uint8_t ndim,
    int32_t d0, int32_t d1, int32_t d2, int32_t d3,
    uint32_t offset,
    float scale,
    int32_t zp)
{
    tw_tensor_desc_t *t;
    uint32_t elem_size = (uint32_t)tw_dtype_size(dtype);
    uint32_t byte_size;
    uint32_t end_pos;
    uint16_t idx = (uint16_t)b->num_tensors;

    t = &b->tensors[idx];
    memset(t, 0, sizeof(*t));
    t->dtype = dtype;
    t->mem_type = (uint8_t)TW_MEM_ARENA;
    t->ndim = ndim;
    t->dims[0] = d0;
    t->dims[1] = d1;
    t->dims[2] = d2;
    t->dims[3] = d3;
    byte_size = (uint32_t)(tw_tensor_numel(t) * (size_t)elem_size);
    t->data_offset = offset;
    t->byte_size = byte_size;
    t->scale = scale;
    t->zero_point = zp;

    end_pos = align_up_u32(offset + byte_size, TW_ARENA_ALIGN);
    if (end_pos > b->arena_peak) {
        b->arena_peak = end_pos;
    }
    b->naive_arena_sum += align_up_u32(byte_size, TW_ARENA_ALIGN);
    b->num_tensors++;
    return idx;
}

static uint16_t builder_add_const_tensor(
    tw_test_builder_t *b,
    uint8_t dtype,
    uint8_t ndim,
    int32_t d0, int32_t d1, int32_t d2, int32_t d3,
    const void *data,
    uint32_t byte_size,
    float scale,
    int32_t zp)
{
    tw_tensor_desc_t *t;
    uint32_t offset = align_up_u32(b->weight_size, TW_ARENA_ALIGN);
    uint16_t idx = (uint16_t)b->num_tensors;

    t = &b->tensors[idx];
    memset(t, 0, sizeof(*t));
    t->dtype = dtype;
    t->mem_type = (uint8_t)TW_MEM_CONST;
    t->ndim = ndim;
    t->dims[0] = d0;
    t->dims[1] = d1;
    t->dims[2] = d2;
    t->dims[3] = d3;
    t->data_offset = offset;
    t->byte_size = byte_size;
    t->scale = scale;
    t->zero_point = zp;

    if (byte_size > 0U && data != NULL) {
        memcpy(b->weight_pool + offset, data, byte_size);
    }
    b->weight_size = align_up_u32(offset + byte_size, TW_ARENA_ALIGN);
    b->num_tensors++;
    return idx;
}

static void builder_add_op(
    tw_test_builder_t *b,
    uint16_t op_type,
    uint8_t act_type,
    uint8_t num_inputs,
    const uint16_t inputs[4],
    uint16_t output,
    const void *param,
    uint32_t param_size)
{
    tw_op_desc_t *op = &b->ops[b->num_ops];
    uint32_t param_off = align_up_u32(b->param_size, 4U);
    uint8_t i;

    memset(op, 0, sizeof(*op));
    op->op_type = op_type;
    op->act_type = act_type;
    op->num_inputs = num_inputs;
    for (i = 0; i < num_inputs && i < 4U; ++i) {
        op->inputs[i] = inputs[i];
    }
    op->output = output;
    if (param != NULL && param_size > 0U) {
        op->param_offset = param_off;
        op->param_size = param_size;
        memcpy(b->param_pool + param_off, param, param_size);
        b->param_size = align_up_u32(param_off + param_size, 4U);
    } else {
        op->param_offset = 0U;
        op->param_size = 0U;
    }
    b->num_ops++;
}

static size_t builder_finalize(
    const tw_test_builder_t *b,
    uint16_t input_idx,
    uint16_t output_idx,
    uint8_t *out_buf,
    size_t out_cap)
{
    tw_model_header_t hdr;
    uint32_t tensor_table_off = TW_HEADER_SIZE;
    uint32_t tensor_table_bytes = b->num_tensors * (uint32_t)sizeof(tw_tensor_desc_t);
    uint32_t op_table_off = align_up_u32(tensor_table_off + tensor_table_bytes, TW_ARENA_ALIGN);
    uint32_t op_table_bytes = b->num_ops * (uint32_t)sizeof(tw_op_desc_t);
    uint32_t param_pool_off = align_up_u32(op_table_off + op_table_bytes, TW_ARENA_ALIGN);
    uint32_t weight_pool_off = align_up_u32(param_pool_off + b->param_size, TW_ARENA_ALIGN);
    uint32_t total_size = align_up_u32(weight_pool_off + b->weight_size, TW_ARENA_ALIGN);

    if ((size_t)total_size > out_cap) {
        return 0U;
    }

    memset(out_buf, 0, total_size);
    if (tensor_table_bytes > 0U) {
        memcpy(out_buf + tensor_table_off, b->tensors, tensor_table_bytes);
    }
    if (op_table_bytes > 0U) {
        memcpy(out_buf + op_table_off, b->ops, op_table_bytes);
    }
    if (b->param_size > 0U) {
        memcpy(out_buf + param_pool_off, b->param_pool, b->param_size);
    }
    if (b->weight_size > 0U) {
        memcpy(out_buf + weight_pool_off, b->weight_pool, b->weight_size);
    }

    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = TW_MAGIC;
    hdr.version = (uint16_t)TW_FORMAT_VERSION;
    hdr.flags = 0U;
    hdr.total_size = total_size;
    hdr.crc32 = tw_crc32(out_buf + TW_HEADER_SIZE, (size_t)(total_size - TW_HEADER_SIZE));
    hdr.num_tensors = b->num_tensors;
    hdr.num_ops = b->num_ops;
    hdr.arena_size = b->arena_peak;
    hdr.naive_arena_size = (b->naive_arena_sum >= b->arena_peak) ? b->naive_arena_sum : b->arena_peak;
    hdr.tensor_table_offset = tensor_table_off;
    hdr.op_table_offset = op_table_off;
    hdr.param_pool_offset = param_pool_off;
    hdr.weight_pool_offset = weight_pool_off;
    hdr.input_tensor_idx = input_idx;
    hdr.output_tensor_idx = output_idx;

    memcpy(out_buf, &hdr, sizeof(hdr));
    return (size_t)total_size;
}

/* =========================================================================
 * 通用辅助：在同一模型上验证 SCALAR / FAST / SIMD 三档输出逐 bit 一致并与参考一致
 * ========================================================================= */

static void verify_three_backends_model(
    const uint8_t *model_bytes,
    size_t model_size,
    const int8_t *input_data,
    size_t input_len,
    const int8_t *ref_output,
    size_t output_len,
    size_t scratch_cap,
    const char *tag)
{
    tw_model_t model;
    tw_ctx_t ctx;
    tw_status_t st;
    static int8_t out_scalar[16384];
    static int8_t out_fast[16384];
    static int8_t out_simd[16384];
    uint8_t *scratch_ptr = (scratch_cap > 0U) ? g_scratch_buf : NULL;

    EXPECT_TRUE(output_len <= sizeof(out_scalar), "测试输出缓冲区容量足够");
    st = tw_model_load_buffer(&model, model_bytes, model_size);
    EXPECT_EQ_I32(st, TW_OK, tag);
    if (st != TW_OK) {
        return;
    }

    st = tw_runtime_init(&ctx, &model, g_arena_buf, sizeof(g_arena_buf),
                         scratch_ptr, scratch_cap);
    EXPECT_EQ_I32(st, TW_OK, "tw_runtime_init 应成功");
    if (st != TW_OK) {
        tw_model_unload(&model);
        return;
    }

    /* 1. SCALAR 后端 */
    EXPECT_EQ_I32(tw_set_backend(&ctx, TW_BACKEND_SCALAR), TW_OK, "切换 SCALAR 后端");
    EXPECT_EQ_I32(tw_set_input_i8(&ctx, input_data, input_len), TW_OK, "写入输入(SCALAR)");
    EXPECT_EQ_I32(tw_run(&ctx), TW_OK, "运行 SCALAR 后端");
    EXPECT_EQ_I32(tw_get_output_i8(&ctx, out_scalar, output_len), TW_OK, "读取输出(SCALAR)");

    /* 2. FAST 后端 */
    EXPECT_EQ_I32(tw_set_backend(&ctx, TW_BACKEND_FAST), TW_OK, "切换 FAST 后端");
    EXPECT_EQ_I32(tw_set_input_i8(&ctx, input_data, input_len), TW_OK, "写入输入(FAST)");
    EXPECT_EQ_I32(tw_run(&ctx), TW_OK, "运行 FAST 后端");
    EXPECT_EQ_I32(tw_get_output_i8(&ctx, out_fast, output_len), TW_OK, "读取输出(FAST)");

    /* 3. SIMD 后端 */
    EXPECT_EQ_I32(tw_set_backend(&ctx, TW_BACKEND_SIMD), TW_OK, "切换 SIMD 后端");
    EXPECT_EQ_I32(tw_set_input_i8(&ctx, input_data, input_len), TW_OK, "写入输入(SIMD)");
    EXPECT_EQ_I32(tw_run(&ctx), TW_OK, "运行 SIMD 后端");
    EXPECT_EQ_I32(tw_get_output_i8(&ctx, out_simd, output_len), TW_OK, "读取输出(SIMD)");

    /* 逐 bit 一致性断言 */
    if (ref_output != NULL) {
        EXPECT_EQ_I8(out_scalar, ref_output, output_len, tag);
    }
    EXPECT_EQ_I8(out_fast, out_scalar, output_len, "FAST 与 SCALAR 必须逐 bit 完全一致");
    EXPECT_EQ_I8(out_simd, out_scalar, output_len, "SIMD 与 SCALAR 必须逐 bit 完全一致");

    tw_model_unload(&model);
}

/* =========================================================================
 * 独立纯标量参考实现（用于与被测算子库做独立黄金对拍）
 * ========================================================================= */

static void ref_conv2d(
    const int8_t *in, int32_t N, int32_t IH, int32_t IW, int32_t IC, int32_t in_zp,
    const int8_t *w, int32_t OC, int32_t KH, int32_t KW,
    const int32_t *bias, const tw_requant_param_t *rq,
    const tw_conv2d_param_t *p,
    int8_t *out, int32_t OH, int32_t OW, int32_t out_zp)
{
    int32_t n, oh, ow, oc, kh, kw, ic;
    for (n = 0; n < N; ++n) {
        for (oh = 0; oh < OH; ++oh) {
            for (ow = 0; ow < OW; ++ow) {
                for (oc = 0; oc < OC; ++oc) {
                    int32_t acc = bias[oc];
                    for (kh = 0; kh < KH; ++kh) {
                        int32_t ih = oh * (int32_t)p->stride_h - (int32_t)p->pad_h
                                   + kh * (int32_t)p->dilation_h;
                        if (ih < 0 || ih >= IH) {
                            continue;
                        }
                        for (kw = 0; kw < KW; ++kw) {
                            int32_t iw = ow * (int32_t)p->stride_w - (int32_t)p->pad_w
                                       + kw * (int32_t)p->dilation_w;
                            if (iw < 0 || iw >= IW) {
                                continue;
                            }
                            for (ic = 0; ic < IC; ++ic) {
                                int32_t x_val = (int32_t)in[(((n * IH + ih) * IW + iw) * IC + ic)] - in_zp;
                                int32_t w_val = (int32_t)w[(((oc * KH + kh) * KW + kw) * IC + ic)];
                                acc += x_val * w_val;
                            }
                        }
                    }
                    {
                        int32_t y = tw_requantize_q31(acc, rq[oc].mult, rq[oc].shift) + out_zp;
                        out[(((n * OH + oh) * OW + ow) * OC + oc)] = tw_clamp_i8(y, p->act_min, p->act_max);
                    }
                }
            }
        }
    }
}

static void ref_dwconv2d(
    const int8_t *in, int32_t N, int32_t IH, int32_t IW, int32_t C, int32_t in_zp,
    const int8_t *w, int32_t KH, int32_t KW,
    const int32_t *bias, const tw_requant_param_t *rq,
    const tw_conv2d_param_t *p,
    int8_t *out, int32_t OH, int32_t OW, int32_t out_zp)
{
    int32_t n, oh, ow, c, kh, kw;
    for (n = 0; n < N; ++n) {
        for (oh = 0; oh < OH; ++oh) {
            for (ow = 0; ow < OW; ++ow) {
                for (c = 0; c < C; ++c) {
                    int32_t acc = bias[c];
                    for (kh = 0; kh < KH; ++kh) {
                        int32_t ih = oh * (int32_t)p->stride_h - (int32_t)p->pad_h
                                   + kh * (int32_t)p->dilation_h;
                        if (ih < 0 || ih >= IH) {
                            continue;
                        }
                        for (kw = 0; kw < KW; ++kw) {
                            int32_t iw = ow * (int32_t)p->stride_w - (int32_t)p->pad_w
                                       + kw * (int32_t)p->dilation_w;
                            if (iw < 0 || iw >= IW) {
                                continue;
                            }
                            {
                                int32_t x_val = (int32_t)in[(((n * IH + ih) * IW + iw) * C + c)] - in_zp;
                                int32_t w_val = (int32_t)w[((kh * KW + kw) * C + c)];
                                acc += x_val * w_val;
                            }
                        }
                    }
                    {
                        int32_t y = tw_requantize_q31(acc, rq[c].mult, rq[c].shift) + out_zp;
                        out[(((n * OH + oh) * OW + ow) * C + c)] = tw_clamp_i8(y, p->act_min, p->act_max);
                    }
                }
            }
        }
    }
}

static void ref_fc(
    const int8_t *in, int32_t N, int32_t IC, int32_t in_zp,
    const int8_t *w, int32_t OC,
    const int32_t *bias, const tw_requant_param_t *rq,
    const tw_fc_param_t *p,
    int8_t *out, int32_t out_zp)
{
    int32_t n, oc, ic;
    for (n = 0; n < N; ++n) {
        for (oc = 0; oc < OC; ++oc) {
            int32_t acc = bias[oc];
            for (ic = 0; ic < IC; ++ic) {
                acc += ((int32_t)in[n * IC + ic] - in_zp) * (int32_t)w[oc * IC + ic];
            }
            {
                int32_t y = tw_requantize_q31(acc, rq[oc].mult, rq[oc].shift) + out_zp;
                out[n * OC + oc] = tw_clamp_i8(y, p->act_min, p->act_max);
            }
        }
    }
}

static void ref_maxpool2d(
    const int8_t *in, int32_t N, int32_t IH, int32_t IW, int32_t C,
    const tw_pool2d_param_t *p,
    int8_t *out, int32_t OH, int32_t OW)
{
    int32_t n, oh, ow, c, kh, kw;
    for (n = 0; n < N; ++n) {
        for (oh = 0; oh < OH; ++oh) {
            for (ow = 0; ow < OW; ++ow) {
                for (c = 0; c < C; ++c) {
                    int8_t best = -128;
                    int has_val = 0;
                    for (kh = 0; kh < (int32_t)p->kernel_h; ++kh) {
                        int32_t ih = oh * (int32_t)p->stride_h - (int32_t)p->pad_h + kh;
                        if (ih < 0 || ih >= IH) {
                            continue;
                        }
                        for (kw = 0; kw < (int32_t)p->kernel_w; ++kw) {
                            int32_t iw = ow * (int32_t)p->stride_w - (int32_t)p->pad_w + kw;
                            if (iw < 0 || iw >= IW) {
                                continue;
                            }
                            {
                                int8_t v = in[(((n * IH + ih) * IW + iw) * C + c)];
                                if (!has_val || v > best) {
                                    best = v;
                                    has_val = 1;
                                }
                            }
                        }
                    }
                    out[(((n * OH + oh) * OW + ow) * C + c)] = best;
                }
            }
        }
    }
}

static void ref_avgpool2d(
    const int8_t *in, int32_t N, int32_t IH, int32_t IW, int32_t C,
    const tw_pool2d_param_t *p,
    int8_t *out, int32_t OH, int32_t OW)
{
    int32_t n, oh, ow, c, kh, kw;
    for (n = 0; n < N; ++n) {
        for (oh = 0; oh < OH; ++oh) {
            for (ow = 0; ow < OW; ++ow) {
                for (c = 0; c < C; ++c) {
                    int32_t sum = 0;
                    int32_t cnt = 0;
                    for (kh = 0; kh < (int32_t)p->kernel_h; ++kh) {
                        int32_t ih = oh * (int32_t)p->stride_h - (int32_t)p->pad_h + kh;
                        if (ih < 0 || ih >= IH) {
                            continue;
                        }
                        for (kw = 0; kw < (int32_t)p->kernel_w; ++kw) {
                            int32_t iw = ow * (int32_t)p->stride_w - (int32_t)p->pad_w + kw;
                            if (iw < 0 || iw >= IW) {
                                continue;
                            }
                            sum += (int32_t)in[(((n * IH + ih) * IW + iw) * C + c)];
                            cnt++;
                        }
                    }
                    out[(((n * OH + oh) * OW + ow) * C + c)] =
                        tw_clamp_i8(tw_div_round_i32(sum, cnt), -128, 127);
                }
            }
        }
    }
}

static void ref_global_avgpool(
    const int8_t *in, int32_t N, int32_t IH, int32_t IW, int32_t C,
    int8_t *out)
{
    int32_t n, h, w, c;
    int32_t area = IH * IW;
    for (n = 0; n < N; ++n) {
        for (c = 0; c < C; ++c) {
            int32_t sum = 0;
            for (h = 0; h < IH; ++h) {
                for (w = 0; w < IW; ++w) {
                    sum += (int32_t)in[(((n * IH + h) * IW + w) * C + c)];
                }
            }
            out[n * C + c] = tw_clamp_i8(tw_div_round_i32(sum, area), -128, 127);
        }
    }
}

static void ref_add(
    const int8_t *a, int32_t zp_a,
    const int8_t *b, int32_t zp_b,
    const tw_add_param_t *p,
    int8_t *out, int32_t zp_out, size_t len)
{
    size_t i;
    for (i = 0; i < len; ++i) {
        int32_t raw_a = ((int32_t)a[i] - zp_a) * (1 << TW_ADD_LEFT_SHIFT);
        int32_t raw_b = ((int32_t)b[i] - zp_b) * (1 << TW_ADD_LEFT_SHIFT);
        int32_t scaled_a = tw_requantize_q31(raw_a, p->input_a_mult, p->input_a_shift);
        int32_t scaled_b = tw_requantize_q31(raw_b, p->input_b_mult, p->input_b_shift);
        int32_t raw_sum = scaled_a + scaled_b;
        int32_t y = tw_requantize_q31(raw_sum, p->out_mult, p->out_shift) + zp_out;
        out[i] = tw_clamp_i8(y, p->act_min, p->act_max);
    }
}

static void ref_softmax(
    const int8_t *in, int32_t rows, int32_t cols,
    const tw_softmax_param_t *p, int8_t *out)
{
    int32_t r, c;
    for (r = 0; r < rows; ++r) {
        const int8_t *x = in + (size_t)r * (size_t)cols;
        int8_t *y = out + (size_t)r * (size_t)cols;
        int8_t max_val = x[0];
        uint32_t sum_exp = 0U;

        for (c = 1; c < cols; ++c) {
            if (x[c] > max_val) {
                max_val = x[c];
            }
        }
        for (c = 0; c < cols; ++c) {
            int32_t diff = (int32_t)x[c] - (int32_t)max_val;
            if (diff >= p->diff_min) {
                int32_t q8 = tw_requantize_q31(-diff, p->input_mult, p->input_shift);
                uint32_t e = tw_exp_neg_q8_to_q16(q8 < 0 ? 0U : (uint32_t)q8);
                sum_exp += e;
            }
        }
        for (c = 0; c < cols; ++c) {
            int32_t diff = (int32_t)x[c] - (int32_t)max_val;
            uint32_t e = 0U;
            uint32_t prob_q8;
            if (diff >= p->diff_min) {
                int32_t q8 = tw_requantize_q31(-diff, p->input_mult, p->input_shift);
                e = tw_exp_neg_q8_to_q16(q8 < 0 ? 0U : (uint32_t)q8);
            }
            prob_q8 = (uint32_t)(((uint64_t)e * 256ULL + (uint64_t)(sum_exp >> 1)) / (uint64_t)sum_exp);
            y[c] = tw_clamp_i8((int32_t)prob_q8 - 128, -128, 127);
        }
    }
}

/* =========================================================================
 * 测试用例 1：CRC32 与精确整数数学原语边界
 * ========================================================================= */

static void test_math_and_crc32(void) {
    const char *check_str = "123456789";
    uint32_t crc = tw_crc32(check_str, 9U);
    EXPECT_EQ_U32(crc, 0xCBF43926U, "IEEE 802.3 CRC32 标准向量 '123456789'");
    EXPECT_EQ_U32(tw_crc32("", 0U), 0x00000000U, "空字节流 CRC32 应为 0");

    /* tw_requantize_q31 边界：零值、半舍入远离零、负值对称、大右移、放大饱和 */
    EXPECT_EQ_I32(tw_requantize_q31(0, 1073741824, 0), 0, "x=0 返回 0");
    EXPECT_EQ_I32(tw_requantize_q31(12345, 0, 0), 0, "mult=0 返回 0");
    EXPECT_EQ_I32(tw_requantize_q31(12345, -100, 0), 0, "mult<0 返回 0");

    /* 0.5 倍：mult = 2^30, shift = 0 -> total_shift = 31，x=3 -> 1.5 -> 2; x=-3 -> -1.5 -> -2 */
    EXPECT_EQ_I32(tw_requantize_q31(3, 1073741824, 0), 2, "正数半舍入远离零 (+1.5 -> +2)");
    EXPECT_EQ_I32(tw_requantize_q31(-3, 1073741824, 0), -2, "负数半舍入远离零 (-1.5 -> -2)");
    EXPECT_EQ_I32(tw_requantize_q31(1, 1073741824, 0), 1, "+0.5 -> +1");
    EXPECT_EQ_I32(tw_requantize_q31(-1, 1073741824, 0), -1, "-0.5 -> -1");

    /* 超大右移 total_shift >= 63 归零 */
    EXPECT_EQ_I32(tw_requantize_q31(INT32_MAX, 2147483647, 32), 0, "total_shift=63 归零");
    EXPECT_EQ_I32(tw_requantize_q31(INT32_MIN, 2147483647, 40), 0, "INT32_MIN 大右移归零且无 UB");

    /* 放大与饱和：shift = -32 -> total_shift = -1，左移放大触发饱和 */
    EXPECT_EQ_I32(tw_requantize_q31(1000000, 1073741824, -32), INT32_MAX, "正放大饱和至 INT32_MAX");
    EXPECT_EQ_I32(tw_requantize_q31(-1000000, 1073741824, -32), INT32_MIN, "负放大饱和至 INT32_MIN");
    EXPECT_EQ_I32(tw_requantize_q31(10, 1073741824, -3), 40, "负 shift 正常放大 (10 * 4 = 40)");

    /* tw_div_round_i32 对称舍入与极端保护 */
    EXPECT_EQ_I32(tw_div_round_i32(5, 2), 3, "5/2 远离零舍入为 3");
    EXPECT_EQ_I32(tw_div_round_i32(-5, 2), -3, "-5/2 远离零舍入为 -3");
    EXPECT_EQ_I32(tw_div_round_i32(4, 3), 1, "4/3 舍入为 1");
    EXPECT_EQ_I32(tw_div_round_i32(-5, 3), -2, "-5/3 舍入为 -2");
    EXPECT_EQ_I32(tw_div_round_i32(100, 0), 0, "除数为 0 防护返回 0");

    /* tw_exp_neg_q8_to_q16 边界、主区间严格单调与全区间 1-LSB 精度约束 */
    EXPECT_EQ_U32(tw_exp_neg_q8_to_q16(0U), 65535U, "exp(0) == 65535");
    EXPECT_EQ_U32(tw_exp_neg_q8_to_q16(256U), 24109U, "exp(-1) == 24109");
    EXPECT_EQ_U32(tw_exp_neg_q8_to_q16(12U * 256U), 0U, "exp(-12) 截断为 0");
    {
        uint32_t x;
        uint32_t prev = 65535U;
        int main_monotonic = 1;
        int bounded_tail = 1;
        for (x = 1U; x < 12U * 256U; ++x) {
            uint32_t cur = tw_exp_neg_q8_to_q16(x);
            if (x < 6U * 256U && cur > prev) {
                main_monotonic = 0;
            }
            if (cur > prev + 1U) {
                bounded_tail = 0;
            }
            prev = cur;
        }
        EXPECT_TRUE(main_monotonic, "exp(-x) 在主有效区间 [0, 6) 上严格单调非增");
        EXPECT_TRUE(bounded_tail, "exp(-x) 分解查表在尾部 [6, 12) 进位舍入波动 <= 1 LSB");
    }
}

/* =========================================================================
 * 测试用例 2：底层原语 tw_dot_i8 与 tw_gemm_i8_i32 三档逐 bit 一致性
 * ========================================================================= */

static void test_dot_and_gemm_three_backends(void) {
    static const int32_t k_lens[] = {0, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 257};
    static const int32_t k_zps[]  = {-128, -17, 0, 29, 127};
    static int8_t vec_a[300];
    static int8_t vec_b[300];
    size_t li, zi;

    rng_seed(0x11223344U);
    for (li = 0; li < sizeof(k_lens) / sizeof(k_lens[0]); ++li) {
        int32_t len = k_lens[li];
        fill_random_i8(vec_a, (size_t)len, -128, 127);
        fill_random_i8(vec_b, (size_t)len, -127, 127);
        for (zi = 0; zi < sizeof(k_zps) / sizeof(k_zps[0]); ++zi) {
            int32_t zp = k_zps[zi];
            int32_t ref = 0;
            int32_t i;
            for (i = 0; i < len; ++i) {
                ref += ((int32_t)vec_a[i] - zp) * (int32_t)vec_b[i];
            }
            EXPECT_EQ_I32(tw_dot_i8_scalar(vec_a, vec_b, len, zp), ref, "dot SCALAR 匹配参考");
            EXPECT_EQ_I32(tw_dot_i8_fast(vec_a, vec_b, len, zp), ref, "dot FAST 匹配参考");
            EXPECT_EQ_I32(tw_dot_i8_simd(vec_a, vec_b, len, zp), ref, "dot SIMD 匹配参考");
        }
    }

    /* 极值防饱和溢出测试：全 -128 与全 -128 相减并乘以 -127（测试 AVX2 int16 中间累加不溢出） */
    memset(vec_a, (unsigned char)(int8_t)127, 256U);
    memset(vec_b, (unsigned char)(int8_t)(-127), 256U);
    {
        int32_t expected = 256 * (127 - (-128)) * (-127);
        EXPECT_EQ_I32(tw_dot_i8_scalar(vec_a, vec_b, 256, -128), expected, "极值 dot SCALAR 无溢出");
        EXPECT_EQ_I32(tw_dot_i8_fast(vec_a, vec_b, 256, -128), expected, "极值 dot FAST 无溢出");
        EXPECT_EQ_I32(tw_dot_i8_simd(vec_a, vec_b, 256, -128), expected, "极值 dot SIMD 无溢出");
    }

    /* GEMM 多形状（含非 4 / 非 32 对齐、带步长填充 lda/ldb/ldc、有无 bias） */
    {
        static const int32_t shapes[][3] = {
            {1, 1, 1},
            {3, 5, 7},
            {4, 4, 32},
            {7, 11, 65},
            {17, 19, 129}
        };
        static int8_t A[32 * 160];
        static int8_t B[32 * 160];
        static int32_t bias[32];
        static tw_requant_param_t rq[32];
        static int8_t C_scalar[32 * 32];
        static int8_t C_fast[32 * 32];
        static int8_t C_simd[32 * 32];
        size_t si;

        for (si = 0; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
            int32_t M = shapes[si][0];
            int32_t N = shapes[si][1];
            int32_t K = shapes[si][2];
            int32_t lda = K + 3;
            int32_t ldb = K + 5;
            int32_t ldc = N + 2;
            int32_t a_zp = -11 + (int32_t)si * 7;
            int32_t out_zp = -5;
            int8_t act_min = (si % 2U == 0U) ? -128 : (int8_t)out_zp;
            int8_t act_max = (si % 2U == 0U) ? 127 : 100;
            int32_t n;

            fill_random_i8(A, (size_t)(M * lda), -128, 127);
            fill_random_i8(B, (size_t)(N * ldb), -127, 127);
            fill_random_i32(bias, (size_t)N, -4000, 4000);
            for (n = 0; n < N; ++n) {
                rq[n] = make_requant_param(0.002 + 0.0007 * (double)n);
            }

            memset(C_scalar, 0x5A, (size_t)(M * ldc));
            memset(C_fast, 0x5A, (size_t)(M * ldc));
            memset(C_simd, 0x5A, (size_t)(M * ldc));

            tw_gemm_i8_i32_scalar(M, N, K, A, lda, a_zp, B, ldb,
                                  (si == 1U) ? NULL : bias, rq, out_zp, act_min, act_max, C_scalar, ldc);
            tw_gemm_i8_i32_fast(M, N, K, A, lda, a_zp, B, ldb,
                                (si == 1U) ? NULL : bias, rq, out_zp, act_min, act_max, C_fast, ldc);
            tw_gemm_i8_i32_simd(M, N, K, A, lda, a_zp, B, ldb,
                                (si == 1U) ? NULL : bias, rq, out_zp, act_min, act_max, C_simd, ldc);

            EXPECT_EQ_I8(C_fast, C_scalar, (size_t)(M * ldc), "GEMM FAST == SCALAR（含 padding 守护字节）");
            EXPECT_EQ_I8(C_simd, C_scalar, (size_t)(M * ldc), "GEMM SIMD == SCALAR（含 padding 守护字节）");
        }
    }
}

/* =========================================================================
 * 测试用例 3：防御性安全校验测试（空指针、坏魔数、版本、截断、CRC32、Arena 不足）
 * ========================================================================= */

static void test_defensive_validation(void) {
    tw_model_t model;
    tw_ctx_t ctx;
    tw_mem_stats_t stats;
    uint16_t t_in, t_out;
    uint16_t inputs[4] = {0, 0, 0, 0};
    size_t msize;
    static uint8_t corrupted[BUILDER_MAX_MODEL_BYTES];

    /* 构造一个极简合法 Reshape 模型用于各种破坏性篡改测试 */
    builder_init(&g_builder);
    t_in  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, 2, 2, 4, 0U, 0.1f, 0);
    t_out = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 2, 1, 16, 1, 1, 32U, 0.1f, 0);
    inputs[0] = t_in;
    builder_add_op(&g_builder, TW_OP_RESHAPE, TW_ACT_NONE, 1, inputs, t_out, NULL, 0U);
    msize = builder_finalize(&g_builder, t_in, t_out, g_model_buf, sizeof(g_model_buf));
    EXPECT_TRUE(msize > TW_HEADER_SIZE, "构造测试用基础模型成功");

    /* 1. 空指针拦截 */
    EXPECT_EQ_I32(tw_model_load_buffer(NULL, g_model_buf, msize), TW_ERR_NULL_PTR, "model=NULL 拦截");
    EXPECT_EQ_I32(tw_model_load_buffer(&model, NULL, msize), TW_ERR_NULL_PTR, "buf=NULL 拦截");
    EXPECT_EQ_I32(tw_model_get_mem_stats(NULL, &stats), TW_ERR_NULL_PTR, "get_mem_stats model=NULL");
    EXPECT_EQ_I32(tw_runtime_init(NULL, &model, g_arena_buf, sizeof(g_arena_buf), NULL, 0U),
                  TW_ERR_NULL_PTR, "runtime_init ctx=NULL");
    EXPECT_EQ_I32(tw_runtime_init(&ctx, NULL, g_arena_buf, sizeof(g_arena_buf), NULL, 0U),
                  TW_ERR_NULL_PTR, "runtime_init model=NULL");
    EXPECT_EQ_I32(tw_run(NULL), TW_ERR_NULL_PTR, "tw_run(NULL) 拦截");
    EXPECT_EQ_I32(tw_set_backend(NULL, TW_BACKEND_SCALAR), TW_ERR_NULL_PTR, "tw_set_backend(NULL)");
    EXPECT_EQ_I32(tw_set_input_i8(NULL, (const int8_t *)g_arena_buf, 16U), TW_ERR_NULL_PTR, "set_input(NULL)");
    EXPECT_EQ_I32(tw_get_output_i8(NULL, (int8_t *)g_arena_buf, 16U), TW_ERR_NULL_PTR, "get_output(NULL)");

    /* 2. 坏 Magic */
    memcpy(corrupted, g_model_buf, msize);
    corrupted[0] ^= 0xFFU;
    EXPECT_EQ_I32(tw_model_load_buffer(&model, corrupted, msize), TW_ERR_INVALID_MAGIC, "坏 Magic 拦截");

    /* 3. 不支持的版本号 */
    memcpy(corrupted, g_model_buf, msize);
    corrupted[4] = 99U;
    EXPECT_EQ_I32(tw_model_load_buffer(&model, corrupted, msize), TW_ERR_UNSUPPORTED_VER, "非法版本号拦截");

    /* 4. 缓冲区截断（小于 64B 与小于 total_size） */
    EXPECT_EQ_I32(tw_model_load_buffer(&model, g_model_buf, 32U), TW_ERR_TRUNCATED, "小于 64 字节截断拦截");
    EXPECT_EQ_I32(tw_model_load_buffer(&model, g_model_buf, msize - 1U), TW_ERR_TRUNCATED, "末尾少 1 字节截断拦截");

    /* 5. 篡改 payload 中任意 1 比特触发 CRC32 校验失败 */
    memcpy(corrupted, g_model_buf, msize);
    corrupted[TW_HEADER_SIZE + 5U] ^= 0x01U;
    EXPECT_EQ_I32(tw_model_load_buffer(&model, corrupted, msize), TW_ERR_CRC_MISMATCH, "载荷篡改触发 CRC32 失败");

    /* 6. 合法加载后：Arena 容量不足与空 Arena 拦截、非法后端拦截 */
    EXPECT_EQ_I32(tw_model_load_buffer(&model, g_model_buf, msize), TW_OK, "合法模型应正常加载");
    EXPECT_EQ_I32(tw_runtime_init(&ctx, &model, NULL, 1024U, NULL, 0U),
                  TW_ERR_NULL_PTR, "arena_buf=NULL 拦截");
    EXPECT_EQ_I32(tw_runtime_init(&ctx, &model, g_arena_buf, (size_t)model.header->arena_size - 1U, NULL, 0U),
                  TW_ERR_ARENA_TOO_SMALL, "Arena 差 1 字节不足拦截");
    EXPECT_EQ_I32(tw_runtime_init(&ctx, &model, g_arena_buf, (size_t)model.header->arena_size, NULL, 0U),
                  TW_OK, "Arena 恰好等于最小值应初始化成功");
    EXPECT_EQ_I32(tw_set_backend(&ctx, (tw_backend_t)99), TW_ERR_INVALID_ARG, "非法后端枚举拦截");
    EXPECT_EQ_I32(tw_set_input_i8(&ctx, (const int8_t *)g_scratch_buf, 15U),
                  TW_ERR_INVALID_ARG, "输入长度不匹配拦截");
    EXPECT_EQ_I32(tw_get_output_i8(&ctx, (int8_t *)g_scratch_buf, 17U),
                  TW_ERR_INVALID_ARG, "输出长度不匹配拦截");

    tw_model_unload(&model);

    /* 7. 首地址未对齐拦截回归测试（offset = 0 通过，offset = 1/2/3 安全拦截且零 UB） */
    {
        TW_ALIGN16 static uint8_t misalign_buf[BUILDER_MAX_MODEL_BYTES + 16U];
        size_t off;
        for (off = 0U; off < 4U; ++off) {
            memcpy(misalign_buf + off, g_model_buf, msize);
            if (off == 0U) {
                EXPECT_EQ_I32(tw_model_load_buffer(&model, misalign_buf + off, msize),
                            TW_OK, "16B 对齐首地址 (offset=0) 应正常加载");
                tw_model_unload(&model);
            } else {
                EXPECT_EQ_I32(tw_model_load_buffer(&model, misalign_buf + off, msize),
                            TW_ERR_INVALID_ARG, "非 4B 对齐首地址 (offset=1/2/3) 应安全拦截");
            }
        }
    }
}

/* =========================================================================
 * 测试用例 4：CONV2D（含 2D/stride/pad/dilation/1D 时序/大通道/零 Scratch 回退）
 * ========================================================================= */

static void run_conv2d_case(
    int32_t IH, int32_t IW, int32_t IC, int32_t OC,
    int32_t KH, int32_t KW,
    uint16_t sh, uint16_t sw, uint16_t ph, uint16_t pw, uint16_t dh, uint16_t dw,
    uint8_t act_type, int32_t in_zp, int32_t out_zp,
    size_t scratch_cap, const char *tag)
{
    static int8_t in_data[8192];
    static int8_t w_data[32768];
    static int32_t b_data[64];
    static tw_requant_param_t rq_data[64];
    static int8_t ref_out[8192];
    int32_t eff_kh = (KH - 1) * (int32_t)dh + 1;
    int32_t eff_kw = (KW - 1) * (int32_t)dw + 1;
    int32_t OH = (IH + 2 * (int32_t)ph - eff_kh) / (int32_t)sh + 1;
    int32_t OW = (IW + 2 * (int32_t)pw - eff_kw) / (int32_t)sw + 1;
    size_t in_len = (size_t)(IH * IW * IC);
    size_t w_len = (size_t)(OC * KH * KW * IC);
    size_t out_len = (size_t)(OH * OW * OC);
    tw_conv2d_param_t param;
    uint16_t t_in, t_w, t_b, t_rq, t_out;
    uint16_t inputs[4];
    size_t msize;
    int32_t oc;

    fill_random_i8(in_data, in_len, -128, 127);
    fill_random_i8(w_data, w_len, -127, 127);
    fill_random_i32(b_data, (size_t)OC, -2000, 2000);
    for (oc = 0; oc < OC; ++oc) {
        rq_data[oc] = make_requant_param(0.0015 + 0.0004 * (double)(oc % 7));
    }

    memset(&param, 0, sizeof(param));
    param.stride_h = sh;
    param.stride_w = sw;
    param.pad_h = ph;
    param.pad_w = pw;
    param.dilation_h = dh;
    param.dilation_w = dw;
    param.act_min = (act_type == TW_ACT_NONE) ? -128 : (int8_t)out_zp;
    param.act_max = (act_type == TW_ACT_RELU6) ? 90 : 127;

    ref_conv2d(in_data, 1, IH, IW, IC, in_zp, w_data, OC, KH, KW,
               b_data, rq_data, &param, ref_out, OH, OW, out_zp);

    builder_init(&g_builder);
    t_in  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, IH, IW, IC, 0U, 0.05f, in_zp);
    t_out = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, OH, OW, OC,
                                     align_up_u32((uint32_t)in_len, TW_ARENA_ALIGN), 0.08f, out_zp);
    t_w   = builder_add_const_tensor(&g_builder, TW_DTYPE_INT8, 4, OC, KH, KW, IC,
                                     w_data, (uint32_t)w_len, 0.02f, 0);
    t_b   = builder_add_const_tensor(&g_builder, TW_DTYPE_INT32, 1, OC, 1, 1, 1,
                                     b_data, (uint32_t)(OC * 4), 0.001f, 0);
    t_rq  = builder_add_const_tensor(&g_builder, TW_DTYPE_INT32, 2, OC, 2, 1, 1,
                                     rq_data, (uint32_t)(OC * 8), 1.0f, 0);

    inputs[0] = t_in;
    inputs[1] = t_w;
    inputs[2] = t_b;
    inputs[3] = t_rq;
    builder_add_op(&g_builder, TW_OP_CONV2D, act_type, 4, inputs, t_out, &param, (uint32_t)sizeof(param));
    msize = builder_finalize(&g_builder, t_in, t_out, g_model_buf, sizeof(g_model_buf));
    EXPECT_TRUE(msize > 0U, "Conv2D 测试模型构建成功");

    verify_three_backends_model(g_model_buf, msize, in_data, in_len, ref_out, out_len, scratch_cap, tag);
}

static void test_op_conv2d(void) {
    rng_seed(0xC0202026U);
    /* 标准 2D 卷积 + stride=2 + pad=1 + ReLU */
    run_conv2d_case(8, 8, 5, 9, 3, 3, 2, 2, 1, 1, 1, 1, TW_ACT_RELU, -15, -20, 65536U,
                    "Conv2D 2D 常规步长与填充+ReLU");
    /* 空洞卷积 dilation=2 + ReLU6 */
    run_conv2d_case(7, 9, 4, 6, 3, 3, 1, 1, 2, 2, 2, 2, TW_ACT_RELU6, 12, -30, 65536U,
                    "Conv2D 空洞卷积 dilation=2+ReLU6");
    /* 1D 时序卷积模式 H=1, W=33, KW=5 */
    run_conv2d_case(1, 33, 4, 11, 1, 5, 1, 2, 0, 2, 1, 1, TW_ACT_NONE, -5, 10, 65536U,
                    "Conv2D 1D 时序模式 H=1");
    /* 大通道非对齐（触发 SIMD 32B 主循环与尾部）+ 正常 Scratch / 极小 Scratch / 零 Scratch 回退 */
    run_conv2d_case(5, 5, 35, 13, 3, 3, 1, 1, 1, 1, 1, 1, TW_ACT_RELU, -18, -12, 65536U,
                    "Conv2D 大通道(IC=35,K=315) 充足 Scratch");
    run_conv2d_case(5, 5, 35, 13, 3, 3, 1, 1, 1, 1, 1, 1, TW_ACT_RELU, -18, -12, 512U,
                    "Conv2D 大通道 极小 Scratch(512B) 分块/回退");
    run_conv2d_case(5, 5, 35, 13, 3, 3, 1, 1, 1, 1, 1, 1, TW_ACT_RELU, -18, -12, 0U,
                    "Conv2D 大通道 零 Scratch(NULL) 安全回退");
}

/* =========================================================================
 * 测试用例 5：DWCONV2D（2D 深度卷积 + 空洞 + 1D 时序深度卷积）
 * ========================================================================= */

static void run_dwconv2d_case(
    int32_t IH, int32_t IW, int32_t C,
    int32_t KH, int32_t KW,
    uint16_t sh, uint16_t sw, uint16_t ph, uint16_t pw, uint16_t dh, uint16_t dw,
    uint8_t act_type, int32_t in_zp, int32_t out_zp, const char *tag)
{
    static int8_t in_data[4096];
    static int8_t w_data[2048];
    static int32_t b_data[64];
    static tw_requant_param_t rq_data[64];
    static int8_t ref_out[4096];
    int32_t eff_kh = (KH - 1) * (int32_t)dh + 1;
    int32_t eff_kw = (KW - 1) * (int32_t)dw + 1;
    int32_t OH = (IH + 2 * (int32_t)ph - eff_kh) / (int32_t)sh + 1;
    int32_t OW = (IW + 2 * (int32_t)pw - eff_kw) / (int32_t)sw + 1;
    size_t in_len = (size_t)(IH * IW * C);
    size_t w_len = (size_t)(KH * KW * C);
    size_t out_len = (size_t)(OH * OW * C);
    tw_conv2d_param_t param;
    uint16_t t_in, t_w, t_b, t_rq, t_out;
    uint16_t inputs[4];
    size_t msize;
    int32_t c;

    fill_random_i8(in_data, in_len, -128, 127);
    fill_random_i8(w_data, w_len, -127, 127);
    fill_random_i32(b_data, (size_t)C, -1500, 1500);
    for (c = 0; c < C; ++c) {
        rq_data[c] = make_requant_param(0.004 + 0.0005 * (double)(c % 5));
    }

    memset(&param, 0, sizeof(param));
    param.stride_h = sh;
    param.stride_w = sw;
    param.pad_h = ph;
    param.pad_w = pw;
    param.dilation_h = dh;
    param.dilation_w = dw;
    param.act_min = (act_type == TW_ACT_NONE) ? -128 : (int8_t)out_zp;
    param.act_max = (act_type == TW_ACT_RELU6) ? 105 : 127;

    ref_dwconv2d(in_data, 1, IH, IW, C, in_zp, w_data, KH, KW,
                 b_data, rq_data, &param, ref_out, OH, OW, out_zp);

    builder_init(&g_builder);
    t_in  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, IH, IW, C, 0U, 0.04f, in_zp);
    t_out = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, OH, OW, C,
                                     align_up_u32((uint32_t)in_len, TW_ARENA_ALIGN), 0.06f, out_zp);
    t_w   = builder_add_const_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, KH, KW, C,
                                     w_data, (uint32_t)w_len, 0.02f, 0);
    t_b   = builder_add_const_tensor(&g_builder, TW_DTYPE_INT32, 1, C, 1, 1, 1,
                                     b_data, (uint32_t)(C * 4), 0.001f, 0);
    t_rq  = builder_add_const_tensor(&g_builder, TW_DTYPE_INT32, 2, C, 2, 1, 1,
                                     rq_data, (uint32_t)(C * 8), 1.0f, 0);

    inputs[0] = t_in;
    inputs[1] = t_w;
    inputs[2] = t_b;
    inputs[3] = t_rq;
    builder_add_op(&g_builder, TW_OP_DWCONV2D, act_type, 4, inputs, t_out, &param, (uint32_t)sizeof(param));
    msize = builder_finalize(&g_builder, t_in, t_out, g_model_buf, sizeof(g_model_buf));
    EXPECT_TRUE(msize > 0U, "DWConv2D 测试模型构建成功");

    verify_three_backends_model(g_model_buf, msize, in_data, in_len, ref_out, out_len, 65536U, tag);
}

static void test_op_dwconv2d(void) {
    rng_seed(0xD00D2026U);
    run_dwconv2d_case(8, 7, 19, 3, 3, 2, 1, 1, 1, 1, 2, TW_ACT_RELU, -10, -25,
                      "DWConv2D 2D 非对称步长/空洞+ReLU");
    run_dwconv2d_case(1, 37, 17, 1, 5, 1, 2, 0, 2, 1, 1, TW_ACT_RELU6, 8, -16,
                      "DWConv2D 1D 时序模式 H=1+ReLU6");
}

/* =========================================================================
 * 测试用例 6：FC（2D 向量、4D 自动展平、Batch>1、非对齐维度）
 * ========================================================================= */

static void test_op_fc(void) {
    static int8_t in_data[1024];
    static int8_t w_data[8192];
    static int32_t b_data[64];
    static tw_requant_param_t rq_data[64];
    static int8_t ref_out[512];
    tw_fc_param_t param;
    uint16_t t_in, t_w, t_b, t_rq, t_out;
    uint16_t inputs[4];
    size_t msize;
    int32_t oc;

    rng_seed(0xFC002026U);

    /* 子用例 1：2D 输入 [N=3, IC=73] -> [N=3, OC=17]，融合 ReLU6 */
    {
        int32_t N = 3, IC = 73, OC = 17;
        int32_t in_zp = -19, out_zp = -7;
        fill_random_i8(in_data, (size_t)(N * IC), -128, 127);
        fill_random_i8(w_data, (size_t)(OC * IC), -127, 127);
        fill_random_i32(b_data, (size_t)OC, -3000, 3000);
        for (oc = 0; oc < OC; ++oc) {
            rq_data[oc] = make_requant_param(0.002 + 0.0003 * (double)oc);
        }
        memset(&param, 0, sizeof(param));
        param.act_min = (int8_t)out_zp;
        param.act_max = 110;

        ref_fc(in_data, N, IC, in_zp, w_data, OC, b_data, rq_data, &param, ref_out, out_zp);

        builder_init(&g_builder);
        t_in  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 2, N, IC, 1, 1, 0U, 0.05f, in_zp);
        t_out = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 2, N, OC, 1, 1, 512U, 0.05f, out_zp);
        t_w   = builder_add_const_tensor(&g_builder, TW_DTYPE_INT8, 2, OC, IC, 1, 1,
                                         w_data, (uint32_t)(OC * IC), 0.02f, 0);
        t_b   = builder_add_const_tensor(&g_builder, TW_DTYPE_INT32, 1, OC, 1, 1, 1,
                                         b_data, (uint32_t)(OC * 4), 0.001f, 0);
        t_rq  = builder_add_const_tensor(&g_builder, TW_DTYPE_INT32, 2, OC, 2, 1, 1,
                                         rq_data, (uint32_t)(OC * 8), 1.0f, 0);
        inputs[0] = t_in; inputs[1] = t_w; inputs[2] = t_b; inputs[3] = t_rq;
        builder_add_op(&g_builder, TW_OP_FC, TW_ACT_RELU6, 4, inputs, t_out, &param, (uint32_t)sizeof(param));
        msize = builder_finalize(&g_builder, t_in, t_out, g_model_buf, sizeof(g_model_buf));
        verify_three_backends_model(g_model_buf, msize, in_data, (size_t)(N * IC),
                                    ref_out, (size_t)(N * OC), 65536U, "FC 2D Batch=3 非对齐 IC=73");
    }

    /* 子用例 2：4D 激活直接送入 FC 自动展平 [1, 2, 3, 11] (IC=66) -> [1, 10] */
    {
        int32_t N = 1, H = 2, W = 3, C = 11, IC = 66, OC = 10;
        int32_t in_zp = 14, out_zp = 3;
        fill_random_i8(in_data, (size_t)(N * IC), -128, 127);
        fill_random_i8(w_data, (size_t)(OC * IC), -127, 127);
        fill_random_i32(b_data, (size_t)OC, -2000, 2000);
        for (oc = 0; oc < OC; ++oc) {
            rq_data[oc] = make_requant_param(0.0035 + 0.0002 * (double)oc);
        }
        memset(&param, 0, sizeof(param));
        param.act_min = -128;
        param.act_max = 127;

        ref_fc(in_data, N, IC, in_zp, w_data, OC, b_data, rq_data, &param, ref_out, out_zp);

        builder_init(&g_builder);
        t_in  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, N, H, W, C, 0U, 0.04f, in_zp);
        t_out = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 2, N, OC, 1, 1, 256U, 0.07f, out_zp);
        t_w   = builder_add_const_tensor(&g_builder, TW_DTYPE_INT8, 2, OC, IC, 1, 1,
                                         w_data, (uint32_t)(OC * IC), 0.02f, 0);
        t_b   = builder_add_const_tensor(&g_builder, TW_DTYPE_INT32, 1, OC, 1, 1, 1,
                                         b_data, (uint32_t)(OC * 4), 0.001f, 0);
        t_rq  = builder_add_const_tensor(&g_builder, TW_DTYPE_INT32, 2, OC, 2, 1, 1,
                                         rq_data, (uint32_t)(OC * 8), 1.0f, 0);
        inputs[0] = t_in; inputs[1] = t_w; inputs[2] = t_b; inputs[3] = t_rq;
        builder_add_op(&g_builder, TW_OP_FC, TW_ACT_NONE, 4, inputs, t_out, &param, (uint32_t)sizeof(param));
        msize = builder_finalize(&g_builder, t_in, t_out, g_model_buf, sizeof(g_model_buf));
        verify_three_backends_model(g_model_buf, msize, in_data, (size_t)(N * IC),
                                    ref_out, (size_t)(N * OC), 65536U, "FC 4D 自动展平 [1,2,3,11]->[1,10]");
    }
}

/* =========================================================================
 * 测试用例 7：MaxPool2D / AvgPool2D / GlobalAvgPool（含全负值 Padding 边界）
 * ========================================================================= */

static void test_op_pools(void) {
    static int8_t in_data[4096];
    static int8_t ref_out[2048];
    tw_pool2d_param_t p;
    uint16_t t_in, t_out;
    uint16_t inputs[4] = {0, 0, 0, 0};
    size_t msize;

    rng_seed(0x90012026U);

    /* 1. MaxPool2D：故意全填负数 [-120, -5] + pad=1，确保 padding 区域不会误引入 0 */
    {
        int32_t IH = 5, IW = 6, C = 9;
        int32_t OH, OW;
        memset(&p, 0, sizeof(p));
        p.kernel_h = 3; p.kernel_w = 3;
        p.stride_h = 2; p.stride_w = 2;
        p.pad_h = 1;    p.pad_w = 1;
        OH = (IH + 2 * (int32_t)p.pad_h - (int32_t)p.kernel_h) / (int32_t)p.stride_h + 1;
        OW = (IW + 2 * (int32_t)p.pad_w - (int32_t)p.kernel_w) / (int32_t)p.stride_w + 1;

        fill_random_i8(in_data, (size_t)(IH * IW * C), -120, -5);
        ref_maxpool2d(in_data, 1, IH, IW, C, &p, ref_out, OH, OW);

        builder_init(&g_builder);
        t_in  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, IH, IW, C, 0U, 0.1f, 0);
        t_out = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, OH, OW, C, 1024U, 0.1f, 0);
        inputs[0] = t_in;
        builder_add_op(&g_builder, TW_OP_MAXPOOL2D, TW_ACT_NONE, 1, inputs, t_out, &p, (uint32_t)sizeof(p));
        msize = builder_finalize(&g_builder, t_in, t_out, g_model_buf, sizeof(g_model_buf));
        verify_three_backends_model(g_model_buf, msize, in_data, (size_t)(IH * IW * C),
                                    ref_out, (size_t)(OH * OW * C), 65536U,
                                    "MaxPool2D 全负数+Padding 边界防污染");
    }

    /* 2. AvgPool2D：含 Padding（有效像素计数 count 动态变化）+ 正负混合舍入 */
    {
        int32_t IH = 5, IW = 7, C = 11;
        int32_t OH, OW;
        memset(&p, 0, sizeof(p));
        p.kernel_h = 3; p.kernel_w = 3;
        p.stride_h = 2; p.stride_w = 2;
        p.pad_h = 1;    p.pad_w = 1;
        OH = (IH + 2 * (int32_t)p.pad_h - (int32_t)p.kernel_h) / (int32_t)p.stride_h + 1;
        OW = (IW + 2 * (int32_t)p.pad_w - (int32_t)p.kernel_w) / (int32_t)p.stride_w + 1;

        fill_random_i8(in_data, (size_t)(IH * IW * C), -128, 127);
        ref_avgpool2d(in_data, 1, IH, IW, C, &p, ref_out, OH, OW);

        builder_init(&g_builder);
        t_in  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, IH, IW, C, 0U, 0.1f, -3);
        t_out = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, OH, OW, C, 1024U, 0.1f, -3);
        inputs[0] = t_in;
        builder_add_op(&g_builder, TW_OP_AVGPOOL2D, TW_ACT_NONE, 1, inputs, t_out, &p, (uint32_t)sizeof(p));
        msize = builder_finalize(&g_builder, t_in, t_out, g_model_buf, sizeof(g_model_buf));
        verify_three_backends_model(g_model_buf, msize, in_data, (size_t)(IH * IW * C),
                                    ref_out, (size_t)(OH * OW * C), 65536U,
                                    "AvgPool2D 边界有效计数与对称舍入");
    }

    /* 3. GlobalAvgPool：包含极端全 -128 通道与随机通道，param_size=0 */
    {
        int32_t IH = 5, IW = 7, C = 13;
        int32_t h, w;
        fill_random_i8(in_data, (size_t)(IH * IW * C), -128, 127);
        for (h = 0; h < IH; ++h) {
            for (w = 0; w < IW; ++w) {
                in_data[(h * IW + w) * C + 0] = -128;
                in_data[(h * IW + w) * C + 1] = 127;
            }
        }
        ref_global_avgpool(in_data, 1, IH, IW, C, ref_out);

        builder_init(&g_builder);
        t_in  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, IH, IW, C, 0U, 0.05f, 0);
        t_out = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, 1, 1, C, 1024U, 0.05f, 0);
        inputs[0] = t_in;
        builder_add_op(&g_builder, TW_OP_GLOBAL_AVGPOOL, TW_ACT_NONE, 1, inputs, t_out, NULL, 0U);
        msize = builder_finalize(&g_builder, t_in, t_out, g_model_buf, sizeof(g_model_buf));
        verify_three_backends_model(g_model_buf, msize, in_data, (size_t)(IH * IW * C),
                                    ref_out, (size_t)C, 65536U,
                                    "GlobalAvgPool 多通道含极值 (-128/+127)");
    }
}

/* =========================================================================
 * 测试用例 8：ADD（残差连接双分支不同量化尺度相加 + 融合 ReLU）
 * ========================================================================= */

static void test_op_add(void) {
    /* 通过 "输入 -> MaxPool(1x1 复制为分支 B) + 原输入(分支 A) -> Add" 或先做 1x1 卷积再残差相加，
     * 这里构造一个双分支残差图：in -> DWConv2D(生成不同 scale/zp 分支 b) -> Add(in, b) -> out */
    static int8_t in_data[512];
    static int8_t w_data[128];
    static int32_t b_data[16];
    static tw_requant_param_t rq_data[16];
    static int8_t mid_ref[512];
    static int8_t out_ref[512];
    int32_t IH = 4, IW = 5, C = 8;
    size_t numel = (size_t)(IH * IW * C);
    double scale_a = 0.04, scale_b = 0.075, scale_out = 0.06;
    int32_t zp_a = -14, zp_b = 19, zp_out = -22;
    double twice_max = 2.0 * (scale_a > scale_b ? scale_a : scale_b);
    tw_conv2d_param_t dw_p;
    tw_add_param_t add_p;
    tw_requant_param_t ra, rb, ro;
    uint16_t t_in, t_w, t_b, t_rq, t_mid, t_out;
    uint16_t inputs[4];
    size_t msize;
    int32_t c;

    rng_seed(0xADD02026U);
    fill_random_i8(in_data, numel, -128, 127);
    fill_random_i8(w_data, (size_t)(3 * 3 * C), -127, 127);
    fill_random_i32(b_data, (size_t)C, -500, 500);
    for (c = 0; c < C; ++c) {
        rq_data[c] = make_requant_param(0.005 + 0.0003 * (double)c);
    }

    memset(&dw_p, 0, sizeof(dw_p));
    dw_p.stride_h = 1; dw_p.stride_w = 1;
    dw_p.pad_h = 1;    dw_p.pad_w = 1;
    dw_p.dilation_h = 1; dw_p.dilation_w = 1;
    dw_p.act_min = -128; dw_p.act_max = 127;

    ra = make_requant_param(scale_a / twice_max);
    rb = make_requant_param(scale_b / twice_max);
    ro = make_requant_param(twice_max / ((double)(1 << TW_ADD_LEFT_SHIFT) * scale_out));

    memset(&add_p, 0, sizeof(add_p));
    add_p.input_a_mult  = ra.mult;
    add_p.input_a_shift = ra.shift;
    add_p.input_b_mult  = rb.mult;
    add_p.input_b_shift = rb.shift;
    add_p.out_mult      = ro.mult;
    add_p.out_shift     = ro.shift;
    add_p.act_min       = (int8_t)zp_out; /* 融合 ReLU */
    add_p.act_max       = 127;

    ref_dwconv2d(in_data, 1, IH, IW, C, zp_a, w_data, 3, 3,
                 b_data, rq_data, &dw_p, mid_ref, IH, IW, zp_b);
    ref_add(in_data, zp_a, mid_ref, zp_b, &add_p, out_ref, zp_out, numel);

    builder_init(&g_builder);
    t_in  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, IH, IW, C, 0U, (float)scale_a, zp_a);
    t_mid = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, IH, IW, C, 256U, (float)scale_b, zp_b);
    t_out = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, IH, IW, C, 512U, (float)scale_out, zp_out);
    t_w   = builder_add_const_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, 3, 3, C, w_data, (uint32_t)(9 * C), 0.02f, 0);
    t_b   = builder_add_const_tensor(&g_builder, TW_DTYPE_INT32, 1, C, 1, 1, 1, b_data, (uint32_t)(4 * C), 0.001f, 0);
    t_rq  = builder_add_const_tensor(&g_builder, TW_DTYPE_INT32, 2, C, 2, 1, 1, rq_data, (uint32_t)(8 * C), 1.0f, 0);

    inputs[0] = t_in; inputs[1] = t_w; inputs[2] = t_b; inputs[3] = t_rq;
    builder_add_op(&g_builder, TW_OP_DWCONV2D, TW_ACT_NONE, 4, inputs, t_mid, &dw_p, (uint32_t)sizeof(dw_p));

    inputs[0] = t_in; inputs[1] = t_mid; inputs[2] = 0; inputs[3] = 0;
    builder_add_op(&g_builder, TW_OP_ADD, TW_ACT_RELU, 2, inputs, t_out, &add_p, (uint32_t)sizeof(add_p));

    msize = builder_finalize(&g_builder, t_in, t_out, g_model_buf, sizeof(g_model_buf));
    verify_three_backends_model(g_model_buf, msize, in_data, numel, out_ref, numel, 65536U,
                                "ADD 残差跳连（异尺度双分支 + 融合 ReLU）");
}

/* =========================================================================
 * 测试用例 9：SOFTMAX（极值差、全相等均匀分布、多行、大类数 C=300 覆盖两次遍历）
 * ========================================================================= */

static void test_op_softmax(void) {
    static int8_t in_data[1024];
    static int8_t ref_out[1024];
    tw_softmax_param_t p;
    tw_requant_param_t rq;
    uint16_t t_in, t_out;
    uint16_t inputs[4] = {0, 0, 0, 0};
    size_t msize;
    double scale_in = 0.125;

    rq = make_requant_param(scale_in * 256.0);
    memset(&p, 0, sizeof(p));
    p.input_mult = rq.mult;
    p.input_shift = rq.shift;
    p.diff_min = -96; /* -ceil(12.0 / 0.125) */

    /* 子用例 1：4 行 × 10 类（含全相等、极大差距 [-128, 127]、递增单调序列） */
    {
        int32_t rows = 4, cols = 10, c;
        /* 第 0 行：全相等 */
        for (c = 0; c < cols; ++c) { in_data[0 * cols + c] = 17; }
        /* 第 1 行：极端尖峰 */
        for (c = 0; c < cols; ++c) { in_data[1 * cols + c] = -128; }
        in_data[1 * cols + 7] = 127;
        /* 第 2 行：严格递增 */
        for (c = 0; c < cols; ++c) { in_data[2 * cols + c] = (int8_t)(-50 + c * 11); }
        /* 第 3 行：随机 */
        rng_seed(0x50F72026U);
        fill_random_i8(in_data + 3 * cols, (size_t)cols, -60, 60);

        ref_softmax(in_data, rows, cols, &p, ref_out);

        /* 额外断言：第 2 行单调非减，第 1 行峰值应为 127，每行概率和接近 256 */
        for (c = 1; c < cols; ++c) {
            EXPECT_TRUE(ref_out[2 * cols + c] >= ref_out[2 * cols + c - 1], "Softmax 保持严格单调性");
        }
        EXPECT_EQ_I32(ref_out[1 * cols + 7], 127, "Softmax 极端尖峰输出饱和 127 (约 1.0)");
        {
            int32_t sum_prob = 0;
            for (c = 0; c < cols; ++c) {
                sum_prob += (int32_t)ref_out[3 * cols + c] + 128;
            }
            EXPECT_TRUE(sum_prob >= 250 && sum_prob <= 262, "Softmax 量化概率总和近似 256");
        }

        builder_init(&g_builder);
        t_in  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 2, rows, cols, 1, 1, 0U, (float)scale_in, 0);
        t_out = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 2, rows, cols, 1, 1, 128U, 1.0f / 256.0f, -128);
        inputs[0] = t_in;
        builder_add_op(&g_builder, TW_OP_SOFTMAX, TW_ACT_NONE, 1, inputs, t_out, &p, (uint32_t)sizeof(p));
        msize = builder_finalize(&g_builder, t_in, t_out, g_model_buf, sizeof(g_model_buf));
        verify_three_backends_model(g_model_buf, msize, in_data, (size_t)(rows * cols),
                                    ref_out, (size_t)(rows * cols), 65536U,
                                    "Softmax 多行极值与单调性验证");
    }

    /* 子用例 2：大类数 C=300（验证超过栈缓存上限 256 时无 malloc 回退两次遍历） */
    {
        int32_t rows = 1, cols = 300;
        fill_random_i8(in_data, (size_t)cols, -80, 80);
        ref_softmax(in_data, rows, cols, &p, ref_out);

        builder_init(&g_builder);
        t_in  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 2, rows, cols, 1, 1, 0U, (float)scale_in, 0);
        t_out = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 2, rows, cols, 1, 1, 512U, 1.0f / 256.0f, -128);
        inputs[0] = t_in;
        builder_add_op(&g_builder, TW_OP_SOFTMAX, TW_ACT_NONE, 1, inputs, t_out, &p, (uint32_t)sizeof(p));
        msize = builder_finalize(&g_builder, t_in, t_out, g_model_buf, sizeof(g_model_buf));
        verify_three_backends_model(g_model_buf, msize, in_data, (size_t)cols,
                                    ref_out, (size_t)cols, 65536U,
                                    "Softmax 大类数 C=300 零 malloc 双遍路径");
    }
}

/* =========================================================================
 * 测试用例 10：RESHAPE（同偏移原地零拷贝 + 异偏移安全拷贝）
 * ========================================================================= */

static void test_op_reshape(void) {
    static int8_t in_data[64];
    uint16_t t_in, t_out;
    uint16_t inputs[4] = {0, 0, 0, 0};
    size_t msize;

    rng_seed(0x8E542026U);
    fill_random_i8(in_data, 48U, -128, 127);

    /* 同偏移原地零拷贝 */
    builder_init(&g_builder);
    t_in  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, 3, 4, 4, 0U, 0.05f, -3);
    t_out = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 2, 1, 48, 1, 1, 0U, 0.05f, -3);
    inputs[0] = t_in;
    builder_add_op(&g_builder, TW_OP_RESHAPE, TW_ACT_NONE, 1, inputs, t_out, NULL, 0U);
    msize = builder_finalize(&g_builder, t_in, t_out, g_model_buf, sizeof(g_model_buf));
    verify_three_backends_model(g_model_buf, msize, in_data, 48U, in_data, 48U, 0U,
                                "Reshape 同偏移原地零拷贝");

    /* 异偏移安全拷贝 */
    builder_init(&g_builder);
    t_in  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, 3, 4, 4, 0U, 0.05f, -3);
    t_out = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 2, 1, 48, 1, 1, 64U, 0.05f, -3);
    inputs[0] = t_in;
    builder_add_op(&g_builder, TW_OP_RESHAPE, TW_ACT_NONE, 1, inputs, t_out, NULL, 0U);
    msize = builder_finalize(&g_builder, t_in, t_out, g_model_buf, sizeof(g_model_buf));
    verify_three_backends_model(g_model_buf, msize, in_data, 48U, in_data, 48U, 0U,
                                "Reshape 异偏移安全拷贝");
}

/* =========================================================================
 * 测试用例 11：端到端迷你残差图 + 静态内存复用统计 + Profiler + 浮点边界接口
 * ========================================================================= */

static uint64_t g_fake_clock_us = 1000U;

static uint64_t mock_timer_us(void *user_data) {
    uint64_t *step = (uint64_t *)user_data;
    g_fake_clock_us += (*step);
    return g_fake_clock_us;
}

static void test_mini_resnet_profiler_and_stats(void) {
    /* 拓扑：In(1,4,4,4) -> Conv2D(1,4,4,8) -> DWConv2D(1,4,4,8) -> Add(Conv输出, DW输出)
     *      -> GlobalAvgPool(1,1,1,8) -> Reshape(1,8) -> FC(1,4) -> Softmax(1,4)
     * 并在 Arena 中显式复用偏移验证静态内存压缩统计与 Profiler 接口。 */
    static int8_t w_conv[8 * 3 * 3 * 4];
    static int32_t b_conv[8];
    static tw_requant_param_t rq_conv[8];
    static int8_t w_dw[1 * 3 * 3 * 8];
    static int32_t b_dw[8];
    static tw_requant_param_t rq_dw[8];
    static int8_t w_fc[4 * 8];
    static int32_t b_fc[4];
    static tw_requant_param_t rq_fc[4];

    tw_conv2d_param_t p_conv, p_dw;
    tw_add_param_t p_add;
    tw_fc_param_t p_fc;
    tw_softmax_param_t p_sm;
    tw_requant_param_t ra, rb, ro, rsm;

    uint16_t t_in, t_c1, t_dw, t_add, t_gap, t_rs, t_fc, t_sm;
    uint16_t t_wc, t_bc, t_rqc, t_wd, t_bd, t_rqd, t_wf, t_bf, t_rqf;
    uint16_t ins[4];
    size_t msize;
    int32_t i;

    tw_model_t model;
    tw_ctx_t ctx;
    tw_profile_t prof;
    tw_mem_stats_t stats;
    uint64_t timer_step = 7U;
    float f_in[64];
    float f_out[4];
    int8_t out_s[4], out_f[4], out_v[4];

    rng_seed(0x2026ABCDU);
    fill_random_i8(w_conv, sizeof(w_conv), -64, 64);
    fill_random_i32(b_conv, 8U, -400, 400);
    fill_random_i8(w_dw, sizeof(w_dw), -64, 64);
    fill_random_i32(b_dw, 8U, -400, 400);
    fill_random_i8(w_fc, sizeof(w_fc), -64, 64);
    fill_random_i32(b_fc, 4U, -400, 400);
    for (i = 0; i < 8; ++i) {
        rq_conv[i] = make_requant_param(0.005);
        rq_dw[i]   = make_requant_param(0.008);
    }
    for (i = 0; i < 4; ++i) {
        rq_fc[i]   = make_requant_param(0.01);
    }

    memset(&p_conv, 0, sizeof(p_conv));
    p_conv.stride_h = 1; p_conv.stride_w = 1; p_conv.pad_h = 1; p_conv.pad_w = 1;
    p_conv.dilation_h = 1; p_conv.dilation_w = 1; p_conv.act_min = -10; p_conv.act_max = 127;
    p_dw = p_conv;

    ra = make_requant_param(0.5);
    rb = make_requant_param(0.5);
    ro = make_requant_param(2.0 / (double)(1 << TW_ADD_LEFT_SHIFT));
    memset(&p_add, 0, sizeof(p_add));
    p_add.input_a_mult = ra.mult; p_add.input_a_shift = ra.shift;
    p_add.input_b_mult = rb.mult; p_add.input_b_shift = rb.shift;
    p_add.out_mult = ro.mult;     p_add.out_shift = ro.shift;
    p_add.act_min = -10;          p_add.act_max = 127;

    memset(&p_fc, 0, sizeof(p_fc));
    p_fc.act_min = -128; p_fc.act_max = 127;

    rsm = make_requant_param(0.1 * 256.0);
    memset(&p_sm, 0, sizeof(p_sm));
    p_sm.input_mult = rsm.mult; p_sm.input_shift = rsm.shift; p_sm.diff_min = -120;

    /* 显式复用偏移：t_in(0..64), t_c1(64..192), t_dw(192..320), t_add 复用 0..128, t_gap 复用 128..144 等 */
    builder_init(&g_builder);
    t_in  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, 4, 4, 4, 0U,   0.05f, 0);
    t_c1  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, 4, 4, 8, 64U,  0.05f, -10);
    t_dw  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, 4, 4, 8, 192U, 0.05f, -10);
    t_add = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, 4, 4, 8, 0U,   0.05f, -10);
    t_gap = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, 1, 1, 8, 128U, 0.05f, -10);
    t_rs  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 2, 1, 8, 1, 1, 128U, 0.05f, -10);
    t_fc  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 2, 1, 4, 1, 1, 0U,   0.10f, 0);
    t_sm  = builder_add_arena_tensor(&g_builder, TW_DTYPE_INT8, 2, 1, 4, 1, 1, 16U,  1.0f / 256.0f, -128);

    t_wc  = builder_add_const_tensor(&g_builder, TW_DTYPE_INT8, 4, 8, 3, 3, 4, w_conv, (uint32_t)sizeof(w_conv), 0.02f, 0);
    t_bc  = builder_add_const_tensor(&g_builder, TW_DTYPE_INT32, 1, 8, 1, 1, 1, b_conv, (uint32_t)sizeof(b_conv), 0.001f, 0);
    t_rqc = builder_add_const_tensor(&g_builder, TW_DTYPE_INT32, 2, 8, 2, 1, 1, rq_conv, (uint32_t)sizeof(rq_conv), 1.0f, 0);
    t_wd  = builder_add_const_tensor(&g_builder, TW_DTYPE_INT8, 4, 1, 3, 3, 8, w_dw, (uint32_t)sizeof(w_dw), 0.02f, 0);
    t_bd  = builder_add_const_tensor(&g_builder, TW_DTYPE_INT32, 1, 8, 1, 1, 1, b_dw, (uint32_t)sizeof(b_dw), 0.001f, 0);
    t_rqd = builder_add_const_tensor(&g_builder, TW_DTYPE_INT32, 2, 8, 2, 1, 1, rq_dw, (uint32_t)sizeof(rq_dw), 1.0f, 0);
    t_wf  = builder_add_const_tensor(&g_builder, TW_DTYPE_INT8, 2, 4, 8, 1, 1, w_fc, (uint32_t)sizeof(w_fc), 0.02f, 0);
    t_bf  = builder_add_const_tensor(&g_builder, TW_DTYPE_INT32, 1, 4, 1, 1, 1, b_fc, (uint32_t)sizeof(b_fc), 0.001f, 0);
    t_rqf = builder_add_const_tensor(&g_builder, TW_DTYPE_INT32, 2, 4, 2, 1, 1, rq_fc, (uint32_t)sizeof(rq_fc), 1.0f, 0);

    ins[0] = t_in; ins[1] = t_wc; ins[2] = t_bc; ins[3] = t_rqc;
    builder_add_op(&g_builder, TW_OP_CONV2D, TW_ACT_RELU, 4, ins, t_c1, &p_conv, (uint32_t)sizeof(p_conv));
    ins[0] = t_c1; ins[1] = t_wd; ins[2] = t_bd; ins[3] = t_rqd;
    builder_add_op(&g_builder, TW_OP_DWCONV2D, TW_ACT_RELU, 4, ins, t_dw, &p_dw, (uint32_t)sizeof(p_dw));
    ins[0] = t_c1; ins[1] = t_dw; ins[2] = 0; ins[3] = 0;
    builder_add_op(&g_builder, TW_OP_ADD, TW_ACT_RELU, 2, ins, t_add, &p_add, (uint32_t)sizeof(p_add));
    ins[0] = t_add; ins[1] = 0; ins[2] = 0; ins[3] = 0;
    builder_add_op(&g_builder, TW_OP_GLOBAL_AVGPOOL, TW_ACT_NONE, 1, ins, t_gap, NULL, 0U);
    ins[0] = t_gap;
    builder_add_op(&g_builder, TW_OP_RESHAPE, TW_ACT_NONE, 1, ins, t_rs, NULL, 0U);
    ins[0] = t_rs; ins[1] = t_wf; ins[2] = t_bf; ins[3] = t_rqf;
    builder_add_op(&g_builder, TW_OP_FC, TW_ACT_NONE, 4, ins, t_fc, &p_fc, (uint32_t)sizeof(p_fc));
    ins[0] = t_fc;
    builder_add_op(&g_builder, TW_OP_SOFTMAX, TW_ACT_NONE, 1, ins, t_sm, &p_sm, (uint32_t)sizeof(p_sm));

    msize = builder_finalize(&g_builder, t_in, t_sm, g_model_buf, sizeof(g_model_buf));
    EXPECT_EQ_I32(tw_model_load_buffer(&model, g_model_buf, msize), TW_OK, "迷你残差模型加载");
    EXPECT_EQ_I32(tw_model_get_mem_stats(&model, &stats), TW_OK, "读取静态内存统计");
    EXPECT_TRUE(stats.saved_bytes > 0U && stats.reduction_ratio > 0.2f, "静态 Arena 复用压降统计有效");

    EXPECT_EQ_I32(tw_runtime_init(&ctx, &model, g_arena_buf, sizeof(g_arena_buf),
                                  g_scratch_buf, sizeof(g_scratch_buf)),
                  TW_OK, "初始化迷你残差上下文");

    /* 注入自定义微秒计时器并挂载 Profiler */
    tw_profile_reset(&prof);
    tw_set_profile(&ctx, &prof);
    tw_set_timer_fn(&ctx, mock_timer_us, &timer_step);

    for (i = 0; i < 64; ++i) {
        f_in[i] = -2.0f + 0.06f * (float)i;
    }

    /* 三档后端分别运行 2 次，比对输出与 Profiler 计数 */
    EXPECT_EQ_I32(tw_set_backend(&ctx, TW_BACKEND_SCALAR), TW_OK, "设置 SCALAR");
    EXPECT_EQ_I32(tw_quantize_input_f32(&ctx, f_in, 64U), TW_OK, "浮点边界量化输入");
    EXPECT_EQ_I32(tw_run(&ctx), TW_OK, "运行迷你残差网 (SCALAR)");
    EXPECT_EQ_I32(tw_get_output_i8(&ctx, out_s, 4U), TW_OK, "获取 SCALAR 输出");
    EXPECT_EQ_I32(tw_dequantize_output_f32(&ctx, f_out, 4U), TW_OK, "浮点边界反量化输出");
    {
        float psum = f_out[0] + f_out[1] + f_out[2] + f_out[3];
        EXPECT_TRUE(psum > 0.95f && psum < 1.05f, "反量化 Softmax 概率总和接近 1.0");
    }

    EXPECT_EQ_I32(tw_set_backend(&ctx, TW_BACKEND_FAST), TW_OK, "设置 FAST");
    EXPECT_EQ_I32(tw_quantize_input_f32(&ctx, f_in, 64U), TW_OK, "量化输入 (FAST)");
    EXPECT_EQ_I32(tw_run(&ctx), TW_OK, "运行迷你残差网 (FAST)");
    EXPECT_EQ_I32(tw_get_output_i8(&ctx, out_f, 4U), TW_OK, "获取 FAST 输出");

    EXPECT_EQ_I32(tw_set_backend(&ctx, TW_BACKEND_SIMD), TW_OK, "设置 SIMD");
    EXPECT_EQ_I32(tw_quantize_input_f32(&ctx, f_in, 64U), TW_OK, "量化输入 (SIMD)");
    EXPECT_EQ_I32(tw_run(&ctx), TW_OK, "运行迷你残差网 (SIMD)");
    EXPECT_EQ_I32(tw_get_output_i8(&ctx, out_v, 4U), TW_OK, "获取 SIMD 输出");

    EXPECT_EQ_I8(out_f, out_s, 4U, "残差网 FAST 与 SCALAR 逐 bit 一致");
    EXPECT_EQ_I8(out_v, out_s, 4U, "残差网 SIMD 与 SCALAR 逐 bit 一致");

    EXPECT_EQ_U32(prof.num_ops, 7U, "Profiler 记录 7 个算子");
    EXPECT_EQ_U32(prof.total_runs, 3U, "Profiler 累计 3 次完整推理");
    EXPECT_TRUE(prof.total_us > 0U, "自定义计时回调生效且累计耗时 > 0");
    EXPECT_TRUE(prof.ops[0].macs > 0U, "Conv2D 理论 MACs 统计 > 0");

    tw_model_unload(&model);
}

/* =========================================================================
 * 测试用例 12：编译器导出全 9 算子模型 (unit_all_ops) 零拷贝三档对拍
 * ========================================================================= */

static void test_compiler_unit_all_ops_model(void) {
    tw_model_t model;
    tw_ctx_t ctx;
    const tw_tensor_desc_t *in_desc = NULL;
    const tw_tensor_desc_t *out_desc = NULL;
    size_t in_len, out_len;
    static int8_t in_buf[512];
    static int8_t out_s[64];
    static int8_t out_f[64];
    static int8_t out_v[64];
    static const char *const k_test_paths[] = {
        "models/unit_all_ops_test.bin",
        "../models/unit_all_ops_test.bin",
        "../../models/unit_all_ops_test.bin"
    };
    FILE *fp = NULL;
    size_t pi;

    EXPECT_EQ_I32(tw_model_load_buffer(&model, g_unit_all_ops_model_data, UNIT_ALL_OPS_MODEL_SIZE),
                  TW_OK, "零拷贝加载编译器生成的 unit_all_ops 模型");
    EXPECT_EQ_I32(tw_runtime_init(&ctx, &model, g_arena_buf, UNIT_ALL_OPS_ARENA_SIZE,
                                  g_scratch_buf, sizeof(g_scratch_buf)),
                  TW_OK, "以精确 UNIT_ALL_OPS_ARENA_SIZE 初始化运行时");

    (void)tw_get_input_ptr(&ctx, &in_desc);
    (void)tw_get_output_ptr(&ctx, &out_desc);
    in_len = tw_tensor_numel(in_desc);
    out_len = tw_tensor_numel(out_desc);
    EXPECT_TRUE(in_len == 192U && out_len == 5U, "unit_all_ops 输入=192B, 输出=5B");

    for (pi = 0U; pi < sizeof(k_test_paths) / sizeof(k_test_paths[0]); ++pi) {
        fp = fopen(k_test_paths[pi], "rb");
        if (fp != NULL) {
            break;
        }
    }

    if (fp != NULL) {
        struct {
            uint32_t magic;
            uint32_t num_samples;
            uint32_t input_bytes;
            uint32_t output_bytes;
            uint32_t num_classes;
            float    input_scale;
            int32_t  input_zp;
            uint32_t flags;
        } thdr;
        uint32_t s;
        int all_zero_err = 1;
        static int8_t golden[64];

        if (fread(&thdr, sizeof(thdr), 1U, fp) == 1U && thdr.magic == 0x53545754U) {
            for (s = 0U; s < thdr.num_samples; ++s) {
                int32_t label = 0;
                if (fread(&label, sizeof(label), 1U, fp) != 1U ||
                    fread(in_buf, 1U, (size_t)thdr.input_bytes, fp) != (size_t)thdr.input_bytes ||
                    fread(golden, 1U, (size_t)thdr.output_bytes, fp) != (size_t)thdr.output_bytes) {
                    all_zero_err = 0;
                    break;
                }
                (void)tw_set_backend(&ctx, TW_BACKEND_SCALAR);
                (void)tw_set_input_i8(&ctx, in_buf, in_len);
                (void)tw_run(&ctx);
                (void)tw_get_output_i8(&ctx, out_s, out_len);

                (void)tw_set_backend(&ctx, TW_BACKEND_FAST);
                (void)tw_set_input_i8(&ctx, in_buf, in_len);
                (void)tw_run(&ctx);
                (void)tw_get_output_i8(&ctx, out_f, out_len);

                (void)tw_set_backend(&ctx, TW_BACKEND_SIMD);
                (void)tw_set_input_i8(&ctx, in_buf, in_len);
                (void)tw_run(&ctx);
                (void)tw_get_output_i8(&ctx, out_v, out_len);

                if (memcmp(out_s, golden, out_len) != 0 ||
                    memcmp(out_f, golden, out_len) != 0 ||
                    memcmp(out_v, golden, out_len) != 0) {
                    all_zero_err = 0;
                    break;
                }
            }
            EXPECT_TRUE(all_zero_err, "unit_all_ops 全部 32 条样本三档后端与 Python 黄金误差=0");
        }
        fclose(fp);
    } else {
        rng_seed(0x99887766U);
        fill_random_i8(in_buf, in_len, -128, 127);
        verify_three_backends_model(g_unit_all_ops_model_data, UNIT_ALL_OPS_MODEL_SIZE,
                                    in_buf, in_len, NULL, out_len, sizeof(g_scratch_buf),
                                    "unit_all_ops 三档一致性验证");
    }

    tw_model_unload(&model);
}

/* =========================================================================
 * 主入口
 * ========================================================================= */

int main(void) {
    printf("==================================================================\n");
    printf("  【太微算核 / TaiWei-NN】核心算子单元测试与三档后端一致性验证\n");
    printf("  硬件 SIMD 支持检测: %s\n", tw_backend_has_simd() ? "已启用 (AVX2 / ARM NEON)" : "未启用 (回退 FAST)");
    printf("==================================================================\n\n");

    run_test_case("精确整数数学原语与 IEEE CRC32", test_math_and_crc32);
    run_test_case("底层 Dot / GEMM 原语三档后端逐 bit 一致性", test_dot_and_gemm_three_backends);
    run_test_case("防御性边界拦截（空指针/坏魔数/版本/截断/CRC32/Arena）", test_defensive_validation);
    run_test_case("Conv2D 算子（2D/空洞/1D 时序/大通道/零 Scratch 回退）", test_op_conv2d);
    run_test_case("DWConv2D 算子（2D 空洞/1D 时序深度卷积）", test_op_dwconv2d);
    run_test_case("FC 算子（2D 多批非对齐/4D 自动展平/ReLU6）", test_op_fc);
    run_test_case("Pool 算子（MaxPool2D/AvgPool2D/GlobalAvgPool 边界）", test_op_pools);
    run_test_case("ADD 算子（残差异尺度双分支定点相加 + ReLU）", test_op_add);
    run_test_case("Softmax 算子（单调性/极值/大类数 C=300 零 malloc）", test_op_softmax);
    run_test_case("Reshape 算子（同偏移零拷贝 + 异偏移安全拷贝）", test_op_reshape);
    run_test_case("端到端迷你残差网 + 内存复用统计 + Profiler + 浮点边界接口", test_mini_resnet_profiler_and_stats);
    run_test_case("编译器全 9 算子集成模型 (unit_all_ops) 三档黄金对拍", test_compiler_unit_all_ops_model);

    printf("\n==================================================================\n");
    printf("  测试总结: 用例 %d/%d 通过 | 断言 %d/%d 通过\n",
           g_total_cases - g_failed_cases, g_total_cases,
           g_total_checks - g_failed_checks, g_total_checks);
    printf("==================================================================\n");

    return (g_failed_checks == 0) ? 0 : 1;
}
