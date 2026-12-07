/**
 * @file demo_bench.c
 * @brief 【太微算核 / TaiWei-NN】三档计算后端性能基准压测与逐层热点 Profiler 演示
 *
 * 功能说明：
 *   1. 自动加载两个真实训练端侧模型：
 *        - models/digits_resnet.twnn （手写数字 2D 残差 CNN）
 *        - models/sensor_anom.twnn   （多通道工业/座舱传感器 1D 深度可分离 CNN）
 *   2. 依次切换 TW_BACKEND_SCALAR / TW_BACKEND_FAST / TW_BACKEND_SIMD 三档计算后端，
 *      执行多轮连续推理压测，同步校验三档输出逐 bit 100% 一致；
 *   3. 输出模型体积、静态 Arena 内存压缩率、每帧平均耗时（微秒）、吞吐率（FPS）、
 *      相对 SCALAR 的真实加速比、等效吞吐算力（MMAC/s）；
 *   4. 启用内置逐层微秒级 Profiler（tw_profile_t），打印各算子耗时占比与可视化热点柱状图。
 *
 * 用法：
 *   demo_bench [压测轮数，默认 2000]
 */

#ifdef _MSC_VER
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#endif

#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "taiwei.h"
#include "tw_format.h"
#include "tw_ops.h"

/* 静态分配的运行时缓冲区（全程零 malloc） */
static uint8_t s_arena_buf[256U * 1024U];
static uint8_t s_scratch_buf[256U * 1024U];

static int file_exists(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (fp != NULL) {
        fclose(fp);
        return 1;
    }
    return 0;
}

/* 自动在当前目录及上级目录探测模型路径 */
static const char *resolve_model_path(const char *rel_path, char *out_buf, size_t out_cap) {
    static const char *const k_prefixes[] = {"", "../", "../../"};
    size_t i;
    for (i = 0; i < sizeof(k_prefixes) / sizeof(k_prefixes[0]); ++i) {
        int n = snprintf(out_buf, out_cap, "%s%s", k_prefixes[i], rel_path);
        if (n > 0 && (size_t)n < out_cap && file_exists(out_buf)) {
            return out_buf;
        }
    }
    snprintf(out_buf, out_cap, "%s", rel_path);
    return out_buf;
}

static void format_tensor_shape(const tw_tensor_desc_t *desc, char *buf, size_t cap) {
    if (desc == NULL) {
        snprintf(buf, cap, "[?]");
        return;
    }
    if (desc->ndim == 4U) {
        snprintf(buf, cap, "[%d,%d,%d,%d]",
                 (int)desc->dims[0], (int)desc->dims[1],
                 (int)desc->dims[2], (int)desc->dims[3]);
    } else if (desc->ndim == 2U) {
        snprintf(buf, cap, "[%d,%d]", (int)desc->dims[0], (int)desc->dims[1]);
    } else if (desc->ndim == 1U) {
        snprintf(buf, cap, "[%d]", (int)desc->dims[0]);
    } else {
        snprintf(buf, cap, "[%d,%d,%d]",
                 (int)desc->dims[0], (int)desc->dims[1], (int)desc->dims[2]);
    }
}

static void fill_deterministic_input(int8_t *buf, size_t len, uint32_t seed) {
    uint32_t x = seed;
    size_t i;
    for (i = 0; i < len; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        buf[i] = (int8_t)((int32_t)(x % 255U) - 128);
    }
}

static void print_bar(double pct, char *bar, size_t bar_len) {
    size_t filled = (size_t)((pct / 100.0) * (double)bar_len + 0.5);
    size_t i;
    if (filled > bar_len) {
        filled = bar_len;
    }
    for (i = 0; i < bar_len; ++i) {
        bar[i] = (i < filled) ? '#' : '.';
    }
    bar[bar_len] = '\0';
}

static int bench_one_model(const char *display_name, const char *rel_path, int iters) {
    char resolved_path[256];
    tw_model_t model;
    tw_ctx_t ctx;
    tw_mem_stats_t stats;
    tw_profile_t prof_scalar;
    tw_profile_t prof_simd;
    tw_status_t st;
    const tw_tensor_desc_t *in_desc = NULL;
    const tw_tensor_desc_t *out_desc = NULL;
    size_t in_len, out_len;
    static int8_t s_input_data[8192];
    static int8_t s_ref_out[1024];
    static int8_t s_cur_out[1024];
    char in_shape[48];
    char out_shape[48];

    static const tw_backend_t k_backends[3] = {
        TW_BACKEND_SCALAR, TW_BACKEND_FAST, TW_BACKEND_SIMD
    };
    double avg_us[3] = {0.0, 0.0, 0.0};
    double fps[3]    = {0.0, 0.0, 0.0};
    int bit_exact[3] = {1, 1, 1};
    uint64_t total_macs = 0U;
    int bi, r;
    const int warmup = 30;
    const int prof_iters = (iters >= 500) ? 500 : iters;

    resolve_model_path(rel_path, resolved_path, sizeof(resolved_path));
    printf("--------------------------------------------------------------------------\n");
    printf("模型名称: %s\n", display_name);
    printf("文件路径: %s\n", resolved_path);

    st = tw_model_load_file(&model, resolved_path);
    if (st != TW_OK) {
        printf("[错误] 加载模型失败: %s (%d)\n", tw_status_str(st), (int)st);
        return 1;
    }

    st = tw_model_get_mem_stats(&model, &stats);
    if (st != TW_OK) {
        printf("[错误] 获取内存统计失败: %s\n", tw_status_str(st));
        tw_model_unload(&model);
        return 1;
    }

    st = tw_runtime_init(&ctx, &model, s_arena_buf, sizeof(s_arena_buf),
                         s_scratch_buf, sizeof(s_scratch_buf));
    if (st != TW_OK) {
        printf("[错误] 运行时初始化失败: %s\n", tw_status_str(st));
        tw_model_unload(&model);
        return 1;
    }

    (void)tw_get_input_ptr(&ctx, &in_desc);
    (void)tw_get_output_ptr(&ctx, &out_desc);
    in_len  = tw_tensor_numel(in_desc);
    out_len = tw_tensor_numel(out_desc);
    format_tensor_shape(in_desc, in_shape, sizeof(in_shape));
    format_tensor_shape(out_desc, out_shape, sizeof(out_shape));

    if (in_len > sizeof(s_input_data) || out_len > sizeof(s_ref_out)) {
        printf("[错误] 输入或输出张量超出演示缓冲上限\n");
        tw_model_unload(&model);
        return 1;
    }

    fill_deterministic_input(s_input_data, in_len, 0x20260712U);

    printf("拓扑概况: 张量数=%" PRIu32 " | 算子层数=%" PRIu32 " | 输入=%s -> 输出=%s\n",
           model.header->num_tensors, model.header->num_ops, in_shape, out_shape);
    printf("存储占用: 模型总大小=%" PRIu32 " B (%.2f KB) | 权重池=%" PRIu32 " B\n",
           stats.model_bytes, (double)stats.model_bytes / 1024.0, stats.weight_bytes);
    printf("静态内存: 复用后 Arena=%" PRIu32 " B vs 朴素峰值=%" PRIu32 " B | 节省 %" PRIu32 " B (压降 %.1f%%)\n",
           stats.arena_bytes, stats.naive_arena_bytes,
           stats.saved_bytes, (double)stats.reduction_ratio * 100.0);

    /* 先以 Profiler 跑 1 次获取模型总 MACs */
    tw_profile_reset(&prof_scalar);
    tw_set_profile(&ctx, &prof_scalar);
    (void)tw_set_backend(&ctx, TW_BACKEND_SCALAR);
    (void)tw_set_input_i8(&ctx, s_input_data, in_len);
    (void)tw_run(&ctx);
    for (r = 0; r < (int)prof_scalar.num_ops; ++r) {
        total_macs += prof_scalar.ops[r].macs;
    }
    printf("计算量  : 单帧总理论 MACs = %" PRIu64 " (%.3f MMAC)\n\n",
           total_macs, (double)total_macs / 1e6);

    /* 关闭 Profiler 测量三档纯净推理耗时 */
    tw_set_profile(&ctx, NULL);

    for (bi = 0; bi < 3; ++bi) {
        uint64_t t0, t1, elapsed_us;
        st = tw_set_backend(&ctx, k_backends[bi]);
        if (st != TW_OK) {
            printf("[错误] 切换后端 %s 失败: %s\n", tw_backend_name(k_backends[bi]), tw_status_str(st));
            tw_model_unload(&model);
            return 1;
        }

        /* 预热 */
        for (r = 0; r < warmup; ++r) {
            (void)tw_set_input_i8(&ctx, s_input_data, in_len);
            st = tw_run(&ctx);
            if (st != TW_OK) {
                printf("[错误] 预热推理失败: %s\n", tw_status_str(st));
                tw_model_unload(&model);
                return 1;
            }
        }

        /* 校验三档逐 bit 输出一致性 */
        (void)tw_get_output_i8(&ctx, s_cur_out, out_len);
        if (bi == 0) {
            memcpy(s_ref_out, s_cur_out, out_len);
            bit_exact[bi] = 1;
        } else {
            bit_exact[bi] = (memcmp(s_cur_out, s_ref_out, out_len) == 0) ? 1 : 0;
        }

        /* 正式多轮计时（每轮包含写入输入缓冲以贴近真实调用） */
        t0 = tw_time_us();
        for (r = 0; r < iters; ++r) {
            (void)tw_set_input_i8(&ctx, s_input_data, in_len);
            st = tw_run(&ctx);
            if (st != TW_OK) {
                printf("[错误] 压测推理失败: %s\n", tw_status_str(st));
                tw_model_unload(&model);
                return 1;
            }
        }
        t1 = tw_time_us();
        elapsed_us = (t1 > t0) ? (t1 - t0) : 1U;
        avg_us[bi] = (double)elapsed_us / (double)iters;
        fps[bi] = (avg_us[bi] > 0.0) ? (1000000.0 / avg_us[bi]) : 0.0;
    }

    printf("【三档后端推理压测结果（每档预热 %d 轮 + 正式压测 %d 轮）】\n", warmup, iters);
    printf("  %-8s | %11s | %12s | %10s | %10s | %s\n",
           "后端档位", "平均耗时(us)", "吞吐量(FPS)", "相对加速比", "等效(MMAC/s)", "逐bit一致性");
    printf("  ---------+-------------+--------------+------------+--------------+------------\n");
    for (bi = 0; bi < 3; ++bi) {
        double speedup = (avg_us[bi] > 0.0) ? (avg_us[0] / avg_us[bi]) : 1.0;
        double mmacs_s = (avg_us[bi] > 0.0) ? ((double)total_macs / avg_us[bi]) : 0.0;
        printf("  %-8s | %11.2f | %12.1f | %9.2fx | %12.2f | %s\n",
               tw_backend_name(k_backends[bi]),
               avg_us[bi], fps[bi], speedup, mmacs_s,
               bit_exact[bi] ? "一致 (PASS)" : "不一致 (FAIL)");
    }

    if (!bit_exact[1] || !bit_exact[2]) {
        printf("[错误] 检测到三档后端输出存在差异！\n");
        tw_model_unload(&model);
        return 1;
    }

    /* 开启逐层 Profiler：分别收集 SCALAR 与 SIMD 的逐层热点占比 */
    tw_profile_reset(&prof_scalar);
    tw_set_profile(&ctx, &prof_scalar);
    (void)tw_set_backend(&ctx, TW_BACKEND_SCALAR);
    for (r = 0; r < prof_iters; ++r) {
        (void)tw_set_input_i8(&ctx, s_input_data, in_len);
        (void)tw_run(&ctx);
    }

    tw_profile_reset(&prof_simd);
    tw_set_profile(&ctx, &prof_simd);
    (void)tw_set_backend(&ctx, TW_BACKEND_SIMD);
    for (r = 0; r < prof_iters; ++r) {
        (void)tw_set_input_i8(&ctx, s_input_data, in_len);
        (void)tw_run(&ctx);
    }

    printf("\n【内置逐层 Profiler 热点剖析表（统计 %d 轮均值：SIMD vs SCALAR）】\n", prof_iters);
    printf("  %-4s | %-14s | %-15s | %9s | %10s | %10s | %7s | %s\n",
           "层号", "算子类型", "输出形状", "单帧MACs", "SCALAR(us)", "SIMD(us)", "SIMD占比", "热点分布");
    printf("  -----+----------------+-----------------+-----------+------------+------------+---------+----------------------\n");
    {
        uint32_t op_i;
        uint64_t sum_simd_us = 0U;
        uint64_t sum_scalar_us = 0U;
        for (op_i = 0; op_i < prof_simd.num_ops; ++op_i) {
            sum_simd_us += prof_simd.ops[op_i].time_us;
            sum_scalar_us += prof_scalar.ops[op_i].time_us;
        }
        for (op_i = 0; op_i < prof_simd.num_ops; ++op_i) {
            const tw_op_desc_t *op = &model.ops[op_i];
            const tw_tensor_desc_t *odesc = tw_model_get_tensor_desc(&model, op->output);
            char oshape[32];
            char bar[21];
            double s_us = (double)prof_scalar.ops[op_i].time_us / (double)prof_iters;
            double v_us = (double)prof_simd.ops[op_i].time_us / (double)prof_iters;
            double pct  = (sum_simd_us > 0U)
                        ? (100.0 * (double)prof_simd.ops[op_i].time_us / (double)sum_simd_us)
                        : 0.0;
            format_tensor_shape(odesc, oshape, sizeof(oshape));
            print_bar(pct, bar, 20U);
            printf("  #%02" PRIu32 "  | %-14s | %-15s | %9" PRIu64 " | %10.2f | %10.2f | %6.1f%% | [%s]\n",
                   op_i, tw_op_type_name(op->op_type), oshape,
                   prof_simd.ops[op_i].macs, s_us, v_us, pct, bar);
        }
        printf("  -----+----------------+-----------------+-----------+------------+------------+---------+----------------------\n");
        printf("  合计 | %-14s | %-15s | %9" PRIu64 " | %10.2f | %10.2f | %6.1f%% |\n\n",
               "全图汇总", "-", total_macs,
               (double)sum_scalar_us / (double)prof_iters,
               (double)sum_simd_us / (double)prof_iters,
               100.0);
    }

    tw_model_unload(&model);
    return 0;
}

int main(int argc, char **argv) {
    int iters = 2000;
    int err = 0;

    if (argc >= 2) {
        int parsed = atoi(argv[1]);
        if (parsed >= 10 && parsed <= 1000000) {
            iters = parsed;
        }
    }

    printf("==========================================================================\n");
    printf("  【太微算核 / TaiWei-NN】三档后端基准压测与逐层 Profiler 分析工具\n");
    printf("  当前编译硬件 SIMD 支持: %s\n",
           tw_backend_has_simd() ? "已开启 (AVX2 / ARM NEON)" : "未开启 (SIMD 档位回退 FAST)");
    printf("  静态内存配置: Arena=%u KB, Scratch=%u KB（推理全程零 malloc）\n",
           (unsigned)(sizeof(s_arena_buf) / 1024U),
           (unsigned)(sizeof(s_scratch_buf) / 1024U));
    printf("==========================================================================\n\n");

    err |= bench_one_model("场景一：手写数字 2D 残差 CNN (digits_resnet)",
                           "models/digits_resnet.twnn", iters);
    err |= bench_one_model("场景二：多通道时序故障诊断 1D 深度可分离 CNN (sensor_anom)",
                           "models/sensor_anom.twnn", iters);

    if (err == 0) {
        printf("==========================================================================\n");
        printf("  基准压测全部完成：三档后端逐 bit 一致，零错误退出。\n");
        printf("==========================================================================\n");
    }
    return err;
}
