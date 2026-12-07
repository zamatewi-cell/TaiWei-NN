/**
 * @file test_models.c
 * @brief 【太微算核 / TaiWei-NN】真实端侧模型端到端验证与 Python 黄金仿真器逐 bit 对拍
 *
 * 验证内容：
 *   1. 加载两个真实训练模型 + 一个全算子单元测试模型：
 *        - digits_resnet （手写数字 2D 残差 CNN，360 条测试样本，10 分类）
 *        - sensor_anom   （多通道时序异常诊断 1D 深度可分离 CNN，480 条测试样本，4 分类）
 *        - unit_all_ops  （单图全 9 算子覆盖模型，32 条含极值边界测试样本，5 分类）
 *   2. 双加载路径等价验证：
 *        - 文件加载（tw_model_load_file 读取 models/ 目录下的 .twnn 文件）
 *        - 零拷贝 Flash/ROM 数组加载（tw_model_load_buffer 直接解析 *_model.h）
 *   3. 逐样本、逐输出元素严格对拍：
 *        - C 引擎（SCALAR / FAST / SIMD 三档）vs Python 纯整数黄金仿真器最大绝对误差 == 0；
 *        - Buffer 零拷贝加载 vs 文件加载输出逐字节一致；
 *   4. 输出模型体积、静态 Arena 实际占用 vs 朴素峰值与压缩比例、真实测试集 Top-1 准确率及完整混淆矩阵。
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

/* 嵌入式零拷贝 Flash/ROM 模型头文件（由 Python 编译器自动生成） */
#include "digits_resnet_model.h"
#include "sensor_anom_model.h"
#include "unit_all_ops_model.h"

/* 测试集二进制格式常量与固定 32 字节文件头（对应 Python struct "<5IfiI"） */
#define TW_TEST_MAGIC 0x53545754U /* "TWTS" */

typedef struct tw_test_header {
    uint32_t magic;
    uint32_t num_samples;
    uint32_t input_bytes;
    uint32_t output_bytes;
    uint32_t num_classes;
    float    input_scale;
    int32_t  input_zp;
    uint32_t flags;
} tw_test_header_t;

TW_STATIC_ASSERT(sizeof(tw_test_header_t) == 32, tw_test_header_must_be_32_bytes);

/* 静态运行时工作区（全程推理零 malloc） */
static uint8_t s_arena_file[65536];
static uint8_t s_arena_buf[65536];
static uint8_t s_scratch[65536];

static int file_exists(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (fp != NULL) {
        fclose(fp);
        return 1;
    }
    return 0;
}

static const char *resolve_asset_path(const char *rel_path, char *out_buf, size_t out_cap) {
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

static uint32_t argmax_i8(const int8_t *vec, uint32_t len) {
    uint32_t best_idx = 0U;
    int8_t best_val = vec[0];
    uint32_t i;
    for (i = 1U; i < len; ++i) {
        if (vec[i] > best_val) {
            best_val = vec[i];
            best_idx = i;
        }
    }
    return best_idx;
}

static int32_t max_abs_diff_i8(const int8_t *a, const int8_t *b, size_t len) {
    int32_t max_err = 0;
    size_t i;
    for (i = 0; i < len; ++i) {
        int32_t d = (int32_t)a[i] - (int32_t)b[i];
        int32_t ad = (d < 0) ? -d : d;
        if (ad > max_err) {
            max_err = ad;
        }
    }
    return max_err;
}

static void print_confusion_matrix(
    const uint32_t *cm,
    uint32_t num_classes,
    const char *const *class_labels)
{
    uint32_t r, c;
    printf("\n  【混淆矩阵（行=真实类别，列=预测类别）】\n");
    printf("  %-14s |", "真实 \\ 预测");
    for (c = 0U; c < num_classes; ++c) {
        if (class_labels != NULL) {
            printf(" %-10s", class_labels[c]);
        } else {
            printf(" %4" PRIu32, c);
        }
    }
    printf(" | 召回率\n");

    printf("  ---------------+");
    for (c = 0U; c < num_classes; ++c) {
        printf("%s", (class_labels != NULL) ? "-----------" : "-----");
    }
    printf("-+--------\n");

    for (r = 0U; r < num_classes; ++r) {
        uint32_t row_sum = 0U;
        for (c = 0U; c < num_classes; ++c) {
            row_sum += cm[r * num_classes + c];
        }
        if (class_labels != NULL) {
            printf("  %-14s |", class_labels[r]);
        } else {
            printf("  类别 %-9" PRIu32 " |", r);
        }
        for (c = 0U; c < num_classes; ++c) {
            if (class_labels != NULL) {
                printf(" %10" PRIu32, cm[r * num_classes + c]);
            } else {
                printf(" %4" PRIu32, cm[r * num_classes + c]);
            }
        }
        printf(" | %5.1f%%\n",
               (row_sum > 0U) ? (100.0 * (double)cm[r * num_classes + r] / (double)row_sum) : 0.0);
    }
}

typedef struct model_eval_cfg {
    const char        *title;
    const char        *twnn_rel_path;
    const char        *test_rel_path;
    const uint8_t     *rom_model_data;
    size_t             rom_model_size;
    size_t             rom_arena_size;
    const char *const *class_labels;
    double             min_acc_pct; /* 若 <= 0 表示合成单测模型不考核分类准确率 */
} model_eval_cfg_t;

static int evaluate_model(const model_eval_cfg_t *cfg) {
    char twnn_path[256];
    char test_path[256];
    tw_model_t model_file;
    tw_model_t model_rom;
    tw_ctx_t ctx_file;
    tw_ctx_t ctx_rom;
    tw_mem_stats_t stats_file;
    tw_mem_stats_t stats_rom;
    tw_status_t st;
    FILE *fp = NULL;
    tw_test_header_t hdr;

    static int8_t sample_in[4096];
    static int8_t sample_golden[256];
    static int8_t out_scalar[256];
    static int8_t out_fast[256];
    static int8_t out_simd[256];
    static int8_t out_rom[256];
    static uint32_t confusion[16 * 16];

    uint32_t s;
    uint32_t correct = 0U;
    int32_t max_err_scalar = 0;
    int32_t max_err_fast = 0;
    int32_t max_err_simd = 0;
    int32_t max_err_rom = 0;
    uint32_t mismatch_samples = 0U;
    double acc_pct = 0.0;
    int failed = 0;

    resolve_asset_path(cfg->twnn_rel_path, twnn_path, sizeof(twnn_path));
    resolve_asset_path(cfg->test_rel_path, test_path, sizeof(test_path));

    printf("==========================================================================\n");
    printf("模型验证: %s\n", cfg->title);
    printf("  磁盘文件: %s\n", twnn_path);
    printf("  测试集合: %s\n", test_path);

    /* 1. 文件加载与 Flash/ROM 零拷贝加载双重验证 */
    st = tw_model_load_file(&model_file, twnn_path);
    if (st != TW_OK) {
        printf("  [失败] tw_model_load_file 加载失败: %s\n", tw_status_str(st));
        return 1;
    }

    st = tw_model_load_buffer(&model_rom, cfg->rom_model_data, cfg->rom_model_size);
    if (st != TW_OK) {
        printf("  [失败] tw_model_load_buffer 零拷贝加载失败: %s\n", tw_status_str(st));
        tw_model_unload(&model_file);
        return 1;
    }

    (void)tw_model_get_mem_stats(&model_file, &stats_file);
    (void)tw_model_get_mem_stats(&model_rom, &stats_rom);

    if (stats_file.model_bytes != stats_rom.model_bytes ||
        stats_file.arena_bytes != stats_rom.arena_bytes ||
        stats_file.arena_bytes != (uint32_t)cfg->rom_arena_size ||
        model_file.header->crc32 != model_rom.header->crc32) {
        printf("  [失败] 文件版 .twnn 与头文件版 _model.h 元数据不一致！\n");
        tw_model_unload(&model_rom);
        tw_model_unload(&model_file);
        return 1;
    }

    printf("  双源校验: 文件加载 vs Flash数组零拷贝加载 CRC32=0x%08" PRIX32 " 完全一致 (PASS)\n",
           model_rom.header->crc32);
    printf("  体积统计: 模型总大小=%" PRIu32 " B (%.2f KB) | 权重池=%" PRIu32 " B | 算子层数=%" PRIu32 "\n",
           stats_file.model_bytes, (double)stats_file.model_bytes / 1024.0,
           stats_file.weight_bytes, model_file.header->num_ops);
    printf("  静态内存: 复用后 Arena=%" PRIu32 " B vs 朴素峰值=%" PRIu32 " B | 节省 %" PRIu32 " B (压降 %.2f%%)\n",
           stats_file.arena_bytes, stats_file.naive_arena_bytes,
           stats_file.saved_bytes, (double)stats_file.reduction_ratio * 100.0);

    /* 2. 初始化双运行时上下文（验证仅分配精确 arena_size 字节即可跑通） */
    st = tw_runtime_init(&ctx_file, &model_file, s_arena_file, (size_t)stats_file.arena_bytes,
                         s_scratch, sizeof(s_scratch));
    if (st != TW_OK) {
        printf("  [失败] ctx_file 初始化失败: %s\n", tw_status_str(st));
        tw_model_unload(&model_rom);
        tw_model_unload(&model_file);
        return 1;
    }

    st = tw_runtime_init(&ctx_rom, &model_rom, s_arena_buf, (size_t)stats_rom.arena_bytes,
                         s_scratch, sizeof(s_scratch));
    if (st != TW_OK) {
        printf("  [失败] ctx_rom 初始化失败: %s\n", tw_status_str(st));
        tw_model_unload(&model_rom);
        tw_model_unload(&model_file);
        return 1;
    }

    /* 3. 读取 *_test.bin 黄金测试集并逐样本对拍 */
    fp = fopen(test_path, "rb");
    if (fp == NULL) {
        printf("  [失败] 无法打开测试集文件: %s\n", test_path);
        tw_model_unload(&model_rom);
        tw_model_unload(&model_file);
        return 1;
    }

    if (fread(&hdr, sizeof(hdr), 1U, fp) != 1U || hdr.magic != TW_TEST_MAGIC) {
        printf("  [失败] 测试集头部格式或魔数非法\n");
        fclose(fp);
        tw_model_unload(&model_rom);
        tw_model_unload(&model_file);
        return 1;
    }

    if (hdr.input_bytes > sizeof(sample_in) ||
        hdr.output_bytes > sizeof(sample_golden) ||
        hdr.num_classes > 16U) {
        printf("  [失败] 测试集维度超过静态缓冲上限\n");
        fclose(fp);
        tw_model_unload(&model_rom);
        tw_model_unload(&model_file);
        return 1;
    }

    memset(confusion, 0, sizeof(confusion));

    for (s = 0U; s < hdr.num_samples; ++s) {
        int32_t label = 0;
        int32_t err_s, err_f, err_v, err_r;
        uint32_t pred;

        if (fread(&label, sizeof(label), 1U, fp) != 1U ||
            fread(sample_in, 1U, (size_t)hdr.input_bytes, fp) != (size_t)hdr.input_bytes ||
            fread(sample_golden, 1U, (size_t)hdr.output_bytes, fp) != (size_t)hdr.output_bytes) {
            printf("  [失败] 读取第 %" PRIu32 " 条样本时提前到达文件尾\n", s);
            failed = 1;
            break;
        }

        /* 文件加载上下文：三档后端全部跑一遍 */
        (void)tw_set_backend(&ctx_file, TW_BACKEND_SCALAR);
        (void)tw_set_input_i8(&ctx_file, sample_in, (size_t)hdr.input_bytes);
        if (tw_run(&ctx_file) != TW_OK ||
            tw_get_output_i8(&ctx_file, out_scalar, (size_t)hdr.output_bytes) != TW_OK) {
            printf("  [失败] 样本 %" PRIu32 " SCALAR 推理失败\n", s);
            failed = 1;
            break;
        }

        (void)tw_set_backend(&ctx_file, TW_BACKEND_FAST);
        (void)tw_set_input_i8(&ctx_file, sample_in, (size_t)hdr.input_bytes);
        if (tw_run(&ctx_file) != TW_OK ||
            tw_get_output_i8(&ctx_file, out_fast, (size_t)hdr.output_bytes) != TW_OK) {
            printf("  [失败] 样本 %" PRIu32 " FAST 推理失败\n", s);
            failed = 1;
            break;
        }

        (void)tw_set_backend(&ctx_file, TW_BACKEND_SIMD);
        (void)tw_set_input_i8(&ctx_file, sample_in, (size_t)hdr.input_bytes);
        if (tw_run(&ctx_file) != TW_OK ||
            tw_get_output_i8(&ctx_file, out_simd, (size_t)hdr.output_bytes) != TW_OK) {
            printf("  [失败] 样本 %" PRIu32 " SIMD 推理失败\n", s);
            failed = 1;
            break;
        }

        /* 零拷贝 Flash 数组上下文：用 SIMD 跑一遍验证与文件加载完全一致 */
        (void)tw_set_backend(&ctx_rom, TW_BACKEND_SIMD);
        (void)tw_set_input_i8(&ctx_rom, sample_in, (size_t)hdr.input_bytes);
        if (tw_run(&ctx_rom) != TW_OK ||
            tw_get_output_i8(&ctx_rom, out_rom, (size_t)hdr.output_bytes) != TW_OK) {
            printf("  [失败] 样本 %" PRIu32 " ROM 零拷贝推理失败\n", s);
            failed = 1;
            break;
        }

        err_s = max_abs_diff_i8(out_scalar, sample_golden, (size_t)hdr.output_bytes);
        err_f = max_abs_diff_i8(out_fast, sample_golden, (size_t)hdr.output_bytes);
        err_v = max_abs_diff_i8(out_simd, sample_golden, (size_t)hdr.output_bytes);
        err_r = max_abs_diff_i8(out_rom, out_simd, (size_t)hdr.output_bytes);

        if (err_s > max_err_scalar) { max_err_scalar = err_s; }
        if (err_f > max_err_fast)   { max_err_fast   = err_f; }
        if (err_v > max_err_simd)   { max_err_simd   = err_v; }
        if (err_r > max_err_rom)    { max_err_rom    = err_r; }

        if (err_s != 0 || err_f != 0 || err_v != 0 || err_r != 0) {
            if (mismatch_samples < 5U) {
                printf("  [误差告警] 样本 #%" PRIu32 ": err(SCALAR)=%" PRId32
                       ", err(FAST)=%" PRId32 ", err(SIMD)=%" PRId32 ", err(ROM)=%" PRId32 "\n",
                       s, err_s, err_f, err_v, err_r);
            }
            mismatch_samples++;
        }

        pred = argmax_i8(out_simd, hdr.output_bytes);
        if (label >= 0 && (uint32_t)label < hdr.num_classes && pred < hdr.num_classes) {
            confusion[(uint32_t)label * hdr.num_classes + pred]++;
            if (pred == (uint32_t)label) {
                correct++;
            }
        }
    }

    fclose(fp);
    tw_model_unload(&model_rom);
    tw_model_unload(&model_file);

    acc_pct = (hdr.num_samples > 0U)
            ? (100.0 * (double)correct / (double)hdr.num_samples)
            : 0.0;

    printf("  黄金对拍: 样本总数=%" PRIu32 " | 最大绝对误差 SCALAR=%" PRId32
           ", FAST=%" PRId32 ", SIMD=%" PRId32 ", ROM零拷贝=%" PRId32 " -> %s\n",
           hdr.num_samples, max_err_scalar, max_err_fast, max_err_simd, max_err_rom,
           (mismatch_samples == 0U && !failed) ? "逐 bit 零误差 (PASS)" : "存在误差 (FAIL)");

    if (cfg->min_acc_pct > 0.0) {
        printf("  分类精度: Top-1 准确率 = %.2f%% (%" PRIu32 "/%" PRIu32 ") | 达标门槛 >= %.1f%% -> %s\n",
               acc_pct, correct, hdr.num_samples, cfg->min_acc_pct,
               (acc_pct >= cfg->min_acc_pct) ? "达标 (PASS)" : "未达标 (FAIL)");
        print_confusion_matrix(confusion, hdr.num_classes, cfg->class_labels);
        if (acc_pct < cfg->min_acc_pct) {
            failed = 1;
        }
    } else {
        printf("  单测图说明: 全 9 算子合成对拍模型（含极值边界样本），Argmax 一致率 = %.2f%%\n", acc_pct);
    }

    if (mismatch_samples > 0U) {
        failed = 1;
    }

    printf("\n");
    return failed;
}

int main(void) {
    static const char *const k_sensor_labels[4] = {
        "0:正常稳态", "1:缓变漂移", "2:高频振荡", "3:脉冲突刺"
    };

    static const model_eval_cfg_t k_models[3] = {
        {
            "模型 1：手写数字识别 2D 残差 CNN (digits_resnet)",
            "models/digits_resnet.twnn",
            "models/digits_test.bin",
            g_digits_resnet_model_data,
            DIGITS_RESNET_MODEL_SIZE,
            DIGITS_RESNET_ARENA_SIZE,
            NULL,
            95.0
        },
        {
            "模型 2：多通道传感器异常诊断 1D 深度可分离 CNN (sensor_anom)",
            "models/sensor_anom.twnn",
            "models/sensor_test.bin",
            g_sensor_anom_model_data,
            SENSOR_ANOM_MODEL_SIZE,
            SENSOR_ANOM_ARENA_SIZE,
            k_sensor_labels,
            95.0
        },
        {
            "模型 3：全 9 算子集成回归验证图 (unit_all_ops)",
            "models/unit_all_ops.twnn",
            "models/unit_all_ops_test.bin",
            g_unit_all_ops_model_data,
            UNIT_ALL_OPS_MODEL_SIZE,
            UNIT_ALL_OPS_ARENA_SIZE,
            NULL,
            0.0
        }
    };

    int total_err = 0;
    size_t i;

    printf("==========================================================================\n");
    printf("  【太微算核 / TaiWei-NN】端到端真实模型黄金对拍与精度评估套件\n");
    printf("  硬件 SIMD 状态: %s\n",
           tw_backend_has_simd() ? "已开启 (AVX2 / ARM NEON)" : "未开启 (SIMD 回退 FAST)");
    printf("==========================================================================\n\n");

    for (i = 0; i < sizeof(k_models) / sizeof(k_models[0]); ++i) {
        total_err |= evaluate_model(&k_models[i]);
    }

    printf("==========================================================================\n");
    if (total_err == 0) {
        printf("  全部 3 个模型端到端验证通过：与 Python 黄金仿真器最大绝对误差 = 0！\n");
    } else {
        printf("  端到端验证存在失败项，请检查上方详细输出！\n");
    }
    printf("==========================================================================\n");

    return (total_err == 0) ? 0 : 1;
}
