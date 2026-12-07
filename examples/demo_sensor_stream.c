/**
 * @file demo_sensor_stream.c
 * @brief 【太微算核 / TaiWei-NN】端侧 AIoT 多通道传感器实时流式故障诊断演示
 *
 * 应用背景：
 *   面向智能座舱微环境监测与智慧育苗架边缘终端，对 4 通道连续传感器流
 *   （CH0 温度 / CH1 湿度CO2 / CH2 振动加速度 / CH3 气体电流）以 64 点滑动窗口
 *   执行实时端侧 INT8 推理诊断，自动识别 4 种典型工况：
 *     - 0: 正常稳态 (Normal)
 *     - 1: 缓变漂移 (Drift)       —— 传感器零点温漂/老化
 *     - 2: 高频振荡 (Oscillation) —— 机械共振/电磁干扰
 *     - 3: 脉冲突刺 (Spike)       —— 瞬态冲击/线束接触不良
 *
 * 工程亮点：
 *   1. 全程零 malloc：直接零拷贝加载 Flash ROM 常量数组 sensor_anom_model.h；
 *   2. 极小静态内存：激活池 s_arena 严格仅占 SENSOR_ANOM_ARENA_SIZE (1280 字节)；
 *   3. 纯整数推理热路径 + 边界浮点采样量化与 Softmax 置信度输出 + 实时微秒延迟统计。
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
#include <string.h>

#include "taiwei.h"
#include "tw_format.h"
#include "tw_ops.h"
#include "sensor_anom_model.h"

#define STREAM_SEQ_LEN    64U
#define STREAM_CHANNELS   4U
#define STREAM_WINDOW_LEN (STREAM_SEQ_LEN * STREAM_CHANNELS)
#define STREAM_NUM_FRAMES 20U

/* 严格按模型最小静态内存需求分配 SRAM（1280 字节 Arena + 2048 字节可选 Scratch） */
static uint8_t s_arena[SENSOR_ANOM_ARENA_SIZE];
static uint8_t s_scratch[2048];

/* 确定性伪随机数与中心极限近似高斯噪声（零 <math.h> 依赖） */
static uint32_t s_rng = 0x20260409U;

static float rng_uniform_01(void) {
    uint32_t x = s_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s_rng = x;
    return (float)(x & 0x00FFFFFFU) / 16777216.0f;
}

static float rng_gaussian(float std_dev) {
    /* 6 路均匀分布之和近似标准正态分布（方差 = 6 * 1/12 = 0.5，乘 sqrt(2) ≈ 1.41421356） */
    float sum = 0.0f;
    int i;
    for (i = 0; i < 6; ++i) {
        sum += rng_uniform_01();
    }
    return (sum - 3.0f) * 1.41421356f * std_dev;
}

/* 零 libm 依赖的精确 sin(2 * pi * turns)（基于 7 阶泰勒多项式，误差 < 1e-4） */
static float approx_sin_2pi(float turns) {
    const float pi = 3.1415926535f;
    int k;
    float frac, x, x2;

    /* 规约到 [-0.5, 0.5) */
    k = (int)turns;
    frac = turns - (float)k;
    if (frac >= 0.5f) {
        frac -= 1.0f;
    } else if (frac < -0.5f) {
        frac += 1.0f;
    }

    /* 利用 sin(pi - x) = sin(x) 进一步折叠到 [-0.25, 0.25] 确保多项式极高精度 */
    if (frac > 0.25f) {
        frac = 0.5f - frac;
    } else if (frac < -0.25f) {
        frac = -0.5f - frac;
    }

    x = frac * (2.0f * pi);
    x2 = x * x;
    return x * (1.0f - x2 * (0.16666667f - x2 * (0.00833333f - x2 * 0.00019841f)));
}

static float clamp_f32(float v, float lo, float hi) {
    if (v < lo) { return lo; }
    if (v > hi) { return hi; }
    return v;
}

/**
 * @brief 生成一帧 64x4 物理传感器采样窗口（布局 NHWC: [1, 1, 64, 4]）
 *
 * @param fault_mode 0=正常稳态, 1=缓变漂移, 2=高频振荡, 3=脉冲突刺
 * @param frame_idx  帧序号（用于模拟连续演进的相位与工况变化）
 * @param out_win    输出 256 个浮点采样值（ADC 归一化量程 [-2.5, 2.5]）
 */
static void sample_sensor_window(int fault_mode, uint32_t frame_idx, float out_win[STREAM_WINDOW_LEN]) {
    uint32_t t, ch;
    float base[STREAM_CHANNELS];
    float low_freq[STREAM_CHANNELS];
    float low_amp[STREAM_CHANNELS];
    float phase[STREAM_CHANNELS];

    for (ch = 0U; ch < STREAM_CHANNELS; ++ch) {
        base[ch]     = -0.14f + 0.09f * (float)ch + 0.06f * (rng_uniform_01() - 0.5f);
        low_freq[ch] = 0.45f + 0.15f * (float)ch;
        low_amp[ch]  = 0.03f + 0.01f * (float)ch;
        phase[ch]    = 0.23f * (float)(frame_idx + ch);
    }

    /* 1. 构造 4 通道正常背景信号：基线 + 低频环境微波动 + 测量噪声 */
    for (t = 0U; t < STREAM_SEQ_LEN; ++t) {
        float tau = (float)t / (float)(STREAM_SEQ_LEN - 1U);
        for (ch = 0U; ch < STREAM_CHANNELS; ++ch) {
            float v = base[ch]
                    + low_amp[ch] * approx_sin_2pi(low_freq[ch] * tau + phase[ch])
                    + rng_gaussian(0.055f);
            out_win[t * STREAM_CHANNELS + ch] = v;
        }
    }

    /* 2. 按场景脚本注入典型工业/座舱物理故障 */
    if (fault_mode == 1) {
        /* 缓变漂移：温度通道(CH0) 出现持续单调温漂，偶数帧同步叠加湿度通道(CH1) 负漂 */
        uint32_t t0 = 4U + (frame_idx % 8U);
        float amp0 = 0.95f + 0.10f * (float)(frame_idx % 3U);
        for (t = t0; t < STREAM_SEQ_LEN; ++t) {
            float progress = (float)(t - t0) / (float)(STREAM_SEQ_LEN - t0);
            out_win[t * STREAM_CHANNELS + 0U] += amp0 * progress;
            if ((frame_idx & 1U) == 0U) {
                out_win[t * STREAM_CHANNELS + 1U] -= 0.78f * progress * progress;
            }
        }
    } else if (fault_mode == 2) {
        /* 高频振荡：振动加速度通道(CH2) 叠加 10~14Hz 调幅机械共振波 */
        float freq = 10.5f + 1.2f * (float)(frame_idx % 4U);
        float amp  = 0.68f + 0.05f * (float)(frame_idx % 3U);
        for (t = 6U; t < STREAM_SEQ_LEN - 4U; ++t) {
            float tau = (float)t / (float)(STREAM_SEQ_LEN - 1U);
            float env = 0.65f + 0.35f * approx_sin_2pi(0.5f * tau);
            out_win[t * STREAM_CHANNELS + 2U] += env * amp * approx_sin_2pi(freq * tau + 0.13f * (float)frame_idx);
        }
    } else if (fault_mode == 3) {
        /* 脉冲突刺：气体/供电电流通道(CH3) 发生 2 处瞬态接触不良窄脉冲尖刺 */
        uint32_t p1 = 14U + (frame_idx % 7U) * 2U;
        uint32_t p2 = 42U + (frame_idx % 5U) * 2U;
        out_win[p1 * STREAM_CHANNELS + 3U] += 1.85f;
        out_win[(p1 + 1U) * STREAM_CHANNELS + 3U] -= 0.42f;
        out_win[p2 * STREAM_CHANNELS + 3U] -= 1.65f;
    }

    /* 3. ADC 有效量程限幅 [-2.5, 2.5] */
    for (t = 0U; t < STREAM_WINDOW_LEN; ++t) {
        out_win[t] = clamp_f32(out_win[t], -2.5f, 2.5f);
    }
}

int main(void) {
    static const char *const k_class_names[4] = {
        "正常稳态", "缓变漂移", "高频振荡", "脉冲突刺"
    };
    static const char *const k_alert_tags[4] = {
        "[正常] 运行平稳",
        "[预警] 传感器温漂校准提示",
        "[告警] 异常高频共振干扰",
        "[紧急] 瞬态突刺/线束松动"
    };
    /* 连续 20 帧工况演进脚本：正常 -> 漂移 -> 振荡 -> 突刺 -> 恢复正常 */
    static const int k_scenario[STREAM_NUM_FRAMES] = {
        0, 0, 0, 0,
        1, 1, 1, 1,
        2, 2, 2, 2,
        3, 3, 3, 3,
        0, 0, 0, 0
    };

    tw_model_t model;
    tw_ctx_t ctx;
    tw_mem_stats_t stats;
    tw_status_t st;
    float window_f32[STREAM_WINDOW_LEN];
    float probs_f32[4];
    uint32_t f, c;
    uint32_t hits = 0U;
    uint64_t total_us = 0U;
    uint64_t min_us = UINT64_MAX;
    uint64_t max_us = 0U;
    const uint32_t repeat_for_timing = 50U; /* 单帧极快(<20us)，额外重复采样均值提高时间分辨率 */

    printf("==================================================================================\n");
    printf("  【太微算核 / TaiWei-NN】边缘端 AIoT 4 通道传感流实时故障诊断演示\n");
    printf("  监测通道: CH0=温度 | CH1=湿度/CO2 | CH2=振动加速度 | CH3=气体/供电电流\n");
    printf("==================================================================================\n");

    /* 1. 零拷贝直接从 Flash ROM 常量数组加载模型（全程零文件 I/O，零 malloc） */
    st = tw_model_load_buffer(&model, g_sensor_anom_model_data, SENSOR_ANOM_MODEL_SIZE);
    if (st != TW_OK) {
        printf("[错误] Flash 数组零拷贝加载失败: %s\n", tw_status_str(st));
        return 1;
    }

    (void)tw_model_get_mem_stats(&model, &stats);
    st = tw_runtime_init(&ctx, &model, s_arena, sizeof(s_arena), s_scratch, sizeof(s_scratch));
    if (st != TW_OK) {
        printf("[错误] 静态运行时初始化失败: %s\n", tw_status_str(st));
        tw_model_unload(&model);
        return 1;
    }

    printf("模型加载方式: Flash ROM 零拷贝 (tw_model_load_buffer), CRC32=0x%08" PRIX32 "\n",
           model.header->crc32);
    printf("资源占用实况: Flash=%" PRIu32 " B (%.2f KB) | 静态 Arena=%" PRIu32 " B (朴素 %" PRIu32 " B, 节省 %.1f%%)\n",
           stats.model_bytes, (double)stats.model_bytes / 1024.0,
           stats.arena_bytes, stats.naive_arena_bytes, (double)stats.reduction_ratio * 100.0);
    printf("激活计算后端: %s (硬件 SIMD=%s)\n\n",
           tw_backend_name(tw_get_backend(&ctx)),
           tw_backend_has_simd() ? "已启用" : "未启用");

    printf("%-6s | %-6s | %-10s | %-10s | %-7s | %-25s | %-9s | %s\n",
           "帧号", "时间(s)", "真实工况", "诊断结果", "置信度", "4类概率[正/漂/振/刺]", "耗时(us)", "告警动作");
    printf("-------+--------+------------+------------+---------+---------------------------+-----------+----------------------\n");

    for (f = 0U; f < STREAM_NUM_FRAMES; ++f) {
        int gt = k_scenario[f];
        int pred = 0;
        float best_prob = -1.0f;
        uint64_t t0, t1, frame_us;
        uint32_t r;

        sample_sensor_window(gt, f, window_f32);

        /* 完整端到端流程：浮点传感量化 -> INT8 推理 -> 概率反量化 */
        t0 = tw_time_us();
        for (r = 0U; r < repeat_for_timing; ++r) {
            st = tw_quantize_input_f32(&ctx, window_f32, STREAM_WINDOW_LEN);
            if (st != TW_OK) { break; }
            st = tw_run(&ctx);
            if (st != TW_OK) { break; }
            st = tw_dequantize_output_f32(&ctx, probs_f32, 4U);
            if (st != TW_OK) { break; }
        }
        t1 = tw_time_us();
        if (st != TW_OK) {
            printf("[错误] 第 %" PRIu32 " 帧推理异常: %s\n", f + 1U, tw_status_str(st));
            tw_model_unload(&model);
            return 1;
        }

        frame_us = (t1 > t0) ? (t1 - t0) : 1U;
        total_us += frame_us;
        if (frame_us < min_us) { min_us = frame_us; }
        if (frame_us > max_us) { max_us = frame_us; }

        for (c = 0U; c < 4U; ++c) {
            if (probs_f32[c] > best_prob) {
                best_prob = probs_f32[c];
                pred = (int)c;
            }
        }
        if (pred == gt) {
            hits++;
        }

        printf("#%02" PRIu32 "    | %5.2fs | %-10s | %-10s | %6.1f%% | [%4.2f/%4.2f/%4.2f/%4.2f] | %9.2f | %s\n",
               f + 1U,
               (double)(f + 1U) * 0.64,
               k_class_names[gt],
               k_class_names[pred],
               (double)best_prob * 100.0,
               (double)probs_f32[0], (double)probs_f32[1],
               (double)probs_f32[2], (double)probs_f32[3],
               (double)frame_us / (double)repeat_for_timing,
               k_alert_tags[pred]);
    }

    {
        double avg_frame_us = (double)total_us / (double)(STREAM_NUM_FRAMES * repeat_for_timing);
        double min_frame_us = (double)min_us / (double)repeat_for_timing;
        double max_frame_us = (double)max_us / (double)repeat_for_timing;
        double max_fps = (avg_frame_us > 0.0) ? (1000000.0 / avg_frame_us) : 0.0;

        printf("-------+--------+------------+------------+---------+---------------------------+-----------+----------------------\n");
        printf("\n【实时流式诊断统计报告】\n");
        printf("  连续诊断帧数  : %" PRIu32 " 帧（覆盖正常->漂移->振荡->突刺->恢复全周期）\n", STREAM_NUM_FRAMES);
        printf("  实时流命中率  : %" PRIu32 "/%" PRIu32 " (%.1f%%)\n",
               hits, STREAM_NUM_FRAMES, 100.0 * (double)hits / (double)STREAM_NUM_FRAMES);
        printf("  单帧端到端延迟: 均值 %.2f us | 最小 %.2f us | 最大 %.2f us（含浮点量化+推理+反量化）\n",
               avg_frame_us, min_frame_us, max_frame_us);
        printf("  理论峰值吞吐  : %.1f 帧/秒 (FPS)\n", max_fps);
        printf("  静态 SRAM 占用: 仅 %u 字节激活池 (零 malloc / 零堆碎片)\n",
               (unsigned)sizeof(s_arena));
        printf("==================================================================================\n");
    }

    tw_model_unload(&model);
    return (hits >= 18U) ? 0 : 1;
}
