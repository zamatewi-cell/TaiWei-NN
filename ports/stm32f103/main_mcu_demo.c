/**
 * @file main_mcu_demo.c
 * @brief 【太微算核 / TaiWei-NN】STM32F103 (ARM Cortex-M3, 无 FPU) 裸机零 malloc 移植示例
 *
 * 目标硬件平台：
 *   - MCU   : STM32F103C8T6 (ARM Cortex-M3 @ 72 MHz, 无硬件 FPU)
 *   - Flash : 64 KB  -> 模型常量数组 g_sensor_anom_model_data 驻留 Flash (.rodata)，仅占 4,736 B (7.2%)
 *   - SRAM  : 20 KB  -> 静态激活池 s_arena 严格 1,280 B (6.25%, 相比朴素 3,296 B 压降 61.17%)
 *   - Heap  : 0 B    -> 编译宏定义 -DTW_NO_STDIO，全程零 malloc / 零 free / 零堆碎片
 *
 * 移植到 Keil MDK 5 / STM32CubeIDE / arm-none-eabi-gcc 仅需 4 步：
 *   1. 将 include/ 头文件、src/tw_crc32.c、src/tw_model.c、src/tw_runtime.c 及 src/ops/ 算子源文件加入工程；
 *   2. 在编译器预处理器宏中加入 TW_NO_STDIO 与 TW_MCU_TARGET（如 STM32F103xB），包含路径加入 include/ 与 models/；
 *   3. 替换下方【板级移植层 BSP】中的 3 个接口：
 *        - board_uart_puts()          -> 替换为 HAL_UART_Transmit(&huart1, ...) 或 USART1 轮询发送
 *        - board_dwt_init/timer_us()  -> 直接使用下方已写好的 Cortex-M3 DWT->CYCCNT 72MHz 寄存器实现
 *        - board_adc_sample_i8()      -> 替换为 4 通道 ADC+DMA 12-bit 采样转 INT8 缓冲
 *   4. 烧录运行：串口 115200 bps 实时输出 4 类传感器工况诊断结论与微秒级推理耗时。
 *
 * 宿主机编译验证（直接零警告编译并模拟 4 类工况闭环推理）：
 *   gcc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -Imodels ports/stm32f103/main_mcu_demo.c build/libtaiwei.a -o build/mcu_demo
 */

#ifdef _MSC_VER
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#endif

#include <stddef.h>
#include <stdint.h>

#include "taiwei.h"
#include "tw_format.h"
#include "tw_ops.h"

/* 将 .twnn 二进制模型以 const 字节数组形式直接固化到 MCU Flash (.rodata) */
#include "sensor_anom_model.h"

/* =========================================================================
 * 静态内存声明（全部位于 .bss/.rodata，零动态堆分配）
 * ========================================================================= */

#define MCU_SYSCLK_MHZ    72U
#define MCU_SEQ_LEN       64U
#define MCU_CHANNELS      4U
#define MCU_INPUT_LEN     (MCU_SEQ_LEN * MCU_CHANNELS) /* 256 字节 */

/* 16 字节对齐提示宏（兼容 Keil ARMCC / ARMCLANG / GCC / MSVC） */
#if defined(__GNUC__) || defined(__clang__)
#define TW_ALIGN16 __attribute__((aligned(16)))
#elif defined(_MSC_VER)
#define TW_ALIGN16 __declspec(align(16))
#else
#define TW_ALIGN16
#endif

/** 静态激活内存池：严格 1,280 字节（位于 STM32 20KB SRAM 中） */
static TW_ALIGN16 uint8_t s_arena[SENSOR_ANOM_ARENA_SIZE];

/** 静态只读模型句柄与运行时上下文（无堆分配） */
static tw_model_t   s_model;
static tw_ctx_t     s_ctx;
static tw_profile_t s_profile;

/* =========================================================================
 * 【板级移植层 BSP】仅需按实际 STM32 外设替换以下 3 组轻量接口
 * ========================================================================= */

#if defined(STM32F103xB) || defined(STM32F10X_MD) || defined(TW_MCU_TARGET)

/* ---- 真实 STM32F103 Cortex-M3 裸机寄存器地址（无需强制绑定特定 HAL 版本） ---- */
#define COREDEBUG_DEMCR   (*(volatile uint32_t *)(uintptr_t)0xE000EDFCUL)
#define DWT_CTRL          (*(volatile uint32_t *)(uintptr_t)0xE0001000UL)
#define DWT_CYCCNT        (*(volatile uint32_t *)(uintptr_t)0xE0001004UL)
#define DEMCR_TRCENA_BIT  (1UL << 24)
#define DWT_CYCCNTENA_BIT (1UL << 0)

/* 溢出安全 64 位周期累加状态（72MHz 下 32 位 CYCCNT 约 59.6 秒回绕一次） */
static uint32_t s_dwt_last_cyc = 0U;
static uint64_t s_dwt_total_cyc = 0U;

/** [移植接口 1/3] 初始化 Cortex-M3 DWT 硬件周期计数器 */
static void board_dwt_init(void) {
    COREDEBUG_DEMCR |= DEMCR_TRCENA_BIT;
    DWT_CYCCNT = 0U;
    DWT_CTRL |= DWT_CYCCNTENA_BIT;
    s_dwt_last_cyc = 0U;
    s_dwt_total_cyc = 0U;
}

/** [移植接口 1/3] 注入太微算核的微秒级计时回调（tw_set_timer_fn） */
static uint64_t board_timer_us(void *user_data) {
    uint32_t now = DWT_CYCCNT;
    uint32_t delta = now - s_dwt_last_cyc; /* 无符号减法自动处理 32 位回绕 */
    (void)user_data;
    s_dwt_last_cyc = now;
    s_dwt_total_cyc += (uint64_t)delta;
    return s_dwt_total_cyc / (uint64_t)MCU_SYSCLK_MHZ;
}

/** [移植接口 2/3] 串口字符串输出（示例为 USART1 寄存器轮询，可改为 HAL_UART_Transmit） */
static void board_uart_puts(const char *str) {
    /* STM32F103 USART1 基址 0x40013800: SR=+0x00 (TXE=bit7), DR=+0x04 */
    volatile uint32_t *const usart1_sr = (volatile uint32_t *)(uintptr_t)0x40013800UL;
    volatile uint32_t *const usart1_dr = (volatile uint32_t *)(uintptr_t)0x40013804UL;
    while (*str != '\0') {
        while (((*usart1_sr) & (1UL << 7)) == 0UL) {
            /* 等待发送数据寄存器空 (TXE) */
        }
        *usart1_dr = (uint32_t)(uint8_t)(*str);
        str++;
    }
}

/** [移植接口 3/3] 采集一帧 64x4 传感器数据并直接定点转换为 INT8（全程零 FPU 浮点！） */
static void board_adc_sample_i8(int8_t *dst_i8, size_t len, int32_t in_zp, uint32_t round_idx) {
    /* 实际工程中：读取 ADC1 DMA 4 通道 12-bit 采样缓冲 adc_dma_buf[64][4] (范围 0..4095)，
     * 通过纯整数运算将 [0, 4095] 映射到量化域：
     *   int32_t centered = (int32_t)adc_raw - 2048;        // [-2048, +2047] 对应 [-2.5V, +2.5V]
     *   int32_t q = (centered * 130) / 2048 + in_zp;       // 纯整数定标，零浮点
     *   dst_i8[i] = tw_clamp_i8(q, -128, 127);
     * 此处提供确定性定点占位波形，替换 DMA 缓冲读取即可上板实测。 */
    size_t i;
    (void)round_idx;
    for (i = 0U; i < len; ++i) {
        dst_i8[i] = tw_clamp_i8(in_zp, -128, 127);
    }
}

static void board_system_init(void) {
    /* 在真实 STM32 工程中依次调用：HAL_Init(); SystemClock_Config(); MX_USART1_UART_Init(); MX_ADC1_Init(); */
    board_dwt_init();
}

#define MCU_IS_BARE_METAL 1

#else /* 宿主机模拟构建模式（支持零警告编译验收） */

#include <stdio.h>

static void board_dwt_init(void) {
    /* 宿主机使用核心库内置高精度微秒计时器 tw_time_us() 模拟 DWT */
}

static uint64_t board_timer_us(void *user_data) {
    (void)user_data;
    return tw_time_us();
}

static void board_uart_puts(const char *str) {
    (void)fputs(str, stdout);
}

/* 宿主机模拟模式：用纯整数构造 4 种典型传感工况的定点 INT8 波形（全程零浮点！） */
static void board_adc_sample_i8(int8_t *dst_i8, size_t len, int32_t in_zp, uint32_t round_idx) {
    uint32_t mode = round_idx % 4U;
    uint32_t t, ch;
    (void)len;

    for (t = 0U; t < MCU_SEQ_LEN; ++t) {
        for (ch = 0U; ch < MCU_CHANNELS; ++ch) {
            int32_t base = ((int32_t)ch - 1) * 4;
            int32_t noise = (int32_t)((t * 37U + ch * 17U + round_idx * 13U) % 7U) - 3;
            int32_t val = base + noise;

            if (mode == 1U && ch == 0U && t >= 6U) {
                /* 缓变温漂：纯整数斜坡上升约 +55 量化级 (+1.05 物理量) */
                val += (int32_t)((t - 6U) * 58U / (MCU_SEQ_LEN - 6U));
            } else if (mode == 2U && ch == 2U && t >= 6U && t < 60U) {
                /* 高频振荡：纯整数方波/三角波近似高频振动 (+38 / -38 量化级) */
                int32_t phase = (int32_t)(t % 6U);
                static const int32_t k_wave[6] = {0, 34, 34, 0, -34, -34};
                val += k_wave[phase];
            } else if (mode == 3U && ch == 3U) {
                /* 脉冲突刺：在第 20 / 44 点注入窄脉冲尖峰 (+95 / -88 量化级) */
                if (t == 20U) { val += 95; }
                if (t == 44U) { val -= 88; }
            }
            dst_i8[t * MCU_CHANNELS + ch] = tw_clamp_i8(val + in_zp, -128, 127);
        }
    }
}

static void board_system_init(void) {
    board_dwt_init();
}

#define MCU_IS_BARE_METAL 0

#endif

/* =========================================================================
 * 纯整数极简日志输出（避免链接标准 printf 浮点库，节省约 8 KB Flash）
 * ========================================================================= */

static void uart_print_u32(uint32_t v) {
    char buf[16];
    int idx = 0;
    if (v == 0U) {
        board_uart_puts("0");
        return;
    }
    while (v > 0U && idx < 15) {
        buf[idx++] = (char)('0' + (v % 10U));
        v /= 10U;
    }
    while (idx > 0) {
        char ch[2];
        ch[0] = buf[--idx];
        ch[1] = '\0';
        board_uart_puts(ch);
    }
}

static void uart_print_hex32(uint32_t v) {
    static const char k_hex[] = "0123456789ABCDEF";
    char buf[11];
    int i;
    buf[0] = '0';
    buf[1] = 'x';
    for (i = 0; i < 8; ++i) {
        buf[2 + i] = k_hex[(v >> (unsigned)(28 - i * 4)) & 0x0FU];
    }
    buf[10] = '\0';
    board_uart_puts(buf);
}

/* =========================================================================
 * STM32F103 端侧零 malloc 推理主程序
 * ========================================================================= */

int main(void) {
    static const char *const k_fault_names[4] = {
        "正常稳态 (Normal)",
        "缓变漂移 (Drift)",
        "高频振荡 (Oscillation)",
        "脉冲突刺 (Spike)"
    };
    tw_status_t st;
    tw_mem_stats_t mem;
    const tw_tensor_desc_t *in_desc = NULL;
    int8_t *input_ptr;
    int8_t output_i8[4];
    uint32_t round_idx = 0U;
    const uint32_t max_rounds = MCU_IS_BARE_METAL ? 0U : 4U; /* 裸机无限循环，宿主机模拟 4 轮 */

    board_system_init();

    board_uart_puts("========================================================\r\n");
    board_uart_puts("  【太微算核 / TaiWei-NN】STM32F103 零 malloc 移植示例\r\n");
    board_uart_puts("========================================================\r\n");

    /* 1. 零拷贝加载 Flash ROM 中的模型数组（自动执行魔数 + IEEE CRC32 防篡改校验） */
    st = tw_model_load_buffer(&s_model, g_sensor_anom_model_data, SENSOR_ANOM_MODEL_SIZE);
    if (st != TW_OK) {
        board_uart_puts("[错误] Flash 模型校验失败: ");
        board_uart_puts(tw_status_str(st));
        board_uart_puts("\r\n");
        return 1;
    }

    (void)tw_model_get_mem_stats(&s_model, &mem);
    board_uart_puts("模型加载成功 | CRC32=");
    uart_print_hex32(s_model.header->crc32);
    board_uart_puts(" | Flash=");
    uart_print_u32(mem.model_bytes);
    board_uart_puts(" B | Arena=");
    uart_print_u32(mem.arena_bytes);
    board_uart_puts(" B (朴素 ");
    uart_print_u32(mem.naive_arena_bytes);
    board_uart_puts(" B)\r\n");

    /* 2. 使用静态 SRAM 数组初始化运行时（传 scratch=NULL 实现零额外内存占用） */
    st = tw_runtime_init(&s_ctx, &s_model, s_arena, sizeof(s_arena), NULL, 0U);
    if (st != TW_OK) {
        board_uart_puts("[错误] 静态 Arena 初始化失败: ");
        board_uart_puts(tw_status_str(st));
        board_uart_puts("\r\n");
        return 1;
    }

    /* 3. MCU 裸机固定使用纯标量后端，并注入硬件 DWT 微秒计时器 + 逐层 Profiler */
    (void)tw_set_backend(&s_ctx, TW_BACKEND_SCALAR);
    tw_set_timer_fn(&s_ctx, board_timer_us, NULL);
    tw_profile_reset(&s_profile);
    tw_set_profile(&s_ctx, &s_profile);

    input_ptr = tw_get_input_ptr(&s_ctx, &in_desc);
    if (input_ptr == NULL || in_desc == NULL || (size_t)in_desc->byte_size != MCU_INPUT_LEN) {
        board_uart_puts("[错误] 模型输入张量维度与传感器窗口不匹配\r\n");
        return 1;
    }

    /* 4. 实时采集 -> 纯整数零浮点推理 -> 告警输出主循环 */
    while (max_rounds == 0U || round_idx < max_rounds) {
        uint32_t c;
        uint32_t best_cls = 0U;
        int8_t best_val = -128;
        uint32_t conf_pct;

        /* 直接将定点采样写入 Arena 输入槽，避免额外中间缓冲拷贝 */
        board_adc_sample_i8(input_ptr, MCU_INPUT_LEN, in_desc->zero_point, round_idx);

        /* 纯整数前向推理（全程零 malloc、零 FPU 浮点指令） */
        st = tw_run(&s_ctx);
        if (st != TW_OK) {
            board_uart_puts("[错误] 推理执行失败\r\n");
            return 1;
        }

        (void)tw_get_output_i8(&s_ctx, output_i8, 4U);

        /* Softmax 输出已定标为 scale=1/256, zp=-128，纯整数换算百分比置信度 */
        for (c = 0U; c < 4U; ++c) {
            if (output_i8[c] > best_val) {
                best_val = output_i8[c];
                best_cls = c;
            }
        }
        conf_pct = (uint32_t)(((int32_t)best_val + 128) * 100 / 256);

        board_uart_puts("[帧 #");
        uart_print_u32(round_idx + 1U);
        board_uart_puts("] 诊断=");
        board_uart_puts(k_fault_names[best_cls]);
        board_uart_puts(" | 置信度=");
        uart_print_u32(conf_pct);
        board_uart_puts("% | 耗时=");
        uart_print_u32((uint32_t)s_ctx.last_run_us);
        board_uart_puts(" us\r\n");

        round_idx++;
    }

    board_uart_puts("========================================================\r\n");
    board_uart_puts("  STM32F103 零 malloc 纯整数推理闭环运行完毕。\r\n");
    board_uart_puts("========================================================\r\n");
    return 0;
}
