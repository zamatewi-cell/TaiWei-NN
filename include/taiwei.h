/**
 * @file taiwei.h
 * @brief 【太微算核 / TaiWei-NN】统一公开编程接口（纯 C99 零第三方依赖）
 *
 * 本头文件面向应用层开发者、端侧 MCU 移植层及基准测试程序提供完整推理 API。
 * 核心特性：
 *   1. 运行期全程零 malloc：tw_runtime_init / tw_run 仅使用外部传入的静态 arena_buf 与 scratch_buf；
 *   2. 零拷贝模型加载：tw_model_load_buffer 直接原地解析 Flash/ROM 常量数组，tw_model_load_file
 *      在 POSIX 下使用 mmap 零拷贝映射，并自动执行魔数、版本、CRC32 与图边界完整校验；
 *   3. 三档计算后端热切换：TW_BACKEND_SCALAR / TW_BACKEND_FAST / TW_BACKEND_SIMD，
 *      保证三档后端输出逐 bit 100% 一致；
 *   4. 零开销可选逐层微秒级 Profiler 与静态 Arena 内存压缩统计查询。
 */

#ifndef TAIWEI_TAIWEI_H
#define TAIWEI_TAIWEI_H

#include <stddef.h>
#include <stdint.h>

#include "tw_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/** 单次 Profiler 支持记录的最大算子层数 */
#define TW_MAX_PROFILE_OPS  128U

/* =========================================================================
 * 状态码与计算后端枚举
 * ========================================================================= */

/** 统一返回状态码 */
typedef enum {
    TW_OK                   = 0,   /**< 执行成功 */
    TW_ERR_NULL_PTR         = -1,  /**< 传入了非法的空指针参数 */
    TW_ERR_INVALID_ARG      = -2,  /**< 参数取值非法或长度不匹配 */
    TW_ERR_INVALID_MAGIC    = -3,  /**< 模型魔数不是 "TWNN" */
    TW_ERR_UNSUPPORTED_VER  = -4,  /**< 不支持的模型格式版本 */
    TW_ERR_CRC_MISMATCH     = -5,  /**< IEEE CRC32 校验失败（模型损坏或被篡改） */
    TW_ERR_TRUNCATED        = -6,  /**< 模型缓冲区截断或表段偏移越界 */
    TW_ERR_INVALID_GRAPH    = -7,  /**< 计算图描述不合法（张量越界、类型错误或 Arena 越界） */
    TW_ERR_ARENA_TOO_SMALL  = -8,  /**< 调用者提供的静态 Arena 容量小于模型所需最小值 */
    TW_ERR_UNSUPPORTED_OP   = -9,  /**< 模型包含未实现的算子类型 */
    TW_ERR_IO               = -10, /**< 模型文件打开、读取或映射失败 */
    TW_ERR_NO_MEM           = -11, /**< 文件加载时宿主机内存分配失败（仅 tw_model_load_file 可能返回） */
    TW_ERR_INTERNAL         = -12  /**< 内部运行时异常 */
} tw_status_t;

/** 计算加速后端档位（三档输出严格逐 bit 一致） */
typedef enum {
    TW_BACKEND_SCALAR = 0, /**< 纯 C99 标量参考实现（适用于任意 MCU） */
    TW_BACKEND_FAST   = 1, /**< 分块 im2col + 4x4 寄存器分块 GEMM / 循环展开 */
    TW_BACKEND_SIMD   = 2  /**< 硬件 SIMD 向量加速（AVX2 / ARM NEON，无硬件支持时回退 FAST） */
} tw_backend_t;

/* =========================================================================
 * 性能分析器、内存统计、模型与运行时核心结构体
 * ========================================================================= */

/** 用户可注入的高精度微秒计时回调原型（例如 STM32 DWT->CYCCNT） */
typedef uint64_t (*tw_timer_us_fn)(void *user_data);

/** 单层算子耗时与算力统计项 */
typedef struct tw_op_profile {
    uint16_t op_idx;      /**< 算子在拓扑表中的序号 */
    uint16_t op_type;     /**< 算子类型（tw_op_type_t） */
    uint32_t reserved;    /**< 对齐填充 */
    uint64_t time_us;     /**< 累计耗时（微秒） */
    uint64_t call_count;  /**< 累计执行次数 */
    uint64_t macs;        /**< 单次执行的理论乘加运算次数（MACs） */
} tw_op_profile_t;

/** 逐层性能分析器对象（由调用者在栈或静态区分配，挂接到 tw_ctx_t，全程零 malloc） */
typedef struct tw_profile {
    uint32_t        num_ops;                    /**< 当前记录的有效算子层数 */
    uint32_t        total_runs;                 /**< 累计完整推理次数 */
    uint64_t        total_us;                   /**< 累计推理总耗时（微秒） */
    tw_op_profile_t ops[TW_MAX_PROFILE_OPS];    /**< 逐层统计数组 */
} tw_profile_t;

/** 静态内存复用压缩统计信息 */
typedef struct tw_mem_stats {
    uint32_t model_bytes;       /**< .twnn 二进制总字节数 */
    uint32_t weight_bytes;      /**< 常量权重池字节数 */
    uint32_t arena_bytes;       /**< 静态内存规划器复用后的最小 Arena 字节数 */
    uint32_t naive_arena_bytes; /**< 未复用时所有动态激活张量大小之和 */
    uint32_t saved_bytes;       /**< 节省的 SRAM 字节数 */
    float    reduction_ratio;   /**< 内存压缩比（0.0 ~ 1.0，例如 0.50 表示节省 50%） */
} tw_mem_stats_t;

/** 已解析并完成完整性校验的只读模型对象（可在多个推理上下文间共享） */
typedef struct tw_model {
    const uint8_t           *raw_data;         /**< 原始 .twnn 二进制首地址 */
    size_t                   raw_size;         /**< 原始数据总字节数 */
    const tw_model_header_t *header;           /**< 模型头指针 */
    const tw_tensor_desc_t  *tensors;          /**< 张量描述符表首指针 */
    const tw_op_desc_t      *ops;              /**< 算子描述符表首指针 */
    const uint8_t           *param_pool;       /**< 算子参数池首指针 */
    size_t                   param_pool_size;  /**< 算子参数池可用字节数 */
    const uint8_t           *weight_pool;      /**< 常量权重池首指针 */
    size_t                   weight_pool_size; /**< 常量权重池可用字节数 */
    int                      ownership;        /**< 0=外部零拷贝缓冲(ROM/Flash), 1=堆分配, 2=POSIX mmap */
} tw_model_t;

/** 静态内存运行时上下文（轻量结构体，适合 MCU 栈或静态区分配） */
typedef struct tw_ctx {
    const tw_model_t *model;       /**< 绑定的已校验模型对象 */
    uint8_t          *arena_buf;   /**< 静态激活内存池（容量须 >= header->arena_size） */
    size_t            arena_cap;   /**< Arena 缓冲区容量（字节） */
    uint8_t          *scratch_buf; /**< 可选静态临时工作区（供 im2col/GEMM 分块使用，可为 NULL） */
    size_t            scratch_cap; /**< Scratch 缓冲区容量（字节） */
    tw_backend_t      backend;     /**< 当前激活的计算加速后端 */
    tw_profile_t     *profile;     /**< 可选逐层性能分析器（NULL 表示关闭以消除计时开销） */
    tw_timer_us_fn    timer_fn;    /**< 可选自定义微秒计时器回调（NULL 时使用默认平台实现） */
    void             *timer_user;  /**< 自定义计时器回调用户指针 */
    uint64_t          last_run_us; /**< 最近一次 tw_run 端到端耗时（微秒） */
} tw_ctx_t;

/* =========================================================================
 * 基础辅助、校验与平台查询接口
 * ========================================================================= */

/** 将状态码转为可读中文描述字符串 */
const char *tw_status_str(tw_status_t status);

/** 将算子类型枚举转为简洁名称字符串（如 "CONV2D"） */
const char *tw_op_type_name(uint16_t op_type);

/** 将后端枚举转为名称字符串（"SCALAR" / "FAST" / "SIMD"） */
const char *tw_backend_name(tw_backend_t backend);

/** 查询当前编译产物是否包含真实硬件 SIMD（AVX2 或 ARM NEON），1=是，0=否 */
int tw_backend_has_simd(void);

/** 计算 IEEE 802.3 CRC32 校验和（多项式 0xEDB88320，与 zlib.crc32 完全一致） */
uint32_t tw_crc32(const void *data, size_t len);

/** 获取当前平台单调递增微秒时间戳（Windows QPC / POSIX clock_gettime / 裸机返回 0） */
uint64_t tw_time_us(void);

/* =========================================================================
 * 模型加载、卸载与元数据查询接口
 * ========================================================================= */

/**
 * @brief 从内存缓冲区零拷贝加载并严格校验 .twnn 模型（全程零 malloc）
 *
 * 适用于嵌入式 Flash/ROM 常量数组（如 xxx_model.h）或用户预读内存块。
 * 注意：buf 指向的内存必须在 model 使用期间保持有效且不可修改。
 */
tw_status_t tw_model_load_buffer(tw_model_t *model, const void *buf, size_t size);

#ifndef TW_NO_STDIO
/**
 * @brief 从文件系统加载并严格校验 .twnn 模型
 *
 * POSIX 平台优先采用只读 mmap 零拷贝映射；Windows 平台通过标准 C 文件接口加载。
 * 使用完毕后须调用 tw_model_unload 释放文件映射或缓冲区。
 */
tw_status_t tw_model_load_file(tw_model_t *model, const char *path);
#endif

/** 卸载模型并释放其内部持有的资源（对 tw_model_load_buffer 加载的模型仅清零结构体） */
void tw_model_unload(tw_model_t *model);

/** 读取模型的静态内存复用压缩统计信息 */
tw_status_t tw_model_get_mem_stats(const tw_model_t *model, tw_mem_stats_t *stats);

/** 安全查询指定索引的张量描述符指针（越界返回 NULL） */
const tw_tensor_desc_t *tw_model_get_tensor_desc(const tw_model_t *model, uint16_t tensor_idx);

/* =========================================================================
 * 运行时初始化、配置与执行接口（全程严格零 malloc）
 * ========================================================================= */

/**
 * @brief 初始化静态内存推理上下文（全程零 malloc）
 *
 * @param ctx         待初始化的上下文结构体指针
 * @param model       已通过 tw_model_load_* 校验成功的模型指针
 * @param arena_buf   外部静态激活缓冲区（建议 16 字节对齐），不可为 NULL（除非 arena_size==0）
 * @param arena_cap   arena_buf 容量（字节），必须 >= model->header->arena_size
 * @param scratch_buf 可选静态临时工作区（供 FAST/SIMD 后端 im2col 分块），允许传 NULL
 * @param scratch_cap scratch_buf 容量（字节）
 */
tw_status_t tw_runtime_init(
    tw_ctx_t         *ctx,
    const tw_model_t *model,
    uint8_t          *arena_buf,
    size_t            arena_cap,
    uint8_t          *scratch_buf,
    size_t            scratch_cap);

/** 切换计算后端（可在同一上下文上多次切换以做三档加速对比） */
tw_status_t tw_set_backend(tw_ctx_t *ctx, tw_backend_t backend);

/** 查询当前上下文激活的计算后端 */
tw_backend_t tw_get_backend(const tw_ctx_t *ctx);

/** 绑定或解绑逐层性能分析器（传 NULL 表示关闭性能剖析） */
void tw_set_profile(tw_ctx_t *ctx, tw_profile_t *profile);

/** 清零性能分析器累计数据 */
void tw_profile_reset(tw_profile_t *profile);

/** 注入自定义高精度微秒计时器（裸机 MCU 移植时接入 DWT/TIM 计数器） */
void tw_set_timer_fn(tw_ctx_t *ctx, tw_timer_us_fn fn, void *user_data);

/* =========================================================================
 * 张量数据访问与端到端推理接口
 * ========================================================================= */

/** 获取 ARENA 动态张量的可写指针（若张量越界或属于只读 CONST 权重，返回 NULL） */
void *tw_get_tensor_data(const tw_ctx_t *ctx, uint16_t tensor_idx);

/** 获取任意张量（含 ARENA 与 CONST 权重）的只读指针（越界返回 NULL） */
const void *tw_get_tensor_const_data(const tw_ctx_t *ctx, uint16_t tensor_idx);

/** 直接获取主输入 INT8 张量可写首地址，可选通过 out_desc 返回其描述符 */
int8_t *tw_get_input_ptr(const tw_ctx_t *ctx, const tw_tensor_desc_t **out_desc);

/** 直接获取主输出 INT8 张量只读首地址，可选通过 out_desc 返回其描述符 */
const int8_t *tw_get_output_ptr(const tw_ctx_t *ctx, const tw_tensor_desc_t **out_desc);

/** 将外部 INT8 数据安全拷贝写入模型主输入张量 */
tw_status_t tw_set_input_i8(tw_ctx_t *ctx, const int8_t *data, size_t len);

/** 将模型主输出 INT8 张量安全拷贝读出至外部缓冲 */
tw_status_t tw_get_output_i8(const tw_ctx_t *ctx, int8_t *out, size_t len);

/** 边界辅助函数：按主输入张量 scale/zero_point 将外部浮点样本量化写入主输入 INT8 缓冲 */
tw_status_t tw_quantize_input_f32(tw_ctx_t *ctx, const float *src, size_t count);

/** 边界辅助函数：按主输出张量 scale/zero_point 将主输出 INT8 结果反量化为浮点 */
tw_status_t tw_dequantize_output_f32(const tw_ctx_t *ctx, float *dst, size_t count);

/** 执行一次完整端到端前向推理（零动态内存分配） */
tw_status_t tw_run(tw_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* TAIWEI_TAIWEI_H */
