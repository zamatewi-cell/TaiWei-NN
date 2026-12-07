/**
 * @file tw_format.h
 * @brief 【太微算核 / TaiWei-NN】二进制模型格式 (.twnn) 契约定义
 *
 * 本头文件定义 .twnn 扁平化二进制模型的全部磁盘/ROM 结构体、常量与枚举。
 * 设计原则：
 *   1. 纯 C99，零第三方依赖；
 *   2. 严格小端序（Little-Endian），全定宽整型，无未定义编译器填充字节；
 *   3. 支持 Flash/ROM 原地零拷贝只读解析（XIP）与 POSIX mmap 零拷贝映射；
 *   4. 所有结构体均通过编译期断言严格锁死字节大小，确保 C 引擎与 Python 编译器逐字节对齐。
 *
 * .twnn 文件二进制布局（所有表段建议 16 字节对齐）：
 *   +--------------------------------------------------------+ 0x00
 *   | tw_model_header_t (固定 64 字节，含 magic 与 CRC32)    |
 *   +--------------------------------------------------------+ tensor_table_offset (默认 64)
 *   | tw_tensor_desc_t[num_tensors] (每项 48 字节)           |
 *   +--------------------------------------------------------+ op_table_offset
 *   | tw_op_desc_t[num_ops] (每项 32 字节)                   |
 *   +--------------------------------------------------------+ param_pool_offset
 *   | 算子私有参数池 (param_pool，按算子 param_offset 索引)   |
 *   +--------------------------------------------------------+ weight_pool_offset
 *   | 常量权重/偏置/重缩放参数池 (weight_pool)                |
 *   +--------------------------------------------------------+ total_size
 *
 * CRC32 校验区间：[64, total_size)，采用 IEEE 802.3 标准（多项式 0xEDB88320），
 * 与 Python 标准库 zlib.crc32(payload) & 0xFFFFFFFF 完全一致。
 */

#ifndef TAIWEI_TW_FORMAT_H
#define TAIWEI_TW_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * C99 兼容的编译期静态断言宏（无 _Static_assert 依赖，文件作用域零警告）
 * ========================================================================= */
#define TW_STATIC_ASSERT_JOIN_(a, b) a##b
#define TW_STATIC_ASSERT_JOIN(a, b)  TW_STATIC_ASSERT_JOIN_(a, b)
#define TW_STATIC_ASSERT(cond, tag) \
    typedef char TW_STATIC_ASSERT_JOIN(tw_static_assert_##tag##_, __LINE__)[(cond) ? 1 : -1]

/* =========================================================================
 * 模型格式核心常量
 * ========================================================================= */

/** 文件魔数：小端字节序为 ASCII "TWNN" ('T'=0x54, 'W'=0x57, 'N'=0x4E, 'N'=0x4E) */
#define TW_MAGIC            0x4E4E5754U

/** 当前支持的二进制模型格式主版本号 */
#define TW_FORMAT_VERSION   1U

/** 文件头固定字节数 */
#define TW_HEADER_SIZE      64U

/** 张量最大维度数（固定 NHWC 4 维槽位） */
#define TW_MAX_DIMS         4U

/** 单个算子最多绑定的输入张量数（含权重、偏置、重缩放参数张量） */
#define TW_MAX_OP_INPUTS    4U

/** 静态 Arena 与权重池推荐字节对齐粒度（兼顾 AVX2/NEON 与 MCU DMA） */
#define TW_ARENA_ALIGN      16U

#if !defined(TW_ALIGN16)
#if defined(__CC_ARM)
#define TW_ALIGN16 __align(16)
#elif defined(__GNUC__) || defined(__clang__)
#define TW_ALIGN16 __attribute__((aligned(16)))
#elif defined(_MSC_VER)
#define TW_ALIGN16 __declspec(align(16))
#else
#define TW_ALIGN16
#endif
#endif

/* =========================================================================
 * 数据类型、存储类型、算子类型与激活函数枚举
 * ========================================================================= */

/** 张量元素数据类型 */
typedef enum {
    TW_DTYPE_INT8  = 1, /**< 8 位有符号定点数（激活与权重主格式） */
    TW_DTYPE_INT32 = 2, /**< 32 位有符号整数（偏置向量与逐通道重缩放参数） */
    TW_DTYPE_FP32  = 3  /**< 32 位单精度浮点（预留元信息或辅助用途，推理核心不依赖浮点） */
} tw_dtype_t;

/** 张量存储介质/内存归属类型 */
typedef enum {
    TW_MEM_ARENA = 0, /**< 运行期动态激活张量：data_offset 为相对 arena_buf 的字节偏移 */
    TW_MEM_CONST = 1  /**< 编译期常量张量（权重/偏置/重缩放参数）：data_offset 为相对 weight_pool_offset 的字节偏移 */
} tw_mem_type_t;

/** 支持的核心神经网络算子类型 */
typedef enum {
    TW_OP_CONV2D         = 1, /**< 标准二维卷积（H=1 时兼作一维时序卷积） */
    TW_OP_DWCONV2D       = 2, /**< 深度可分离卷积（Depthwise Conv2D，depth_multiplier=1） */
    TW_OP_FC             = 3, /**< 全连接层（Fully Connected / Dense） */
    TW_OP_MAXPOOL2D      = 4, /**< 二维最大池化 */
    TW_OP_AVGPOOL2D      = 5, /**< 二维平均池化（纯整数对称四舍五入） */
    TW_OP_GLOBAL_AVGPOOL = 6, /**< 全局平均池化（空间 HxW 归约为 1x1，纯整数舍入） */
    TW_OP_ADD            = 7, /**< 残差逐元素加法（定点缩放对齐 + 融合激活） */
    TW_OP_SOFTMAX        = 8, /**< 纯整数定点 Softmax（输出 INT8 概率，scale=1/256, zp=-128） */
    TW_OP_RESHAPE        = 9  /**< 张量形状重排（零拷贝或安全拷贝） */
} tw_op_type_t;

/** 融合激活函数类型（记录在算子描述符中，实际推理按参数中的量化上下界 [act_min, act_max] 截断） */
typedef enum {
    TW_ACT_NONE  = 0, /**< 无激活截断（[-128, 127]） */
    TW_ACT_RELU  = 1, /**< 融合 ReLU（下界为 output zero_point） */
    TW_ACT_RELU6 = 2  /**< 融合 ReLU6（下界为 output zero_point，上界为 6.0 量化值） */
} tw_act_type_t;

/* =========================================================================
 * 二进制模型磁盘/ROM 结构体定义（严格自然对齐，零填充字节）
 * ========================================================================= */

/**
 * @brief .twnn 模型文件头（严格 64 字节）
 *
 * Python struct 格式串："<IHHIIIIIIIIIIHH3I" (共 64 字节)
 */
typedef struct tw_model_header {
    uint32_t magic;               /**< [0..3]   固定为 TW_MAGIC (0x4E4E5754 "TWNN") */
    uint16_t version;             /**< [4..5]   模型格式版本号，当前为 TW_FORMAT_VERSION (1) */
    uint16_t flags;               /**< [6..7]   标志位，当前保留置 0 */
    uint32_t total_size;          /**< [8..11]  整个 .twnn 文件总字节数（含 64 字节头） */
    uint32_t crc32;               /**< [12..15] 偏移 [64, total_size) 载荷的 IEEE CRC32 校验值 */
    uint32_t num_tensors;         /**< [16..19] 张量描述符总数 */
    uint32_t num_ops;             /**< [20..23] 算子描述符总数（按拓扑执行顺序排列） */
    uint32_t arena_size;          /**< [24..27] 经静态生命周期复用规划后的最小 Arena 字节数 */
    uint32_t naive_arena_size;    /**< [28..31] 未启用复用时所有 ARENA 张量大小之和（用于统计压降） */
    uint32_t tensor_table_offset; /**< [32..35] 张量描述符表起始偏移（相对文件首字节） */
    uint32_t op_table_offset;     /**< [36..39] 算子描述符表起始偏移（相对文件首字节） */
    uint32_t param_pool_offset;   /**< [40..43] 算子参数池起始偏移（相对文件首字节） */
    uint32_t weight_pool_offset;  /**< [44..47] 常量权重池起始偏移（相对文件首字节） */
    uint16_t input_tensor_idx;    /**< [48..49] 模型主输入张量索引 */
    uint16_t output_tensor_idx;   /**< [50..51] 模型主输出张量索引 */
    uint32_t reserved[3];         /**< [52..63] 保留字段，必须置 0 */
} tw_model_header_t;

TW_STATIC_ASSERT(sizeof(tw_model_header_t) == 64, tw_model_header_must_be_64_bytes);

/**
 * @brief 张量描述符（严格 48 字节）
 *
 * 维度与内存布局契约：
 *   - 激活张量：统一采用 NHWC 布局 dims = [N, H, W, C]。
 *     * 4D 特征图：ndim=4, dims=[N, H, W, C]（1D 时序用 H=1, W=L, C=通道数）；
 *     * 2D 向量（如 FC 输出）：ndim=2, dims=[N, C, 1, 1]（未使用维度填 1）；
 *     * 1D 向量（如偏置）：ndim=1, dims=[OC, 1, 1, 1]。
 *   - 常量权重张量（均采用逐输出通道对称 INT8 量化，zero_point=0）：
 *     * CONV2D   权重：ndim=4, dims=[OC, KH, KW, IC]（OHWI 排布，内层 IC 连续）；
 *     * DWCONV2D 权重：ndim=4, dims=[1, KH, KW, C]（与 NHWC 输入通道 C 连续对齐）；
 *     * FC       权重：ndim=2, dims=[OC, IC, 1, 1]（OI 排布，内层 IC 连续）；
 *     * 偏置     张量：dtype=TW_DTYPE_INT32, ndim=1, dims=[OC, 1, 1, 1]；
 *     * 重缩放   张量：dtype=TW_DTYPE_INT32, ndim=2, dims=[OC, 2, 1, 1]（字节大小 8*OC，
 *                      依次存 mult[0], shift[0], mult[1], shift[1], ...，对应 tw_requant_param_t[OC]）。
 *
 * Python struct 格式串："<BBBB4iIIfi3I" (共 48 字节)
 */
typedef struct tw_tensor_desc {
    uint8_t  dtype;       /**< [0]      数据类型（tw_dtype_t） */
    uint8_t  mem_type;    /**< [1]      内存类型（TW_MEM_ARENA=0 或 TW_MEM_CONST=1） */
    uint8_t  ndim;        /**< [2]      有效维度数（1..4） */
    uint8_t  reserved0;   /**< [3]      保留对齐字节，置 0 */
    int32_t  dims[4];     /**< [4..19]  各维长度（NHWC / OHWI 等，未使用槽位填 1） */
    uint32_t data_offset; /**< [20..23] ARENA 相对 arena_buf 偏移；CONST 相对 weight_pool_offset 偏移 */
    uint32_t byte_size;   /**< [24..27] 张量总字节大小 */
    float    scale;       /**< [28..31] 量化比例因子（仅用于边界量/反量化与展示，推理热路径不读浮点） */
    int32_t  zero_point;  /**< [32..35] 量化零点（INT8 激活在 [-128, 127]，对称权重恒为 0） */
    uint32_t reserved1[3];/**< [36..47] 保留字段（12 字节使结构严格 48 字节且 16 字节对齐），置 0 */
} tw_tensor_desc_t;

TW_STATIC_ASSERT(sizeof(tw_tensor_desc_t) == 48, tw_tensor_desc_must_be_48_bytes);

/**
 * @brief 算子描述符（严格 32 字节）
 *
 * 输入槽位 inputs[] 契约：
 *   - CONV2D / DWCONV2D / FC (num_inputs=4):
 *       inputs[0]=输入激活(INT8), inputs[1]=权重(INT8), inputs[2]=偏置(INT32), inputs[3]=重缩放参数(INT32, 长度 2*OC)
 *   - MAXPOOL2D / AVGPOOL2D / GLOBAL_AVGPOOL / SOFTMAX / RESHAPE (num_inputs=1):
 *       inputs[0]=输入激活(INT8)
 *   - ADD (num_inputs=2):
 *       inputs[0]=分支 A 激活(INT8), inputs[1]=分支 B 激活(INT8)
 *
 * Python struct 格式串："<HBB4HHHII2I" (共 32 字节)
 */
typedef struct tw_op_desc {
    uint16_t op_type;      /**< [0..1]   算子类型（tw_op_type_t） */
    uint8_t  act_type;     /**< [2]      融合激活类型（tw_act_type_t） */
    uint8_t  num_inputs;   /**< [3]      有效输入张量数量（1..4） */
    uint16_t inputs[4];    /**< [4..11]  输入张量索引数组（未使用槽位置 0） */
    uint16_t output;       /**< [12..13] 输出张量索引 */
    uint16_t reserved0;    /**< [14..15] 保留字段，置 0 */
    uint32_t param_offset; /**< [16..19] 私有参数相对 param_pool_offset 的字节偏移 */
    uint32_t param_size;   /**< [20..23] 私有参数结构体字节大小（无参数算子如 RESHAPE 为 0） */
    uint32_t reserved1[2]; /**< [24..31] 保留字段，置 0 */
} tw_op_desc_t;

TW_STATIC_ASSERT(sizeof(tw_op_desc_t) == 32, tw_op_desc_must_be_32_bytes);

#ifdef __cplusplus
}
#endif

#endif /* TAIWEI_TW_FORMAT_H */
