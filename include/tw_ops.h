/**
 * @file tw_ops.h
 * @brief 【太微算核 / TaiWei-NN】算子参数契约、全整数定点数学内联库与内核分发接口
 *
 * 本头文件是 C 算子库 (src/ops/)、核心运行时 (src/tw_runtime.c) 与 Python 离线编译器
 * (tools/twnn_compiler/) 共同遵守的精确数学与二进制布局契约。
 *
 * 重点保证：
 *   1. 所有算子参数结构体定宽、自然对齐、零填充字节，并附编译期大小断言；
 *   2. tw_requantize_q31 / tw_div_round_i32 / tw_exp_neg_q8_to_q16 全程使用纯整数无 UB 运算，
 *      Python 端可 100% 逐 bit 复现，确保 C 引擎与 Python 黄金仿真器误差恒为 0；
 *   3. 明确规定 Conv2D / DWConv2D / FC / Pool / Add / Softmax / Reshape 的数学公式与内存布局。
 */

#ifndef TAIWEI_TW_OPS_H
#define TAIWEI_TW_OPS_H

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#include "taiwei.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 算子私有参数结构体定义（存储在 .twnn 的 param_pool 中，小端无填充）
 * ========================================================================= */

/**
 * @brief Conv2D 与 DWConv2D 算子共用参数（严格 16 字节）
 *
 * 精确计算语义：
 *   - 权重采用对称 INT8 量化（zero_point == 0）：
 *       * CONV2D   权重布局 [OC, KH, KW, IC]，步长 stride_h/w，填充 pad_h/w，膨胀 dilation_h/w
 *       * DWCONV2D 权重布局 [1,  KH, KW, C]，其中 C == IC == OC
 *   - 空间越界 Padding 区域的等效输入值等于输入零点 in_zp，因此 (in_val - in_zp) == 0，
 *     可直接跳过越界点（或 im2col 填充 in_zp 后统一减 in_zp）。
 *   - 对输出通道 oc 与空间位置 (oh, ow)：
 *       acc = bias[oc] + sum( ((int32_t)in_val - in_zp) * (int32_t)w_val )
 *       y   = tw_requantize_q31(acc, rq[oc].mult, rq[oc].shift) + out_zp
 *       out = tw_clamp_i8(y, param->act_min, param->act_max)
 *
 * Python struct 格式串："<6HbbH" (共 16 字节)
 */
typedef struct tw_conv2d_param {
    uint16_t stride_h;   /**< [0..1]   高度方向步长 (>=1) */
    uint16_t stride_w;   /**< [2..3]   宽度方向步长 (>=1) */
    uint16_t pad_h;      /**< [4..5]   上下对称零点填充行数 */
    uint16_t pad_w;      /**< [6..7]   左右对称零点填充列数 */
    uint16_t dilation_h; /**< [8..9]   高度方向空洞率 (>=1) */
    uint16_t dilation_w; /**< [10..11] 宽度方向空洞率 (>=1) */
    int8_t   act_min;    /**< [12]     融合激活量化下界（NONE=-128, RELU/RELU6=out_zp） */
    int8_t   act_max;    /**< [13]     融合激活量化上界（NONE/RELU=127, RELU6=q(6.0)） */
    uint16_t reserved;   /**< [14..15] 保留字段，置 0 */
} tw_conv2d_param_t;

TW_STATIC_ASSERT(sizeof(tw_conv2d_param_t) == 16, tw_conv2d_param_must_be_16_bytes);

/**
 * @brief 全连接层 FC 算子参数（严格 8 字节）
 *
 * 精确计算语义：
 *   - 输入激活视作 [N, IC]（若为 4D [N, H, W, C] 则自动按 IC = H*W*C 展平）；
 *   - 权重布局 [OC, IC]（对称 INT8，zero_point == 0）；
 *   - 对每个样本 n、输出通道 oc：
 *       acc = bias[oc] + sum_{ic=0..IC-1}( ((int32_t)in[n,ic] - in_zp) * (int32_t)w[oc,ic] )
 *       y   = tw_requantize_q31(acc, rq[oc].mult, rq[oc].shift) + out_zp
 *       out[n,oc] = tw_clamp_i8(y, param->act_min, param->act_max)
 *
 * Python struct 格式串："<bbHI" (共 8 字节)
 */
typedef struct tw_fc_param {
    int8_t   act_min;   /**< [0]    融合激活量化下界 */
    int8_t   act_max;   /**< [1]    融合激活量化上界 */
    uint16_t reserved0; /**< [2..3] 保留字段，置 0 */
    uint32_t reserved1; /**< [4..7] 保留字段，置 0 */
} tw_fc_param_t;

TW_STATIC_ASSERT(sizeof(tw_fc_param_t) == 8, tw_fc_param_must_be_8_bytes);

/**
 * @brief MaxPool2D 与 AvgPool2D 池化算子参数（严格 16 字节）
 *
 * 精确计算语义：
 *   - MAXPOOL2D：仅统计落在输入有效区域 [0, H) x [0, W) 内的像素最大值（不含 padding）。
 *   - AVGPOOL2D：统计有效区域内像素的 int32_t 累加和 sum 与有效像素个数 count，
 *     结果 = tw_clamp_i8(tw_div_round_i32(sum, count), -128, 127)（输入输出同 scale/zp）。
 *   - GLOBAL_AVGPOOL：param_size 可为 0，对每个通道在全部 H*W 像素上求和后调用
 *     tw_clamp_i8(tw_div_round_i32(sum, H * W), -128, 127)。
 *
 * Python struct 格式串："<6HI" (共 16 字节)
 */
typedef struct tw_pool2d_param {
    uint16_t kernel_h; /**< [0..1]   池化窗口高度 */
    uint16_t kernel_w; /**< [2..3]   池化窗口宽度 */
    uint16_t stride_h; /**< [4..5]   高度步长 */
    uint16_t stride_w; /**< [6..7]   宽度步长 */
    uint16_t pad_h;    /**< [8..9]   上下填充 */
    uint16_t pad_w;    /**< [10..11] 左右填充 */
    uint32_t reserved; /**< [12..15] 保留字段，置 0 */
} tw_pool2d_param_t;

TW_STATIC_ASSERT(sizeof(tw_pool2d_param_t) == 16, tw_pool2d_param_must_be_16_bytes);

/** ADD 算子定点对齐左移常量（将 [-255, 255] 提升 2^20 倍至高精度定点域，保证绝不溢出 int32_t） */
#define TW_ADD_LEFT_SHIFT 20

/**
 * @brief 残差逐元素加法 ADD 算子参数（严格 28 字节）
 *
 * 精确全整数计算语义（C 引擎与 Python 黄金仿真器必须严格按此 7 步执行）：
 *   编译器参数求解公式：
 *     twice_max_scale = 2.0 * max(scale_a, scale_b)
 *     (input_a_mult, input_a_shift) = quantize_multiplier(scale_a / twice_max_scale)
 *     (input_b_mult, input_b_shift) = quantize_multiplier(scale_b / twice_max_scale)
 *     (out_mult,     out_shift)     = quantize_multiplier(twice_max_scale / ((1 << 20) * scale_out))
 *
 *   运行时逐元素精确整数步骤（避免对负有符号数做左移，改用乘法 (1 << 20) 杜绝 C99 UB）：
 *     1. int32_t raw_a    = ((int32_t)a[i] - zp_a) * (1 << TW_ADD_LEFT_SHIFT);
 *     2. int32_t raw_b    = ((int32_t)b[i] - zp_b) * (1 << TW_ADD_LEFT_SHIFT);
 *     3. int32_t scaled_a = tw_requantize_q31(raw_a, p->input_a_mult, p->input_a_shift);
 *     4. int32_t scaled_b = tw_requantize_q31(raw_b, p->input_b_mult, p->input_b_shift);
 *     5. int32_t raw_sum  = scaled_a + scaled_b;
 *     6. int32_t out_val  = tw_requantize_q31(raw_sum, p->out_mult, p->out_shift) + zp_out;
 *     7. out[i]           = tw_clamp_i8(out_val, p->act_min, p->act_max);
 *
 * Python struct 格式串："<6ibbH" (共 28 字节)
 */
typedef struct tw_add_param {
    int32_t  input_a_mult;  /**< [0..3]   分支 A 定点乘子（Q0.31） */
    int32_t  input_a_shift; /**< [4..7]   分支 A 定点移位量 */
    int32_t  input_b_mult;  /**< [8..11]  分支 B 定点乘子（Q0.31） */
    int32_t  input_b_shift; /**< [12..15] 分支 B 定点移位量 */
    int32_t  out_mult;      /**< [16..19] 输出重缩放定点乘子（Q0.31） */
    int32_t  out_shift;     /**< [20..23] 输出重缩放定点移位量 */
    int8_t   act_min;       /**< [24]     融合激活量化下界 */
    int8_t   act_max;       /**< [25]     融合激活量化上界 */
    uint16_t reserved;      /**< [26..27] 保留字段，置 0 */
} tw_add_param_t;

TW_STATIC_ASSERT(sizeof(tw_add_param_t) == 28, tw_add_param_must_be_28_bytes);

/**
 * @brief 纯整数定点 Softmax 算子参数（严格 16 字节）
 *
 * 精确全整数计算语义（按最后一维 C 逐行执行，输出标准 INT8 概率：scale=1/256, zero_point=-128）：
 *   编译器参数求解公式：
 *     (input_mult, input_shift) = quantize_multiplier(scale_in * 256.0)   // 将 -diff*scale_in 映射为 Q8 定点数
 *     diff_min = -ceil(12.0 / scale_in)  (若超出 [-255, 0] 可钳制在 -255，低于此差值 exp 近似为 0)
 *
 *   运行时逐行精确整数步骤（设行长为 C，行首指针为 x）：
 *     1. 求该行最大值 max_val = max_{c=0..C-1}(x[c])；
 *     2. 初始化 uint32_t sum_exp = 0；对每个 c：
 *          int32_t diff = (int32_t)x[c] - (int32_t)max_val;  // 范围 [-255, 0]
 *          若 diff < p->diff_min，则 exp_val = 0；
 *          否则 int32_t q8 = tw_requantize_q31(-diff, p->input_mult, p->input_shift);
 *               uint32_t exp_val = tw_exp_neg_q8_to_q16(q8 < 0 ? 0U : (uint32_t)q8);
 *          sum_exp += exp_val;
 *     3. 归一化为 INT8 概率（保证 sum_exp >= 1，因至少有一个位置 diff==0 使 exp_val==65535）：
 *          uint32_t prob_q8 = (uint32_t)(((uint64_t)exp_val * 256ULL + (uint64_t)(sum_exp >> 1)) / (uint64_t)sum_exp);
 *          out[c] = tw_clamp_i8((int32_t)prob_q8 - 128, -128, 127);
 *
 * 注：若类数 C 较小（<= 256）可在栈上缓存 exp_val[C]，否则可做两次遍历避免任何动态分配！
 *
 * Python struct 格式串："<3iI" (共 16 字节)
 */
typedef struct tw_softmax_param {
    int32_t  input_mult;  /**< [0..3]   将正差值 (-diff) 转换为 Q8 定点数的 Q0.31 乘子 */
    int32_t  input_shift; /**< [4..7]   对应的定点移位量 */
    int32_t  diff_min;    /**< [8..11]  差值截断下限（负数，低于该值直接置 0） */
    uint32_t reserved;    /**< [12..15] 保留字段，置 0 */
} tw_softmax_param_t;

TW_STATIC_ASSERT(sizeof(tw_softmax_param_t) == 16, tw_softmax_param_must_be_16_bytes);

/**
 * @brief 逐通道定点重缩放参数结构体（严格 8 字节）
 *
 * 在 CONV2D / DWCONV2D / FC 中，inputs[3] 指向一个连续存储的 tw_requant_param_t[OC] 数组
 * （在 tw_tensor_desc_t 中以 dtype=TW_DTYPE_INT32, dims=[OC, 2, 1, 1], byte_size=8*OC 存储）。
 *
 * 编译器求解规范（针对实数乘子 real_mult >= 0）：
 *   - 若 real_mult == 0.0：mult = 0, shift = 0；
 *   - 否则借助 math.frexp(real_mult) 得到 real_mult = mantissa * 2^exp，其中 0.5 <= mantissa < 1.0：
 *       q = round(mantissa * (1 << 31))
 *       if q == (1 << 31): q = (1 << 30); exp += 1
 *       mult  = int(q)    // 严格落在 [2^30, 2^31 - 1]
 *       shift = int(-exp) // 满足 real_mult ≈ mult * 2^(-(31 + shift))
 *
 * Python struct 格式串："<ii" (共 8 字节)
 */
typedef struct tw_requant_param {
    int32_t mult;  /**< [0..3] Q0.31 正定点乘子，范围 [2^30, 2^31-1]（或为 0） */
    int32_t shift; /**< [4..7] 移位量，总右移位数 total_shift = 31 + shift（shift<0 表示放大） */
} tw_requant_param_t;

TW_STATIC_ASSERT(sizeof(tw_requant_param_t) == 8, tw_requant_param_must_be_8_bytes);

/* =========================================================================
 * 核心全整数精确内联数学函数（C99 零 UB，Python 端 100% 逐 bit 可复现）
 * ========================================================================= */

/**
 * @brief 将 int32_t 值安全饱和截断至 [min_val, max_val]（用于 INT8 融合激活截断）
 */
static inline int8_t tw_clamp_i8(int32_t v, int8_t min_val, int8_t max_val) {
    if (v < (int32_t)min_val) {
        return min_val;
    }
    if (v > (int32_t)max_val) {
        return max_val;
    }
    return (int8_t)v;
}

/**
 * @brief 全整数 64 位精确 Q0.31 定点重缩放函数（零 UB，跨平台逐 bit 确定）
 *
 * 精确数学定义：
 *   计算 y = round_half_away_from_zero( x * mult * 2^(-(31 + shift)) )，并饱和至 [INT32_MIN, INT32_MAX]。
 *
 * 逐 bit 精确整数算法（Python 黄金参考必须逐行等价实现）：
 *   1. 若 mult <= 0 或 x == 0，直接返回 0；
 *   2. 计算 64 位精确乘积 prod = (int64_t)x * (int64_t)mult；
 *      记录符号 neg = (prod < 0)，取无符号绝对值 mag = |prod|（满足 mag <= 2^31 * (2^31 - 1) < 2^62）；
 *   3. 计算总右移位数 total_shift = 31 + shift：
 *      - 若 total_shift >= 63：因 mag < 2^62，半舍入结果恒为 0；
 *      - 若 1 <= total_shift <= 62：
 *          uint64_t half = 1ULL << (total_shift - 1);
 *          uint64_t res  = (mag + half) >> total_shift;  // 对称远离零四舍五入，且无符号右移零 UB
 *      - 若 total_shift == 0：
 *          uint64_t res  = mag;
 *      - 若 total_shift < 0（放大场景，net_left = -total_shift）：
 *          若 net_left >= 32 或 mag >= (1ULL << (32 - net_left))，直接返回符号饱和极值；
 *          否则 res = mag << net_left；
 *   4. 按符号还原并饱和到 [INT32_MIN, INT32_MAX]：
 *      - 非负：res > 2147483647ULL ? INT32_MAX : (int32_t)res
 *      - 为负：res >= 2147483648ULL ? INT32_MIN : -(int32_t)res
 *
 * Python 逐 bit 等价参考代码：
 *   def tw_requantize_q31(x: int, mult: int, shift: int) -> int:
 *       if mult <= 0 or x == 0:
 *           return 0
 *       prod = int(x) * int(mult)
 *       neg = prod < 0
 *       mag = -prod if neg else prod
 *       total_shift = 31 + int(shift)
 *       if total_shift >= 63:
 *           return 0
 *       elif total_shift > 0:
 *           res = (mag + (1 << (total_shift - 1))) >> total_shift
 *       elif total_shift == 0:
 *           res = mag
 *       else:
 *           lsh = -total_shift
 *           if lsh >= 32 or mag >= (1 << (32 - lsh)):
 *               return -2147483648 if neg else 2147483647
 *           res = mag << lsh
 *       if neg:
 *           return -2147483648 if res >= 2147483648 else -int(res)
 *       return 2147483647 if res > 2147483647 else int(res)
 */
static inline int32_t tw_requantize_q31(int32_t x, int32_t mult, int32_t shift) {
    int64_t  prod;
    int      neg;
    uint64_t mag;
    int32_t  total_shift;
    uint64_t res;

    if (mult <= 0 || x == 0) {
        return 0;
    }

    prod = (int64_t)x * (int64_t)mult;
    if (prod < 0) {
        neg = 1;
        /* 安全取绝对值：即使面对理论最小值也不发生有符号溢出 UB */
        mag = (uint64_t)(-(prod + 1)) + 1ULL;
    } else {
        neg = 0;
        mag = (uint64_t)prod;
    }

    total_shift = 31 + shift;
    if (total_shift >= 63) {
        return 0;
    } else if (total_shift > 0) {
        uint64_t half = 1ULL << (unsigned)(total_shift - 1);
        res = (mag + half) >> (unsigned)total_shift;
    } else if (total_shift == 0) {
        res = mag;
    } else {
        int32_t lsh = -total_shift;
        if (lsh >= 32 || mag >= (1ULL << (unsigned)(32 - lsh))) {
            return neg ? INT32_MIN : INT32_MAX;
        }
        res = mag << (unsigned)lsh;
    }

    if (neg) {
        if (res >= 2147483648ULL) {
            return INT32_MIN;
        }
        return -(int32_t)res;
    } else {
        if (res > 2147483647ULL) {
            return INT32_MAX;
        }
        return (int32_t)res;
    }
}

/**
 * @brief 全整数对称远离零四舍五入除法（供 AvgPool2D / GlobalAvgPool 使用，零浮点）
 *
 * 精确公式（要求 count > 0）：
 *   sum >= 0: (sum + count / 2) / count
 *   sum <  0: -((|sum| + count / 2) / count)
 *
 * 使用 int64_t 避免 sum + count/2 在极端输入下发生 32 位溢出。
 */
static inline int32_t tw_div_round_i32(int32_t sum, int32_t count) {
    int64_t half;
    if (count <= 0) {
        return 0;
    }
    half = (int64_t)(count / 2);
    if (sum >= 0) {
        return (int32_t)(((int64_t)sum + half) / (int64_t)count);
    } else {
        int64_t mag = -((int64_t)sum);
        return -(int32_t)((mag + half) / (int64_t)count);
    }
}

/**
 * @brief 纯整数分解查表指数函数：计算 round(exp(-x_q8 / 256.0) * 65535)
 *
 * 利用指数严格乘法恒等式 exp(-(k + hi/16 + lo/256)) = exp(-k) * exp(-hi/16) * exp(-lo/256)，
 * 仅占 112 字节只读常量表，在 [0, 12) 区间内相对精度优于 3e-5，且 C 与 Python 可 100% 逐 bit 对齐。
 *
 * @param x_q8 非负 Q8 定点数（表示实数 x_q8 / 256.0）
 * @return uint32_t Q0.16 范围 [0, 65535]
 */
static inline uint32_t tw_exp_neg_q8_to_q16(uint32_t x_q8) {
    /* exp(-k) * 65535, k = 0..11 */
    static const uint16_t k_exp_int[12] = {
        65535U, 24109U, 8869U, 3263U, 1200U, 442U,
        162U,   60U,    22U,   8U,    3U,    1U
    };
    /* exp(-hi/16) * 65536, hi = 0..15 */
    static const uint32_t k_exp_hi[16] = {
        65536U, 61565U, 57835U, 54331U, 51039U, 47947U, 45042U, 42313U,
        39750U, 37341U, 35079U, 32954U, 30957U, 29081U, 27319U, 25664U
    };
    /* exp(-lo/256) * 65536, lo = 0..15 */
    static const uint32_t k_exp_lo[16] = {
        65536U, 65280U, 65026U, 64772U, 64520U, 64268U, 64018U, 63768U,
        63520U, 63272U, 63025U, 62780U, 62535U, 62291U, 62048U, 61806U
    };

    uint32_t k  = x_q8 >> 8;
    uint32_t hi = (x_q8 >> 4) & 0x0FU;
    uint32_t lo = x_q8 & 0x0FU;
    uint32_t v;

    if (k >= 12U) {
        return 0U;
    }

    v = (uint32_t)k_exp_int[k];
    v = (uint32_t)(((uint64_t)v * (uint64_t)k_exp_hi[hi] + 32768ULL) >> 16);
    v = (uint32_t)(((uint64_t)v * (uint64_t)k_exp_lo[lo] + 32768ULL) >> 16);
    return v;
}

/** 返回张量数据类型单元素字节数（未知类型返回 0） */
static inline size_t tw_dtype_size(uint8_t dtype) {
    switch (dtype) {
        case TW_DTYPE_INT8:  return 1U;
        case TW_DTYPE_INT32: return 4U;
        case TW_DTYPE_FP32:  return 4U;
        default:             return 0U;
    }
}

/** 安全计算张量逻辑元素总数（基于 ndim 与 dims[0..ndim-1]） */
static inline size_t tw_tensor_numel(const tw_tensor_desc_t *desc) {
    size_t   total = 1U;
    uint32_t i;
    if (desc == NULL || desc->ndim == 0 || desc->ndim > TW_MAX_DIMS) {
        return 0U;
    }
    for (i = 0U; i < (uint32_t)desc->ndim; ++i) {
        if (desc->dims[i] <= 0) {
            return 0U;
        }
        total *= (size_t)desc->dims[i];
    }
    return total;
}

/* =========================================================================
 * 算子统一调度入口与单算子/GEMM 内核声明（由 src/ops/ 目录下算子源文件实现）
 * ========================================================================= */

/** 算子分发调度入口（由 tw_runtime.c 调用，src/ops/tw_dispatch.c 实现） */
tw_status_t tw_dispatch_op(tw_ctx_t *ctx, const tw_op_desc_t *op);

/** 各单算子实现入口（由 src/ops/tw_op_*.c 实现） */
tw_status_t tw_op_conv2d(tw_ctx_t *ctx, const tw_op_desc_t *op);
tw_status_t tw_op_dwconv2d(tw_ctx_t *ctx, const tw_op_desc_t *op);
tw_status_t tw_op_fc(tw_ctx_t *ctx, const tw_op_desc_t *op);
tw_status_t tw_op_maxpool2d(tw_ctx_t *ctx, const tw_op_desc_t *op);
tw_status_t tw_op_avgpool2d(tw_ctx_t *ctx, const tw_op_desc_t *op);
tw_status_t tw_op_global_avgpool(tw_ctx_t *ctx, const tw_op_desc_t *op);
tw_status_t tw_op_add(tw_ctx_t *ctx, const tw_op_desc_t *op);
tw_status_t tw_op_softmax(tw_ctx_t *ctx, const tw_op_desc_t *op);
tw_status_t tw_op_reshape(tw_ctx_t *ctx, const tw_op_desc_t *op);

/**
 * @brief INT8 量化矩阵乘法与逐通道重缩放原语（由 src/ops/tw_gemm.c 实现）
 *
 * 计算语义：C[m, n] = clamp(tw_requantize_q31(bias[n] + sum_{k=0..K-1}((A[m,k] - a_zp) * B[n,k]),
 *                                             rq[n].mult, rq[n].shift) + out_zp, act_min, act_max)
 * 内存排布：
 *   - A: 形状 [M, K]，行主序，行步长 lda (>= K)，对应输入激活 / im2col 展开块；
 *   - B: 形状 [N, K]，行主序（即转置权重 W[OC, K]），行步长 ldb (>= K)，保证 K 维连续点积；
 *   - C: 形状 [M, N]，行主序，行步长 ldc (>= N)，对应输出激活 [M, OC]。
 *   - bias: 长度 N 的 INT32 偏置数组（可为 NULL 表示全 0）；
 *   - rq:   长度 N 的逐通道 tw_requant_param_t 数组。
 *
 * 严格要求：SCALAR / FAST / SIMD 三个版本输出必须逐 bit 100% 完全一致！
 */
void tw_gemm_i8_i32_scalar(
    int32_t M, int32_t N, int32_t K,
    const int8_t *A, int32_t lda, int32_t a_zp,
    const int8_t *B, int32_t ldb,
    const int32_t *bias,
    const tw_requant_param_t *rq,
    int32_t out_zp, int8_t act_min, int8_t act_max,
    int8_t *C, int32_t ldc);

void tw_gemm_i8_i32_fast(
    int32_t M, int32_t N, int32_t K,
    const int8_t *A, int32_t lda, int32_t a_zp,
    const int8_t *B, int32_t ldb,
    const int32_t *bias,
    const tw_requant_param_t *rq,
    int32_t out_zp, int8_t act_min, int8_t act_max,
    int8_t *C, int32_t ldc);

void tw_gemm_i8_i32_simd(
    int32_t M, int32_t N, int32_t K,
    const int8_t *A, int32_t lda, int32_t a_zp,
    const int8_t *B, int32_t ldb,
    const int32_t *bias,
    const tw_requant_param_t *rq,
    int32_t out_zp, int8_t act_min, int8_t act_max,
    int8_t *C, int32_t ldc);

/**
 * @brief INT8 向量点积原语（含输入零点补偿）：返回 sum_{i=0..len-1}((a[i] - a_zp) * b[i])
 */
int32_t tw_dot_i8_scalar(const int8_t *a, const int8_t *b, int32_t len, int32_t a_zp);
int32_t tw_dot_i8_fast(const int8_t *a, const int8_t *b, int32_t len, int32_t a_zp);
int32_t tw_dot_i8_simd(const int8_t *a, const int8_t *b, int32_t len, int32_t a_zp);

#ifdef __cplusplus
}
#endif

#endif /* TAIWEI_TW_OPS_H */
