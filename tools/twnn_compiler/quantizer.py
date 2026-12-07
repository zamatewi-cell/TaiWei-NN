# -*- coding: utf-8 -*-
"""太微算核（TaiWei-NN）INT8 静态校准量化器与纯整数黄金参考仿真器。

本模块严格对齐 include/tw_format.h 与 include/tw_ops.h 的全部定点数学契约：
1. 权重：逐输出通道（Per-Channel）对称 INT8 量化（范围 [-127, 127]，zero_point=0）；
2. 激活：基于校准集 Min/Max 统计的逐张量非对称 INT8 量化（范围 [-128, 127]，严格包含 0.0）；
3. 重缩放参数：精确求解 Q0.31 定点乘子与移位量 (mult, shift)；
4. 纯整数黄金仿真器：逐 bit 复现 C 端 tw_requantize_q31、tw_div_round_i32、
   tw_exp_neg_q8_to_q16、Conv2D/DWConv2D/FC/Pool/Add/Softmax/Reshape，
   确保与 C 推理引擎输出最大绝对误差恒为 0。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import ir
from .ir import (
    ActType,
    DType,
    Graph,
    MemType,
    OpType,
    Tensor,
    calc_conv_out_dim,
    evaluate_fp32,
)

# 严格对齐 tw_ops.h 第 109 行的 ADD 定点对齐左移常量
TW_ADD_LEFT_SHIFT: int = 20

# 严格对齐 tw_ops.h 第 350-363 行的纯整数分解查表指数表
_K_EXP_INT = np.array(
    [65535, 24109, 8869, 3263, 1200, 442, 162, 60, 22, 8, 3, 1], dtype=np.uint64
)
_K_EXP_HI = np.array(
    [
        65536, 61565, 57835, 54331, 51039, 47947, 45042, 42313,
        39750, 37341, 35079, 32954, 30957, 29081, 27319, 25664,
    ],
    dtype=np.uint64,
)
_K_EXP_LO = np.array(
    [
        65536, 65280, 65026, 64772, 64520, 64268, 64018, 63768,
        63520, 63272, 63025, 62780, 62535, 62291, 62048, 61806,
    ],
    dtype=np.uint64,
)


def compute_q31_mult_shift(real_mult: float) -> Tuple[int, int]:
    """将非负实数缩放乘子分解为 Q0.31 定点参数 (mult, shift)。

    严格对齐 tw_ops.h 第 185-191 行规范：
        real_mult ≈ mult * 2^(-(31 + shift))，其中 mult ∈ [2^30, 2^31 - 1]（或为 0）。
    """
    if real_mult <= 0.0:
        return 0, 0
    mantissa, exp = math.frexp(float(real_mult))
    q = int(round(mantissa * (1 << 31)))
    if q == (1 << 31):
        q = 1 << 30
        exp += 1
    return int(q), int(-exp)


def tw_clamp_i8(v: int, min_val: int, max_val: int) -> int:
    """标量 INT8 饱和截断（逐 bit 对齐 tw_ops.h::tw_clamp_i8）。"""
    if v < min_val:
        return int(min_val)
    if v > max_val:
        return int(max_val)
    return int(v)


def tw_requantize_q31(x: int, mult: int, shift: int) -> int:
    """标量全整数 64 位 Q0.31 定点重缩放（逐 bit 对齐 tw_ops.h::tw_requantize_q31）。"""
    if mult <= 0 or x == 0:
        return 0
    prod = int(x) * int(mult)
    neg = prod < 0
    mag = -prod if neg else prod
    total_shift = 31 + int(shift)
    if total_shift >= 63:
        return 0
    elif total_shift > 0:
        res = (mag + (1 << (total_shift - 1))) >> total_shift
    elif total_shift == 0:
        res = mag
    else:
        lsh = -total_shift
        if lsh >= 32 or mag >= (1 << (32 - lsh)):
            return -2147483648 if neg else 2147483647
        res = mag << lsh

    if neg:
        return -2147483648 if res >= 2147483648 else -int(res)
    return 2147483647 if res > 2147483647 else int(res)


def tw_requantize_q31_vec(
    x: np.ndarray,
    mult: Union[int, np.ndarray],
    shift: Union[int, np.ndarray],
) -> np.ndarray:
    """向量化全整数 Q0.31 重缩放，与标量 tw_requantize_q31 保持 100% 逐 bit 等价。"""
    x_arr, mult_arr, shift_arr = np.broadcast_arrays(
        np.asarray(x, dtype=np.int32),
        np.asarray(mult, dtype=np.int32),
        np.asarray(shift, dtype=np.int32),
    )
    out = np.zeros(x_arr.shape, dtype=np.int32)

    active = (mult_arr > 0) & (x_arr != 0)
    if not np.any(active):
        return out

    x_a = x_arr[active].astype(np.int64)
    m_a = mult_arr[active].astype(np.int64)
    s_a = shift_arr[active].astype(np.int64)

    prod = x_a * m_a
    neg = prod < 0
    # |prod| <= 2^31 * (2^31 - 1) < 2^62，故 int64 取绝对值绝不溢出
    mag = np.where(neg, -prod, prod).astype(np.uint64)
    total_shift = 31 + s_a

    res_u64 = np.zeros(mag.shape, dtype=np.uint64)
    sat_mask = np.zeros(mag.shape, dtype=bool)

    # 情况 1：1 <= total_shift <= 62（常规右移 + 远离零对称半舍入）
    m_rsh = (total_shift > 0) & (total_shift < 63)
    if np.any(m_rsh):
        ts = total_shift[m_rsh].astype(np.uint64)
        half = np.uint64(1) << (ts - np.uint64(1))
        res_u64[m_rsh] = (mag[m_rsh] + half) >> ts

    # 情况 2：total_shift == 0
    m_eq0 = total_shift == 0
    if np.any(m_eq0):
        res_u64[m_eq0] = mag[m_eq0]

    # 情况 3：total_shift < 0（放大左移，含溢出饱和检查）
    m_lsh = total_shift < 0
    if np.any(m_lsh):
        lsh = (-total_shift[m_lsh]).astype(np.int64)
        mag_l = mag[m_lsh]
        overflow = lsh >= 32
        safe_lsh = np.where(overflow, 0, lsh).astype(np.uint64)
        limit = np.uint64(1) << (np.uint64(32) - safe_lsh)
        overflow = overflow | (mag_l >= limit)
        sat_mask[m_lsh] = overflow
        res_u64[m_lsh] = np.where(overflow, np.uint64(0), mag_l << safe_lsh)

    # 符号还原与 int32 饱和
    res_i32 = np.empty(mag.shape, dtype=np.int32)
    neg_sat = neg & (sat_mask | (res_u64 >= np.uint64(2147483648)))
    pos_sat = (~neg) & (sat_mask | (res_u64 > np.uint64(2147483647)))
    neg_ok = neg & (~neg_sat)
    pos_ok = (~neg) & (~pos_sat)

    res_i32[neg_sat] = np.int32(-2147483648)
    res_i32[pos_sat] = np.int32(2147483647)
    res_i32[neg_ok] = (-res_u64[neg_ok].astype(np.int64)).astype(np.int32)
    res_i32[pos_ok] = res_u64[pos_ok].astype(np.int32)

    # total_shift >= 63 处 res_u64 为 0，结果自然为 0
    out[active] = res_i32
    return out


def tw_div_round_i32(sum_val: int, count: int) -> int:
    """标量对称远离零四舍五入除法（逐 bit 对齐 tw_ops.h::tw_div_round_i32）。"""
    if count <= 0:
        return 0
    half = count // 2
    if sum_val >= 0:
        return (sum_val + half) // count
    return -(((-sum_val) + half) // count)


def tw_div_round_i32_vec(sum_arr: np.ndarray, count: Union[int, np.ndarray]) -> np.ndarray:
    """向量化对称远离零四舍五入除法（逐 bit 对齐 tw_ops.h::tw_div_round_i32）。"""
    s = np.asarray(sum_arr, dtype=np.int64)
    c = np.asarray(count, dtype=np.int64)
    half = c // 2
    res = np.where(s >= 0, (s + half) // c, -(((-s) + half) // c))
    return res.astype(np.int32)


def tw_exp_neg_q8_to_q16(x_q8: int) -> int:
    """标量纯整数分解查表指数函数（逐 bit 对齐 tw_ops.h::tw_exp_neg_q8_to_q16）。"""
    if x_q8 < 0:
        x_q8 = 0
    k = x_q8 >> 8
    if k >= 12:
        return 0
    hi = (x_q8 >> 4) & 0x0F
    lo = x_q8 & 0x0F
    v = int(_K_EXP_INT[k])
    v = (v * int(_K_EXP_HI[hi]) + 32768) >> 16
    v = (v * int(_K_EXP_LO[lo]) + 32768) >> 16
    return v


def tw_exp_neg_q8_to_q16_vec(x_q8: np.ndarray) -> np.ndarray:
    """向量化纯整数分解查表指数函数（逐 bit 对齐 tw_ops.h::tw_exp_neg_q8_to_q16）。"""
    x = np.maximum(np.asarray(x_q8, dtype=np.int64), 0).astype(np.uint64)
    k = x >> np.uint64(8)
    valid = k < np.uint64(12)
    out = np.zeros(x.shape, dtype=np.uint64)
    if not np.any(valid):
        return out
    kv = k[valid]
    hi = (x[valid] >> np.uint64(4)) & np.uint64(0x0F)
    lo = x[valid] & np.uint64(0x0F)
    v = _K_EXP_INT[kv]
    v = (v * _K_EXP_HI[hi] + np.uint64(32768)) >> np.uint64(16)
    v = (v * _K_EXP_LO[lo] + np.uint64(32768)) >> np.uint64(16)
    out[valid] = v
    return out


def compute_asymmetric_qparams(
    r_min: float, r_max: float
) -> Tuple[float, int]:
    """根据实数范围 [r_min, r_max] 计算非对称 INT8 量化参数 (scale, zero_point)。

    保证实数 0.0 精确落在量化区间内且无误差可表示，有效范围映射到 [-128, 127]。
    """
    r_min = min(float(r_min), 0.0)
    r_max = max(float(r_max), 0.0)
    if r_max - r_min < 1e-8:
        r_max = r_min + 1e-6

    scale = (r_max - r_min) / 255.0
    zero_point_real = -128.0 - r_min / scale
    zp = int(round(zero_point_real))
    zp = max(-128, min(127, zp))
    return float(scale), int(zp)


def quantize_float_to_int8(x: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """将 FP32 数组按 (scale, zero_point) 量化为 INT8（远离零或就近四舍五入后截断）。"""
    q = np.floor(x.astype(np.float64) / float(scale) + 0.5) + int(zero_point)
    return np.clip(q, -128, 127).astype(np.int8)


def dequantize_int8_to_float(q: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """将 INT8 数组反量化为 FP32。"""
    return ((q.astype(np.float32) - float(zero_point)) * float(scale)).astype(np.float32)


def _compute_act_bounds(
    act_type: ActType, out_scale: float, out_zp: int
) -> Tuple[int, int]:
    """根据融合激活类型与输出量化参数计算 [act_min, act_max]。"""
    if act_type == ActType.NONE:
        return -128, 127
    if act_type == ActType.RELU:
        return max(-128, min(127, int(out_zp))), 127
    if act_type == ActType.RELU6:
        lo = max(-128, min(127, int(out_zp)))
        hi = int(round(6.0 / float(out_scale))) + int(out_zp)
        hi = max(lo, min(127, hi))
        return lo, hi
    raise ValueError(f"未知的激活类型: {act_type}")


def quantize_graph(
    fp32_graph: Graph,
    calib_data: np.ndarray,
    percentile: float = 100.0,
) -> Graph:
    """对已完成算子融合的 FP32 计算图执行静态校准并转换为全整数 INT8 计算图。

    步骤：
      1. 在校准集 calib_data 上运行 FP32 前向，统计每个激活张量的 [min, max]；
      2. 按拓扑序确定每个激活张量的 (scale, zero_point)：
         - 池化/Reshape 严格继承输入张量的 (scale, zero_point)；
         - Softmax 固定使用 (scale=1/256, zero_point=-128)；
         - 其余激活采用非对称 INT8 量化（严格包含 0.0）；
      3. 对 Conv2D/DWConv2D/FC 权重执行逐输出通道对称 INT8 量化，偏置量化为 INT32，
         并新增第 4 输入张量（INT32，形状 [OC, 2]）存储逐通道 (mult, shift)；
      4. 对 ADD 与 SOFTMAX 计算精确的定点参数并写入算子 attrs；
      5. 所有激活张量数据类型切换为 DType.INT8 并刷新字节大小。
    """
    qgraph = fp32_graph.clone()
    qgraph.validate()

    for op in qgraph.ops:
        if op.op_type in (OpType.BATCHNORM, OpType.RELU, OpType.RELU6):
            raise RuntimeError(
                f"量化前必须先完成算子融合，检测到未融合虚拟算子: {op.name}"
            )

    # 第一步：校准集前向采集所有激活张量分布
    _, intermediates = evaluate_fp32(qgraph, calib_data, return_intermediates=True)

    stats: Dict[str, Tuple[float, float]] = {}
    for name, arr in intermediates.items():
        if percentile >= 100.0:
            r_min = float(np.min(arr))
            r_max = float(np.max(arr))
        else:
            lo_p = (100.0 - percentile) * 0.5
            hi_p = 100.0 - lo_p
            r_min = float(np.percentile(arr, lo_p))
            r_max = float(np.percentile(arr, hi_p))
        stats[name] = (r_min, r_max)

    # 第二步：为输入与各算子输出激活张量分配量化参数
    in_t = qgraph.tensors[qgraph.input_name]
    in_min, in_max = stats[qgraph.input_name]
    in_t.scale, in_t.zero_point = compute_asymmetric_qparams(in_min, in_max)
    in_t.dtype = DType.INT8
    in_t.update_byte_size()

    passthrough_ops = {
        OpType.MAXPOOL2D,
        OpType.AVGPOOL2D,
        OpType.GLOBAL_AVGPOOL,
        OpType.RESHAPE,
    }

    for op in qgraph.ops:
        out_t = qgraph.tensors[op.output]
        if op.op_type in passthrough_ops:
            src_t = qgraph.tensors[op.inputs[0]]
            out_t.scale = src_t.scale
            out_t.zero_point = src_t.zero_point
        elif op.op_type == OpType.SOFTMAX:
            out_t.scale = 1.0 / 256.0
            out_t.zero_point = -128
        else:
            r_min, r_max = stats[op.output]
            if op.act_type == ActType.RELU:
                r_min = 0.0
                r_max = max(r_max, 1e-6)
            elif op.act_type == ActType.RELU6:
                r_min = 0.0
                r_max = min(max(r_max, 1e-6), 6.0)
            out_t.scale, out_t.zero_point = compute_asymmetric_qparams(r_min, r_max)
        out_t.dtype = DType.INT8
        out_t.update_byte_size()

    # 第三步：量化权重、偏置并生成各算子定点参数
    for op in qgraph.ops:
        if op.op_type in (OpType.CONV2D, OpType.DWCONV2D, OpType.FC):
            in_act = qgraph.tensors[op.inputs[0]]
            w_t = qgraph.tensors[op.inputs[1]]
            b_t = qgraph.tensors[op.inputs[2]]
            out_act = qgraph.tensors[op.output]
            assert w_t.data is not None and b_t.data is not None

            w_fp32 = w_t.data.astype(np.float64)
            b_fp32 = b_t.data.astype(np.float64).reshape(-1)

            if op.op_type == OpType.CONV2D:
                # [OC, KH, KW, IC]，通道轴 0
                oc = w_fp32.shape[0]
                ch_axis = 0
            elif op.op_type == OpType.DWCONV2D:
                # 严格对齐 tw_format.h: [1, KH, KW, C]，通道轴 3
                ch_axis = ir.get_dw_channel_axis(ir.DW_WEIGHT_LAYOUT)
                oc = w_fp32.shape[ch_axis]
            else:
                # FC: [OC, IC]，通道轴 0
                oc = w_fp32.shape[0]
                ch_axis = 0

            w_q = np.zeros(w_fp32.shape, dtype=np.int8)
            b_q = np.zeros((oc,), dtype=np.int32)
            w_scales = np.zeros((oc,), dtype=np.float64)
            rq_arr = np.zeros((oc, 2), dtype=np.int32)

            for c in range(oc):
                w_slice = np.take(w_fp32, c, axis=ch_axis)
                max_abs = float(np.max(np.abs(w_slice)))
                if max_abs < 1e-12:
                    # 防止零权重通道丢失非零 BN 偏置
                    w_sc = max(abs(float(b_fp32[c])) / (in_act.scale * 1e4), 1e-5)
                    q_slice = np.zeros(w_slice.shape, dtype=np.int8)
                else:
                    w_sc = max_abs / 127.0
                    q_slice = np.clip(np.round(w_slice / w_sc), -127, 127).astype(np.int8)

                w_scales[c] = w_sc
                if ch_axis == 0:
                    w_q[c] = q_slice
                else:
                    w_q[:, :, :, c] = q_slice

                bias_scale = in_act.scale * w_sc
                b_val = int(round(float(b_fp32[c]) / bias_scale))
                b_q[c] = np.int32(max(-2147483648, min(2147483647, b_val)))

                real_mult = (in_act.scale * w_sc) / out_act.scale
                mult, shift = compute_q31_mult_shift(real_mult)
                rq_arr[c, 0] = np.int32(mult)
                rq_arr[c, 1] = np.int32(shift)

            w_t.dtype = DType.INT8
            w_t.data = w_q
            w_t.scale = float(np.max(w_scales)) if oc > 0 else 1.0
            w_t.zero_point = 0
            w_t.channel_scales = w_scales.astype(np.float32)
            w_t.update_byte_size()

            b_t.dtype = DType.INT32
            b_t.data = b_q
            b_t.scale = float(in_act.scale * w_t.scale)
            b_t.zero_point = 0
            b_t.update_byte_size()

            # 注册第 4 输入张量：逐通道重缩放参数 [OC, 2] (INT32)
            rq_name = qgraph._unique_name(f"{op.name}_rq")
            qgraph.add_const(rq_name, rq_arr, DType.INT32)
            if len(op.inputs) == 3:
                op.inputs.append(rq_name)
            else:
                op.inputs[3] = rq_name

            act_min, act_max = _compute_act_bounds(
                op.act_type, out_act.scale, out_act.zero_point
            )
            op.attrs["act_min"] = act_min
            op.attrs["act_max"] = act_max

        elif op.op_type == OpType.ADD:
            ta = qgraph.tensors[op.inputs[0]]
            tb = qgraph.tensors[op.inputs[1]]
            tout = qgraph.tensors[op.output]

            twice_max_scale = 2.0 * max(ta.scale, tb.scale)
            in_a_mult, in_a_shift = compute_q31_mult_shift(ta.scale / twice_max_scale)
            in_b_mult, in_b_shift = compute_q31_mult_shift(tb.scale / twice_max_scale)
            out_mult, out_shift = compute_q31_mult_shift(
                twice_max_scale / (float(1 << TW_ADD_LEFT_SHIFT) * tout.scale)
            )
            act_min, act_max = _compute_act_bounds(
                op.act_type, tout.scale, tout.zero_point
            )
            op.attrs.update(
                {
                    "input_a_mult": in_a_mult,
                    "input_a_shift": in_a_shift,
                    "input_b_mult": in_b_mult,
                    "input_b_shift": in_b_shift,
                    "out_mult": out_mult,
                    "out_shift": out_shift,
                    "act_min": act_min,
                    "act_max": act_max,
                }
            )

        elif op.op_type == OpType.SOFTMAX:
            tin = qgraph.tensors[op.inputs[0]]
            in_mult, in_shift = compute_q31_mult_shift(tin.scale * 256.0)
            diff_min = -int(math.ceil(12.0 / max(tin.scale, 1e-12)))
            diff_min = max(-255, min(0, diff_min))
            op.attrs.update(
                {
                    "input_mult": in_mult,
                    "input_shift": in_shift,
                    "diff_min": diff_min,
                }
            )

    qgraph.validate()
    return qgraph


def _sim_conv2d_int8(
    x_q: np.ndarray,
    in_zp: int,
    w_q: np.ndarray,
    b_q: np.ndarray,
    rq: np.ndarray,
    out_zp: int,
    attrs: Dict[str, int],
) -> np.ndarray:
    """纯整数 Conv2D 黄金仿真器（逐 bit 对齐 tw_ops.h 约定）。"""
    n, h, w, ic = x_q.shape
    oc, kh, kw, _ = w_q.shape
    sh, sw = attrs["stride_h"], attrs["stride_w"]
    ph, pw = attrs["pad_h"], attrs["pad_w"]
    dh, dw = attrs.get("dilation_h", 1), attrs.get("dilation_w", 1)
    act_min, act_max = attrs["act_min"], attrs["act_max"]

    eff_kh = (kh - 1) * dh + 1
    eff_kw = (kw - 1) * dw + 1

    # 空间越界位置填充 in_zp，使 (in_val - in_zp) 精确为 0
    if ph > 0 or pw > 0:
        xp = np.pad(
            x_q,
            ((0, 0), (ph, ph), (pw, pw), (0, 0)),
            mode="constant",
            constant_values=np.int8(in_zp),
        )
    else:
        xp = x_q

    win = sliding_window_view(xp, (eff_kh, eff_kw), axis=(1, 2))
    win = win[:, ::sh, ::sw, :, ::dh, ::dw]
    # [N, OH, OW, KH, KW, IC]
    win = np.transpose(win, (0, 1, 2, 4, 5, 3))
    oh, ow = win.shape[1], win.shape[2]
    col = win.reshape(n * oh * ow, kh * kw * ic).astype(np.int64) - np.int64(in_zp)
    w_mat = w_q.reshape(oc, kh * kw * ic).astype(np.int64)
    acc64 = col @ w_mat.T + b_q.astype(np.int64).reshape(1, oc)

    if np.any((acc64 < -2147483648) | (acc64 > 2147483647)):
        raise OverflowError("Conv2D INT32 累加器发生溢出！")

    acc32 = acc64.astype(np.int32)
    mult = rq[:, 0].reshape(1, oc)
    shift = rq[:, 1].reshape(1, oc)
    y = tw_requantize_q31_vec(acc32, mult, shift).astype(np.int64) + np.int64(out_zp)
    y = np.clip(y, act_min, act_max).astype(np.int8)
    return y.reshape(n, oh, ow, oc)


def _sim_dwconv2d_int8(
    x_q: np.ndarray,
    in_zp: int,
    w_q: np.ndarray,
    b_q: np.ndarray,
    rq: np.ndarray,
    out_zp: int,
    attrs: Dict[str, int],
) -> np.ndarray:
    """纯整数 DWConv2D 黄金仿真器（权重布局 [1, KH, KW, C]，逐 bit 对齐 tw_ops.h）。"""
    n, h, w, c = x_q.shape
    if ir.DW_WEIGHT_LAYOUT == "1_KH_KW_C":
        w_ckk = np.transpose(w_q[0], (2, 0, 1)).astype(np.int64)  # [C, KH, KW]
    else:
        w_ckk = w_q[:, :, :, 0].astype(np.int64)
    kh, kw = w_ckk.shape[1], w_ckk.shape[2]

    sh, sw = attrs["stride_h"], attrs["stride_w"]
    ph, pw = attrs["pad_h"], attrs["pad_w"]
    dh, dw = attrs.get("dilation_h", 1), attrs.get("dilation_w", 1)
    act_min, act_max = attrs["act_min"], attrs["act_max"]

    eff_kh = (kh - 1) * dh + 1
    eff_kw = (kw - 1) * dw + 1

    if ph > 0 or pw > 0:
        xp = np.pad(
            x_q,
            ((0, 0), (ph, ph), (pw, pw), (0, 0)),
            mode="constant",
            constant_values=np.int8(in_zp),
        )
    else:
        xp = x_q

    win = sliding_window_view(xp, (eff_kh, eff_kw), axis=(1, 2))
    # [N, OH, OW, C, KH, KW]
    win = win[:, ::sh, ::sw, :, ::dh, ::dw].astype(np.int64) - np.int64(in_zp)
    acc64 = np.sum(win * w_ckk[None, None, None, :, :, :], axis=(4, 5)) + b_q.astype(
        np.int64
    )[None, None, None, :]

    if np.any((acc64 < -2147483648) | (acc64 > 2147483647)):
        raise OverflowError("DWConv2D INT32 累加器发生溢出！")

    acc32 = acc64.astype(np.int32)
    mult = rq[:, 0].reshape(1, 1, 1, c)
    shift = rq[:, 1].reshape(1, 1, 1, c)
    y = tw_requantize_q31_vec(acc32, mult, shift).astype(np.int64) + np.int64(out_zp)
    return np.clip(y, act_min, act_max).astype(np.int8)


def _sim_fc_int8(
    x_q: np.ndarray,
    in_zp: int,
    w_q: np.ndarray,
    b_q: np.ndarray,
    rq: np.ndarray,
    out_zp: int,
    attrs: Dict[str, int],
) -> np.ndarray:
    """纯整数 FC 黄金仿真器（逐 bit 对齐 tw_ops.h）。"""
    n = x_q.shape[0]
    oc = w_q.shape[0]
    act_min, act_max = attrs["act_min"], attrs["act_max"]

    a64 = x_q.reshape(n, -1).astype(np.int64) - np.int64(in_zp)
    w64 = w_q.astype(np.int64)
    acc64 = a64 @ w64.T + b_q.astype(np.int64).reshape(1, oc)
    if np.any((acc64 < -2147483648) | (acc64 > 2147483647)):
        raise OverflowError("FC INT32 累加器发生溢出！")

    acc32 = acc64.astype(np.int32)
    mult = rq[:, 0].reshape(1, oc)
    shift = rq[:, 1].reshape(1, oc)
    y = tw_requantize_q31_vec(acc32, mult, shift).astype(np.int64) + np.int64(out_zp)
    return np.clip(y, act_min, act_max).astype(np.int8)


def _sim_pool2d_int8(x_q: np.ndarray, attrs: Dict[str, int], mode: str) -> np.ndarray:
    """纯整数 MaxPool2D / AvgPool2D 黄金仿真器（逐 bit 对齐 tw_ops.h）。"""
    n, h, w, c = x_q.shape
    kh, kw = attrs["kernel_h"], attrs["kernel_w"]
    sh, sw = attrs["stride_h"], attrs["stride_w"]
    ph, pw = attrs["pad_h"], attrs["pad_w"]
    oh = calc_conv_out_dim(h, kh, sh, ph, 1)
    ow = calc_conv_out_dim(w, kw, sw, pw, 1)

    if ph == 0 and pw == 0:
        win = sliding_window_view(x_q, (kh, kw), axis=(1, 2))
        win = win[:, ::sh, ::sw, :, :, :]
        if mode == "max":
            return np.max(win, axis=(4, 5)).astype(np.int8)
        sum32 = np.sum(win.astype(np.int32), axis=(4, 5), dtype=np.int32)
        avg = tw_div_round_i32_vec(sum32, kh * kw)
        return np.clip(avg, -128, 127).astype(np.int8)

    out = np.empty((n, oh, ow, c), dtype=np.int8)
    for oy in range(oh):
        ih0 = oy * sh - ph
        ih1 = ih0 + kh
        y0 = max(ih0, 0)
        y1 = min(ih1, h)
        for ox in range(ow):
            iw0 = ox * sw - pw
            iw1 = iw0 + kw
            x0 = max(iw0, 0)
            x1 = min(iw1, w)
            patch = x_q[:, y0:y1, x0:x1, :]
            if mode == "max":
                out[:, oy, ox, :] = np.max(patch, axis=(1, 2))
            else:
                cnt = (y1 - y0) * (x1 - x0)
                sum32 = np.sum(patch.astype(np.int32), axis=(1, 2), dtype=np.int32)
                avg = tw_div_round_i32_vec(sum32, cnt)
                out[:, oy, ox, :] = np.clip(avg, -128, 127).astype(np.int8)
    return out


def _sim_global_avgpool_int8(x_q: np.ndarray) -> np.ndarray:
    """纯整数 GlobalAvgPool 黄金仿真器（逐 bit 对齐 tw_ops.h）。"""
    _, h, w, _ = x_q.shape
    sum32 = np.sum(x_q.astype(np.int32), axis=(1, 2), keepdims=True, dtype=np.int32)
    avg = tw_div_round_i32_vec(sum32, h * w)
    return np.clip(avg, -128, 127).astype(np.int8)


def _sim_add_int8(
    a_q: np.ndarray,
    zp_a: int,
    b_q: np.ndarray,
    zp_b: int,
    zp_out: int,
    attrs: Dict[str, int],
) -> np.ndarray:
    """纯整数残差 ADD 黄金仿真器（严格按 tw_ops.h 7 步执行，逐 bit 一致）。"""
    scale_shift = np.int32(1 << TW_ADD_LEFT_SHIFT)
    raw_a = (a_q.astype(np.int32) - np.int32(zp_a)) * scale_shift
    raw_b = (b_q.astype(np.int32) - np.int32(zp_b)) * scale_shift
    scaled_a = tw_requantize_q31_vec(raw_a, attrs["input_a_mult"], attrs["input_a_shift"])
    scaled_b = tw_requantize_q31_vec(raw_b, attrs["input_b_mult"], attrs["input_b_shift"])
    raw_sum = (scaled_a.astype(np.int64) + scaled_b.astype(np.int64)).astype(np.int32)
    out_val = tw_requantize_q31_vec(
        raw_sum, attrs["out_mult"], attrs["out_shift"]
    ).astype(np.int64) + np.int64(zp_out)
    return np.clip(out_val, attrs["act_min"], attrs["act_max"]).astype(np.int8)


def _sim_softmax_int8(x_q: np.ndarray, attrs: Dict[str, int]) -> np.ndarray:
    """纯整数定点 Softmax 黄金仿真器（严格按 tw_ops.h 第 154-165 行逐 bit 实现）。"""
    orig_shape = x_q.shape
    c = orig_shape[-1]
    rows = x_q.reshape(-1, c)
    in_mult = int(attrs["input_mult"])
    in_shift = int(attrs["input_shift"])
    diff_min = int(attrs["diff_min"])

    max_val = np.max(rows, axis=1, keepdims=True).astype(np.int32)
    diff = rows.astype(np.int32) - max_val  # [-255, 0]
    q8 = tw_requantize_q31_vec(-diff, in_mult, in_shift)
    exp_vals = tw_exp_neg_q8_to_q16_vec(np.maximum(q8, 0))
    exp_vals = np.where(diff < diff_min, np.uint64(0), exp_vals)

    sum_exp = np.sum(exp_vals, axis=1, keepdims=True, dtype=np.uint64)
    # 至少存在一个 diff == 0 的元素，故 sum_exp >= 65535 >= 1
    prob_q8 = (exp_vals * np.uint64(256) + (sum_exp >> np.uint64(1))) // sum_exp
    out_i32 = prob_q8.astype(np.int64) - np.int64(128)
    return np.clip(out_i32, -128, 127).astype(np.int8).reshape(orig_shape)


def simulate_int8_graph(
    qgraph: Graph,
    x_int8: np.ndarray,
    return_intermediates: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, np.ndarray]]]:
    """执行全整数 INT8 黄金参考仿真（与 C 引擎逐 bit 100% 一致）。

    参数：
        qgraph: 已经过 quantize_graph 的全整数计算图。
        x_int8: 已量化好的 INT8 输入数组，形状匹配图输入（支持批量第一维 N >= 1）。
        return_intermediates: 若为 True，额外返回每层激活的 INT8 输出字典用于逐层排错。
    """
    qgraph.validate()
    x_arr = np.asarray(x_int8, dtype=np.int8)
    in_t = qgraph.tensors[qgraph.input_name]
    if x_arr.ndim == len(in_t.shape) - 1:
        x_arr = np.expand_dims(x_arr, axis=0)
    if tuple(x_arr.shape[1:]) != tuple(in_t.shape[1:]):
        raise ValueError(
            f"INT8 输入形状 {x_arr.shape} 与图输入 {in_t.shape} 不兼容"
        )

    env: Dict[str, np.ndarray] = {qgraph.input_name: x_arr}

    for op in qgraph.ops:
        out_t = qgraph.tensors[op.output]
        if op.op_type == OpType.CONV2D:
            in_t_op = qgraph.tensors[op.inputs[0]]
            w_q = qgraph.tensors[op.inputs[1]].data
            b_q = qgraph.tensors[op.inputs[2]].data
            rq = qgraph.tensors[op.inputs[3]].data
            assert w_q is not None and b_q is not None and rq is not None
            y = _sim_conv2d_int8(
                env[op.inputs[0]], in_t_op.zero_point, w_q, b_q, rq, out_t.zero_point, op.attrs
            )
        elif op.op_type == OpType.DWCONV2D:
            in_t_op = qgraph.tensors[op.inputs[0]]
            w_q = qgraph.tensors[op.inputs[1]].data
            b_q = qgraph.tensors[op.inputs[2]].data
            rq = qgraph.tensors[op.inputs[3]].data
            assert w_q is not None and b_q is not None and rq is not None
            y = _sim_dwconv2d_int8(
                env[op.inputs[0]], in_t_op.zero_point, w_q, b_q, rq, out_t.zero_point, op.attrs
            )
        elif op.op_type == OpType.FC:
            in_t_op = qgraph.tensors[op.inputs[0]]
            w_q = qgraph.tensors[op.inputs[1]].data
            b_q = qgraph.tensors[op.inputs[2]].data
            rq = qgraph.tensors[op.inputs[3]].data
            assert w_q is not None and b_q is not None and rq is not None
            y = _sim_fc_int8(
                env[op.inputs[0]], in_t_op.zero_point, w_q, b_q, rq, out_t.zero_point, op.attrs
            )
        elif op.op_type == OpType.MAXPOOL2D:
            y = _sim_pool2d_int8(env[op.inputs[0]], op.attrs, mode="max")
        elif op.op_type == OpType.AVGPOOL2D:
            y = _sim_pool2d_int8(env[op.inputs[0]], op.attrs, mode="avg")
        elif op.op_type == OpType.GLOBAL_AVGPOOL:
            y = _sim_global_avgpool_int8(env[op.inputs[0]])
        elif op.op_type == OpType.ADD:
            ta = qgraph.tensors[op.inputs[0]]
            tb = qgraph.tensors[op.inputs[1]]
            y = _sim_add_int8(
                env[op.inputs[0]],
                ta.zero_point,
                env[op.inputs[1]],
                tb.zero_point,
                out_t.zero_point,
                op.attrs,
            )
        elif op.op_type == OpType.SOFTMAX:
            y = _sim_softmax_int8(env[op.inputs[0]], op.attrs)
        elif op.op_type == OpType.RESHAPE:
            n_batch = env[op.inputs[0]].shape[0]
            y = env[op.inputs[0]].reshape((n_batch,) + out_t.shape[1:]).copy()
        else:
            raise ValueError(f"INT8 黄金仿真器不支持算子类型: {op.op_type}")

        env[op.output] = y

    res = env[qgraph.output_name]
    if return_intermediates:
        return res, env
    return res


def self_test_requantize_alignment() -> None:
    """交叉校验向量化与标量 tw_requantize_q31 在边界与随机样本上逐 bit 完全一致。"""
    rng = np.random.default_rng(2026)
    xs = np.concatenate(
        [
            np.array(
                [0, 1, -1, 127, -128, 32767, -32768, 2147483647, -2147483648],
                dtype=np.int32,
            ),
            rng.integers(-100000000, 100000000, size=500, dtype=np.int32),
        ]
    )
    mults = np.concatenate(
        [
            np.array(
                [0, 1073741824, 2147483647, 1610612736, 1500000000, 1073741824, 2147483647, 2147483647, 2147483647],
                dtype=np.int32,
            ),
            rng.integers(1 << 30, (1 << 31) - 1, size=500, dtype=np.int32),
        ]
    )
    shifts = np.concatenate(
        [
            np.array([0, 0, 5, 10, -5, -31, -35, 32, 40], dtype=np.int32),
            rng.integers(-35, 45, size=500, dtype=np.int32),
        ]
    )
    vec_res = tw_requantize_q31_vec(xs, mults, shifts)
    for i in range(len(xs)):
        ref = tw_requantize_q31(int(xs[i]), int(mults[i]), int(shifts[i]))
        if int(vec_res[i]) != ref:
            raise AssertionError(
                f"tw_requantize_q31 向量化与标量不一致: x={xs[i]}, m={mults[i]}, s={shifts[i]} "
                f"-> vec={vec_res[i]} vs scalar={ref}"
            )
