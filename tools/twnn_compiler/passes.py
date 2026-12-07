# -*- coding: utf-8 -*-
"""太微算核（TaiWei-NN）离线图优化与静态内存规划 Pass 模块。

包含两大核心编译优化 Pass：
1. 算子融合 Pass（fold_batchnorm_and_activation）：
   - 将 Conv2D/DWConv2D + BatchNorm 数学精确折叠为单卷积权重与偏置；
   - 将 Conv2D/DWConv2D/FC/ADD 紧邻的 ReLU/ReLU6 融合进算子融合激活标志；
   - 清理融合后不可达的死常量与中间激活张量。
2. 静态张量内存规划器（plan_static_arena）：
   - 对支持残差跳连分支的 DAG 计算图执行精确生命周期分析（Liveness Analysis）；
   - 按 16 字节对齐执行贪心区间装箱（Greedy-by-Size Interval Bin-Packing / Offset Reuse）；
   - 严格自校验并发存活张量地址零重叠，计算 naive_arena_size 与 arena_size 压缩比，
     并生成可读的 ASCII 内存复用排布图。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np

from . import ir
from .ir import ActType, Graph, MemType, OpNode, OpType, Tensor, evaluate_fp32


@dataclass
class FusionStats:
    """算子融合优化统计结果。"""

    folded_bn_count: int = 0
    fused_act_count: int = 0
    removed_tensors_count: int = 0
    ops_before: int = 0
    ops_after: int = 0


def _build_consumer_map(graph: Graph) -> Dict[str, List[int]]:
    """统计每个张量被哪些算子（按列表索引）消费。"""
    consumers: Dict[str, List[int]] = {name: [] for name in graph.tensors}
    for idx, op in enumerate(graph.ops):
        for inp in op.inputs:
            consumers.setdefault(inp, []).append(idx)
    return consumers


def _replace_tensor_references(graph: Graph, old_name: str, new_name: str) -> None:
    """将图中后续算子及图输出对 old_name 的引用全部替换为 new_name。"""
    for op in graph.ops:
        op.inputs = [new_name if inp == old_name else inp for inp in op.inputs]
    if graph.output_name == old_name:
        graph.output_name = new_name


def _remove_dead_tensors(graph: Graph) -> int:
    """清理不再被任何算子或图输入/输出引用的死张量。"""
    referenced: Set[str] = {graph.input_name, graph.output_name}
    for op in graph.ops:
        referenced.update(op.inputs)
        referenced.add(op.output)

    dead = [name for name in list(graph.tensors.keys()) if name not in referenced]
    for name in dead:
        del graph.tensors[name]
    return len(dead)


def _fold_bn_into_conv(graph: Graph, conv_op: OpNode, bn_op: OpNode) -> None:
    """将 BatchNorm 参数数学精确折叠进前驱 Conv2D/DWConv2D 的权重与偏置中。

    数学推导：
        设卷积输出 y_c = W_c * x + b_c，
        BN 输出 y'_c = gamma_c * (y_c - mean_c) / sqrt(var_c + eps) + beta_c
                    = (W_c * s_c) * x + ((b_c - mean_c) * s_c + beta_c)
        其中逐通道缩放系数 s_c = gamma_c / sqrt(var_c + eps)。
    使用 float64 中间精度计算后再转回 float32，最大限度减小舍入误差。
    """
    w_tensor = graph.tensors[conv_op.inputs[1]]
    b_tensor = graph.tensors[conv_op.inputs[2]]
    gamma = graph.tensors[bn_op.inputs[1]].data
    beta = graph.tensors[bn_op.inputs[2]].data
    mean = graph.tensors[bn_op.inputs[3]].data
    var = graph.tensors[bn_op.inputs[4]].data
    eps = float(bn_op.attrs.get("eps", 1e-5))

    assert (
        w_tensor.data is not None
        and b_tensor.data is not None
        and gamma is not None
        and beta is not None
        and mean is not None
        and var is not None
    )

    scale = gamma.astype(np.float64) / np.sqrt(var.astype(np.float64) + eps)
    w_fp64 = w_tensor.data.astype(np.float64)
    b_fp64 = b_tensor.data.astype(np.float64)

    if conv_op.op_type == OpType.CONV2D:
        # Conv2D 权重布局为 [OC, KH, KW, IC]，通道轴为 axis=0
        new_w = (w_fp64 * scale[:, None, None, None]).astype(np.float32)
    elif conv_op.op_type == OpType.DWCONV2D:
        ch_axis = ir.get_dw_channel_axis(ir.DW_WEIGHT_LAYOUT)
        reshape_dims = [1, 1, 1, 1]
        reshape_dims[ch_axis] = -1
        new_w = (w_fp64 * scale.reshape(reshape_dims)).astype(np.float32)
    else:
        raise ValueError(f"不支持向 {conv_op.op_type} 折叠 BatchNorm")

    new_b = (
        (b_fp64 - mean.astype(np.float64)) * scale + beta.astype(np.float64)
    ).astype(np.float32)

    w_tensor.data = new_w
    b_tensor.data = new_b
    w_tensor.update_byte_size()
    b_tensor.update_byte_size()


def fold_batchnorm_and_activation(graph: Graph) -> Tuple[Graph, FusionStats]:
    """执行算子融合优化 Pass（Conv/DWConv + BN 折叠 + 激活融合 + 死张量清理）。

    返回融合后的新计算图（不修改原图）及融合统计信息。
    """
    g = graph.clone()
    g.validate()
    stats = FusionStats(ops_before=len(g.ops))

    # 第一阶段：迭代折叠 Conv2D / DWConv2D -> BatchNorm
    changed = True
    while changed:
        changed = False
        consumers = _build_consumer_map(g)
        for i, op in enumerate(g.ops):
            if op.op_type not in (OpType.CONV2D, OpType.DWCONV2D):
                continue
            if op.act_type != ActType.NONE:
                # 已经有非线性激活的卷积不能再直接折叠后续 BN
                continue
            out_name = op.output
            if out_name == g.output_name:
                continue
            cons_indices = consumers.get(out_name, [])
            if len(cons_indices) != 1:
                continue
            bn_idx = cons_indices[0]
            bn_op = g.ops[bn_idx]
            if bn_op.op_type != OpType.BATCHNORM:
                continue

            _fold_bn_into_conv(g, op, bn_op)
            # 将对 BN 输出的下游引用重定向到卷积输出，并删除 BN 节点
            bn_out = bn_op.output
            _replace_tensor_references(g, bn_out, out_name)
            g.ops.pop(bn_idx)
            stats.folded_bn_count += 1
            changed = True
            break

    # 第二阶段：迭代融合 (Conv2D / DWConv2D / FC / ADD) -> ReLU / ReLU6
    fusable_producers = {OpType.CONV2D, OpType.DWCONV2D, OpType.FC, OpType.ADD}
    changed = True
    while changed:
        changed = False
        consumers = _build_consumer_map(g)
        for i, op in enumerate(g.ops):
            if op.op_type not in fusable_producers:
                continue
            if op.act_type != ActType.NONE:
                continue
            out_name = op.output
            if out_name == g.output_name:
                continue
            cons_indices = consumers.get(out_name, [])
            if len(cons_indices) != 1:
                continue
            act_idx = cons_indices[0]
            act_op = g.ops[act_idx]
            if act_op.op_type == OpType.RELU:
                op.act_type = ActType.RELU
            elif act_op.op_type == OpType.RELU6:
                op.act_type = ActType.RELU6
            else:
                continue

            act_out = act_op.output
            _replace_tensor_references(g, act_out, out_name)
            g.ops.pop(act_idx)
            stats.fused_act_count += 1
            changed = True
            break

    # 检查是否残留无法导出的虚拟算子
    for op in g.ops:
        if op.op_type in (OpType.BATCHNORM, OpType.RELU, OpType.RELU6):
            raise RuntimeError(
                f"算子融合后仍存在未消除的虚拟算子: {op.name} ({op.op_type.name})，"
                f"请检查该节点前驱是否支持融合或是否存在多分支共享输出。"
            )

    stats.removed_tensors_count = _remove_dead_tensors(g)
    stats.ops_after = len(g.ops)
    g.validate()
    g.metadata["fusion_stats"] = {
        "folded_bn_count": stats.folded_bn_count,
        "fused_act_count": stats.fused_act_count,
        "removed_tensors_count": stats.removed_tensors_count,
        "ops_before": stats.ops_before,
        "ops_after": stats.ops_after,
    }
    return g, stats


def verify_fusion_equivalence(
    graph_before: Graph,
    graph_after: Graph,
    sample_x: np.ndarray,
    atol: float = 1e-5,
) -> float:
    """比对融合前后计算图在相同 FP32 输入上的最大绝对误差，确保数学等价。"""
    y_before = evaluate_fp32(graph_before, sample_x)
    y_after = evaluate_fp32(graph_after, sample_x)
    assert isinstance(y_before, np.ndarray) and isinstance(y_after, np.ndarray)
    max_diff = float(np.max(np.abs(y_before - y_after)))
    if max_diff > atol:
        raise AssertionError(
            f"算子融合数学等价校验失败！最大绝对误差 {max_diff:.3e} 超过阈值 {atol:.3e}"
        )
    return max_diff


def _align_up(value: int, alignment: int) -> int:
    """将字节数向上对齐至 alignment 的整数倍。"""
    if alignment <= 1:
        return value
    return (value + alignment - 1) // alignment * alignment


def _intervals_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    """判断两个闭区间 [a_start, a_end] 与 [b_start, b_end] 是否存在交集。"""
    return a_start <= b_end and b_start <= a_end


def _compute_liveness(graph: Graph) -> List[Tensor]:
    """计算所有 ARENA 激活张量的精确存活区间 [first_write_op, last_read_op]。

    关键不变式（支持带残差跳连的任意 DAG）：
    1. 图输入张量在推理前已被外部写入，记 first_write_op = 0；
    2. 算子 i 的输出张量在时刻 i 写入，first_write_op = i，last_read_op 至少为 i；
    3. 算子 i 的所有 ARENA 输入张量在时刻 i 被读取，因此 last_read_op >= i；
       由此确保同一算子 i 的输入与输出生命周期在时刻 i 相交，绝不被分配到重叠地址；
    4. 图最终输出张量必须保留到推理完全结束供调用方读取，记 last_read_op = len(ops)。
    """
    arena_tensors: List[Tensor] = []
    num_ops = len(graph.ops)

    for t in graph.tensors.values():
        t.update_byte_size()
        if t.mem_type == MemType.ARENA:
            t.first_write_op = -1
            t.last_read_op = -1
            arena_tensors.append(t)

    in_t = graph.tensors[graph.input_name]
    if in_t.mem_type == MemType.ARENA:
        in_t.first_write_op = 0
        in_t.last_read_op = 0

    for op_idx, op in enumerate(graph.ops):
        for inp_name in op.inputs:
            inp_t = graph.tensors[inp_name]
            if inp_t.mem_type == MemType.ARENA:
                if inp_t.first_write_op < 0:
                    inp_t.first_write_op = 0
                inp_t.last_read_op = max(inp_t.last_read_op, op_idx)

        out_t = graph.tensors[op.output]
        if out_t.mem_type == MemType.ARENA:
            if out_t.first_write_op < 0:
                out_t.first_write_op = op_idx
            out_t.last_read_op = max(out_t.last_read_op, op_idx)

    out_final = graph.tensors[graph.output_name]
    if out_final.mem_type == MemType.ARENA:
        out_final.last_read_op = num_ops

    for t in arena_tensors:
        if t.first_write_op < 0 or t.last_read_op < t.first_write_op:
            raise RuntimeError(
                f"ARENA 张量 {t.name} 生命周期异常: [{t.first_write_op}, {t.last_read_op}]"
            )

    return arena_tensors


def plan_static_arena(graph: Graph, alignment: int = 16) -> Tuple[int, int, str]:
    """为计算图中全部 ARENA 激活张量规划静态复用内存偏移。

    算法：按对齐后字节大小降序排列（同尺寸按出生时刻升序）的贪心首次适应区间装箱
    （Greedy-by-Size Interval Bin-Packing），所有偏移满足 alignment（默认 16 字节）对齐。

    返回：
        (arena_size, naive_arena_size, ascii_report)
    """
    graph.validate()
    arena_tensors = _compute_liveness(graph)

    if not arena_tensors:
        graph.arena_size = 0
        graph.naive_arena_size = 0
        graph.arena_plan_report = "（无 ARENA 激活张量）"
        return 0, 0, graph.arena_plan_report

    # 计算朴素不复用峰值（每个张量独立占用 16B 对齐槽位之和）
    naive_size = sum(_align_up(t.byte_size, alignment) for t in arena_tensors)

    # 贪心顺序：大张量优先放置，大幅减少碎片空洞
    ordered = sorted(
        arena_tensors,
        key=lambda t: (-_align_up(t.byte_size, alignment), t.first_write_op, t.name),
    )

    placed: List[Tuple[Tensor, int, int]] = []  # (tensor, offset, aligned_size)

    for t in ordered:
        need = _align_up(t.byte_size, alignment)
        # 收集所有与当前张量生命周期重叠的已放置内存段
        occupied: List[Tuple[int, int]] = []
        for other, off, sz in placed:
            if _intervals_overlap(
                t.first_write_op,
                t.last_read_op,
                other.first_write_op,
                other.last_read_op,
            ):
                occupied.append((off, off + sz))

        occupied.sort(key=lambda seg: (seg[0], seg[1]))

        # 寻找最低的 16 字节对齐空隙
        candidate = 0
        for seg_start, seg_end in occupied:
            if candidate + need <= seg_start:
                break
            if seg_end > candidate:
                candidate = _align_up(seg_end, alignment)

        t.data_offset = candidate
        placed.append((t, candidate, need))

    arena_size = max(
        _align_up(t.data_offset + t.byte_size, alignment) for t in arena_tensors
    )

    # 严格冲突自校验：任意两个生命周期重叠的张量，物理地址区间必须严格不相交
    for i in range(len(arena_tensors)):
        a = arena_tensors[i]
        a_lo, a_hi = a.data_offset, a.data_offset + a.byte_size
        if a.data_offset % alignment != 0:
            raise AssertionError(
                f"张量 {a.name} 偏移 {a.data_offset} 未满足 {alignment} 字节对齐"
            )
        if a_hi > arena_size:
            raise AssertionError(
                f"张量 {a.name} 区间 [{a_lo}, {a_hi}) 超出 Arena 总大小 {arena_size}"
            )
        for j in range(i + 1, len(arena_tensors)):
            b = arena_tensors[j]
            if _intervals_overlap(
                a.first_write_op, a.last_read_op, b.first_write_op, b.last_read_op
            ):
                b_lo, b_hi = b.data_offset, b.data_offset + b.byte_size
                if a_lo < b_hi and b_lo < a_hi:
                    raise AssertionError(
                        f"静态内存规划发生并发覆盖冲突！\n"
                        f"  张量 A: {a.name} live=[{a.first_write_op},{a.last_read_op}] mem=[{a_lo},{a_hi})\n"
                        f"  张量 B: {b.name} live=[{b.first_write_op},{b.last_read_op}] mem=[{b_lo},{b_hi})"
                    )

    graph.arena_size = int(arena_size)
    graph.naive_arena_size = int(naive_size)
    report = format_arena_layout_ascii(graph, arena_tensors, alignment=alignment)
    graph.arena_plan_report = report
    return graph.arena_size, graph.naive_arena_size, report


def format_arena_layout_ascii(
    graph: Graph,
    arena_tensors: List[Tensor],
    alignment: int = 16,
    bar_width: int = 56,
) -> str:
    """生成清晰的中文 ASCII 静态内存生命周期与复用排布报告。"""
    naive = max(graph.naive_arena_size, 1)
    peak = graph.arena_size
    saved = max(graph.naive_arena_size - peak, 0)
    saved_pct = saved * 100.0 / naive
    total_ops = len(graph.ops)

    lines: List[str] = []
    lines.append("=" * 88)
    lines.append(
        f"【太微算核静态内存规划报告】模型: {graph.name} | 算子数: {total_ops} | 对齐: {alignment}B"
    )
    lines.append(
        f"  朴素总需求 (naive_arena_size): {graph.naive_arena_size:,} 字节"
    )
    lines.append(
        f"  复用后峰值 (arena_size)      : {peak:,} 字节 "
        f"（节省 {saved:,} 字节，静态 SRAM 压缩率 {saved_pct:.2f}%）"
    )
    lines.append("-" * 88)
    lines.append(
        f"{'张量名称':<22} {'形状':<16} {'大小(B)':>7} {'存活区间':>10} {'地址区间[起,止)':>18}  地址排布"
    )
    lines.append("-" * 88)

    sorted_by_birth = sorted(
        arena_tensors, key=lambda t: (t.first_write_op, t.data_offset, t.name)
    )
    scale_denom = max(peak, 1)
    for t in sorted_by_birth:
        lo = t.data_offset
        hi = t.data_offset + t.byte_size
        c0 = int(lo * bar_width / scale_denom)
        c1 = max(c0 + 1, int((hi * bar_width + scale_denom - 1) // scale_denom))
        c1 = min(c1, bar_width)
        bar = ["."] * bar_width
        fill_char = "#"
        if t.name == graph.input_name:
            fill_char = "I"
        elif t.name == graph.output_name:
            fill_char = "O"
        elif t.last_read_op - t.first_write_op > 1:
            # 跨多层存活（例如残差跳连分支张量）以 '+' 突出显示
            fill_char = "+"
        for k in range(c0, c1):
            bar[k] = fill_char
        shape_str = "x".join(str(d) for d in t.shape)
        live_str = f"[{t.first_write_op:>2},{t.last_read_op:>2}]"
        addr_str = f"[{lo:>5},{hi:>5})"
        lines.append(
            f"{t.name[:22]:<22} {shape_str:<16} {t.byte_size:>7} {live_str:>10} {addr_str:>18}  |{''.join(bar)}|"
        )

    lines.append("-" * 88)
    lines.append(
        "图例: I=模型输入  O=模型输出  +=跨步残差保活张量  #=常规复用张量  .=空闲区"
    )
    lines.append("=" * 88)
    return "\n".join(lines)
