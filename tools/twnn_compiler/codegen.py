# -*- coding: utf-8 -*-
"""太微算核（TaiWei-NN）二进制模型（.twnn）、C 头文件数组与测试集代码生成模块。

严格对齐 include/tw_format.h 与 include/tw_ops.h 全部结构体字节布局与小端编码：
  - tw_model_header_t : "<IHHIIIIIIIIIIHH3I" (64 bytes)
  - tw_tensor_desc_t  : "<BBBB4iIIfi3I"      (48 bytes)
  - tw_op_desc_t      : "<HBB4HHHII2I"       (32 bytes)
  - tw_conv2d_param_t : "<6HbbH"             (16 bytes)
  - tw_fc_param_t     : "<bbHI"              (8 bytes)
  - tw_pool2d_param_t : "<6HI"               (16 bytes)
  - tw_add_param_t    : "<6ibbH"             (28 bytes)
  - tw_softmax_param_t: "<3iI"               (16 bytes)
  - IEEE CRC32        : zlib.crc32(payload[64:]) & 0xFFFFFFFF
"""

from __future__ import annotations

import os
import struct
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .ir import DType, Graph, MemType, OpNode, OpType, Tensor
from .passes import (
    FusionStats,
    fold_batchnorm_and_activation,
    plan_static_arena,
    verify_fusion_equivalence,
)
from .quantizer import quantize_graph, self_test_requantize_alignment

# 严格对齐 tw_format.h 常量
TW_MAGIC: int = 0x4E4E5754  # "TWNN" 小端
TW_FORMAT_VERSION: int = 1
TW_HEADER_SIZE: int = 64
TW_SECTION_ALIGN: int = 16

# 结构体打包格式串与编译期自检断言
FMT_HEADER = "<IHHIIIIIIIIIIHH3I"
FMT_TENSOR_DESC = "<BBBB4iIIfi3I"
FMT_OP_DESC = "<HBB4HHHII2I"
FMT_CONV2D_PARAM = "<6HbbH"
FMT_FC_PARAM = "<bbHI"
FMT_POOL2D_PARAM = "<6HI"
FMT_ADD_PARAM = "<6ibbH"
FMT_SOFTMAX_PARAM = "<3iI"

# 测试集二进制格式头（32 字节）："TWTS"
TW_TEST_MAGIC: int = 0x53545754
FMT_TEST_HEADER = "<5IfiI"

assert struct.calcsize(FMT_HEADER) == 64
assert struct.calcsize(FMT_TENSOR_DESC) == 48
assert struct.calcsize(FMT_OP_DESC) == 32
assert struct.calcsize(FMT_CONV2D_PARAM) == 16
assert struct.calcsize(FMT_FC_PARAM) == 8
assert struct.calcsize(FMT_POOL2D_PARAM) == 16
assert struct.calcsize(FMT_ADD_PARAM) == 28
assert struct.calcsize(FMT_SOFTMAX_PARAM) == 16
assert struct.calcsize(FMT_TEST_HEADER) == 32


def _pad_to(buf: bytearray, alignment: int = TW_SECTION_ALIGN) -> None:
    """将字节缓冲区以 0x00 填充至 alignment 字节对齐。"""
    rem = len(buf) % alignment
    if rem != 0:
        buf.extend(b"\x00" * (alignment - rem))


def _pack_op_param(op: OpNode) -> bytes:
    """将算子私有参数按 tw_ops.h 契约打包为小端字节串。"""
    a = op.attrs
    if op.op_type in (OpType.CONV2D, OpType.DWCONV2D):
        return struct.pack(
            FMT_CONV2D_PARAM,
            int(a["stride_h"]),
            int(a["stride_w"]),
            int(a["pad_h"]),
            int(a["pad_w"]),
            int(a.get("dilation_h", 1)),
            int(a.get("dilation_w", 1)),
            int(a["act_min"]),
            int(a["act_max"]),
            0,
        )
    if op.op_type == OpType.FC:
        return struct.pack(
            FMT_FC_PARAM,
            int(a["act_min"]),
            int(a["act_max"]),
            0,
            0,
        )
    if op.op_type in (OpType.MAXPOOL2D, OpType.AVGPOOL2D):
        return struct.pack(
            FMT_POOL2D_PARAM,
            int(a["kernel_h"]),
            int(a["kernel_w"]),
            int(a["stride_h"]),
            int(a["stride_w"]),
            int(a["pad_h"]),
            int(a["pad_w"]),
            0,
        )
    if op.op_type == OpType.ADD:
        return struct.pack(
            FMT_ADD_PARAM,
            int(a["input_a_mult"]),
            int(a["input_a_shift"]),
            int(a["input_b_mult"]),
            int(a["input_b_shift"]),
            int(a["out_mult"]),
            int(a["out_shift"]),
            int(a["act_min"]),
            int(a["act_max"]),
            0,
        )
    if op.op_type == OpType.SOFTMAX:
        return struct.pack(
            FMT_SOFTMAX_PARAM,
            int(a["input_mult"]),
            int(a["input_shift"]),
            int(a["diff_min"]),
            0,
        )
    if op.op_type in (OpType.GLOBAL_AVGPOOL, OpType.RESHAPE):
        return b""
    raise ValueError(f"无法序列化未知算子类型的私有参数: {op.op_type}")


def serialize_twnn(qgraph: Graph) -> bytes:
    """将已量化并完成静态内存规划的计算图序列化为 .twnn 二进制字节流。"""
    qgraph.validate()

    tensor_names = list(qgraph.tensors.keys())
    tensor_idx_map: Dict[str, int] = {name: i for i, name in enumerate(tensor_names)}

    # 1. 构建常量权重池（每个常量张量 16 字节对齐，确保 INT32/SIMD 对齐访存）
    weight_pool = bytearray()
    for name in tensor_names:
        t = qgraph.tensors[name]
        t.update_byte_size()
        if t.mem_type == MemType.CONST:
            if t.data is None:
                raise ValueError(f"常量张量 {t.name} 缺少数据")
            _pad_to(weight_pool, TW_SECTION_ALIGN)
            t.data_offset = len(weight_pool)
            # 强制转为小端序连续字节流
            le_dtype = t.dtype.np_dtype.newbyteorder("<")
            raw = np.ascontiguousarray(t.data, dtype=le_dtype).tobytes()
            if len(raw) != t.byte_size:
                raise AssertionError(
                    f"常量张量 {t.name} 字节数不一致: {len(raw)} vs {t.byte_size}"
                )
            weight_pool.extend(raw)

    # 2. 构建算子参数池与算子描述符表
    param_pool = bytearray()
    op_table = bytearray()
    for op in qgraph.ops:
        if op.op_type > 9:
            raise ValueError(f"不允许将未融合虚拟算子写入 .twnn: {op.name}")
        p_bytes = _pack_op_param(op)
        if p_bytes:
            _pad_to(param_pool, 4)
            p_offset = len(param_pool)
            p_size = len(p_bytes)
            param_pool.extend(p_bytes)
        else:
            p_offset = 0
            p_size = 0

        num_inputs = len(op.inputs)
        if not (1 <= num_inputs <= 4):
            raise ValueError(f"算子 {op.name} 输入张量数 {num_inputs} 超出 1..4 范围")
        in_indices = [tensor_idx_map[inp] for inp in op.inputs]
        while len(in_indices) < 4:
            in_indices.append(0)
        out_idx = tensor_idx_map[op.output]

        op_table.extend(
            struct.pack(
                FMT_OP_DESC,
                int(op.op_type),
                int(op.act_type),
                int(num_inputs),
                in_indices[0],
                in_indices[1],
                in_indices[2],
                in_indices[3],
                out_idx,
                0,
                p_offset,
                p_size,
                0,
                0,
            )
        )

    # 3. 构建张量描述符表
    tensor_table = bytearray()
    for name in tensor_names:
        t = qgraph.tensors[name]
        ndim = len(t.shape)
        dims = list(t.shape)
        while len(dims) < 4:
            dims.append(1)
        tensor_table.extend(
            struct.pack(
                FMT_TENSOR_DESC,
                int(t.dtype),
                int(t.mem_type),
                int(ndim),
                0,
                int(dims[0]),
                int(dims[1]),
                int(dims[2]),
                int(dims[3]),
                int(t.data_offset),
                int(t.byte_size),
                float(t.scale),
                int(t.zero_point),
                0,
                0,
                0,
            )
        )

    # 4. 拼接载荷并对齐各段偏移（头部固定 64 字节，已满足 16 字节对齐）
    payload = bytearray()
    tensor_table_offset = TW_HEADER_SIZE + len(payload)
    payload.extend(tensor_table)
    _pad_to(payload, TW_SECTION_ALIGN)

    op_table_offset = TW_HEADER_SIZE + len(payload)
    payload.extend(op_table)
    _pad_to(payload, TW_SECTION_ALIGN)

    param_pool_offset = TW_HEADER_SIZE + len(payload)
    payload.extend(param_pool)
    _pad_to(payload, TW_SECTION_ALIGN)

    weight_pool_offset = TW_HEADER_SIZE + len(payload)
    payload.extend(weight_pool)
    _pad_to(payload, TW_SECTION_ALIGN)

    total_size = TW_HEADER_SIZE + len(payload)
    crc32_val = zlib.crc32(payload) & 0xFFFFFFFF

    header = struct.pack(
        FMT_HEADER,
        TW_MAGIC,
        TW_FORMAT_VERSION,
        0,
        total_size,
        crc32_val,
        len(tensor_names),
        len(qgraph.ops),
        int(qgraph.arena_size),
        int(qgraph.naive_arena_size),
        tensor_table_offset,
        op_table_offset,
        param_pool_offset,
        weight_pool_offset,
        tensor_idx_map[qgraph.input_name],
        tensor_idx_map[qgraph.output_name],
        0,
        0,
        0,
    )
    assert len(header) == TW_HEADER_SIZE
    return bytes(header) + bytes(payload)


def export_twnn(qgraph: Graph, out_path: str | os.PathLike[str]) -> bytes:
    """将量化计算图导出为 .twnn 二进制文件，并返回完整二进制内容。"""
    blob = serialize_twnn(qgraph)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return blob


def export_c_header(
    blob: bytes,
    out_path: str | os.PathLike[str],
    symbol_prefix: str,
    qgraph: Optional[Graph] = None,
) -> None:
    """将 .twnn 二进制数组导出为可直接烧录进 MCU Flash ROM 的 C 头文件。"""
    guard = f"TAIWEI_MODEL_{symbol_prefix.upper()}_H"
    arr_name = f"g_{symbol_prefix}_model_data"
    size_macro = f"{symbol_prefix.upper()}_MODEL_SIZE"
    arena_macro = f"{symbol_prefix.upper()}_ARENA_SIZE"
    naive_macro = f"{symbol_prefix.upper()}_NAIVE_ARENA_SIZE"

    lines: List[str] = []
    lines.append("/**")
    lines.append(f" * @file {Path(out_path).name}")
    lines.append(f" * @brief 【太微算核 / TaiWei-NN】自动生成的嵌入式 Flash 只读模型数组 ({symbol_prefix})")
    lines.append(" * 本文件由 tools/twnn_compiler/codegen.py 自动生成，请勿手工修改。")
    if qgraph is not None:
        lines.append(f" * 模型大小: {len(blob)} 字节 | 静态 Arena: {qgraph.arena_size} 字节 (朴素 {qgraph.naive_arena_size} 字节)")
        in_t = qgraph.tensors[qgraph.input_name]
        out_t = qgraph.tensors[qgraph.output_name]
        lines.append(f" * 输入张量: shape={in_t.shape}, scale={in_t.scale:.8g}, zp={in_t.zero_point}")
        lines.append(f" * 输出张量: shape={out_t.shape}, scale={out_t.scale:.8g}, zp={out_t.zero_point}")
    lines.append(" */")
    lines.append("")
    lines.append(f"#ifndef {guard}")
    lines.append(f"#define {guard}")
    lines.append("")
    lines.append("#include <stdint.h>")
    lines.append("")
    lines.extend([
        "#if !defined(TW_ALIGN16)",
        "#if defined(__CC_ARM)",
        "#define TW_ALIGN16 __align(16)",
        "#elif defined(__GNUC__) || defined(__clang__)",
        "#define TW_ALIGN16 __attribute__((aligned(16)))",
        "#elif defined(_MSC_VER)",
        "#define TW_ALIGN16 __declspec(align(16))",
        "#else",
        "#define TW_ALIGN16",
        "#endif",
        "#endif",
        "",
    ])
    lines.append(f"#define {size_macro} {len(blob)}U")
    if qgraph is not None:
        lines.append(f"#define {arena_macro} {qgraph.arena_size}U")
        lines.append(f"#define {naive_macro} {qgraph.naive_arena_size}U")
    lines.append("")
    lines.append(f"TW_ALIGN16 static const uint8_t {arr_name}[{size_macro}] = {{")

    cols = 12
    for i in range(0, len(blob), cols):
        chunk = blob[i : i + cols]
        hex_items = ", ".join(f"0x{b:02X}U" for b in chunk)
        comma = "," if (i + cols < len(blob)) else ""
        lines.append(f"    {hex_items}{comma}")

    lines.append("};")
    lines.append("")
    lines.append(f"#endif /* {guard} */")
    lines.append("")

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def export_test_dataset(
    out_path: str | os.PathLike[str],
    inputs_int8: np.ndarray,
    golden_outputs_int8: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    input_scale: float,
    input_zp: int,
) -> int:
    """导出紧凑二进制测试集与黄金参考输出（供 C 端 test_models / test_ops 逐样本对拍）。

    二进制格式（小端序）：
      - 头部 32 字节 ("<5IfiI"):
          uint32 magic (0x53545754 "TWTS")
          uint32 num_samples
          uint32 input_bytes
          uint32 output_bytes
          uint32 num_classes
          float  input_scale
          int32  input_zp
          uint32 flags (0)
      - 随后连续存放 num_samples 条样本记录，每条记录依次为：
          int32 label
          int8  input[input_bytes]
          int8  golden_output[output_bytes]
    """
    x = np.ascontiguousarray(inputs_int8, dtype=np.int8)
    y = np.ascontiguousarray(golden_outputs_int8, dtype=np.int8)
    lbl = np.ascontiguousarray(labels, dtype=np.int32).reshape(-1)
    n = int(x.shape[0])
    if y.shape[0] != n or lbl.shape[0] != n:
        raise ValueError(
            f"测试集样本数不一致: x={x.shape[0]}, y={y.shape[0]}, labels={lbl.shape[0]}"
        )

    in_bytes = int(x.size // n)
    out_bytes = int(y.size // n)

    buf = bytearray()
    buf.extend(
        struct.pack(
            FMT_TEST_HEADER,
            TW_TEST_MAGIC,
            n,
            in_bytes,
            out_bytes,
            int(num_classes),
            float(input_scale),
            int(input_zp),
            0,
        )
    )
    x_flat = x.reshape(n, in_bytes)
    y_flat = y.reshape(n, out_bytes)
    for i in range(n):
        buf.extend(struct.pack("<i", int(lbl[i])))
        buf.extend(x_flat[i].tobytes())
        buf.extend(y_flat[i].tobytes())

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return len(buf)


def calc_fp32_param_bytes(graph: Graph) -> int:
    """估算融合前/后原始 FP32 权重与偏置的总字节数（用于对比体积压缩比）。"""
    total = 0
    for t in graph.tensors.values():
        if t.mem_type == MemType.CONST and t.data is not None:
            total += int(t.num_elements) * 4
    return total


def compile_and_export(
    fp32_graph: Graph,
    calib_data: np.ndarray,
    twnn_path: str | os.PathLike[str],
    header_path: Optional[str | os.PathLike[str]] = None,
    symbol_prefix: str = "model",
    alignment: int = 16,
    verbose: bool = True,
) -> Tuple[Graph, bytes, FusionStats, float]:
    """端到端编译流水线：融合 -> 融合等价校验 -> INT8 校准量化 -> 静态内存规划 -> 导出。

    返回：
        (qgraph, twnn_bytes, fusion_stats, max_fusion_err)
    """
    self_test_requantize_alignment()

    # 1. 算子融合 Pass（Conv/DWConv + BN + ReLU/ReLU6）
    fused_graph, fusion_stats = fold_batchnorm_and_activation(fp32_graph)

    # 2. 数学等价性严格校验
    sample_check = calib_data[: min(16, len(calib_data))]
    max_fusion_err = verify_fusion_equivalence(
        fp32_graph, fused_graph, sample_check, atol=1e-4
    )

    # 3. 静态校准与 INT8 量化
    qgraph = quantize_graph(fused_graph, calib_data)

    # 4. 静态张量生命周期内存规划（16 字节对齐复用）
    arena_size, naive_arena_size, report = plan_static_arena(qgraph, alignment=alignment)

    # 5. 二进制序列化与导出
    blob = export_twnn(qgraph, twnn_path)
    if header_path is not None:
        export_c_header(blob, header_path, symbol_prefix=symbol_prefix, qgraph=qgraph)

    if verbose:
        fp32_bytes = calc_fp32_param_bytes(fp32_graph)
        ratio = fp32_bytes / max(len(blob), 1)
        print(
            f"[太微编译器] 模型 {qgraph.name} 编译完成：\n"
            f"  算子融合: {fusion_stats.ops_before} 层 -> {fusion_stats.ops_after} 层 "
            f"(折叠 BN={fusion_stats.folded_bn_count}, 融合激活={fusion_stats.fused_act_count}, "
            f"融合最大误差={max_fusion_err:.3e})\n"
            f"  模型体积: 原始 FP32 权重约 {fp32_bytes:,} B -> INT8 .twnn {len(blob):,} B "
            f"(压缩比 {ratio:.2f}x)\n"
            f"  静态内存: naive={naive_arena_size:,} B -> arena={arena_size:,} B "
            f"(节省 {(naive_arena_size - arena_size) * 100.0 / max(naive_arena_size, 1):.2f}%)"
        )
        print(report)

    return qgraph, blob, fusion_stats, max_fusion_err


def generate_unit_all_ops_artifacts(
    models_dir: str | os.PathLike[str],
    num_test_samples: int = 32,
    seed: int = 12345,
) -> Dict[str, object]:
    """生成全算子覆盖小型合成单元测试模型（unit_all_ops.twnn / _model.h / _test.bin）。

    单模型完整覆盖全部 9 个 C 算子与全部 3 种融合激活（NONE/RELU/RELU6）：
      Input [1, 8, 8, 3]
        -> Conv2D(3->8, 3x3, s=1, p=1) + BN + ReLU                [1, 8, 8, 8]
        -> DWConv2D(8, 3x3, s=1, p=1) + BN + ReLU6                [1, 8, 8, 8]
        -> Conv2D(8->8, 1x1, s=1, p=0) + BN (act=NONE)            [1, 8, 8, 8]
        -> Add(stem, branch) + ReLU (残差跳连与跨步保活测试)         [1, 8, 8, 8]
        -> MaxPool2D(2x2, s=2, p=0)                               [1, 4, 4, 8]
        -> Conv2D(8->8, 3x3, s=1, p=2, dilation=2) + BN (act=NONE)[1, 4, 4, 8] (含空洞卷积 + 正负输出)
        -> AvgPool2D(2x2, s=2, p=0)                               [1, 2, 2, 8] (测试正负值舍入除法)
        -> GlobalAvgPool                                          [1, 1, 1, 8]
        -> Reshape                                                [1, 8]
        -> FC(8->5, act=NONE)                                     [1, 5]
        -> Softmax                                                [1, 5]
    """
    from .quantizer import quantize_float_to_int8, simulate_int8_graph

    rng = np.random.default_rng(seed)
    g = Graph(name="unit_all_ops")
    x = g.add_input("input", (1, 8, 8, 3))

    # 1. Conv2D + BN + ReLU
    t = g.add_conv2d(
        "u_conv1",
        x,
        rng.normal(0.0, 0.35, size=(8, 3, 3, 3)).astype(np.float32),
        rng.normal(0.0, 0.05, size=(8,)).astype(np.float32),
        stride=(1, 1),
        pad=(1, 1),
    )
    t = g.add_batchnorm(
        "u_bn1",
        t,
        rng.uniform(0.7, 1.3, size=(8,)).astype(np.float32),
        rng.normal(0.1, 0.1, size=(8,)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(8,)).astype(np.float32),
        rng.uniform(0.5, 1.5, size=(8,)).astype(np.float32),
    )
    stem = g.add_relu("u_relu1", t)

    # 2. DWConv2D + BN + ReLU6
    b = g.add_dwconv2d(
        "u_dw1",
        stem,
        rng.normal(0.0, 0.45, size=(1, 3, 3, 8)).astype(np.float32),
        rng.normal(0.0, 0.05, size=(8,)).astype(np.float32),
        stride=(1, 1),
        pad=(1, 1),
    )
    b = g.add_batchnorm(
        "u_bn2",
        b,
        rng.uniform(0.8, 1.4, size=(8,)).astype(np.float32),
        rng.uniform(0.2, 1.2, size=(8,)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(8,)).astype(np.float32),
        rng.uniform(0.4, 1.2, size=(8,)).astype(np.float32),
    )
    b = g.add_relu6("u_relu6", b)

    # 3. 1x1 Conv2D + BN (act=NONE)
    b = g.add_conv2d(
        "u_pw1",
        b,
        rng.normal(0.0, 0.35, size=(8, 1, 1, 8)).astype(np.float32),
        rng.normal(0.0, 0.05, size=(8,)).astype(np.float32),
        stride=(1, 1),
        pad=(0, 0),
    )
    b = g.add_batchnorm(
        "u_bn3",
        b,
        rng.uniform(0.7, 1.3, size=(8,)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(8,)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(8,)).astype(np.float32),
        rng.uniform(0.5, 1.5, size=(8,)).astype(np.float32),
    )

    # 4. Add + ReLU (残差跳连)
    t = g.add_add("u_add", stem, b)
    t = g.add_relu("u_add_relu", t)

    # 5. MaxPool2D
    t = g.add_maxpool2d("u_maxpool", t, kernel=(2, 2), stride=(2, 2), pad=(0, 0))

    # 6. Dilated Conv2D + BN (act=NONE，保留正负值以充分测试 AvgPool2D 有符号舍入除法)
    t = g.add_conv2d(
        "u_dil_conv",
        t,
        rng.normal(0.0, 0.35, size=(8, 3, 3, 8)).astype(np.float32),
        rng.normal(0.0, 0.1, size=(8,)).astype(np.float32),
        stride=(1, 1),
        pad=(2, 2),
        dilation=(2, 2),
    )
    t = g.add_batchnorm(
        "u_bn4",
        t,
        rng.uniform(0.8, 1.2, size=(8,)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(8,)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(8,)).astype(np.float32),
        rng.uniform(0.5, 1.5, size=(8,)).astype(np.float32),
    )

    # 7. AvgPool2D -> GlobalAvgPool -> Reshape -> FC -> Softmax
    t = g.add_avgpool2d("u_avgpool", t, kernel=(2, 2), stride=(2, 2), pad=(0, 0))
    t = g.add_global_avgpool("u_gap", t)
    t = g.add_reshape("u_reshape", t, (1, 8))
    t = g.add_fc(
        "u_fc",
        t,
        rng.normal(0.0, 0.6, size=(5, 8)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(5,)).astype(np.float32),
    )
    out = g.add_softmax("u_softmax", t, out_name="unit_probs")
    g.set_output(out)

    calib_x = rng.normal(0.0, 1.2, size=(64, 8, 8, 3)).astype(np.float32)

    out_dir = Path(models_dir)
    twnn_path = out_dir / "unit_all_ops.twnn"
    header_path = out_dir / "unit_all_ops_model.h"
    test_bin_path = out_dir / "unit_all_ops_test.bin"

    qgraph, blob, fusion_stats, max_fusion_err = compile_and_export(
        fp32_graph=g,
        calib_data=calib_x,
        twnn_path=twnn_path,
        header_path=header_path,
        symbol_prefix="unit_all_ops",
        alignment=16,
        verbose=True,
    )

    # 构造覆盖正负边界极值与随机分布的 32 条测试样本
    in_t = qgraph.tensors[qgraph.input_name]
    test_f32 = rng.normal(0.0, 1.4, size=(num_test_samples, 8, 8, 3)).astype(np.float32)
    test_q = quantize_float_to_int8(test_f32, in_t.scale, in_t.zero_point)
    # 前 4 条专门注入边界极值（全 -128、全 127、全 zero_point、棋盘格极值）
    test_q[0] = -128
    test_q[1] = 127
    test_q[2] = np.int8(in_t.zero_point)
    test_q[3] = np.where((np.arange(8 * 8 * 3).reshape(8, 8, 3) % 2) == 0, 127, -128).astype(
        np.int8
    )

    golden_out_q = simulate_int8_graph(qgraph, test_q)
    assert isinstance(golden_out_q, np.ndarray)
    labels = np.argmax(golden_out_q, axis=1).astype(np.int32)

    bin_bytes = export_test_dataset(
        out_path=test_bin_path,
        inputs_int8=test_q,
        golden_outputs_int8=golden_out_q,
        labels=labels,
        num_classes=5,
        input_scale=in_t.scale,
        input_zp=in_t.zero_point,
    )
    print(
        f"[全算子单元测试模型导出完成]\n"
        f"  - {twnn_path} ({len(blob):,} 字节)\n"
        f"  - {header_path}\n"
        f"  - {test_bin_path} ({bin_bytes:,} 字节, {num_test_samples} 条样本, 覆盖 9 种算子与 3 种激活)"
    )
    return {
        "twnn_bytes": len(blob),
        "arena_size": qgraph.arena_size,
        "naive_arena_size": qgraph.naive_arena_size,
        "num_ops": len(qgraph.ops),
        "fusion_max_err": max_fusion_err,
        "test_bin_bytes": bin_bytes,
    }


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    generate_unit_all_ops_artifacts(project_root / "models")

