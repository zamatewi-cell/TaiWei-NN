# -*- coding: utf-8 -*-
"""太微算核（TaiWei-NN）离线编译器中间表示（IR）模块。

本模块定义了计算图、张量描述符、算子描述符以及纯 NumPy 的 FP32 参考求值器，
用于支持后续的算子融合（Conv/DWConv + BN + ReLU）、静态内存生命周期规划、
INT8 量化校准以及 .twnn 二进制代码生成。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class DType(IntEnum):
    """张量数据类型枚举（严格对齐 include/tw_format.h）。"""

    INT8 = 1
    INT32 = 2
    FP32 = 3

    @property
    def itemsize(self) -> int:
        """返回单个元素占用的字节数。"""
        if self == DType.INT8:
            return 1
        if self in (DType.INT32, DType.FP32):
            return 4
        raise ValueError(f"不支持的数据类型: {self}")

    @property
    def np_dtype(self) -> np.dtype:
        """返回对应的 NumPy 数据类型。"""
        if self == DType.INT8:
            return np.dtype(np.int8)
        if self == DType.INT32:
            return np.dtype(np.int32)
        if self == DType.FP32:
            return np.dtype(np.float32)
        raise ValueError(f"不支持的数据类型: {self}")


class MemType(IntEnum):
    """张量存储区域类型枚举（严格对齐 include/tw_format.h）。"""

    ARENA = 0  # 运行期激活张量，位于静态分配的 Arena SRAM 中
    CONST = 1  # 编译期常量张量（权重、偏置、重缩放参数），位于权重池/Flash 中


class OpType(IntEnum):
    """算子类型枚举（1..9 严格对齐 include/tw_format.h；100+ 为离线融合用虚拟算子）。"""

    CONV2D = 1
    DWCONV2D = 2
    FC = 3
    MAXPOOL2D = 4
    AVGPOOL2D = 5
    GLOBAL_AVGPOOL = 6
    ADD = 7
    SOFTMAX = 8
    RESHAPE = 9

    # 离线图优化阶段专用虚拟算子（在融合 Pass 中消除，严禁导出至 .twnn）
    BATCHNORM = 101
    RELU = 102
    RELU6 = 103


class ActType(IntEnum):
    """融合激活函数类型枚举（严格对齐 include/tw_format.h）。"""

    NONE = 0
    RELU = 1
    RELU6 = 2


# 深度可分离卷积权重内存排布标识（严格对齐 include/tw_format.h 与 tw_ops.h）：
# "1_KH_KW_C" 表示 [1, KH, KW, C]，与 NHWC 输入通道 C 连续对齐。
DW_WEIGHT_LAYOUT: str = "1_KH_KW_C"


def calc_conv_out_dim(
    in_dim: int, kernel: int, stride: int, pad: int, dilation: int = 1
) -> int:
    """计算 2D 卷积或池化在单一空间维度的输出尺寸。"""
    eff_k = (kernel - 1) * dilation + 1
    out_dim = (in_dim + 2 * pad - eff_k) // stride + 1
    if out_dim <= 0:
        raise ValueError(
            f"无效的卷积/池化输出尺寸: in={in_dim}, k={kernel}, s={stride}, "
            f"p={pad}, d={dilation} -> {out_dim}"
        )
    return int(out_dim)


def get_dw_channel_axis(layout: str = DW_WEIGHT_LAYOUT) -> int:
    """返回 DWConv2D 权重张量中对应通道 C 的轴索引。"""
    if layout == "C_KH_KW_1":
        return 0
    if layout == "1_KH_KW_C":
        return 3
    raise ValueError(f"未知的 DWConv2D 权重排布: {layout}")


@dataclass
class Tensor:
    """计算图张量节点描述。"""

    name: str
    shape: Tuple[int, ...]
    dtype: DType = DType.FP32
    mem_type: MemType = MemType.ARENA
    data: Optional[np.ndarray] = None

    # 量化参数（逐张量量化时直接写入 .twnn；逐通道权重额外保留 channel_scales）
    scale: float = 1.0
    zero_point: int = 0
    channel_scales: Optional[np.ndarray] = None

    # 内存布局结果（由静态内存规划器与代码生成器填充）
    data_offset: int = 0
    byte_size: int = 0

    # 静态生命周期分析区间 [first_write_op, last_read_op]（仅 ARENA 张量有效）
    first_write_op: int = -1
    last_read_op: int = -1

    def __post_init__(self) -> None:
        self.shape = tuple(int(d) for d in self.shape)
        if not (1 <= len(self.shape) <= 4):
            raise ValueError(f"张量 {self.name} 维度必须在 1..4 之间，当前为 {self.shape}")
        if self.data is not None:
            self.data = np.asarray(self.data)
            if tuple(self.data.shape) != self.shape:
                raise ValueError(
                    f"常量张量 {self.name} 数据形状 {self.data.shape} 与声明 {self.shape} 不一致"
                )
        self.update_byte_size()

    @property
    def num_elements(self) -> int:
        """返回张量元素总数。"""
        n = 1
        for d in self.shape:
            n *= int(d)
        return n

    def update_byte_size(self) -> int:
        """根据当前形状与数据类型重新计算字节大小。"""
        self.byte_size = self.num_elements * self.dtype.itemsize
        return self.byte_size


@dataclass
class OpNode:
    """计算图算子节点描述。"""

    name: str
    op_type: OpType
    inputs: List[str]
    output: str
    act_type: ActType = ActType.NONE
    attrs: Dict[str, Any] = field(default_factory=dict)


class Graph:
    """太微算核（TaiWei-NN）有向无环计算图（DAG）容器。"""

    def __init__(self, name: str = "taiwei_model") -> None:
        self.name: str = name
        self.tensors: Dict[str, Tensor] = {}
        self.ops: List[OpNode] = []
        self.input_name: str = ""
        self.output_name: str = ""

        # 静态内存规划统计信息
        self.arena_size: int = 0
        self.naive_arena_size: int = 0
        self.arena_plan_report: str = ""

        # 模型元信息（例如融合前后误差、量化配置等）
        self.metadata: Dict[str, Any] = {}

    def clone(self) -> "Graph":
        """深拷贝当前计算图，避免编译 Pass 破坏原始图。"""
        return copy.deepcopy(self)

    def _unique_name(self, prefix: str) -> str:
        if prefix not in self.tensors:
            return prefix
        idx = 1
        while f"{prefix}_{idx}" in self.tensors:
            idx += 1
        return f"{prefix}_{idx}"

    def add_tensor(self, tensor: Tensor) -> Tensor:
        """向计算图注册一个张量。"""
        if tensor.name in self.tensors:
            raise ValueError(f"张量名称重复: {tensor.name}")
        self.tensors[tensor.name] = tensor
        return tensor

    def add_input(
        self, name: str, shape: Sequence[int], dtype: DType = DType.FP32
    ) -> str:
        """声明计算图唯一输入激活张量（标准 NHWC 4D 形状）。"""
        t = Tensor(name=name, shape=tuple(shape), dtype=dtype, mem_type=MemType.ARENA)
        self.add_tensor(t)
        self.input_name = name
        return name

    def add_const(
        self, name: str, data: np.ndarray, dtype: DType = DType.FP32
    ) -> str:
        """注册常量张量（权重、偏置、BN 参数、重缩放参数等）。"""
        arr = np.asarray(data, dtype=dtype.np_dtype)
        t = Tensor(
            name=name,
            shape=arr.shape,
            dtype=dtype,
            mem_type=MemType.CONST,
            data=arr,
        )
        self.add_tensor(t)
        return name

    def set_output(self, tensor_name: str) -> None:
        """设置计算图最终输出张量名称。"""
        if tensor_name not in self.tensors:
            raise KeyError(f"未知输出张量: {tensor_name}")
        self.output_name = tensor_name

    def add_conv2d(
        self,
        name: str,
        x_name: str,
        weight: np.ndarray,
        bias: Optional[np.ndarray] = None,
        stride: Tuple[int, int] = (1, 1),
        pad: Tuple[int, int] = (0, 0),
        dilation: Tuple[int, int] = (1, 1),
        act_type: ActType = ActType.NONE,
        out_name: Optional[str] = None,
    ) -> str:
        """添加 2D 卷积算子（输入 NHWC，权重 [OC, KH, KW, IC]）。"""
        x_t = self.tensors[x_name]
        if len(x_t.shape) != 4:
            raise ValueError(f"Conv2D {name} 输入必须为 4D NHWC，当前 {x_t.shape}")
        n, h, w, ic = x_t.shape
        w_arr = np.asarray(weight, dtype=np.float32)
        if w_arr.ndim != 4 or w_arr.shape[3] != ic:
            raise ValueError(
                f"Conv2D {name} 权重形状应为 [OC, KH, KW, {ic}]，当前 {w_arr.shape}"
            )
        oc, kh, kw, _ = w_arr.shape
        if bias is None:
            b_arr = np.zeros((oc,), dtype=np.float32)
        else:
            b_arr = np.asarray(bias, dtype=np.float32).reshape((oc,))

        sh, sw = int(stride[0]), int(stride[1])
        ph, pw = int(pad[0]), int(pad[1])
        dh, dw = int(dilation[0]), int(dilation[1])
        oh = calc_conv_out_dim(h, kh, sh, ph, dh)
        ow = calc_conv_out_dim(w, kw, sw, pw, dw)

        w_name = self.add_const(self._unique_name(f"{name}_w"), w_arr, DType.FP32)
        b_name = self.add_const(self._unique_name(f"{name}_b"), b_arr, DType.FP32)
        y_name = out_name or self._unique_name(f"{name}_out")
        self.add_tensor(Tensor(name=y_name, shape=(n, oh, ow, oc), dtype=DType.FP32))

        self.ops.append(
            OpNode(
                name=name,
                op_type=OpType.CONV2D,
                inputs=[x_name, w_name, b_name],
                output=y_name,
                act_type=act_type,
                attrs={
                    "stride_h": sh,
                    "stride_w": sw,
                    "pad_h": ph,
                    "pad_w": pw,
                    "dilation_h": dh,
                    "dilation_w": dw,
                },
            )
        )
        return y_name

    def add_dwconv2d(
        self,
        name: str,
        x_name: str,
        weight: np.ndarray,
        bias: Optional[np.ndarray] = None,
        stride: Tuple[int, int] = (1, 1),
        pad: Tuple[int, int] = (0, 0),
        dilation: Tuple[int, int] = (1, 1),
        act_type: ActType = ActType.NONE,
        out_name: Optional[str] = None,
    ) -> str:
        """添加深度可分离卷积（DWConv2D）算子。

        权重传入默认与 DW_WEIGHT_LAYOUT 对齐：
        - 若 DW_WEIGHT_LAYOUT == "C_KH_KW_1"：形状为 [C, KH, KW, 1]
        - 若 DW_WEIGHT_LAYOUT == "1_KH_KW_C"：形状为 [1, KH, KW, C]
        """
        x_t = self.tensors[x_name]
        if len(x_t.shape) != 4:
            raise ValueError(f"DWConv2D {name} 输入必须为 4D NHWC，当前 {x_t.shape}")
        n, h, w, c = x_t.shape
        w_arr = np.asarray(weight, dtype=np.float32)
        if DW_WEIGHT_LAYOUT == "C_KH_KW_1":
            if w_arr.ndim != 4 or w_arr.shape[0] != c or w_arr.shape[3] != 1:
                raise ValueError(
                    f"DWConv2D {name} 权重形状应为 [{c}, KH, KW, 1]，当前 {w_arr.shape}"
                )
            _, kh, kw, _ = w_arr.shape
        elif DW_WEIGHT_LAYOUT == "1_KH_KW_C":
            if w_arr.ndim != 4 or w_arr.shape[0] != 1 or w_arr.shape[3] != c:
                raise ValueError(
                    f"DWConv2D {name} 权重形状应为 [1, KH, KW, {c}]，当前 {w_arr.shape}"
                )
            _, kh, kw, _ = w_arr.shape
        else:
            raise ValueError(f"不支持的 DW_WEIGHT_LAYOUT: {DW_WEIGHT_LAYOUT}")

        if bias is None:
            b_arr = np.zeros((c,), dtype=np.float32)
        else:
            b_arr = np.asarray(bias, dtype=np.float32).reshape((c,))

        sh, sw = int(stride[0]), int(stride[1])
        ph, pw = int(pad[0]), int(pad[1])
        dh, dw = int(dilation[0]), int(dilation[1])
        oh = calc_conv_out_dim(h, kh, sh, ph, dh)
        ow = calc_conv_out_dim(w, kw, sw, pw, dw)

        w_name = self.add_const(self._unique_name(f"{name}_w"), w_arr, DType.FP32)
        b_name = self.add_const(self._unique_name(f"{name}_b"), b_arr, DType.FP32)
        y_name = out_name or self._unique_name(f"{name}_out")
        self.add_tensor(Tensor(name=y_name, shape=(n, oh, ow, c), dtype=DType.FP32))

        self.ops.append(
            OpNode(
                name=name,
                op_type=OpType.DWCONV2D,
                inputs=[x_name, w_name, b_name],
                output=y_name,
                act_type=act_type,
                attrs={
                    "stride_h": sh,
                    "stride_w": sw,
                    "pad_h": ph,
                    "pad_w": pw,
                    "dilation_h": dh,
                    "dilation_w": dw,
                },
            )
        )
        return y_name

    def add_batchnorm(
        self,
        name: str,
        x_name: str,
        gamma: np.ndarray,
        beta: np.ndarray,
        running_mean: np.ndarray,
        running_var: np.ndarray,
        eps: float = 1e-5,
        out_name: Optional[str] = None,
    ) -> str:
        """添加 BatchNorm 虚拟算子（将在离线优化 Pass 中精确折叠到前置卷积）。"""
        x_t = self.tensors[x_name]
        c = x_t.shape[-1]
        g_arr = np.asarray(gamma, dtype=np.float32).reshape((c,))
        b_arr = np.asarray(beta, dtype=np.float32).reshape((c,))
        m_arr = np.asarray(running_mean, dtype=np.float32).reshape((c,))
        v_arr = np.asarray(running_var, dtype=np.float32).reshape((c,))

        g_name = self.add_const(self._unique_name(f"{name}_gamma"), g_arr, DType.FP32)
        bt_name = self.add_const(self._unique_name(f"{name}_beta"), b_arr, DType.FP32)
        m_name = self.add_const(self._unique_name(f"{name}_mean"), m_arr, DType.FP32)
        v_name = self.add_const(self._unique_name(f"{name}_var"), v_arr, DType.FP32)
        y_name = out_name or self._unique_name(f"{name}_out")
        self.add_tensor(Tensor(name=y_name, shape=x_t.shape, dtype=DType.FP32))

        self.ops.append(
            OpNode(
                name=name,
                op_type=OpType.BATCHNORM,
                inputs=[x_name, g_name, bt_name, m_name, v_name],
                output=y_name,
                attrs={"eps": float(eps)},
            )
        )
        return y_name

    def add_relu(self, name: str, x_name: str, out_name: Optional[str] = None) -> str:
        """添加独立 ReLU 激活节点（在融合 Pass 中将并入前驱卷积/全连接/加法算子）。"""
        x_t = self.tensors[x_name]
        y_name = out_name or self._unique_name(f"{name}_out")
        self.add_tensor(Tensor(name=y_name, shape=x_t.shape, dtype=DType.FP32))
        self.ops.append(
            OpNode(name=name, op_type=OpType.RELU, inputs=[x_name], output=y_name)
        )
        return y_name

    def add_relu6(self, name: str, x_name: str, out_name: Optional[str] = None) -> str:
        """添加独立 ReLU6 激活节点（在融合 Pass 中将并入前驱算子）。"""
        x_t = self.tensors[x_name]
        y_name = out_name or self._unique_name(f"{name}_out")
        self.add_tensor(Tensor(name=y_name, shape=x_t.shape, dtype=DType.FP32))
        self.ops.append(
            OpNode(name=name, op_type=OpType.RELU6, inputs=[x_name], output=y_name)
        )
        return y_name

    def add_fc(
        self,
        name: str,
        x_name: str,
        weight: np.ndarray,
        bias: Optional[np.ndarray] = None,
        act_type: ActType = ActType.NONE,
        out_name: Optional[str] = None,
    ) -> str:
        """添加全连接（Fully Connected）算子，权重布局 [OC, IC]。"""
        x_t = self.tensors[x_name]
        n = x_t.shape[0]
        ic = x_t.num_elements // n
        w_arr = np.asarray(weight, dtype=np.float32)
        if w_arr.ndim != 2 or w_arr.shape[1] != ic:
            raise ValueError(
                f"FC {name} 权重形状应为 [OC, {ic}]，当前 {w_arr.shape}"
            )
        oc = w_arr.shape[0]
        if bias is None:
            b_arr = np.zeros((oc,), dtype=np.float32)
        else:
            b_arr = np.asarray(bias, dtype=np.float32).reshape((oc,))

        w_name = self.add_const(self._unique_name(f"{name}_w"), w_arr, DType.FP32)
        b_name = self.add_const(self._unique_name(f"{name}_b"), b_arr, DType.FP32)
        y_name = out_name or self._unique_name(f"{name}_out")
        self.add_tensor(Tensor(name=y_name, shape=(n, oc), dtype=DType.FP32))

        self.ops.append(
            OpNode(
                name=name,
                op_type=OpType.FC,
                inputs=[x_name, w_name, b_name],
                output=y_name,
                act_type=act_type,
            )
        )
        return y_name

    def add_maxpool2d(
        self,
        name: str,
        x_name: str,
        kernel: Tuple[int, int] = (2, 2),
        stride: Optional[Tuple[int, int]] = None,
        pad: Tuple[int, int] = (0, 0),
        out_name: Optional[str] = None,
    ) -> str:
        """添加 2D 最大池化算子。"""
        x_t = self.tensors[x_name]
        n, h, w, c = x_t.shape
        kh, kw = int(kernel[0]), int(kernel[1])
        sh, sw = (kh, kw) if stride is None else (int(stride[0]), int(stride[1]))
        ph, pw = int(pad[0]), int(pad[1])
        oh = calc_conv_out_dim(h, kh, sh, ph, 1)
        ow = calc_conv_out_dim(w, kw, sw, pw, 1)

        y_name = out_name or self._unique_name(f"{name}_out")
        self.add_tensor(Tensor(name=y_name, shape=(n, oh, ow, c), dtype=DType.FP32))
        self.ops.append(
            OpNode(
                name=name,
                op_type=OpType.MAXPOOL2D,
                inputs=[x_name],
                output=y_name,
                attrs={
                    "kernel_h": kh,
                    "kernel_w": kw,
                    "stride_h": sh,
                    "stride_w": sw,
                    "pad_h": ph,
                    "pad_w": pw,
                },
            )
        )
        return y_name

    def add_avgpool2d(
        self,
        name: str,
        x_name: str,
        kernel: Tuple[int, int] = (2, 2),
        stride: Optional[Tuple[int, int]] = None,
        pad: Tuple[int, int] = (0, 0),
        out_name: Optional[str] = None,
    ) -> str:
        """添加 2D 平均池化算子。"""
        x_t = self.tensors[x_name]
        n, h, w, c = x_t.shape
        kh, kw = int(kernel[0]), int(kernel[1])
        sh, sw = (kh, kw) if stride is None else (int(stride[0]), int(stride[1]))
        ph, pw = int(pad[0]), int(pad[1])
        oh = calc_conv_out_dim(h, kh, sh, ph, 1)
        ow = calc_conv_out_dim(w, kw, sw, pw, 1)

        y_name = out_name or self._unique_name(f"{name}_out")
        self.add_tensor(Tensor(name=y_name, shape=(n, oh, ow, c), dtype=DType.FP32))
        self.ops.append(
            OpNode(
                name=name,
                op_type=OpType.AVGPOOL2D,
                inputs=[x_name],
                output=y_name,
                attrs={
                    "kernel_h": kh,
                    "kernel_w": kw,
                    "stride_h": sh,
                    "stride_w": sw,
                    "pad_h": ph,
                    "pad_w": pw,
                },
            )
        )
        return y_name

    def add_global_avgpool(
        self, name: str, x_name: str, out_name: Optional[str] = None
    ) -> str:
        """添加全局平均池化算子（将 [N, H, W, C] 归约至 [N, 1, 1, C]）。"""
        x_t = self.tensors[x_name]
        if len(x_t.shape) != 4:
            raise ValueError(f"GlobalAvgPool {name} 输入必须为 4D NHWC，当前 {x_t.shape}")
        n, _, _, c = x_t.shape
        y_name = out_name or self._unique_name(f"{name}_out")
        self.add_tensor(Tensor(name=y_name, shape=(n, 1, 1, c), dtype=DType.FP32))
        self.ops.append(
            OpNode(
                name=name,
                op_type=OpType.GLOBAL_AVGPOOL,
                inputs=[x_name],
                output=y_name,
            )
        )
        return y_name

    def add_add(
        self,
        name: str,
        a_name: str,
        b_name: str,
        act_type: ActType = ActType.NONE,
        out_name: Optional[str] = None,
    ) -> str:
        """添加残差逐元素加法算子（要求两个输入形状完全一致）。"""
        ta = self.tensors[a_name]
        tb = self.tensors[b_name]
        if ta.shape != tb.shape:
            raise ValueError(
                f"Add {name} 输入形状不匹配: {ta.shape} vs {tb.shape}"
            )
        y_name = out_name or self._unique_name(f"{name}_out")
        self.add_tensor(Tensor(name=y_name, shape=ta.shape, dtype=DType.FP32))
        self.ops.append(
            OpNode(
                name=name,
                op_type=OpType.ADD,
                inputs=[a_name, b_name],
                output=y_name,
                act_type=act_type,
            )
        )
        return y_name

    def add_softmax(
        self, name: str, x_name: str, out_name: Optional[str] = None
    ) -> str:
        """添加 Softmax 算子（沿最后一维执行归一化）。"""
        x_t = self.tensors[x_name]
        y_name = out_name or self._unique_name(f"{name}_out")
        self.add_tensor(Tensor(name=y_name, shape=x_t.shape, dtype=DType.FP32))
        self.ops.append(
            OpNode(name=name, op_type=OpType.SOFTMAX, inputs=[x_name], output=y_name)
        )
        return y_name

    def add_reshape(
        self,
        name: str,
        x_name: str,
        new_shape: Sequence[int],
        out_name: Optional[str] = None,
    ) -> str:
        """添加 Reshape 算子（保持元素总数不变）。"""
        x_t = self.tensors[x_name]
        shape_tuple = tuple(int(d) for d in new_shape)
        prod = 1
        for d in shape_tuple:
            prod *= d
        if prod != x_t.num_elements:
            raise ValueError(
                f"Reshape {name} 元素数不一致: {x_t.shape} ({x_t.num_elements}) -> {shape_tuple} ({prod})"
            )
        y_name = out_name or self._unique_name(f"{name}_out")
        self.add_tensor(Tensor(name=y_name, shape=shape_tuple, dtype=DType.FP32))
        self.ops.append(
            OpNode(name=name, op_type=OpType.RESHAPE, inputs=[x_name], output=y_name)
        )
        return y_name

    def validate(self) -> None:
        """校验计算图拓扑完整性与张量引用合法性。"""
        if not self.input_name or self.input_name not in self.tensors:
            raise ValueError("计算图缺少有效的输入张量")
        if not self.output_name or self.output_name not in self.tensors:
            raise ValueError("计算图缺少有效的输出张量")

        defined = {
            name for name, t in self.tensors.items() if t.mem_type == MemType.CONST
        }
        defined.add(self.input_name)

        for idx, op in enumerate(self.ops):
            for inp in op.inputs:
                if inp not in self.tensors:
                    raise ValueError(f"算子[{idx}] {op.name} 引用了不存在的输入张量: {inp}")
                if inp not in defined:
                    raise ValueError(
                        f"算子[{idx}] {op.name} 的输入张量 {inp} 在被生成前就被使用（拓扑序非法）"
                    )
            if op.output not in self.tensors:
                raise ValueError(f"算子[{idx}] {op.name} 输出张量未注册: {op.output}")
            defined.add(op.output)

        if self.output_name not in defined:
            raise ValueError(f"图输出张量 {self.output_name} 未被任何算子产出")


def _apply_fp32_act(x: np.ndarray, act_type: ActType) -> np.ndarray:
    """对 FP32 激活数组应用融合激活函数。"""
    if act_type == ActType.NONE:
        return x
    if act_type == ActType.RELU:
        return np.maximum(x, 0.0)
    if act_type == ActType.RELU6:
        return np.clip(x, 0.0, 6.0)
    raise ValueError(f"未知激活类型: {act_type}")


def _fp32_conv2d(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    stride_h: int,
    stride_w: int,
    pad_h: int,
    pad_w: int,
    dilation_h: int,
    dilation_w: int,
) -> np.ndarray:
    """基于 sliding_window_view 的批量 FP32 Conv2D 前向计算。"""
    n, h, w, ic = x.shape
    oc, kh, kw, w_ic = weight.shape
    assert ic == w_ic
    eff_kh = (kh - 1) * dilation_h + 1
    eff_kw = (kw - 1) * dilation_w + 1

    if pad_h > 0 or pad_w > 0:
        xp = np.pad(
            x,
            ((0, 0), (pad_h, pad_h), (pad_w, pad_w), (0, 0)),
            mode="constant",
            constant_values=0.0,
        )
    else:
        xp = x

    win = sliding_window_view(xp, (eff_kh, eff_kw), axis=(1, 2))
    # win 形状: [N, H_all, W_all, IC, eff_kh, eff_kw]
    win = win[:, ::stride_h, ::stride_w, :, ::dilation_h, ::dilation_w]
    # 转为 [N, OH, OW, KH, KW, IC] 以对齐权重 [OC, KH, KW, IC]
    win = np.transpose(win, (0, 1, 2, 4, 5, 3))
    oh, ow = win.shape[1], win.shape[2]
    col = win.reshape(n * oh * ow, kh * kw * ic)
    w_mat = weight.reshape(oc, kh * kw * ic)
    out = col @ w_mat.T + bias.reshape(1, oc)
    return out.reshape(n, oh, ow, oc).astype(np.float32, copy=False)


def _fp32_dwconv2d(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    stride_h: int,
    stride_w: int,
    pad_h: int,
    pad_w: int,
    dilation_h: int,
    dilation_w: int,
) -> np.ndarray:
    """基于 sliding_window_view 的批量 FP32 DWConv2D 前向计算。"""
    n, h, w, c = x.shape
    if DW_WEIGHT_LAYOUT == "C_KH_KW_1":
        # [C, KH, KW, 1] -> [C, KH, KW]
        w_ckk = weight[:, :, :, 0]
    else:
        # [1, KH, KW, C] -> [C, KH, KW]
        w_ckk = np.transpose(weight[0], (2, 0, 1))
    kh, kw = w_ckk.shape[1], w_ckk.shape[2]
    eff_kh = (kh - 1) * dilation_h + 1
    eff_kw = (kw - 1) * dilation_w + 1

    if pad_h > 0 or pad_w > 0:
        xp = np.pad(
            x,
            ((0, 0), (pad_h, pad_h), (pad_w, pad_w), (0, 0)),
            mode="constant",
            constant_values=0.0,
        )
    else:
        xp = x

    win = sliding_window_view(xp, (eff_kh, eff_kw), axis=(1, 2))
    # [N, OH, OW, C, KH, KW]
    win = win[:, ::stride_h, ::stride_w, :, ::dilation_h, ::dilation_w]
    out = np.sum(win * w_ckk[None, None, None, :, :, :], axis=(4, 5))
    out = out + bias[None, None, None, :]
    return out.astype(np.float32, copy=False)


def _fp32_pool2d(
    x: np.ndarray,
    kernel_h: int,
    kernel_w: int,
    stride_h: int,
    stride_w: int,
    pad_h: int,
    pad_w: int,
    mode: str,
) -> np.ndarray:
    """批量 FP32 MaxPool2D / AvgPool2D（边界 padding 不参与有效值比较/分母计数）。"""
    n, h, w, c = x.shape
    oh = calc_conv_out_dim(h, kernel_h, stride_h, pad_h, 1)
    ow = calc_conv_out_dim(w, kernel_w, stride_w, pad_w, 1)
    if pad_h == 0 and pad_w == 0:
        win = sliding_window_view(x, (kernel_h, kernel_w), axis=(1, 2))
        win = win[:, ::stride_h, ::stride_w, :, :, :]
        if mode == "max":
            return np.max(win, axis=(4, 5)).astype(np.float32, copy=False)
        return np.mean(win, axis=(4, 5)).astype(np.float32, copy=False)

    out = np.empty((n, oh, ow, c), dtype=np.float32)
    for oy in range(oh):
        ih0 = oy * stride_h - pad_h
        ih1 = ih0 + kernel_h
        y0 = max(ih0, 0)
        y1 = min(ih1, h)
        for ox in range(ow):
            iw0 = ox * stride_w - pad_w
            iw1 = iw0 + kernel_w
            x0 = max(iw0, 0)
            x1 = min(iw1, w)
            patch = x[:, y0:y1, x0:x1, :]
            if mode == "max":
                out[:, oy, ox, :] = np.max(patch, axis=(1, 2))
            else:
                out[:, oy, ox, :] = np.mean(patch, axis=(1, 2))
    return out


def evaluate_fp32(
    graph: Graph,
    x: np.ndarray,
    return_intermediates: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, np.ndarray]]]:
    """对 FP32 计算图执行纯 NumPy 批量前向推理（支持融合前与融合后的图）。

    参数：
        graph: 计算图对象（所有常量张量应为 FP32）。
        x: 输入批次数组，形状兼容图输入（允许第一维 batch > 1）。
        return_intermediates: 是否返回所有激活张量的名称到数组映射（供校准使用）。
    """
    graph.validate()
    x_arr = np.asarray(x, dtype=np.float32)
    in_t = graph.tensors[graph.input_name]
    if x_arr.ndim == len(in_t.shape) - 1:
        x_arr = np.expand_dims(x_arr, axis=0)
    if tuple(x_arr.shape[1:]) != tuple(in_t.shape[1:]):
        raise ValueError(
            f"输入样本形状 {x_arr.shape} 与图输入 {in_t.shape} 不兼容"
        )

    env: Dict[str, np.ndarray] = {graph.input_name: x_arr}

    for op in graph.ops:
        if op.op_type == OpType.CONV2D:
            inp = env[op.inputs[0]]
            w = graph.tensors[op.inputs[1]].data
            b = graph.tensors[op.inputs[2]].data
            assert w is not None and b is not None
            y = _fp32_conv2d(
                inp,
                w,
                b,
                op.attrs["stride_h"],
                op.attrs["stride_w"],
                op.attrs["pad_h"],
                op.attrs["pad_w"],
                op.attrs.get("dilation_h", 1),
                op.attrs.get("dilation_w", 1),
            )
            y = _apply_fp32_act(y, op.act_type)
        elif op.op_type == OpType.DWCONV2D:
            inp = env[op.inputs[0]]
            w = graph.tensors[op.inputs[1]].data
            b = graph.tensors[op.inputs[2]].data
            assert w is not None and b is not None
            y = _fp32_dwconv2d(
                inp,
                w,
                b,
                op.attrs["stride_h"],
                op.attrs["stride_w"],
                op.attrs["pad_h"],
                op.attrs["pad_w"],
                op.attrs.get("dilation_h", 1),
                op.attrs.get("dilation_w", 1),
            )
            y = _apply_fp32_act(y, op.act_type)
        elif op.op_type == OpType.BATCHNORM:
            inp = env[op.inputs[0]]
            gamma = graph.tensors[op.inputs[1]].data
            beta = graph.tensors[op.inputs[2]].data
            mean = graph.tensors[op.inputs[3]].data
            var = graph.tensors[op.inputs[4]].data
            eps = float(op.attrs.get("eps", 1e-5))
            assert gamma is not None and beta is not None and mean is not None and var is not None
            inv_std = 1.0 / np.sqrt(var.astype(np.float64) + eps)
            scale = (gamma.astype(np.float64) * inv_std).astype(np.float32)
            shift = (beta.astype(np.float64) - mean.astype(np.float64) * gamma.astype(np.float64) * inv_std).astype(np.float32)
            y = inp * scale + shift
        elif op.op_type == OpType.RELU:
            y = np.maximum(env[op.inputs[0]], 0.0).astype(np.float32, copy=False)
        elif op.op_type == OpType.RELU6:
            y = np.clip(env[op.inputs[0]], 0.0, 6.0).astype(np.float32, copy=False)
        elif op.op_type == OpType.FC:
            inp = env[op.inputs[0]]
            w = graph.tensors[op.inputs[1]].data
            b = graph.tensors[op.inputs[2]].data
            assert w is not None and b is not None
            n_batch = inp.shape[0]
            y = inp.reshape(n_batch, -1) @ w.T + b.reshape(1, -1)
            y = _apply_fp32_act(y.astype(np.float32, copy=False), op.act_type)
        elif op.op_type == OpType.MAXPOOL2D:
            y = _fp32_pool2d(
                env[op.inputs[0]],
                op.attrs["kernel_h"],
                op.attrs["kernel_w"],
                op.attrs["stride_h"],
                op.attrs["stride_w"],
                op.attrs["pad_h"],
                op.attrs["pad_w"],
                mode="max",
            )
        elif op.op_type == OpType.AVGPOOL2D:
            y = _fp32_pool2d(
                env[op.inputs[0]],
                op.attrs["kernel_h"],
                op.attrs["kernel_w"],
                op.attrs["stride_h"],
                op.attrs["stride_w"],
                op.attrs["pad_h"],
                op.attrs["pad_w"],
                mode="avg",
            )
        elif op.op_type == OpType.GLOBAL_AVGPOOL:
            y = np.mean(env[op.inputs[0]], axis=(1, 2), keepdims=True).astype(
                np.float32, copy=False
            )
        elif op.op_type == OpType.ADD:
            y = env[op.inputs[0]] + env[op.inputs[1]]
            y = _apply_fp32_act(y.astype(np.float32, copy=False), op.act_type)
        elif op.op_type == OpType.SOFTMAX:
            inp = env[op.inputs[0]]
            shifted = inp - np.max(inp, axis=-1, keepdims=True)
            exp_x = np.exp(shifted)
            y = (exp_x / np.sum(exp_x, axis=-1, keepdims=True)).astype(
                np.float32, copy=False
            )
        elif op.op_type == OpType.RESHAPE:
            inp = env[op.inputs[0]]
            out_shape = graph.tensors[op.output].shape
            n_batch = inp.shape[0]
            y = inp.reshape((n_batch,) + out_shape[1:]).astype(np.float32, copy=False)
        else:
            raise ValueError(f"FP32 求值器不支持算子类型: {op.op_type}")

        env[op.output] = y

    result = env[graph.output_name]
    if return_intermediates:
        return result, env
    return result
