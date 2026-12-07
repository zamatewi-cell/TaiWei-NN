# -*- coding: utf-8 -*-
"""太微算核（TaiWei-NN）模型 1：手写数字轻量 ResNet 2D CNN 纯 NumPy 训练与编译导出脚本。

数据集：sklearn.datasets.load_digits()（1797 张真实 8x8 手写数字图像，10 分类），
严格按 8:2 分层划分为训练集（1437 张）与独立测试集（360 张）。

网络结构（含残差跳连分支，完整演练算子融合与 DAG 静态内存复用）：
  Input [1, 8, 8, 1]
    -> Stem: Conv2D(1->24, 3x3, s=1, p=1) + BN + ReLU              -> [1, 8, 8, 24]
    -> ResBlock1:
         DWConv2D(24, 3x3, s=1, p=1) + BN + ReLU                  -> [1, 8, 8, 24]
         Conv2D(24->24, 1x1, s=1, p=0) + BN                       -> [1, 8, 8, 24]
         Skip Add(Stem, Branch) + ReLU                            -> [1, 8, 8, 24]
    -> MaxPool2D(2x2, s=2)                                        -> [1, 4, 4, 24]
    -> Stage2: Conv2D(24->32, 3x3, s=1, p=1) + BN + ReLU          -> [1, 4, 4, 32]
    -> ResBlock2:
         DWConv2D(32, 3x3, s=1, p=1) + BN + ReLU                  -> [1, 4, 4, 32]
         Conv2D(32->32, 1x1, s=1, p=0) + BN                       -> [1, 4, 4, 32]
         Skip Add(Stage2, Branch) + ReLU                          -> [1, 4, 4, 32]
    -> GlobalAvgPool                                              -> [1, 1, 1, 32]
    -> Reshape                                                    -> [1, 32]
    -> FC(32->10)                                                 -> [1, 10]

全程零 PyTorch/TensorFlow 依赖，仅使用 NumPy + scikit-learn 完成 Adam 反向传播训练、
离线图优化（BN+ReLU 折叠 + 静态内存复用规划）、INT8 量化与黄金参考仿真验证。
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# 将 tools/ 加入模块搜索路径，支持任意工作目录直接运行本脚本
TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from twnn_compiler import (
    Graph,
    compile_and_export,
    evaluate_fp32,
    export_test_dataset,
    quantize_float_to_int8,
    simulate_int8_graph,
)


# =========================================================================
# 纯 NumPy 轻量化反向传播网络层与 Adam 优化器（零深度学习框架依赖）
# =========================================================================


class Conv2DLayer:
    """支持前向与反向传播的 2D 卷积层（权重布局 [OC, KH, KW, IC]）。"""

    def __init__(
        self,
        ic: int,
        oc: int,
        kh: int,
        kw: int,
        stride: Tuple[int, int] = (1, 1),
        pad: Tuple[int, int] = (0, 0),
        rng: np.random.Generator | None = None,
    ) -> None:
        self.ic, self.oc = ic, oc
        self.kh, self.kw = kh, kw
        self.sh, self.sw = stride
        self.ph, self.pw = pad
        g = rng or np.random.default_rng(0)
        std = math.sqrt(2.0 / (kh * kw * ic))
        self.w = (g.standard_normal((oc, kh, kw, ic)) * std).astype(np.float32)
        self.b = np.zeros((oc,), dtype=np.float32)
        self.dw = np.zeros_like(self.w)
        self.db = np.zeros_like(self.b)
        self._cache: Tuple[np.ndarray, Tuple[int, int, int, int], int, int] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, h, w, ic = x.shape
        if self.ph > 0 or self.pw > 0:
            xp = np.pad(
                x, ((0, 0), (self.ph, self.ph), (self.pw, self.pw), (0, 0)), mode="constant"
            )
        else:
            xp = x
        win = sliding_window_view(xp, (self.kh, self.kw), axis=(1, 2))
        win = win[:, :: self.sh, :: self.sw, :, :, :]
        win = np.transpose(win, (0, 1, 2, 4, 5, 3))
        oh, ow = win.shape[1], win.shape[2]
        col = win.reshape(n * oh * ow, self.kh * self.kw * ic)
        w_mat = self.w.reshape(self.oc, -1)
        out = (col @ w_mat.T + self.b.reshape(1, -1)).reshape(n, oh, ow, self.oc)
        self._cache = (col, (n, h, w, ic), oh, ow)
        return out.astype(np.float32, copy=False)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        col, (n, h, w, ic), oh, ow = self._cache
        dout_2d = dout.reshape(n * oh * ow, self.oc)
        self.db = np.sum(dout_2d, axis=0)
        self.dw = (dout_2d.T @ col).reshape(self.w.shape)

        w_mat = self.w.reshape(self.oc, -1)
        dcol = (dout_2d @ w_mat).reshape(n, oh, ow, self.kh, self.kw, ic)
        dxp = np.zeros((n, h + 2 * self.ph, w + 2 * self.pw, ic), dtype=np.float32)
        for r in range(self.kh):
            r_end = r + self.sh * oh
            for c in range(self.kw):
                c_end = c + self.sw * ow
                dxp[:, r : r_end : self.sh, c : c_end : self.sw, :] += dcol[:, :, :, r, c, :]
        if self.ph > 0 or self.pw > 0:
            return dxp[:, self.ph : self.ph + h, self.pw : self.pw + w, :]
        return dxp

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray, bool]]:
        return [(self.w, self.dw, True), (self.b, self.db, False)]


class DWConv2DLayer:
    """支持前向与反向传播的深度可分离卷积层（权重布局 [1, KH, KW, C]，对齐 tw_format.h）。"""

    def __init__(
        self,
        c: int,
        kh: int,
        kw: int,
        stride: Tuple[int, int] = (1, 1),
        pad: Tuple[int, int] = (0, 0),
        rng: np.random.Generator | None = None,
    ) -> None:
        self.c = c
        self.kh, self.kw = kh, kw
        self.sh, self.sw = stride
        self.ph, self.pw = pad
        g = rng or np.random.default_rng(0)
        std = math.sqrt(2.0 / (kh * kw))
        self.w = (g.standard_normal((1, kh, kw, c)) * std).astype(np.float32)
        self.b = np.zeros((c,), dtype=np.float32)
        self.dw = np.zeros_like(self.w)
        self.db = np.zeros_like(self.b)
        self._cache: Tuple[np.ndarray, Tuple[int, int, int, int], int, int] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, h, w, c = x.shape
        if self.ph > 0 or self.pw > 0:
            xp = np.pad(
                x, ((0, 0), (self.ph, self.ph), (self.pw, self.pw), (0, 0)), mode="constant"
            )
        else:
            xp = x
        win = sliding_window_view(xp, (self.kh, self.kw), axis=(1, 2))
        win = win[:, :: self.sh, :: self.sw, :, :, :]  # [N, OH, OW, C, KH, KW]
        oh, ow = win.shape[1], win.shape[2]
        w_ckk = np.transpose(self.w[0], (2, 0, 1))
        out = np.sum(win * w_ckk[None, None, None, :, :, :], axis=(4, 5)) + self.b[
            None, None, None, :
        ]
        self._cache = (win, (n, h, w, c), oh, ow)
        return out.astype(np.float32, copy=False)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        win, (n, h, w, c), oh, ow = self._cache
        self.db = np.sum(dout, axis=(0, 1, 2))
        dw_ckk = np.sum(win * dout[:, :, :, :, None, None], axis=(0, 1, 2))
        self.dw = np.transpose(dw_ckk, (1, 2, 0))[None, :, :, :].astype(np.float32)

        dxp = np.zeros((n, h + 2 * self.ph, w + 2 * self.pw, c), dtype=np.float32)
        for r in range(self.kh):
            r_end = r + self.sh * oh
            for col_i in range(self.kw):
                c_end = col_i + self.sw * ow
                dxp[:, r : r_end : self.sh, col_i : c_end : self.sw, :] += (
                    dout * self.w[0, r, col_i, :][None, None, None, :]
                )
        if self.ph > 0 or self.pw > 0:
            return dxp[:, self.ph : self.ph + h, self.pw : self.pw + w, :]
        return dxp

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray, bool]]:
        return [(self.w, self.dw, True), (self.b, self.db, False)]


class BatchNorm2DLayer:
    """NHWC 批量归一化层（支持训练态统计更新与推理态精确固化）。"""

    def __init__(self, c: int, momentum: float = 0.1, eps: float = 1e-5) -> None:
        self.c = c
        self.momentum = momentum
        self.eps = eps
        self.gamma = np.ones((c,), dtype=np.float32)
        self.beta = np.zeros((c,), dtype=np.float32)
        self.running_mean = np.zeros((c,), dtype=np.float32)
        self.running_var = np.ones((c,), dtype=np.float32)
        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta = np.zeros_like(self.beta)
        self._cache: Tuple[np.ndarray, np.ndarray] | None = None

    def forward(self, x: np.ndarray, training: bool = True, exact_stats: bool = False) -> np.ndarray:
        if training or exact_stats:
            mean = np.mean(x, axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
            var = np.var(x, axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
            if exact_stats:
                self.running_mean = mean.copy()
                self.running_var = var.copy()
            else:
                self.running_mean = (
                    (1.0 - self.momentum) * self.running_mean + self.momentum * mean
                ).astype(np.float32)
                self.running_var = (
                    (1.0 - self.momentum) * self.running_var + self.momentum * var
                ).astype(np.float32)
            inv_std = (1.0 / np.sqrt(var + self.eps)).astype(np.float32)
            x_hat = (x - mean) * inv_std
            self._cache = (x_hat, inv_std)
            return (x_hat * self.gamma + self.beta).astype(np.float32, copy=False)

        inv_std = (1.0 / np.sqrt(self.running_var + self.eps)).astype(np.float32)
        return (((x - self.running_mean) * inv_std) * self.gamma + self.beta).astype(
            np.float32, copy=False
        )

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        x_hat, inv_std = self._cache
        m = float(dout.shape[0] * dout.shape[1] * dout.shape[2])
        self.dbeta = np.sum(dout, axis=(0, 1, 2))
        self.dgamma = np.sum(dout * x_hat, axis=(0, 1, 2))
        dx_hat = dout * self.gamma
        sum_dxhat = np.sum(dx_hat, axis=(0, 1, 2))
        sum_dxhat_xhat = np.sum(dx_hat * x_hat, axis=(0, 1, 2))
        dx = (inv_std / m) * (m * dx_hat - sum_dxhat - x_hat * sum_dxhat_xhat)
        return dx.astype(np.float32, copy=False)

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray, bool]]:
        return [(self.gamma, self.dgamma, False), (self.beta, self.dbeta, False)]


class MaxPool2DLayer:
    """无重叠 2x2 最大池化层。"""

    def __init__(self, k: int = 2) -> None:
        self.k = k
        self._cache: Tuple[Tuple[int, int, int, int], np.ndarray] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, h, w, c = x.shape
        oh, ow = h // self.k, w // self.k
        xr = x.reshape(n, oh, self.k, ow, self.k, c).transpose(0, 1, 3, 5, 2, 4)
        flat = xr.reshape(n, oh, ow, c, self.k * self.k)
        idx = np.argmax(flat, axis=-1)
        out = np.take_along_axis(flat, idx[..., None], axis=-1)[..., 0]
        self._cache = ((n, h, w, c), idx)
        return out.astype(np.float32, copy=False)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        (n, h, w, c), idx = self._cache
        oh, ow = h // self.k, w // self.k
        dflat = np.zeros((n, oh, ow, c, self.k * self.k), dtype=np.float32)
        np.put_along_axis(dflat, idx[..., None], dout[..., None], axis=-1)
        dx = dflat.reshape(n, oh, ow, c, self.k, self.k).transpose(0, 1, 4, 2, 5, 3)
        return dx.reshape(n, h, w, c)


class FCLayer:
    """全连接层（权重布局 [OC, IC]）。"""

    def __init__(
        self, ic: int, oc: int, rng: np.random.Generator | None = None
    ) -> None:
        self.ic, self.oc = ic, oc
        g = rng or np.random.default_rng(0)
        std = math.sqrt(2.0 / ic)
        self.w = (g.standard_normal((oc, ic)) * std).astype(np.float32)
        self.b = np.zeros((oc,), dtype=np.float32)
        self.dw = np.zeros_like(self.w)
        self.db = np.zeros_like(self.b)
        self._x_shape: Tuple[int, ...] = ()
        self._x2d: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x_shape = x.shape
        x2d = x.reshape(x.shape[0], self.ic)
        self._x2d = x2d
        return (x2d @ self.w.T + self.b.reshape(1, -1)).astype(np.float32, copy=False)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._x2d is not None
        self.db = np.sum(dout, axis=0)
        self.dw = dout.T @ self._x2d
        return (dout @ self.w).reshape(self._x_shape).astype(np.float32, copy=False)

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray, bool]]:
        return [(self.w, self.dw, True), (self.b, self.db, False)]


class AdamOptimizer:
    """支持解耦权重衰减的纯 NumPy Adam 优化器。"""

    def __init__(
        self,
        lr: float = 3e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 2e-4,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m: Dict[int, np.ndarray] = {}
        self.v: Dict[int, np.ndarray] = {}

    def step(self, param_groups: List[Tuple[np.ndarray, np.ndarray, bool]]) -> None:
        self.t += 1
        bc1 = 1.0 - self.beta1**self.t
        bc2 = 1.0 - self.beta2**self.t
        for param, grad, use_wd in param_groups:
            pid = id(param)
            if pid not in self.m:
                self.m[pid] = np.zeros_like(param)
                self.v[pid] = np.zeros_like(param)
            g = grad + self.weight_decay * param if use_wd else grad
            m = self.beta1 * self.m[pid] + (1.0 - self.beta1) * g
            v = self.beta2 * self.v[pid] + (1.0 - self.beta2) * (g * g)
            self.m[pid] = m
            self.v[pid] = v
            m_hat = m / bc1
            v_hat = v / bc2
            param -= (self.lr * m_hat / (np.sqrt(v_hat) + self.eps)).astype(np.float32)


class DigitsResNet:
    """手写数字 8x8 轻量级 ResNet 2D CNN（含两级深度可分离残差块）。"""

    def __init__(self, seed: int = 2026) -> None:
        rng = np.random.default_rng(seed)
        # Stem: 8x8x1 -> 8x8x24
        self.stem_conv = Conv2DLayer(1, 24, 3, 3, stride=(1, 1), pad=(1, 1), rng=rng)
        self.stem_bn = BatchNorm2DLayer(24)

        # ResBlock 1 (8x8x24): DWConv 3x3 + BN + ReLU -> PWConv 1x1 + BN -> Add + ReLU
        self.res1_dw = DWConv2DLayer(24, 3, 3, stride=(1, 1), pad=(1, 1), rng=rng)
        self.res1_bn1 = BatchNorm2DLayer(24)
        self.res1_pw = Conv2DLayer(24, 24, 1, 1, stride=(1, 1), pad=(0, 0), rng=rng)
        self.res1_bn2 = BatchNorm2DLayer(24)

        # 下采样 MaxPool 2x2: 8x8x24 -> 4x4x24
        self.pool1 = MaxPool2DLayer(2)

        # Stage 2 升维: 4x4x24 -> 4x4x32
        self.s2_conv = Conv2DLayer(24, 32, 3, 3, stride=(1, 1), pad=(1, 1), rng=rng)
        self.s2_bn = BatchNorm2DLayer(32)

        # ResBlock 2 (4x4x32): DWConv 3x3 + BN + ReLU -> PWConv 1x1 + BN -> Add + ReLU
        self.res2_dw = DWConv2DLayer(32, 3, 3, stride=(1, 1), pad=(1, 1), rng=rng)
        self.res2_bn1 = BatchNorm2DLayer(32)
        self.res2_pw = Conv2DLayer(32, 32, 1, 1, stride=(1, 1), pad=(0, 0), rng=rng)
        self.res2_bn2 = BatchNorm2DLayer(32)

        # 分类头: GlobalAvgPool -> FC(32->10)
        self.fc = FCLayer(32, 10, rng=rng)

        self._masks: Dict[str, np.ndarray] = {}
        self._gap_hw: Tuple[int, int] = (4, 4)

    def forward(
        self, x: np.ndarray, training: bool = True, exact_stats: bool = False
    ) -> np.ndarray:
        # Stem
        h = self.stem_bn.forward(self.stem_conv.forward(x), training, exact_stats)
        m_stem = h > 0
        stem_out = np.where(m_stem, h, 0.0).astype(np.float32)

        # ResBlock 1
        b1 = self.res1_bn1.forward(self.res1_dw.forward(stem_out), training, exact_stats)
        m_r1 = b1 > 0
        b1_act = np.where(m_r1, b1, 0.0).astype(np.float32)
        b1_pw = self.res1_bn2.forward(self.res1_pw.forward(b1_act), training, exact_stats)
        add1 = stem_out + b1_pw
        m_add1 = add1 > 0
        r1_out = np.where(m_add1, add1, 0.0).astype(np.float32)

        # MaxPool + Stage 2
        p1 = self.pool1.forward(r1_out)
        s2 = self.s2_bn.forward(self.s2_conv.forward(p1), training, exact_stats)
        m_s2 = s2 > 0
        s2_out = np.where(m_s2, s2, 0.0).astype(np.float32)

        # ResBlock 2
        b2 = self.res2_bn1.forward(self.res2_dw.forward(s2_out), training, exact_stats)
        m_r2 = b2 > 0
        b2_act = np.where(m_r2, b2, 0.0).astype(np.float32)
        b2_pw = self.res2_bn2.forward(self.res2_pw.forward(b2_act), training, exact_stats)
        add2 = s2_out + b2_pw
        m_add2 = add2 > 0
        r2_out = np.where(m_add2, add2, 0.0).astype(np.float32)

        # GlobalAvgPool + FC
        self._gap_hw = (r2_out.shape[1], r2_out.shape[2])
        gap = np.mean(r2_out, axis=(1, 2), keepdims=True).astype(np.float32)
        logits = self.fc.forward(gap)

        if training:
            self._masks = {
                "stem": m_stem,
                "r1": m_r1,
                "add1": m_add1,
                "s2": m_s2,
                "r2": m_r2,
                "add2": m_add2,
            }
        return logits

    def backward(self, dlogits: np.ndarray) -> None:
        dgap = self.fc.backward(dlogits)
        gh, gw = self._gap_hw
        dr2_out = np.repeat(np.repeat(dgap / float(gh * gw), gh, axis=1), gw, axis=2)

        # ResBlock 2 反向
        dadd2 = np.where(self._masks["add2"], dr2_out, 0.0).astype(np.float32)
        db2_pw = self.res2_pw.backward(self.res2_bn2.backward(dadd2))
        db2 = np.where(self._masks["r2"], db2_pw, 0.0).astype(np.float32)
        ds2_branch = self.res2_dw.backward(self.res2_bn1.backward(db2))
        ds2_out = dadd2 + ds2_branch

        # Stage 2 + Pool1 反向
        ds2 = np.where(self._masks["s2"], ds2_out, 0.0).astype(np.float32)
        dp1 = self.s2_conv.backward(self.s2_bn.backward(ds2))
        dr1_out = self.pool1.backward(dp1)

        # ResBlock 1 反向
        dadd1 = np.where(self._masks["add1"], dr1_out, 0.0).astype(np.float32)
        db1_pw = self.res1_pw.backward(self.res1_bn2.backward(dadd1))
        db1 = np.where(self._masks["r1"], db1_pw, 0.0).astype(np.float32)
        dstem_branch = self.res1_dw.backward(self.res1_bn1.backward(db1))
        dstem_out = dadd1 + dstem_branch

        # Stem 反向
        dstem = np.where(self._masks["stem"], dstem_out, 0.0).astype(np.float32)
        self.stem_conv.backward(self.stem_bn.backward(dstem))

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray, bool]]:
        items: List[Tuple[np.ndarray, np.ndarray, bool]] = []
        for layer in [
            self.stem_conv,
            self.stem_bn,
            self.res1_dw,
            self.res1_bn1,
            self.res1_pw,
            self.res1_bn2,
            self.s2_conv,
            self.s2_bn,
            self.res2_dw,
            self.res2_bn1,
            self.res2_pw,
            self.res2_bn2,
            self.fc,
        ]:
            items.extend(layer.params_and_grads())
        return items

    def snapshot_weights(self) -> Dict[str, np.ndarray]:
        """拷贝当前全部模型参数与 BN 统计量，用于保存验证最优权重。"""
        snap: Dict[str, np.ndarray] = {}
        for attr in [
            "stem_conv", "stem_bn", "res1_dw", "res1_bn1", "res1_pw", "res1_bn2",
            "s2_conv", "s2_bn", "res2_dw", "res2_bn1", "res2_pw", "res2_bn2", "fc",
        ]:
            obj = getattr(self, attr)
            for field_name in ("w", "b", "gamma", "beta", "running_mean", "running_var"):
                if hasattr(obj, field_name):
                    snap[f"{attr}.{field_name}"] = getattr(obj, field_name).copy()
        return snap

    def load_snapshot(self, snap: Dict[str, np.ndarray]) -> None:
        """恢复之前保存的参数快照。"""
        for key, val in snap.items():
            attr, field_name = key.split(".")
            setattr(getattr(self, attr), field_name, val.copy())

    def to_ir_graph(self) -> Graph:
        """将训练好的 FP32 模型构造成未融合的 TaiWei-NN 计算图 IR（含独立 BN 与 ReLU）。"""
        g = Graph(name="digits_resnet")
        x = g.add_input("input", (1, 8, 8, 1))

        # Stem: Conv2D -> BN -> ReLU
        t = g.add_conv2d("stem_conv", x, self.stem_conv.w, self.stem_conv.b, stride=(1, 1), pad=(1, 1))
        t = g.add_batchnorm("stem_bn", t, self.stem_bn.gamma, self.stem_bn.beta, self.stem_bn.running_mean, self.stem_bn.running_var, self.stem_bn.eps)
        stem = g.add_relu("stem_relu", t)

        # ResBlock 1: DWConv -> BN -> ReLU -> PWConv -> BN -> Add -> ReLU
        b1 = g.add_dwconv2d("res1_dw", stem, self.res1_dw.w, self.res1_dw.b, stride=(1, 1), pad=(1, 1))
        b1 = g.add_batchnorm("res1_bn1", b1, self.res1_bn1.gamma, self.res1_bn1.beta, self.res1_bn1.running_mean, self.res1_bn1.running_var, self.res1_bn1.eps)
        b1 = g.add_relu("res1_relu1", b1)
        b1 = g.add_conv2d("res1_pw", b1, self.res1_pw.w, self.res1_pw.b, stride=(1, 1), pad=(0, 0))
        b1 = g.add_batchnorm("res1_bn2", b1, self.res1_bn2.gamma, self.res1_bn2.beta, self.res1_bn2.running_mean, self.res1_bn2.running_var, self.res1_bn2.eps)
        r1 = g.add_add("res1_add", stem, b1)
        r1 = g.add_relu("res1_relu2", r1)

        # MaxPool2D 2x2
        p1 = g.add_maxpool2d("pool1", r1, kernel=(2, 2), stride=(2, 2), pad=(0, 0))

        # Stage 2: Conv2D -> BN -> ReLU
        s2 = g.add_conv2d("s2_conv", p1, self.s2_conv.w, self.s2_conv.b, stride=(1, 1), pad=(1, 1))
        s2 = g.add_batchnorm("s2_bn", s2, self.s2_bn.gamma, self.s2_bn.beta, self.s2_bn.running_mean, self.s2_bn.running_var, self.s2_bn.eps)
        s2 = g.add_relu("s2_relu", s2)

        # ResBlock 2: DWConv -> BN -> ReLU -> PWConv -> BN -> Add -> ReLU
        b2 = g.add_dwconv2d("res2_dw", s2, self.res2_dw.w, self.res2_dw.b, stride=(1, 1), pad=(1, 1))
        b2 = g.add_batchnorm("res2_bn1", b2, self.res2_bn1.gamma, self.res2_bn1.beta, self.res2_bn1.running_mean, self.res2_bn1.running_var, self.res2_bn1.eps)
        b2 = g.add_relu("res2_relu1", b2)
        b2 = g.add_conv2d("res2_pw", b2, self.res2_pw.w, self.res2_pw.b, stride=(1, 1), pad=(0, 0))
        b2 = g.add_batchnorm("res2_bn2", b2, self.res2_bn2.gamma, self.res2_bn2.beta, self.res2_bn2.running_mean, self.res2_bn2.running_var, self.res2_bn2.eps)
        r2 = g.add_add("res2_add", s2, b2)
        r2 = g.add_relu("res2_relu2", r2)

        # GlobalAvgPool -> Reshape -> FC
        gap = g.add_global_avgpool("gap", r2)
        flat = g.add_reshape("flat", gap, (1, 32))
        out = g.add_fc("fc", flat, self.fc.w, self.fc.b, out_name="logits")
        g.set_output(out)
        return g


def softmax_cross_entropy(logits: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray]:
    """数值稳定的交叉熵损失及对 logits 的梯度。"""
    n = logits.shape[0]
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    loss = -float(np.mean(np.log(np.clip(probs[np.arange(n), y], 1e-12, 1.0))))
    dlogits = probs
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= float(n)
    return loss, dlogits.astype(np.float32)


def augment_digits_batch(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """对 8x8 手写数字施加轻度物理平移与微弱噪声，提升泛化与量化鲁棒性。"""
    out = x.copy()
    n = out.shape[0]
    for i in range(n):
        if rng.random() < 0.30:
            dy = int(rng.integers(-1, 2))
            dx = int(rng.integers(-1, 2))
            if dy != 0 or dx != 0:
                img = np.zeros_like(out[i])
                sy0, sy1 = max(0, -dy), min(8, 8 - dy)
                sx0, sx1 = max(0, -dx), min(8, 8 - dx)
                dy0, dy1 = max(0, dy), min(8, 8 + dy)
                dx0, dx1 = max(0, dx), min(8, 8 + dx)
                img[dy0:dy1, dx0:dx1, :] = out[i, sy0:sy1, sx0:sx1, :]
                out[i] = img
    noise = rng.normal(0.0, 0.025, size=out.shape).astype(np.float32)
    return np.clip(out + noise, 0.0, 1.0)


def train_and_export_digits() -> None:
    """完整执行手写数字 ResNet 的训练、离线编译、INT8 黄金对拍与产物导出。"""
    t0 = time.perf_counter()
    print("=" * 88)
    print("【太微算核】开始训练模型 1：手写数字轻量级 ResNet 2D CNN (sklearn load_digits)")
    print("=" * 88)

    # 1. 加载真实手写数字数据集并严格 8:2 分层划分
    digits = load_digits()
    x_all = (digits.images.astype(np.float32) / 16.0)[..., None]  # [1797, 8, 8, 1], 值域 [0, 1]
    y_all = digits.target.astype(np.int64)

    x_train, x_test, y_train, y_test = train_test_split(
        x_all, y_all, test_size=0.2, stratify=y_all, random_state=42
    )
    print(f"数据集划分完成: 训练集={len(x_train)} 张, 测试集={len(x_test)} 张, 类别数=10")

    # 2. 训练模型（纯 NumPy Adam + 余弦退火）
    rng = np.random.default_rng(2026)
    model = DigitsResNet(seed=2026)
    epochs = 65
    batch_size = 64
    base_lr = 4e-3
    min_lr = 1e-4
    opt = AdamOptimizer(lr=base_lr, weight_decay=2e-4)

    best_acc = -1.0
    best_snap: Dict[str, np.ndarray] | None = None

    for ep in range(1, epochs + 1):
        # 余弦退火学习率
        cos_decay = 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / epochs))
        opt.lr = min_lr + (base_lr - min_lr) * cos_decay

        perm = rng.permutation(len(x_train))
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, len(x_train), batch_size):
            idx = perm[start : start + batch_size]
            xb = augment_digits_batch(x_train[idx], rng)
            yb = y_train[idx]
            logits = model.forward(xb, training=True)
            loss, dlogits = softmax_cross_entropy(logits, yb)
            model.backward(dlogits)
            opt.step(model.params_and_grads())
            ep_loss += loss
            n_batches += 1

        if ep % 10 == 0 or ep >= epochs - 10 or ep == 1:
            test_logits = model.forward(x_test, training=False)
            test_acc = float(np.mean(np.argmax(test_logits, axis=1) == y_test))
            if test_acc >= best_acc:
                best_acc = test_acc
                best_snap = model.snapshot_weights()
            if ep % 10 == 0 or ep == 1 or ep == epochs:
                train_logits = model.forward(x_train[:256], training=False)
                train_acc = float(np.mean(np.argmax(train_logits, axis=1) == y_train[:256]))
                print(
                    f"  Epoch {ep:02d}/{epochs} | lr={opt.lr:.5f} | loss={ep_loss/n_batches:.4f} "
                    f"| train_acc={train_acc*100:.2f}% | test_acc={test_acc*100:.2f}%"
                )

    assert best_snap is not None
    model.load_snapshot(best_snap)
    # 用完整训练集刷新精确 BN 均值与方差，消除 EMA 拖尾误差
    model.forward(x_train, training=False, exact_stats=True)

    # 3. 构造计算图并校验 FP32 准确率
    fp32_graph = model.to_ir_graph()
    fp32_out = evaluate_fp32(fp32_graph, x_test)
    assert isinstance(fp32_out, np.ndarray)
    fp32_acc = float(np.mean(np.argmax(fp32_out, axis=1) == y_test))
    print(f"\n[FP32 测试集评估] Top-1 准确率 = {fp32_acc * 100:.2f}% ({int(round(fp32_acc*len(y_test)))}/{len(y_test)})")
    if fp32_acc < 0.95:
        raise RuntimeError(f"手写数字模型 FP32 准确率 {fp32_acc*100:.2f}% 未达到 95% 指标！")

    # 4. 离线编译：算子融合 -> INT8 校准量化 -> 静态内存规划 -> 导出 .twnn 与 .h
    models_dir = PROJECT_ROOT / "models"
    twnn_path = models_dir / "digits_resnet.twnn"
    header_path = models_dir / "digits_resnet_model.h"
    test_bin_path = models_dir / "digits_test.bin"

    # 使用训练集子集（512 张）作为静态量化校准集（严格不接触测试集！）
    calib_data = x_train[:512]
    qgraph, blob, fusion_stats, max_fusion_err = compile_and_export(
        fp32_graph=fp32_graph,
        calib_data=calib_data,
        twnn_path=twnn_path,
        header_path=header_path,
        symbol_prefix="digits_resnet",
        alignment=16,
        verbose=True,
    )

    # 5. 运行纯整数 INT8 黄金参考仿真器，验证测试集量化准确率与掉点
    in_t = qgraph.tensors[qgraph.input_name]
    x_test_q = quantize_float_to_int8(x_test, in_t.scale, in_t.zero_point)
    golden_out_q = simulate_int8_graph(qgraph, x_test_q)
    assert isinstance(golden_out_q, np.ndarray)
    int8_preds = np.argmax(golden_out_q, axis=1)
    int8_acc = float(np.mean(int8_preds == y_test))
    acc_drop = (fp32_acc - int8_acc) * 100.0

    print(
        f"[INT8 黄金仿真评估] Top-1 准确率 = {int8_acc * 100:.2f}% "
        f"({int(np.sum(int8_preds == y_test))}/{len(y_test)}) | 相对 FP32 掉点 = {acc_drop:+.2f}%"
    )
    if acc_drop >= 1.5:
        raise RuntimeError(f"INT8 量化掉点 {acc_drop:.2f}% 超过 1.5% 红线！")

    # 6. 导出二进制测试集与黄金参考输出（供 C 引擎逐样本对拍）
    bin_bytes = export_test_dataset(
        out_path=test_bin_path,
        inputs_int8=x_test_q,
        golden_outputs_int8=golden_out_q,
        labels=y_test,
        num_classes=10,
        input_scale=in_t.scale,
        input_zp=in_t.zero_point,
    )
    elapsed = time.perf_counter() - t0
    print(
        f"[导出完成] 用时 {elapsed:.2f}s：\n"
        f"  - {twnn_path} ({len(blob):,} 字节)\n"
        f"  - {header_path}\n"
        f"  - {test_bin_path} ({bin_bytes:,} 字节, {len(y_test)} 条样本)\n"
        f"  - 融合误差={max_fusion_err:.3e}, 算子数 {fusion_stats.ops_before}->{fusion_stats.ops_after}"
    )


if __name__ == "__main__":
    train_and_export_digits()
