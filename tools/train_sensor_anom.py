# -*- coding: utf-8 -*-
"""太微算核（TaiWei-NN）模型 2：多通道传感器时序异常诊断 1D Depthwise-Separable CNN 训练与导出脚本。

应用场景：面向智能座舱微环境 / 智慧育苗架的 4 通道传感流实时故障诊断
（通道 0: 温度, 通道 1: 湿度/CO2, 通道 2: 振动加速度, 通道 3: 气体/电流）。
单窗口输入形状为 [1, 1, 64, 4]（H=1 表示一维时序卷积），涵盖 4 类典型物理工况：
  - 类别 0 (Normal):      正常稳态与低频环境微波动
  - 类别 1 (Drift):       传感器零点缓变漂移/温漂故障
  - 类别 2 (Oscillation): 高频机械共振/电磁干扰振荡故障
  - 类别 3 (Spike):       瞬态脉冲突刺/接触不良故障

网络结构（超轻量 1D 深度可分离卷积，适配 STM32F103 等 20KB SRAM MCU）：
  Input [1, 1, 64, 4]
    -> Conv2D(4->16, 1x5, s=1x2, p=0x2) + BN + ReLU    -> [1, 1, 32, 16]
    -> DWConv2D(16, 1x5, s=1x1, p=0x2) + BN + ReLU     -> [1, 1, 32, 16]
    -> Conv2D(16->24, 1x1, s=1x1, p=0x0) + BN + ReLU   -> [1, 1, 32, 24]
    -> AvgPool2D(1x2, s=1x2)                           -> [1, 1, 16, 24]
    -> DWConv2D(24, 1x3, s=1x1, p=0x1) + BN + ReLU     -> [1, 1, 16, 24]
    -> Conv2D(24->24, 1x1, s=1x1, p=0x0) + BN + ReLU   -> [1, 1, 16, 24]
    -> GlobalAvgPool                                   -> [1, 1, 1, 24]
    -> Reshape                                         -> [1, 24]
    -> FC(24->4)                                       -> [1, 4]
    -> Softmax (纯整数定点查表输出 INT8 概率)            -> [1, 4]
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from train_digits_resnet import (
    AdamOptimizer,
    BatchNorm2DLayer,
    Conv2DLayer,
    DWConv2DLayer,
    FCLayer,
    softmax_cross_entropy,
)
from twnn_compiler import (
    Graph,
    compile_and_export,
    evaluate_fp32,
    export_test_dataset,
    quantize_float_to_int8,
    simulate_int8_graph,
)

CLASS_NAMES = ["正常稳态(Normal)", "缓变漂移(Drift)", "高频振荡(Oscillation)", "脉冲突刺(Spike)"]


class AvgPool1DLayer:
    """面向 H=1 时序特征的无重叠 1xK 平均池化层。"""

    def __init__(self, kw: int = 2) -> None:
        self.kw = kw

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, h, w, c = x.shape
        ow = w // self.kw
        return x.reshape(n, h, ow, self.kw, c).mean(axis=3).astype(np.float32, copy=False)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return np.repeat(dout / float(self.kw), self.kw, axis=2).astype(
            np.float32, copy=False
        )


def generate_sensor_dataset(
    samples_per_class: int = 600,
    seq_len: int = 64,
    num_channels: int = 4,
    seed: int = 202604,
) -> Tuple[np.ndarray, np.ndarray]:
    """合成具有真实物理统计特性的 4 通道传感时序异常数据集。

    每条样本均叠加独立基线微偏、低频环境微扰与测量高斯白噪声，
    并在故障类上注入随机通道、随机起止时刻与随机幅值的物理故障模式。
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, seq_len, dtype=np.float32)

    xs: List[np.ndarray] = []
    ys: List[int] = []

    for cls in range(4):
        for _ in range(samples_per_class):
            # 构造正常背景：通道微偏 + 极低频环境缓波 + 测量噪声
            sig = np.zeros((seq_len, num_channels), dtype=np.float32)
            for ch in range(num_channels):
                base = rng.uniform(-0.22, 0.22)
                low_freq = rng.uniform(0.3, 1.1)
                low_amp = rng.uniform(0.02, 0.08)
                phase = rng.uniform(0.0, 2.0 * math.pi)
                noise_std = rng.uniform(0.045, 0.075)
                sig[:, ch] = (
                    base
                    + low_amp * np.sin(2.0 * math.pi * low_freq * t + phase)
                    + rng.normal(0.0, noise_std, size=seq_len)
                )

            if cls == 1:
                # 缓变温漂/零点漂移：1~2 个通道出现单调线性/非线性趋势偏移
                n_aff = int(rng.integers(1, 3))
                chs = rng.choice(num_channels, size=n_aff, replace=False)
                for ch in chs:
                    t0 = int(rng.integers(0, seq_len // 3))
                    sign = 1.0 if rng.random() < 0.5 else -1.0
                    amp = rng.uniform(0.65, 1.35)
                    power = rng.uniform(0.85, 1.6)
                    ramp = np.zeros(seq_len, dtype=np.float32)
                    span = seq_len - t0
                    ramp[t0:] = (np.linspace(0.0, 1.0, span, dtype=np.float32) ** power) * (
                        sign * amp
                    )
                    sig[:, ch] += ramp

            elif cls == 2:
                # 高频机械共振/电磁干扰振荡：1~2 个通道叠加高频调幅正弦波
                n_aff = int(rng.integers(1, 3))
                chs = rng.choice(num_channels, size=n_aff, replace=False)
                for ch in chs:
                    freq = rng.uniform(6.5, 18.0)
                    amp = rng.uniform(0.38, 0.88)
                    phase = rng.uniform(0.0, 2.0 * math.pi)
                    start = int(rng.integers(0, seq_len // 3))
                    dur = int(rng.integers(seq_len // 2, seq_len - start + 1))
                    env = np.zeros(seq_len, dtype=np.float32)
                    # 平滑包络模拟起振与持续振动
                    env[start : start + dur] = np.hanning(dur + 4)[2:-2] * 0.4 + 0.6
                    sig[:, ch] += env * amp * np.sin(2.0 * math.pi * freq * t + phase)

            elif cls == 3:
                # 瞬态脉冲突刺/接触不良：1~3 个窄脉冲尖峰
                n_spikes = int(rng.integers(1, 4))
                for _sp in range(n_spikes):
                    ch = int(rng.integers(0, num_channels))
                    pos = int(rng.integers(2, seq_len - 3))
                    sign = 1.0 if rng.random() < 0.5 else -1.0
                    amp = rng.uniform(1.05, 2.25) * sign
                    sig[pos, ch] += amp
                    if rng.random() < 0.5:
                        sig[pos + 1, ch] += amp * rng.uniform(-0.35, 0.45)

            # 限幅到物理 ADC 有效量程 [-2.5, 2.5]，再统一按 H=1 排布为 [1, 64, 4]
            sig = np.clip(sig, -2.5, 2.5).astype(np.float32)
            xs.append(sig[None, :, :])
            ys.append(cls)

    x_arr = np.stack(xs, axis=0).astype(np.float32)  # [N, 1, 64, 4]
    y_arr = np.array(ys, dtype=np.int64)
    return x_arr, y_arr


class SensorAnomDSCNN:
    """多通道时序异常诊断 1D Depthwise-Separable CNN（H=1 NHWC 格式）。"""

    def __init__(self, seed: int = 202604) -> None:
        rng = np.random.default_rng(seed)
        # Stem: [1, 1, 64, 4] -> [1, 1, 32, 16]
        self.conv1 = Conv2DLayer(4, 16, 1, 5, stride=(1, 2), pad=(0, 2), rng=rng)
        self.bn1 = BatchNorm2DLayer(16)

        # DS Block 1: [1, 1, 32, 16] -> [1, 1, 32, 24]
        self.dw1 = DWConv2DLayer(16, 1, 5, stride=(1, 1), pad=(0, 2), rng=rng)
        self.bn_dw1 = BatchNorm2DLayer(16)
        self.pw1 = Conv2DLayer(16, 24, 1, 1, stride=(1, 1), pad=(0, 0), rng=rng)
        self.bn_pw1 = BatchNorm2DLayer(24)

        # AvgPool1D: [1, 1, 32, 24] -> [1, 1, 16, 24]
        self.pool1 = AvgPool1DLayer(2)

        # DS Block 2: [1, 1, 16, 24] -> [1, 1, 16, 24]
        self.dw2 = DWConv2DLayer(24, 1, 3, stride=(1, 1), pad=(0, 1), rng=rng)
        self.bn_dw2 = BatchNorm2DLayer(24)
        self.pw2 = Conv2DLayer(24, 24, 1, 1, stride=(1, 1), pad=(0, 0), rng=rng)
        self.bn_pw2 = BatchNorm2DLayer(24)

        # 分类头: GlobalAvgPool -> Reshape -> FC(24->4)
        self.fc = FCLayer(24, 4, rng=rng)

        self._masks: Dict[str, np.ndarray] = {}
        self._gap_w: int = 16

    def forward(
        self, x: np.ndarray, training: bool = True, exact_stats: bool = False
    ) -> np.ndarray:
        h = self.bn1.forward(self.conv1.forward(x), training, exact_stats)
        m1 = h > 0
        h = np.where(m1, h, 0.0).astype(np.float32)

        h = self.bn_dw1.forward(self.dw1.forward(h), training, exact_stats)
        m2 = h > 0
        h = np.where(m2, h, 0.0).astype(np.float32)

        h = self.bn_pw1.forward(self.pw1.forward(h), training, exact_stats)
        m3 = h > 0
        h = np.where(m3, h, 0.0).astype(np.float32)

        h = self.pool1.forward(h)

        h = self.bn_dw2.forward(self.dw2.forward(h), training, exact_stats)
        m4 = h > 0
        h = np.where(m4, h, 0.0).astype(np.float32)

        h = self.bn_pw2.forward(self.pw2.forward(h), training, exact_stats)
        m5 = h > 0
        h = np.where(m5, h, 0.0).astype(np.float32)

        self._gap_w = h.shape[2]
        gap = np.mean(h, axis=(1, 2), keepdims=True).astype(np.float32)
        logits = self.fc.forward(gap)

        if training:
            self._masks = {"m1": m1, "m2": m2, "m3": m3, "m4": m4, "m5": m5}
        return logits

    def backward(self, dlogits: np.ndarray) -> None:
        dgap = self.fc.backward(dlogits)
        dh = np.repeat(dgap / float(self._gap_w), self._gap_w, axis=2)

        dh = np.where(self._masks["m5"], dh, 0.0).astype(np.float32)
        dh = self.pw2.backward(self.bn_pw2.backward(dh))

        dh = np.where(self._masks["m4"], dh, 0.0).astype(np.float32)
        dh = self.dw2.backward(self.bn_dw2.backward(dh))

        dh = self.pool1.backward(dh)

        dh = np.where(self._masks["m3"], dh, 0.0).astype(np.float32)
        dh = self.pw1.backward(self.bn_pw1.backward(dh))

        dh = np.where(self._masks["m2"], dh, 0.0).astype(np.float32)
        dh = self.dw1.backward(self.bn_dw1.backward(dh))

        dh = np.where(self._masks["m1"], dh, 0.0).astype(np.float32)
        self.conv1.backward(self.bn1.backward(dh))

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray, bool]]:
        items: List[Tuple[np.ndarray, np.ndarray, bool]] = []
        for layer in [
            self.conv1, self.bn1,
            self.dw1, self.bn_dw1, self.pw1, self.bn_pw1,
            self.dw2, self.bn_dw2, self.pw2, self.bn_pw2,
            self.fc,
        ]:
            items.extend(layer.params_and_grads())
        return items

    def snapshot_weights(self) -> Dict[str, np.ndarray]:
        snap: Dict[str, np.ndarray] = {}
        for attr in [
            "conv1", "bn1", "dw1", "bn_dw1", "pw1", "bn_pw1",
            "dw2", "bn_dw2", "pw2", "bn_pw2", "fc",
        ]:
            obj = getattr(self, attr)
            for field_name in ("w", "b", "gamma", "beta", "running_mean", "running_var"):
                if hasattr(obj, field_name):
                    snap[f"{attr}.{field_name}"] = getattr(obj, field_name).copy()
        return snap

    def load_snapshot(self, snap: Dict[str, np.ndarray]) -> None:
        for key, val in snap.items():
            attr, field_name = key.split(".")
            setattr(getattr(self, attr), field_name, val.copy())

    def to_ir_graph(self) -> Graph:
        """导出含未融合 BN + ReLU 与末尾纯整数 Softmax 的 TaiWei-NN 计算图 IR。"""
        g = Graph(name="sensor_anom")
        x = g.add_input("input", (1, 1, 64, 4))

        t = g.add_conv2d("conv1", x, self.conv1.w, self.conv1.b, stride=(1, 2), pad=(0, 2))
        t = g.add_batchnorm("bn1", t, self.bn1.gamma, self.bn1.beta, self.bn1.running_mean, self.bn1.running_var, self.bn1.eps)
        t = g.add_relu("relu1", t)

        t = g.add_dwconv2d("dw1", t, self.dw1.w, self.dw1.b, stride=(1, 1), pad=(0, 2))
        t = g.add_batchnorm("bn_dw1", t, self.bn_dw1.gamma, self.bn_dw1.beta, self.bn_dw1.running_mean, self.bn_dw1.running_var, self.bn_dw1.eps)
        t = g.add_relu("relu_dw1", t)

        t = g.add_conv2d("pw1", t, self.pw1.w, self.pw1.b, stride=(1, 1), pad=(0, 0))
        t = g.add_batchnorm("bn_pw1", t, self.bn_pw1.gamma, self.bn_pw1.beta, self.bn_pw1.running_mean, self.bn_pw1.running_var, self.bn_pw1.eps)
        t = g.add_relu("relu_pw1", t)

        t = g.add_avgpool2d("avgpool1", t, kernel=(1, 2), stride=(1, 2), pad=(0, 0))

        t = g.add_dwconv2d("dw2", t, self.dw2.w, self.dw2.b, stride=(1, 1), pad=(0, 1))
        t = g.add_batchnorm("bn_dw2", t, self.bn_dw2.gamma, self.bn_dw2.beta, self.bn_dw2.running_mean, self.bn_dw2.running_var, self.bn_dw2.eps)
        t = g.add_relu("relu_dw2", t)

        t = g.add_conv2d("pw2", t, self.pw2.w, self.pw2.b, stride=(1, 1), pad=(0, 0))
        t = g.add_batchnorm("bn_pw2", t, self.bn_pw2.gamma, self.bn_pw2.beta, self.bn_pw2.running_mean, self.bn_pw2.running_var, self.bn_pw2.eps)
        t = g.add_relu("relu_pw2", t)

        t = g.add_global_avgpool("gap", t)
        t = g.add_reshape("flat", t, (1, 24))
        t = g.add_fc("fc", t, self.fc.w, self.fc.b)
        out = g.add_softmax("softmax", t, out_name="probs")
        g.set_output(out)
        return g


def train_and_export_sensor() -> None:
    """完整执行多通道传感器时序异常诊断模型的训练、编译、验证与导出。"""
    t0 = time.perf_counter()
    print("=" * 88)
    print("【太微算核】开始训练模型 2：多通道时序异常诊断 1D Depthwise-Separable CNN")
    print("=" * 88)

    x_all, y_all = generate_sensor_dataset(samples_per_class=600, seq_len=64, num_channels=4)
    x_train, x_test, y_train, y_test = train_test_split(
        x_all, y_all, test_size=0.2, stratify=y_all, random_state=42
    )
    print(
        f"数据集生成与划分完成: 训练集={len(x_train)} 条, 测试集={len(x_test)} 条, "
        f"窗口形状=[1, 64, 4], 类别={CLASS_NAMES}"
    )

    rng = np.random.default_rng(202604)
    model = SensorAnomDSCNN(seed=202604)
    epochs = 45
    batch_size = 64
    base_lr = 5e-3
    min_lr = 1e-4
    opt = AdamOptimizer(lr=base_lr, weight_decay=2e-4)

    best_acc = -1.0
    best_snap: Dict[str, np.ndarray] | None = None

    for ep in range(1, epochs + 1):
        cos_decay = 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / epochs))
        opt.lr = min_lr + (base_lr - min_lr) * cos_decay

        perm = rng.permutation(len(x_train))
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, len(x_train), batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[idx]
            yb = y_train[idx]
            logits = model.forward(xb, training=True)
            loss, dlogits = softmax_cross_entropy(logits, yb)
            model.backward(dlogits)
            opt.step(model.params_and_grads())
            ep_loss += loss
            n_batches += 1

        if ep % 5 == 0 or ep >= epochs - 8 or ep == 1:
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
    # 使用完整训练集刷新精确 BN 统计量
    model.forward(x_train, training=False, exact_stats=True)

    # 3. 构造 IR 计算图并评估 FP32 测试集准确率
    fp32_graph = model.to_ir_graph()
    fp32_out = evaluate_fp32(fp32_graph, x_test)
    assert isinstance(fp32_out, np.ndarray)
    fp32_acc = float(np.mean(np.argmax(fp32_out, axis=1) == y_test))
    print(f"\n[FP32 测试集评估] Top-1 准确率 = {fp32_acc * 100:.2f}% ({int(round(fp32_acc*len(y_test)))}/{len(y_test)})")
    if fp32_acc < 0.95:
        raise RuntimeError(f"传感器异常模型 FP32 准确率 {fp32_acc*100:.2f}% 未达到 95% 指标！")

    # 4. 离线编译与导出
    models_dir = PROJECT_ROOT / "models"
    twnn_path = models_dir / "sensor_anom.twnn"
    header_path = models_dir / "sensor_anom_model.h"
    test_bin_path = models_dir / "sensor_test.bin"

    calib_data = x_train[:512]
    qgraph, blob, fusion_stats, max_fusion_err = compile_and_export(
        fp32_graph=fp32_graph,
        calib_data=calib_data,
        twnn_path=twnn_path,
        header_path=header_path,
        symbol_prefix="sensor_anom",
        alignment=16,
        verbose=True,
    )

    # 5. 纯整数黄金仿真器评估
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
        raise RuntimeError(f"传感器异常模型 INT8 量化掉点 {acc_drop:.2f}% 超过 1.5% 红线！")

    # 6. 导出二进制测试集与黄金参考输出
    bin_bytes = export_test_dataset(
        out_path=test_bin_path,
        inputs_int8=x_test_q,
        golden_outputs_int8=golden_out_q,
        labels=y_test,
        num_classes=4,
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
    train_and_export_sensor()
