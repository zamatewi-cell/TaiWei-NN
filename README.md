# 太微算核 / TaiWei-NN

> **面向 MCU 与嵌入式 Linux 的纯 C99 零依赖、零动态内存分配（Zero-`malloc`）全整数 INT8 神经网络推理引擎与离线优化编译器**

[![Language](https://img.shields.io/badge/C-C99%20Zero--Deps-blue.svg)](#快速开始)
[![Quantization](https://img.shields.io/badge/Quantization-INT8%20Q0.31-brightgreen.svg)](#核心技术亮点)
[![Runtime](https://img.shields.io/badge/Runtime-Zero%20malloc%20%7C%20XIP-orange.svg)](#核心技术亮点)
[![SIMD](https://img.shields.io/badge/Backend-SCALAR%20%7C%20FAST%20%7C%20AVX2%20%7C%20NEON-purple.svg)](#核心技术亮点)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

**太微算核（TaiWei-NN）** 是一套从零原创实现的端侧深度学习编译与推理系统，核心推理库仅包含 **10 个纯 C99 源文件与 3 个头文件**，不依赖 C++、STL、`<math.h>` 或任何第三方库，可在 **无 FPU、仅 20 KB SRAM / 64 KB Flash 的 STM32F103 裸机 MCU** 与 **嵌入式 Linux / x86-64 平台**上无修改编译运行。

配套纯 NumPy 离线编译器完整覆盖 **算子融合（Conv/DWConv + BN + ReLU/ReLU6）→ 逐通道 INT8 静态校准量化 → 带残差跳连的 DAG 静态内存规划 → 扁平二进制 `.twnn` / Flash ROM 数组代码生成**，并与 C 推理引擎三档后端达成 **逐 bit 100% 数值一致（最大绝对误差严格为 `0`）**。

---

## 核心架构总览

```mermaid
flowchart TB
    subgraph OFFLINE["离线优化编译器 (tools/twnn_compiler/ · 纯 NumPy 零深度学习框架依赖)"]
        direction LR
        M0["FP32 计算图<br/>(ir.Graph)"] --> P1["Pass 1: 算子融合<br/>Conv/DWConv + BN 数学折叠<br/>ReLU/ReLU6 截断融合"]
        P1 --> P2["Pass 2: INT8 校准量化<br/>逐通道对称权重 + 非对称激活<br/>Q0.31 定点乘子 (mult, shift)"]
        P2 --> P3["Pass 3: DAG 静态内存规划<br/>张量生命周期分析 [写, 末读]<br/>16B 对齐贪心区间装箱"]
        P3 --> P4["Pass 4: 代码生成与仿真<br/>扁平序列化 + IEEE CRC32<br/>纯整数黄金仿真对拍"]
    end

    P4 -->|"嵌入式 Linux / 桌面"| F1[".twnn 扁平二进制模型<br/>(POSIX mmap 只读零拷贝)"]
    P4 -->|"裸机 MCU (STM32 等)"| F2["*_model.h 常量字节数组<br/>(Flash .rodata 原地执行 XIP)"]

    subgraph RUNTIME["纯 C99 零 malloc 推理运行时 (include/ & src/ · 支持 -DTW_NO_STDIO)"]
        direction TB
        L1["零拷贝模型加载与 5 重防御校验<br/>魔数 · 版本 · IEEE CRC32 · 64位防溢出边界 · 逐张量/算子检查"]
        L2["静态内存上下文 tw_ctx_t (全程零堆分配)<br/>外部静态 s_arena[] + 可选 s_scratch[] + 内置逐层微秒 Profiler"]
        L3["统一算子调度器 tw_dispatch_op (9 大核心算子)<br/>Conv2D(含1D) · DWConv2D · FC · Max/Avg/GlobalAvgPool · Add · Softmax · Reshape"]
        subgraph BACKEND["三档逐 bit 100% 一致计算后端 (运行期热切换)"]
            B1["TW_BACKEND_SCALAR<br/>纯 C99 标量参考<br/>零临时区 · 任意 MCU"]
            B2["TW_BACKEND_FAST<br/>分块 im2col + 4x4 寄存器分块<br/>权重行和外提 · 1x1 零拷贝"]
            B3["TW_BACKEND_SIMD<br/>AVX2 2x4 无饱和微内核<br/>ARM NEON 宽乘累加"]
        end
        L1 --> L2 --> L3 --> BACKEND
    end

    F1 --> L1
    F2 --> L1
```

---

## 核心技术亮点

### 1. 全整数 Q0.31 定点重缩放与零浮点热路径
- **高精度定点化**：离线借助 `math.frexp` 将逐输出通道实数缩放因子 $M_c = \frac{S_x S_{w,c}}{S_y}$ 分解为 `(mult, shift)`，其中 $\text{mult} \in [2^{30}, 2^{31}-1]$，保留 30~31 位有效尾数（精度高于 FP32 的 24 位尾数）。
- **64 位防溢出与零 UB 舍入**：运行时 `tw_requantize_q31` 在 `int64_t` 上完成精确乘积（证明 $|\text{prod}| < 2^{62}$ 绝不溢出），统一转无符号幅值执行对称远离零四舍五入，杜绝 C99 负数移位与 `INT64_MIN` 取反未定义行为。
- **全算子零浮点与零 `<math.h>`**：残差 `ADD` 采用 7 步防 UB 高精定点缩放对齐；`AvgPool/GAP` 使用 64 位整数对称舍入除法 `tw_div_round_i32`；`Softmax` 采用仅占 **112 字节 ROM** 的 3 级分解查表指数 `tw_exp_neg_q8_to_q16`，在 $[0, 12)$ 上相对误差低于 $3\times 10^{-5}$。

### 2. 离线 `Conv / DWConv + BatchNorm + ReLU/ReLU6` 算子融合
- 在 `float64` 中间精度下，将推理态 BatchNorm 参数 $(\gamma, \beta, \mu, \sigma^2, \epsilon)$ 数学精确折叠进前驱卷积核权重与偏置，彻底消除运行时 BN 除法与开方，融合前后误差低至 $10^{-8} \sim 10^{-6}$ 量级。
- 将 `ReLU / ReLU6` 零开销融合为整型截断上下界 `[act_min, act_max]`，直接复用重缩放末尾的 `tw_clamp_i8`，消除全部独立激活层调度与中间特征图访存。
- 实测将 `digits_resnet` 从 **24 层压缩至 12 层**、`sensor_anom` 从 **20 层压缩至 10 层**。

### 3. 支持残差跳连分支（DAG）的静态张量内存规划器
- 区别于仅支持串行网络的简单乒乓双缓冲，离线规划器对任意 DAG（含 ResNet 跨层跳连）执行精确的闭区间生命周期分析 `[first_write_op, last_read_op]`，天然防止同层输入输出重叠及残差分支被提前覆写。
- 采用**按对齐尺寸降序的 16 字节对齐贪心区间装箱算法**，并内置编译期 $O(T^2)$ 全对并发冲突强断言 + 运行期表边界复核双保险。
- 实测 `digits_resnet` 静态 SRAM 从 `8,720 B` 压降至 **`4,608 B`（节省 `47.16%`）**，`sensor_anom` 从 `3,296 B` 压降至 **`1,280 B`（节省 `61.17%`）**，轻松放进 STM32F103 的 20 KB SRAM。

### 4. 三档逐 bit 一致计算后端与极限内存优雅回退
- **逐 bit 严格等价**：AVX2 路径摒弃存在 16 位静默饱和风险的 `_mm256_maddubs_epi16`，采用 `_mm256_cvtepi8_epi16` + `_mm256_madd_epi16` 32 位精确累加 + 2×4 YMM 零寄存器溢出微内核 + 8 元素 SSE 尾块（精准命中 `K=9` 小卷积核）；同步支持 ARM NEON `vmull_s8 + vpadalq_s16`。
- **零点补偿外提与 1×1 零拷贝**：利用代数展开将权重行和补偿项 $\text{bias}_n - Z_a \sum_k B_{n,k}$ 外提到 $M$ 循环之外；`1x1 (s=1, p=0)` 点卷积零拷贝直通 GEMM（零 scratch）。
- **无 `scratch` 永不崩溃**：常规卷积使用 `tile_m <= 64` 的 L1 友好分块 `im2col`；当 MCU 侧传入 `scratch_buf == NULL` 或容量不足 1 行时，自动优雅回退至无临时缓冲的直接点积路径，全程绝不 `malloc`、绝不崩溃。

---

## 全量测试与跨平台验证数据

> 以下全部指标均来自跨平台验证报告 [docs/verification_report.md](docs/verification_report.md) 的真实编译与运行实测结果。

### 1. 端侧模型压缩、精度与全样本黄金对拍

| 模型名称 | 任务与网络架构 | 算子融合 | 体积压缩 (FP32 → `.twnn`) | 静态 Arena 复用 (朴素 → 峰值) | FP32 / INT8 测试集 Top-1 | C 三档 vs Python 黄金对拍 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`digits_resnet`** | 手写数字 10 分类<br/>2D 双残差 CNN (`8×8×1`) | 24 → 12 层<br/>(折 BN×6, 融 ReLU×6) | 41,608 B → **13,968 B**<br/>(`2.98×`) | 8,720 B → **4,608 B**<br/>(**节省 47.16%**) | FP32 **99.44%** / INT8 **99.44%** (358/360)<br/>量化掉点 **0.00%** | 360 样本全量对拍<br/>**max_err = 0 / 0 / 0 / 0** |
| **`sensor_anom`** | 4 通道传感时序 4 类异常诊断<br/>1D 深度可分离 CNN (`1×64×4`) | 20 → 10 层<br/>(折 BN×5, 融 ReLU×5) | 8,208 B → **4,736 B**<br/>(`1.73×`) | 3,296 B → **1,280 B**<br/>(**节省 61.17%**) | FP32 **99.38%** / INT8 **99.17%** (476/480)<br/>量化掉点 **0.21%** | 480 样本全量对拍<br/>**max_err = 0 / 0 / 0 / 0** |
| **`unit_all_ops`** | 单图全 9 算子 + 3 激活<br/>+ 空洞卷积 + 残差边界测试 | 11 层覆盖 `op_types=[1..9]` | **3,328 B**<br/>(CRC32: `0xA6BBC994`) | 2,592 B → **1,536 B**<br/>(**节省 40.74%**) | Argmax **100.00%**<br/>(含 `-128/127/zp` 极值) | 32 样本全量对拍<br/>**max_err = 0 / 0 / 0 / 0** |

> 注：表中 `0 / 0 / 0 / 0` 依次代表 **SCALAR / FAST / SIMD / Flash ROM 零拷贝**四路径与 Python 纯整数黄金仿真器在总计 **872 条测试样本**上的最大绝对误差，全部严格为 0。

### 2. 三档计算后端基准压测（`demo_bench 1000` 双编译器独占 CPU 千轮实测）

| 编译环境 | 模型（理论计算量） | 后端档位 | 平均单帧耗时 (μs) | 吞吐率 (FPS) | 相对 SCALAR 加速比 | 等效算力 (MMAC/s) | 三档逐 bit 一致性 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Windows MSVC 2022**<br/>(`/O2 /arch:AVX2`) | **`digits_resnet`**<br/>(198,880 MACs, 12 层) | `SCALAR` / `FAST` / **`SIMD`** | `276.91` / `163.48` / **`78.71`** | `3,611` / `6,117` / **`12,705.5`** | `1.00×` / `1.69×` / **`3.52×`** | **`2,526.87`** | **逐 bit 一致 (`0` 误差)** |
| **WSL2 Linux GCC 13.3**<br/>(`-O2 -mavx2`) | **`digits_resnet`**<br/>(198,880 MACs, 12 层) | `SCALAR` / `FAST` / **`SIMD`** | `491.29` / `234.81` / **`102.35`** | `2,036` / `4,259` / **`9,770.4`** | `1.00×` / `2.09×` / **`4.80×`** | **`1,943.14`** | **逐 bit 一致 (`0` 误差)** |
| **Windows MSVC 2022**<br/>(`/O2 /arch:AVX2`) | **`sensor_anom`**<br/>(35,964 MACs, 10 层) | `SCALAR` / `FAST` / **`SIMD`** | `56.54` / `29.08` / **`13.28`** | `17,686` / `34,384` / **`75,306.9`** | `1.00×` / `1.94×` / **`4.26×`** | **`2,708.34`** | **逐 bit 一致 (`0` 误差)** |
| **WSL2 Linux GCC 13.3**<br/>(`-O2 -mavx2`) | **`sensor_anom`**<br/>(35,964 MACs, 10 层) | `SCALAR` / `FAST` / **`SIMD`** | `101.58` / `45.08` / **`22.53`** | `9,844` / `22,185` / **`44,385.3`** | `1.00×` / `2.25×` / **`4.51×`** | **`1,596.27`** | **逐 bit 一致 (`0` 误差)** |

- **逐层 Profiler 热点洞察（500 轮均值）**：`digits_resnet` 中算力占比达 55.6% 的 `#05 CONV2D`（110,592 MACs）在 AVX2 2×4 微内核加速下，Windows MSVC 下从 `71.24 μs` 降至 `7.20 μs`（**单层加速 `9.89×`**），Linux GCC 13.3 下从 `177.89 μs` 降至 `8.68 μs`（**单层加速 `20.49×`**）；卷积大幅加速后，双平台均一致定位到残差 `#03/#08 ADD` 占 SIMD 总耗时 `32.0% ~ 37.6%`，成为遵循阿姆达尔定律后的下一阶段向量化优化目标。
- **AIoT 实时传感流与 MCU 闭环**：`demo_sensor_stream`（Flash 零拷贝 + 1,280 B Arena）20 帧连续工况诊断 **20/20（100.0%）** 准确命中（置信度 `99.6%`），端到端均值 Windows **`18.67 μs`（`53,553.3 FPS`）**、Linux GCC **`14.65 μs`（`68,273.4 FPS`）**；`main_mcu_demo` 4 类工况 **4/4** 以 `99%` 置信度闭环命中。

### 3. 双编译器严苛零警告、ELF 符号审计与 ASan/UBSan 终审

- **双编译器全模式零警告编译**：**WSL2 Ubuntu 24.04 GCC 13.3.0**（`-std=c99 -O2 -Wall -Wextra -Werror` + 根目录 `Makefile`）与 **Windows MSVC 2022**（`/std:c11 /O2 /W4 /WX /utf-8`）均在 **AVX2 主构建**、**无 SIMD 纯 C 回退 FAST** 与 **MCU 裸机 `-DTW_NO_STDIO`（含 `-DTW_MCU_TARGET`）** 下全部 **0 警告 0 错误**通过；**Python 3.13.2** 独立复检 9 个结构体字节对齐、3 个 `.twnn` 16B 段对齐/CRC32 及 `*_model.h` 逐字节 100% 一致。
- **ASan + UBSan 内存安全与未定义行为终审**：在 GCC 13.3.0 下启用 `-fsanitize=address,undefined -fno-omit-frame-pointer` 及严格泄漏/初始化顺序/字符串检查选项，全量运行 `test_ops`（670 断言）、`test_models`（872 样本）、`demo_sensor_stream`、`main_mcu_demo` 与 `demo_bench 100`，全部以退出码 `0` 通过，**0 内存越界、0 内存泄漏、0 有符号溢出/移位/对齐 UB**。
- **双平台目标文件符号铁证（Linux `nm -u` + Windows `dumpbin /SYMBOLS`）**：
  - **POSIX 零拷贝实证**：Linux 常规构建下 `nm -u tw_model.o` 仅导入 `open`/`fstat`/`mmap`/`munmap`/`close`/`tw_crc32`（100% 走只读 `mmap` 零拷贝，连 `malloc`/`fopen` 均未链接），`tw_runtime.o` 导入 `clock_gettime`。
  - **裸机零堆零浮点实证**：`-DTW_NO_STDIO` 编译出的全部 11 个目标文件（含 `main_mcu_demo`）经 Linux `nm -u` 与 Windows `dumpbin /SYMBOLS` 双重审计，均 **0 处堆（`malloc/free`）、0 处 `stdio`、0 处 `libm` 外部符号**（Linux ELF 中 `tw_crc32.o` 与 `tw_gemm.o` 未定义外部符号数为 **0**；Windows 下全部 7 个算子/GEMM 与 `main_mcu_demo.obj` 连 `_fltused` 浮点标记均为 **0**）。
- **双平台四版本全量功能回归**：MSVC（AVX2 / No-SIMD）与 GCC（AVX2 / No-SIMD）四个构建版本的 `test_ops` 均 **12/12 用例、670/670 断言全绿**，`test_models` 均完成 **872/872 样本**四路径零误差对拍。

---

## 设计参考与原创声明

本项目在系统架构设计与数学方法上汲取了开源端侧推理生态的经典思想，**全部 C99 运行时源码、算子加速内核、Python 离线优化编译器及测试套件均为 100% 零第三方依赖原创编写**。诚实列出各参考对象及本项目针对性解决的工程痛点：

| 参考开源项目 | 汲取的核心思想 | 本项目针对性解决的痛点与差异化实现 |
| :--- | :--- | :--- |
| **TFLite Micro** | 扁平模型表示、非对称 INT8 量化体系与静态 Arena 内存规划思想 | TFLite Micro 深度依赖 C++17 模板、FlatBuffers 工具链与数百个源码文件，Keil/裸机移植门槛极高；**太微算核**以 10 个纯 C99 源文件零依赖实现，内置极简 64B 头扁平 `.twnn` 格式与 IEEE CRC32 防篡改，分钟级移植任意 MCU。 |
| **CMSIS-NN** | 逐通道 Q0.31 定点重缩放数学推导与通道连续排布思想 | CMSIS-NN 定位为 ARM 专用底层算子库，缺少图调度引擎、离线融合与跨平台支持；**太微算核**提供完整离线编译器（BN 融合 + DAG 内存复用）+ 跨架构运行时（x86 AVX2 / ARM NEON / 纯 C99 MCU 通用）。 |
| **NNoM** | 面向 MCU 的纯 C 轻量化嵌入式 API 哲学 | NNoM 缺乏原生 SIMD 向量化后端与严格的跨语言逐 bit 对拍保障；**太微算核**提供 SCALAR/FAST/SIMD 三档热切换，摒弃 `maddubs` 饱和陷阱，保证与 Python 黄金仿真器 100% 逐 bit 零误差。 |
| **llama2.c** | 极简、透明、零依赖、人人可读懂每一行的单工程美学 | 将“极致透明与零依赖”理念延伸至端侧 CNN/ResNet 通用视觉与传感推理领域，甚至连训练与编译也做到零 PyTorch/TF 依赖，拉仓即可秒级端到端复现。 |

---

## 项目目录结构

```text
TaiWei-NN/
├── include/                          # 纯 C99 跨语言二进制契约与公开 API
│   ├── tw_format.h                   #   .twnn 扁平二进制头/张量/算子结构体与编译期断言
│   ├── taiwei.h                      #   统一公开 API、错误码、静态内存统计与 Profiler
│   └── tw_ops.h                      #   算子参数契约、无 UB 全整数数学内联库与内核声明
├── src/                              # 零 malloc 运行时核心（支持 -DTW_NO_STDIO 裸机编译）
│   ├── tw_crc32.c                    #   64 字节 ROM 半字节查表法 IEEE 802.3 CRC32
│   ├── tw_model.c                    #   Flash ROM 零拷贝加载 / POSIX mmap / 5 重防御校验
│   ├── tw_runtime.c                  #   静态内存运行时上下文、拓扑调度与微秒级 Profiler
│   └── ops/                          #   全整数三档逐 bit 一致算子库
│       ├── tw_dispatch.c             #     9 大算子统一分发器
│       ├── tw_gemm.c                 #     点积与 GEMM（4x4 FAST / AVX2 2x4 / ARM NEON）
│       ├── tw_op_conv2d.c            #     标准 2D/1D 卷积（1x1 零拷贝 / 分块 im2col / 无 scratch 回退）
│       ├── tw_op_dwconv2d.c          #     深度可分离卷积（通道并行，零 scratch）
│       ├── tw_op_fc.c                #     全连接层（复用三档 GEMM 内核）
│       ├── tw_op_pool.c              #     MaxPool2D / AvgPool2D / GlobalAvgPool
│       └── tw_op_elemwise.c          #     残差 ADD / 112B 查表 Softmax / 零拷贝 Reshape
├── tools/                            # 纯 NumPy 离线编译器与端到端训练脚本（零 PyTorch/TF）
│   ├── twnn_compiler/
│   │   ├── ir.py                     #     计算图 IR 与 FP32 参考求值器
│   │   ├── passes.py                 #     Conv+BN+ReLU 算子融合 + DAG 静态内存规划器
│   │   ├── quantizer.py              #     逐通道 INT8 静态校准量化 + 纯整数黄金仿真器
│   │   └── codegen.py                #     .twnn 二进制、*_model.h ROM 头文件与测试集导出
│   ├── train_digits_resnet.py        #   手写数字 2D 双残差 CNN 纯 NumPy 训练与编译导出
│   └── train_sensor_anom.py          #   4 通道传感异常诊断 1D CNN 训练与编译导出
├── models/                           # 编译产出的即用模型与黄金测试集
│   ├── digits_resnet{.twnn,_model.h} #   手写数字残差模型 + Flash 数组（+ digits_test.bin）
│   ├── sensor_anom{.twnn,_model.h}   #   传感异常诊断模型 + Flash 数组（+ sensor_test.bin）
│   └── unit_all_ops{.twnn,_model.h}  #   全 9 算子边界测试模型（+ unit_all_ops_test.bin）
├── tests/                            # 严苛单元测试与端到端全样本对拍
│   ├── test_ops.c                    #   12 组全算子/防御/三档逐 bit 一致单元测试
│   └── test_models.c                 #   全样本黄金对拍、双路径加载校验与混淆矩阵
├── examples/                         # 性能基准压测与实时 AIoT 演示
│   ├── demo_bench.c                  #   三档后端加速压测与内置逐层 Profiler 热点柱状图
│   └── demo_sensor_stream.c          #   Flash 零拷贝 + 1,280B Arena 的 20 帧实时传感流诊断
├── ports/stm32f103/                  # STM32F103C8T6 无 FPU 裸机零 malloc 移植模板
│   └── main_mcu_demo.c               #   含 DWT->CYCCNT 72MHz 与 USART1 寄存器级 BSP
├── docs/                             # 架构源码导读与跨平台全量验证报告
├── Makefile                          # 跨平台 GNU Makefile（GCC/Clang）
└── CMakeLists.txt                    # 跨平台 CMake 构建（MSVC / GCC / Clang / ARM NEON）
```

---

## 快速开始（编译与运行指南）

### 方式一：Linux / macOS（GNU Make 或 CMake）

```bash
# 1. 使用 Make 一键构建并运行全量测试与性能压测（默认开启 AVX2）
make test
make bench

# 关闭 SIMD 验证纯 C99 标量 + FAST 自动回退模式
make clean && make SIMD=0 test

# 2. 或使用 CMake（支持 x86 AVX2 / ARM Linux NEON）
cmake -B build -DCMAKE_BUILD_TYPE=Release -DTW_ENABLE_AVX2=ON
cmake --build build -j
./build/test_ops
./build/test_models
./build/demo_bench 1000
./build/demo_sensor_stream

# 嵌入式 Linux ARM 开发板（如 Cortex-A53/A7）开启 NEON 构建：
cmake -B build -DCMAKE_BUILD_TYPE=Release -DTW_ENABLE_AVX2=OFF -DTW_ENABLE_NEON=ON
cmake --build build -j
```

### 方式二：Windows（MSVC 2022 命令行或 CMake）

> **注意**：源码包含详尽简体中文注释，在中文 Windows 环境下使用 `cl.exe` 编译务必附带 **`/utf-8`** 参数以避免 C4819 编码警告。

```powershell
# 在 "x64 Native Tools Command Prompt for VS 2022" 或初始化 vcvars64.bat 后执行：
mkdir build -Force
$CORE = "src\tw_crc32.c","src\tw_model.c","src\tw_runtime.c","src\ops\tw_gemm.c","src\ops\tw_op_conv2d.c","src\ops\tw_op_dwconv2d.c","src\ops\tw_op_fc.c","src\ops\tw_op_pool.c","src\ops\tw_op_elemwise.c","src\ops\tw_dispatch.c"

# 编译全量测试与演示程序（严苛 /W4 /WX 零警告 + AVX2）
cl /nologo /std:c11 /O2 /W4 /WX /arch:AVX2 /utf-8 /Iinclude /Imodels tests\test_ops.c $CORE /Fe:build\test_ops.exe /Fo:build\
cl /nologo /std:c11 /O2 /W4 /WX /arch:AVX2 /utf-8 /Iinclude /Imodels tests\test_models.c $CORE /Fe:build\test_models.exe /Fo:build\
cl /nologo /std:c11 /O2 /W4 /WX /arch:AVX2 /utf-8 /Iinclude /Imodels examples\demo_bench.c $CORE /Fe:build\demo_bench.exe /Fo:build\
cl /nologo /std:c11 /O2 /W4 /WX /arch:AVX2 /utf-8 /Iinclude /Imodels examples\demo_sensor_stream.c $CORE /Fe:build\demo_sensor_stream.exe /Fo:build\

# 依次运行验收
.\build\test_ops.exe
.\build\test_models.exe
.\build\demo_bench.exe 1000
.\build\demo_sensor_stream.exe
```

### 方式三：复现 Python 纯 NumPy 模型训练与离线编译

仅需 `numpy`、`scipy`、`scikit-learn`（无需 PyTorch/TensorFlow）：

```bash
python tools/train_digits_resnet.py
python tools/train_sensor_anom.py
python -m tools.twnn_compiler.codegen
```

---

## 极简 C99 API 上手示例

```c
#include "taiwei.h"
#include "sensor_anom_model.h"  /* 编译器导出的 Flash ROM 只读模型数组 */

/* 全程零 malloc：仅声明静态 SRAM 激活池（1,280 字节） */
static uint8_t    s_arena[SENSOR_ANOM_ARENA_SIZE];
static tw_model_t s_model;
static tw_ctx_t   s_ctx;

int infer_once(const int8_t input_window[256], int8_t probs_i8[4]) {
    /* 1. Flash ROM 原地零拷贝加载 + 自动校验魔数、表边界与 IEEE CRC32 */
    if (tw_model_load_buffer(&s_model, g_sensor_anom_model_data, SENSOR_ANOM_MODEL_SIZE) != TW_OK)
        return -1;

    /* 2. 绑定静态 Arena（scratch 传 NULL 即启用零额外内存回退模式） */
    if (tw_runtime_init(&s_ctx, &s_model, s_arena, sizeof(s_arena), NULL, 0) != TW_OK)
        return -2;

    /* 3. 写入 INT8 传感器窗口并执行全整数前向推理（可选切换 SCALAR/FAST/SIMD） */
    tw_set_input_i8(&s_ctx, input_window, 256);
    if (tw_run(&s_ctx) != TW_OK)
        return -3;

    /* 4. 读出 INT8 定点 Softmax 概率（scale=1/256, zp=-128） */
    tw_get_output_i8(&s_ctx, probs_i8, 4);
    return 0;
}
```

---

## STM32F103（无 FPU 裸机）移植说明

项目已在 [ports/stm32f103/main_mcu_demo.c](ports/stm32f103/main_mcu_demo.c) 提供完整的 STM32F103C8T6（ARM Cortex-M3 @ 72 MHz，无 FPU，64 KB Flash / 20 KB SRAM）裸机移植参考，移植到 Keil MDK 5 / STM32CubeIDE / `arm-none-eabi-gcc` 仅需 **4 步**：

1. **加入核心源码**：将 `include/*.h`、`src/tw_crc32.c`、`src/tw_model.c`、`src/tw_runtime.c`、`src/ops/*.c` 与 `models/sensor_anom_model.h` 加入工程；
2. **添加零标准库宏**：在预处理器宏中定义 **`TW_NO_STDIO`** 与 **`TW_MCU_TARGET`**（彻底移除文件 I/O 与堆分配符号依赖）；
3. **对接 3 个板级 BSP 接口**：
   - `board_dwt_init() / board_timer_us()`：内置 Cortex-M3 `DWT->CYCCNT` 72 MHz 寄存器级实现（含 32 位 59.6 秒无符号防回绕），经 `tw_set_timer_fn` 注入；
   - `board_uart_puts()`：默认使用 `USART1` 寄存器轮询，或一键替换为 `HAL_UART_Transmit`；
   - `board_adc_sample_i8()`：将 4 通道 ADC1 DMA 12-bit 采样经纯整数定标直写 `tw_get_input_ptr` 指向的 Arena 输入槽；
4. **烧录部署**：模型固化于 `.rodata` 仅占 **4,736 B Flash（7.2%）**，运行时静态 SRAM 严格仅占 **1,280 B（6.25%）**，堆占用 **0 B**。

---

## 配套技术文档

- **架构与核心源码导读**：[docs/code_walkthrough.md](docs/code_walkthrough.md)
- **跨平台全量测试与验证报告**：[docs/verification_report.md](docs/verification_report.md)

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。欢迎学习、二次开发与嵌入式端侧部署。
