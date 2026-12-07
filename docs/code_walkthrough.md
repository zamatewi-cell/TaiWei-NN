# 【太微算核 / TaiWei-NN】架构与核心源码导读

> 本文档面向希望深入了解太微算核底层实现或进行二次开发的嵌入式与算法工程师，按“模块地图 → `.twnn` 二进制布局 → 端到端调用链 → 四大底层核心原理”自底向上逐层拆解每一行关键源码，所有核心推导均附精确文件路径与行号。

---

## 0. 推荐源码阅读顺序

| 阶段 | 模块分层 | 建议精读文件 | 核心关注点 |
| :--- | :--- | :--- | :--- |
| **第一层** | 二进制契约与零拷贝骨架 | `include/tw_format.h`、`include/taiwei.h`<br>`src/tw_crc32.c`、`src/tw_model.c`、`src/tw_runtime.c` | `.twnn` 五段扁平字节布局、`tw_model_load_buffer` 的 5 重防御校验与零 `malloc` 运行时状态机 |
| **第二层** | 全整数数学原语与三档算子 | `include/tw_ops.h`、`src/ops/tw_dispatch.c`<br>`src/ops/tw_gemm.c`、`src/ops/tw_op_*.c` | `tw_requantize_q31` 防溢出推导、AVX2 无饱和累加选型、4×4 寄存器分块与无 `scratch` 优雅回退 |
| **第三层** | 离线优化编译器四阶段 Pass | `tools/twnn_compiler/{ir.py, passes.py, quantizer.py, codegen.py}` | Conv+BN 数学折叠、DAG 静态 Arena 存活区间分析与贪心装箱、纯整数黄金参考仿真器 |
| **第四层** | 回归测试、压测与 MCU 移植 | `tests/{test_ops.c, test_models.c}`<br>`examples/{demo_bench.c, demo_sensor_stream.c}`<br>`ports/stm32f103/main_mcu_demo.c` | C 与 Python 逐 bit 零误差对拍、逐层微秒级 Profiler 与 STM32F103 无 FPU 裸机 3 接口 BSP 移植 |

---

## 1. 全仓文件地图（File Map）

### 1.1 接口与二进制契约层（`include/`）

| 文件路径 | 行数 | 职责定位 | 核心结构体 / 关键函数 |
| :--- | :---: | :--- | :--- |
| `include/tw_format.h` | 200 | `.twnn` 扁平二进制格式跨语言契约（纯 C99，无隐式填充） | `TW_STATIC_ASSERT`、`tw_model_header_t`(64B)、`tw_tensor_desc_t`(48B)、`tw_op_desc_t`(32B) |
| `include/taiwei.h` | 246 | 面向应用层与 MCU 的统一公开编程接口（API） | `tw_model_t`、`tw_ctx_t`、`tw_profile_t`、`tw_mem_stats_t`、`tw_runtime_init`、`tw_run` |
| `include/tw_ops.h` | 476 | 算子私有参数契约、全整数无未定义行为（UB）数学内联库与内核声明 | 6 个参数结构体、`tw_requantize_q31`、`tw_div_round_i32`、`tw_exp_neg_q8_to_q16`、`tw_gemm_i8_i32_*` |

### 1.2 零动态分配运行时核心层（`src/`）

| 文件路径 | 行数 | 职责定位 | 核心实现亮点 |
| :--- | :---: | :--- | :--- |
| `src/tw_crc32.c` | 40 | IEEE 802.3 CRC32 校验（多项式 `0xEDB88320`） | 64 字节 ROM 半字节查找表，无全局可写状态，天然线程安全，与 `zlib.crc32` 逐 bit 对齐 |
| `src/tw_model.c` | 457 | 双模式模型加载（ROM 零拷贝 / 文件映射）与完整防御校验 | `tw_model_load_buffer`（零 malloc）、`tw_model_load_file`（POSIX `mmap` / Windows `fopen`）、64 位防溢出表越界检查 |
| `src/tw_runtime.c` | 489 | 静态内存推理上下文、拓扑调度循环与内置微秒级 Profiler | 全程零 `malloc`；支持 Windows QPC / POSIX `clock_gettime` / MCU 自定义回调 `tw_timer_us_fn` |

### 1.3 全整数三档算子与加速内核层（`src/ops/`）

| 文件路径 | 行数 | 职责定位 | 核心实现亮点 |
| :--- | :---: | :--- | :--- |
| `src/ops/tw_dispatch.c` | 39 | 9 大算子统一分发入口 | `tw_dispatch_op` 根据 `op->op_type` 零开销 `switch` 路由 |
| `src/ops/tw_gemm.c` | 902 | INT8 向量点积与量化通用矩阵乘法（GEMM）三档内核 | SCALAR 标量 / FAST 4×4 寄存器分块 + 权重行和外提 / SIMD AVX2 2×4 与 ARM NEON 微内核 |
| `src/ops/tw_op_conv2d.c` | 445 | 标准 2D 卷积（`H=1` 兼作 1D 时序卷积） | 1×1 点卷积零拷贝直通 GEMM；常规卷积走 `tile_m<=64` 分块 `im2col`；`scratch` 不足时无损回退直接点积 |
| `src/ops/tw_op_dwconv2d.c` | 518 | 深度可分离卷积（权重布局 `[1, KH, KW, C]`） | 通道维连续访存，零 scratch 需求；FAST 4 通道并行，AVX2 16/8 通道并行，NEON 8 通道并行 |
| `src/ops/tw_op_fc.c` | 130 | 全连接层（兼容 1D/2D/4D 自动展平） | 直接复用 `tw_gemm_i8_i32_*` 三档微内核（单样本 `M=1` 命中 1×4 通道并行路径） |
| `src/ops/tw_op_pool.c` | 529 | 最大池化、平均池化与全局平均池化 | MaxPool 使用 AVX2 `_mm256_max_epi8`（32B/拍）；AvgPool/GAP 使用 `tw_div_round_i32` 纯整数远离零舍入 |
| `src/ops/tw_op_elemwise.c` | 272 | 残差加法（ADD）、定点 Softmax 与形状重排（RESHAPE） | ADD 7 步防 UB 定点缩放；Softmax 112B 分解查表 + `C<=256` 固定栈缓存 / `C>256` 两遍零分配；RESHAPE 同偏移零拷贝 |

### 1.4 离线编译器与纯 NumPy 训练层（`tools/`）

| 文件路径 | 行数 | 职责定位 | 核心实现亮点 |
| :--- | :---: | :--- | :--- |
| `tools/twnn_compiler/ir.py` | 918 | 计算图中间表示（IR）与 FP32 参考求值器 | 定义 `Graph`、`Tensor`、`OpNode` 及离线融合专用虚拟算子（`BATCHNORM=101`、`RELU=102`、`RELU6=103`） |
| `tools/twnn_compiler/passes.py` | 451 | 离线图优化 Pass 与静态 Arena 内存规划器 | `fold_batchnorm_and_activation`（BN 折叠 + 激活融合 + 死张量清理）、`plan_static_arena`（DAG 存活分析 + 贪心装箱） |
| `tools/twnn_compiler/quantizer.py` | 820 | 静态校准量化器与纯整数黄金仿真器 | 逐通道对称权重 + 逐张量非对称激活；`simulate_int8_graph` 与 C 引擎 100% 逐 bit 对齐 |
| `tools/twnn_compiler/codegen.py` | 653 | `.twnn` 二进制、Flash 头文件与测试集生成器 | 双向 `struct.calcsize` 校验、16B 段对齐、IEEE CRC32 计算、`export_c_header` 生成 ROM 数组 |
| `tools/train_digits_resnet.py` | 703 | 模型 1（手写数字 2D 残差 CNN）纯 NumPy 训练与导出 | 零 PyTorch/TF，手写 Conv/DWConv/BN/Adam 反向传播，基于 `sklearn.datasets.load_digits` |
| `tools/train_sensor_anom.py` | 439 | 模型 2（4 通道传感时序异常诊断 1D CNN）训练与导出 | 面向智能座舱/育苗架 4 类物理工况，导出 `4,736 B` 模型 + `1,280 B` 静态 Arena |

### 1.5 验证、基准压测与嵌入式移植层（`tests/`、`examples/`、`ports/`）

| 文件路径 | 行数 | 职责定位 |
| :--- | :---: | :--- |
| `tests/test_ops.c` | 1,766 | 12 组全算子单元测试、边界极值、防御性损坏拦截与三档逐 bit 一致性断言 |
| `tests/test_models.c` | 461 | 全量样本端到端黄金对拍（文件加载 + Flash ROM 零拷贝双路径）与混淆矩阵输出 |
| `examples/demo_bench.c` | 350 | SCALAR / FAST / SIMD 三档性能压测（平均微秒、FPS、加速比、MMAC/s）与逐层 Profiler 热点图 |
| `examples/demo_sensor_stream.c` | 308 | 20 帧连续 4 通道传感器流工况诊断演示（零 `<math.h>` 依赖，Flash 零拷贝 + 1,280B Arena） |
| `ports/stm32f103/main_mcu_demo.c` | 340 | STM32F103 Cortex-M3（无 FPU）裸机移植模板（含 `DWT->CYCCNT` 与 `USART1` 寄存器级 BSP，支持 `-DTW_NO_STDIO`） |

---

## 2. 核心结构体与 `.twnn` 字节布局

### 2.1 `.twnn` 扁平化二进制文件布局

`.twnn` 采用**类 FlatBuffers 的零解析（Zero-Parse）扁平偏移设计**，全小端序（Little-Endian）、全定宽整型、各段默认 16 字节对齐（`TW_ARENA_ALIGN = 16U`，`include/tw_format.h:67`）。模型加载到内存或驻留 MCU Flash ROM 后，引擎只需校验头部与 CRC32，然后将结构体指针直接强转映射到偏移处即可原地读取，**无需反序列化、无需构建语法树、无需任何 `malloc`**。

```text
偏移 (Byte)
0x0000 +--------------------------------------------------------------------+
       |  [段 0] tw_model_header_t  (固定 64 字节, magic="TWNN", 含 crc32)  |
0x0040 +====================================================================+ <-- CRC32 校验起点 [64, total_size)
       |  [段 1] tw_tensor_desc_t[num_tensors]  (每项严格 48 字节)          |
       |         (尾部 0x00 填充至 16 字节对齐)                             |
       +--------------------------------------------------------------------+ <-- op_table_offset
       |  [段 2] tw_op_desc_t[num_ops]          (每项严格 32 字节, 拓扑序)  |
       |         (尾部 0x00 填充至 16 字节对齐)                             |
       +--------------------------------------------------------------------+ <-- param_pool_offset
       |  [段 3] param_pool (算子私有参数池, 每项 4 字节对齐)               |
       |         存放 tw_conv2d_param_t / tw_add_param_t / tw_softmax_param |
       |         (尾部 0x00 填充至 16 字节对齐)                             |
       +--------------------------------------------------------------------+ <-- weight_pool_offset
       |  [段 4] weight_pool (常量权重/INT32偏置/逐通道重缩放参数池)        |
       |         每个常量张量起始地址严格 16 字节对齐，利于 SIMD/DMA 访存   |
       |         (尾部 0x00 填充至 16 字节对齐)                             |
total  +====================================================================+ <-- CRC32 校验终点
```

### 2.2 跨语言结构体精确字节对齐表

C 端通过纯 C99 负数组长度技巧 `TW_STATIC_ASSERT`（`include/tw_format.h:42-45`）在编译期锁死大小；Python 端在 `tools/twnn_compiler/codegen.py:42-63` 通过 `assert struct.calcsize(...)` 同步校验，从源头消灭跨平台结构体空洞（Padding）错位问题。

#### ① 模型文件头 `tw_model_header_t`（严格 64 字节，`include/tw_format.h:115-134`）

| 字节偏移 | 类型 | 字段名 | 语义与约束 | Python `struct` 对应 |
| :---: | :---: | :--- | :--- | :---: |
| `0..3` | `uint32_t` | `magic` | 魔数 `0x4E4E5754U`（小端 ASCII `"TWNN"`） | `I` |
| `4..5` | `uint16_t` | `version` | 主版本号，当前固定 `1` | `H` |
| `6..7` | `uint16_t` | `flags` | 保留标志位，置 `0` | `H` |
| `8..11` | `uint32_t` | `total_size` | 整个 `.twnn` 二进制总字节数（含 64B 头） | `I` |
| `12..15` | `uint32_t` | `crc32` | 区间 `[64, total_size)` 的 IEEE 802.3 CRC32 | `I` |
| `16..19` | `uint32_t` | `num_tensors` | 张量描述符总数 | `I` |
| `20..23` | `uint32_t` | `num_ops` | 算子描述符总数（按拓扑执行序排列） | `I` |
| `24..27` | `uint32_t` | `arena_size` | 经静态复用规划后的最小 Arena SRAM 字节数 | `I` |
| `28..31` | `uint32_t` | `naive_arena_size` | 未复用时所有动态激活张量大小之和（统计压缩比用） | `I` |
| `32..47` | `uint32_t[4]` | `*_offset` | 4 个表/池的起始字节偏移（相对文件首字节 `0x00`） | `IIII` |
| `48..51` | `uint16_t[2]` | `input/output_tensor_idx` | 主输入与主输出张量在张量表中的索引 | `HH` |
| `52..63` | `uint32_t[3]` | `reserved[3]` | 保留字段置 `0`，凑满 64 字节自然对齐 | `3I` |

#### ② 张量描述符 `tw_tensor_desc_t`（严格 48 字节，`include/tw_format.h:154-167`）

| 字节偏移 | 类型 | 字段名 | 关键契约说明 |
| :---: | :---: | :--- | :--- |
| `0..3` | `uint8_t[4]` | `dtype`, `mem_type`, `ndim`, `reserved0` | `dtype`: `INT8(1)/INT32(2)/FP32(3)`；`mem_type`: `ARENA(0)` 或 `CONST(1)` |
| `4..19` | `int32_t[4]` | `dims[4]` | 激活张量统一 **NHWC**；Conv2D 权重 **OHWI** `[OC,KH,KW,IC]`；DWConv2D 权重 **`[1,KH,KW,C]`**（通道 `C` 连续对齐）；重缩放张量 `[OC,2,1,1]` |
| `20..23` | `uint32_t` | `data_offset` | 若 `ARENA` 则相对 `ctx->arena_buf`；若 `CONST` 则相对 `model->weight_pool` |
| `24..27` | `uint32_t` | `byte_size` | 严格等于 `prod(dims[0..ndim-1]) * sizeof(dtype)`（加载时防溢出复核） |
| `28..35` | `float`, `int32_t` | `scale`, `zero_point` | `scale` 仅用于最外层输入量化/输出反量化；推理热路径只读整型 `zero_point` |
| `36..47` | `uint32_t[3]` | `reserved1[3]` | 12 字节保留区，使结构体严格 48 字节（16 字节整数倍） |

#### ③ 算子描述符与 6 类私有参数结构体汇总

| 结构体 | 源码位置 | 字节大小 | Python 格式串 | 核心字段 |
| :--- | :--- | :---: | :---: | :--- |
| `tw_op_desc_t` | `include/tw_format.h:182-194` | **32 B** | `<HBB4HHHII2I` | `op_type`, `act_type`, `num_inputs`, `inputs[4]`, `output`, `param_offset`, `param_size` |
| `tw_conv2d_param_t` | `include/tw_ops.h:48-60` | **16 B** | `<6HbbH` | `stride_h/w`, `pad_h/w`, `dilation_h/w`, `act_min`, `act_max` |
| `tw_fc_param_t` | `include/tw_ops.h:75-82` | **8 B** | `<bbHI` | `act_min`, `act_max` |
| `tw_pool2d_param_t` | `include/tw_ops.h:96-106` | **16 B** | `<6HI` | `kernel_h/w`, `stride_h/w`, `pad_h/w` |
| `tw_add_param_t` | `include/tw_ops.h:132-144` | **28 B** | `<6ibbH` | `input_a/b_mult/shift`, `out_mult/shift`, `act_min`, `act_max` |
| `tw_softmax_param_t` | `include/tw_ops.h:170-177` | **16 B** | `<3iI` | `input_mult`, `input_shift`, `diff_min` |
| `tw_requant_param_t` | `include/tw_ops.h:195-200` | **8 B** | `<ii` | `mult` (Q0.31), `shift`（存储在 `inputs[3]` 常量权重池中） |

### 2.3 运行时双指针解耦视图（只读模型 vs 可写上下文）

在 `include/taiwei.h:94-119` 中，**只读元数据**（`tw_model_t`）与**可写状态**（`tw_ctx_t`）严格解耦：同一份固化在 Flash ROM 中的 `tw_model_t` 可被多个独立的 `tw_ctx_t`（各自持有独立 `arena_buf`）并发复用。

```text
+-----------------------------------+       +--------------------------------------+
| Flash ROM / mmap 只读段 (const)   |       | 外部静态 SRAM (调用者声明, 零 malloc) |
|                                   |       |                                      |
|  tw_model_t (只读视图)            |       |  tw_ctx_t (推理上下文)               |
|   |-- header   ---> +0x00         | <-----+--- model                             |
|   |-- tensors  ---> +tensor_off   |       |   |-- arena_buf   ---> s_arena[N]    |
|   |-- ops      ---> +op_off       |       |   |-- scratch_buf ---> s_scratch[M]  |
|   |-- param_pool -> +param_off    |       |   |                    (允许 NULL)   |
|   |-- weight_pool-> +weight_off   |       |   |-- backend (SCALAR / FAST / SIMD) |
|   `-- ownership (0=ROM/1=Heap/2=mmap)     |   |-- profile ---> &s_profile (可选) |
+-----------------------------------+       |   `-- timer_fn --> board_timer_us    |
                                            +--------------------------------------+
```

张量寻址由 `src/tw_runtime.c:244-289` 的 `tw_get_tensor_data` / `tw_get_tensor_const_data` 统一收口：`mem_type == TW_MEM_ARENA` 路由至 `ctx->arena_buf + data_offset`，`mem_type == TW_MEM_CONST` 路由至 `ctx->model->weight_pool + data_offset`，并杜绝对只读常量张量获取可写指针。

---

## 3. 端到端关键函数调用链

### 3.1 离线编译流水线调用链（Python）

```mermaid
flowchart LR
    A["FP32 计算图<br/>ir.Graph"] --> B["compile_and_export()<br/>codegen.py:416"]
    B --> C["1. fold_batchnorm_and_activation()<br/>passes.py:120<br/>BN 折叠 + ReLU/ReLU6 融合"]
    C --> D["2. verify_fusion_equivalence()<br/>passes.py:214<br/>融合前后 FP32 误差校验"]
    D --> E["3. quantize_graph()<br/>quantizer.py:275<br/>逐通道对称权重 + 非对称激活"]
    E --> F["4. plan_static_arena()<br/>passes.py:296<br/>DAG 生命周期分析 + 16B 装箱"]
    F --> G["5. serialize_twnn() / export_c_header()<br/>codegen.py:134 / 287<br/>打包 + IEEE CRC32 + ROM 数组"]
    G --> H[".twnn 模型 & *_model.h<br/>+ simulate_int8_graph 黄金测试集"]
```

### 3.2 在线零 `malloc` 推理调用链（C99）

```mermaid
sequenceDiagram
    participant App as 应用层 / MCU 主循环
    participant Model as src/tw_model.c
    participant RT as src/tw_runtime.c
    participant Disp as src/ops/tw_dispatch.c
    participant Op as src/ops/tw_op_*.c & tw_gemm.c

    App->>Model: tw_model_load_buffer(&model, g_rom_data, size) [L291]
    Note over Model: tw_model_parse_internal [L176]<br/>1. 魔数/版本校验 [L194-200]<br/>2. tw_crc32 校验 [64, total_size) [L207]<br/>3. 64位防溢出表段越界校验 [L217-248]<br/>4. tw_validate_tensor 逐张量校验 [L45-97]<br/>5. tw_validate_op 逐算子校验 [L100-173]
    Model-->>App: TW_OK (全程零 malloc)

    App->>RT: tw_runtime_init(&ctx, &model, s_arena, cap, s_scratch, scap) [L158]
    Note over RT: 校验 arena_cap >= header->arena_size [L173]<br/>memset 清零 Arena [L192]
    App->>RT: tw_set_input_i8 / tw_quantize_input_f32 [L319 / L359]
    App->>RT: tw_run(&ctx) [L428]

    loop i = 0 .. header->num_ops - 1 [L457]
        RT->>Disp: tw_dispatch_op(ctx, &model->ops[i]) [tw_dispatch.c:12]
        Disp->>Op: tw_op_conv2d / dwconv2d / fc / pool / add / softmax / reshape
        Op->>Op: 按 ctx->backend 路由 SCALAR / FAST / SIMD
        Op-->>RT: TW_OK
        Note over RT: 若挂接 ctx->profile，记录单层微秒耗时与 MACs [L460-471]
    end

    RT-->>App: TW_OK (更新 ctx->last_run_us [L481])
    App->>RT: tw_get_output_i8 / tw_dequantize_output_f32 [L339 / L396]
```

---

## 4. 四大底层硬核原理深度图解

### 原理一：为什么能彻底去掉浮点？—— Q0.31 定点重缩放 `(mult, shift)` 与防溢出对称舍入

#### 1.1 数学推导：如何把卷积里的浮点乘法变成整数乘加 + 移位？

在非对称仿射量化下，任意实数 $r$ 与 INT8 整数 $q \in [-128, 127]$ 的关系为 $r = S \cdot (q - Z)$，其中 $S$ 为缩放因子（`scale`），$Z$ 为零点（`zero_point`）。权重采用**逐输出通道对称量化**（$Z_w = 0$，范围 $[-127, 127]$）。

对于输出通道 $c$ 的单个卷积/全连接输出点，实数域计算为：

$$S_y (q_y - Z_y) = b_c + \sum_{k=0}^{K-1} S_x (q_{x,k} - Z_x) \cdot S_{w,c} q_{w,c,k}$$

两边同除以 $S_y$，并把偏置预先量化为 32 位整数 $q_{b,c} = \text{round}\!\left(\frac{b_c}{S_x \cdot S_{w,c}}\right)$（`tools/twnn_compiler/quantizer.py:399-401`），可得：

$$q_y = Z_y + \text{round}\!\left( M_c \cdot \underbrace{\left[ q_{b,c} + \sum_{k=0}^{K-1} (q_{x,k} - Z_x) \cdot q_{w,c,k} \right]}_{\text{纯 INT32 累加器 } \text{acc}} \right)$$

其中唯一的实数因子为逐通道重缩放乘子：

$$M_c = \frac{S_x \cdot S_{w,c}}{S_y} > 0$$

#### 1.2 离线分解：把实数 $M_c$ 编码为 Q0.31 整数对 `(mult, shift)`

见 `tools/twnn_compiler/quantizer.py:56-69`（规范同步写在 `include/tw_ops.h:185-191`）：

1. 利用 `math.frexp(M_c)` 将 $M_c$ 标准化分解为 $M_c = m \cdot 2^{e}$，其中尾数严格满足 $0.5 \le m < 1.0$；
2. 将尾数放大 $2^{31}$ 倍四舍五入为 32 位整数：$q = \text{round}(m \cdot 2^{31})$；若恰进位到 $2^{31}$，则折半 $q = 2^{30}, e \leftarrow e + 1$；
3. 令 $\text{mult} = q \in [2^{30}, 2^{31}-1]$，$\text{shift} = -e$，则满足：

$$M_c \approx \text{mult} \cdot 2^{-(31 + \text{shift})}$$

**精度有多高？** 因为 $\text{mult} \ge 2^{30}$，有效精度至少保持 **30~31 位二进制有效数字**（远超单精度 `float32` 仅有的 24 位尾数！），即使在完全无 FPU 的 Cortex-M3 上也能用整数乘法获得超高精度。

#### 1.3 在线执行：`tw_requantize_q31` 的 64 位防溢出与零 UB 技巧

精确源码位于 **`include/tw_ops.h:266-314`**（Python 逐 bit 镜像位于 **`tools/twnn_compiler/quantizer.py:81-104`**）：

```text
输入: int32_t x (累加器), int32_t mult ∈ [2^30, 2^31-1], int32_t shift
  │
  ├─► [Step 1] 零值短路 (tw_ops.h:273): mult <= 0 || x == 0 -> 返回 0
  │
  ├─► [Step 2] 64位安全乘积与取绝对值 (tw_ops.h:277-285):
  │     int64_t prod = (int64_t)x * (int64_t)mult;
  │     关键证明: |x| <= 2^31, mult <= 2^31 - 1  ==>  |prod| <= 2^62 - 2^31 < 2^62
  │     防 UB 细节 (tw_ops.h:281):
  │       负数不写 -prod，而是 mag = (uint64_t)(-(prod + 1)) + 1ULL，
  │       即便面对 INT64_MIN 也不会触发有符号取反未定义行为！
  │
  ├─► [Step 3] 计算 total_shift = 31 + shift，4 路无符号移位 (tw_ops.h:287-301):
  │     ├── total_shift >= 63     : 因 mag < 2^62，半舍入后恒为 0
  │     ├── 1 <= total_shift <= 62: half = 1ULL << (total_shift - 1);
  │     │                           res  = (mag + half) >> total_shift;
  │     │                           ↑ 对无符号正幅值加 0.5 再逻辑右移 = 严格【对称远离零四舍五入】
  │     │                           ↑ 彻底规避 C99 对负数有符号右移的实现定义行为（IB）！
  │     ├── total_shift == 0      : res  = mag
  │     └── total_shift < 0       : 放大模式 lsh = -total_shift，先判越界再左移，防溢出直接饱和
  │
  └─► [Step 4] 符号还原 + INT32 饱和截断 (tw_ops.h:303-313)
```

> **延伸：其余三个全整数无浮点算子原语**
> - **残差 ADD 的 7 步定点对齐**（`include/tw_ops.h:109-129`、`src/ops/tw_op_elemwise.c:27-42`）：两条分支 $A, B$ 的 `scale` 不同不能直接相加，先通过 `twice_max_scale = 2 * max(S_a, S_b)` 将两路都缩放到同一公共高精定点域（放大 $2^{20}$ 倍），注意源码第 35-36 行刻意写 `((int32_t)va - zp_a) * (1 << 20)` 而不是 `<< 20`，因为 **C99 中对负数左移是未定义行为（UB）**！
> - **AvgPool / GAP 的对称舍入除法**（`include/tw_ops.h:325-337`）：`tw_div_round_i32` 在 `int64_t` 上区分正负号实现远离零四舍五入，防止 `sum + count/2` 溢出 32 位。
> - **Softmax 的 112 字节分解查表指数**（`include/tw_ops.h:348-378`、`src/ops/tw_op_elemwise.c:119-230`）：将非负 Q8 定点数 $x_{q8} = 256k + 16\cdot hi + lo$ 利用恒等式 $e^{-(k + hi/16 + lo/256)} = e^{-k} \cdot e^{-hi/16} \cdot e^{-lo/256}$ 拆成 3 张总计仅 **112 字节**的 ROM 常量表（`k_exp_int[12]`、`k_exp_hi[16]`、`k_exp_lo[16]`），在 $[0, 12)$ 上相对误差低于 $3\times 10^{-5}$，且类别数 $C \le 256$ 用固定栈缓存、$C > 256$ 自动切换两遍遍历，严格零 `malloc` 无 VLA！

---

### 原理二：离线算子融合 —— BatchNorm 数学折叠与激活截断消除

训练阶段，卷积层后面几乎必跟 `BatchNorm` 和 `ReLU/ReLU6`。如果在端侧逐层独立执行，会带来 **3 倍的 SRAM 特征图读写带宽**和额外的浮点除法/开方开销。太微离线编译器在 **`tools/twnn_compiler/passes.py:68-211`** 执行两阶段迭代融合：

#### 2.1 第一阶段：Conv2D / DWConv2D + BatchNorm 精确数学折叠

设卷积原始输出为 $y_c = W_c * x + b_c$，推理态 BatchNorm 参数为可学习缩放 $\gamma_c$、平移 $\beta_c$、滑动均值 $\mu_c$、滑动方差 $\sigma_c^2$ 与防除零常量 $\epsilon$：

$$y'_c = \gamma_c \cdot \frac{(W_c * x + b_c) - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}} + \beta_c$$

记逐通道等效缩放系数 $s_c = \frac{\gamma_c}{\sqrt{\sigma_c^2 + \epsilon}}$，整理得：

$$y'_c = \underbrace{(W_c \cdot s_c)}_{W'_c} * x + \underbrace{\bigl((b_c - \mu_c) \cdot s_c + \beta_c\bigr)}_{b'_c}$$

**源码实现细节对照（`tools/twnn_compiler/passes.py:68-159`）**：
1. **高精度折叠防舍入累积**（`passes.py:95-112`）：所有参数先升精度到 `np.float64` 完成折叠计算后再落回 `np.float32`，在真实模型上融合前后误差控制在 $10^{-8} \sim 10^{-6}$ 量级；
2. **权重布局轴自适应**（`passes.py:99-106`）：
   - `CONV2D` 权重为 `[OC, KH, KW, IC]`，通道轴 `axis=0`，按 `scale[:, None, None, None]` 广播；
   - `DWCONV2D` 权重为 `[1, KH, KW, C]`，通道轴 `axis=3`，通过 `ir.get_dw_channel_axis` 动态 `reshape` 对齐广播；
3. **拓扑安全守卫**（`passes.py:137-149`）：
   - 若卷积已经融合了非线性激活（`op.act_type != ActType.NONE`），因为 $s_c \cdot \text{ReLU}(y) \ne \text{ReLU}(s_c \cdot y)$（当 $s_c < 0$ 时不成立），严禁向后折叠 BN；
   - 若卷积输出存在多个下游消费者（`len(cons_indices) != 1`，例如残差分支分叉点），也不能直接原地改写卷积权重，必须确认唯一消费者才是 `BATCHNORM`。

#### 2.2 第二阶段：ReLU / ReLU6 零开销截断融合

在 **`passes.py:160-192`**，编译器将紧跟在 `CONV2D / DWCONV2D / FC / ADD` 之后的唯一消费者 `RELU / RELU6` 节点消除，仅将前驱节点的 `act_type` 设为 `RELU` 或 `RELU6`。随后在量化阶段（**`tools/twnn_compiler/quantizer.py:259-272`**）将其编译为两个静态 INT8 整数上下界：

| 融合激活类型 | `act_min` | `act_max` | 运行时开销 |
| :--- | :---: | :---: | :--- |
| `TW_ACT_NONE` | `-128` | `127` | 原本重缩放后就要做 INT8 饱和截断 `tw_clamp_i8`（`include/tw_ops.h:209-217`），**融合 ReLU / ReLU6 等于免费把截断上下界收紧，多出来 0 条额外算子调度与 0 字节额外访存！** |
| `TW_ACT_RELU` | `out_zp`（对应实数 `0.0`） | `127` | 同上 |
| `TW_ACT_RELU6` | `out_zp` | `round(6.0 / out_scale) + out_zp` | 同上 |

最后由 `verify_fusion_equivalence`（`passes.py:214-229`）用真实校准样本比对融合前后 FP32 输出误差，并通过 `_remove_dead_tensors`（`passes.py:55-65`）清理所有不再被引用的 BN 常量和中间张量。

---

### 原理三：静态 Arena 内存复用 —— 带残差跳连的 DAG 生命周期分析与贪心装箱

#### 3.1 为什么简单的“乒乓双缓冲（Ping-Pong）”搞不定 ResNet？

对于纯串行网络（如 VGG），只需两块等大缓冲区交替读写即可；但对于包含 **Skip Connection（残差跳连）** 的有向无环图（DAG，如本项目的 `digits_resnet`），主干输出 `Stem` 在经过 `DWConv2D` 和 `1x1 Conv2D` 两层计算期间**必须一直保活**，直到后面的 `ADD` 算子读取完毕后才能释放。盲目双缓冲会直接覆写残差分支，导致推理崩溃！

#### 3.2 精确张量生命周期分析（Liveness Analysis）

源码位于 **`tools/twnn_compiler/passes.py:244-293`** 的 `_compute_liveness(graph)`，为每个 `TW_MEM_ARENA` 激活张量计算精确的闭区间生命周期 `[first_write_op, last_read_op]`，严格遵守 4 条不变式：

1. **图输入张量**在推理开始前由外部写入：`first_write_op = 0`（`passes.py:264-267`）；
2. **算子 `op_idx` 的输出张量**在时刻 `op_idx` 诞生：`first_write_op = op_idx`，且 `last_read_op >= op_idx`（`passes.py:277-281`）；
3. **算子 `op_idx` 的所有 ARENA 输入张量**在时刻 `op_idx` 仍需被读取：`last_read_op = max(last_read_op, op_idx)`（`passes.py:269-275`）；
   - **精妙之处**：采用**闭区间交集判据** `a_start <= b_end && b_start <= a_end`（`passes.py:239-241`），同一算子 `i` 的输入（`last_read >= i`）与输出（`first_write == i`）必定在时刻 `i` 相交，从而**天然杜绝输入与输出地址重叠（原址写坏输入）**；
4. **图最终输出张量**必须保活到推理结束供调用方读出：`last_read_op = len(ops)`（`passes.py:283-285`）。

#### 3.3 按大小降序的贪心首次适应区间装箱（Greedy-by-Size Interval Bin-Packing）

源码位于 **`tools/twnn_compiler/passes.py:296-384`** 的 `plan_static_arena(graph, alignment=16)`：

1. **大张量优先排序**（`passes.py:318-321`）：按 `(-aligned_size, first_write_op, name)` 降序排列。优先放置大张量能有效把小张量“塞进”大张量释放后的低地址空隙，极大减少内存碎片空洞；
2. **冲突段扫描与最低空隙查找**（`passes.py:325-349`）：
   - 遍历已放置集合 `placed`，收集所有与当前张量生命周期相交的区间 `(off, off + sz)` 存入 `occupied` 并按起始地址升序排列；
   - 初始化 `candidate = 0`，顺次检查若 `candidate + need <= seg_start` 说明找到最低可用空隙立即 `break`，否则将 `candidate` 推至 `_align_up(seg_end, 16)`；
3. **严格并发冲突自校验**（`passes.py:356-378`）：规划完成后，编译器暴力枚举所有张量对 `(i, j)`，校验若时间区间相交则物理字节区间 `[a_lo, a_hi)` 与 `[b_lo, b_hi)` 必须严格无交集，且全部满足 16 字节对齐。

#### 3.4 残差块时间-地址二维复用图解（以 `digits_resnet` 首个残差块为例）

```text
  Arena 字节地址
  0x0000          0x0600 (1536B)      0x0C00 (3072B)      0x1200 (4608B)
  +-------------------+-------------------+-------------------+
  | I: input [0,0]    |                                       |  op0: Stem Conv2D (3x3)
  | (64B)             |                                       |
  +-------------------+---------------------------------------+
  |                   | ++++++ stem_out [0,3] (1536B) +++++++ |  <-- 跨步残差保活！
  +-------------------+---------------------------------------+      op1..op3 期间绝不可覆盖
  | ## dw1_out [1,2] (1536B) ## |                             |  op1: DWConv2D (3x3)
  | (复用 input 的低地址区!)    | ++++++ stem_out 保活 ++++++ |
  +-----------------------------+-----------------------------+
  |                             | ++++++ stem_out 保活 ++++++ |  op2: PWConv2D (1x1)
  |                             |                             |  | ## pw1_out [2,3] (1536B) ## |
  +-----------------------------+-----------------------------+--+-----------------------------+
  | ## add1_out [3,4] (1536B) # | ++++++ stem_out 末次读 ++++ |  | ## pw1_out 末次读 ########## |
  | (dw1_out 已死亡，直接复用!) |                             |  |                             |
  +-----------------------------+-----------------------------+--+-----------------------------+
  最终峰值仅 3 × 1536 = 4,608 B（对比朴素分配 8,720 B，静态 SRAM 直接压降 47.16%！）
```

---

### 原理四：三档后端加速与逐 bit 一致性 —— `im2col` + 4×4 分块 GEMM + 权重行和外提 + AVX2 防饱和技巧

#### 4.1 Conv2D 三路智能调度与 `scratch_buf` 优雅降级

在 **`src/ops/tw_op_conv2d.c:331-442`** 中，标准卷积根据后端与核尺寸执行三路最优调度：

1. **分支 1（SCALAR 后端，`tw_op_conv2d.c:332-339`）**：直接调用 7 层嵌套的 `tw_conv2d_scalar_impl`（`L27-100`），越界 padding 直接 `continue` 跳过（因为 `(in_zp - in_zp) * w == 0`），**零额外临时缓冲**；
2. **分支 2（1×1 点卷积零拷贝快路径，`tw_op_conv2d.c:342-365`）**：当 `KH==1 && KW==1 && stride==1 && pad==0` 时，NHWC 输入 `[N, H, W, IC]` 在物理内存上天然就是一个 `[M=N*H*W, K=IC]` 的二维矩阵！直接零拷贝送入 `tw_gemm_i8_i32_fast/simd`，**既不需要 `im2col` 拷贝，也不消耗 1 字节 `scratch_buf`**；
3. **分支 3（常规卷积 L1 缓存友好的分块 `im2col` + GEMM，`tw_op_conv2d.c:368-442`）**：
   - 将输出空间点数 $M = OH \times OW$ 切成高度不超过 `TW_CONV_IM2COL_MAX_TILE_M = 64`（`L22`）的横向条块，保证展开后的 `im2col` 块 `[cur_m, K]` 常驻 CPU L1 缓存；
   - `tw_im2col_tile_i8`（`L191-245`）将越界 padding 区域用 `memset` 填入 `(int8_t)in_zp`，进入 GEMM 后与 `-in_zp` 精确抵消为 0；
   - **MCU 极限 SRAM 防护**：若调用者传入 `scratch_buf == NULL` 或 `scratch_cap < K`（连 1 行感受野都放不下，见 `L384-395`），引擎绝不崩溃也不 `malloc`，而是**自动无缝回退到 `tw_conv2d_direct_dot_fallback`**（`L107-184`），按核位置逐点复用 `tw_dot_i8_fast/simd` 完成计算，且结果依然逐 bit 一致！

#### 4.2 零点补偿代数展开（权重行和外提）

在 INT8 量化矩阵乘 $C_{m,n} = \text{bias}_n + \sum_{k=0}^{K-1} (A_{m,k} - Z_a) \cdot B_{n,k}$ 中，如果把减法 $(A_{m,k} - Z_a)$ 留在最内层 $K$ 循环里，不仅每做一次乘加就多一次减法，更会让 `int8` 减 `int32` 破坏紧凑的 SIMD 打包指令。

利用乘法分配律将其展开（源码见 **`src/ops/tw_gemm.c:66-73`、`436-446`、`622-632`**）：

$$\text{acc}_{m,n} = \underbrace{\left( \text{bias}_n - Z_a \cdot \sum_{k=0}^{K-1} B_{n,k} \right)}_{\text{eff\_bias64}[n]\text{：与 } m \text{ 无关！}} + \sum_{k=0}^{K-1} A_{m,k} \cdot B_{n,k}$$

- **收益 1**：权重行和 $\sum_k B_{n,k}$ 与输入行 $m$ 无关，被**完全外提到 $M$ 循环之外**，每个输出通道 $n$ 仅计算 1 次（SIMD 模式下更用 `tw_row_sum_i8_avx2/neon` 加速，`tw_gemm.c:126-174`）；
- **收益 2**：最内层热循环彻底退化为纯粹的 $\sum_k A_{m,k} B_{n,k}$；
- **收益 3**：`eff_bias64` 使用 `int64_t` 暂存（`tw_make_eff_bias64`），杜绝极端情况下 `bias[n] - a_zp * b_sum` 中间项发生 32 位有符号溢出 UB。

#### 4.3 FAST 后端：4×4 寄存器分块微内核（Register Blocking）

源码位于 **`src/ops/tw_gemm.c:425-570`**。为什么 `TW_BACKEND_FAST` 即使完全不开任何 SIMD 指令集，也能在纯 C99 上获得明显加速？

```text
           权重矩阵 B (N 维每次取 4 行 b0..b3)
           ┌───┬───┬───┬───┐
           │b0 │b1 │b2 │b3 │  (每轮 k 只从内存读 4 个 B 元素)
           └───┴───┴───┴───┘
             │   │   │   │
输入 A ┌──┐ ┌───┬───┬───┬───┐
(每次  │a0│→│c00│c01│c02│c03│  16 个 int32 累加器全部驻留 CPU 通用寄存器！
取4行  ├──┤ ├───┼───┼───┼───┤
a0..a3)│a1│→│c10│c11│c12│c13│  每次仅读 4 个 A + 4 个 B = 8 次访存，
       ├──┤ ├───┼───┼───┼───┤  完成 4 × 4 = 16 次乘加 (MAC)！
       │a2│→│c20│c21│c22│c23│  内存带宽压力直接降至朴素实现的 1/4，
       ├──┤ ├───┼───┼───┼───┤  且 K 维 2 路展开打断流水线数据冒险。
       │a3│→│c30│c31│c32│c33│
       └──┘ └───┴───┴───┴───┘
```

同时，针对全连接层单样本推理（`M = 1`）或剩余尾行，`tw_gemm.c:537-569` 专门编写了 **1×4 微内核**（K 维 4 路展开，读 1 份输入共享给 4 个输出通道），确保 FC 层同样吃满寄存器复用。

#### 4.4 AVX2 SIMD 微内核：为什么用 `_mm256_madd_epi16` 而不用 `_mm256_maddubs_epi16`？

这是本引擎保证 **SCALAR / FAST / SIMD 三档输出逐 bit 100% 一致**最核心的底层设计决策，源码位于 **`src/ops/tw_gemm.c:259-276` 与 `634-724`**：

1. **踩坑剖析（`_mm256_maddubs_epi16` 的隐蔽饱和误差）**：
   - 许多开源引擎为了图快，先给 `int8` 激活加 128 变成 `uint8`，再调用 `vpmaddubsw`（`_mm256_maddubs_epi16`）把相邻两对 `u8 * s8` 乘积相加存入 **16 位有符号整数**；
   - **致命隐患**：当输入接近 `255` 且权重为 `-128`（或两个极大同号乘积相加）时，两项之和可达 $2 \times (-128 \times 255)$ 或 $2 \times 16384 = 32768$，**超过 `int16_t` 上限 `32767`**！`vpmaddubsw` 会静默执行 **16 位饱和截断**，导致 SIMD 结果与标量结果出现不可预测的 1~N bit 偏差（即业内著名的 x86 INT8 饱和误差问题）！
2. **太微算核的精确无饱和方案（`tw_gemm.c:260-263`, `653-673`）**：
   - 使用 `_mm256_cvtepi8_epi16` 将 16 个 `int8_t` 精确符号扩展为 16 个 `int16_t`；
   - 再调用 `_mm256_madd_epi16`（`vpmaddwd`）把相邻两对 `int16 × int16` 乘积相加并直接输出为 **8 个 `int32_t`**；
   - **数学证明绝对零饱和**：单项乘积值域 $[-128 \times 127, (-128)\times(-128)] = [-16256, +16384]$，相邻两项之和严格落在 $[-32512, +32768]$，远小于 `int32_t` 范围 $[-2^{31}, 2^{31}-1]$，**100% 消除一切中间截断，确保与标量数学逐 bit 恒等！**
3. **2×4 YMM 零寄存器溢出设计（`tw_gemm.c:634-673`）**：
   - x86-64 AVX2 共有 16 个 256 位 YMM 寄存器。本引擎在主循环中安排 **8 个累加器（`c00..c03`, `c10..c13`）+ 2 个激活向量（`va0, va1`）+ 1 个复用权重向量（`vb`）= 11 个 YMM 寄存器**，留出 5 个余量给临时表达式与指令调度，彻底避免寄存器溢出（Register Spilling）到栈上；
   - 循环结束后用 `tw_avx2_hsum4_epi32`（`tw_gemm.c:92-105`，3 次 `hadd` + 1 次 128 位加法）把 4 个 YMM 累加器一次性归约输出；
4. **3 级 K 维尾块全覆盖（`tw_gemm.c:653-713`）**：
   - 主循环 `k += 16`（AVX2 256 位）；
   - **8 元素 SSE 尾块** `k + 8 <= K`（`tw_gemm.c:678-700`）：专门照顾首层 `3×3×1`（`K=9`）等小卷积核，避免因不足 16 元素而全部退化回标量；
   - 标量收尾处理剩余 `0..7` 元素；
5. **ARM NEON 对称支持与自动优雅回退（`tw_gemm.c:798-901`）**：
   - 在 ARM Cortex-A（嵌入式 Linux 开发板）上编译开启 NEON 时，自动启用 `vmull_s8`（8×8→16 位宽乘）+ `vpadalq_s16`（16→32 位成对累加），同样零饱和溢出；
   - 在未开启任何 SIMD 扩展的平台（如 STM32 MCU 或通用构建）上，`tw_gemm_i8_i32_simd` 自动优雅转发至 `tw_gemm_i8_i32_fast`。

---

## 5. 裸机 MCU（STM32F103）移植要点速查

阅读 `ports/stm32f103/main_mcu_demo.c` 时，重点关注以下 4 个嵌入式工程细节：

1. **零标准 I/O 与零堆宏隔离**：编译全部核心库与算子库时传入 `-DTW_NO_STDIO`，`src/tw_model.c:25` 会自动裁剪掉 `<stdio.h>` / `<stdlib.h>` 与 `tw_model_load_file`，整个推理库**彻底脱离 libc 堆分配器与文件 I/O**；
2. **Flash ROM 原地执行（XIP）**：包含编译器自动生成的 `models/sensor_anom_model.h`，权重数组以 `static const uint8_t` 落入 `.rodata` 段（驻留 STM32 64KB Flash，仅占 `4,736 B`），直接传给 `tw_model_load_buffer` 原地零拷贝解析；
3. **极简静态 SRAM 与 16B 对齐**：`static TW_ALIGN16 uint8_t s_arena[SENSOR_ANOM_ARENA_SIZE]`（`main_mcu_demo.c:59`）严格锁定为 `1,280 B`，传入 `scratch_buf = NULL, scratch_cap = 0` 实现零额外临时区占用，整个引擎仅消耗 STM32F103C8T6（20KB SRAM）的约 6.25% 内存；
4. **3 个极简板级移植层（BSP）接口**（`main_mcu_demo.c:70-136`）：
   - `board_dwt_init()` + `board_timer_us()`：操作 Cortex-M3 内核调试寄存器 `COREDEBUG_DEMCR` 与 `DWT->CYCCNT` 实现 72MHz 周期级精准计时，并通过无符号差值 `now - s_dwt_last_cyc` 自动处理 32 位 59.6 秒回绕，经 `tw_set_timer_fn` 注入引擎；
   - `board_uart_puts()`：直接轮询 `USART1->SR` 的 `TXE` 位发送纯整数日志（配合手写 `uart_print_u32` 省去约 8KB 的 `printf` 浮点格式化库）；
   - `board_adc_sample_i8()`：直接将 ADC1 DMA 12-bit 采样通过纯整数定标写入 `tw_get_input_ptr` 指向的 Arena 输入槽，全程零拷贝、零浮点指令！
