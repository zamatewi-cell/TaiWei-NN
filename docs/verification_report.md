# 【太微算核 / TaiWei-NN】跨平台全量测试与验证报告

> **验证结论：全部通过（PASS）**  
> **验证范围**：热路径静态审计 / 双编译器零警告编译 / ELF & COFF 符号审计 / ASan + UBSan 消毒器检测 / 872 样本黄金对拍 / 千轮基准压测与逐层 Profiler  
> **测试日期**：2026-12-07

---

## 一、核心验证结论总览

本报告汇总了【太微算核 / TaiWei-NN】在 **Windows MSVC 2022** 与 **WSL2 Ubuntu Linux GCC 13.3.0** 双平台下的全量编译、静态代码与符号审计、**POSIX `mmap` 零拷贝验证**、**ASan + UBSan 内存与未定义行为检测**、**全量 872 样本黄金对拍**、**千轮三档后端基准压测与逐层性能剖析（Profiler）**，以及**AIoT 实时传感流与 STM32F103 裸机移植闭环测试**的原始实测输出。全部测试项均 100% 通过。

| 测试维度 | 关键实测指标 | 结论 |
| :--- | :--- | :---: |
| **热路径零动态内存 / 零 VLA** | `tw_runtime_init`、`tw_run`、全部 7 个算子/GEMM 源及 `tw_crc32.c` 均 **0 处** `malloc`/`calloc`/`realloc`/`free`/VLA；Windows `dumpbin /SYMBOLS` 与 Linux `nm -u` 双平台证实裸机零堆、零 `stdio`、算子层零浮点依赖 | **PASS** |
| **跨语言二进制与数学契约** | C 头文件与 Python 编译器 9 个结构体字节对齐 100% 吻合；`tw_requantize_q31`、`tw_div_round_i32`、44 项 `tw_exp_neg_q8_to_q16`、ADD/Softmax 定点公式逐 bit 吻合 | **PASS** |
| **双编译器严格零警告编译** | MSVC 2022 (`/std:c11 /O2 /W4 /WX /utf-8`) 与 WSL2 GCC 13.3.0 (`-std=c99 -O2 -Wall -Wextra -Werror` + 根目录 `Makefile`) 均在 AVX2 / No-SIMD / 裸机 `TW_NO_STDIO` 下 **0 警告 0 错误**；Python 工具链与 3 模型复检 100% 通过 | **PASS** |
| **ASan + UBSan 内存与 UB 终审** | GCC 13.3.0 `-fsanitize=address,undefined` 全量跑通 `test_ops`（670 断言）、`test_models`（872 样本）、`demo_sensor_stream`、`main_mcu_demo`、`demo_bench 100`：**0 越界、0 泄漏、0 有符号溢出/移位 UB** | **PASS** |
| **POSIX `mmap` 与计时路径** | Linux `nm -u` 实证 `tw_model.o` 链接 `open`/`fstat`/`mmap`/`munmap`/`close`（零拷贝映射）、`tw_runtime.o` 链接 `clock_gettime` | **PASS** |
| **核心算子单元测试（双平台四版本）** | MSVC（AVX2 / No-SIMD）与 GCC（AVX2 / No-SIMD）四个构建版本均 **12/12 用例、670/670 断言通过** | **PASS** |
| **872 样本端到端黄金对拍** | 3 模型（`digits_resnet` 360 + `sensor_anom` 480 + `unit_all_ops` 32）在双编译器 SCALAR / FAST / SIMD / Flash ROM 零拷贝及 No-SIMD 回退模式下，与 Python 纯整数黄金仿真器**最大绝对误差恒为 0** | **PASS** |
| **真实模型精度与内存压降** | `digits_resnet` Top-1 **99.44%**（358/360），Arena **4,608 B**（较朴素 8,720 B 压降 **47.16%**）；`sensor_anom` Top-1 **99.17%**（476/480），Arena **1,280 B**（较朴素 3,296 B 压降 **61.17%**） | **PASS** |
| **千轮三档压测（Windows MSVC）** | `digits_resnet`：SCALAR **276.91 us** → FAST **163.48 us (1.69x)** → AVX2 SIMD **78.71 us (3.52x, 12,705.5 FPS)**；`sensor_anom`：SCALAR **56.54 us** → FAST **29.08 us (1.94x)** → AVX2 SIMD **13.28 us (4.26x, 75,306.9 FPS)** | **PASS** |
| **千轮三档压测（WSL2 Linux GCC）** | `digits_resnet`：SCALAR **491.29 us** → FAST **234.81 us (2.09x)** → AVX2 SIMD **102.35 us (4.80x, 9,770.4 FPS)**；`sensor_anom`：SCALAR **101.58 us** → FAST **45.08 us (2.25x)** → AVX2 SIMD **22.53 us (4.51x, 44,385.3 FPS)** | **PASS** |
| **实时传感流与 MCU 移植闭环** | `demo_sensor_stream` 20/20 帧 **100.0%** 准确诊断（Windows 均值 **18.67 us / 53,553.3 FPS**；Linux GCC 均值 **14.65 us / 68,273.4 FPS**）；`main_mcu_demo` 4/4 工况 **99%** 置信度命中（Flash 4,736 B / SRAM Arena 1,280 B） | **PASS** |

---

## 二、测试环境与工具链说明

| 项目 | 实测配置详情 |
| :--- | :--- |
| Windows 宿主机 | Windows 11 (`Windows-11-10.0.26300-SP0`, AMD64) |
| WSL2 Linux 环境 | `Ubuntu 24.04 LTS`（`Linux 6.6.87.2-microsoft-standard-WSL2 x86_64 GNU/Linux`） |
| 处理器 | `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel`（16 逻辑核心，支持 AVX2 指令集） |
| Windows C 编译器 | Microsoft Visual Studio 2022 BuildTools `cl.exe` **19.44.35223 x64**（经 `vcvars64.bat` 初始化；中文 Windows CP936 下编译 UTF-8 中文注释源码统一加 `/utf-8`） |
| Linux C 编译器与构建 | **GCC 13.3.0** (`gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0`) + **GNU Make 4.3**（含 `libasan` / `libubsan`） |
| Python 运行时 | **Python 3.13.2**（64-bit, Windows `[MSC v.1942 64 bit (AMD64)]`） |

---

## 三、代码与工程红线静态审计

### 3.1 推理热路径零动态分配、零 VLA 与零浮点审计

对 `src/*.c`、`src/ops/*.c`、`include/*.h` 进行全量关键字扫描（`malloc`/`calloc`/`realloc`/`free`/`alloca`/`stdio.h`/`printf`/`fopen`/`float`/`double`/`math.h`/`__attribute__`/`__builtin_`/`typeof`），并结合裸机目标文件符号表验证：

1. **零动态内存分配（热路径 100% 静态化）**：
   - `src/tw_runtime.c`（含 `tw_runtime_init`、`tw_run`）、`src/tw_crc32.c` 以及 `src/ops/` 全部 7 个算子与内核文件（`tw_gemm.c`、`tw_op_conv2d.c`、`tw_op_dwconv2d.c`、`tw_op_fc.c`、`tw_op_pool.c`、`tw_op_elemwise.c`、`tw_dispatch.c`）中 **0 处** `malloc`/`calloc`/`realloc`/`free`/`alloca` 调用。
   - `tw_op_conv2d.c` 的分块 `im2col` 严格复用外部静态 `ctx->scratch_buf`，当 `scratch_buf == NULL` 或容量不足单行时自动无损回退至 `tw_conv2d_direct_dot_fallback` 直接点积路径。
   - `tw_op_elemwise.c` 的 `tw_op_softmax` 在类数 `C <= 256` 时使用定长栈缓存 `uint32_t exp_cache[256]`，在 `C > 256` 时自动切换无缓存两遍遍历，彻底避免堆分配与 VLA。
   - `src/tw_model.c` 中 `tw_model_load_buffer` 全程零 `malloc` 原地只读解析；仅宿主机文件加载接口 `tw_model_load_file`（Windows 分支）及对应 `tw_model_unload` 使用 `malloc`/`free`（POSIX 分支使用只读 `mmap`/`munmap`），且完整包裹于 `#ifndef TW_NO_STDIO` 宏守卫内。
2. **零 VLA 与跨编译器可移植性**：
   - MSVC `/std:c11` 编译器原生不支持 C99 变长数组（VLA），全部 10 个核心/算子文件及 5 个测试演示程序均在 `/std:c11 /W4 /WX` 下一次性零错误通过，直接证实项目**零 VLA**、**零无保护 GCC 扩展**。
3. **推理热路径零浮点（符号级实证）**：
   - 源码扫描确认 `src/ops/*.c` 全部 7 个文件与 `src/tw_crc32.c` 中 **0 处** `float`/`double` 与 `<math.h>` 引用。
   - 对模式 C（`/DTW_NO_STDIO` 与 `/DTW_NO_STDIO /DTW_MCU_TARGET`）编译出的 11 个目标文件执行 `dumpbin /SYMBOLS` 检查全部 `UNDEF` 外部符号：
     - **0 处** `malloc`/`calloc`/`realloc`/`free` 外部引用；
     - **0 处** `fopen`/`fread`/`fclose`/`printf`/`fputs` 外部引用；
     - 仅 `tw_model.obj`（展示统计接口 `tw_model_get_mem_stats` 的 `float reduction_ratio`）与 `tw_runtime.obj`（边界辅助接口 `tw_quantize_input_f32` / `tw_dequantize_output_f32`）包含 `_fltused`；**全部 7 个算子/GEMM 目标文件、`tw_crc32.obj` 及裸机入口 `main_mcu_demo.obj` 均完全不含 `_fltused`**，标准库仅依赖 freestanding 内存原语 `memcpy`、`memset`、`memmove`。

### 3.2 C 头文件与 Python 编译器契约一致性审计

逐项比对 [tw_format.h](../include/tw_format.h)、[tw_ops.h](../include/tw_ops.h) 与 [codegen.py](../tools/twnn_compiler/codegen.py)、[quantizer.py](../tools/twnn_compiler/quantizer.py)：

| 结构体名称 | C 端定义与编译期断言 | Python `struct` 格式串与断言 | 字节数 | 一致性 |
| :--- | :--- | :--- | :---: | :---: |
| `tw_model_header_t` | `tw_format.h:115-134` | `codegen.py:42,55` (`<IHHIIIIIIIIIIHH3I`) | 64 B | **完全一致** |
| `tw_tensor_desc_t` | `tw_format.h:154-167` | `codegen.py:43,56` (`<BBBB4iIIfi3I`) | 48 B | **完全一致** |
| `tw_op_desc_t` | `tw_format.h:182-194` | `codegen.py:44,57` (`<HBB4HHHII2I`) | 32 B | **完全一致** |
| `tw_conv2d_param_t` | `tw_ops.h:48-60` | `codegen.py:45,58` (`<6HbbH`) | 16 B | **完全一致** |
| `tw_fc_param_t` | `tw_ops.h:75-82` | `codegen.py:46,59` (`<bbHI`) | 8 B | **完全一致** |
| `tw_pool2d_param_t` | `tw_ops.h:96-106` | `codegen.py:47,60` (`<6HI`) | 16 B | **完全一致** |
| `tw_add_param_t` | `tw_ops.h:132-144` | `codegen.py:48,61` (`<6ibbH`) | 28 B | **完全一致** |
| `tw_softmax_param_t` | `tw_ops.h:170-177` | `codegen.py:49,62` (`<3iI`) | 16 B | **完全一致** |
| `tw_requant_param_t` | `tw_ops.h:195-200` | `quantizer.py:380,405-406` (`int32[OC,2]` 小端 `<ii`) | 8 B | **完全一致** |

- **重缩放与全整数数学契约核查**：
  - `tw_requantize_q31`（[tw_ops.h](../include/tw_ops.h#L266-L314) vs [quantizer.py](../tools/twnn_compiler/quantizer.py#L81-L174)）：64 位无符号绝对值对称远离零四舍五入、无负数右移 UB、饱和边界 `[INT32_MIN, INT32_MAX]` 以及 `total_shift >= 63` / `== 0` / `< 0` 全部四分支逐行一致。
  - `tw_div_round_i32`（[tw_ops.h](../include/tw_ops.h#L325-L337) vs [quantizer.py](../tools/twnn_compiler/quantizer.py#L177-L193)）：64 位防溢出对称远离零舍入除法完全一致。
  - `tw_exp_neg_q8_to_q16`（[tw_ops.h](../include/tw_ops.h#L348-L378) vs [quantizer.py](../tools/twnn_compiler/quantizer.py#L37-L53)）：`k_exp_int[12]`、`k_exp_hi[16]`、`k_exp_lo[16]` 共 44 项常量表逐项核对完全一致。
  - `ADD` 算子：`TW_ADD_LEFT_SHIFT = 20`，用乘法替代负数左移，7 步定点公式逐行一致；`SOFTMAX` 算子输出 `scale = 1/256, zp = -128` 归一化公式 `(exp_val * 256 + (sum_exp >> 1)) / sum_exp - 128` 逐行一致。
  - 权重布局与输入槽位：`CONV2D` 为 `[OC, KH, KW, IC]`、`DWCONV2D` 固定为 `[1, KH, KW, C]`、`FC` 为 `[OC, IC, 1, 1]`，三者 `num_inputs = 4`（激活/权重/偏置/重缩放参数）完全一致。

### 3.3 构建系统完整性审计（Makefile & CMakeLists.txt）

- [Makefile](../Makefile)（108 行）：语法规范，涵盖 `CORE_SRCS`（3 文件）、`OPS_SRCS`（7 文件）、`HEADERS`（3 文件）及 4 个测试/演示目标（`test_ops`、`test_models`、`demo_bench`、`demo_sensor_stream`），全部路径与磁盘源码 100% 对应；默认启用 `-std=c99 -O2 -Wall -Wextra -Werror -mavx2`，并支持 `SIMD=0` 纯 C 回退构建、`core`/`lib`/`test`/`bench`/`clean` 目标及 Windows/Linux 双平台适配。
- [CMakeLists.txt](../CMakeLists.txt)（76 行）：要求 `cmake_minimum_required(VERSION 3.12)` 与标准 C99（关闭非标准扩展），正确列出全部 10 个静态库源文件与 4 个可执行目标，并对 MSVC（`/W4 /WX /utf-8 /D_CRT_SECURE_NO_WARNINGS /arch:AVX2`）与 GCC/Clang（`-O2 -Wall -Wextra -Werror -mavx2` / ARM `-mfpu=neon`）做了完整分流。

---

## 四、四模式严格零警告编译与 Python 复检实测

### 4.1 模式 A：主构建 AVX2（MSVC 2022 `/std:c11 /O2 /W4 /WX /arch:AVX2 /utf-8`）

- **编译命令摘要**：
  ```cmd
  cl /nologo /std:c11 /O2 /W4 /WX /utf-8 /D_CRT_SECURE_NO_WARNINGS /arch:AVX2 /Iinclude /Imodels /c src\tw_crc32.c src\tw_model.c src\tw_runtime.c src\ops\tw_gemm.c src\ops\tw_op_conv2d.c src\ops\tw_op_dwconv2d.c src\ops\tw_op_fc.c src\ops\tw_op_pool.c src\ops\tw_op_elemwise.c src\ops\tw_dispatch.c
  lib /nologo /OUT:build\msvc_avx2\taiwei.lib build\msvc_avx2\obj\*.obj
  cl ... tests\test_ops.c          -> build\msvc_avx2\test_ops.exe          (264,192 B)
  cl ... tests\test_models.c       -> build\msvc_avx2\test_models.exe       (242,688 B)
  cl ... examples\demo_bench.c     -> build\msvc_avx2\demo_bench.exe        (223,744 B)
  cl ... examples\demo_sensor_stream.c -> build\msvc_avx2\demo_sensor_stream.exe (206,848 B)
  cl ... ports\stm32f103\main_mcu_demo.c -> build\msvc_avx2\main_mcu_demo.exe (173,056 B)
  ```
- **实测结果**：全部 10 个核心/算子源、静态库 `taiwei.lib`（133,690 B）及 5 个可执行文件均 **0 警告 0 错误**通过（退出码 `0`）。

### 4.2 模式 B：无 AVX2 纯 C 回退构建（MSVC 2022 `/std:c11 /O2 /W4 /WX /utf-8`）

- **编译参数**：移除 `/arch:AVX2`，验证 `__AVX2__` 未定义时 `tw_backend_has_simd() == 0` 且 SIMD 后端安全回退至 FAST 实现。
- **实测产物**：`build\msvc_nosimd\taiwei_nosimd.lib`（113,276 B）、`test_ops_nosimd.exe`（249,856 B）、`test_models_nosimd.exe`（227,840 B）。
- **实测结果**：**0 警告 0 错误**通过（退出码 `0`）。

### 4.3 模式 C：MCU 裸机无 stdio 构建（`/DTW_NO_STDIO` 与 `/DTW_NO_STDIO /DTW_MCU_TARGET`）

- **编译验证**：
  1. 以 `/std:c11 /O2 /W4 /WX /utf-8 /DTW_NO_STDIO` 独立编译全部 10 个核心/算子 `.c` 文件为目标文件，**0 警告 0 错误**。
  2. 以 `/std:c11 /O2 /W4 /WX /utf-8 /DTW_NO_STDIO /DTW_MCU_TARGET` 编译 `ports/stm32f103/main_mcu_demo.c`（真实 STM32 Cortex-M3 寄存器分支，完全不引入 `<stdio.h>`），**0 警告 0 错误**。
  3. 以 `/std:c11 /O2 /W4 /WX /utf-8 /DTW_NO_STDIO` 编译 `ports/stm32f103/main_mcu_demo.c`（宿主机模拟分支），同样 **0 警告 0 错误**。
- **二进制符号核查**：`dumpbin /SYMBOLS` 对上述全部裸机 `.obj` 进行扫描，**确认 0 处堆分配与 0 处 `stdio` 符号依赖**。

### 4.4 模式 D：Python 工具链与已导出模型复检（Python 3.13.2）

独立运行 Python 校验脚本，核查 `twnn_compiler` 全包导入、`train_digits_resnet` / `train_sensor_anom` 导入、`quantizer.self_test_requantize_alignment()` 以及全部 3 组模型文件（`.twnn`、`*_model.h`、`*_test.bin`）：

```text
=== [1] Python 模块导入与定点数学自检 ===
Python: 3.13.2 (tags/v3.13.2:4f8bb39, Feb  4 2025, 15:23:48) [MSC v.1942 64 bit (AMD64)]
[PASS] twnn_compiler (ir/passes/quantizer/codegen) 与训练脚本均可正常导入，self_test_requantize_alignment 通过！
[PASS] 全部 9 个结构体格式串字节尺寸严格匹配 C 头文件契约。

=== [模型独立校验] digits_resnet ===
  文件体积      : 13,968 B | 权重池: 11,712 B | CRC32: 0x398E838E (校验一致)
  Header 偏移   : tensor=64, op=1696, param=2080, weight=2256 (全 16B 对齐)
  计算图规模    : tensors=34, ops=12, in_idx=0(64B), out_idx=26(10B)
  静态 Arena    : 4,608 B vs 朴素 8,720 B (节省 4,112 B / 47.16%)
  算子序列      : CONV2D -> DWCONV2D -> CONV2D -> ADD -> MAXPOOL2D -> CONV2D -> DWCONV2D -> CONV2D -> ADD -> GLOBAL_AVGPOOL -> RESHAPE -> FC
  Flash 头文件  : digits_resnet_model.h (13,968 B 与 .twnn 逐字节 100% 一致)
  黄金测试集    : digits_test.bin (样本数=360, 输入=64B, 输出=10B, 类别=10, 文件=28,112B)

=== [模型独立校验] sensor_anom ===
  文件体积      : 4,736 B | 权重池: 2,832 B | CRC32: 0xCB9ECEE7 (校验一致)
  Header 偏移   : tensor=64, op=1456, param=1776, weight=1904 (全 16B 对齐)
  计算图规模    : tensors=29, ops=10, in_idx=0(256B), out_idx=22(4B)
  静态 Arena    : 1,280 B vs 朴素 3,296 B (节省 2,016 B / 61.17%)
  算子序列      : CONV2D -> DWCONV2D -> CONV2D -> AVGPOOL2D -> DWCONV2D -> CONV2D -> GLOBAL_AVGPOOL -> RESHAPE -> FC -> SOFTMAX
  Flash 头文件  : sensor_anom_model.h (4,736 B 与 .twnn 逐字节 100% 一致)
  黄金测试集    : sensor_test.bin (样本数=480, 输入=256B, 输出=4B, 类别=4, 文件=126,752B)

=== [模型独立校验] unit_all_ops ===
  文件体积      : 3,328 B | 权重池: 1,456 B | CRC32: 0xA6BBC994 (校验一致)
  Header 偏移   : tensor=64, op=1360, param=1712, weight=1872 (全 16B 对齐)
  计算图规模    : tensors=27, ops=11, in_idx=0(192B), out_idx=21(5B)
  静态 Arena    : 1,536 B vs 朴素 2,592 B (节省 1,056 B / 40.74%)
  算子序列      : CONV2D -> DWCONV2D -> CONV2D -> ADD -> MAXPOOL2D -> CONV2D -> AVGPOOL2D -> GLOBAL_AVGPOOL -> RESHAPE -> FC -> SOFTMAX
  Flash 头文件  : unit_all_ops_model.h (3,328 B 与 .twnn 逐字节 100% 一致)
  黄金测试集    : unit_all_ops_test.bin (样本数=32, 输入=192B, 输出=5B, 类别=5, 文件=6,464B)

[PASS] MODE D Python 工具链与全部 3 个模型独立复检 100% 通过！
```

---

## 五、全量运行实测结果与原始数据

### 5.1 核心算子单元测试：`test_ops.exe`（AVX2 版 + No-SIMD 纯 C 回退版）

两版本分别覆盖 12 组测试用例（精确整数数学与 CRC32、Dot/GEMM 极值三档一致、防御性错误拦截、全部 9 个算子边界与零 Scratch 回退、迷你残差网与 Profiler、编译器 `unit_all_ops` 32 样本黄金对拍）：

| 构建版本 | 硬件 SIMD 检测状态 | 用例通过率 | 断言通过率 | 退出码 |
| :--- | :--- | :---: | :---: | :---: |
| `build\msvc_avx2\test_ops.exe` | `已启用 (AVX2 / ARM NEON)` | **12/12** | **670/670** | `0` |
| `build\msvc_nosimd\test_ops_nosimd.exe` | `未启用 (回退 FAST)` | **12/12** | **670/670** | `0` |

### 5.2 872 样本端到端黄金对拍：`test_models.exe`（AVX2 版 + No-SIMD 版）

两个版本均以退出码 `0` 全绿通过，磁盘 `.twnn` 加载与 Flash ROM 常量数组零拷贝加载（`tw_model_load_buffer`）双源 CRC32 校验完全一致，**872/872 条测试样本在 SCALAR / FAST / SIMD / ROM 零拷贝四路径下与 Python 纯整数黄金仿真器最大绝对误差均为 0**。

| 模型名称 | 算子层数 | `.twnn` 体积 / 权重池 | IEEE CRC32 | 静态 Arena / 朴素峰值（压缩率） | 样本数 | 最大绝对误差 (SCALAR/FAST/SIMD/ROM) | Top-1 准确率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `digits_resnet`（2D 残差 CNN） | 12 | 13,968 B (13.64 KB) / 11,712 B | `0x398E838E` | 4,608 B / 8,720 B（节省 4,112 B, **-47.16%**） | 360 | **0 / 0 / 0 / 0** | **99.44%** (358/360) |
| `sensor_anom`（1D 深度可分离 CNN） | 10 | 4,736 B (4.62 KB) / 2,832 B | `0xCB9ECEE7` | 1,280 B / 3,296 B（节省 2,016 B, **-61.17%**） | 480 | **0 / 0 / 0 / 0** | **99.17%** (476/480) |
| `unit_all_ops`（全 9 算子回归图） | 11 | 3,328 B (3.25 KB) / 1,456 B | `0xA6BBC994` | 1,536 B / 2,592 B（节省 1,056 B, **-40.74%**） | 32 | **0 / 0 / 0 / 0** | Argmax **100.00%** |

#### 实测混淆矩阵原始输出

- **模型 1：`digits_resnet`（10 类手写数字，360 测试样本，Top-1 = 99.44%）**
```text
  真实 \ 预测 |    0    1    2    3    4    5    6    7    8    9 | 召回率
  ---------------+---------------------------------------------------+--------
  类别 0         |   35    0    0    0    1    0    0    0    0    0 |  97.2%
  类别 1         |    0   36    0    0    0    0    0    0    0    0 | 100.0%
  类别 2         |    0    0   35    0    0    0    0    0    0    0 | 100.0%
  类别 3         |    0    0    0   37    0    0    0    0    0    0 | 100.0%
  类别 4         |    0    0    0    0   36    0    0    0    0    0 | 100.0%
  类别 5         |    0    0    0    0    0   37    0    0    0    0 | 100.0%
  类别 6         |    0    0    0    0    0    0   36    0    0    0 | 100.0%
  类别 7         |    0    0    0    0    0    0    0   36    0    0 | 100.0%
  类别 8         |    0    0    0    0    0    0    0    1   34    0 |  97.1%
  类别 9         |    0    0    0    0    0    0    0    0    0   36 | 100.0%
```

- **模型 2：`sensor_anom`（4 类传感器异常工况，480 测试样本，Top-1 = 99.17%）**
```text
  真实 \ 预测 | 0:正常稳态 1:缓变漂移 2:高频振荡 3:脉冲突刺 | 召回率
  ---------------+---------------------------------------------+--------
  0:正常稳态 |        120          0          0          0 | 100.0%
  1:缓变漂移 |          1        119          0          0 |  99.2%
  2:高频振荡 |          0          0        120          0 | 100.0%
  3:脉冲突刺 |          2          0          1        117 |  97.5%
```

### 5.3 千轮三档后端基准压测与逐层 Profiler：`demo_bench.exe 1000`

为排除并发进程 CPU 抢占带来的计时抖动，测试以**独占 CPU 方式**运行 `.\build\msvc_avx2\demo_bench.exe 1000`（每档预热 30 轮 + 正式压测 1,000 轮；逐层 Profiler 统计 500 轮均值），退出码 `0`。

#### 场景一：手写数字 2D 残差 CNN（`digits_resnet`，198,880 MACs / 0.199 MMAC，12 层）

| 后端档位 | 平均耗时 (us) | 吞吐量 (FPS) | 相对加速比 | 等效算力 (MMAC/s) | 逐 bit 一致性 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SCALAR** | 276.91 | 3,611.3 | 1.00x | 718.21 | 一致 (PASS) |
| **FAST** | 163.48 | 6,116.8 | **1.69x** | 1,216.52 | 一致 (PASS) |
| **SIMD (AVX2)** | **78.71** | **12,705.5** | **3.52x** | **2,526.87** | 一致 (PASS) |

```text
【内置逐层 Profiler 热点剖析表（统计 500 轮均值：SIMD vs SCALAR）】
  层号 | 算子类型       | 输出形状        | 单帧MACs  | SCALAR(us) |   SIMD(us) | SIMD占比 | 热点分布
  -----+----------------+-----------------+-----------+------------+------------+----------+----------------------
  #00  | CONV2D         | [1,8,8,24]      |     13824 |      49.90 |      12.31 |    15.4% | [###.................]
  #01  | DWCONV2D       | [1,8,8,24]      |     13824 |      42.92 |      10.97 |    13.8% | [###.................]
  #02  | CONV2D         | [1,8,8,24]      |     36864 |      47.58 |      10.41 |    13.1% | [###.................]
  #03  | ADD            | [1,8,8,24]      |      1536 |      28.98 |      22.76 |    28.6% | [######..............]
  #04  | MAXPOOL2D      | [1,4,4,24]      |       384 |       2.11 |       0.97 |     1.2% | [....................]
  #05  | CONV2D         | [1,4,4,32]      |    110592 |      71.24 |       7.20 |     9.0% | [##..................]
  #06  | DWCONV2D       | [1,4,4,32]      |      4608 |      13.64 |       4.01 |     5.0% | [#...................]
  #07  | CONV2D         | [1,4,4,32]      |     16384 |      18.20 |       3.16 |     4.0% | [#...................]
  #08  | ADD            | [1,4,4,32]      |       512 |       9.04 |       7.15 |     9.0% | [##..................]
  #09  | GLOBAL_AVGPOOL | [1,1,1,32]      |        32 |       0.41 |       0.26 |     0.3% | [....................]
  #10  | RESHAPE        | [1,32]          |         0 |       0.10 |       0.06 |     0.1% | [....................]
  #11  | FC             | [1,10]          |       320 |       0.67 |       0.43 |     0.5% | [....................]
  -----+----------------+-----------------+-----------+------------+------------+----------+----------------------
  合计 | 全图汇总       | -               |    198880 |     284.80 |      79.69 |   100.0% |
```

> **Profiler 深度性能洞察**：全图计算量最大的 `#05 CONV2D`（110,592 MACs，占全图 55.6% MACs）在 AVX2 向量 GEMM 加速下从 `71.24 us` 降至 `7.20 us`，**单层加速比高达 9.89x**；卷积与深度卷积整体压降后，残差逐元素加法 `#03 ADD` 与 `#08 ADD`（每元素执行 3 次 64 位 `tw_requantize_q31`，合计 `29.91 us`）占 SIMD 端到端耗时的 **37.6%**，成为遵循阿姆达尔定律（Amdahl's Law）后的新一阶瓶颈。

#### 场景二：多通道时序故障诊断 1D 深度可分离 CNN（`sensor_anom`，35,964 MACs / 0.036 MMAC，10 层）

| 后端档位 | 平均耗时 (us) | 吞吐量 (FPS) | 相对加速比 | 等效算力 (MMAC/s) | 逐 bit 一致性 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SCALAR** | 56.54 | 17,686.0 | 1.00x | 636.06 | 一致 (PASS) |
| **FAST** | 29.08 | 34,384.3 | **1.94x** | 1,236.60 | 一致 (PASS) |
| **SIMD (AVX2)** | **13.28** | **75,306.9** | **4.26x** | **2,708.34** | 一致 (PASS) |

```text
【内置逐层 Profiler 热点剖析表（统计 500 轮均值：SIMD vs SCALAR）】
  层号 | 算子类型       | 输出形状        | 单帧MACs  | SCALAR(us) |   SIMD(us) | SIMD占比 | 热点分布
  -----+----------------+-----------------+-----------+------------+------------+----------+----------------------
  #00  | CONV2D         | [1,1,32,16]     |     10240 |      14.15 |       3.85 |    24.1% | [#####...............]
  #01  | DWCONV2D       | [1,1,32,16]     |      2560 |       9.79 |       2.46 |    15.4% | [###.................]
  #02  | CONV2D         | [1,1,32,24]     |     12288 |      17.53 |       3.50 |    21.9% | [####................]
  #03  | AVGPOOL2D      | [1,1,16,24]     |       384 |       2.89 |       1.63 |    10.2% | [##..................]
  #04  | DWCONV2D       | [1,1,16,24]     |      1152 |       3.73 |       1.83 |    11.4% | [##..................]
  #05  | CONV2D         | [1,1,16,24]     |      9216 |      10.01 |       2.15 |    13.5% | [###.................]
  #06  | GLOBAL_AVGPOOL | [1,1,1,24]      |        24 |       0.23 |       0.16 |     1.0% | [....................]
  #07  | RESHAPE        | [1,24]          |         0 |       0.07 |       0.07 |     0.4% | [....................]
  #08  | FC             | [1,4]           |        96 |       0.18 |       0.20 |     1.3% | [....................]
  #09  | SOFTMAX        | [1,4]           |         4 |       0.20 |       0.10 |     0.7% | [....................]
  -----+----------------+-----------------+-----------+------------+------------+----------+----------------------
  合计 | 全图汇总       | -               |     35964 |      58.79 |      15.96 |   100.0% |
```

### 5.4 实时 4 通道传感流演示：`demo_sensor_stream.exe`

- **加载模式**：Flash ROM 零拷贝（`tw_model_load_buffer`），CRC32=`0xCB9ECEE7`，Flash 4,736 B（4.62 KB），静态 Arena 1,280 B（零 `malloc`）。
- **实测结果**（退出码 `0`）：
  - 连续诊断帧数：**20 帧**（覆盖 正常稳态 → 缓变漂移 → 高频振荡 → 脉冲突刺 → 正常恢复 全周期）
  - 实时流诊断命中率：**20/20 (100.0%)**，全帧 Softmax 主类置信度均达 **99.6%**
  - 单帧端到端延迟（含浮点量化 + 前向推理 + 反量化）：均值 **18.67 us** | 最小 **13.10 us** | 最大 **31.26 us**
  - 理论峰值吞吐：**53,553.3 帧/秒 (FPS)**

### 5.5 STM32F103 裸机零 malloc 移植示例：`main_mcu_demo.exe`

- **实测原始输出**（退出码 `0`）：
```text
========================================================
  【太微算核 / TaiWei-NN】STM32F103 零 malloc 移植示例
========================================================
模型加载成功 | CRC32=0xCB9ECEE7 | Flash=4736 B | Arena=1280 B (朴素 3296 B)
[帧 #1] 诊断=正常稳态 (Normal) | 置信度=99% | 耗时=191 us
[帧 #2] 诊断=缓变漂移 (Drift) | 置信度=99% | 耗时=131 us
[帧 #3] 诊断=高频振荡 (Oscillation) | 置信度=99% | 耗时=162 us
[帧 #4] 诊断=脉冲突刺 (Spike) | 置信度=99% | 耗时=186 us
========================================================
  STM32F103 零 malloc 纯整数推理闭环运行完毕。
========================================================
```
- **资源适配评估**：STM32F103C8T6 具备 64 KB Flash 与 20 KB SRAM，`sensor_anom` 模型驻留 Flash 仅占 **4,736 B（7.2%）**，静态 Arena 仅占 **1,280 B（6.25%）**，配合 `scratch = NULL` 零额外缓冲策略，留出超过 90% 的片上资源给外设驱动与实时控制任务。

---

## 六、WSL2 Ubuntu (GCC 13.3.0) 双编译器 + POSIX `mmap` + ASan/UBSan 终审实测

### 6.1 跨编译器严格零警告兼容性检查

首次在 WSL2 Ubuntu 24.04 使用 **GCC 13.3.0**（`-std=c99 -O2 -Wall -Wextra -Werror`）执行零警告构建时，全仓全部计算逻辑、SIMD 内联与 POSIX 分支均无任何警告，仅检出 3 个源码文件共 4 处块注释内的路径通配符（`"/*"`）触发 GCC `-Werror=comment`（分别位于 `include/tw_ops.h:407`、`tests/test_models.c:11` 与 `ports/stm32f103/main_mcu_demo.c:12`）。

修正对应注释表述后，在**不加任何警告屏蔽参数**的前提下，完整复跑 GCC 13.3.0 四模式构建与 Windows MSVC 2022 三模式回归构建，**双编译器均 0 警告 0 错误一次通过**。

### 6.2 模式 1：根目录 `Makefile` 与 GCC AVX2 完整构建及 POSIX `mmap` 铁证

- **根目录 `Makefile` 实测**：执行 `make BUILD=build/make_linux all` 与 `make BUILD=build/make_linux test`，全部 10 个库源、静态库 `libtaiwei.a` 及 4 个目标程序（`test_ops`、`test_models`、`demo_bench`、`demo_sensor_stream`）以 `-std=c99 -O2 -Wall -Wextra -Werror -mavx2` **0 警告 0 错误**编通，并自动通过 `test_ops`（670 断言）与 `test_models`（872 样本）全量回归。
- **GCC AVX2 完整构建（含 `main_mcu_demo`）**：
  ```bash
  gcc -std=c99 -O2 -Wall -Wextra -Werror -mavx2 -Iinclude -Imodels -c src/*.c src/ops/*.c
  ar rcs build/gcc_avx2/libtaiwei.a build/gcc_avx2/obj/*.o
  gcc -std=c99 -O2 -Wall -Wextra -Werror -mavx2 -Iinclude -Imodels tests/test_ops.c build/gcc_avx2/libtaiwei.a -o build/gcc_avx2/test_ops
  gcc -std=c99 -O2 -Wall -Wextra -Werror -mavx2 -Iinclude -Imodels tests/test_models.c build/gcc_avx2/libtaiwei.a -o build/gcc_avx2/test_models
  gcc -std=c99 -O2 -Wall -Wextra -Werror -mavx2 -Iinclude -Imodels examples/demo_bench.c build/gcc_avx2/libtaiwei.a -o build/gcc_avx2/demo_bench
  gcc -std=c99 -O2 -Wall -Wextra -Werror -mavx2 -Iinclude -Imodels examples/demo_sensor_stream.c build/gcc_avx2/libtaiwei.a -o build/gcc_avx2/demo_sensor_stream
  gcc -std=c99 -O2 -Wall -Wextra -Werror -mavx2 -Iinclude -Imodels ports/stm32f103/main_mcu_demo.c build/gcc_avx2/libtaiwei.a -o build/gcc_avx2/main_mcu_demo
  ```
- **POSIX `mmap` 与 `clock_gettime` 符号实证（`nm -u` 原始输出）**：
  ```text
  tw_model.o UNDEF:
                   U __stack_chk_fail
                   U close
                   U fstat
                   U mmap
                   U munmap
                   U open
                   U tw_crc32
  tw_runtime.o UNDEF:
                   U __stack_chk_fail
                   U clock_gettime
                   U memcpy
                   U memset
                   U tw_dispatch_op
  ```
  > 实证表明 Linux 下 `tw_model_load_file` 100% 走只读 `mmap`/`munmap` 零拷贝路径（连 `malloc`/`fopen` 均未链接），`tw_time_us` 100% 走 `clock_gettime(CLOCK_MONOTONIC)` 单调时钟路径。
- **模式 1 运行结果（全部退出码 `0`）**：
  - `build/gcc_avx2/test_ops`：硬件 SIMD=`已启用`，**12/12 用例、670/670 断言通过**；
  - `build/gcc_avx2/test_models`：872/872 样本 SCALAR / FAST / SIMD / ROM 零拷贝最大绝对误差均为 **0**（`digits_resnet` 99.44%，`sensor_anom` 99.17%，`unit_all_ops` 100%）；
  - `build/gcc_avx2/demo_sensor_stream`：20/20 帧（**100.0%**）命中，置信度 99.6%，单帧均值 **14.65 us**（最小 11.28 us / 最大 24.28 us），理论峰值吞吐 **68,273.4 FPS**；
  - `build/gcc_avx2/main_mcu_demo`：4/4 工况 **99%** 置信度命中，单帧耗时 **56~57 us**。

### 6.3 模式 2：GCC 无 SIMD 纯 C 回退构建与实测

- **编译参数**：`gcc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -Imodels`（不加 `-mavx2`），产物输出至 `build/gcc_nosimd/`，**0 警告 0 错误**。
- **运行结果**（全部退出码 `0`）：
  - `build/gcc_nosimd/test_ops_nosimd`：硬件 SIMD 检测 `未启用 (回退 FAST)`，**12/12 用例、670/670 断言通过**；
  - `build/gcc_nosimd/test_models_nosimd`：872/872 样本四路径与黄金仿真器最大绝对误差全为 **0**，Top-1 准确率与 AVX2 版逐样本一致。

### 6.4 模式 3：GCC 裸机 `-DTW_NO_STDIO` 构建与 Linux ELF `nm -u` 符号审计

以 `gcc -std=c99 -O2 -Wall -Wextra -Werror -DTW_NO_STDIO` 编译全部 10 个核心/算子 `.c` 文件，并以 `-DTW_NO_STDIO -DTW_MCU_TARGET` 编译 `ports/stm32f103/main_mcu_demo.c`，均 **0 警告 0 错误**。对全部 11 个 ELF 目标文件执行 `nm -u` 审计：

```text
>>> tw_crc32.o       : (0 个未定义外部符号)
>>> tw_gemm.o        : (0 个未定义外部符号)
>>> tw_model.o       : U tw_crc32
>>> tw_dispatch.o    : 仅 U tw_op_* (9 个算子入口)
>>> tw_op_conv2d.o   : 仅 U tw_* + memcpy/memset + __stack_chk_fail
>>> tw_op_dwconv2d.o : 仅 U tw_* + __stack_chk_fail
>>> tw_op_elemwise.o : 仅 U tw_* + memmove/memset + __stack_chk_fail
>>> tw_op_fc.o       : 仅 U tw_*
>>> tw_op_pool.o     : 仅 U tw_* + memcpy/memset
>>> tw_runtime.o     : 仅 U tw_dispatch_op + clock_gettime + memcpy/memset + __stack_chk_fail
>>> main_mcu_demo_bare.o : 仅 U tw_* (11 个公开 API) + __stack_chk_fail
```

禁用符号检索（`malloc|calloc|realloc|free|fopen|fread|fclose|printf|fprintf|fputs|puts|mmap|munmap|exp|sqrt|pow|round`）结果为 **0 命中**，证实 Linux/ELF 裸机编译同样实现 **零堆、零 `stdio`、零 `mmap`、零 `libm`**。

### 6.5 模式 4：ASan + UBSan 内存安全与未定义行为终审

- **编译参数**：
  ```bash
  gcc -std=c99 -O1 -g -Wall -Wextra -Werror -mavx2 -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude -Imodels ...
  ```
- **运行期消毒器严格配置**：
  ```bash
  export ASAN_OPTIONS="detect_leaks=1:halt_on_error=1:strict_string_checks=1:check_initialization_order=1"
  export UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1"
  ```
- **全量运行实测汇总**（全部 **0 警告 0 错误**编译，全部以退出码 `0` 完跑，消毒器 **0 报错**）：

| 插桩测试程序 | 实测覆盖范围 | 内存越界 / 泄漏 | UB（有符号溢出/移位/对齐） | 判定 |
| :--- | :--- | :---: | :---: | :---: |
| `build/gcc_asan/test_ops_asan` | 12/12 用例、670/670 断言（含极值边界、异常拦截、零 Scratch 回退） | **0** | **0** | **PASS** |
| `build/gcc_asan/test_models_asan` | 872/872 样本全量黄金对拍 + POSIX `mmap` & ROM 双路径 | **0** | **0** | **PASS** |
| `build/gcc_asan/demo_sensor_stream_asan` | 20/20 帧实时传感流闭环（均值 60.48 us） | **0** | **0** | **PASS** |
| `build/gcc_asan/main_mcu_demo_asan` | 4/4 工况纯整数闭环模拟（99% 置信度命中） | **0** | **0** | **PASS** |
| `build/gcc_asan/demo_bench_asan 100` | 双模型 SCALAR/FAST/SIMD 三档各 100 轮 + 100 轮 Profiler（逐 bit 一致） | **0** | **0** | **PASS** |

### 6.6 WSL2 Linux GCC AVX2 独占 CPU 千轮压测：`./build/gcc_avx2/demo_bench 1000`

#### 场景一：`digits_resnet`（198,880 MACs，12 层，GCC 13.3.0 `-O2 -mavx2`）

| 后端档位 | 平均耗时 (us) | 吞吐量 (FPS) | 相对加速比 | 等效算力 (MMAC/s) | 逐 bit 一致性 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SCALAR** | 491.29 | 2,035.5 | 1.00x | 404.81 | 一致 (PASS) |
| **FAST** | 234.81 | 4,258.7 | **2.09x** | 846.96 | 一致 (PASS) |
| **SIMD (AVX2)** | **102.35** | **9,770.4** | **4.80x** | **1,943.14** | 一致 (PASS) |

```text
【GCC AVX2 内置逐层 Profiler 热点剖析表（统计 500 轮均值：SIMD vs SCALAR）】
  层号 | 算子类型       | 输出形状        | 单帧MACs  | SCALAR(us) |   SIMD(us) | SIMD占比 | 热点分布
  -----+----------------+-----------------+-----------+------------+------------+----------+----------------------
  #00  | CONV2D         | [1,8,8,24]      |     13824 |     121.38 |      14.48 |    16.4% | [###.................]
  #01  | DWCONV2D       | [1,8,8,24]      |     13824 |      66.83 |      12.63 |    14.3% | [###.................]
  #02  | CONV2D         | [1,8,8,24]      |     36864 |      85.04 |      10.84 |    12.3% | [##..................]
  #03  | ADD            | [1,8,8,24]      |      1536 |      57.94 |      21.10 |    23.9% | [#####...............]
  #04  | MAXPOOL2D      | [1,4,4,24]      |       384 |      17.34 |       1.88 |     2.1% | [....................]
  #05  | CONV2D         | [1,4,4,32]      |    110592 |     177.89 |       8.68 |     9.8% | [##..................]
  #06  | DWCONV2D       | [1,4,4,32]      |      4608 |      19.74 |       4.00 |     4.5% | [#...................]
  #07  | CONV2D         | [1,4,4,32]      |     16384 |      36.29 |       6.71 |     7.6% | [##..................]
  #08  | ADD            | [1,4,4,32]      |       512 |      12.25 |       7.12 |     8.1% | [##..................]
  #09  | GLOBAL_AVGPOOL | [1,1,1,32]      |        32 |       0.94 |       0.32 |     0.4% | [....................]
  #10  | RESHAPE        | [1,32]          |         0 |       0.36 |       0.09 |     0.1% | [....................]
  #11  | FC             | [1,10]          |       320 |       1.70 |       0.46 |     0.5% | [....................]
  -----+----------------+-----------------+-----------+------------+------------+----------+----------------------
  合计 | 全图汇总       | -               |    198880 |     597.71 |      88.30 |   100.0% |
```

> 在 GCC 13.3.0 下，`#05 CONV2D`（110,592 MACs）从 SCALAR `177.89 us` 降至 AVX2 SIMD `8.68 us`，单层加速比高达 **20.49x**；全图 SIMD 相对加速比达 **4.80x**（FAST 为 **2.09x**），与 Windows MSVC 实测规律高度一致。

#### 场景二：`sensor_anom`（35,964 MACs，10 层，GCC 13.3.0 `-O2 -mavx2`）

| 后端档位 | 平均耗时 (us) | 吞吐量 (FPS) | 相对加速比 | 等效算力 (MMAC/s) | 逐 bit 一致性 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SCALAR** | 101.58 | 9,844.0 | 1.00x | 354.03 | 一致 (PASS) |
| **FAST** | 45.08 | 22,184.8 | **2.25x** | 797.85 | 一致 (PASS) |
| **SIMD (AVX2)** | **22.53** | **44,385.3** | **4.51x** | **1,596.27** | 一致 (PASS) |

```text
【GCC AVX2 内置逐层 Profiler 热点剖析表（统计 500 轮均值：SIMD vs SCALAR）】
  层号 | 算子类型       | 输出形状        | 单帧MACs  | SCALAR(us) |   SIMD(us) | SIMD占比 | 热点分布
  -----+----------------+-----------------+-----------+------------+------------+----------+----------------------
  #00  | CONV2D         | [1,1,32,16]     |     10240 |      30.06 |       6.81 |    24.6% | [#####...............]
  #01  | DWCONV2D       | [1,1,32,16]     |      2560 |      12.39 |       3.49 |    12.6% | [###.................]
  #02  | CONV2D         | [1,1,32,24]     |     12288 |      27.11 |       8.29 |    30.0% | [######..............]
  #03  | AVGPOOL2D      | [1,1,16,24]     |       384 |       3.62 |       2.35 |     8.5% | [##..................]
  #04  | DWCONV2D       | [1,1,16,24]     |      1152 |       7.27 |       2.10 |     7.6% | [##..................]
  #05  | CONV2D         | [1,1,16,24]     |      9216 |      21.06 |       3.85 |    13.9% | [###.................]
  #06  | GLOBAL_AVGPOOL | [1,1,1,24]      |        24 |       2.24 |       0.24 |     0.9% | [....................]
  #07  | RESHAPE        | [1,24]          |         0 |       1.99 |       0.10 |     0.4% | [....................]
  #08  | FC             | [1,4]           |        96 |       0.39 |       0.17 |     0.6% | [....................]
  #09  | SOFTMAX        | [1,4]           |         4 |       1.29 |       0.26 |     0.9% | [....................]
  -----+----------------+-----------------+-----------+------------+------------+----------+----------------------
  合计 | 全图汇总       | -               |     35964 |     107.41 |      27.66 |   100.0% |
```

---

## 七、构建产物清理状态与后续演进建议

1. **双编译器回归与目录整洁度核查**：
   - 修复注释 `-Wcomment` 后已同步回归复测 Windows MSVC 2022（模式 A/B/C 均 `EXIT=0`）与 WSL2 Linux GCC 13.3.0（模式 1~4 + `Makefile` 均 `EXIT=0`），实现双编译器 100% 同步零警告绿灯。
   - 全部临时中间 `.obj` / `.o` 文件与符号转储目录已清理完毕，项目根目录零散落编译产物；最终构建产物规范归档于 `build/msvc_avx2/`、`build/msvc_nosimd/`、`build/gcc_avx2/`、`build/gcc_nosimd/`、`build/gcc_asan/`（已由 `.gitignore` 屏蔽）。
2. **后续演进优化建议（非阻塞项，不影响本次双平台全绿 PASS）**：
   - **ADD 算子 AVX2 向量化**：由双平台 `digits_resnet` 逐层 Profiler 均一致观察到，`#03/#08 ADD` 占 SIMD 端到端耗时 32.0%~37.6%，后续可对 `tw_op_add` 补充 AVX2 向量化 64 位定点重缩放内核，有望进一步提升残差网络端到端帧率。
   - **真实 ARM Cortex-M3 / ARMv8 NEON 交叉实测**：现有代码已按 `-DTW_NO_STDIO` 符号洁净度要求完成双平台审计且内置 NEON 分支，后续具备开发板或 `arm-none-eabi-gcc` 环境时可直接一键烧录采集片上周期数（DWT->CYCCNT）。
