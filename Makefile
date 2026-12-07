# =============================================================================
# 【太微算核 / TaiWei-NN】跨平台 GNU Makefile（纯 C99 零第三方依赖）
#
# 常用用法（Windows 下使用 mingw32-make，Linux/macOS 使用 make）：
#   make                  - 默认开启 AVX2 构建静态库、测试与演示程序
#   make SIMD=0           - 关闭 AVX2，仅构建通用标量 + FAST 加速版本
#   make core             - 仅编译核心架构 3 个目标文件（快速语法/对齐自检）
#   make test             - 编译并运行 test_ops 与 test_models
#   make bench            - 编译并运行 demo_bench 与 demo_sensor_stream
#   make clean            - 清理全部构建产物
# =============================================================================

CC      ?= gcc
AR      ?= ar
SIMD    ?= 1
BUILD   := build

CFLAGS  := -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -Imodels
LDFLAGS :=

ifeq ($(SIMD),1)
    CFLAGS += -mavx2
endif

ifeq ($(OS),Windows_NT)
    EXE := .exe
    MKDIR_P = powershell -NoProfile -Command "New-Item -ItemType Directory -Force -Path '$(1)' | Out-Null"
    RM_RF   = powershell -NoProfile -Command "Remove-Item -Recurse -Force -ErrorAction SilentlyContinue '$(1)'"
    RUN_BIN = $(subst /,\,$(1))
else
    EXE :=
    MKDIR_P = mkdir -p $(1)
    RM_RF   = rm -rf $(1)
    RUN_BIN = ./$(1)
endif

CORE_SRCS := \
	src/tw_crc32.c \
	src/tw_model.c \
	src/tw_runtime.c

OPS_SRCS := \
	src/ops/tw_gemm.c \
	src/ops/tw_op_conv2d.c \
	src/ops/tw_op_dwconv2d.c \
	src/ops/tw_op_fc.c \
	src/ops/tw_op_pool.c \
	src/ops/tw_op_elemwise.c \
	src/ops/tw_dispatch.c

LIB_SRCS := $(CORE_SRCS) $(OPS_SRCS)
CORE_OBJS := $(patsubst %.c,$(BUILD)/%.o,$(CORE_SRCS))
LIB_OBJS  := $(patsubst %.c,$(BUILD)/%.o,$(LIB_SRCS))

LIB_TARGET := $(BUILD)/libtaiwei.a

TEST_OPS_BIN    := $(BUILD)/test_ops$(EXE)
TEST_MODELS_BIN := $(BUILD)/test_models$(EXE)
DEMO_BENCH_BIN  := $(BUILD)/demo_bench$(EXE)
DEMO_STREAM_BIN := $(BUILD)/demo_sensor_stream$(EXE)

HEADERS := include/tw_format.h include/taiwei.h include/tw_ops.h

.PHONY: all core lib test bench clean

all: lib $(TEST_OPS_BIN) $(TEST_MODELS_BIN) $(DEMO_BENCH_BIN) $(DEMO_STREAM_BIN)

core: $(CORE_OBJS)

lib: $(LIB_TARGET)

$(LIB_TARGET): $(LIB_OBJS)
	$(AR) rcs $@ $^

$(BUILD)/src/%.o: src/%.c $(HEADERS)
	@$(call MKDIR_P,$(dir $@))
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/src/ops/%.o: src/ops/%.c $(HEADERS)
	@$(call MKDIR_P,$(dir $@))
	$(CC) $(CFLAGS) -c $< -o $@

$(TEST_OPS_BIN): tests/test_ops.c $(LIB_TARGET) $(HEADERS)
	@$(call MKDIR_P,$(BUILD))
	$(CC) $(CFLAGS) $< $(LIB_TARGET) -o $@ $(LDFLAGS)

$(TEST_MODELS_BIN): tests/test_models.c $(LIB_TARGET) $(HEADERS)
	@$(call MKDIR_P,$(BUILD))
	$(CC) $(CFLAGS) $< $(LIB_TARGET) -o $@ $(LDFLAGS)

$(DEMO_BENCH_BIN): examples/demo_bench.c $(LIB_TARGET) $(HEADERS)
	@$(call MKDIR_P,$(BUILD))
	$(CC) $(CFLAGS) $< $(LIB_TARGET) -o $@ $(LDFLAGS)

$(DEMO_STREAM_BIN): examples/demo_sensor_stream.c $(LIB_TARGET) $(HEADERS)
	@$(call MKDIR_P,$(BUILD))
	$(CC) $(CFLAGS) $< $(LIB_TARGET) -o $@ $(LDFLAGS)

test: $(TEST_OPS_BIN) $(TEST_MODELS_BIN)
	$(call RUN_BIN,$(TEST_OPS_BIN))
	$(call RUN_BIN,$(TEST_MODELS_BIN))

bench: $(DEMO_BENCH_BIN) $(DEMO_STREAM_BIN)
	$(call RUN_BIN,$(DEMO_BENCH_BIN))
	$(call RUN_BIN,$(DEMO_STREAM_BIN))

clean:
	$(call RM_RF,$(BUILD))
