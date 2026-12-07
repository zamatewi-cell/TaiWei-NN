# 【太微算核 / TaiWei-NN】CMake 构建配置文件（纯 C99 零第三方依赖）
cmake_minimum_required(VERSION 3.12)
project(TaiWeiNN VERSION 1.0.0 LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(TW_ENABLE_AVX2 "在 x86-64 平台开启 AVX2 SIMD 向量加速指令集" ON)
option(TW_ENABLE_NEON "在 ARM 平台开启 NEON SIMD 向量加速指令集" OFF)
option(TW_BUILD_TESTS "构建 C 端单元测试与端到端模型验证程序" ON)
option(TW_BUILD_EXAMPLES "构建三档加速压测与实时传感流演示程序" ON)

# 核心库源文件（核心架构 + 纯 C99 算子库）
set(TAIWEI_CORE_SRCS
    src/tw_crc32.c
    src/tw_model.c
    src/tw_runtime.c
)

set(TAIWEI_OPS_SRCS
    src/ops/tw_gemm.c
    src/ops/tw_op_conv2d.c
    src/ops/tw_op_dwconv2d.c
    src/ops/tw_op_fc.c
    src/ops/tw_op_pool.c
    src/ops/tw_op_elemwise.c
    src/ops/tw_dispatch.c
)

add_library(taiwei STATIC ${TAIWEI_CORE_SRCS} ${TAIWEI_OPS_SRCS})

target_include_directories(taiwei PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/models
)

# 严格编译警告：零警告零错误
if(MSVC)
    target_compile_options(taiwei PRIVATE /W4 /WX /utf-8 /D_CRT_SECURE_NO_WARNINGS)
    if(TW_ENABLE_AVX2 AND (CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|x86"))
        target_compile_options(taiwei PRIVATE /arch:AVX2)
    endif()
else()
    target_compile_options(taiwei PRIVATE -O2 -Wall -Wextra -Werror)
    if(TW_ENABLE_AVX2 AND (CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|x86|i686"))
        target_compile_options(taiwei PRIVATE -mavx2)
    elseif(TW_ENABLE_NEON AND (CMAKE_SYSTEM_PROCESSOR MATCHES "arm|aarch64|ARM"))
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm")
            target_compile_options(taiwei PRIVATE -mfpu=neon)
        endif()
    endif()
endif()

# 辅助函数：添加严格警告的可执行目标
function(tw_add_executable target_name src_file)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}")
        add_executable(${target_name} ${src_file})
        target_link_libraries(${target_name} PRIVATE taiwei)
        if(MSVC)
            target_compile_options(${target_name} PRIVATE /W4 /WX /utf-8 /D_CRT_SECURE_NO_WARNINGS)
        else()
            target_compile_options(${target_name} PRIVATE -O2 -Wall -Wextra -Werror)
        endif()
    endif()
endfunction()

if(TW_BUILD_TESTS)
    tw_add_executable(test_ops tests/test_ops.c)
    tw_add_executable(test_models tests/test_models.c)
endif()

if(TW_BUILD_EXAMPLES)
    tw_add_executable(demo_bench examples/demo_bench.c)
    tw_add_executable(demo_sensor_stream examples/demo_sensor_stream.c)
endif()
