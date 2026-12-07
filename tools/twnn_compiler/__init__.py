# -*- coding: utf-8 -*-
"""太微算核（TaiWei-NN）离线编译工具链入口包。

纯 NumPy/SciPy/scikit-learn 实现，零重型深度学习框架依赖，提供：
  - 计算图 IR 与 FP32 参考求值（ir.py）
  - 算子融合与静态张量生命周期内存规划 Pass（passes.py）
  - 逐通道权重对称 / 逐张量激活非对称 INT8 量化与逐 bit 纯整数黄金仿真器（quantizer.py）
  - .twnn 扁平二进制模型、Flash C 头文件数组与测试集代码生成（codegen.py）
"""

from .codegen import (
    TW_FORMAT_VERSION,
    TW_MAGIC,
    TW_TEST_MAGIC,
    calc_fp32_param_bytes,
    compile_and_export,
    export_c_header,
    export_test_dataset,
    export_twnn,
    generate_unit_all_ops_artifacts,
    serialize_twnn,
)
from .ir import (
    DW_WEIGHT_LAYOUT,
    ActType,
    DType,
    Graph,
    MemType,
    OpNode,
    OpType,
    Tensor,
    calc_conv_out_dim,
    evaluate_fp32,
)
from .passes import (
    FusionStats,
    fold_batchnorm_and_activation,
    format_arena_layout_ascii,
    plan_static_arena,
    verify_fusion_equivalence,
)
from .quantizer import (
    compute_asymmetric_qparams,
    compute_q31_mult_shift,
    dequantize_int8_to_float,
    quantize_float_to_int8,
    quantize_graph,
    self_test_requantize_alignment,
    simulate_int8_graph,
    tw_clamp_i8,
    tw_div_round_i32,
    tw_exp_neg_q8_to_q16,
    tw_requantize_q31,
    tw_requantize_q31_vec,
)

__all__ = [
    "ActType",
    "DType",
    "DW_WEIGHT_LAYOUT",
    "FusionStats",
    "Graph",
    "MemType",
    "OpNode",
    "OpType",
    "TW_FORMAT_VERSION",
    "TW_MAGIC",
    "TW_TEST_MAGIC",
    "Tensor",
    "calc_conv_out_dim",
    "calc_fp32_param_bytes",
    "compile_and_export",
    "compute_asymmetric_qparams",
    "compute_q31_mult_shift",
    "dequantize_int8_to_float",
    "evaluate_fp32",
    "export_c_header",
    "export_test_dataset",
    "export_twnn",
    "fold_batchnorm_and_activation",
    "format_arena_layout_ascii",
    "plan_static_arena",
    "quantize_float_to_int8",
    "quantize_graph",
    "self_test_requantize_alignment",
    "serialize_twnn",
    "simulate_int8_graph",
    "tw_clamp_i8",
    "tw_div_round_i32",
    "tw_exp_neg_q8_to_q16",
    "tw_requantize_q31",
    "tw_requantize_q31_vec",
    "verify_fusion_equivalence",
]
