/**
 * @file tw_model.c
 * @brief 【太微算核 / TaiWei-NN】.twnn 模型零拷贝加载、完整性校验与元数据查询
 *
 * 支持两种加载路径：
 *   1. tw_model_load_buffer：零拷贝、零 malloc 直接原地解析只读 Flash/ROM/内存缓冲区；
 *   2. tw_model_load_file：POSIX 下采用只读 mmap 零拷贝映射，Windows 下采用标准文件接口读取。
 *
 * 所有加载入口均执行完整的防御性安全检查：
 *   - 魔数与主版本校验
 *   - 文件截断与 64 位防溢出表偏移边界校验
 *   - IEEE CRC32 全载荷防篡改校验
 *   - 逐张量维度/字节数/Arena 与权重池越界校验
 *   - 逐算子类型/输入槽位/输出合法性与参数池边界校验
 */

#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include <string.h>

#include "tw_ops.h"

#ifndef TW_NO_STDIO
#include <stdio.h>
#include <stdlib.h>
#if defined(__unix__) || defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define TW_USE_POSIX_MMAP 1
#endif
#endif

/** 所有权内部标记枚举 */
enum {
    TW_OWN_EXTERNAL = 0, /**< 外部缓冲（零拷贝只读，unload 不释放） */
    TW_OWN_MALLOC   = 1, /**< 由 tw_model_load_file 堆分配（unload 时 free） */
    TW_OWN_MMAP     = 2  /**< 由 POSIX mmap 映射（unload 时 munmap） */
};

/** 内部辅助：校验单个张量描述符的维度、字节大小及偏移合法性 */
static tw_status_t tw_validate_tensor(
    const tw_tensor_desc_t *t,
    uint32_t                arena_size,
    size_t                  weight_pool_size) {
    size_t   elem_size;
    uint64_t numel = 1ULL;
    uint64_t expected_bytes;
    uint32_t d;

    elem_size = tw_dtype_size(t->dtype);
    if (elem_size == 0U) {
        return TW_ERR_INVALID_GRAPH;
    }

    if (t->mem_type != TW_MEM_ARENA && t->mem_type != TW_MEM_CONST) {
        return TW_ERR_INVALID_GRAPH;
    }

    if (t->ndim == 0U || t->ndim > TW_MAX_DIMS) {
        return TW_ERR_INVALID_GRAPH;
    }

    for (d = 0U; d < (uint32_t)t->ndim; ++d) {
        if (t->dims[d] <= 0) {
            return TW_ERR_INVALID_GRAPH;
        }
        /* 防 64 位乘法溢出 */
        if (numel > (UINT64_MAX / (uint64_t)t->dims[d])) {
            return TW_ERR_INVALID_GRAPH;
        }
        numel *= (uint64_t)t->dims[d];
    }

    if (numel > (UINT64_MAX / (uint64_t)elem_size)) {
        return TW_ERR_INVALID_GRAPH;
    }
    expected_bytes = numel * (uint64_t)elem_size;
    if (expected_bytes != (uint64_t)t->byte_size) {
        return TW_ERR_INVALID_GRAPH;
    }

    if (t->mem_type == TW_MEM_ARENA) {
        if ((uint64_t)t->data_offset + (uint64_t)t->byte_size > (uint64_t)arena_size) {
            return TW_ERR_INVALID_GRAPH;
        }
    }  else {
        if ((uint64_t)t->data_offset + (uint64_t)t->byte_size > (uint64_t)weight_pool_size) {
            return TW_ERR_INVALID_GRAPH;
        }
        if (elem_size >= 4U && ((t->data_offset & 3U) != 0U)) {
            return TW_ERR_INVALID_GRAPH;
        }
    }

    return TW_OK;
}

/** 内部辅助：校验单个算子描述符的类型、槽位、输出归属与参数池越界 */
static tw_status_t tw_validate_op(
    const tw_op_desc_t     *op,
    const tw_tensor_desc_t *tensors,
    uint32_t                num_tensors,
    size_t                  param_pool_size) {
    uint32_t k;
    size_t   min_param_size = 0U;
    uint8_t  expected_inputs = 0U;

    switch (op->op_type) {
        case TW_OP_CONV2D:
        case TW_OP_DWCONV2D:
            expected_inputs = 4U;
            min_param_size  = sizeof(tw_conv2d_param_t);
            break;
        case TW_OP_FC:
            expected_inputs = 4U;
            min_param_size  = sizeof(tw_fc_param_t);
            break;
        case TW_OP_MAXPOOL2D:
        case TW_OP_AVGPOOL2D:
            expected_inputs = 1U;
            min_param_size  = sizeof(tw_pool2d_param_t);
            break;
        case TW_OP_GLOBAL_AVGPOOL:
        case TW_OP_RESHAPE:
            expected_inputs = 1U;
            min_param_size  = 0U;
            break;
        case TW_OP_ADD:
            expected_inputs = 2U;
            min_param_size  = sizeof(tw_add_param_t);
            break;
        case TW_OP_SOFTMAX:
            expected_inputs = 1U;
            min_param_size  = sizeof(tw_softmax_param_t);
            break;
        default:
            return TW_ERR_UNSUPPORTED_OP;
    }

    if (op->act_type > TW_ACT_RELU6) {
        return TW_ERR_INVALID_GRAPH;
    }

    if (op->num_inputs != expected_inputs || op->num_inputs > TW_MAX_OP_INPUTS) {
        return TW_ERR_INVALID_GRAPH;
    }

    for (k = 0U; k < (uint32_t)op->num_inputs; ++k) {
        if ((uint32_t)op->inputs[k] >= num_tensors) {
            return TW_ERR_INVALID_GRAPH;
        }
    }

    if ((uint32_t)op->output >= num_tensors) {
        return TW_ERR_INVALID_GRAPH;
    }

    /* 算子输出张量必须位于可写 ARENA 区域 */
    if (tensors[op->output].mem_type != TW_MEM_ARENA) {
        return TW_ERR_INVALID_GRAPH;
    }

    if ((size_t)op->param_size < min_param_size) {
        return TW_ERR_INVALID_GRAPH;
    }

    if ((uint64_t)op->param_offset + (uint64_t)op->param_size > (uint64_t)param_pool_size) {
        return TW_ERR_TRUNCATED;
    }

    return TW_OK;
}

/** 内部核心解析函数（零动态内存分配） */
static tw_status_t tw_model_parse_internal(tw_model_t *model, const uint8_t *raw, size_t size) {
    const tw_model_header_t *hdr;
    const tw_tensor_desc_t  *tensors;
    const tw_op_desc_t      *ops;
    uint64_t                 tensor_table_bytes;
    uint64_t                 op_table_bytes;
    size_t                   param_pool_size;
    size_t                   weight_pool_size;
    uint32_t                 calc_crc;
    uint32_t                 i;
    tw_status_t              st;

    /* 零拷贝原地解析要求模型首地址至少满足 4 字节对齐 */
    if (((uintptr_t)raw & 3U) != 0U) {
        return TW_ERR_INVALID_ARG;
    }

    if (size < TW_HEADER_SIZE) {
        return TW_ERR_TRUNCATED;
    }

    hdr = (const tw_model_header_t *)(const void *)raw;

    if (hdr->magic != TW_MAGIC) {
        return TW_ERR_INVALID_MAGIC;
    }

    if (hdr->version != TW_FORMAT_VERSION) {
        return TW_ERR_UNSUPPORTED_VER;
    }

    if (hdr->total_size < TW_HEADER_SIZE || (size_t)hdr->total_size > size) {
        return TW_ERR_TRUNCATED;
    }

    /* 校验 header 64 字节之后的全部载荷 CRC32 */
    calc_crc = tw_crc32(raw + TW_HEADER_SIZE, (size_t)hdr->total_size - TW_HEADER_SIZE);
    if (calc_crc != hdr->crc32) {
        return TW_ERR_CRC_MISMATCH;
    }

    if (hdr->num_tensors == 0U || hdr->num_ops == 0U) {
        return TW_ERR_INVALID_GRAPH;
    }

    /* 检查各表段偏移与大小是否严格落在 [64, total_size] 内 */
    tensor_table_bytes = (uint64_t)hdr->num_tensors * (uint64_t)sizeof(tw_tensor_desc_t);
    op_table_bytes     = (uint64_t)hdr->num_ops * (uint64_t)sizeof(tw_op_desc_t);

    if (hdr->tensor_table_offset < TW_HEADER_SIZE ||
        (uint64_t)hdr->tensor_table_offset + tensor_table_bytes > (uint64_t)hdr->total_size) {
        return TW_ERR_TRUNCATED;
    }

    if (hdr->op_table_offset < TW_HEADER_SIZE ||
        (uint64_t)hdr->op_table_offset + op_table_bytes > (uint64_t)hdr->total_size) {
        return TW_ERR_TRUNCATED;
    }

    if (hdr->param_pool_offset < TW_HEADER_SIZE || hdr->param_pool_offset > hdr->total_size) {
        return TW_ERR_TRUNCATED;
    }

    if (hdr->weight_pool_offset < TW_HEADER_SIZE || hdr->weight_pool_offset > hdr->total_size) {
        return TW_ERR_TRUNCATED;
    }

    if (hdr->weight_pool_offset >= hdr->param_pool_offset) {
        param_pool_size = (size_t)(hdr->weight_pool_offset - hdr->param_pool_offset);
    } else {
        param_pool_size = (size_t)(hdr->total_size - hdr->param_pool_offset);
    }
    weight_pool_size = (size_t)(hdr->total_size - hdr->weight_pool_offset);

    /* 描述符表与常量权重池起始偏移必须满足 4 字节对齐 */
    if (((hdr->tensor_table_offset | hdr->op_table_offset | hdr->weight_pool_offset) & 3U) != 0U) {
        return TW_ERR_INVALID_GRAPH;
    }

    if ((uint32_t)hdr->input_tensor_idx >= hdr->num_tensors ||
        (uint32_t)hdr->output_tensor_idx >= hdr->num_tensors) {
        return TW_ERR_INVALID_GRAPH;
    }

    tensors = (const tw_tensor_desc_t *)(const void *)(raw + hdr->tensor_table_offset);
    ops     = (const tw_op_desc_t *)(const void *)(raw + hdr->op_table_offset);

    /* 主输入/输出张量必须位于 ARENA 且为 INT8 */
    if (tensors[hdr->input_tensor_idx].mem_type != TW_MEM_ARENA ||
        tensors[hdr->input_tensor_idx].dtype != TW_DTYPE_INT8 ||
        tensors[hdr->output_tensor_idx].mem_type != TW_MEM_ARENA ||
        tensors[hdr->output_tensor_idx].dtype != TW_DTYPE_INT8) {
        return TW_ERR_INVALID_GRAPH;
    }

    /* 逐一校验所有张量描述符 */
    for (i = 0U; i < hdr->num_tensors; ++i) {
        st = tw_validate_tensor(&tensors[i], hdr->arena_size, weight_pool_size);
        if (st != TW_OK) {
            return st;
        }
    }

    /* 逐一校验所有算子描述符 */
    for (i = 0U; i < hdr->num_ops; ++i) {
        st = tw_validate_op(&ops[i], tensors, hdr->num_tensors, param_pool_size);
        if (st != TW_OK) {
            return st;
        }
    }

    model->raw_data         = raw;
    model->raw_size         = (size_t)hdr->total_size;
    model->header           = hdr;
    model->tensors          = tensors;
    model->ops              = ops;
    model->param_pool       = raw + hdr->param_pool_offset;
    model->param_pool_size  = param_pool_size;
    model->weight_pool      = raw + hdr->weight_pool_offset;
    model->weight_pool_size = weight_pool_size;
    model->ownership        = TW_OWN_EXTERNAL;

    return TW_OK;
}

tw_status_t tw_model_load_buffer(tw_model_t *model, const void *buf, size_t size) {
    tw_status_t st;

    if (model == NULL || buf == NULL) {
        return TW_ERR_NULL_PTR;
    }

    memset(model, 0, sizeof(*model));
    st = tw_model_parse_internal(model, (const uint8_t *)buf, size);
    if (st != TW_OK) {
        memset(model, 0, sizeof(*model));
        return st;
    }

    model->ownership = TW_OWN_EXTERNAL;
    return TW_OK;
}

#ifndef TW_NO_STDIO
tw_status_t tw_model_load_file(tw_model_t *model, const char *path) {
    tw_status_t st;

    if (model == NULL || path == NULL) {
        return TW_ERR_NULL_PTR;
    }

    memset(model, 0, sizeof(*model));

#if defined(TW_USE_POSIX_MMAP)
    {
        int         fd;
        struct stat sb;
        void       *mapped;

        fd = open(path, O_RDONLY);
        if (fd < 0) {
            return TW_ERR_IO;
        }

        if (fstat(fd, &sb) != 0 || sb.st_size <= 0) {
            close(fd);
            return TW_ERR_IO;
        }

        mapped = mmap(NULL, (size_t)sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (mapped == MAP_FAILED) {
            return TW_ERR_IO;
        }

        st = tw_model_parse_internal(model, (const uint8_t *)mapped, (size_t)sb.st_size);
        if (st != TW_OK) {
            munmap(mapped, (size_t)sb.st_size);
            memset(model, 0, sizeof(*model));
            return st;
        }

        model->raw_size  = (size_t)sb.st_size;
        model->ownership = TW_OWN_MMAP;
        return TW_OK;
    }
#else
    {
        FILE    *fp;
        long     file_len;
        uint8_t *buf;
        size_t   nread;

        fp = fopen(path, "rb");
        if (fp == NULL) {
            return TW_ERR_IO;
        }

        if (fseek(fp, 0, SEEK_END) != 0) {
            fclose(fp);
            return TW_ERR_IO;
        }
        file_len = ftell(fp);
        if (file_len <= 0) {
            fclose(fp);
            return TW_ERR_TRUNCATED;
        }
        if (fseek(fp, 0, SEEK_SET) != 0) {
            fclose(fp);
            return TW_ERR_IO;
        }

        buf = (uint8_t *)malloc((size_t)file_len);
        if (buf == NULL) {
            fclose(fp);
            return TW_ERR_NO_MEM;
        }

        nread = fread(buf, 1U, (size_t)file_len, fp);
        fclose(fp);
        if (nread != (size_t)file_len) {
            free(buf);
            return TW_ERR_IO;
        }

        st = tw_model_parse_internal(model, buf, (size_t)file_len);
        if (st != TW_OK) {
            free(buf);
            memset(model, 0, sizeof(*model));
            return st;
        }

        model->ownership = TW_OWN_MALLOC;
        return TW_OK;
    }
#endif
}
#endif /* !TW_NO_STDIO */

void tw_model_unload(tw_model_t *model) {
    if (model == NULL) {
        return;
    }

#ifndef TW_NO_STDIO
#if defined(TW_USE_POSIX_MMAP)
    if (model->ownership == TW_OWN_MMAP && model->raw_data != NULL) {
        munmap((void *)(uintptr_t)model->raw_data, model->raw_size);
    }
#else
    if (model->ownership == TW_OWN_MALLOC && model->raw_data != NULL) {
        free((void *)(uintptr_t)model->raw_data);
    }
#endif
#endif

    memset(model, 0, sizeof(*model));
}

tw_status_t tw_model_get_mem_stats(const tw_model_t *model, tw_mem_stats_t *stats) {
    const tw_model_header_t *hdr;

    if (model == NULL || stats == NULL || model->header == NULL) {
        return TW_ERR_NULL_PTR;
    }

    hdr = model->header;
    stats->model_bytes       = hdr->total_size;
    stats->weight_bytes      = (uint32_t)model->weight_pool_size;
    stats->arena_bytes       = hdr->arena_size;
    stats->naive_arena_bytes = hdr->naive_arena_size;

    if (hdr->naive_arena_size > hdr->arena_size) {
        stats->saved_bytes     = hdr->naive_arena_size - hdr->arena_size;
        stats->reduction_ratio = (float)stats->saved_bytes / (float)hdr->naive_arena_size;
    } else {
        stats->saved_bytes     = 0U;
        stats->reduction_ratio = 0.0f;
    }

    return TW_OK;
}

const tw_tensor_desc_t *tw_model_get_tensor_desc(const tw_model_t *model, uint16_t tensor_idx) {
    if (model == NULL || model->header == NULL || model->tensors == NULL) {
        return NULL;
    }
    if ((uint32_t)tensor_idx >= model->header->num_tensors) {
        return NULL;
    }
    return &model->tensors[tensor_idx];
}
