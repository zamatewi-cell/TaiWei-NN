/**
 * @file tw_crc32.c
 * @brief 【太微算核 / TaiWei-NN】纯 C99 IEEE 802.3 CRC32 校验实现
 *
 * 采用 4-bit 半字节查找表（仅占 64 字节只读常量表，零堆内存、无运行期初始化状态、天然线程安全），
 * 兼顾嵌入式 ROM 极小体积与宿主机高速校验。
 *
 * 多项式：0xEDB88320（IEEE 802.3 反射形式）
 * 初值：  0xFFFFFFFF
 * 终值：  按位取反（^ 0xFFFFFFFF）
 * 标准向量验证：tw_crc32("123456789", 9) == 0xCBF43926U，与 Python zlib.crc32 完全一致。
 */

#include "taiwei.h"

uint32_t tw_crc32(const void *data, size_t len) {
    /* 基于 IEEE 802.3 反射多项式 0xEDB88320 预计算的 16 项半字节查表 */
    static const uint32_t k_crc32_nibble[16] = {
        0x00000000U, 0x1DB71064U, 0x3B6E20C8U, 0x26D930ACU,
        0x76DC4190U, 0x6B6B51F4U, 0x4DB26158U, 0x5005713CU,
        0xEDB88320U, 0xF00F9344U, 0xD6D6A3E8U, 0xCB61B38CU,
        0x9B64C2B0U, 0x86D3D2D4U, 0xA00AE278U, 0xBDBDF21CU
    };

    const uint8_t *bytes = (const uint8_t *)data;
    uint32_t       crc   = 0xFFFFFFFFU;
    size_t         i;

    if (bytes == NULL || len == 0U) {
        return 0U;
    }

    for (i = 0U; i < len; ++i) {
        crc ^= (uint32_t)bytes[i];
        crc = (crc >> 4) ^ k_crc32_nibble[crc & 0x0FU];
        crc = (crc >> 4) ^ k_crc32_nibble[crc & 0x0FU];
    }

    return crc ^ 0xFFFFFFFFU;
}
