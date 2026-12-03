#ifndef NVK_CUDNN_TEST_FLOAT16_H
#define NVK_CUDNN_TEST_FLOAT16_H

#include <cudnn.h>
#include <stdint.h>
#include <string.h>

/* Host reference conversions. NVK kernels use PTX conversion instructions. */
static inline uint16_t cudnn_test_encode16(cudnnDataType_t type, float value)
{
    if (type == CUDNN_DATA_HALF) {
        const _Float16 half = (_Float16)value;
        uint16_t bits;
        memcpy(&bits, &half, sizeof(bits));
        return bits;
    }
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if ((bits & UINT32_C(0x7fffffff)) > UINT32_C(0x7f800000))
        return (uint16_t)((bits >> 16) | UINT32_C(0x40));
    return (uint16_t)((bits + UINT32_C(0x7fff) + ((bits >> 16) & 1u)) >> 16);
}

static inline float cudnn_test_decode16(cudnnDataType_t type, uint16_t bits)
{
    if (type == CUDNN_DATA_HALF) {
        _Float16 half;
        memcpy(&half, &bits, sizeof(half));
        return (float)half;
    }
    const uint32_t bits32 = (uint32_t)bits << 16;
    float value;
    memcpy(&value, &bits32, sizeof(value));
    return value;
}
#endif
