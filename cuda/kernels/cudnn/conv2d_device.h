#ifndef NVK_CUDNN_CONV2D_DEVICE_H
#define NVK_CUDNN_CONV2D_DEVICE_H

#include "conv2d_f32_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

template <bool Strided>
NVK_DEVICE_INLINE uint64_t conv_offset(
    const uint32_t strides[4], uint32_t n, uint32_t c, uint32_t h, uint32_t w,
    uint32_t channels, uint32_t height, uint32_t width)
{
    if (Strided)
        return (uint64_t)n * strides[0] + (uint64_t)c * strides[1] +
               (uint64_t)h * strides[2] + (uint64_t)w * strides[3];
    return (((uint64_t)n * channels + c) * height + h) * width + w;
}

template <uint32_t Type>
NVK_DEVICE_INLINE void conv_store(
    uint64_t address, uint64_t index, float sum, float alpha, float beta)
{
    float value = alpha * sum;
    if (beta != 0.0f)
        value = nvk_gemm_fma(beta, nvk_gemm_load(address, index, Type), value);
    nvk_gemm_store(address, index, Type, value);
}

#endif
