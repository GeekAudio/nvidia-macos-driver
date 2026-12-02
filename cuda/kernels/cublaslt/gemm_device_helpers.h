#ifndef NVK_GEMM_DEVICE_HELPERS_H
#define NVK_GEMM_DEVICE_HELPERS_H

#include <stdint.h>
#include "gemm_type_codes.h"

#define NVK_DEVICE_INLINE __attribute__((device, always_inline)) static inline

NVK_DEVICE_INLINE float
nvk_gemm_load_f16(uint64_t address, uint64_t index)
{
    const uint16_t bits = ((const uint16_t *)(uintptr_t)address)[index];
    float value;
    asm volatile("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

NVK_DEVICE_INLINE float
nvk_gemm_load_bf16(uint64_t address, uint64_t index)
{
    const uint16_t bits = ((const uint16_t *)(uintptr_t)address)[index];
    float value;
    asm volatile("cvt.f32.bf16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

NVK_DEVICE_INLINE float
nvk_gemm_load(uint64_t address, uint64_t index, uint32_t type)
{
    if (type == NVK_GEMM_TYPE_F32)
        return ((const float *)(uintptr_t)address)[index];
    if (type == NVK_GEMM_TYPE_F16)
        return nvk_gemm_load_f16(address, index);
    return nvk_gemm_load_bf16(address, index);
}

NVK_DEVICE_INLINE uint16_t
nvk_gemm_float_to_f16(float value)
{
    uint16_t bits;
    asm volatile("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

NVK_DEVICE_INLINE uint16_t
nvk_gemm_float_to_bf16(float value)
{
    uint16_t bits;
    asm volatile("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

NVK_DEVICE_INLINE void
nvk_gemm_store(uint64_t address, uint64_t index, uint32_t type, float value)
{
    if (type == NVK_GEMM_TYPE_F32) {
        ((float *)(uintptr_t)address)[index] = value;
    } else if (type == NVK_GEMM_TYPE_F16) {
        ((uint16_t *)(uintptr_t)address)[index] = nvk_gemm_float_to_f16(value);
    } else {
        ((uint16_t *)(uintptr_t)address)[index] = nvk_gemm_float_to_bf16(value);
    }
}

NVK_DEVICE_INLINE float
nvk_gemm_fma(float a, float b, float accumulator)
{
    float result;
    asm volatile("fma.rn.f32 %0, %1, %2, %3;"
                 : "=f"(result) : "f"(a), "f"(b), "f"(accumulator));
    return result;
}

#endif
