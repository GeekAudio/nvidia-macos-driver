#include "gemm_abi.h"

#include <stdint.h>

#define NVK_DEVICE_INLINE __attribute__((device, always_inline)) static inline

NVK_DEVICE_INLINE float
nvk_cublaslt_load_f16(uint64_t address, uint64_t index)
{
    const uint16_t bits = ((const uint16_t *)(uintptr_t)address)[index];
    float value;
    asm volatile("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

NVK_DEVICE_INLINE float
nvk_cublaslt_load_bf16(uint64_t address, uint64_t index)
{
    const uint16_t bits = ((const uint16_t *)(uintptr_t)address)[index];
    float value;
    asm volatile("cvt.f32.bf16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

NVK_DEVICE_INLINE float
nvk_cublaslt_load(uint64_t address, uint64_t index, uint32_t type)
{
    if (type == NVK_CUBLASLT_TYPE_F32)
        return ((const float *)(uintptr_t)address)[index];
    if (type == NVK_CUBLASLT_TYPE_F16)
        return nvk_cublaslt_load_f16(address, index);
    return nvk_cublaslt_load_bf16(address, index);
}

NVK_DEVICE_INLINE uint16_t
nvk_cublaslt_float_to_f16(float value)
{
    uint16_t bits;
    asm volatile("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

NVK_DEVICE_INLINE uint16_t
nvk_cublaslt_float_to_bf16(float value)
{
    uint16_t bits;
    asm volatile("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

NVK_DEVICE_INLINE void
nvk_cublaslt_store(uint64_t address, uint64_t index, uint32_t type,
                   float value)
{
    if (type == NVK_CUBLASLT_TYPE_F32) {
        ((float *)(uintptr_t)address)[index] = value;
    } else if (type == NVK_CUBLASLT_TYPE_F16) {
        ((uint16_t *)(uintptr_t)address)[index] =
            nvk_cublaslt_float_to_f16(value);
    } else {
        ((uint16_t *)(uintptr_t)address)[index] =
            nvk_cublaslt_float_to_bf16(value);
    }
}

NVK_DEVICE_INLINE float
nvk_cublaslt_fma(float a, float b, float accumulator)
{
    float result;
    asm volatile("fma.rn.f32 %0, %1, %2, %3;"
                 : "=f"(result) : "f"(a), "f"(b), "f"(accumulator));
    return result;
}

extern "C" __global__ void
nvk_cublaslt_gemm(nvk_cublaslt_gemm_params params)
{
    if (params.m == 0 || params.n == 0 || params.batch_count == 0)
        return;

    const uint64_t flat = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t matrix_size = (uint64_t)params.m * params.n;
    const uint64_t output_count = matrix_size * params.batch_count;
    if (flat >= output_count)
        return;

    const uint64_t batch = flat / matrix_size;
    const uint64_t matrix_index = flat - batch * matrix_size;
    const uint64_t row = matrix_index / params.n;
    const uint64_t col = matrix_index - row * params.n;

    float sum = 0.0f;
    if (params.alpha != 0.0f && params.k != 0) {
        const uint64_t a_base = batch * params.a_batch_stride +
                                row * params.a_row_stride;
        const uint64_t b_base = batch * params.b_batch_stride +
                                col * params.b_col_stride;
        for (uint64_t k = 0; k < params.k; ++k) {
            const float a = nvk_cublaslt_load(
                params.a, a_base + k * params.a_col_stride, params.a_type);
            const float b = nvk_cublaslt_load(
                params.b, b_base + k * params.b_row_stride, params.b_type);
            sum = nvk_cublaslt_fma(a, b, sum);
        }
    }

    float result = params.alpha * sum;
    const uint64_t c_index = batch * params.c_batch_stride +
                             row * params.c_row_stride +
                             col * params.c_col_stride;
    if (params.beta != 0.0f) {
        const float c = nvk_cublaslt_load(params.c, c_index, params.c_type);
        result = nvk_cublaslt_fma(params.beta, c, result);
    }

    const uint64_t d_index = batch * params.d_batch_stride +
                             row * params.d_row_stride +
                             col * params.d_col_stride;
    nvk_cublaslt_store(params.d, d_index, params.d_type, result);
}
