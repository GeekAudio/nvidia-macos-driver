#include "gemm_complex_abi.h"

#include <stdint.h>

#define NVK_CUBLAS_POINTER_MODE_DEVICE 1u

static __device__ __forceinline__ float
nvk_cublas_fma_f32(float a, float b, float accumulator)
{
    float result;
    asm volatile("fma.rn.f32 %0, %1, %2, %3;"
                 : "=f"(result) : "f"(a), "f"(b), "f"(accumulator));
    return result;
}

static __device__ __forceinline__ double
nvk_cublas_fma_f64(double a, double b, double accumulator)
{
    double result;
    asm volatile("fma.rn.f64 %0, %1, %2, %3;"
                 : "=d"(result) : "d"(a), "d"(b), "d"(accumulator));
    return result;
}

static __device__ __forceinline__ uint64_t
nvk_cublas_complex_batch_address(uint64_t base,
                                int64_t stride,
                                uint64_t batch,
                                uint32_t element_bytes)
{
    const uint64_t magnitude = stride < 0
        ? (uint64_t)(-(stride + 1)) + 1u
        : (uint64_t)stride;
    const uint64_t byte_offset = batch * magnitude * element_bytes;
    return stride < 0 ? base - byte_offset : base + byte_offset;
}

extern "C" __global__ void
nvk_cublas_gemm_c32(nvk_cublas_gemm_c32_params params)
{
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t column = params.column_base +
                            (uint64_t)blockIdx.y * blockDim.y + threadIdx.y;
    const uint64_t batch = params.batch_base + blockIdx.z;
    if (row >= params.m || column >= params.n || batch >= params.batch_count)
        return;

    const uint64_t a = nvk_cublas_complex_batch_address(
        params.a, params.stride_a, batch, 8u);
    const uint64_t b = nvk_cublas_complex_batch_address(
        params.b, params.stride_b, batch, 8u);
    const uint64_t c = nvk_cublas_complex_batch_address(
        params.c, params.stride_c, batch, 8u);
    bool read_inputs = params.read_inputs != 0;
    if (params.pointer_mode == NVK_CUBLAS_POINTER_MODE_DEVICE) {
        const float *scalar = (const float *)(uintptr_t)params.alpha_pointer;
        read_inputs = read_inputs && (scalar[0] != 0.0f || scalar[1] != 0.0f);
    }

    float sum_real = 0.0f;
    float sum_imag = 0.0f;
    if (read_inputs && params.k != 0) {
        const float *matrix_a = (const float *)(uintptr_t)a;
        const float *matrix_b = (const float *)(uintptr_t)b;
        for (uint32_t inner = 0; inner < params.k; ++inner) {
            const uint64_t a_index = params.op_a == 0
                ? (uint64_t)row + (uint64_t)inner * params.lda
                : (uint64_t)inner + (uint64_t)row * params.lda;
            const uint64_t b_index = params.op_b == 0
                ? (uint64_t)inner + column * params.ldb
                : column + (uint64_t)inner * params.ldb;
            float ar = matrix_a[2u * a_index];
            float ai = matrix_a[2u * a_index + 1u];
            const float br = matrix_b[2u * b_index];
            const float bi = matrix_b[2u * b_index + 1u];
            if (params.op_a == 2u)
                ai = -ai;
            const float op_bi = params.op_b == 2u ? -bi : bi;
            sum_real = nvk_cublas_fma_f32(ar, br, sum_real);
            sum_real = nvk_cublas_fma_f32(-ai, op_bi, sum_real);
            sum_imag = nvk_cublas_fma_f32(ar, op_bi, sum_imag);
            sum_imag = nvk_cublas_fma_f32(ai, br, sum_imag);
        }
    }

    float alpha_real, alpha_imag;
    if (params.pointer_mode == NVK_CUBLAS_POINTER_MODE_DEVICE) {
        const float *scalar = (const float *)(uintptr_t)params.alpha_pointer;
        alpha_real = scalar[0];
        alpha_imag = scalar[1];
    } else {
        alpha_real = params.alpha_real;
        alpha_imag = params.alpha_imag;
    }
    float result_real = alpha_real * sum_real;
    result_real = nvk_cublas_fma_f32(-alpha_imag, sum_imag, result_real);
    float result_imag = alpha_real * sum_imag;
    result_imag = nvk_cublas_fma_f32(alpha_imag, sum_real, result_imag);

    float beta_real, beta_imag;
    if (params.pointer_mode == NVK_CUBLAS_POINTER_MODE_DEVICE) {
        const float *scalar = (const float *)(uintptr_t)params.beta_pointer;
        beta_real = scalar[0];
        beta_imag = scalar[1];
    } else {
        beta_real = params.beta_real;
        beta_imag = params.beta_imag;
    }
    float *matrix_c = (float *)(uintptr_t)c;
    const uint64_t c_index = 2u * ((uint64_t)row + column * params.ldc);
    if (beta_real != 0.0f || beta_imag != 0.0f) {
        const float c_real = matrix_c[c_index];
        const float c_imag = matrix_c[c_index + 1u];
        result_real = nvk_cublas_fma_f32(beta_real, c_real, result_real);
        result_real = nvk_cublas_fma_f32(-beta_imag, c_imag, result_real);
        result_imag = nvk_cublas_fma_f32(beta_real, c_imag, result_imag);
        result_imag = nvk_cublas_fma_f32(beta_imag, c_real, result_imag);
    }
    matrix_c[c_index] = result_real;
    matrix_c[c_index + 1u] = result_imag;
}

extern "C" __global__ void
nvk_cublas_gemm_c64(nvk_cublas_gemm_c64_params params)
{
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t column = params.column_base +
                            (uint64_t)blockIdx.y * blockDim.y + threadIdx.y;
    const uint64_t batch = params.batch_base + blockIdx.z;
    if (row >= params.m || column >= params.n || batch >= params.batch_count)
        return;

    const uint64_t a = nvk_cublas_complex_batch_address(
        params.a, params.stride_a, batch, 16u);
    const uint64_t b = nvk_cublas_complex_batch_address(
        params.b, params.stride_b, batch, 16u);
    const uint64_t c = nvk_cublas_complex_batch_address(
        params.c, params.stride_c, batch, 16u);
    bool read_inputs = params.read_inputs != 0;
    if (params.pointer_mode == NVK_CUBLAS_POINTER_MODE_DEVICE) {
        const double *scalar = (const double *)(uintptr_t)params.alpha_pointer;
        read_inputs = read_inputs && (scalar[0] != 0.0 || scalar[1] != 0.0);
    }

    double sum_real = 0.0;
    double sum_imag = 0.0;
    if (read_inputs && params.k != 0) {
        const double *matrix_a = (const double *)(uintptr_t)a;
        const double *matrix_b = (const double *)(uintptr_t)b;
        for (uint32_t inner = 0; inner < params.k; ++inner) {
            const uint64_t a_index = params.op_a == 0
                ? (uint64_t)row + (uint64_t)inner * params.lda
                : (uint64_t)inner + (uint64_t)row * params.lda;
            const uint64_t b_index = params.op_b == 0
                ? (uint64_t)inner + column * params.ldb
                : column + (uint64_t)inner * params.ldb;
            double ar = matrix_a[2u * a_index];
            double ai = matrix_a[2u * a_index + 1u];
            const double br = matrix_b[2u * b_index];
            const double bi = matrix_b[2u * b_index + 1u];
            if (params.op_a == 2u)
                ai = -ai;
            const double op_bi = params.op_b == 2u ? -bi : bi;
            sum_real = nvk_cublas_fma_f64(ar, br, sum_real);
            sum_real = nvk_cublas_fma_f64(-ai, op_bi, sum_real);
            sum_imag = nvk_cublas_fma_f64(ar, op_bi, sum_imag);
            sum_imag = nvk_cublas_fma_f64(ai, br, sum_imag);
        }
    }

    double alpha_real, alpha_imag;
    if (params.pointer_mode == NVK_CUBLAS_POINTER_MODE_DEVICE) {
        const double *scalar = (const double *)(uintptr_t)params.alpha_pointer;
        alpha_real = scalar[0];
        alpha_imag = scalar[1];
    } else {
        alpha_real = params.alpha_real;
        alpha_imag = params.alpha_imag;
    }
    double result_real = alpha_real * sum_real;
    result_real = nvk_cublas_fma_f64(-alpha_imag, sum_imag, result_real);
    double result_imag = alpha_real * sum_imag;
    result_imag = nvk_cublas_fma_f64(alpha_imag, sum_real, result_imag);

    double beta_real, beta_imag;
    if (params.pointer_mode == NVK_CUBLAS_POINTER_MODE_DEVICE) {
        const double *scalar = (const double *)(uintptr_t)params.beta_pointer;
        beta_real = scalar[0];
        beta_imag = scalar[1];
    } else {
        beta_real = params.beta_real;
        beta_imag = params.beta_imag;
    }
    double *matrix_c = (double *)(uintptr_t)c;
    const uint64_t c_index = 2u * ((uint64_t)row + column * params.ldc);
    if (beta_real != 0.0 || beta_imag != 0.0) {
        const double c_real = matrix_c[c_index];
        const double c_imag = matrix_c[c_index + 1u];
        result_real = nvk_cublas_fma_f64(beta_real, c_real, result_real);
        result_real = nvk_cublas_fma_f64(-beta_imag, c_imag, result_real);
        result_imag = nvk_cublas_fma_f64(beta_real, c_imag, result_imag);
        result_imag = nvk_cublas_fma_f64(beta_imag, c_real, result_imag);
    }
    matrix_c[c_index] = result_real;
    matrix_c[c_index + 1u] = result_imag;
}
