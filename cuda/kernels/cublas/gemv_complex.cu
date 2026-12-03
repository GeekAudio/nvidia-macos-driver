#include "gemv_complex_abi.h"

#include <stdint.h>

#define NVK_CUBLAS_POINTER_MODE_DEVICE 1u
#define NVK_CUBLAS_OP_N 0u
#define NVK_CUBLAS_OP_T 1u
#define NVK_CUBLAS_OP_C 2u

static __device__ __forceinline__ float
nvk_cublas_gemv_fma_f32(float a, float b, float accumulator)
{
    float result;
    asm volatile("fma.rn.f32 %0, %1, %2, %3;"
                 : "=f"(result) : "f"(a), "f"(b), "f"(accumulator));
    return result;
}

static __device__ __forceinline__ double
nvk_cublas_gemv_fma_f64(double a, double b, double accumulator)
{
    double result;
    asm volatile("fma.rn.f64 %0, %1, %2, %3;"
                 : "=d"(result) : "d"(a), "d"(b), "d"(accumulator));
    return result;
}

static __device__ __forceinline__ void
nvk_cublas_gemv_c32_apply(uint64_t a_address,
       uint64_t x_address,
       uint64_t y_address,
       uint64_t alpha_pointer,
       uint64_t beta_pointer,
       uint32_t m_arg,
       uint32_t n_arg,
       uint32_t lda_arg,
       int32_t incx_arg,
       int32_t incy_arg,
       uint32_t trans_arg,
       uint32_t pointer_mode_arg,
       uint32_t use_inputs_arg,
       float host_alpha_real,
       float host_alpha_imag,
       float host_beta_real,
       float host_beta_imag,
       uint32_t output)
{
    const bool transposed = trans_arg != NVK_CUBLAS_OP_N;
    const uint32_t output_count = transposed ? n_arg : m_arg;
    const uint32_t inner_count = transposed ? m_arg : n_arg;
    const int64_t x_start = incx_arg < 0 && inner_count != 0
        ? (int64_t)(inner_count - 1u) * -(int64_t)incx_arg
        : 0;
    const int64_t y_start = incy_arg < 0
        ? (int64_t)(output_count - 1u) * -(int64_t)incy_arg
        : 0;
    const int64_t y_index = y_start + (int64_t)output * incy_arg;
    const float *a = (const float *)(uintptr_t)a_address;
    const float *x = (const float *)(uintptr_t)x_address;
    float *y = (float *)(uintptr_t)y_address;
    bool read_inputs = use_inputs_arg != 0;
    float alpha_real;
    float alpha_imag;
    float beta_real;
    float beta_imag;

    if (pointer_mode_arg == NVK_CUBLAS_POINTER_MODE_DEVICE) {
        const float *alpha = (const float *)(uintptr_t)alpha_pointer;
        read_inputs = read_inputs && (alpha[0] != 0.0f || alpha[1] != 0.0f);
        alpha_real = alpha[0];
        alpha_imag = alpha[1];
        const float *beta = (const float *)(uintptr_t)beta_pointer;
        beta_real = beta[0];
        beta_imag = beta[1];
    } else {
        alpha_real = host_alpha_real;
        alpha_imag = host_alpha_imag;
        beta_real = host_beta_real;
        beta_imag = host_beta_imag;
    }

    float sum_real = 0.0f;
    float sum_imag = 0.0f;
    if (read_inputs) {
        for (uint32_t index = 0; index < inner_count; ++index) {
            const int64_t x_index = x_start + (int64_t)index * incx_arg;
            const uint64_t a_index = transposed
                ? (uint64_t)index + (uint64_t)output * lda_arg
                : (uint64_t)output + (uint64_t)index * lda_arg;
            const float ar = a[2u * a_index];
            float ai = a[2u * a_index + 1u];
            const float xr = x[2u * x_index];
            const float xi = x[2u * x_index + 1u];
            if (trans_arg == NVK_CUBLAS_OP_C)
                ai = -ai;
            sum_real = nvk_cublas_gemv_fma_f32(ar, xr, sum_real);
            sum_real = nvk_cublas_gemv_fma_f32(-ai, xi, sum_real);
            sum_imag = nvk_cublas_gemv_fma_f32(ar, xi, sum_imag);
            sum_imag = nvk_cublas_gemv_fma_f32(ai, xr, sum_imag);
        }
    }

    float result_real = alpha_real * sum_real;
    result_real = nvk_cublas_gemv_fma_f32(-alpha_imag, sum_imag, result_real);
    float result_imag = alpha_real * sum_imag;
    result_imag = nvk_cublas_gemv_fma_f32(alpha_imag, sum_real, result_imag);
    if (beta_real != 0.0f || beta_imag != 0.0f) {
        const float y_real = y[2u * y_index];
        const float y_imag = y[2u * y_index + 1u];
        result_real = nvk_cublas_gemv_fma_f32(beta_real, y_real, result_real);
        result_real = nvk_cublas_gemv_fma_f32(-beta_imag, y_imag, result_real);
        result_imag = nvk_cublas_gemv_fma_f32(beta_real, y_imag, result_imag);
        result_imag = nvk_cublas_gemv_fma_f32(beta_imag, y_real, result_imag);
    }
    y[2u * y_index] = result_real;
    y[2u * y_index + 1u] = result_imag;
}

extern "C" __global__ void
nvk_cublas_gemv_c32(nvk_cublas_gemv_c32_params params)
{
    const uint32_t output = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t output_count = params.trans == NVK_CUBLAS_OP_N ? params.m : params.n;
    if (output < output_count)
        nvk_cublas_gemv_c32_apply(params.a, params.x, params.y,
                              params.alpha_pointer, params.beta_pointer,
                              params.m, params.n, params.lda,
                              params.incx, params.incy, params.trans,
                              params.pointer_mode, params.use_inputs,
                              params.alpha_real, params.alpha_imag,
                              params.beta_real, params.beta_imag, output);
}

static __device__ __forceinline__ void
nvk_cublas_gemv_c64_apply(uint64_t a_address,
       uint64_t x_address,
       uint64_t y_address,
       uint64_t alpha_pointer,
       uint64_t beta_pointer,
       uint32_t m_arg,
       uint32_t n_arg,
       uint32_t lda_arg,
       int32_t incx_arg,
       int32_t incy_arg,
       uint32_t trans_arg,
       uint32_t pointer_mode_arg,
       uint32_t use_inputs_arg,
       double host_alpha_real,
       double host_alpha_imag,
       double host_beta_real,
       double host_beta_imag,
       uint32_t output)
{
    const bool transposed = trans_arg != NVK_CUBLAS_OP_N;
    const uint32_t output_count = transposed ? n_arg : m_arg;
    const uint32_t inner_count = transposed ? m_arg : n_arg;
    const int64_t x_start = incx_arg < 0 && inner_count != 0
        ? (int64_t)(inner_count - 1u) * -(int64_t)incx_arg
        : 0;
    const int64_t y_start = incy_arg < 0
        ? (int64_t)(output_count - 1u) * -(int64_t)incy_arg
        : 0;
    const int64_t y_index = y_start + (int64_t)output * incy_arg;
    const double *a = (const double *)(uintptr_t)a_address;
    const double *x = (const double *)(uintptr_t)x_address;
    double *y = (double *)(uintptr_t)y_address;
    bool read_inputs = use_inputs_arg != 0;
    double alpha_real;
    double alpha_imag;
    double beta_real;
    double beta_imag;

    if (pointer_mode_arg == NVK_CUBLAS_POINTER_MODE_DEVICE) {
        const double *alpha = (const double *)(uintptr_t)alpha_pointer;
        read_inputs = read_inputs && (alpha[0] != 0.0 || alpha[1] != 0.0);
        alpha_real = alpha[0];
        alpha_imag = alpha[1];
        const double *beta = (const double *)(uintptr_t)beta_pointer;
        beta_real = beta[0];
        beta_imag = beta[1];
    } else {
        alpha_real = host_alpha_real;
        alpha_imag = host_alpha_imag;
        beta_real = host_beta_real;
        beta_imag = host_beta_imag;
    }

    double sum_real = 0.0;
    double sum_imag = 0.0;
    if (read_inputs) {
        for (uint32_t index = 0; index < inner_count; ++index) {
            const int64_t x_index = x_start + (int64_t)index * incx_arg;
            const uint64_t a_index = transposed
                ? (uint64_t)index + (uint64_t)output * lda_arg
                : (uint64_t)output + (uint64_t)index * lda_arg;
            const double ar = a[2u * a_index];
            double ai = a[2u * a_index + 1u];
            const double xr = x[2u * x_index];
            const double xi = x[2u * x_index + 1u];
            if (trans_arg == NVK_CUBLAS_OP_C)
                ai = -ai;
            sum_real = nvk_cublas_gemv_fma_f64(ar, xr, sum_real);
            sum_real = nvk_cublas_gemv_fma_f64(-ai, xi, sum_real);
            sum_imag = nvk_cublas_gemv_fma_f64(ar, xi, sum_imag);
            sum_imag = nvk_cublas_gemv_fma_f64(ai, xr, sum_imag);
        }
    }

    double result_real = alpha_real * sum_real;
    result_real = nvk_cublas_gemv_fma_f64(-alpha_imag, sum_imag, result_real);
    double result_imag = alpha_real * sum_imag;
    result_imag = nvk_cublas_gemv_fma_f64(alpha_imag, sum_real, result_imag);
    if (beta_real != 0.0 || beta_imag != 0.0) {
        const double y_real = y[2u * y_index];
        const double y_imag = y[2u * y_index + 1u];
        result_real = nvk_cublas_gemv_fma_f64(beta_real, y_real, result_real);
        result_real = nvk_cublas_gemv_fma_f64(-beta_imag, y_imag, result_real);
        result_imag = nvk_cublas_gemv_fma_f64(beta_real, y_imag, result_imag);
        result_imag = nvk_cublas_gemv_fma_f64(beta_imag, y_real, result_imag);
    }
    y[2u * y_index] = result_real;
    y[2u * y_index + 1u] = result_imag;
}

extern "C" __global__ void
nvk_cublas_gemv_c64(nvk_cublas_gemv_c64_params params)
{
    const uint32_t output = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t output_count = params.trans == NVK_CUBLAS_OP_N ? params.m : params.n;
    if (output < output_count)
        nvk_cublas_gemv_c64_apply(params.a, params.x, params.y,
                              params.alpha_pointer, params.beta_pointer,
                              params.m, params.n, params.lda,
                              params.incx, params.incy, params.trans,
                              params.pointer_mode, params.use_inputs,
                              params.alpha_real, params.alpha_imag,
                              params.beta_real, params.beta_imag, output);
}
