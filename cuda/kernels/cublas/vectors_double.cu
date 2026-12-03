#include "vectors_double_abi.h"

#include <stdint.h>

static __device__ __forceinline__ void
vector_f64_apply(uint64_t x_address,
                 uint64_t y_address,
                 uint32_t n,
                 int32_t incx,
                 int32_t incy,
                 uint32_t operation,
                 double scalar,
                 uint64_t index)
{
    const int64_t x_start = incx < 0
        ? (int64_t)(n - 1u) * -(int64_t)incx
        : 0;
    const int64_t x_index = x_start + (int64_t)index * incx;
    double *x = (double *)(uintptr_t)x_address;

    if (operation == NVK_CUBLAS_VECTOR_AXPY) {
        if (scalar == 0.0)
            return;
        const int64_t y_start = incy < 0
            ? (int64_t)(n - 1u) * -(int64_t)incy
            : 0;
        const int64_t y_index = y_start + (int64_t)index * incy;
        double *y = (double *)(uintptr_t)y_address;
        y[y_index] += scalar * x[x_index];
    } else {
        x[x_index] *= scalar;
    }
}

extern "C" __global__ void
nvk_cublas_vector_f64_host(nvk_cublas_vector_f64_host_params params)
{
    const uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= params.n)
        return;
    vector_f64_apply(params.x, params.y, params.n, params.incx, params.incy,
                     params.operation, params.scalar_value, index);
}

extern "C" __global__ void
nvk_cublas_vector_f64_device(nvk_cublas_vector_f64_device_params params)
{
    const uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= params.n)
        return;
    const double scalar = *(const double *)(uintptr_t)params.scalar_pointer;
    vector_f64_apply(params.x, params.y, params.n, params.incx, params.incy,
                     params.operation, scalar, index);
}

static __device__ __forceinline__ void
gemv_f64_apply(uint64_t a_address,
               uint64_t x_address,
               uint64_t y_address,
               uint32_t m,
               uint32_t n,
               uint32_t lda,
               int32_t incx,
               int32_t incy,
               uint32_t trans,
               double alpha,
               double beta,
               uint64_t output)
{
    const bool transposed = trans != 0;
    const uint32_t output_count = transposed ? n : m;
    const uint32_t inner_count = transposed ? m : n;
    const int64_t x_start = incx < 0 && inner_count != 0
        ? (int64_t)(inner_count - 1u) * -(int64_t)incx
        : 0;
    const int64_t y_start = incy < 0
        ? (int64_t)(output_count - 1u) * -(int64_t)incy
        : 0;
    const int64_t y_index = y_start + (int64_t)output * incy;
    const double *a = (const double *)(uintptr_t)a_address;
    const double *x = (const double *)(uintptr_t)x_address;
    double *y = (double *)(uintptr_t)y_address;
    double sum = 0.0;

    if (alpha != 0.0) {
        for (uint32_t index = 0; index < inner_count; ++index) {
            const int64_t x_index = x_start + (int64_t)index * incx;
            const uint64_t a_index = transposed
                ? (uint64_t)index + output * (uint64_t)lda
                : output + (uint64_t)index * lda;
            sum += a[a_index] * x[x_index];
        }
    }

    double result = alpha * sum;
    if (beta != 0.0)
        result += beta * y[y_index];
    y[y_index] = result;
}

extern "C" __global__ void
nvk_cublas_gemv_f64_host(nvk_cublas_gemv_f64_host_params params)
{
    const uint64_t output = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t output_count = params.trans == 0 ? params.m : params.n;
    if (output >= output_count)
        return;
    gemv_f64_apply(params.a, params.x, params.y, params.m, params.n,
                   params.lda, params.incx, params.incy, params.trans,
                   params.alpha_value, params.beta_value, output);
}

extern "C" __global__ void
nvk_cublas_gemv_f64_device(nvk_cublas_gemv_f64_device_params params)
{
    const uint64_t output = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t output_count = params.trans == 0 ? params.m : params.n;
    if (output >= output_count)
        return;
    const double alpha = *(const double *)(uintptr_t)params.alpha_pointer;
    const double beta = *(const double *)(uintptr_t)params.beta_pointer;
    gemv_f64_apply(params.a, params.x, params.y, params.m, params.n,
                   params.lda, params.incx, params.incy, params.trans,
                   alpha, beta, output);
}
