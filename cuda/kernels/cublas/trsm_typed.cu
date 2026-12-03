#include "trsm_typed_abi.h"

#include <stdint.h>

#define NVK_CUBLAS_SIDE_LEFT 0u
#define NVK_CUBLAS_SIDE_RIGHT 1u
#define NVK_CUBLAS_FILL_UPPER 1u
#define NVK_CUBLAS_OP_N 0u
#define NVK_CUBLAS_OP_C 2u
#define NVK_CUBLAS_DIAG_UNIT 1u
#define NVK_CUBLAS_POINTER_MODE_DEVICE 1u

/* Smith's scaled division avoids squaring large complex diagonal values. */
template <typename T>
static __device__ __forceinline__ void
nvk_cublas_trsm_complex_divide(T numerator_real,
                               T numerator_imag,
                               T denominator_real,
                               T denominator_imag,
                               T *result_real,
                               T *result_imag)
{
    const T abs_real = denominator_real < (T)0
        ? -denominator_real : denominator_real;
    const T abs_imag = denominator_imag < (T)0
        ? -denominator_imag : denominator_imag;
    if (abs_real >= abs_imag) {
        const T ratio = denominator_imag / denominator_real;
        const T denominator = denominator_real + denominator_imag * ratio;
        *result_real = (numerator_real + numerator_imag * ratio) / denominator;
        *result_imag = (numerator_imag - numerator_real * ratio) / denominator;
    } else {
        const T ratio = denominator_real / denominator_imag;
        const T denominator = denominator_imag + denominator_real * ratio;
        *result_real = (numerator_real * ratio + numerator_imag) / denominator;
        *result_imag = (numerator_imag * ratio - numerator_real) / denominator;
    }
}

template <typename T, bool Complex>
static __device__ __forceinline__ void
nvk_cublas_trsm_apply(uint64_t a_source,
                      uint64_t b_source,
                      uint64_t alpha_pointer,
                      uint32_t m,
                      uint32_t n,
                      uint32_t lda,
                      uint32_t ldb,
                      uint32_t batch_count,
                      uint32_t side,
                      uint32_t uplo,
                      uint32_t trans,
                      uint32_t diag,
                      uint32_t is_batched,
                      uint32_t pointer_mode,
                      uint32_t use_a,
                      double host_alpha_real,
                      double host_alpha_imag,
                      uint64_t vector)
{
    const uint32_t order = side == NVK_CUBLAS_SIDE_LEFT ? m : n;
    const uint32_t rhs_count = side == NVK_CUBLAS_SIDE_LEFT ? n : m;
    if (order == 0 || rhs_count == 0)
        return;

    const uint32_t batch = (uint32_t)(vector / rhs_count);
    const uint32_t rhs = (uint32_t)(vector - (uint64_t)batch * rhs_count);
    if (batch >= batch_count)
        return;

    const uint64_t b_address = is_batched
        ? ((const uint64_t *)(uintptr_t)b_source)[batch] : b_source;
    T *b = (T *)(uintptr_t)b_address;

    T alpha_real = (T)host_alpha_real;
    T alpha_imag = (T)host_alpha_imag;
    if (pointer_mode == NVK_CUBLAS_POINTER_MODE_DEVICE) {
        const T *device_alpha = (const T *)(uintptr_t)alpha_pointer;
        alpha_real = device_alpha[0];
        if (Complex)
            alpha_imag = device_alpha[1];
    }

    const bool read_a = use_a != 0 &&
        (alpha_real != (T)0 || (Complex && alpha_imag != (T)0));
    const uint64_t a_address = read_a
        ? (is_batched
            ? ((const uint64_t *)(uintptr_t)a_source)[batch] : a_source)
        : 0;
    const T *a = (const T *)(uintptr_t)a_address;
    const bool transpose_a = (trans != NVK_CUBLAS_OP_N) ^
                             (side == NVK_CUBLAS_SIDE_RIGHT);
    const bool effective_upper = (uplo == NVK_CUBLAS_FILL_UPPER) ^ transpose_a;
    const bool unit_diagonal = diag == NVK_CUBLAS_DIAG_UNIT;
    const bool conjugate_a = Complex && trans == NVK_CUBLAS_OP_C;

    if (!read_a) {
        for (uint32_t index = 0; index < order; ++index) {
            const uint64_t b_index = side == NVK_CUBLAS_SIDE_LEFT
                ? (uint64_t)index + (uint64_t)rhs * ldb
                : (uint64_t)rhs + (uint64_t)index * ldb;
            b[(Complex ? 2u : 1u) * b_index] = (T)0;
            if (Complex)
                b[2u * b_index + 1u] = (T)0;
        }
        return;
    }

    for (uint32_t step = 0; step < order; ++step) {
        const uint32_t i = effective_upper ? order - 1u - step : step;
        const uint64_t b_i = side == NVK_CUBLAS_SIDE_LEFT
            ? (uint64_t)i + (uint64_t)rhs * ldb
            : (uint64_t)rhs + (uint64_t)i * ldb;
        T value_real = alpha_real * b[(Complex ? 2u : 1u) * b_i];
        T value_imag = (T)0;
        if (Complex) {
            const T b_imag = b[2u * b_i + 1u];
            value_real -= alpha_imag * b_imag;
            value_imag = alpha_real * b_imag + alpha_imag * b[(Complex ? 2u : 1u) * b_i];
        }

        const uint32_t begin = effective_upper ? i + 1u : 0u;
        const uint32_t end = effective_upper ? order : i;
        for (uint32_t j = begin; j < end; ++j) {
            const uint64_t a_index = transpose_a
                ? (uint64_t)j + (uint64_t)i * lda
                : (uint64_t)i + (uint64_t)j * lda;
            const uint64_t b_j = side == NVK_CUBLAS_SIDE_LEFT
                ? (uint64_t)j + (uint64_t)rhs * ldb
                : (uint64_t)rhs + (uint64_t)j * ldb;
            T a_real = a[(Complex ? 2u : 1u) * a_index];
            T a_imag = (T)0;
            T b_real = b[(Complex ? 2u : 1u) * b_j];
            T b_imag = (T)0;
            if (Complex) {
                a_imag = a[2u * a_index + 1u];
                if (conjugate_a)
                    a_imag = -a_imag;
                b_imag = b[2u * b_j + 1u];
                value_real -= a_real * b_real - a_imag * b_imag;
                value_imag -= a_real * b_imag + a_imag * b_real;
            } else {
                value_real -= a_real * b_real;
            }
        }

        if (!unit_diagonal) {
            const uint64_t diagonal_index = (uint64_t)i + (uint64_t)i * lda;
            const T diagonal_real = a[(Complex ? 2u : 1u) * diagonal_index];
            if (Complex) {
                T diagonal_imag = a[2u * diagonal_index + 1u];
                if (conjugate_a)
                    diagonal_imag = -diagonal_imag;
                T divided_real;
                T divided_imag;
                nvk_cublas_trsm_complex_divide(value_real, value_imag,
                                                diagonal_real, diagonal_imag,
                                                &divided_real, &divided_imag);
                value_real = divided_real;
                value_imag = divided_imag;
            } else {
                value_real /= diagonal_real;
            }
        }
        b[(Complex ? 2u : 1u) * b_i] = value_real;
        if (Complex)
            b[2u * b_i + 1u] = value_imag;
    }
}

extern "C" __global__ void
nvk_cublas_trsm_s32(nvk_cublas_trsm_params params)
{
    const uint32_t rhs_count = params.side == NVK_CUBLAS_SIDE_LEFT
        ? params.n : params.m;
    const uint64_t vector_count = (uint64_t)params.batch_count * rhs_count;
    const uint64_t vector = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vector < vector_count)
        nvk_cublas_trsm_apply<float, false>(
            params.a_source, params.b_source, params.alpha_pointer,
            params.m, params.n, params.lda, params.ldb, params.batch_count,
            params.side, params.uplo, params.trans, params.diag,
            params.is_batched, params.pointer_mode, params.use_a,
            params.alpha_real, params.alpha_imag, vector);
}

extern "C" __global__ void
nvk_cublas_trsm_d64(nvk_cublas_trsm_params params)
{
    const uint32_t rhs_count = params.side == NVK_CUBLAS_SIDE_LEFT
        ? params.n : params.m;
    const uint64_t vector_count = (uint64_t)params.batch_count * rhs_count;
    const uint64_t vector = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vector < vector_count)
        nvk_cublas_trsm_apply<double, false>(
            params.a_source, params.b_source, params.alpha_pointer,
            params.m, params.n, params.lda, params.ldb, params.batch_count,
            params.side, params.uplo, params.trans, params.diag,
            params.is_batched, params.pointer_mode, params.use_a,
            params.alpha_real, params.alpha_imag, vector);
}

extern "C" __global__ void
nvk_cublas_trsm_c32(nvk_cublas_trsm_params params)
{
    const uint32_t rhs_count = params.side == NVK_CUBLAS_SIDE_LEFT
        ? params.n : params.m;
    const uint64_t vector_count = (uint64_t)params.batch_count * rhs_count;
    const uint64_t vector = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vector < vector_count)
        nvk_cublas_trsm_apply<float, true>(
            params.a_source, params.b_source, params.alpha_pointer,
            params.m, params.n, params.lda, params.ldb, params.batch_count,
            params.side, params.uplo, params.trans, params.diag,
            params.is_batched, params.pointer_mode, params.use_a,
            params.alpha_real, params.alpha_imag, vector);
}

extern "C" __global__ void
nvk_cublas_trsm_z64(nvk_cublas_trsm_params params)
{
    const uint32_t rhs_count = params.side == NVK_CUBLAS_SIDE_LEFT
        ? params.n : params.m;
    const uint64_t vector_count = (uint64_t)params.batch_count * rhs_count;
    const uint64_t vector = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vector < vector_count)
        nvk_cublas_trsm_apply<double, true>(
            params.a_source, params.b_source, params.alpha_pointer,
            params.m, params.n, params.lda, params.ldb, params.batch_count,
            params.side, params.uplo, params.trans, params.diag,
            params.is_batched, params.pointer_mode, params.use_a,
            params.alpha_real, params.alpha_imag, vector);
}
