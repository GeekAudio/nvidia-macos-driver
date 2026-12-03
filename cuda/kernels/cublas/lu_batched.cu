#include "lu_batched_abi.h"

#include <stdint.h>

#define NVK_DEVICE static __attribute__((device, always_inline)) inline

struct __attribute__((aligned(8))) nvk_lu_c32 { float x, y; };
struct __attribute__((aligned(16))) nvk_lu_c64 { double x, y; };

NVK_DEVICE double lu_abs(float x) { return (double)__builtin_fabsf(x); }
NVK_DEVICE double lu_abs(double x) { return __builtin_fabs(x); }
NVK_DEVICE double lu_abs(nvk_lu_c32 x) {
    return __builtin_fabs((double)x.x) + __builtin_fabs((double)x.y);
}
NVK_DEVICE double lu_abs(nvk_lu_c64 x) {
    return __builtin_fabs(x.x) + __builtin_fabs(x.y);
}
NVK_DEVICE void lu_barrier() { asm volatile("bar.sync 0;" ::: "memory"); }

template <typename T>
NVK_DEVICE T lu_zero() { return T{}; }

template <typename T>
NVK_DEVICE bool lu_is_singular(T x) { return x == T(0) || x != x; }
NVK_DEVICE bool lu_is_singular(nvk_lu_c32 x) {
    return (x.x == 0.0f && x.y == 0.0f) || x.x != x.x || x.y != x.y;
}
NVK_DEVICE bool lu_is_singular(nvk_lu_c64 x) {
    return (x.x == 0.0 && x.y == 0.0) || x.x != x.x || x.y != x.y;
}
template <typename T>
NVK_DEVICE T lu_op_value(uint32_t trans, T x) { (void)trans; return x; }
NVK_DEVICE nvk_lu_c32 lu_op_value(uint32_t trans, nvk_lu_c32 x) {
    if (trans == 2) x.y = -x.y;
    return x;
}
NVK_DEVICE nvk_lu_c64 lu_op_value(uint32_t trans, nvk_lu_c64 x) {
    if (trans == 2) x.y = -x.y;
    return x;
}

NVK_DEVICE nvk_lu_c32 operator+(nvk_lu_c32 a, nvk_lu_c32 b) {
    return {a.x + b.x, a.y + b.y};
}
NVK_DEVICE nvk_lu_c32 operator-(nvk_lu_c32 a, nvk_lu_c32 b) {
    return {a.x - b.x, a.y - b.y};
}
NVK_DEVICE nvk_lu_c32 operator*(nvk_lu_c32 a, nvk_lu_c32 b) {
    return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}
NVK_DEVICE nvk_lu_c32 operator/(nvk_lu_c32 a, nvk_lu_c32 b) {
    if (__builtin_fabsf(b.x) >= __builtin_fabsf(b.y)) {
        const float ratio = b.y / b.x;
        const float denominator = 1.0f + ratio * ratio;
        const float real = a.x / b.x;
        const float imag = a.y / b.x;
        return {(real + imag * ratio) / denominator,
                (imag - real * ratio) / denominator};
    }
    const float ratio = b.x / b.y;
    const float denominator = 1.0f + ratio * ratio;
    const float real = a.x / b.y;
    const float imag = a.y / b.y;
    return {(real * ratio + imag) / denominator,
            (imag * ratio - real) / denominator};
}
NVK_DEVICE nvk_lu_c32 &operator+=(nvk_lu_c32 &a, nvk_lu_c32 b) {
    a.x += b.x; a.y += b.y; return a;
}
NVK_DEVICE nvk_lu_c32 &operator-=(nvk_lu_c32 &a, nvk_lu_c32 b) {
    a.x -= b.x; a.y -= b.y; return a;
}
NVK_DEVICE nvk_lu_c32 &operator/=(nvk_lu_c32 &a, nvk_lu_c32 b) {
    a = a / b; return a;
}

NVK_DEVICE nvk_lu_c64 operator+(nvk_lu_c64 a, nvk_lu_c64 b) {
    return {a.x + b.x, a.y + b.y};
}
NVK_DEVICE nvk_lu_c64 operator-(nvk_lu_c64 a, nvk_lu_c64 b) {
    return {a.x - b.x, a.y - b.y};
}
NVK_DEVICE nvk_lu_c64 operator*(nvk_lu_c64 a, nvk_lu_c64 b) {
    return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}
NVK_DEVICE nvk_lu_c64 operator/(nvk_lu_c64 a, nvk_lu_c64 b) {
    if (__builtin_fabs(b.x) >= __builtin_fabs(b.y)) {
        const double ratio = b.y / b.x;
        const double denominator = 1.0 + ratio * ratio;
        const double real = a.x / b.x;
        const double imag = a.y / b.x;
        return {(real + imag * ratio) / denominator,
                (imag - real * ratio) / denominator};
    }
    const double ratio = b.x / b.y;
    const double denominator = 1.0 + ratio * ratio;
    const double real = a.x / b.y;
    const double imag = a.y / b.y;
    return {(real * ratio + imag) / denominator,
            (imag * ratio - real) / denominator};
}
NVK_DEVICE nvk_lu_c64 &operator+=(nvk_lu_c64 &a, nvk_lu_c64 b) {
    a.x += b.x; a.y += b.y; return a;
}
NVK_DEVICE nvk_lu_c64 &operator-=(nvk_lu_c64 &a, nvk_lu_c64 b) {
    a.x -= b.x; a.y -= b.y; return a;
}
NVK_DEVICE nvk_lu_c64 &operator/=(nvk_lu_c64 &a, nvk_lu_c64 b) {
    a = a / b; return a;
}

template <typename T>
NVK_DEVICE void lu_swap_value(T *a, T *b) {
    const T temporary = *a;
    *a = *b;
    *b = temporary;
}
NVK_DEVICE void lu_swap_value(nvk_lu_c32 *a, nvk_lu_c32 *b) {
    const float real = a->x;
    const float imag = a->y;
    a->x = b->x;
    a->y = b->y;
    b->x = real;
    b->y = imag;
}
NVK_DEVICE void lu_swap_value(nvk_lu_c64 *a, nvk_lu_c64 *b) {
    const double real = a->x;
    const double imag = a->y;
    a->x = b->x;
    a->y = b->y;
    b->x = real;
    b->y = imag;
}

template <typename T>
NVK_DEVICE void getrf_batched(const nvk_cublas_lu_batched_params &p) {
    const uint32_t batch = (uint32_t)blockIdx.x;
    if (batch >= p.batch_size || blockDim.x != NVK_CUBLAS_LU_THREADS)
        return;
    int32_t *info_array = (int32_t *)(uintptr_t)p.info_array;
    if (threadIdx.x == 0)
        info_array[batch] = 0;
    if (p.n == 0)
        return;

    const uint64_t *a_addresses = (const uint64_t *)(uintptr_t)p.a_array;
    T *a = (T *)(uintptr_t)a_addresses[batch];
    int32_t *pivot = p.pivots
        ? (int32_t *)(uintptr_t)p.pivots + (uint64_t)batch * p.n
        : (int32_t *)0;
    __shared__ double candidate_values[NVK_CUBLAS_LU_THREADS];
    __shared__ uint32_t candidate_rows[NVK_CUBLAS_LU_THREADS];
    __shared__ uint32_t pivot_row;
    __shared__ T pivot_value;
    __shared__ uint32_t singular;

    for (uint32_t k = 0; k < p.n; ++k) {
        if (pivot) {
            double magnitude = -1.0;
            uint32_t row = UINT32_MAX;
            for (uint64_t i = (uint64_t)k + threadIdx.x; i < p.n;
                 i += NVK_CUBLAS_LU_THREADS) {
                double value = lu_abs(a[i + (uint64_t)k * p.lda]);
                if (value != value)
                    value = 0.0;
                if (value > magnitude ||
                    (value == magnitude && i < row)) {
                    magnitude = value;
                    row = (uint32_t)i;
                }
            }
            candidate_values[threadIdx.x] = magnitude;
            candidate_rows[threadIdx.x] = row;
            lu_barrier();
            for (uint32_t width = NVK_CUBLAS_LU_THREADS / 2;
                 width != 0; width >>= 1) {
                if (threadIdx.x < width) {
                    const uint32_t other = threadIdx.x + width;
                    const double other_value = candidate_values[other];
                    const uint32_t other_row = candidate_rows[other];
                    const double own_value = candidate_values[threadIdx.x];
                    const uint32_t own_row = candidate_rows[threadIdx.x];
                    if (other_value > own_value ||
                        (other_value == own_value && other_row < own_row)) {
                        candidate_values[threadIdx.x] = other_value;
                        candidate_rows[threadIdx.x] = other_row;
                    }
                }
                lu_barrier();
            }
            if (threadIdx.x == 0)
                pivot_row = candidate_rows[0];
        } else if (threadIdx.x == 0) {
            pivot_row = k;
        }
        lu_barrier();

        if (threadIdx.x == 0 && pivot)
            pivot[k] = (int32_t)pivot_row + 1;
        if (pivot_row != k) {
            for (uint64_t column = threadIdx.x; column < p.n;
                 column += NVK_CUBLAS_LU_THREADS) {
                const uint64_t top = k + column * (uint64_t)p.lda;
                const uint64_t bottom = pivot_row + column * (uint64_t)p.lda;
                lu_swap_value(&a[top], &a[bottom]);
            }
        }
        lu_barrier();

        if (threadIdx.x == 0) {
            pivot_value = a[k + (uint64_t)k * p.lda];
            singular = lu_is_singular(pivot_value);
            if (singular && info_array[batch] == 0)
                info_array[batch] = (int32_t)(k + 1);
        }
        lu_barrier();
        if (!singular) {
            for (uint64_t row = (uint64_t)k + 1 + threadIdx.x; row < p.n;
                 row += NVK_CUBLAS_LU_THREADS)
                a[row + (uint64_t)k * p.lda] /= pivot_value;
            lu_barrier();
            const uint64_t width = p.n - k - 1;
            const uint64_t elements = width * width;
            for (uint64_t element = threadIdx.x; element < elements;
                 element += NVK_CUBLAS_LU_THREADS) {
                const uint64_t row = (uint64_t)k + 1 + element % width;
                const uint64_t column = (uint64_t)k + 1 + element / width;
                a[row + column * p.lda] -=
                    a[row + (uint64_t)k * p.lda] *
                    a[k + column * (uint64_t)p.lda];
            }
        }
        lu_barrier();
    }
}

template <typename T>
NVK_DEVICE void getrs_batched(const nvk_cublas_lu_batched_params &p) {
    if (blockDim.x != NVK_CUBLAS_LU_THREADS || p.nrhs == 0)
        return;
    const uint64_t linear = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = (uint64_t)p.batch_size * p.nrhs;
    if (linear >= total)
        return;
    const uint32_t batch = (uint32_t)(linear / p.nrhs);
    const uint32_t rhs = (uint32_t)(linear - (uint64_t)batch * p.nrhs);
    const uint64_t *a_addresses = (const uint64_t *)(uintptr_t)p.a_array;
    const uint64_t *b_addresses = (const uint64_t *)(uintptr_t)p.b_array;
    const T *a = (const T *)(uintptr_t)a_addresses[batch];
    T *b = (T *)(uintptr_t)b_addresses[batch];
    const int32_t *pivot = p.pivots
        ? (const int32_t *)(uintptr_t)p.pivots + (uint64_t)batch * p.n
        : (const int32_t *)0;
    const uint64_t column = (uint64_t)rhs * p.ldb;

    if (p.trans == 0) {
        if (pivot) {
            for (uint32_t k = 0; k < p.n; ++k) {
                const uint64_t row = (uint64_t)pivot[k] - 1;
                lu_swap_value(&b[column + k], &b[column + row]);
            }
        }
        for (uint32_t i = 0; i < p.n; ++i) {
            T sum = lu_zero<T>();
            for (uint32_t j = 0; j < i; ++j)
                sum += a[i + (uint64_t)j * p.lda] * b[column + j];
            b[column + i] -= sum;
        }
        uint32_t i = p.n;
        while (i != 0) {
            --i;
            T sum = lu_zero<T>();
            for (uint32_t j = i + 1; j < p.n; ++j)
                sum += a[i + (uint64_t)j * p.lda] * b[column + j];
            b[column + i] =
                (b[column + i] - sum) /
                lu_op_value(p.trans, a[i + (uint64_t)i * p.lda]);
        }
    } else {
        for (uint32_t i = 0; i < p.n; ++i) {
            T sum = lu_zero<T>();
            for (uint32_t j = 0; j < i; ++j)
                sum += lu_op_value(p.trans, a[j + (uint64_t)i * p.lda]) *
                       b[column + j];
            b[column + i] =
                (b[column + i] - sum) /
                lu_op_value(p.trans, a[i + (uint64_t)i * p.lda]);
        }
        uint32_t i = p.n;
        while (i != 0) {
            --i;
            T sum = lu_zero<T>();
            for (uint32_t j = i + 1; j < p.n; ++j)
                sum += lu_op_value(p.trans, a[j + (uint64_t)i * p.lda]) *
                       b[column + j];
            b[column + i] -= sum;
        }
        if (pivot) {
            uint32_t k = p.n;
            while (k != 0) {
                --k;
                const uint64_t row = (uint64_t)pivot[k] - 1;
                lu_swap_value(&b[column + k], &b[column + row]);
            }
        }
    }
}

extern "C" __global__ void
nvk_cublas_sgetrf_batched(nvk_cublas_lu_batched_params params) {
    getrf_batched<float>(params);
}
extern "C" __global__ void
nvk_cublas_dgetrf_batched(nvk_cublas_lu_batched_params params) {
    getrf_batched<double>(params);
}
extern "C" __global__ void
nvk_cublas_sgetrs_batched(nvk_cublas_lu_batched_params params) {
    getrs_batched<float>(params);
}
extern "C" __global__ void
nvk_cublas_dgetrs_batched(nvk_cublas_lu_batched_params params) {
    getrs_batched<double>(params);
}

extern "C" __global__ void
nvk_cublas_cgetrf_batched(nvk_cublas_lu_batched_params params) {
    getrf_batched<nvk_lu_c32>(params);
}
extern "C" __global__ void
nvk_cublas_zgetrf_batched(nvk_cublas_lu_batched_params params) {
    getrf_batched<nvk_lu_c64>(params);
}
extern "C" __global__ void
nvk_cublas_cgetrs_batched(nvk_cublas_lu_batched_params params) {
    getrs_batched<nvk_lu_c32>(params);
}
extern "C" __global__ void
nvk_cublas_zgetrs_batched(nvk_cublas_lu_batched_params params) {
    getrs_batched<nvk_lu_c64>(params);
}
