#include "lu_abi.h"
#include "../../include/cuComplex.h"

#define NVK_DEVICE static __attribute__((device, always_inline)) inline

NVK_DEVICE float lu_abs(float value) {
    return __builtin_fabsf(value);
}

NVK_DEVICE double lu_abs(double value) {
    return __builtin_fabs(value);
}

template <typename C>
struct lu_complex_real_type;

template <>
struct lu_complex_real_type<cuComplex> {
    typedef float type;
};

template <>
struct lu_complex_real_type<cuDoubleComplex> {
    typedef double type;
};

NVK_DEVICE float lu_complex_abs(float value) {
    return __builtin_fabsf(value);
}

NVK_DEVICE double lu_complex_abs(double value) {
    return __builtin_fabs(value);
}

template <typename C>
NVK_DEVICE C lu_complex_add(C a, C b) {
    return {a.x + b.x, a.y + b.y};
}

template <typename C>
NVK_DEVICE C lu_complex_sub(C a, C b) {
    return {a.x - b.x, a.y - b.y};
}

template <typename C>
NVK_DEVICE C lu_complex_mul(C a, C b) {
    return {a.x * b.x - a.y * b.y,
            a.x * b.y + a.y * b.x};
}

template <typename C>
NVK_DEVICE C lu_complex_conj(C a) {
    return {a.x, -a.y};
}

template <typename C>
NVK_DEVICE C lu_complex_div(C numerator, C denominator) {
    typedef typename lu_complex_real_type<C>::type T;
    C result;
    if (lu_complex_abs(denominator.x) >= lu_complex_abs(denominator.y)) {
        const T ratio = denominator.y / denominator.x;
        const T divisor = denominator.x + denominator.y * ratio;
        result.x = (numerator.x + numerator.y * ratio) / divisor;
        result.y = (numerator.y - numerator.x * ratio) / divisor;
    } else {
        const T ratio = denominator.x / denominator.y;
        const T divisor = denominator.y + denominator.x * ratio;
        result.x = (numerator.x * ratio + numerator.y) / divisor;
        result.y = (numerator.y * ratio - numerator.x) / divisor;
    }
    return result;
}

template <typename C>
NVK_DEVICE typename lu_complex_real_type<C>::type lu_complex_abs1(C value) {
    typedef typename lu_complex_real_type<C>::type T;
    return lu_complex_abs(value.x) + lu_complex_abs(value.y);
}

static_assert(sizeof(cuComplex) == 2 * sizeof(float), "complex-f32 LU storage ABI");
static_assert(sizeof(cuDoubleComplex) == 2 * sizeof(double), "complex-f64 LU storage ABI");

NVK_DEVICE void lu_barrier() {
    asm volatile("bar.sync 0;" ::: "memory");
}

NVK_DEVICE void getrf_store_pivot(const nvk_cusolver_getrf_params &p,
                                  uint32_t index, uint32_t row) {
    if (!p.pivots)
        return;
    if (p.pivot64)
        ((int64_t *)p.pivots)[index] = (int64_t)row + 1;
    else
        ((int32_t *)p.pivots)[index] = (int32_t)row + 1;
}

template <typename T>
NVK_DEVICE void getrf(const nvk_cusolver_getrf_params &p) {
    if (blockIdx.x != 0 || blockDim.x != NVK_CUSOLVER_LU_THREADS)
        return;

    if (p.m == 0) {
        if (threadIdx.x == 0)
            *((int32_t *)p.info) = (int32_t)p.n;
        return;
    }

    T *a = (T *)p.a;
    __shared__ T candidate_values[NVK_CUSOLVER_LU_THREADS];
    __shared__ uint32_t candidate_rows[NVK_CUSOLVER_LU_THREADS];
    __shared__ uint32_t pivot_row;
    __shared__ T pivot_value;
    __shared__ uint32_t singular;

    if (threadIdx.x == 0)
        *((int32_t *)p.info) = 0;
    lu_barrier();

    const uint32_t steps = p.m < p.n ? p.m : p.n;
    for (uint32_t k = 0; k < steps; ++k) {
        if (p.pivots) {
            T magnitude = T(-1);
            uint32_t row = UINT32_MAX;
            for (uint64_t i = (uint64_t)k + threadIdx.x; i < p.m;
                 i += NVK_CUSOLVER_LU_THREADS) {
                T value = lu_abs(a[i + (uint64_t)k * p.lda]);
                if (value != value)
                    value = T(0);
                if (value > magnitude ||
                    (value == magnitude && i < row)) {
                    magnitude = value;
                    row = (uint32_t)i;
                }
            }
            candidate_values[threadIdx.x] = magnitude;
            candidate_rows[threadIdx.x] = row;
            lu_barrier();

            for (uint32_t width = NVK_CUSOLVER_LU_THREADS / 2;
                 width != 0; width >>= 1) {
                if (threadIdx.x < width) {
                    const uint32_t other = threadIdx.x + width;
                    const T other_value = candidate_values[other];
                    const uint32_t other_row = candidate_rows[other];
                    const T own_value = candidate_values[threadIdx.x];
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

        if (threadIdx.x == 0)
            getrf_store_pivot(p, k, pivot_row);

        if (pivot_row != k) {
            for (uint64_t column = threadIdx.x; column < p.n;
                 column += NVK_CUSOLVER_LU_THREADS) {
                const uint64_t top = k + column * (uint64_t)p.lda;
                const uint64_t bottom = pivot_row + column * (uint64_t)p.lda;
                const T temporary = a[top];
                a[top] = a[bottom];
                a[bottom] = temporary;
            }
        }
        lu_barrier();

        if (threadIdx.x == 0) {
            pivot_value = a[k + (uint64_t)k * p.lda];
            singular = pivot_value == T(0) || pivot_value != pivot_value;
            if (singular && *((int32_t *)p.info) == 0)
                *((int32_t *)p.info) = (int32_t)(k + 1);
        }
        lu_barrier();

        if (!singular) {
            for (uint64_t row = (uint64_t)k + 1 + threadIdx.x; row < p.m;
                 row += NVK_CUSOLVER_LU_THREADS)
                a[row + (uint64_t)k * p.lda] /= pivot_value;
            lu_barrier();

            const uint64_t rows = p.m - k - 1;
            const uint64_t columns = p.n - k - 1;
            const uint64_t elements = rows * columns;
            for (uint64_t element = threadIdx.x; element < elements;
                 element += NVK_CUSOLVER_LU_THREADS) {
                const uint64_t row = (uint64_t)k + 1 + element % rows;
                const uint64_t column = (uint64_t)k + 1 + element / rows;
                a[row + column * p.lda] -=
                    a[row + (uint64_t)k * p.lda] *
                    a[k + column * (uint64_t)p.lda];
            }
        }
        lu_barrier();
        if (singular)
            break;
    }
}

template <typename C>
NVK_DEVICE void getrf_complex(const nvk_cusolver_getrf_params &p) {
    typedef typename lu_complex_real_type<C>::type T;
    if (blockIdx.x != 0 || blockDim.x != NVK_CUSOLVER_LU_THREADS)
        return;

    if (p.m == 0) {
        if (threadIdx.x == 0)
            *((int32_t *)p.info) = (int32_t)p.n;
        return;
    }

    C *a = (C *)p.a;
    __shared__ T candidate_values[NVK_CUSOLVER_LU_THREADS];
    __shared__ uint32_t candidate_rows[NVK_CUSOLVER_LU_THREADS];
    __shared__ uint32_t pivot_row;
    __shared__ C pivot_value;
    __shared__ uint32_t singular;

    if (threadIdx.x == 0)
        *((int32_t *)p.info) = 0;
    lu_barrier();

    const uint32_t steps = p.m < p.n ? p.m : p.n;
    for (uint32_t k = 0; k < steps; ++k) {
        if (p.pivots) {
            T magnitude = T(-1);
            uint32_t row = UINT32_MAX;
            for (uint64_t i = (uint64_t)k + threadIdx.x; i < p.m;
                 i += NVK_CUSOLVER_LU_THREADS) {
                const T current = lu_complex_abs1(a[i + (uint64_t)k * p.lda]);
                const T value = current != current ? T(0) : current;
                if (value > magnitude ||
                    (value == magnitude && i < row)) {
                    magnitude = value;
                    row = (uint32_t)i;
                }
            }
            candidate_values[threadIdx.x] = magnitude;
            candidate_rows[threadIdx.x] = row;
            lu_barrier();

            for (uint32_t width = NVK_CUSOLVER_LU_THREADS / 2;
                 width != 0; width >>= 1) {
                if (threadIdx.x < width) {
                    const uint32_t other = threadIdx.x + width;
                    const T other_value = candidate_values[other];
                    const uint32_t other_row = candidate_rows[other];
                    const T own_value = candidate_values[threadIdx.x];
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

        if (threadIdx.x == 0)
            getrf_store_pivot(p, k, pivot_row);

        if (pivot_row != k) {
            for (uint64_t column = threadIdx.x; column < p.n;
                 column += NVK_CUSOLVER_LU_THREADS) {
                const uint64_t top = k + column * (uint64_t)p.lda;
                const uint64_t bottom = pivot_row + column * (uint64_t)p.lda;
                const T temporary_x = a[top].x;
                const T temporary_y = a[top].y;
                a[top].x = a[bottom].x;
                a[top].y = a[bottom].y;
                a[bottom].x = temporary_x;
                a[bottom].y = temporary_y;
            }
        }
        lu_barrier();

        if (threadIdx.x == 0) {
            pivot_value = a[k + (uint64_t)k * p.lda];
            singular = (pivot_value.x == T(0) && pivot_value.y == T(0)) ||
                       pivot_value.x != pivot_value.x ||
                       pivot_value.y != pivot_value.y;
            if (singular && *((int32_t *)p.info) == 0)
                *((int32_t *)p.info) = (int32_t)(k + 1);
        }
        lu_barrier();

        if (!singular) {
            for (uint64_t row = (uint64_t)k + 1 + threadIdx.x; row < p.m;
                 row += NVK_CUSOLVER_LU_THREADS) {
                const uint64_t index = row + (uint64_t)k * p.lda;
                a[index] = lu_complex_div(a[index], pivot_value);
            }
            lu_barrier();

            const uint64_t rows = p.m - k - 1;
            const uint64_t columns = p.n - k - 1;
            const uint64_t elements = rows * columns;
            for (uint64_t element = threadIdx.x; element < elements;
                 element += NVK_CUSOLVER_LU_THREADS) {
                const uint64_t row = (uint64_t)k + 1 + element % rows;
                const uint64_t column = (uint64_t)k + 1 + element / rows;
                const uint64_t index = row + column * p.lda;
                const C product = lu_complex_mul(
                    a[row + (uint64_t)k * p.lda],
                    a[k + column * (uint64_t)p.lda]);
                a[index] = lu_complex_sub(a[index], product);
            }
        }
        lu_barrier();
        if (singular)
            break;
    }
}

template <typename T>
NVK_DEVICE int32_t getrs_validate(const nvk_cusolver_getrs_params &p) {
    if (p.pivots) {
        for (uint32_t k = 0; k < p.n; ++k) {
            const uint64_t pivot = p.pivot64
                ? (uint64_t)((const int64_t *)p.pivots)[k]
                : (uint64_t)((const int32_t *)p.pivots)[k];
            if (pivot < (uint64_t)k + 1 || pivot > p.n)
                return p.pivot64 ? -8 : -6;
        }
    }
    const T *a = (const T *)p.a;
    for (uint32_t k = 0; k < p.n; ++k) {
        const T diagonal = a[k + (uint64_t)k * p.lda];
        if (diagonal == T(0) || diagonal != diagonal)
            return (int32_t)(k + 1);
    }
    return 0;
}

template <typename T>
NVK_DEVICE void getrs(const nvk_cusolver_getrs_params &p) {
    if (blockDim.x != NVK_CUSOLVER_LU_THREADS)
        return;

    const uint32_t lane = threadIdx.x;
    const uint64_t rhs = (uint64_t)blockIdx.x *
                         NVK_CUSOLVER_LU_THREADS + lane;
    __shared__ int32_t validation;
    if (lane == 0)
        validation = (p.n == 0 || p.nrhs == 0) ? 0 : getrs_validate<T>(p);
    lu_barrier();

    if (validation != 0) {
        if (blockIdx.x == 0 && lane == 0)
            *((int32_t *)p.info) = validation;
        return;
    }
    if (blockIdx.x == 0 && lane == 0)
        *((int32_t *)p.info) = 0;
    if (rhs >= p.nrhs || p.n == 0)
        return;

    const T *a = (const T *)p.a;
    T *b = (T *)p.b;
    const uint64_t column = rhs * p.ldb;

    if (!p.transpose) {
        if (p.pivots) {
            for (uint32_t k = 0; k < p.n; ++k) {
                const uint64_t pivot = p.pivot64
                    ? (uint64_t)((const int64_t *)p.pivots)[k] - 1
                    : (uint64_t)((const int32_t *)p.pivots)[k] - 1;
                const T temporary = b[column + k];
                b[column + k] = b[column + pivot];
                b[column + pivot] = temporary;
            }
        }
        for (uint32_t i = 0; i < p.n; ++i) {
            T sum = T(0);
            for (uint32_t j = 0; j < i; ++j)
                sum += a[i + (uint64_t)j * p.lda] * b[column + j];
            b[column + i] -= sum;
        }
        uint32_t i = p.n;
        while (i != 0) {
            --i;
            T sum = T(0);
            for (uint32_t j = i + 1; j < p.n; ++j)
                sum += a[i + (uint64_t)j * p.lda] * b[column + j];
            b[column + i] =
                (b[column + i] - sum) / a[i + (uint64_t)i * p.lda];
        }
    } else {
        for (uint32_t i = 0; i < p.n; ++i) {
            T sum = T(0);
            for (uint32_t j = 0; j < i; ++j)
                sum += a[j + (uint64_t)i * p.lda] * b[column + j];
            b[column + i] =
                (b[column + i] - sum) / a[i + (uint64_t)i * p.lda];
        }
        uint32_t i = p.n;
        while (i != 0) {
            --i;
            T sum = T(0);
            for (uint32_t j = i + 1; j < p.n; ++j)
                sum += a[j + (uint64_t)i * p.lda] * b[column + j];
            b[column + i] -= sum;
        }
        if (p.pivots) {
            uint32_t k = p.n;
            while (k != 0) {
                --k;
                const uint64_t pivot = p.pivot64
                    ? (uint64_t)((const int64_t *)p.pivots)[k] - 1
                    : (uint64_t)((const int32_t *)p.pivots)[k] - 1;
                const T temporary = b[column + k];
                b[column + k] = b[column + pivot];
                b[column + pivot] = temporary;
            }
        }
    }
}

template <typename C>
NVK_DEVICE int32_t getrs_validate_complex(const nvk_cusolver_getrs_params &p) {
    typedef typename lu_complex_real_type<C>::type T;
    if (p.pivots) {
        for (uint32_t k = 0; k < p.n; ++k) {
            const uint64_t pivot = p.pivot64
                ? (uint64_t)((const int64_t *)p.pivots)[k]
                : (uint64_t)((const int32_t *)p.pivots)[k];
            if (pivot < (uint64_t)k + 1 || pivot > p.n)
                return p.pivot64 ? -8 : -6;
        }
    }
    const C *a = (const C *)p.a;
    for (uint32_t k = 0; k < p.n; ++k) {
        const C diagonal = a[k + (uint64_t)k * p.lda];
        if ((diagonal.x == T(0) && diagonal.y == T(0)) ||
            diagonal.x != diagonal.x || diagonal.y != diagonal.y)
            return (int32_t)(k + 1);
    }
    return 0;
}

template <typename C>
NVK_DEVICE void getrs_complex(const nvk_cusolver_getrs_params &p) {
    if (blockDim.x != NVK_CUSOLVER_LU_THREADS)
        return;

    const uint32_t lane = threadIdx.x;
    const uint64_t rhs = (uint64_t)blockIdx.x *
                         NVK_CUSOLVER_LU_THREADS + lane;
    __shared__ int32_t validation;
    if (lane == 0)
        validation = (p.n == 0 || p.nrhs == 0)
            ? 0 : getrs_validate_complex<C>(p);
    lu_barrier();

    if (validation != 0) {
        if (blockIdx.x == 0 && lane == 0)
            *((int32_t *)p.info) = validation;
        return;
    }
    if (blockIdx.x == 0 && lane == 0)
        *((int32_t *)p.info) = 0;
    if (rhs >= p.nrhs || p.n == 0)
        return;

    const C *a = (const C *)p.a;
    C *b = (C *)p.b;
    const uint64_t column = rhs * p.ldb;
    const bool transpose = p.transpose != 0;
    const bool conjugate_transpose = p.transpose == 2;

    if (!transpose) {
        if (p.pivots) {
            for (uint32_t k = 0; k < p.n; ++k) {
                const uint64_t pivot = p.pivot64
                    ? (uint64_t)((const int64_t *)p.pivots)[k] - 1
                    : (uint64_t)((const int32_t *)p.pivots)[k] - 1;
                typedef typename lu_complex_real_type<C>::type T;
                const T temporary_x = b[column + k].x;
                const T temporary_y = b[column + k].y;
                b[column + k].x = b[column + pivot].x;
                b[column + k].y = b[column + pivot].y;
                b[column + pivot].x = temporary_x;
                b[column + pivot].y = temporary_y;
            }
        }
        for (uint32_t i = 0; i < p.n; ++i) {
            C sum = {0, 0};
            for (uint32_t j = 0; j < i; ++j)
                sum = lu_complex_add(sum,
                    lu_complex_mul(a[i + (uint64_t)j * p.lda], b[column + j]));
            b[column + i] = lu_complex_sub(b[column + i], sum);
        }
        uint32_t i = p.n;
        while (i != 0) {
            --i;
            C sum = {0, 0};
            for (uint32_t j = i + 1; j < p.n; ++j)
                sum = lu_complex_add(sum,
                    lu_complex_mul(a[i + (uint64_t)j * p.lda], b[column + j]));
            b[column + i] = lu_complex_div(
                lu_complex_sub(b[column + i], sum),
                a[i + (uint64_t)i * p.lda]);
        }
    } else {
        for (uint32_t i = 0; i < p.n; ++i) {
            C sum = {0, 0};
            for (uint32_t j = 0; j < i; ++j) {
                C value = a[j + (uint64_t)i * p.lda];
                if (conjugate_transpose)
                    value = lu_complex_conj(value);
                sum = lu_complex_add(sum,
                    lu_complex_mul(value, b[column + j]));
            }
            C diagonal = a[i + (uint64_t)i * p.lda];
            if (conjugate_transpose)
                diagonal = lu_complex_conj(diagonal);
            b[column + i] = lu_complex_div(
                lu_complex_sub(b[column + i], sum), diagonal);
        }
        uint32_t i = p.n;
        while (i != 0) {
            --i;
            C sum = {0, 0};
            for (uint32_t j = i + 1; j < p.n; ++j) {
                C value = a[j + (uint64_t)i * p.lda];
                if (conjugate_transpose)
                    value = lu_complex_conj(value);
                sum = lu_complex_add(sum,
                    lu_complex_mul(value, b[column + j]));
            }
            b[column + i] = lu_complex_sub(b[column + i], sum);
        }
        if (p.pivots) {
            uint32_t k = p.n;
            while (k != 0) {
                --k;
                const uint64_t pivot = p.pivot64
                    ? (uint64_t)((const int64_t *)p.pivots)[k] - 1
                    : (uint64_t)((const int32_t *)p.pivots)[k] - 1;
                typedef typename lu_complex_real_type<C>::type T;
                const T temporary_x = b[column + k].x;
                const T temporary_y = b[column + k].y;
                b[column + k].x = b[column + pivot].x;
                b[column + k].y = b[column + pivot].y;
                b[column + pivot].x = temporary_x;
                b[column + pivot].y = temporary_y;
            }
        }
    }
}

extern "C" __global__ void nvk_cusolver_sgetrf(
    nvk_cusolver_getrf_params params) {
    getrf<float>(params);
}

extern "C" __global__ void nvk_cusolver_dgetrf(
    nvk_cusolver_getrf_params params) {
    getrf<double>(params);
}

extern "C" __global__ void nvk_cusolver_sgetrs(
    nvk_cusolver_getrs_params params) {
    getrs<float>(params);
}

extern "C" __global__ void nvk_cusolver_dgetrs(
    nvk_cusolver_getrs_params params) {
    getrs<double>(params);
}

extern "C" __global__ void nvk_cusolver_cgetrf(
    nvk_cusolver_getrf_params params) {
    getrf_complex<cuComplex>(params);
}

extern "C" __global__ void nvk_cusolver_zgetrf(
    nvk_cusolver_getrf_params params) {
    getrf_complex<cuDoubleComplex>(params);
}

extern "C" __global__ void nvk_cusolver_cgetrs(
    nvk_cusolver_getrs_params params) {
    getrs_complex<cuComplex>(params);
}

extern "C" __global__ void nvk_cusolver_zgetrs(
    nvk_cusolver_getrs_params params) {
    getrs_complex<cuDoubleComplex>(params);
}
