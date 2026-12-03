#include "sytrs_abi.h"
#include "../../include/cuComplex.h"

#define NVK_DEVICE static __attribute__((device, always_inline)) inline

template <typename T> struct sytrs_traits;

typedef float sytrs_complex32 __attribute__((ext_vector_type(2)));
typedef double sytrs_complex64 __attribute__((ext_vector_type(2)));

template <> struct sytrs_traits<float> {
    NVK_DEVICE float zero() { return 0.0f; }
    NVK_DEVICE float one() { return 1.0f; }
    NVK_DEVICE float add(float a, float b) { return a + b; }
    NVK_DEVICE float sub(float a, float b) { return a - b; }
    NVK_DEVICE float mul(float a, float b) { return a * b; }
    NVK_DEVICE float div(float a, float b) { return a / b; }
};

template <> struct sytrs_traits<double> {
    NVK_DEVICE double zero() { return 0.0; }
    NVK_DEVICE double one() { return 1.0; }
    NVK_DEVICE double add(double a, double b) { return a + b; }
    NVK_DEVICE double sub(double a, double b) { return a - b; }
    NVK_DEVICE double mul(double a, double b) { return a * b; }
    NVK_DEVICE double div(double a, double b) { return a / b; }
};

template <> struct sytrs_traits<sytrs_complex32> {
    NVK_DEVICE sytrs_complex32 zero() { return {0.0f, 0.0f}; }
    NVK_DEVICE sytrs_complex32 one() { return {1.0f, 0.0f}; }
    NVK_DEVICE sytrs_complex32 add(sytrs_complex32 a, sytrs_complex32 b) {
        return {a[0] + b[0], a[1] + b[1]};
    }
    NVK_DEVICE sytrs_complex32 sub(sytrs_complex32 a, sytrs_complex32 b) {
        return {a[0] - b[0], a[1] - b[1]};
    }
    NVK_DEVICE sytrs_complex32 mul(sytrs_complex32 a, sytrs_complex32 b) {
        return {a[0] * b[0] - a[1] * b[1],
                a[0] * b[1] + a[1] * b[0]};
    }
    NVK_DEVICE sytrs_complex32 div(sytrs_complex32 a, sytrs_complex32 b) {
        const float ar = __builtin_fabsf(b[0]);
        const float ai = __builtin_fabsf(b[1]);
        if (ar >= ai) {
            const float ratio = b[1] / b[0];
            const float denominator = b[0] + b[1] * ratio;
            return {(a[0] + a[1] * ratio) / denominator,
                    (a[1] - a[0] * ratio) / denominator};
        }
        const float ratio = b[0] / b[1];
        const float denominator = b[1] + b[0] * ratio;
        return {(a[0] * ratio + a[1]) / denominator,
                (a[1] * ratio - a[0]) / denominator};
    }
};

template <> struct sytrs_traits<sytrs_complex64> {
    NVK_DEVICE sytrs_complex64 zero() { return {0.0, 0.0}; }
    NVK_DEVICE sytrs_complex64 one() { return {1.0, 0.0}; }
    NVK_DEVICE sytrs_complex64 add(sytrs_complex64 a, sytrs_complex64 b) {
        return {a[0] + b[0], a[1] + b[1]};
    }
    NVK_DEVICE sytrs_complex64 sub(sytrs_complex64 a, sytrs_complex64 b) {
        return {a[0] - b[0], a[1] - b[1]};
    }
    NVK_DEVICE sytrs_complex64 mul(sytrs_complex64 a, sytrs_complex64 b) {
        return {a[0] * b[0] - a[1] * b[1],
                a[0] * b[1] + a[1] * b[0]};
    }
    NVK_DEVICE sytrs_complex64 div(sytrs_complex64 a, sytrs_complex64 b) {
        const double ar = __builtin_fabs(b[0]);
        const double ai = __builtin_fabs(b[1]);
        if (ar >= ai) {
            const double ratio = b[1] / b[0];
            const double denominator = b[0] + b[1] * ratio;
            return {(a[0] + a[1] * ratio) / denominator,
                    (a[1] - a[0] * ratio) / denominator};
        }
        const double ratio = b[0] / b[1];
        const double denominator = b[1] + b[0] * ratio;
        return {(a[0] * ratio + a[1]) / denominator,
                (a[1] * ratio - a[0]) / denominator};
    }
};

NVK_DEVICE int64_t sytrs_pivot(const nvk_cusolver_sytrs_params &p, uint32_t k) {
    return p.ipiv ? ((const int64_t *)p.ipiv)[k] : (int64_t)k + 1;
}

NVK_DEVICE bool sytrs_pivots_valid(const nvk_cusolver_sytrs_params &p) {
    if (!p.ipiv)
        return true;
    const int64_t n = p.n;
    if (!p.upper) {
        for (uint32_t k = 0; k < p.n;) {
            const int64_t pivot = sytrs_pivot(p, k);
            if (pivot > 0) {
                if (pivot < (int64_t)k + 1 || pivot > n)
                    return false;
                ++k;
            } else {
                if (pivot < -n || k + 1 >= p.n ||
                    sytrs_pivot(p, k + 1) != pivot ||
                    -pivot < (int64_t)k + 2)
                    return false;
                k += 2;
            }
        }
    } else {
        for (int64_t k = (int64_t)p.n - 1; k >= 0;) {
            const int64_t pivot = sytrs_pivot(p, (uint32_t)k);
            if (pivot > 0) {
                if (pivot > k + 1)
                    return false;
                --k;
            } else {
                if (pivot < -n || k == 0 ||
                    sytrs_pivot(p, (uint32_t)(k - 1)) != pivot ||
                    -pivot > k)
                    return false;
                k -= 2;
            }
        }
    }
    return true;
}

template <typename T>
NVK_DEVICE void sytrs_swap(T *b, uint32_t left, uint32_t right) {
    const T temporary = b[left];
    b[left] = b[right];
    b[right] = temporary;
}

template <typename T>
NVK_DEVICE void sytrs_solve_2x2(const T *a, uint32_t lda, uint32_t k,
                                bool upper, T *b) {
    typedef sytrs_traits<T> ops;
    const uint32_t first = upper ? k - 1 : k;
    const uint32_t second = first + 1;
    const T off_diagonal = upper
        ? a[first + (uint64_t)second * lda]
        : a[second + (uint64_t)first * lda];
    const T diagonal_first = a[first + (uint64_t)first * lda];
    const T diagonal_second = a[second + (uint64_t)second * lda];
    const T a11 = ops::div(diagonal_first, off_diagonal);
    const T a22 = ops::div(diagonal_second, off_diagonal);
    const T denominator = ops::sub(ops::mul(a11, a22), ops::one());
    const T b1 = ops::div(b[first], off_diagonal);
    const T b2 = ops::div(b[second], off_diagonal);
    b[first] = ops::div(ops::sub(ops::mul(a22, b1), b2), denominator);
    b[second] = ops::div(ops::sub(ops::mul(a11, b2), b1), denominator);
}

template <typename T>
NVK_DEVICE bool sytrs_solve_rhs(const nvk_cusolver_sytrs_params &p,
                                uint32_t rhs) {
    typedef sytrs_traits<T> ops;
    const T *a = (const T *)p.a;
    T *b = (T *)(uintptr_t)p.b + (uint64_t)rhs * p.ldb;
    const int64_t n = p.n;
    if (!sytrs_pivots_valid(p))
        return false;

    if (!p.upper) {
        for (uint32_t k = 0; k < p.n;) {
            const int64_t pivot = sytrs_pivot(p, k);
            if (pivot > 0) {
                const uint32_t kp = (uint32_t)(pivot - 1);
                sytrs_swap(b, k, kp);
                const T bk = b[k];
                for (uint32_t i = k + 1; i < p.n; ++i) {
                    const T factor = a[i + (uint64_t)k * p.lda];
                    b[i] = ops::sub(b[i], ops::mul(factor, bk));
                }
                b[k] = ops::div(b[k], a[k + (uint64_t)k * p.lda]);
                ++k;
            } else {
                const uint32_t kp = (uint32_t)(-pivot - 1);
                sytrs_swap(b, k + 1, kp);
                const T b1 = b[k];
                const T b2 = b[k + 1];
                for (uint32_t i = k + 2; i < p.n; ++i) {
                    const T first = a[i + (uint64_t)k * p.lda];
                    const T second = a[i + (uint64_t)(k + 1) * p.lda];
                    b[i] = ops::sub(b[i], ops::add(ops::mul(first, b1),
                                                   ops::mul(second, b2)));
                }
                sytrs_solve_2x2(a, p.lda, k, false, b);
                k += 2;
            }
        }
        for (int64_t k = n - 1; k >= 0;) {
            const int64_t pivot = sytrs_pivot(p, (uint32_t)k);
            if (pivot > 0) {
                T correction = ops::zero();
                for (uint32_t i = (uint32_t)k + 1; i < p.n; ++i)
                    correction = ops::add(correction,
                        ops::mul(a[i + (uint64_t)k * p.lda], b[i]));
                b[k] = ops::sub(b[k], correction);
                sytrs_swap(b, (uint32_t)k, (uint32_t)(pivot - 1));
                --k;
            } else {
                T correction_first = ops::zero();
                T correction_second = ops::zero();
                for (uint32_t i = (uint32_t)k + 1; i < p.n; ++i) {
                    correction_first = ops::add(correction_first,
                        ops::mul(a[i + (uint64_t)(k - 1) * p.lda], b[i]));
                    correction_second = ops::add(correction_second,
                        ops::mul(a[i + (uint64_t)k * p.lda], b[i]));
                }
                b[k - 1] = ops::sub(b[k - 1], correction_first);
                b[k] = ops::sub(b[k], correction_second);
                sytrs_swap(b, (uint32_t)k, (uint32_t)(-pivot - 1));
                k -= 2;
            }
        }
    } else {
        for (int64_t k = n - 1; k >= 0;) {
            const int64_t pivot = sytrs_pivot(p, (uint32_t)k);
            if (pivot > 0) {
                sytrs_swap(b, (uint32_t)k, (uint32_t)(pivot - 1));
                const T bk = b[k];
                for (uint32_t i = 0; i < (uint32_t)k; ++i) {
                    const T factor = a[i + (uint64_t)k * p.lda];
                    b[i] = ops::sub(b[i], ops::mul(factor, bk));
                }
                b[k] = ops::div(b[k], a[k + (uint64_t)k * p.lda]);
                --k;
            } else {
                const uint32_t first = (uint32_t)k - 1;
                const uint32_t kp = (uint32_t)(-pivot - 1);
                sytrs_swap(b, first, kp);
                const T b1 = b[first];
                const T b2 = b[k];
                for (uint32_t i = 0; i < first; ++i) {
                    const T factor_first = a[i + (uint64_t)first * p.lda];
                    const T factor_second = a[i + (uint64_t)k * p.lda];
                    b[i] = ops::sub(b[i], ops::add(ops::mul(factor_first, b1),
                                                   ops::mul(factor_second, b2)));
                }
                sytrs_solve_2x2(a, p.lda, (uint32_t)k, true, b);
                k -= 2;
            }
        }
        for (uint32_t k = 0; k < p.n;) {
            const int64_t pivot = sytrs_pivot(p, k);
            if (pivot > 0) {
                T correction = ops::zero();
                for (uint32_t i = 0; i < k; ++i)
                    correction = ops::add(correction,
                        ops::mul(a[i + (uint64_t)k * p.lda], b[i]));
                b[k] = ops::sub(b[k], correction);
                sytrs_swap(b, k, (uint32_t)(pivot - 1));
                ++k;
            } else {
                T correction_first = ops::zero();
                T correction_second = ops::zero();
                for (uint32_t i = 0; i < k; ++i) {
                    correction_first = ops::add(correction_first,
                        ops::mul(a[i + (uint64_t)k * p.lda], b[i]));
                    correction_second = ops::add(correction_second,
                        ops::mul(a[i + (uint64_t)(k + 1) * p.lda], b[i]));
                }
                b[k] = ops::sub(b[k], correction_first);
                b[k + 1] = ops::sub(b[k + 1], correction_second);
                sytrs_swap(b, k, (uint32_t)(-pivot - 1));
                k += 2;
            }
        }
    }
    return true;
}

template <typename T>
NVK_DEVICE void sytrs_kernel(const nvk_cusolver_sytrs_params &p) {
    if (blockIdx.x == 0 && threadIdx.x == 0)
        *((int32_t *)p.info) = 0;
    const uint32_t rhs = blockIdx.x * blockDim.x + threadIdx.x;
    if (rhs >= p.nrhs)
        return;
    if (!sytrs_solve_rhs<T>(p, rhs) && blockIdx.x == 0 && threadIdx.x == 0)
        *((int32_t *)p.info) = -7;
}

extern "C" __global__ void nvk_cusolver_ssytrs(nvk_cusolver_sytrs_params params) {
    sytrs_kernel<float>(params);
}

extern "C" __global__ void nvk_cusolver_dsytrs(nvk_cusolver_sytrs_params params) {
    sytrs_kernel<double>(params);
}

extern "C" __global__ void nvk_cusolver_csytrs(nvk_cusolver_sytrs_params params) {
    sytrs_kernel<sytrs_complex32>(params);
}

extern "C" __global__ void nvk_cusolver_zsytrs(nvk_cusolver_sytrs_params params) {
    sytrs_kernel<sytrs_complex64>(params);
}
