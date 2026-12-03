#include "sytrf_abi.h"

#ifndef NVK_DEVICE
#define NVK_DEVICE static __attribute__((device, always_inline)) inline
#endif

typedef float sytrf_complex32 __attribute__((ext_vector_type(2)));
typedef double sytrf_complex64 __attribute__((ext_vector_type(2)));

template <typename T> struct sytrf_ops;

template <> struct sytrf_ops<float> {
    typedef float real_type;
    NVK_DEVICE float zero() { return 0.0f; }
    NVK_DEVICE float one() { return 1.0f; }
    NVK_DEVICE float add(float a, float b) { return a + b; }
    NVK_DEVICE float sub(float a, float b) { return a - b; }
    NVK_DEVICE float mul(float a, float b) { return a * b; }
    NVK_DEVICE float div(float a, float b) { return a / b; }
    NVK_DEVICE float abs1(float a) { return __builtin_fabsf(a); }
    NVK_DEVICE bool is_zero(float a) { return a == 0.0f; }
    NVK_DEVICE bool is_nan(float a) { return __builtin_isnan(a); }
};

template <> struct sytrf_ops<double> {
    typedef double real_type;
    NVK_DEVICE double zero() { return 0.0; }
    NVK_DEVICE double one() { return 1.0; }
    NVK_DEVICE double add(double a, double b) { return a + b; }
    NVK_DEVICE double sub(double a, double b) { return a - b; }
    NVK_DEVICE double mul(double a, double b) { return a * b; }
    NVK_DEVICE double div(double a, double b) { return a / b; }
    NVK_DEVICE double abs1(double a) { return __builtin_fabs(a); }
    NVK_DEVICE bool is_zero(double a) { return a == 0.0; }
    NVK_DEVICE bool is_nan(double a) { return __builtin_isnan(a); }
};

template <> struct sytrf_ops<sytrf_complex32> {
    typedef float real_type;
    NVK_DEVICE sytrf_complex32 zero() { return {0.0f, 0.0f}; }
    NVK_DEVICE sytrf_complex32 one() { return {1.0f, 0.0f}; }
    NVK_DEVICE sytrf_complex32 add(sytrf_complex32 a, sytrf_complex32 b) {
        return {a[0] + b[0], a[1] + b[1]};
    }
    NVK_DEVICE sytrf_complex32 sub(sytrf_complex32 a, sytrf_complex32 b) {
        return {a[0] - b[0], a[1] - b[1]};
    }
    NVK_DEVICE sytrf_complex32 mul(sytrf_complex32 a, sytrf_complex32 b) {
        return {a[0] * b[0] - a[1] * b[1],
                a[0] * b[1] + a[1] * b[0]};
    }
    NVK_DEVICE sytrf_complex32 div(sytrf_complex32 a, sytrf_complex32 b) {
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
    NVK_DEVICE float abs1(sytrf_complex32 a) {
        return __builtin_fabsf(a[0]) + __builtin_fabsf(a[1]);
    }
    NVK_DEVICE bool is_zero(sytrf_complex32 a) {
        return a[0] == 0.0f && a[1] == 0.0f;
    }
    NVK_DEVICE bool is_nan(sytrf_complex32 a) {
        return __builtin_isnan(a[0]) || __builtin_isnan(a[1]);
    }
};

template <> struct sytrf_ops<sytrf_complex64> {
    typedef double real_type;
    NVK_DEVICE sytrf_complex64 zero() { return {0.0, 0.0}; }
    NVK_DEVICE sytrf_complex64 one() { return {1.0, 0.0}; }
    NVK_DEVICE sytrf_complex64 add(sytrf_complex64 a, sytrf_complex64 b) {
        return {a[0] + b[0], a[1] + b[1]};
    }
    NVK_DEVICE sytrf_complex64 sub(sytrf_complex64 a, sytrf_complex64 b) {
        return {a[0] - b[0], a[1] - b[1]};
    }
    NVK_DEVICE sytrf_complex64 mul(sytrf_complex64 a, sytrf_complex64 b) {
        return {a[0] * b[0] - a[1] * b[1],
                a[0] * b[1] + a[1] * b[0]};
    }
    NVK_DEVICE sytrf_complex64 div(sytrf_complex64 a, sytrf_complex64 b) {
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
    NVK_DEVICE double abs1(sytrf_complex64 a) {
        return __builtin_fabs(a[0]) + __builtin_fabs(a[1]);
    }
    NVK_DEVICE bool is_zero(sytrf_complex64 a) {
        return a[0] == 0.0 && a[1] == 0.0;
    }
    NVK_DEVICE bool is_nan(sytrf_complex64 a) {
        return __builtin_isnan(a[0]) || __builtin_isnan(a[1]);
    }
};

template <typename T>
NVK_DEVICE T *sytrf_matrix(const nvk_cusolver_sytrf_params &p) {
    return (T *)(uintptr_t)p.a;
}

template <typename T>
NVK_DEVICE void sytrf_swap_lower(T *a, uint32_t lda, uint32_t n,
                                 uint32_t k, uint32_t step, uint32_t kp) {
    const uint32_t kk = k + step - 1;
    for (uint32_t row = kp + 1; row < n; ++row) {
        const uint64_t left = row + (uint64_t)kk * lda;
        const uint64_t right = row + (uint64_t)kp * lda;
        const T temporary = a[left];
        a[left] = a[right];
        a[right] = temporary;
    }
    for (uint32_t row = kk + 1; row < kp; ++row) {
        const uint64_t left = row + (uint64_t)kk * lda;
        const uint64_t right = kp + (uint64_t)row * lda;
        const T temporary = a[left];
        a[left] = a[right];
        a[right] = temporary;
    }
    const uint64_t kk_diag = kk + (uint64_t)kk * lda;
    const uint64_t kp_diag = kp + (uint64_t)kp * lda;
    const T diagonal = a[kk_diag];
    a[kk_diag] = a[kp_diag];
    a[kp_diag] = diagonal;
    if (step == 2) {
        const uint64_t block = (k + 1) + (uint64_t)k * lda;
        const uint64_t other = kp + (uint64_t)k * lda;
        const T value = a[block];
        a[block] = a[other];
        a[other] = value;
    }
}

template <typename T>
NVK_DEVICE void sytrf_swap_upper(T *a, uint32_t lda, uint32_t k,
                                 uint32_t step, uint32_t kp) {
    const uint32_t kk = k - step + 1;
    for (uint32_t row = 0; row < kp; ++row) {
        const uint64_t left = row + (uint64_t)kk * lda;
        const uint64_t right = row + (uint64_t)kp * lda;
        const T temporary = a[left];
        a[left] = a[right];
        a[right] = temporary;
    }
    for (uint32_t col = kp + 1; col < kk; ++col) {
        const uint64_t left = kp + (uint64_t)col * lda;
        const uint64_t right = col + (uint64_t)kk * lda;
        const T temporary = a[left];
        a[left] = a[right];
        a[right] = temporary;
    }
    const uint64_t kk_diag = kk + (uint64_t)kk * lda;
    const uint64_t kp_diag = kp + (uint64_t)kp * lda;
    const T diagonal = a[kk_diag];
    a[kk_diag] = a[kp_diag];
    a[kp_diag] = diagonal;
    if (step == 2) {
        const uint64_t block = (k - 1) + (uint64_t)k * lda;
        const uint64_t other = kp + (uint64_t)k * lda;
        const T value = a[block];
        a[block] = a[other];
        a[other] = value;
    }
}

template <typename T>
NVK_DEVICE int sytrf_no_pivot(const nvk_cusolver_sytrf_params &p) {
    typedef sytrf_ops<T> ops;
    T *a = sytrf_matrix<T>(p);
    const uint32_t n = p.n;
    const uint32_t lda = p.lda;
    if (!p.upper) {
        for (uint32_t k = 0; k < n; ++k) {
            const uint64_t diagonal = k + (uint64_t)k * lda;
            const T d = a[diagonal];
            if (ops::is_zero(d))
                return (int)k + 1;
            for (uint32_t row = k + 1; row < n; ++row) {
                const uint64_t at = row + (uint64_t)k * lda;
                a[at] = ops::div(a[at], d);
            }
            for (uint32_t col = k + 1; col < n; ++col) {
                const T lc = a[col + (uint64_t)k * lda];
                for (uint32_t row = col; row < n; ++row) {
                    const uint64_t at = row + (uint64_t)col * lda;
                    const T lr = a[row + (uint64_t)k * lda];
                    a[at] = ops::sub(a[at], ops::mul(ops::mul(lr, d), lc));
                }
            }
        }
    } else {
        for (int64_t kk = (int64_t)n - 1; kk >= 0; --kk) {
            const uint32_t k = (uint32_t)kk;
            const uint64_t diagonal = k + (uint64_t)k * lda;
            const T d = a[diagonal];
            if (ops::is_zero(d))
                return (int)k + 1;
            for (uint32_t row = 0; row < k; ++row) {
                const uint64_t at = row + (uint64_t)k * lda;
                a[at] = ops::div(a[at], d);
            }
            for (uint32_t col = 0; col < k; ++col) {
                const T uc = a[col + (uint64_t)k * lda];
                for (uint32_t row = 0; row <= col; ++row) {
                    const uint64_t at = row + (uint64_t)col * lda;
                    const T ur = a[row + (uint64_t)k * lda];
                    a[at] = ops::sub(a[at], ops::mul(ops::mul(ur, d), uc));
                }
            }
        }
    }
    return 0;
}

template <typename T>
NVK_DEVICE int sytrf_lower(const nvk_cusolver_sytrf_params &p) {
    typedef sytrf_ops<T> ops;
    typedef typename ops::real_type real_type;
    const real_type alpha = (real_type)0.640388203202207605127404738655;
    T *a = sytrf_matrix<T>(p);
    int32_t *ipiv = (int32_t *)(uintptr_t)p.ipiv;
    const uint32_t n = p.n;
    const uint32_t lda = p.lda;
    int info = 0;
    for (uint32_t k = 0; k < n;) {
        const T diagonal = a[k + (uint64_t)k * lda];
        const real_type absakk = ops::abs1(diagonal);
        uint32_t imax = k;
        real_type colmax = 0.0;
        if (k + 1 < n) {
            imax = k + 1;
            colmax = ops::abs1(a[imax + (uint64_t)k * lda]);
            for (uint32_t row = k + 2; row < n; ++row) {
                const real_type value = ops::abs1(a[row + (uint64_t)k * lda]);
                if (value > colmax) { colmax = value; imax = row; }
            }
        }

        uint32_t kp = k;
        uint32_t step = 1;
        bool update = true;
        if ((absakk > colmax ? absakk : colmax) == 0.0f ||
            ops::is_nan(diagonal)) {
            if (!info) info = (int)k + 1;
            update = false;
        } else if (!(absakk >= alpha * colmax)) {
            real_type rowmax = 0.0;
            for (uint32_t col = k; col < imax; ++col) {
                const real_type value = ops::abs1(a[imax + (uint64_t)col * lda]);
                if (value > rowmax) rowmax = value;
            }
            for (uint32_t row = imax + 1; row < n; ++row) {
                const real_type value = ops::abs1(a[row + (uint64_t)imax * lda]);
                if (value > rowmax) rowmax = value;
            }
            const real_type absaimax = ops::abs1(a[imax + (uint64_t)imax * lda]);
            if (absakk >= alpha * colmax * (colmax / rowmax)) {
                kp = k;
            } else if (absaimax >= alpha * rowmax) {
                kp = imax;
            } else {
                kp = imax;
                step = 2;
            }
        }

        if (update) {
            const uint32_t kk = k + step - 1;
            if (kp != kk)
                sytrf_swap_lower(a, lda, n, k, step, kp);
            if (step == 1) {
                if (k + 1 < n) {
                    const T r1 = ops::div(ops::one(), a[k + (uint64_t)k * lda]);
                    for (uint32_t col = k + 1; col < n; ++col) {
                        const T wc = a[col + (uint64_t)k * lda];
                        for (uint32_t row = col; row < n; ++row) {
                            const T wr = a[row + (uint64_t)k * lda];
                            const uint64_t at = row + (uint64_t)col * lda;
                            a[at] = ops::sub(a[at],
                                ops::mul(ops::mul(wr, r1), wc));
                        }
                    }
                    for (uint32_t row = k + 1; row < n; ++row) {
                        const uint64_t at = row + (uint64_t)k * lda;
                        a[at] = ops::mul(a[at], r1);
                    }
                }
            } else if (k + 2 < n) {
                const T d21 = a[k + 1 + (uint64_t)k * lda];
                const T d11 = ops::div(a[k + 1 + (uint64_t)(k + 1) * lda], d21);
                const T d22 = ops::div(a[k + (uint64_t)k * lda], d21);
                const T t = ops::div(ops::one(),
                    ops::sub(ops::mul(d11, d22), ops::one()));
                const T scale = ops::div(t, d21);
                for (uint32_t col = k + 2; col < n; ++col) {
                    const T ak0 = a[col + (uint64_t)k * lda];
                    const T ak1 = a[col + (uint64_t)(k + 1) * lda];
                    const T wk = ops::mul(scale,
                        ops::sub(ops::mul(d11, ak0), ak1));
                    const T wkp1 = ops::mul(scale,
                        ops::sub(ops::mul(d22, ak1), ak0));
                    for (uint32_t row = col; row < n; ++row) {
                        const T a0 = a[row + (uint64_t)k * lda];
                        const T a1 = a[row + (uint64_t)(k + 1) * lda];
                        const uint64_t at = row + (uint64_t)col * lda;
                        a[at] = ops::sub(a[at],
                            ops::add(ops::mul(a0, wk), ops::mul(a1, wkp1)));
                    }
                    a[col + (uint64_t)k * lda] = wk;
                    a[col + (uint64_t)(k + 1) * lda] = wkp1;
                }
            }
        }

        if (ipiv) {
            if (step == 1) ipiv[k] = (int32_t)kp + 1;
            else ipiv[k] = ipiv[k + 1] = -((int32_t)kp + 1);
        }
        k += step;
    }
    return info;
}

template <typename T>
NVK_DEVICE int sytrf_upper(const nvk_cusolver_sytrf_params &p) {
    typedef sytrf_ops<T> ops;
    typedef typename ops::real_type real_type;
    const real_type alpha = (real_type)0.640388203202207605127404738655;
    T *a = sytrf_matrix<T>(p);
    int32_t *ipiv = (int32_t *)(uintptr_t)p.ipiv;
    const uint32_t n = p.n;
    const uint32_t lda = p.lda;
    int info = 0;
    for (int64_t kk = (int64_t)n - 1; kk >= 0;) {
        const uint32_t k = (uint32_t)kk;
        const T diagonal = a[k + (uint64_t)k * lda];
        const real_type absakk = ops::abs1(diagonal);
        uint32_t imax = k;
        real_type colmax = 0.0;
        if (k > 0) {
            imax = 0;
            colmax = ops::abs1(a[(uint64_t)k * lda]);
            for (uint32_t row = 1; row < k; ++row) {
                const real_type value = ops::abs1(a[row + (uint64_t)k * lda]);
                if (value > colmax) { colmax = value; imax = row; }
            }
        }

        uint32_t kp = k;
        uint32_t step = 1;
        bool update = true;
        if ((absakk > colmax ? absakk : colmax) == 0.0f ||
            ops::is_nan(diagonal)) {
            if (!info) info = (int)k + 1;
            update = false;
        } else if (!(absakk >= alpha * colmax)) {
            real_type rowmax = 0.0;
            for (uint32_t col = imax + 1; col <= k; ++col) {
                const real_type value = ops::abs1(a[imax + (uint64_t)col * lda]);
                if (value > rowmax) rowmax = value;
            }
            for (uint32_t row = 0; row < imax; ++row) {
                const real_type value = ops::abs1(a[row + (uint64_t)imax * lda]);
                if (value > rowmax) rowmax = value;
            }
            const real_type absaimax = ops::abs1(a[imax + (uint64_t)imax * lda]);
            if (absakk >= alpha * colmax * (colmax / rowmax)) {
                kp = k;
            } else if (absaimax >= alpha * rowmax) {
                kp = imax;
            } else {
                kp = imax;
                step = 2;
            }
        }

        if (update) {
            const uint32_t pivot_start = k - step + 1;
            if (kp != pivot_start)
                sytrf_swap_upper(a, lda, k, step, kp);
            if (step == 1) {
                if (k > 0) {
                    const T r1 = ops::div(ops::one(), a[k + (uint64_t)k * lda]);
                    for (uint32_t col = 0; col < k; ++col) {
                        const T wc = a[col + (uint64_t)k * lda];
                        for (uint32_t row = 0; row <= col; ++row) {
                            const T wr = a[row + (uint64_t)k * lda];
                            const uint64_t at = row + (uint64_t)col * lda;
                            a[at] = ops::sub(a[at],
                                ops::mul(ops::mul(wr, r1), wc));
                        }
                    }
                    for (uint32_t row = 0; row < k; ++row) {
                        const uint64_t at = row + (uint64_t)k * lda;
                        a[at] = ops::mul(a[at], r1);
                    }
                }
            } else if (k > 1) {
                const T d12 = a[k - 1 + (uint64_t)k * lda];
                const T d22 = ops::div(a[k - 1 + (uint64_t)(k - 1) * lda], d12);
                const T d11 = ops::div(a[k + (uint64_t)k * lda], d12);
                const T t = ops::div(ops::one(),
                    ops::sub(ops::mul(d11, d22), ops::one()));
                const T scale = ops::div(t, d12);
                for (int64_t jj = (int64_t)k - 2; jj >= 0; --jj) {
                    const uint32_t col = (uint32_t)jj;
                    const T a0 = a[col + (uint64_t)(k - 1) * lda];
                    const T a1 = a[col + (uint64_t)k * lda];
                    const T wkm1 = ops::mul(scale,
                        ops::sub(ops::mul(d11, a0), a1));
                    const T wk = ops::mul(scale,
                        ops::sub(ops::mul(d22, a1), a0));
                    for (int64_t ii = (int64_t)col; ii >= 0; --ii) {
                        const uint32_t row = (uint32_t)ii;
                        const T v0 = a[row + (uint64_t)(k - 1) * lda];
                        const T v1 = a[row + (uint64_t)k * lda];
                        const uint64_t at = row + (uint64_t)col * lda;
                        a[at] = ops::sub(a[at],
                            ops::add(ops::mul(v1, wk), ops::mul(v0, wkm1)));
                    }
                    a[col + (uint64_t)k * lda] = wk;
                    a[col + (uint64_t)(k - 1) * lda] = wkm1;
                }
            }
        }

        if (ipiv) {
            if (step == 1) ipiv[k] = (int32_t)kp + 1;
            else ipiv[k] = ipiv[k - 1] = -((int32_t)kp + 1);
        }
        kk -= step;
    }
    return info;
}

template <typename T>
NVK_DEVICE int sytrf_compute(const nvk_cusolver_sytrf_params &p) {
    if (!p.pivoted)
        return sytrf_no_pivot<T>(p);
    return p.upper ? sytrf_upper<T>(p) : sytrf_lower<T>(p);
}

template <typename T>
NVK_DEVICE void sytrf_kernel(const nvk_cusolver_sytrf_params &p) {
    if (blockIdx.x != 0 || threadIdx.x != 0)
        return;
    const int info = sytrf_compute<T>(p);
    *((int32_t *)(uintptr_t)p.info) = info;
}

extern "C" __global__ void nvk_cusolver_ssytrf(nvk_cusolver_sytrf_params params) {
    sytrf_kernel<float>(params);
}

extern "C" __global__ void nvk_cusolver_dsytrf(nvk_cusolver_sytrf_params params) {
    sytrf_kernel<double>(params);
}

extern "C" __global__ void nvk_cusolver_csytrf(nvk_cusolver_sytrf_params params) {
    sytrf_kernel<sytrf_complex32>(params);
}

extern "C" __global__ void nvk_cusolver_zsytrf(nvk_cusolver_sytrf_params params) {
    sytrf_kernel<sytrf_complex64>(params);
}
