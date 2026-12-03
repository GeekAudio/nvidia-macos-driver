#include "cholesky_abi.h"

#define NVK_DEVICE static __attribute__((device, always_inline)) inline

template <typename T>
struct nvk_complex_value {
    T real;
    T imag;
};

NVK_DEVICE float complex_sqrt(float value) { return __builtin_sqrtf(value); }
NVK_DEVICE double complex_sqrt(double value) { return __builtin_sqrt(value); }

template <typename T>
NVK_DEVICE nvk_complex_value<T> complex_add(nvk_complex_value<T> a,
                                             nvk_complex_value<T> b) {
    return {a.real + b.real, a.imag + b.imag};
}

template <typename T>
NVK_DEVICE nvk_complex_value<T> complex_sub(nvk_complex_value<T> a,
                                             nvk_complex_value<T> b) {
    return {a.real - b.real, a.imag - b.imag};
}

template <typename T>
NVK_DEVICE nvk_complex_value<T> complex_mul(nvk_complex_value<T> a,
                                             nvk_complex_value<T> b) {
    return {a.real * b.real - a.imag * b.imag,
            a.real * b.imag + a.imag * b.real};
}

template <typename T>
NVK_DEVICE nvk_complex_value<T> complex_conj(nvk_complex_value<T> a) {
    return {a.real, -a.imag};
}

template <typename T>
NVK_DEVICE nvk_complex_value<T> complex_div_real(nvk_complex_value<T> a,
                                                  T denominator) {
    return {a.real / denominator, a.imag / denominator};
}

template <typename T>
NVK_DEVICE T complex_abs_squared(nvk_complex_value<T> a) {
    return a.real * a.real + a.imag * a.imag;
}

NVK_DEVICE void complex_barrier() {
    asm volatile("bar.sync 0;" ::: "memory");
}

template <typename T>
NVK_DEVICE void complex_potrf_matrix(nvk_complex_value<T> *a, int32_t *info,
                                      uint32_t n, uint32_t lda, bool upper,
                                      int32_t empty_info) {
    if (n == 0) {
        if (threadIdx.x == 0)
            *info = empty_info;
        return;
    }

    __shared__ T reduction[NVK_CUSOLVER_CHOLESKY_THREADS];
    __shared__ T pivot;
    __shared__ uint32_t failed;

    if (threadIdx.x == 0) {
        *info = 0;
        failed = 0;
    }
    complex_barrier();

    for (uint32_t k = 0; k < n; ++k) {
        T partial = T(0);
        for (uint32_t j = threadIdx.x; j < k;
             j += NVK_CUSOLVER_CHOLESKY_THREADS) {
            const uint64_t factor = upper
                ? (uint64_t)j + (uint64_t)k * lda
                : (uint64_t)k + (uint64_t)j * lda;
            partial += complex_abs_squared(a[factor]);
        }
        reduction[threadIdx.x] = partial;
        complex_barrier();

        for (uint32_t width = NVK_CUSOLVER_CHOLESKY_THREADS / 2;
             width != 0; width >>= 1) {
            if (threadIdx.x < width)
                reduction[threadIdx.x] += reduction[threadIdx.x + width];
            complex_barrier();
        }

        if (threadIdx.x == 0) {
            const uint64_t diagonal = (uint64_t)k + (uint64_t)k * lda;
            const T schur = a[diagonal].real - reduction[0];
            if (!(schur > T(0))) {
                *info = (int32_t)(k + 1);
                failed = 1;
            } else {
                pivot = complex_sqrt(schur);
                a[diagonal] = {pivot, T(0)};
            }
        }
        complex_barrier();
        if (failed)
            break;

        for (uint64_t i = (uint64_t)k + 1 + threadIdx.x; i < n;
             i += NVK_CUSOLVER_CHOLESKY_THREADS) {
            nvk_complex_value<T> sum = {T(0), T(0)};
            for (uint32_t j = 0; j < k; ++j) {
                const uint64_t left = upper
                    ? (uint64_t)j + (uint64_t)k * lda
                    : i + (uint64_t)j * lda;
                const uint64_t right = upper
                    ? (uint64_t)j + i * lda
                    : (uint64_t)k + (uint64_t)j * lda;
                const nvk_complex_value<T> lhs = a[left];
                const nvk_complex_value<T> rhs = a[right];
                sum = complex_add(sum, complex_mul(
                    upper ? complex_conj(lhs) : lhs,
                    upper ? rhs : complex_conj(rhs)));
            }
            const uint64_t target = upper
                ? (uint64_t)k + i * lda
                : i + (uint64_t)k * lda;
            a[target] = complex_div_real(complex_sub(a[target], sum), pivot);
        }
        complex_barrier();
    }
}

template <typename T>
NVK_DEVICE void complex_potrs_one(const nvk_complex_value<T> *a,
                                   nvk_complex_value<T> *b, uint32_t n,
                                   uint32_t lda, uint32_t ldb, uint32_t rhs,
                                   bool upper) {
    const uint64_t column = (uint64_t)rhs * ldb;
    if (!upper) {
        for (uint32_t i = 0; i < n; ++i) {
            nvk_complex_value<T> sum = {T(0), T(0)};
            for (uint32_t j = 0; j < i; ++j)
                sum = complex_add(sum, complex_mul(
                    a[(uint64_t)i + (uint64_t)j * lda], b[column + j]));
            b[column + i] = complex_div_real(
                complex_sub(b[column + i], sum),
                a[(uint64_t)i + (uint64_t)i * lda].real);
        }
        uint32_t i = n;
        while (i != 0) {
            --i;
            nvk_complex_value<T> sum = {T(0), T(0)};
            for (uint32_t j = i + 1; j < n; ++j)
                sum = complex_add(sum, complex_mul(
                    complex_conj(a[(uint64_t)j + (uint64_t)i * lda]),
                    b[column + j]));
            b[column + i] = complex_div_real(
                complex_sub(b[column + i], sum),
                a[(uint64_t)i + (uint64_t)i * lda].real);
        }
    } else {
        for (uint32_t i = 0; i < n; ++i) {
            nvk_complex_value<T> sum = {T(0), T(0)};
            for (uint32_t j = 0; j < i; ++j)
                sum = complex_add(sum, complex_mul(
                    complex_conj(a[(uint64_t)j + (uint64_t)i * lda]),
                    b[column + j]));
            b[column + i] = complex_div_real(
                complex_sub(b[column + i], sum),
                a[(uint64_t)i + (uint64_t)i * lda].real);
        }
        uint32_t i = n;
        while (i != 0) {
            --i;
            nvk_complex_value<T> sum = {T(0), T(0)};
            for (uint32_t j = i + 1; j < n; ++j)
                sum = complex_add(sum, complex_mul(
                    a[(uint64_t)i + (uint64_t)j * lda], b[column + j]));
            b[column + i] = complex_div_real(
                complex_sub(b[column + i], sum),
                a[(uint64_t)i + (uint64_t)i * lda].real);
        }
    }
}

template <typename T>
NVK_DEVICE void complex_potrf(const nvk_cusolver_potrf_params &p,
                              bool upper) {
    if (blockIdx.x != 0 ||
        blockDim.x != NVK_CUSOLVER_CHOLESKY_THREADS)
        return;
    complex_potrf_matrix((nvk_complex_value<T> *)p.a, (int32_t *)p.info,
                         p.n, p.lda, upper, p.reserved);
}

template <typename T>
NVK_DEVICE void complex_potrf_batched(
    const nvk_cusolver_potrf_batched_params &p, bool upper) {
    if (blockDim.x != NVK_CUSOLVER_CHOLESKY_THREADS ||
        blockIdx.x >= p.batch_size)
        return;
    int32_t *info = (int32_t *)p.info_array + blockIdx.x;
    if (p.n == 0) {
        if (threadIdx.x == 0)
            *info = 0;
        return;
    }
    nvk_complex_value<T> **a_array =
        (nvk_complex_value<T> **)p.a_array;
    complex_potrf_matrix(a_array[blockIdx.x], info, p.n, p.lda, upper, 0);
}

template <typename T>
NVK_DEVICE void complex_potrs(const nvk_cusolver_potrs_params &p,
                              bool upper) {
    if (blockDim.x != NVK_CUSOLVER_CHOLESKY_THREADS)
        return;
    if (blockIdx.x == 0 && threadIdx.x == 0)
        *((int32_t *)p.info) = p.n == 0 || p.nrhs == 0 ? p.reserved : 0;
    if (p.n == 0)
        return;
    const uint64_t rhs = (uint64_t)blockIdx.x *
                         NVK_CUSOLVER_CHOLESKY_THREADS + threadIdx.x;
    if (rhs < p.nrhs)
        complex_potrs_one((const nvk_complex_value<T> *)p.a,
                          (nvk_complex_value<T> *)p.b, p.n, p.lda, p.ldb,
                          (uint32_t)rhs, upper);
}

template <typename T>
NVK_DEVICE void complex_potrs_batched(
    const nvk_cusolver_potrs_batched_params &p, bool upper) {
    if (blockDim.x != NVK_CUSOLVER_CHOLESKY_THREADS)
        return;
    if (blockIdx.x == 0 && threadIdx.x == 0)
        *((int32_t *)p.info) = 0;
    if (blockIdx.x >= p.batch_size || p.n == 0 || threadIdx.x != 0)
        return;
    nvk_complex_value<T> **a_array =
        (nvk_complex_value<T> **)p.a_array;
    nvk_complex_value<T> **b_array =
        (nvk_complex_value<T> **)p.b_array;
    complex_potrs_one(a_array[blockIdx.x], b_array[blockIdx.x], p.n,
                      p.lda, p.ldb, 0, upper);
}

#define DEFINE_COMPLEX_KERNELS(prefix, scalar) \
extern "C" __global__ void nvk_cusolver_##prefix##potrf( \
    nvk_cusolver_potrf_params params) { \
    complex_potrf<scalar>(params, params.upper != 0); \
} \
extern "C" __global__ void nvk_cusolver_##prefix##potrs( \
    nvk_cusolver_potrs_params params) { \
    complex_potrs<scalar>(params, params.upper != 0); \
} \
extern "C" __global__ void nvk_cusolver_##prefix##potrf_batched( \
    nvk_cusolver_potrf_batched_params params) { \
    complex_potrf_batched<scalar>(params, params.upper != 0); \
} \
extern "C" __global__ void nvk_cusolver_##prefix##potrs_batched( \
    nvk_cusolver_potrs_batched_params params) { \
    complex_potrs_batched<scalar>(params, params.upper != 0); \
}

DEFINE_COMPLEX_KERNELS(c, float)
DEFINE_COMPLEX_KERNELS(z, double)
