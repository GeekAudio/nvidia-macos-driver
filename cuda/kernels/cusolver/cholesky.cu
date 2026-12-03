#include "cholesky_abi.h"

#define NVK_DEVICE static __attribute__((device, always_inline)) inline

NVK_DEVICE float cholesky_sqrt(float value) {
    return __builtin_sqrtf(value);
}

NVK_DEVICE double cholesky_sqrt(double value) {
    return __builtin_sqrt(value);
}

NVK_DEVICE void cholesky_barrier() {
    asm volatile("bar.sync 0;" ::: "memory");
}

template <typename T>
NVK_DEVICE void potrf_matrix(T *a, int32_t *info, uint32_t n, uint32_t lda,
                             bool upper, int32_t empty_info) {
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
    cholesky_barrier();

    for (uint32_t k = 0; k < n; ++k) {
        T partial = T(0);
        for (uint32_t j = threadIdx.x; j < k;
             j += NVK_CUSOLVER_CHOLESKY_THREADS) {
            const uint64_t factor = upper
                ? (uint64_t)j + (uint64_t)k * lda
                : (uint64_t)k + (uint64_t)j * lda;
            const T value = a[factor];
            partial += value * value;
        }
        reduction[threadIdx.x] = partial;
        cholesky_barrier();

        for (uint32_t width = NVK_CUSOLVER_CHOLESKY_THREADS / 2;
             width != 0; width >>= 1) {
            if (threadIdx.x < width)
                reduction[threadIdx.x] += reduction[threadIdx.x + width];
            cholesky_barrier();
        }

        if (threadIdx.x == 0) {
            const uint64_t diagonal = (uint64_t)k + (uint64_t)k * lda;
            const T schur = a[diagonal] - reduction[0];
            a[diagonal] = schur;
            if (!(schur > T(0))) {
                *info = (int32_t)(k + 1);
                failed = 1;
            } else {
                pivot = cholesky_sqrt(schur);
                a[diagonal] = pivot;
            }
        }
        cholesky_barrier();
        if (failed)
            break;

        for (uint64_t i = (uint64_t)k + 1 + threadIdx.x; i < n;
             i += NVK_CUSOLVER_CHOLESKY_THREADS) {
            T sum = T(0);
            for (uint32_t j = 0; j < k; ++j) {
                const uint64_t left = upper
                    ? (uint64_t)j + (uint64_t)k * lda
                    : i + (uint64_t)j * lda;
                const uint64_t right = upper
                    ? (uint64_t)j + i * lda
                    : (uint64_t)k + (uint64_t)j * lda;
                sum += a[left] * a[right];
            }
            const uint64_t target = upper
                ? (uint64_t)k + i * lda
                : i + (uint64_t)k * lda;
            a[target] = (a[target] - sum) / pivot;
        }
        cholesky_barrier();
    }
}

template <typename T>
NVK_DEVICE void potrs_one(const T *a, T *b, uint32_t n, uint32_t lda,
                          uint32_t ldb, uint32_t rhs, bool upper) {
    const uint64_t column = (uint64_t)rhs * ldb;

    if (!upper) {
        // Forward solve L * Y = B.
        for (uint32_t i = 0; i < n; ++i) {
            T sum = T(0);
            for (uint32_t j = 0; j < i; ++j)
                sum += a[(uint64_t)i + (uint64_t)j * lda] * b[column + j];
            b[column + i] = (b[column + i] - sum) /
                            a[(uint64_t)i + (uint64_t)i * lda];
        }

        // Back solve L^T * X = Y.
        uint32_t i = n;
        while (i != 0) {
            --i;
            T sum = T(0);
            for (uint32_t j = i + 1; j < n; ++j)
                sum += a[(uint64_t)j + (uint64_t)i * lda] * b[column + j];
            b[column + i] = (b[column + i] - sum) /
                            a[(uint64_t)i + (uint64_t)i * lda];
        }
    } else {
        // Forward solve U^T * Y = B.
        for (uint32_t i = 0; i < n; ++i) {
            T sum = T(0);
            for (uint32_t j = 0; j < i; ++j)
                sum += a[(uint64_t)j + (uint64_t)i * lda] * b[column + j];
            b[column + i] = (b[column + i] - sum) /
                            a[(uint64_t)i + (uint64_t)i * lda];
        }

        // Back solve U * X = Y.
        uint32_t i = n;
        while (i != 0) {
            --i;
            T sum = T(0);
            for (uint32_t j = i + 1; j < n; ++j)
                sum += a[(uint64_t)i + (uint64_t)j * lda] * b[column + j];
            b[column + i] = (b[column + i] - sum) /
                            a[(uint64_t)i + (uint64_t)i * lda];
        }
    }
}

template <typename T>
NVK_DEVICE void potrf(const nvk_cusolver_potrf_params &p, bool upper) {
    if (blockIdx.x != 0 || blockDim.x != NVK_CUSOLVER_CHOLESKY_THREADS)
        return;
    potrf_matrix<T>((T *)p.a, (int32_t *)p.info, p.n, p.lda, upper,
                    (int32_t)p.reserved);
}

template <typename T>
NVK_DEVICE void potrf_batched(const nvk_cusolver_potrf_batched_params &p,
                              bool upper) {
    if (blockDim.x != NVK_CUSOLVER_CHOLESKY_THREADS ||
        blockIdx.x >= p.batch_size)
        return;
    int32_t *info = (int32_t *)p.info_array + blockIdx.x;
    if (p.n == 0) {
        if (threadIdx.x == 0)
            *info = 0;
        return;
    }
    T *const *a_array = (T *const *)p.a_array;
    potrf_matrix<T>(a_array[blockIdx.x], info, p.n, p.lda, upper, 0);
}

template <typename T>
NVK_DEVICE void potrs(const nvk_cusolver_potrs_params &p, bool upper) {
    if (blockDim.x != NVK_CUSOLVER_CHOLESKY_THREADS)
        return;

    if (blockIdx.x == 0 && threadIdx.x == 0)
        *((int32_t *)p.info) = p.n == 0 ? (int32_t)p.reserved : 0;
    if (p.n == 0)
        return;

    const uint64_t rhs = (uint64_t)blockIdx.x *
                         NVK_CUSOLVER_CHOLESKY_THREADS + threadIdx.x;
    if (rhs >= p.nrhs)
        return;

    potrs_one<T>((const T *)p.a, (T *)p.b, p.n, p.lda, p.ldb,
                 (uint32_t)rhs, upper);
}

template <typename T>
NVK_DEVICE void potrs_batched(const nvk_cusolver_potrs_batched_params &p,
                              bool upper) {
    if (blockDim.x != NVK_CUSOLVER_CHOLESKY_THREADS ||
        blockIdx.x >= p.batch_size)
        return;

    if (blockIdx.x == 0 && threadIdx.x == 0)
        *((int32_t *)p.info) = 0;
    if (p.n == 0 || threadIdx.x != 0)
        return;

    T *const *a_array = (T *const *)p.a_array;
    T *const *b_array = (T *const *)p.b_array;
    potrs_one<T>(a_array[blockIdx.x], b_array[blockIdx.x], p.n,
                 p.lda, p.ldb, 0, upper);
}

extern "C" __global__ void nvk_cusolver_spotrf(
    nvk_cusolver_potrf_params params) {
    potrf<float>(params, params.upper != 0);
}

extern "C" __global__ void nvk_cusolver_dpotrf(
    nvk_cusolver_potrf_params params) {
    potrf<double>(params, params.upper != 0);
}

extern "C" __global__ void nvk_cusolver_spotrs(
    nvk_cusolver_potrs_params params) {
    potrs<float>(params, params.upper != 0);
}

extern "C" __global__ void nvk_cusolver_dpotrs(
    nvk_cusolver_potrs_params params) {
    potrs<double>(params, params.upper != 0);
}

extern "C" __global__ void nvk_cusolver_spotrf_batched(
    nvk_cusolver_potrf_batched_params params) {
    potrf_batched<float>(params, params.upper != 0);
}

extern "C" __global__ void nvk_cusolver_dpotrf_batched(
    nvk_cusolver_potrf_batched_params params) {
    potrf_batched<double>(params, params.upper != 0);
}

extern "C" __global__ void nvk_cusolver_spotrs_batched(
    nvk_cusolver_potrs_batched_params params) {
    potrs_batched<float>(params, params.upper != 0);
}

extern "C" __global__ void nvk_cusolver_dpotrs_batched(
    nvk_cusolver_potrs_batched_params params) {
    potrs_batched<double>(params, params.upper != 0);
}
