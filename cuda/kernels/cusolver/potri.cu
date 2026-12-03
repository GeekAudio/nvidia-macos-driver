#include "potri_abi.h"

#define NVK_DEVICE static __attribute__((device, always_inline)) inline

NVK_DEVICE void potri_barrier() {
    asm volatile("bar.sync 0;" ::: "memory");
}

template <typename T>
NVK_DEVICE T lower_factor_value(const nvk_cusolver_potri_params &p,
                                const T *a, uint32_t row, uint32_t column) {
    return p.uplo == 0
        ? a[row + (uint64_t)column * p.lda]
        : a[column + (uint64_t)row * p.lda];
}

template <typename T>
NVK_DEVICE void potri(const nvk_cusolver_potri_params &p) {
    if (blockIdx.x != 0 || blockDim.x != NVK_CUSOLVER_POTRI_THREADS)
        return;

    T *a = (T *)p.a;
    T *work = (T *)p.workspace;
    __shared__ uint32_t failure;

    if (threadIdx.x == 0) {
        *((int32_t *)p.info) = 0;
        failure = 0;
        for (uint32_t i = 0; i < p.n; ++i) {
            const T diagonal = lower_factor_value(p, a, i, i);
            if (diagonal == T(0)) {
                failure = i + 1;
                break;
            }
        }
        if (failure)
            *((int32_t *)p.info) = (int32_t)failure;
    }
    potri_barrier();
    if (p.n == 0 || failure != 0)
        return;

    /* Work = inverse(T), where A = T*T^T and T is the selected factor. */
    for (uint32_t row = 0; row < p.n; ++row) {
        for (uint32_t column = threadIdx.x; column < p.n;
             column += NVK_CUSOLVER_POTRI_THREADS) {
            T value = row == column ? T(1) : T(0);
            for (uint32_t inner = 0; inner < row; ++inner)
                value -= lower_factor_value(p, a, row, inner) *
                         work[inner + (uint64_t)column * p.n];
            work[row + (uint64_t)column * p.n] =
                value / lower_factor_value(p, a, row, row);
        }
        potri_barrier();
    }

    /* In-place backward solve T^T * X = inverse(T). */
    for (uint32_t remaining = p.n; remaining > 0; --remaining) {
        const uint32_t row = remaining - 1;
        for (uint32_t column = threadIdx.x; column < p.n;
             column += NVK_CUSOLVER_POTRI_THREADS) {
            T value = work[row + (uint64_t)column * p.n];
            for (uint32_t inner = row + 1; inner < p.n; ++inner)
                value -= lower_factor_value(p, a, inner, row) *
                         work[inner + (uint64_t)column * p.n];
            work[row + (uint64_t)column * p.n] =
                value / lower_factor_value(p, a, row, row);
        }
        potri_barrier();
    }

    /* Copy only the requested triangle back; padding and the other triangle stay intact. */
    for (uint32_t column = threadIdx.x; column < p.n;
         column += NVK_CUSOLVER_POTRI_THREADS) {
        for (uint32_t row = 0; row < p.n; ++row) {
            if ((p.uplo == 0 && row >= column) ||
                (p.uplo != 0 && row <= column))
                a[row + (uint64_t)column * p.lda] =
                    work[row + (uint64_t)column * p.n];
        }
    }
}

extern "C" __global__ void nvk_cusolver_spotri(
    nvk_cusolver_potri_params params) {
    potri<float>(params);
}

extern "C" __global__ void nvk_cusolver_dpotri(
    nvk_cusolver_potri_params params) {
    potri<double>(params);
}
