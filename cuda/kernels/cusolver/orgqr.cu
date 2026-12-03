#include "orgqr_abi.h"

#define NVK_DEVICE static __attribute__((device, always_inline)) inline

NVK_DEVICE void orgqr_barrier() {
    asm volatile("bar.sync 0;" ::: "memory");
}

template <typename T>
NVK_DEVICE void copy_reflectors(const nvk_cusolver_orgqr_copy_params &p) {
    const uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t count = (uint64_t)p.rows * p.columns;
    if (index >= count)
        return;
    const uint32_t row = (uint32_t)(index % p.rows);
    const uint32_t column = (uint32_t)(index / p.rows);
    const T *source = (const T *)p.source;
    T *destination = (T *)p.destination;
    destination[index] = source[row + (uint64_t)column * p.lda];
}

extern "C" __global__ void nvk_cusolver_sorgqr_copy(
    nvk_cusolver_orgqr_copy_params params) {
    copy_reflectors<float>(params);
}

extern "C" __global__ void nvk_cusolver_dorgqr_copy(
    nvk_cusolver_orgqr_copy_params params) {
    copy_reflectors<double>(params);
}

template <typename T>
NVK_DEVICE void form_q(const nvk_cusolver_orgqr_params &p) {
    if (blockIdx.x > p.n || blockDim.x != NVK_CUSOLVER_ORGQR_THREADS)
        return;

    if (threadIdx.x == 0 && blockIdx.x == 0)
        *((int32_t *)p.info) = 0;
    if (blockIdx.x == p.n)
        return;

    T *a = (T *)p.a;
    const T *tau = (const T *)p.tau;
    const T *reflectors = (const T *)p.reflectors;
    __shared__ T reduction[NVK_CUSOLVER_ORGQR_THREADS];
    __shared__ T reflector_dot;
    const uint32_t column = blockIdx.x;

    for (uint32_t row = threadIdx.x; row < p.m; row += NVK_CUSOLVER_ORGQR_THREADS)
        a[row + (uint64_t)column * p.lda] = row == column ? T(1) : T(0);
    orgqr_barrier();

    for (uint32_t reflector = p.k; reflector > 0; --reflector) {
        const uint32_t index = reflector - 1;
        T partial = T(0);
        for (uint32_t row = index + threadIdx.x; row < p.m;
             row += NVK_CUSOLVER_ORGQR_THREADS) {
            const T vector = row == index
                ? T(1) : reflectors[row + (uint64_t)index * p.m];
            partial += vector * a[row + (uint64_t)column * p.lda];
        }
        reduction[threadIdx.x] = partial;
        orgqr_barrier();
        for (uint32_t width = NVK_CUSOLVER_ORGQR_THREADS / 2;
             width != 0; width >>= 1) {
            if (threadIdx.x < width)
                reduction[threadIdx.x] += reduction[threadIdx.x + width];
            orgqr_barrier();
        }
        if (threadIdx.x == 0)
            reflector_dot = tau[index] * reduction[0];
        orgqr_barrier();

        for (uint32_t row = index + threadIdx.x; row < p.m;
             row += NVK_CUSOLVER_ORGQR_THREADS) {
            const T vector = row == index
                ? T(1) : reflectors[row + (uint64_t)index * p.m];
            a[row + (uint64_t)column * p.lda] -= vector * reflector_dot;
        }
        orgqr_barrier();
    }
}

extern "C" __global__ void nvk_cusolver_sorgqr(
    nvk_cusolver_orgqr_params params) {
    form_q<float>(params);
}

extern "C" __global__ void nvk_cusolver_dorgqr(
    nvk_cusolver_orgqr_params params) {
    form_q<double>(params);
}
