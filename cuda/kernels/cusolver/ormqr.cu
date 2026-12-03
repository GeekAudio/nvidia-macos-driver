#include "ormqr_abi.h"

#define NVK_DEVICE static __attribute__((device, always_inline)) inline

NVK_DEVICE void ormqr_barrier() {
    asm volatile("bar.sync 0;" ::: "memory");
}

template <typename T>
NVK_DEVICE void apply_ormqr(const nvk_cusolver_ormqr_params &p) {
    if (blockDim.x != NVK_CUSOLVER_ORMQR_THREADS)
        return;

    if (threadIdx.x == 0 && blockIdx.x == 0)
        *((int32_t *)p.info) = (int32_t)p.info_value;
    ormqr_barrier();
    if (p.info_value != 0 || p.m == 0 || p.n == 0 || p.k == 0 ||
        blockIdx.x >= (p.side == 0 ? p.n : p.m))
        return;

    const T *a = (const T *)p.a;
    const T *tau = (const T *)p.tau;
    T *c = (T *)p.c;
    __shared__ T reduction[NVK_CUSOLVER_ORMQR_THREADS];
    __shared__ T reflector_dot;

    const bool left = p.side == 0;
    const bool ascending = left ? (p.trans != 0) : (p.trans == 0);
    const uint32_t vector_index = blockIdx.x;
    const uint32_t length = left ? p.m : p.n;

    for (uint32_t step = 0; step < p.k; ++step) {
        const uint32_t reflector = ascending ? step : p.k - 1 - step;
        T partial = T(0);
        for (uint32_t position = reflector + threadIdx.x; position < length;
             position += NVK_CUSOLVER_ORMQR_THREADS) {
            const T vector = position == reflector ? T(1) :
                a[position + (uint64_t)reflector * p.lda];
            const T value = left
                ? c[position + (uint64_t)vector_index * p.ldc]
                : c[vector_index + (uint64_t)position * p.ldc];
            partial += vector * value;
        }
        reduction[threadIdx.x] = partial;
        ormqr_barrier();
        for (uint32_t width = NVK_CUSOLVER_ORMQR_THREADS / 2;
             width != 0; width >>= 1) {
            if (threadIdx.x < width)
                reduction[threadIdx.x] += reduction[threadIdx.x + width];
            ormqr_barrier();
        }
        if (threadIdx.x == 0)
            reflector_dot = tau[reflector] * reduction[0];
        ormqr_barrier();

        for (uint32_t position = reflector + threadIdx.x; position < length;
             position += NVK_CUSOLVER_ORMQR_THREADS) {
            const T vector = position == reflector ? T(1) :
                a[position + (uint64_t)reflector * p.lda];
            if (left)
                c[position + (uint64_t)vector_index * p.ldc] -=
                    vector * reflector_dot;
            else
                c[vector_index + (uint64_t)position * p.ldc] -=
                    vector * reflector_dot;
        }
        ormqr_barrier();
    }
}

extern "C" __global__ void nvk_cusolver_sormqr(
    nvk_cusolver_ormqr_params params) {
    apply_ormqr<float>(params);
}

extern "C" __global__ void nvk_cusolver_dormqr(
    nvk_cusolver_ormqr_params params) {
    apply_ormqr<double>(params);
}
