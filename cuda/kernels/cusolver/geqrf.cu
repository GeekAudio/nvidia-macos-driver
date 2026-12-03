#include "geqrf_abi.h"

#define NVK_DEVICE static __attribute__((device, always_inline)) inline

NVK_DEVICE void geqrf_barrier() {
    asm volatile("bar.sync 0;" ::: "memory");
}

NVK_DEVICE float geqrf_abs(float value) {
    return __builtin_fabsf(value);
}

NVK_DEVICE double geqrf_abs(double value) {
    return __builtin_fabs(value);
}

NVK_DEVICE float geqrf_sqrt(float value) {
    return __builtin_sqrtf(value);
}

NVK_DEVICE double geqrf_sqrt(double value) {
    return __builtin_sqrt(value);
}

template <typename T>
NVK_DEVICE void geqrf(const nvk_cusolver_geqrf_params &p) {
    if (blockIdx.x != 0 || blockDim.x != NVK_CUSOLVER_GEQRF_THREADS)
        return;

    T *a = (T *)p.a;
    T *tau = (T *)p.tau;
    __shared__ T reduction[NVK_CUSOLVER_GEQRF_THREADS];
    __shared__ T scale;
    __shared__ T alpha_value;
    __shared__ T beta;
    __shared__ T reflector_tau;

    if (threadIdx.x == 0)
        *((int32_t *)p.info) = 0;
    geqrf_barrier();
    if (p.m == 0 || p.n == 0)
        return;

    const uint32_t steps = p.m < p.n ? p.m : p.n;
    for (uint32_t k = 0; k < steps; ++k) {
        T local_scale = T(0);
        for (uint64_t row = (uint64_t)k + threadIdx.x; row < p.m;
             row += NVK_CUSOLVER_GEQRF_THREADS) {
            const T value = geqrf_abs(a[row + (uint64_t)k * p.lda]);
            if (value != value || value > local_scale)
                local_scale = value;
        }
        reduction[threadIdx.x] = local_scale;
        geqrf_barrier();
        for (uint32_t width = NVK_CUSOLVER_GEQRF_THREADS / 2;
             width != 0; width >>= 1) {
            if (threadIdx.x < width) {
                const T other = reduction[threadIdx.x + width];
                if (other != other ||
                    (reduction[threadIdx.x] == reduction[threadIdx.x] &&
                     other > reduction[threadIdx.x]))
                    reduction[threadIdx.x] = other;
            }
            geqrf_barrier();
        }
        if (threadIdx.x == 0)
            scale = reduction[0];
        geqrf_barrier();

        T local_sum = T(0);
        if (scale != T(0)) {
            for (uint64_t row = (uint64_t)k + threadIdx.x; row < p.m;
                 row += NVK_CUSOLVER_GEQRF_THREADS) {
                const T normalized = a[row + (uint64_t)k * p.lda] / scale;
                local_sum += normalized * normalized;
            }
        }
        reduction[threadIdx.x] = local_sum;
        geqrf_barrier();
        for (uint32_t width = NVK_CUSOLVER_GEQRF_THREADS / 2;
             width != 0; width >>= 1) {
            if (threadIdx.x < width)
                reduction[threadIdx.x] += reduction[threadIdx.x + width];
            geqrf_barrier();
        }

        if (threadIdx.x == 0) {
            const T alpha = a[k + (uint64_t)k * p.lda];
            const T norm = scale == T(0) ? T(0) : scale * geqrf_sqrt(reduction[0]);
            alpha_value = alpha;
            beta = norm == T(0) ? alpha :
                   (alpha != alpha ? alpha : (alpha >= T(0) ? -norm : norm));
            reflector_tau = norm == T(0) ? T(0) : (beta - alpha) / beta;
            tau[k] = reflector_tau;
            a[k + (uint64_t)k * p.lda] = beta;
        }
        geqrf_barrier();

        const T denominator = alpha_value - beta;
        if (reflector_tau != T(0)) {
            for (uint64_t row = (uint64_t)k + 1 + threadIdx.x; row < p.m;
                 row += NVK_CUSOLVER_GEQRF_THREADS)
                a[row + (uint64_t)k * p.lda] /= denominator;
        }
        geqrf_barrier();

        for (uint64_t column = (uint64_t)k + 1 + threadIdx.x; column < p.n;
             column += NVK_CUSOLVER_GEQRF_THREADS) {
            T dot = a[k + column * (uint64_t)p.lda];
            for (uint64_t row = (uint64_t)k + 1; row < p.m; ++row)
                dot += a[row + (uint64_t)k * p.lda] *
                       a[row + column * (uint64_t)p.lda];
            dot *= reflector_tau;
            a[k + column * (uint64_t)p.lda] -= dot;
            for (uint64_t row = (uint64_t)k + 1; row < p.m; ++row)
                a[row + column * (uint64_t)p.lda] -=
                    a[row + (uint64_t)k * p.lda] * dot;
        }
        geqrf_barrier();
    }
}

extern "C" __global__ void nvk_cusolver_sgeqrf(
    nvk_cusolver_geqrf_params params) {
    geqrf<float>(params);
}

extern "C" __global__ void nvk_cusolver_dgeqrf(
    nvk_cusolver_geqrf_params params) {
    geqrf<double>(params);
}
