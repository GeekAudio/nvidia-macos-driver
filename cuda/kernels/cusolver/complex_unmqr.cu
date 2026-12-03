#include "complex_unmqr_abi.h"
#include "../../include/cuComplex.h"

#define NVK_DEVICE static __attribute__((device, always_inline)) inline

template <typename T>
struct nvk_unmqr_complex_real;

template <>
struct nvk_unmqr_complex_real<cuComplex> {
    typedef float type;
};

template <>
struct nvk_unmqr_complex_real<cuDoubleComplex> {
    typedef double type;
};

template <typename C>
NVK_DEVICE C unmqr_add(C left, C right) {
    C result = {left.x + right.x, left.y + right.y};
    return result;
}

template <typename C>
NVK_DEVICE C unmqr_sub(C left, C right) {
    C result = {left.x - right.x, left.y - right.y};
    return result;
}

template <typename C>
NVK_DEVICE C unmqr_mul(C left, C right) {
    C result = {left.x * right.x - left.y * right.y,
                left.x * right.y + left.y * right.x};
    return result;
}

template <typename C>
NVK_DEVICE C unmqr_conj(C value) {
    C result = {value.x, -value.y};
    return result;
}

NVK_DEVICE void unmqr_barrier() {
    asm volatile("bar.sync 0;" ::: "memory");
}

template <typename C>
NVK_DEVICE void complex_unmqr(const nvk_cusolver_complex_unmqr_params &p) {
    typedef typename nvk_unmqr_complex_real<C>::type T;
    if (blockDim.x != NVK_CUSOLVER_COMPLEX_UNMQR_THREADS)
        return;

    if (threadIdx.x == 0 && blockIdx.x == 0)
        *((int32_t *)p.info) = (int32_t)p.info_value;
    unmqr_barrier();
    if (p.info_value != 0 || p.m == 0 || p.n == 0 || p.k == 0)
        return;

    const bool left = p.side == 0;
    const uint32_t vector_count = left ? p.n : p.m;
    if (blockIdx.x >= vector_count)
        return;

    const uint32_t length = left ? p.m : p.n;
    const bool ascending = left ? (p.trans != 0) : (p.trans == 0);
    const C *a = (const C *)p.a;
    const C *tau = (const C *)p.tau;
    C *c = (C *)p.c;
    __shared__ C reduction[NVK_CUSOLVER_COMPLEX_UNMQR_THREADS];
    __shared__ C reflector_dot;
    __shared__ C coefficient;

    for (uint32_t step = 0; step < p.k; ++step) {
        const uint32_t reflector = ascending ? step : p.k - 1 - step;
        const C reflector_tau = tau[reflector];
        const C scale = p.trans == 2 ? unmqr_conj(reflector_tau) : reflector_tau;
        C partial = {T(0), T(0)};

        for (uint32_t position = reflector + threadIdx.x; position < length;
             position += NVK_CUSOLVER_COMPLEX_UNMQR_THREADS) {
            C vector = position == reflector ? C{T(1), T(0)} :
                a[position + (uint64_t)reflector * p.lda];
            const C value = left
                ? c[position + (uint64_t)blockIdx.x * p.ldc]
                : c[blockIdx.x + (uint64_t)position * p.ldc];

            /* T uses the conjugated reflector vector in the dot product for
             * either side.  N and C keep the original vector here; C changes
             * tau, while T changes the reflector's vector orientation. */
            const bool conjugate_for_dot = p.trans == 1;
            if (conjugate_for_dot)
                vector = unmqr_conj(vector);
            partial = unmqr_add(partial,
                unmqr_mul(left ? unmqr_conj(vector) : value,
                          left ? value : vector));
        }

        reduction[threadIdx.x] = partial;
        unmqr_barrier();
        for (uint32_t width = NVK_CUSOLVER_COMPLEX_UNMQR_THREADS / 2;
             width != 0; width >>= 1) {
            if (threadIdx.x < width)
                reduction[threadIdx.x] = unmqr_add(
                    reduction[threadIdx.x], reduction[threadIdx.x + width]);
            unmqr_barrier();
        }
        if (threadIdx.x == 0) {
            reflector_dot = reduction[0];
            coefficient = unmqr_mul(scale, reflector_dot);
        }
        unmqr_barrier();

        for (uint32_t position = reflector + threadIdx.x; position < length;
             position += NVK_CUSOLVER_COMPLEX_UNMQR_THREADS) {
            C vector = position == reflector ? C{T(1), T(0)} :
                a[position + (uint64_t)reflector * p.lda];
            C update_vector;
            if (left)
                update_vector = p.trans == 1 ? unmqr_conj(vector) : vector;
            else
                update_vector = p.trans == 1 ? vector : unmqr_conj(vector);

            const uint64_t index = left
                ? position + (uint64_t)blockIdx.x * p.ldc
                : blockIdx.x + (uint64_t)position * p.ldc;
            c[index] = unmqr_sub(c[index],
                                 unmqr_mul(update_vector, coefficient));
        }
        unmqr_barrier();
    }
}

extern "C" __global__ void nvk_cusolver_cunmqr(
    nvk_cusolver_complex_unmqr_params params) {
    complex_unmqr<cuComplex>(params);
}

extern "C" __global__ void nvk_cusolver_zunmqr(
    nvk_cusolver_complex_unmqr_params params) {
    complex_unmqr<cuDoubleComplex>(params);
}
