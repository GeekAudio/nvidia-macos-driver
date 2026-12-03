#include "orgqr_abi.h"
#include "../../include/cuComplex.h"

#define NVK_DEVICE static __attribute__((device, always_inline)) inline

template <typename C>
struct nvk_ungqr_real;

template <>
struct nvk_ungqr_real<cuComplex> {
    typedef float type;
};

template <>
struct nvk_ungqr_real<cuDoubleComplex> {
    typedef double type;
};

static_assert(sizeof(cuComplex) == 8, "complex-f32 UNGQR storage ABI");
static_assert(sizeof(cuDoubleComplex) == 16, "complex-f64 UNGQR storage ABI");

NVK_DEVICE void ungqr_barrier() {
    asm volatile("bar.sync 0;" ::: "memory");
}

template <typename C>
NVK_DEVICE C ungqr_add(C left, C right) {
    C result = {left.x + right.x, left.y + right.y};
    return result;
}

template <typename C>
NVK_DEVICE C ungqr_sub(C left, C right) {
    C result = {left.x - right.x, left.y - right.y};
    return result;
}

template <typename C>
NVK_DEVICE C ungqr_mul(C left, C right) {
    C result = {left.x * right.x - left.y * right.y,
                left.x * right.y + left.y * right.x};
    return result;
}

template <typename C>
NVK_DEVICE C ungqr_conj(C value) {
    C result = {value.x, -value.y};
    return result;
}

template <typename C>
NVK_DEVICE C ungqr_one() {
    typedef typename nvk_ungqr_real<C>::type T;
    C result = {T(1), T(0)};
    return result;
}

template <typename C>
NVK_DEVICE void copy_complex_reflectors(
    const nvk_cusolver_orgqr_copy_params &p) {
    const uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t count = (uint64_t)p.rows * p.columns;
    if (index >= count)
        return;
    const uint32_t row = (uint32_t)(index % p.rows);
    const uint32_t column = (uint32_t)(index / p.rows);
    const C *source = (const C *)p.source;
    C *destination = (C *)p.destination;
    destination[index] = source[row + (uint64_t)column * p.lda];
}

extern "C" __global__ void nvk_cusolver_cungqr_copy(
    nvk_cusolver_orgqr_copy_params params) {
    copy_complex_reflectors<cuComplex>(params);
}

extern "C" __global__ void nvk_cusolver_zungqr_copy(
    nvk_cusolver_orgqr_copy_params params) {
    copy_complex_reflectors<cuDoubleComplex>(params);
}

template <typename C>
NVK_DEVICE void form_complex_q(const nvk_cusolver_orgqr_params &p) {
    typedef typename nvk_ungqr_real<C>::type T;
    if (blockIdx.x > p.n || blockDim.x != NVK_CUSOLVER_ORGQR_THREADS)
        return;

    if (threadIdx.x == 0 && blockIdx.x == 0)
        *((int32_t *)p.info) = 0;
    if (blockIdx.x == p.n)
        return;

    C *a = (C *)p.a;
    const C *tau = (const C *)p.tau;
    const C *reflectors = (const C *)p.reflectors;
    __shared__ C reduction[NVK_CUSOLVER_ORGQR_THREADS];
    __shared__ C reflector_dot;
    const uint32_t column = blockIdx.x;

    for (uint32_t row = threadIdx.x; row < p.m;
         row += NVK_CUSOLVER_ORGQR_THREADS)
        a[row + (uint64_t)column * p.lda] =
            row == column ? ungqr_one<C>() : C{T(0), T(0)};
    ungqr_barrier();

    /* GEQRF stores H_i = I - tau_i v_i v_i^H and forms R with H_i^H.
     * Therefore Q = H_0 H_1 ... H_(k-1); apply it to each basis vector in
     * reverse reflector order so the final vector is Q's requested column.
     */
    for (uint32_t reflector = p.k; reflector > 0; --reflector) {
        const uint32_t index = reflector - 1;
        C partial = {T(0), T(0)};
        for (uint32_t row = index + threadIdx.x; row < p.m;
             row += NVK_CUSOLVER_ORGQR_THREADS) {
            const C vector = row == index
                ? ungqr_one<C>()
                : reflectors[row + (uint64_t)index * p.m];
            partial = ungqr_add(partial,
                ungqr_mul(ungqr_conj(vector), a[row + (uint64_t)column * p.lda]));
        }
        reduction[threadIdx.x] = partial;
        ungqr_barrier();
        for (uint32_t width = NVK_CUSOLVER_ORGQR_THREADS / 2;
             width != 0; width >>= 1) {
            if (threadIdx.x < width)
                reduction[threadIdx.x] = ungqr_add(
                    reduction[threadIdx.x], reduction[threadIdx.x + width]);
            ungqr_barrier();
        }
        if (threadIdx.x == 0)
            reflector_dot = ungqr_mul(tau[index], reduction[0]);
        ungqr_barrier();

        for (uint32_t row = index + threadIdx.x; row < p.m;
             row += NVK_CUSOLVER_ORGQR_THREADS) {
            const C vector = row == index
                ? ungqr_one<C>()
                : reflectors[row + (uint64_t)index * p.m];
            const uint64_t output = row + (uint64_t)column * p.lda;
            a[output] = ungqr_sub(a[output],
                                  ungqr_mul(vector, reflector_dot));
        }
        ungqr_barrier();
    }
}

extern "C" __global__ void nvk_cusolver_cungqr(
    nvk_cusolver_orgqr_params params) {
    form_complex_q<cuComplex>(params);
}

extern "C" __global__ void nvk_cusolver_zungqr(
    nvk_cusolver_orgqr_params params) {
    form_complex_q<cuDoubleComplex>(params);
}
