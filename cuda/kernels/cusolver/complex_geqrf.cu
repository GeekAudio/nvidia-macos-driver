#include "geqrf_abi.h"
#include "../../include/cuComplex.h"

#define NVK_DEVICE static __attribute__((device, always_inline)) inline

template <typename C>
struct nvk_complex_real;

template <>
struct nvk_complex_real<cuComplex> {
    typedef float type;
};

template <>
struct nvk_complex_real<cuDoubleComplex> {
    typedef double type;
};

static_assert(sizeof(cuComplex) == 8, "complex-f32 QR storage ABI");
static_assert(sizeof(cuDoubleComplex) == 16, "complex-f64 QR storage ABI");

NVK_DEVICE float qr_abs(float value) {
    return __builtin_fabsf(value);
}

NVK_DEVICE double qr_abs(double value) {
    return __builtin_fabs(value);
}

NVK_DEVICE float qr_sqrt(float value) {
    return __builtin_sqrtf(value);
}

NVK_DEVICE double qr_sqrt(double value) {
    return __builtin_sqrt(value);
}

NVK_DEVICE float qr_copysign(float magnitude, float sign) {
    return __builtin_copysignf(magnitude, sign);
}

NVK_DEVICE double qr_copysign(double magnitude, double sign) {
    return __builtin_copysign(magnitude, sign);
}

template <typename C>
NVK_DEVICE C qr_add(C left, C right) {
    C result = {left.x + right.x, left.y + right.y};
    return result;
}

template <typename C>
NVK_DEVICE C qr_sub(C left, C right) {
    C result = {left.x - right.x, left.y - right.y};
    return result;
}

template <typename C>
NVK_DEVICE C qr_mul(C left, C right) {
    C result = {left.x * right.x - left.y * right.y,
                left.x * right.y + left.y * right.x};
    return result;
}

template <typename C>
NVK_DEVICE C qr_conj(C value) {
    C result = {value.x, -value.y};
    return result;
}

template <typename C>
NVK_DEVICE C qr_div(C numerator, C denominator) {
    typedef typename nvk_complex_real<C>::type T;
    C result;
    if (qr_abs(denominator.x) >= qr_abs(denominator.y)) {
        const T ratio = denominator.y / denominator.x;
        const T divisor = denominator.x + denominator.y * ratio;
        result.x = (numerator.x + numerator.y * ratio) / divisor;
        result.y = (numerator.y - numerator.x * ratio) / divisor;
    } else {
        const T ratio = denominator.x / denominator.y;
        const T divisor = denominator.y + denominator.x * ratio;
        result.x = (numerator.x * ratio + numerator.y) / divisor;
        result.y = (numerator.y * ratio - numerator.x) / divisor;
    }
    return result;
}

NVK_DEVICE void qr_barrier() {
    asm volatile("bar.sync 0;" ::: "memory");
}

template <typename C>
NVK_DEVICE void complex_geqrf(const nvk_cusolver_geqrf_params &p) {
    typedef typename nvk_complex_real<C>::type T;
    if (blockIdx.x != 0 || blockDim.x != NVK_CUSOLVER_GEQRF_THREADS)
        return;

    C *a = (C *)p.a;
    C *tau = (C *)p.tau;
    __shared__ T reduction[NVK_CUSOLVER_GEQRF_THREADS];
    __shared__ uint32_t tail_flags[NVK_CUSOLVER_GEQRF_THREADS];
    __shared__ T scale;
    __shared__ T beta;
    __shared__ T tau_real;
    __shared__ T tau_imag;
    __shared__ C alpha_value;
    __shared__ uint32_t has_tail;

    if (threadIdx.x == 0)
        *((int32_t *)p.info) = 0;
    qr_barrier();
    if (p.m == 0 || p.n == 0)
        return;

    const uint32_t steps = p.m < p.n ? p.m : p.n;
    for (uint32_t k = 0; k < steps; ++k) {
        T local_scale = T(0);
        uint32_t local_tail = 0;
        for (uint64_t row = (uint64_t)k + threadIdx.x; row < p.m;
             row += NVK_CUSOLVER_GEQRF_THREADS) {
            const C value = a[row + (uint64_t)k * p.lda];
            const T abs_real = qr_abs(value.x);
            const T abs_imag = qr_abs(value.y);
            if (abs_real != abs_real || abs_real > local_scale)
                local_scale = abs_real;
            if (abs_imag != abs_imag || abs_imag > local_scale)
                local_scale = abs_imag;
            if (row > k && (value.x != T(0) || value.y != T(0)))
                local_tail = 1;
        }
        reduction[threadIdx.x] = local_scale;
        tail_flags[threadIdx.x] = local_tail;
        qr_barrier();
        for (uint32_t width = NVK_CUSOLVER_GEQRF_THREADS / 2;
             width != 0; width >>= 1) {
            if (threadIdx.x < width) {
                const T other = reduction[threadIdx.x + width];
                if (other != other ||
                    (reduction[threadIdx.x] == reduction[threadIdx.x] &&
                     other > reduction[threadIdx.x]))
                    reduction[threadIdx.x] = other;
                tail_flags[threadIdx.x] |= tail_flags[threadIdx.x + width];
            }
            qr_barrier();
        }
        if (threadIdx.x == 0) {
            scale = reduction[0];
            has_tail = tail_flags[0];
        }
        qr_barrier();

        T local_sum = T(0);
        if (scale != T(0)) {
            for (uint64_t row = (uint64_t)k + threadIdx.x; row < p.m;
                 row += NVK_CUSOLVER_GEQRF_THREADS) {
                const C value = a[row + (uint64_t)k * p.lda];
                const T real_scaled = value.x / scale;
                const T imag_scaled = value.y / scale;
                local_sum += real_scaled * real_scaled +
                             imag_scaled * imag_scaled;
            }
        }
        reduction[threadIdx.x] = local_sum;
        qr_barrier();
        for (uint32_t width = NVK_CUSOLVER_GEQRF_THREADS / 2;
             width != 0; width >>= 1) {
            if (threadIdx.x < width)
                reduction[threadIdx.x] += reduction[threadIdx.x + width];
            qr_barrier();
        }

        if (threadIdx.x == 0) {
            const C alpha = a[k + (uint64_t)k * p.lda];
            alpha_value = alpha;
            if (!has_tail && alpha.y == T(0)) {
                beta = alpha.x;
                tau_real = T(0);
                tau_imag = T(0);
            } else {
                const T norm = scale == T(0)
                    ? T(0) : scale * qr_sqrt(reduction[0]);
                beta = -qr_copysign(norm, alpha.x);
                tau_real = (beta - alpha.x) / beta;
                tau_imag = -alpha.y / beta;
            }
            const C reflector_tau = {tau_real, tau_imag};
            tau[k] = reflector_tau;
            const C diagonal = {beta, T(0)};
            a[k + (uint64_t)k * p.lda] = diagonal;
        }
        qr_barrier();

        if (tau_real != T(0) || tau_imag != T(0)) {
            const C denominator = {alpha_value.x - beta, alpha_value.y};
            for (uint64_t row = (uint64_t)k + 1 + threadIdx.x;
                 row < p.m; row += NVK_CUSOLVER_GEQRF_THREADS) {
                const uint64_t index = row + (uint64_t)k * p.lda;
                a[index] = qr_div(a[index], denominator);
            }
        }
        qr_barrier();

        /* QR applies H^H to A; H is I - tau * v * v^H. */
        const C reflector_tau_conjugate = {tau_real, -tau_imag};
        for (uint64_t column = (uint64_t)k + 1 + threadIdx.x;
             column < p.n; column += NVK_CUSOLVER_GEQRF_THREADS) {
            C dot = a[k + column * (uint64_t)p.lda];
            for (uint64_t row = (uint64_t)k + 1; row < p.m; ++row) {
                const C vector_value = a[row + (uint64_t)k * p.lda];
                const C matrix_value = a[row + column * (uint64_t)p.lda];
                dot = qr_add(dot,
                    qr_mul(qr_conj(vector_value), matrix_value));
            }
            dot = qr_mul(reflector_tau_conjugate, dot);
            const uint64_t top = k + column * (uint64_t)p.lda;
            a[top] = qr_sub(a[top], dot);
            for (uint64_t row = (uint64_t)k + 1; row < p.m; ++row) {
                const uint64_t index = row + column * (uint64_t)p.lda;
                a[index] = qr_sub(a[index], qr_mul(a[row + (uint64_t)k * p.lda], dot));
            }
        }
        qr_barrier();
    }
}

extern "C" __global__ void nvk_cusolver_cgeqrf(
    nvk_cusolver_geqrf_params params) {
    complex_geqrf<cuComplex>(params);
}

extern "C" __global__ void nvk_cusolver_zgeqrf(
    nvk_cusolver_geqrf_params params) {
    complex_geqrf<cuDoubleComplex>(params);
}
