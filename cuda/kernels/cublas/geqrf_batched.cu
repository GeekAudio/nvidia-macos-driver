#include "geqrf_batched_abi.h"
#include "../../include/cuComplex.h"

#define NVK_DEVICE static __attribute__((device, always_inline)) inline

template <typename C>
struct nvk_cublas_qr_real;
template <>
struct nvk_cublas_qr_real<cuComplex> { typedef float type; };
template <>
struct nvk_cublas_qr_real<cuDoubleComplex> { typedef double type; };

static_assert(sizeof(cuComplex) == 8, "cuBLAS batched C QR element ABI");
static_assert(sizeof(cuDoubleComplex) == 16,
              "cuBLAS batched Z QR element ABI");

NVK_DEVICE void cublas_qr_barrier() {
    asm volatile("bar.sync 0;" ::: "memory");
}
NVK_DEVICE float cublas_qr_abs(float value) { return __builtin_fabsf(value); }
NVK_DEVICE double cublas_qr_abs(double value) { return __builtin_fabs(value); }
NVK_DEVICE float cublas_qr_sqrt(float value) { return __builtin_sqrtf(value); }
NVK_DEVICE double cublas_qr_sqrt(double value) { return __builtin_sqrt(value); }
NVK_DEVICE float cublas_qr_copysign(float magnitude, float sign) {
    return __builtin_copysignf(magnitude, sign);
}
NVK_DEVICE double cublas_qr_copysign(double magnitude, double sign) {
    return __builtin_copysign(magnitude, sign);
}

template <typename C>
NVK_DEVICE C cublas_qr_add(C left, C right) {
    C result = {left.x + right.x, left.y + right.y};
    return result;
}
template <typename C>
NVK_DEVICE C cublas_qr_sub(C left, C right) {
    C result = {left.x - right.x, left.y - right.y};
    return result;
}
template <typename C>
NVK_DEVICE C cublas_qr_mul(C left, C right) {
    C result = {left.x * right.x - left.y * right.y,
                left.x * right.y + left.y * right.x};
    return result;
}
template <typename C>
NVK_DEVICE C cublas_qr_conj(C value) {
    C result = {value.x, -value.y};
    return result;
}
template <typename C>
NVK_DEVICE C cublas_qr_div(C numerator, C denominator) {
    typedef typename nvk_cublas_qr_real<C>::type T;
    C result;
    if (cublas_qr_abs(denominator.x) >= cublas_qr_abs(denominator.y)) {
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

template <typename T>
NVK_DEVICE void cublas_geqrf_batched_real(
    const nvk_cublas_geqrf_batched_params &p) {
    const uint32_t batch = (uint32_t)blockIdx.x;
    if (batch >= p.batch_size ||
        blockDim.x != NVK_CUBLAS_GEQRF_BATCHED_THREADS)
        return;

    const uint64_t *a_addresses = (const uint64_t *)(uintptr_t)p.a_array;
    const uint64_t *tau_addresses = (const uint64_t *)(uintptr_t)p.tau_array;
    T *a = (T *)(uintptr_t)a_addresses[batch];
    T *tau = (T *)(uintptr_t)tau_addresses[batch];
    __shared__ T reduction[NVK_CUBLAS_GEQRF_BATCHED_THREADS];
    __shared__ T scale;
    __shared__ T alpha_value;
    __shared__ T beta;
    __shared__ T reflector_tau;

    if (p.m == 0 || p.n == 0)
        return;
    const uint32_t steps = p.m < p.n ? p.m : p.n;
    for (uint32_t k = 0; k < steps; ++k) {
        T local_scale = T(0);
        for (uint64_t row = (uint64_t)k + threadIdx.x; row < p.m;
             row += NVK_CUBLAS_GEQRF_BATCHED_THREADS) {
            const T value = cublas_qr_abs(a[row + (uint64_t)k * p.lda]);
            if (value != value || value > local_scale)
                local_scale = value;
        }
        reduction[threadIdx.x] = local_scale;
        cublas_qr_barrier();
        for (uint32_t width = NVK_CUBLAS_GEQRF_BATCHED_THREADS / 2;
             width != 0; width >>= 1) {
            if (threadIdx.x < width) {
                const T other = reduction[threadIdx.x + width];
                if (other != other ||
                    (reduction[threadIdx.x] == reduction[threadIdx.x] &&
                     other > reduction[threadIdx.x]))
                    reduction[threadIdx.x] = other;
            }
            cublas_qr_barrier();
        }
        if (threadIdx.x == 0)
            scale = reduction[0];
        cublas_qr_barrier();

        T local_sum = T(0);
        if (scale != T(0)) {
            for (uint64_t row = (uint64_t)k + threadIdx.x; row < p.m;
                 row += NVK_CUBLAS_GEQRF_BATCHED_THREADS) {
                const T normalized = a[row + (uint64_t)k * p.lda] / scale;
                local_sum += normalized * normalized;
            }
        }
        reduction[threadIdx.x] = local_sum;
        cublas_qr_barrier();
        for (uint32_t width = NVK_CUBLAS_GEQRF_BATCHED_THREADS / 2;
             width != 0; width >>= 1) {
            if (threadIdx.x < width)
                reduction[threadIdx.x] += reduction[threadIdx.x + width];
            cublas_qr_barrier();
        }

        if (threadIdx.x == 0) {
            const T alpha = a[k + (uint64_t)k * p.lda];
            const T norm = scale == T(0) ? T(0) :
                           scale * cublas_qr_sqrt(reduction[0]);
            alpha_value = alpha;
            beta = norm == T(0) ? alpha :
                   (alpha != alpha ? alpha :
                    (alpha >= T(0) ? -norm : norm));
            reflector_tau = norm == T(0) ? T(0) :
                            (beta - alpha) / beta;
            tau[k] = reflector_tau;
            a[k + (uint64_t)k * p.lda] = beta;
        }
        cublas_qr_barrier();

        const T denominator = alpha_value - beta;
        if (reflector_tau != T(0)) {
            for (uint64_t row = (uint64_t)k + 1 + threadIdx.x;
                 row < p.m; row += NVK_CUBLAS_GEQRF_BATCHED_THREADS)
                a[row + (uint64_t)k * p.lda] /= denominator;
        }
        cublas_qr_barrier();

        for (uint64_t column = (uint64_t)k + 1 + threadIdx.x;
             column < p.n; column += NVK_CUBLAS_GEQRF_BATCHED_THREADS) {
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
        cublas_qr_barrier();
    }
}

template <typename C>
NVK_DEVICE void cublas_geqrf_batched_complex(
    const nvk_cublas_geqrf_batched_params &p) {
    typedef typename nvk_cublas_qr_real<C>::type T;
    const uint32_t batch = (uint32_t)blockIdx.x;
    if (batch >= p.batch_size ||
        blockDim.x != NVK_CUBLAS_GEQRF_BATCHED_THREADS)
        return;

    const uint64_t *a_addresses = (const uint64_t *)(uintptr_t)p.a_array;
    const uint64_t *tau_addresses = (const uint64_t *)(uintptr_t)p.tau_array;
    C *a = (C *)(uintptr_t)a_addresses[batch];
    C *tau = (C *)(uintptr_t)tau_addresses[batch];
    __shared__ T reduction[NVK_CUBLAS_GEQRF_BATCHED_THREADS];
    __shared__ uint32_t tail_flags[NVK_CUBLAS_GEQRF_BATCHED_THREADS];
    __shared__ T scale;
    __shared__ T beta;
    __shared__ T tau_real;
    __shared__ T tau_imag;
    __shared__ C alpha_value;
    __shared__ uint32_t has_tail;

    if (p.m == 0 || p.n == 0)
        return;
    const uint32_t steps = p.m < p.n ? p.m : p.n;
    for (uint32_t k = 0; k < steps; ++k) {
        T local_scale = T(0);
        uint32_t local_tail = 0;
        for (uint64_t row = (uint64_t)k + threadIdx.x; row < p.m;
             row += NVK_CUBLAS_GEQRF_BATCHED_THREADS) {
            const C value = a[row + (uint64_t)k * p.lda];
            const T abs_real = cublas_qr_abs(value.x);
            const T abs_imag = cublas_qr_abs(value.y);
            if (abs_real != abs_real || abs_real > local_scale)
                local_scale = abs_real;
            if (abs_imag != abs_imag || abs_imag > local_scale)
                local_scale = abs_imag;
            if (row > k && (value.x != T(0) || value.y != T(0)))
                local_tail = 1;
        }
        reduction[threadIdx.x] = local_scale;
        tail_flags[threadIdx.x] = local_tail;
        cublas_qr_barrier();
        for (uint32_t width = NVK_CUBLAS_GEQRF_BATCHED_THREADS / 2;
             width != 0; width >>= 1) {
            if (threadIdx.x < width) {
                const T other = reduction[threadIdx.x + width];
                if (other != other ||
                    (reduction[threadIdx.x] == reduction[threadIdx.x] &&
                     other > reduction[threadIdx.x]))
                    reduction[threadIdx.x] = other;
                tail_flags[threadIdx.x] |= tail_flags[threadIdx.x + width];
            }
            cublas_qr_barrier();
        }
        if (threadIdx.x == 0) {
            scale = reduction[0];
            has_tail = tail_flags[0];
        }
        cublas_qr_barrier();

        T local_sum = T(0);
        if (scale != T(0)) {
            for (uint64_t row = (uint64_t)k + threadIdx.x; row < p.m;
                 row += NVK_CUBLAS_GEQRF_BATCHED_THREADS) {
                const C value = a[row + (uint64_t)k * p.lda];
                const T real_scaled = value.x / scale;
                const T imag_scaled = value.y / scale;
                local_sum += real_scaled * real_scaled +
                             imag_scaled * imag_scaled;
            }
        }
        reduction[threadIdx.x] = local_sum;
        cublas_qr_barrier();
        for (uint32_t width = NVK_CUBLAS_GEQRF_BATCHED_THREADS / 2;
             width != 0; width >>= 1) {
            if (threadIdx.x < width)
                reduction[threadIdx.x] += reduction[threadIdx.x + width];
            cublas_qr_barrier();
        }

        if (threadIdx.x == 0) {
            const C alpha = a[k + (uint64_t)k * p.lda];
            alpha_value = alpha;
            if (!has_tail && alpha.y == T(0)) {
                beta = alpha.x;
                tau_real = T(0);
                tau_imag = T(0);
            } else {
                const T norm = scale == T(0) ? T(0) :
                               scale * cublas_qr_sqrt(reduction[0]);
                beta = -cublas_qr_copysign(norm, alpha.x);
                tau_real = (beta - alpha.x) / beta;
                tau_imag = -alpha.y / beta;
            }
            const C reflector_tau = {tau_real, tau_imag};
            tau[k] = reflector_tau;
            const C diagonal = {beta, T(0)};
            a[k + (uint64_t)k * p.lda] = diagonal;
        }
        cublas_qr_barrier();

        if (tau_real != T(0) || tau_imag != T(0)) {
            const C denominator = {alpha_value.x - beta, alpha_value.y};
            for (uint64_t row = (uint64_t)k + 1 + threadIdx.x;
                 row < p.m; row += NVK_CUBLAS_GEQRF_BATCHED_THREADS) {
                const uint64_t index = row + (uint64_t)k * p.lda;
                a[index] = cublas_qr_div(a[index], denominator);
            }
        }
        cublas_qr_barrier();

        const C reflector_tau_conjugate = {tau_real, -tau_imag};
        for (uint64_t column = (uint64_t)k + 1 + threadIdx.x;
             column < p.n; column += NVK_CUBLAS_GEQRF_BATCHED_THREADS) {
            C dot = a[k + column * (uint64_t)p.lda];
            for (uint64_t row = (uint64_t)k + 1; row < p.m; ++row) {
                const C vector_value = a[row + (uint64_t)k * p.lda];
                const C matrix_value = a[row + column * (uint64_t)p.lda];
                dot = cublas_qr_add(dot,
                    cublas_qr_mul(cublas_qr_conj(vector_value), matrix_value));
            }
            dot = cublas_qr_mul(reflector_tau_conjugate, dot);
            const uint64_t top = k + column * (uint64_t)p.lda;
            a[top] = cublas_qr_sub(a[top], dot);
            for (uint64_t row = (uint64_t)k + 1; row < p.m; ++row) {
                const uint64_t index = row + column * (uint64_t)p.lda;
                a[index] = cublas_qr_sub(
                    a[index], cublas_qr_mul(a[row + (uint64_t)k * p.lda], dot));
            }
        }
        cublas_qr_barrier();
    }
}

#ifndef NVK_CUBLAS_GELS_ONLY
extern "C" __global__ void nvk_cublas_sgeqrf_batched(
    nvk_cublas_geqrf_batched_params params) {
    cublas_geqrf_batched_real<float>(params);
}
extern "C" __global__ void nvk_cublas_dgeqrf_batched(
    nvk_cublas_geqrf_batched_params params) {
    cublas_geqrf_batched_real<double>(params);
}
extern "C" __global__ void nvk_cublas_cgeqrf_batched(
    nvk_cublas_geqrf_batched_params params) {
    cublas_geqrf_batched_complex<cuComplex>(params);
}
extern "C" __global__ void nvk_cublas_zgeqrf_batched(
    nvk_cublas_geqrf_batched_params params) {
    cublas_geqrf_batched_complex<cuDoubleComplex>(params);
}
#endif
