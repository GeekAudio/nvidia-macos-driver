#define NVK_CUBLAS_GELS_ONLY 1
#include "geqrf_batched.cu"
#include "gels_batched_abi.h"

template <typename T>
NVK_DEVICE void cublas_gels_batched_real(
    const nvk_cublas_gels_batched_params &p) {
    const uint32_t batch = (uint32_t)blockIdx.x;
    if (batch >= p.batch_size ||
        blockDim.x != NVK_CUBLAS_GELS_BATCHED_THREADS)
        return;

    int *dev_info = (int *)(uintptr_t)p.dev_info_array;
    if (p.n == 0) {
        if (threadIdx.x == 0 && dev_info)
            dev_info[batch] = 0;
        return;
    }
    const uint64_t *a_addresses = (const uint64_t *)(uintptr_t)p.a_array;
    const uint64_t *c_addresses = (const uint64_t *)(uintptr_t)p.c_array;
    T *a = (T *)(uintptr_t)a_addresses[batch];
    T *c = p.nrhs ? (T *)(uintptr_t)c_addresses[batch] : (T *)0;
    __shared__ T reduction[NVK_CUBLAS_GELS_BATCHED_THREADS];
    __shared__ T scale;
    __shared__ T alpha_value;
    __shared__ T beta;
    __shared__ T reflector_tau;
    __shared__ uint32_t singular_diagonal;

    for (uint32_t k = 0; k < p.n; ++k) {
        T local_scale = T(0);
        for (uint64_t row = (uint64_t)k + threadIdx.x; row < p.m;
             row += NVK_CUBLAS_GELS_BATCHED_THREADS) {
            const T value = cublas_qr_abs(a[row + (uint64_t)k * p.lda]);
            if (value != value || value > local_scale)
                local_scale = value;
        }
        reduction[threadIdx.x] = local_scale;
        cublas_qr_barrier();
        for (uint32_t width = NVK_CUBLAS_GELS_BATCHED_THREADS / 2;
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
                 row += NVK_CUBLAS_GELS_BATCHED_THREADS) {
                const T normalized = a[row + (uint64_t)k * p.lda] / scale;
                local_sum += normalized * normalized;
            }
        }
        reduction[threadIdx.x] = local_sum;
        cublas_qr_barrier();
        for (uint32_t width = NVK_CUBLAS_GELS_BATCHED_THREADS / 2;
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
            a[k + (uint64_t)k * p.lda] = beta;
        }
        cublas_qr_barrier();

        if (reflector_tau != T(0)) {
            const T denominator = alpha_value - beta;
            for (uint64_t row = (uint64_t)k + 1 + threadIdx.x; row < p.m;
                 row += NVK_CUBLAS_GELS_BATCHED_THREADS)
                a[row + (uint64_t)k * p.lda] /= denominator;
        }
        cublas_qr_barrier();

        for (uint64_t column = (uint64_t)k + 1 + threadIdx.x; column < p.n;
             column += NVK_CUBLAS_GELS_BATCHED_THREADS) {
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
        for (uint64_t rhs = threadIdx.x; rhs < p.nrhs;
             rhs += NVK_CUBLAS_GELS_BATCHED_THREADS) {
            T dot = c[k + rhs * (uint64_t)p.ldc];
            for (uint64_t row = (uint64_t)k + 1; row < p.m; ++row)
                dot += a[row + (uint64_t)k * p.lda] *
                       c[row + rhs * (uint64_t)p.ldc];
            dot *= reflector_tau;
            c[k + rhs * (uint64_t)p.ldc] -= dot;
            for (uint64_t row = (uint64_t)k + 1; row < p.m; ++row)
                c[row + rhs * (uint64_t)p.ldc] -=
                    a[row + (uint64_t)k * p.lda] * dot;
        }
        cublas_qr_barrier();
    }

    if (threadIdx.x == 0) {
        singular_diagonal = 0;
        for (uint32_t row = 0; row < p.n; ++row) {
            if (a[row + (uint64_t)row * p.lda] == T(0)) {
                singular_diagonal = row + 1;
                break;
            }
        }
        if (dev_info)
            dev_info[batch] = (int)singular_diagonal;
    }
    cublas_qr_barrier();

    if (singular_diagonal == 0) {
        for (uint64_t rhs = threadIdx.x; rhs < p.nrhs;
             rhs += NVK_CUBLAS_GELS_BATCHED_THREADS) {
            for (uint32_t row = p.n; row != 0; --row) {
                const uint32_t i = row - 1;
                T value = c[i + rhs * (uint64_t)p.ldc];
                for (uint32_t column = i + 1; column < p.n; ++column)
                    value -= a[i + (uint64_t)column * p.lda] *
                             c[column + rhs * (uint64_t)p.ldc];
                c[i + rhs * (uint64_t)p.ldc] =
                    value / a[i + (uint64_t)i * p.lda];
            }
        }
    }
}

template <typename C>
NVK_DEVICE void cublas_gels_batched_complex(
    const nvk_cublas_gels_batched_params &p) {
    typedef typename nvk_cublas_qr_real<C>::type T;
    const uint32_t batch = (uint32_t)blockIdx.x;
    if (batch >= p.batch_size ||
        blockDim.x != NVK_CUBLAS_GELS_BATCHED_THREADS)
        return;

    int *dev_info = (int *)(uintptr_t)p.dev_info_array;
    if (p.n == 0) {
        if (threadIdx.x == 0 && dev_info)
            dev_info[batch] = 0;
        return;
    }
    const uint64_t *a_addresses = (const uint64_t *)(uintptr_t)p.a_array;
    const uint64_t *c_addresses = (const uint64_t *)(uintptr_t)p.c_array;
    C *a = (C *)(uintptr_t)a_addresses[batch];
    C *c = p.nrhs ? (C *)(uintptr_t)c_addresses[batch] : (C *)0;
    __shared__ T reduction[NVK_CUBLAS_GELS_BATCHED_THREADS];
    __shared__ uint32_t tail_flags[NVK_CUBLAS_GELS_BATCHED_THREADS];
    __shared__ T scale;
    __shared__ T beta;
    __shared__ T tau_real;
    __shared__ T tau_imag;
    __shared__ C alpha_value;
    __shared__ uint32_t has_tail;
    __shared__ uint32_t singular_diagonal;

    for (uint32_t k = 0; k < p.n; ++k) {
        T local_scale = T(0);
        uint32_t local_tail = 0;
        for (uint64_t row = (uint64_t)k + threadIdx.x; row < p.m;
             row += NVK_CUBLAS_GELS_BATCHED_THREADS) {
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
        for (uint32_t width = NVK_CUBLAS_GELS_BATCHED_THREADS / 2;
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
                 row += NVK_CUBLAS_GELS_BATCHED_THREADS) {
                const C value = a[row + (uint64_t)k * p.lda];
                const T real_scaled = value.x / scale;
                const T imag_scaled = value.y / scale;
                local_sum += real_scaled * real_scaled +
                             imag_scaled * imag_scaled;
            }
        }
        reduction[threadIdx.x] = local_sum;
        cublas_qr_barrier();
        for (uint32_t width = NVK_CUBLAS_GELS_BATCHED_THREADS / 2;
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
            const C diagonal = {beta, T(0)};
            a[k + (uint64_t)k * p.lda] = diagonal;
        }
        cublas_qr_barrier();

        if (tau_real != T(0) || tau_imag != T(0)) {
            const C denominator = {alpha_value.x - beta, alpha_value.y};
            for (uint64_t row = (uint64_t)k + 1 + threadIdx.x; row < p.m;
                 row += NVK_CUBLAS_GELS_BATCHED_THREADS) {
                const uint64_t index = row + (uint64_t)k * p.lda;
                a[index] = cublas_qr_div(a[index], denominator);
            }
        }
        cublas_qr_barrier();

        const C reflector_tau_conjugate = {tau_real, -tau_imag};
        for (uint64_t column = (uint64_t)k + 1 + threadIdx.x;
             column < p.n; column += NVK_CUBLAS_GELS_BATCHED_THREADS) {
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
        for (uint64_t rhs = threadIdx.x; rhs < p.nrhs;
             rhs += NVK_CUBLAS_GELS_BATCHED_THREADS) {
            C dot = c[k + rhs * (uint64_t)p.ldc];
            for (uint64_t row = (uint64_t)k + 1; row < p.m; ++row) {
                const C vector_value = a[row + (uint64_t)k * p.lda];
                dot = cublas_qr_add(dot, cublas_qr_mul(
                    cublas_qr_conj(vector_value),
                    c[row + rhs * (uint64_t)p.ldc]));
            }
            dot = cublas_qr_mul(reflector_tau_conjugate, dot);
            const uint64_t top = k + rhs * (uint64_t)p.ldc;
            c[top] = cublas_qr_sub(c[top], dot);
            for (uint64_t row = (uint64_t)k + 1; row < p.m; ++row) {
                const uint64_t index = row + rhs * (uint64_t)p.ldc;
                c[index] = cublas_qr_sub(
                    c[index], cublas_qr_mul(a[row + (uint64_t)k * p.lda], dot));
            }
        }
        cublas_qr_barrier();
    }

    if (threadIdx.x == 0) {
        singular_diagonal = 0;
        for (uint32_t row = 0; row < p.n; ++row) {
            const C diagonal = a[row + (uint64_t)row * p.lda];
            if (diagonal.x == T(0) && diagonal.y == T(0)) {
                singular_diagonal = row + 1;
                break;
            }
        }
        if (dev_info)
            dev_info[batch] = (int)singular_diagonal;
    }
    cublas_qr_barrier();

    if (singular_diagonal == 0) {
        for (uint64_t rhs = threadIdx.x; rhs < p.nrhs;
             rhs += NVK_CUBLAS_GELS_BATCHED_THREADS) {
            for (uint32_t row = p.n; row != 0; --row) {
                const uint32_t i = row - 1;
                C value = c[i + rhs * (uint64_t)p.ldc];
                for (uint32_t column = i + 1; column < p.n; ++column)
                    value = cublas_qr_sub(value, cublas_qr_mul(
                        a[i + (uint64_t)column * p.lda],
                        c[column + rhs * (uint64_t)p.ldc]));
                const C diagonal = a[i + (uint64_t)i * p.lda];
                C solved = {value.x / diagonal.x, value.y / diagonal.x};
                c[i + rhs * (uint64_t)p.ldc] = solved;
            }
        }
    }
}

extern "C" __global__ void nvk_cublas_sgels_batched(
    nvk_cublas_gels_batched_params params) {
    cublas_gels_batched_real<float>(params);
}
extern "C" __global__ void nvk_cublas_dgels_batched(
    nvk_cublas_gels_batched_params params) {
    cublas_gels_batched_real<double>(params);
}
extern "C" __global__ void nvk_cublas_cgels_batched(
    nvk_cublas_gels_batched_params params) {
    cublas_gels_batched_complex<cuComplex>(params);
}
extern "C" __global__ void nvk_cublas_zgels_batched(
    nvk_cublas_gels_batched_params params) {
    cublas_gels_batched_complex<cuDoubleComplex>(params);
}
