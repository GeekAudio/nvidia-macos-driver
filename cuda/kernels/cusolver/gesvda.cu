#include "gesvda_abi.h"
#include "../../include/cuComplex.h"

#define NVK_DEVICE __attribute__((device, always_inline)) inline

template <typename S> struct gesvda_traits;

template <> struct gesvda_traits<float> {
    typedef float real_type;
    NVK_DEVICE static float zero() { return 0.0f; }
    NVK_DEVICE static float one() { return 1.0f; }
    NVK_DEVICE static float real(float x) { return x; }
    NVK_DEVICE static float from_real(float x) { return x; }
    NVK_DEVICE static float from_components(float x, float) { return x; }
    NVK_DEVICE static float conjugate(float x) { return x; }
    NVK_DEVICE static float add(float x, float y) { return x + y; }
    NVK_DEVICE static float subtract(float x, float y) { return x - y; }
    NVK_DEVICE static float multiply(float x, float y) { return x * y; }
    NVK_DEVICE static float scale(float x, float y) { return x * y; }
    NVK_DEVICE static float dot_real(float x, float y) { return x * y; }
    NVK_DEVICE static float dot_imag(float, float) { return 0.0f; }
    NVK_DEVICE static float magnitude(float x) { return __builtin_fabsf(x); }
    NVK_DEVICE static float abs2(float x) { return x * x; }
    NVK_DEVICE static float root(float x) { return __builtin_sqrtf(x); }
    NVK_DEVICE static float epsilon() { return 0x1.0p-23f; }
    NVK_DEVICE static void swap(float *x, float *y) {
        const float temporary = *x;
        *x = *y;
        *y = temporary;
    }
};

template <> struct gesvda_traits<double> {
    typedef double real_type;
    NVK_DEVICE static double zero() { return 0.0; }
    NVK_DEVICE static double one() { return 1.0; }
    NVK_DEVICE static double real(double x) { return x; }
    NVK_DEVICE static double from_real(double x) { return x; }
    NVK_DEVICE static double from_components(double x, double) { return x; }
    NVK_DEVICE static double conjugate(double x) { return x; }
    NVK_DEVICE static double add(double x, double y) { return x + y; }
    NVK_DEVICE static double subtract(double x, double y) { return x - y; }
    NVK_DEVICE static double multiply(double x, double y) { return x * y; }
    NVK_DEVICE static double scale(double x, double y) { return x * y; }
    NVK_DEVICE static double dot_real(double x, double y) { return x * y; }
    NVK_DEVICE static double dot_imag(double, double) { return 0.0; }
    NVK_DEVICE static double magnitude(double x) { return __builtin_fabs(x); }
    NVK_DEVICE static double abs2(double x) { return x * x; }
    NVK_DEVICE static double root(double x) { return __builtin_sqrt(x); }
    NVK_DEVICE static double epsilon() { return 0x1.0p-52; }
    NVK_DEVICE static void swap(double *x, double *y) {
        const double temporary = *x;
        *x = *y;
        *y = temporary;
    }
};

template <> struct gesvda_traits<cuComplex> {
    typedef float real_type;
    NVK_DEVICE static cuComplex zero() { return {0.0f, 0.0f}; }
    NVK_DEVICE static cuComplex one() { return {1.0f, 0.0f}; }
    NVK_DEVICE static float real(cuComplex x) { return x.x; }
    NVK_DEVICE static cuComplex from_real(float x) { return {x, 0.0f}; }
    NVK_DEVICE static cuComplex from_components(float x, float y) { return {x, y}; }
    NVK_DEVICE static cuComplex conjugate(cuComplex x) { return {x.x, -x.y}; }
    NVK_DEVICE static cuComplex add(cuComplex x, cuComplex y) {
        return {x.x + y.x, x.y + y.y};
    }
    NVK_DEVICE static cuComplex subtract(cuComplex x, cuComplex y) {
        return {x.x - y.x, x.y - y.y};
    }
    NVK_DEVICE static cuComplex multiply(cuComplex x, cuComplex y) {
        return {x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x};
    }
    NVK_DEVICE static cuComplex scale(cuComplex x, float y) {
        return {x.x * y, x.y * y};
    }
    NVK_DEVICE static float dot_real(cuComplex x, cuComplex y) {
        return x.x * y.x + x.y * y.y;
    }
    NVK_DEVICE static float dot_imag(cuComplex x, cuComplex y) {
        return x.x * y.y - x.y * y.x;
    }
    NVK_DEVICE static float magnitude(cuComplex x) {
        const float ax = __builtin_fabsf(x.x);
        const float ay = __builtin_fabsf(x.y);
        const float largest = ax > ay ? ax : ay;
        const float smallest = ax > ay ? ay : ax;
        return largest == 0.0f ? 0.0f :
            largest * __builtin_sqrtf(1.0f + (smallest / largest) *
                                                   (smallest / largest));
    }
    NVK_DEVICE static float abs2(cuComplex x) { return x.x * x.x + x.y * x.y; }
    NVK_DEVICE static float root(float x) { return __builtin_sqrtf(x); }
    NVK_DEVICE static float epsilon() { return 0x1.0p-23f; }
    NVK_DEVICE static void swap(cuComplex *x, cuComplex *y) {
        const float real_part = x->x;
        const float imag_part = x->y;
        x->x = y->x;
        x->y = y->y;
        y->x = real_part;
        y->y = imag_part;
    }
};

template <> struct gesvda_traits<cuDoubleComplex> {
    typedef double real_type;
    NVK_DEVICE static cuDoubleComplex zero() { return {0.0, 0.0}; }
    NVK_DEVICE static cuDoubleComplex one() { return {1.0, 0.0}; }
    NVK_DEVICE static double real(cuDoubleComplex x) { return x.x; }
    NVK_DEVICE static cuDoubleComplex from_real(double x) { return {x, 0.0}; }
    NVK_DEVICE static cuDoubleComplex from_components(double x, double y) {
        return {x, y};
    }
    NVK_DEVICE static cuDoubleComplex conjugate(cuDoubleComplex x) {
        return {x.x, -x.y};
    }
    NVK_DEVICE static cuDoubleComplex add(cuDoubleComplex x, cuDoubleComplex y) {
        return {x.x + y.x, x.y + y.y};
    }
    NVK_DEVICE static cuDoubleComplex subtract(cuDoubleComplex x, cuDoubleComplex y) {
        return {x.x - y.x, x.y - y.y};
    }
    NVK_DEVICE static cuDoubleComplex multiply(cuDoubleComplex x,
                                                cuDoubleComplex y) {
        return {x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x};
    }
    NVK_DEVICE static cuDoubleComplex scale(cuDoubleComplex x, double y) {
        return {x.x * y, x.y * y};
    }
    NVK_DEVICE static double dot_real(cuDoubleComplex x, cuDoubleComplex y) {
        return x.x * y.x + x.y * y.y;
    }
    NVK_DEVICE static double dot_imag(cuDoubleComplex x, cuDoubleComplex y) {
        return x.x * y.y - x.y * y.x;
    }
    NVK_DEVICE static double magnitude(cuDoubleComplex x) {
        const double ax = __builtin_fabs(x.x);
        const double ay = __builtin_fabs(x.y);
        const double largest = ax > ay ? ax : ay;
        const double smallest = ax > ay ? ay : ax;
        return largest == 0.0 ? 0.0 :
            largest * __builtin_sqrt(1.0 + (smallest / largest) *
                                                  (smallest / largest));
    }
    NVK_DEVICE static double abs2(cuDoubleComplex x) {
        return x.x * x.x + x.y * x.y;
    }
    NVK_DEVICE static double root(double x) { return __builtin_sqrt(x); }
    NVK_DEVICE static double epsilon() { return 0x1.0p-52; }
    NVK_DEVICE static void swap(cuDoubleComplex *x, cuDoubleComplex *y) {
        const double real_part = x->x;
        const double imag_part = x->y;
        x->x = y->x;
        x->y = y->y;
        y->x = real_part;
        y->y = imag_part;
    }
};

NVK_DEVICE void gesvda_barrier() {
    asm volatile("bar.sync 0;" ::: "memory");
}

template <typename R>
NVK_DEVICE void gesvda_reduce(R *alpha, R *beta, R *gamma_real,
                              R *gamma_imag) {
    gesvda_barrier();
    for (uint32_t offset = NVK_CUSOLVER_GESVDA_THREADS / 2;
         offset; offset >>= 1) {
        if (threadIdx.x < offset) {
            alpha[threadIdx.x] += alpha[threadIdx.x + offset];
            beta[threadIdx.x] += beta[threadIdx.x + offset];
            gamma_real[threadIdx.x] += gamma_real[threadIdx.x + offset];
            gamma_imag[threadIdx.x] += gamma_imag[threadIdx.x + offset];
        }
        gesvda_barrier();
    }
}

template <typename R>
NVK_DEVICE void gesvda_reduce_one(R *value) {
    gesvda_barrier();
    for (uint32_t offset = NVK_CUSOLVER_GESVDA_THREADS / 2;
         offset; offset >>= 1) {
        if (threadIdx.x < offset)
            value[threadIdx.x] += value[threadIdx.x + offset];
        gesvda_barrier();
    }
}

template <typename S>
NVK_DEVICE void gesvda_kernel(const nvk_cusolver_gesvda_params &p) {
    typedef gesvda_traits<S> T;
    typedef typename T::real_type R;
    if (threadIdx.x >= NVK_CUSOLVER_GESVDA_THREADS || blockIdx.x >= p.batch_size)
        return;

    const uint32_t lane = threadIdx.x;
    const uint32_t batch = blockIdx.x;
    const bool vectors = p.jobz != 0;
    const uint64_t matrix_elements = (uint64_t)p.m * p.n;
    const uint64_t right_elements = (uint64_t)p.n * p.n;
    const S *a = (const S *)p.a + (uint64_t)batch * p.stride_a;
    S *b = (S *)p.work + (uint64_t)batch * p.workspace_per_batch;
    S *right = b + matrix_elements;
    R *singular = (R *)(b + matrix_elements + right_elements);
    R *out_s = (R *)p.s + (uint64_t)batch * p.stride_s;
    S *out_u = vectors ? (S *)p.u + (uint64_t)batch * p.stride_u : (S *)0;
    S *out_v = vectors ? (S *)p.v + (uint64_t)batch * p.stride_v : (S *)0;
    int32_t *out_info = (int32_t *)p.info + batch;

    __shared__ R reduce_alpha[NVK_CUSOLVER_GESVDA_THREADS];
    __shared__ R reduce_beta[NVK_CUSOLVER_GESVDA_THREADS];
    __shared__ R reduce_gamma_real[NVK_CUSOLVER_GESVDA_THREADS];
    __shared__ R reduce_gamma_imag[NVK_CUSOLVER_GESVDA_THREADS];
    __shared__ R rotation[3];
    __shared__ S phase;
    __shared__ uint32_t active;
    __shared__ uint32_t sweep_changed;
    __shared__ uint32_t converged;
    __shared__ uint32_t sort_index;
    __shared__ uint32_t fallback_row;

    for (uint64_t index = lane; index < matrix_elements;
         index += NVK_CUSOLVER_GESVDA_THREADS) {
        const uint32_t row = (uint32_t)(index % p.m);
        const uint32_t column = (uint32_t)(index / p.m);
        b[index] = a[row + (uint64_t)column * p.lda];
    }
    for (uint64_t index = lane; index < right_elements;
         index += NVK_CUSOLVER_GESVDA_THREADS) {
        const uint32_t row = (uint32_t)(index % p.n);
        const uint32_t column = (uint32_t)(index / p.n);
        right[index] = row == column ? T::one() : T::zero();
    }
    gesvda_barrier();

    if (lane == 0)
        converged = 0;
    gesvda_barrier();
    for (uint32_t sweep = 0; sweep < 64; ++sweep) {
        if (lane == 0)
            sweep_changed = 0;
        gesvda_barrier();

        for (uint32_t left = 0; left + 1 < p.n; ++left) {
            for (uint32_t right_column = left + 1;
                 right_column < p.n; ++right_column) {
                R local_alpha = R(0), local_beta = R(0);
                R local_gamma_real = R(0), local_gamma_imag = R(0);
                for (uint64_t row = lane; row < p.m;
                     row += NVK_CUSOLVER_GESVDA_THREADS) {
                    const S x = b[row + (uint64_t)left * p.m];
                    const S y = b[row + (uint64_t)right_column * p.m];
                    local_alpha += T::abs2(x);
                    local_beta += T::abs2(y);
                    local_gamma_real += T::dot_real(x, y);
                    local_gamma_imag += T::dot_imag(x, y);
                }
                reduce_alpha[lane] = local_alpha;
                reduce_beta[lane] = local_beta;
                reduce_gamma_real[lane] = local_gamma_real;
                reduce_gamma_imag[lane] = local_gamma_imag;
                gesvda_reduce(reduce_alpha, reduce_beta, reduce_gamma_real,
                              reduce_gamma_imag);

                if (lane == 0) {
                    const R alpha = reduce_alpha[0];
                    const R beta = reduce_beta[0];
                    const R gamma_real = reduce_gamma_real[0];
                    const R gamma_imag = reduce_gamma_imag[0];
                    const R gamma_magnitude = T::root(
                        gamma_real * gamma_real + gamma_imag * gamma_imag);
                    const R threshold = T::epsilon() *
                        T::root(alpha) * T::root(beta) * R(2);
                    active = gamma_magnitude > threshold;
                    if (active) {
                        const R zeta = (beta - alpha) /
                            (R(2) * gamma_magnitude);
                        const R absolute_zeta = zeta < R(0) ? -zeta : zeta;
                        const R sign = zeta < R(0) ? R(-1) : R(1);
                        const R reciprocal = absolute_zeta > R(1)
                            ? (R(1) / absolute_zeta) /
                                  (R(1) + T::root(R(1) +
                                      R(1) / (absolute_zeta * absolute_zeta)))
                            : sign / (absolute_zeta +
                                      T::root(R(1) + absolute_zeta * absolute_zeta));
                        const R tangent = sign * reciprocal;
                        const R cosine = R(1) / T::root(R(1) + tangent * tangent);
                        rotation[0] = cosine;
                        rotation[1] = tangent * cosine;
                        rotation[2] = gamma_magnitude;
                        phase = T::from_components(gamma_real / gamma_magnitude,
                                                   gamma_imag / gamma_magnitude);
                        sweep_changed = 1;
                    }
                }
                gesvda_barrier();

                if (active) {
                    const R cosine = rotation[0];
                    const R sine = rotation[1];
                    const S conjugate_phase = T::conjugate(phase);
                    for (uint64_t row = lane; row < p.m;
                         row += NVK_CUSOLVER_GESVDA_THREADS) {
                        const uint64_t left_index = row + (uint64_t)left * p.m;
                        const uint64_t right_index = row +
                            (uint64_t)right_column * p.m;
                        const S x = b[left_index];
                        const S y = b[right_index];
                        const S rotated_y = T::multiply(conjugate_phase, y);
                        b[left_index] = T::subtract(T::scale(x, cosine),
                                                    T::scale(rotated_y, sine));
                        b[right_index] = T::add(T::scale(x, sine),
                                                T::scale(rotated_y, cosine));
                    }
                    for (uint64_t row = lane; row < p.n;
                         row += NVK_CUSOLVER_GESVDA_THREADS) {
                        const uint64_t left_index = row + (uint64_t)left * p.n;
                        const uint64_t right_index = row +
                            (uint64_t)right_column * p.n;
                        const S x = right[left_index];
                        const S y = right[right_index];
                        const S rotated_y = T::multiply(conjugate_phase, y);
                        right[left_index] = T::subtract(T::scale(x, cosine),
                                                        T::scale(rotated_y, sine));
                        right[right_index] = T::add(T::scale(x, sine),
                                                    T::scale(rotated_y, cosine));
                    }
                }
                gesvda_barrier();
            }
        }
        if (lane == 0 && !sweep_changed)
            converged = 1;
        gesvda_barrier();
        if (converged)
            break;
    }

    if (lane == 0) {
        for (uint32_t column = 0; column < p.n; ++column) {
            R sum = R(0);
            for (uint64_t row = 0; row < p.m; ++row)
                sum += T::abs2(b[row + (uint64_t)column * p.m]);
            singular[column] = T::root(sum);
        }
    }
    gesvda_barrier();

    for (uint32_t column = 0; column < p.n; ++column) {
        if (lane == 0) {
            uint32_t largest = column;
            for (uint32_t candidate = column + 1; candidate < p.n; ++candidate)
                if (singular[candidate] > singular[largest])
                    largest = candidate;
            sort_index = largest;
            if (largest != column) {
                const R temporary = singular[column];
                singular[column] = singular[largest];
                singular[largest] = temporary;
            }
        }
        gesvda_barrier();
        const uint32_t largest = sort_index;
        if (largest != column) {
            for (uint64_t row = lane; row < p.m;
                 row += NVK_CUSOLVER_GESVDA_THREADS) {
                const uint64_t first = row + (uint64_t)column * p.m;
                const uint64_t second = row + (uint64_t)largest * p.m;
                T::swap(&b[first], &b[second]);
            }
            for (uint64_t row = lane; row < p.n;
                 row += NVK_CUSOLVER_GESVDA_THREADS) {
                const uint64_t first = row + (uint64_t)column * p.n;
                const uint64_t second = row + (uint64_t)largest * p.n;
                T::swap(&right[first], &right[second]);
            }
        }
        gesvda_barrier();
    }

    for (uint32_t column = 0; column < p.rank; ++column) {
        const R sigma = singular[column];
        if (lane == 0)
            out_s[column] = sigma;
        const R maximum_sigma = singular[0];
        const R zero_threshold = T::epsilon() * maximum_sigma *
            R(p.m > p.n ? p.m : p.n);
        if (sigma > zero_threshold) {
            for (uint64_t row = lane; row < p.m;
                 row += NVK_CUSOLVER_GESVDA_THREADS)
                b[row + (uint64_t)column * p.m] =
                    T::scale(b[row + (uint64_t)column * p.m], R(1) / sigma);
        } else {
            if (lane == 0) {
                R best_norm = R(-1);
                fallback_row = 0;
                for (uint32_t candidate = 0; candidate < p.m; ++candidate) {
                    R projected = R(0);
                    for (uint32_t previous = 0; previous < column; ++previous)
                        projected += T::abs2(
                            b[candidate + (uint64_t)previous * p.m]);
                    const R candidate_norm = R(1) - projected;
                    if (candidate_norm > best_norm) {
                        best_norm = candidate_norm;
                        fallback_row = candidate;
                    }
                }
                rotation[0] = T::root(best_norm > R(0) ? best_norm : R(1));
            }
            gesvda_barrier();
            const uint32_t basis = fallback_row;
            const R inverse_norm = R(1) / rotation[0];
            for (uint64_t row = lane; row < p.m;
                 row += NVK_CUSOLVER_GESVDA_THREADS) {
                S projection = T::zero();
                for (uint32_t previous = 0; previous < column; ++previous) {
                    const S coefficient = T::conjugate(
                        b[basis + (uint64_t)previous * p.m]);
                    projection = T::add(projection, T::multiply(
                        b[row + (uint64_t)previous * p.m], coefficient));
                }
                const S basis_value = row == basis ? T::one() : T::zero();
                b[row + (uint64_t)column * p.m] = T::scale(
                    T::subtract(basis_value, projection), inverse_norm);
            }
        }
        if (vectors) {
            for (uint64_t row = lane; row < p.m;
                 row += NVK_CUSOLVER_GESVDA_THREADS)
                out_u[row + (uint64_t)column * p.ldu] =
                    b[row + (uint64_t)column * p.m];
            for (uint64_t row = lane; row < p.n;
                 row += NVK_CUSOLVER_GESVDA_THREADS)
                out_v[row + (uint64_t)column * p.ldv] =
                    right[row + (uint64_t)column * p.n];
        }
        gesvda_barrier();
    }

    if (p.compute_residual) {
        R local_residual = R(0);
        if (p.rank == p.n) {
            for (uint64_t index = lane; index < matrix_elements;
                 index += NVK_CUSOLVER_GESVDA_THREADS) {
                const uint32_t row = (uint32_t)(index % p.m);
                const uint32_t column = (uint32_t)(index / p.m);
                S reconstructed = T::zero();
                for (uint32_t k = 0; k < p.rank; ++k) {
                    const S left = b[row + (uint64_t)k * p.m];
                    const S right_value = T::conjugate(
                        right[column + (uint64_t)k * p.n]);
                    reconstructed = T::add(reconstructed, T::scale(
                        T::multiply(left, right_value), out_s[k]));
                }
                const S difference = T::subtract(
                    a[row + (uint64_t)column * p.lda], reconstructed);
                local_residual += T::abs2(difference);
            }
        } else {
            if (lane == 0) {
                R reconstruction_norm_squared = R(0);
                R singular_norm_squared = R(0);
                for (uint32_t column = 0; column < p.rank; ++column) {
                    R left_norm_squared = R(0);
                    for (uint64_t row = 0; row < p.m; ++row)
                        left_norm_squared += T::abs2(
                            b[row + (uint64_t)column * p.m]);
                    const R sigma_squared = singular[column] * singular[column];
                    reconstruction_norm_squared += sigma_squared *
                                                   left_norm_squared;
                    singular_norm_squared += sigma_squared;
                }
                const R residual_difference =
                    T::root(reconstruction_norm_squared) -
                    T::root(singular_norm_squared);
                local_residual = residual_difference;
            }
        }
        reduce_alpha[lane] = local_residual;
        gesvda_reduce_one(reduce_alpha);
        if (lane == 0)
            ((double *)p.residual)[batch] =
                (double)T::root(reduce_alpha[0]);
    }

    if (lane == 0)
        *out_info = converged ? 0 : (int32_t)p.n + 1;
}

extern "C" __attribute__((global)) void nvk_cusolver_sgesvda_f32(
    const nvk_cusolver_gesvda_params p) {
    gesvda_kernel<float>(p);
}
extern "C" __attribute__((global)) void nvk_cusolver_sgesvda_f64(
    const nvk_cusolver_gesvda_params p) {
    gesvda_kernel<double>(p);
}
extern "C" __attribute__((global)) void nvk_cusolver_sgesvda_c32(
    const nvk_cusolver_gesvda_params p) {
    gesvda_kernel<cuComplex>(p);
}
extern "C" __attribute__((global)) void nvk_cusolver_sgesvda_c64(
    const nvk_cusolver_gesvda_params p) {
    gesvda_kernel<cuDoubleComplex>(p);
}
