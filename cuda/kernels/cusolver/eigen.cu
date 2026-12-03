#include "eigen_abi.h"
#include "../../include/cuComplex.h"

#define NVK_DEVICE static __attribute__((device, always_inline)) inline

template <typename S> struct eigen_traits;

template <> struct eigen_traits<float> {
    typedef float real_type;
    NVK_DEVICE float zero() { return 0.0f; }
    NVK_DEVICE float one() { return 1.0f; }
    NVK_DEVICE float real(float x) { return x; }
    NVK_DEVICE float from_real(float x) { return x; }
    NVK_DEVICE float conjugate(float x) { return x; }
    NVK_DEVICE float scale(float x, float a) { return x * a; }
    NVK_DEVICE float add(float x, float y) { return x + y; }
    NVK_DEVICE float subtract(float x, float y) { return x - y; }
    NVK_DEVICE float multiply(float x, float y) { return x * y; }
    NVK_DEVICE float magnitude(float x) { return __builtin_fabsf(x); }
    NVK_DEVICE float sqrt(float x) { return __builtin_sqrtf(x); }
    NVK_DEVICE float epsilon() { return 0x1.0p-23f; }
    NVK_DEVICE float phase(float x, float) { return x < 0.0f ? -1.0f : 1.0f; }
    NVK_DEVICE void swap(float *left, float *right) {
        const float temporary = *left;
        *left = *right;
        *right = temporary;
    }
};

template <> struct eigen_traits<double> {
    typedef double real_type;
    NVK_DEVICE double zero() { return 0.0; }
    NVK_DEVICE double one() { return 1.0; }
    NVK_DEVICE double real(double x) { return x; }
    NVK_DEVICE double from_real(double x) { return x; }
    NVK_DEVICE double conjugate(double x) { return x; }
    NVK_DEVICE double scale(double x, double a) { return x * a; }
    NVK_DEVICE double add(double x, double y) { return x + y; }
    NVK_DEVICE double subtract(double x, double y) { return x - y; }
    NVK_DEVICE double multiply(double x, double y) { return x * y; }
    NVK_DEVICE double magnitude(double x) { return __builtin_fabs(x); }
    NVK_DEVICE double sqrt(double x) { return __builtin_sqrt(x); }
    NVK_DEVICE double epsilon() { return 0x1.0p-52; }
    NVK_DEVICE double phase(double x, double) { return x < 0.0 ? -1.0 : 1.0; }
    NVK_DEVICE void swap(double *left, double *right) {
        const double temporary = *left;
        *left = *right;
        *right = temporary;
    }
};

template <> struct eigen_traits<cuComplex> {
    typedef float real_type;
    NVK_DEVICE cuComplex zero() { return {0.0f, 0.0f}; }
    NVK_DEVICE cuComplex one() { return {1.0f, 0.0f}; }
    NVK_DEVICE float real(cuComplex x) { return x.x; }
    NVK_DEVICE cuComplex from_real(float x) { return {x, 0.0f}; }
    NVK_DEVICE cuComplex conjugate(cuComplex x) { return {x.x, -x.y}; }
    NVK_DEVICE cuComplex scale(cuComplex x, float a) {
        return {x.x * a, x.y * a};
    }
    NVK_DEVICE cuComplex add(cuComplex x, cuComplex y) {
        return {x.x + y.x, x.y + y.y};
    }
    NVK_DEVICE cuComplex subtract(cuComplex x, cuComplex y) {
        return {x.x - y.x, x.y - y.y};
    }
    NVK_DEVICE cuComplex multiply(cuComplex x, cuComplex y) {
        return {x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x};
    }
    NVK_DEVICE float magnitude(cuComplex x) {
        const float ax = __builtin_fabsf(x.x);
        const float ay = __builtin_fabsf(x.y);
        const float largest = ax > ay ? ax : ay;
        const float smallest = ax > ay ? ay : ax;
        return largest == 0.0f ? 0.0f :
            largest * __builtin_sqrtf(1.0f + (smallest / largest) *
                                                  (smallest / largest));
    }
    NVK_DEVICE float sqrt(float x) { return __builtin_sqrtf(x); }
    NVK_DEVICE float epsilon() { return 0x1.0p-23f; }
    NVK_DEVICE cuComplex phase(cuComplex x, float magnitude) {
        return {x.x / magnitude, x.y / magnitude};
    }
    NVK_DEVICE void swap(cuComplex *left, cuComplex *right) {
        const float real_part = left->x;
        const float imag_part = left->y;
        left->x = right->x;
        left->y = right->y;
        right->x = real_part;
        right->y = imag_part;
    }
};

template <> struct eigen_traits<cuDoubleComplex> {
    typedef double real_type;
    NVK_DEVICE cuDoubleComplex zero() { return {0.0, 0.0}; }
    NVK_DEVICE cuDoubleComplex one() { return {1.0, 0.0}; }
    NVK_DEVICE double real(cuDoubleComplex x) { return x.x; }
    NVK_DEVICE cuDoubleComplex from_real(double x) { return {x, 0.0}; }
    NVK_DEVICE cuDoubleComplex conjugate(cuDoubleComplex x) {
        return {x.x, -x.y};
    }
    NVK_DEVICE cuDoubleComplex scale(cuDoubleComplex x, double a) {
        return {x.x * a, x.y * a};
    }
    NVK_DEVICE cuDoubleComplex add(cuDoubleComplex x, cuDoubleComplex y) {
        return {x.x + y.x, x.y + y.y};
    }
    NVK_DEVICE cuDoubleComplex subtract(cuDoubleComplex x, cuDoubleComplex y) {
        return {x.x - y.x, x.y - y.y};
    }
    NVK_DEVICE cuDoubleComplex multiply(cuDoubleComplex x,
                                        cuDoubleComplex y) {
        return {x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x};
    }
    NVK_DEVICE double magnitude(cuDoubleComplex x) {
        const double ax = __builtin_fabs(x.x);
        const double ay = __builtin_fabs(x.y);
        const double largest = ax > ay ? ax : ay;
        const double smallest = ax > ay ? ay : ax;
        return largest == 0.0 ? 0.0 :
            largest * __builtin_sqrt(1.0 + (smallest / largest) *
                                                  (smallest / largest));
    }
    NVK_DEVICE double sqrt(double x) { return __builtin_sqrt(x); }
    NVK_DEVICE double epsilon() { return 0x1.0p-52; }
    NVK_DEVICE cuDoubleComplex phase(cuDoubleComplex x, double magnitude) {
        return {x.x / magnitude, x.y / magnitude};
    }
    NVK_DEVICE void swap(cuDoubleComplex *left, cuDoubleComplex *right) {
        const double real_part = left->x;
        const double imag_part = left->y;
        left->x = right->x;
        left->y = right->y;
        right->x = real_part;
        right->y = imag_part;
    }
};

template <typename R>
NVK_DEVICE R eigen_max3(R a, R b, R c) {
    const R first = a > b ? a : b;
    return first > c ? first : c;
}

template <typename S>
NVK_DEVICE S eigen_symmetric_get(const S *a, uint32_t lda, uint32_t upper,
                                 uint32_t row, uint32_t column) {
    if (upper) {
        if (row <= column)
            return a[row + (uint64_t)column * lda];
        return eigen_traits<S>::conjugate(a[column + (uint64_t)row * lda]);
    }
    if (row >= column)
        return a[row + (uint64_t)column * lda];
    return eigen_traits<S>::conjugate(a[column + (uint64_t)row * lda]);
}

template <typename S>
NVK_DEVICE void eigen_symmetric_set(S *a, uint32_t lda, uint32_t upper,
                                    uint32_t row, uint32_t column, S value) {
    if (upper) {
        if (row <= column)
            a[row + (uint64_t)column * lda] = value;
        else
            a[column + (uint64_t)row * lda] = eigen_traits<S>::conjugate(value);
    } else {
        if (row >= column)
            a[row + (uint64_t)column * lda] = value;
        else
            a[column + (uint64_t)row * lda] = eigen_traits<S>::conjugate(value);
    }
}

template <typename S>
NVK_DEVICE void eigen_barrier() {
    asm volatile("bar.sync 0;" ::: "memory");
}

template <typename R>
NVK_DEVICE void eigen_lassq_add(R value, R *scale, R *sum_squares) {
    if (value == R(0))
        return;
    if (*scale < value) {
        const R ratio = *scale == R(0) ? R(0) : *scale / value;
        *sum_squares = R(1) + *sum_squares * ratio * ratio;
        *scale = value;
    } else {
        const R ratio = value / *scale;
        *sum_squares += ratio * ratio;
    }
}

template <typename S>
NVK_DEVICE void eigen_jacobi(const nvk_cusolver_eigen_params &p) {
    typedef typename eigen_traits<S>::real_type R;
    const bool syevj = (p.flags & NVK_CUSOLVER_EIGEN_FLAG_SYEVJ) != 0;
    const uint32_t batch_size = syevj && p.batch_size ? p.batch_size : 1;
    if (blockIdx.x >= batch_size || blockDim.x != NVK_CUSOLVER_EIGEN_THREADS)
        return;

    const uint32_t batch_index = syevj ? blockIdx.x : 0;
    const uint64_t matrix_stride = (uint64_t)p.n * p.lda;
    const uint64_t work_stride = p.jobz ? (uint64_t)p.n * p.n : 0;
    S *a = (S *)(p.a + (uint64_t)batch_index * matrix_stride * sizeof(S));
    R *w = (R *)(p.w + (uint64_t)batch_index * p.n * sizeof(R));
    S *work = (S *)(p.work + (uint64_t)batch_index * work_stride * sizeof(S));
    int32_t *info = (int32_t *)(p.info + (uint64_t)batch_index * sizeof(int32_t));
    __shared__ R rotation[3];
    __shared__ S phase;
    __shared__ uint32_t active;
    __shared__ uint32_t sweep_changed;
    __shared__ uint32_t converged;
    __shared__ uint32_t unconverged;
    __shared__ uint32_t sort_index;
    __shared__ uint32_t executed_sweeps;
    __shared__ R matrix_scale;
    __shared__ R matrix_sum_squares;
    __shared__ R residual_scale;
    __shared__ R residual_sum_squares;
    __shared__ R tolerance;

    if (threadIdx.x == 0) {
        *info = 0;
        converged = 1;
        unconverged = 0;
        executed_sweeps = 0;
        residual_scale = residual_sum_squares = R(0);
        tolerance = syevj ? (R)p.tolerance : eigen_traits<S>::epsilon();
        if (syevj) {
            matrix_scale = matrix_sum_squares = R(0);
            residual_scale = residual_sum_squares = R(0);
            for (uint32_t column = 0; column < p.n; ++column) {
                for (uint32_t row = 0; row < p.n; ++row) {
                    S element = eigen_symmetric_get(a, p.lda, p.uplo,
                                                    row, column);
                    if (row == column)
                        element = eigen_traits<S>::from_real(
                            eigen_traits<S>::real(element));
                    const R magnitude = eigen_traits<S>::magnitude(element);
                    eigen_lassq_add(magnitude, &matrix_scale,
                                    &matrix_sum_squares);
                }
            }
            for (uint32_t row = 0; row < p.n; ++row) {
                for (uint32_t column = row + 1; column < p.n; ++column) {
                    const R magnitude = eigen_traits<S>::magnitude(
                        eigen_symmetric_get(a, p.lda, p.uplo, row, column));
                    eigen_lassq_add(magnitude, &residual_scale,
                                    &residual_sum_squares);
                    eigen_lassq_add(magnitude, &residual_scale,
                                    &residual_sum_squares);
                }
            }
            if (matrix_scale == R(0)) {
                converged = residual_scale == R(0);
            } else if (residual_scale == R(0)) {
                converged = 1;
            } else {
                const R relative_residual =
                    (residual_scale / matrix_scale) *
                    eigen_traits<S>::sqrt(residual_sum_squares /
                                          matrix_sum_squares);
                converged = tolerance == R(0) ? residual_scale == R(0) :
                    relative_residual <= tolerance;
            }
        }
    }
    eigen_barrier<S>();
    if (p.n == 0) {
        if (threadIdx.x == 0) {
            if (p.residual)
                *((double *)p.residual) = 0.0;
            if (p.sweeps)
                *((int32_t *)p.sweeps) = 0;
        }
        return;
    }

    if (p.jobz) {
        const uint64_t elements = (uint64_t)p.n * p.n;
        for (uint64_t index = threadIdx.x; index < elements;
             index += NVK_CUSOLVER_EIGEN_THREADS) {
            const uint32_t row = (uint32_t)(index % p.n);
            const uint32_t column = (uint32_t)(index / p.n);
            work[index] = row == column ? eigen_traits<S>::one() :
                                                   eigen_traits<S>::zero();
        }
        eigen_barrier<S>();
    }

    const uint32_t max_sweeps = syevj ? p.max_sweeps : 64;
    for (uint32_t sweep = 0; sweep < max_sweeps &&
         (!syevj || !converged); ++sweep) {
        if (threadIdx.x == 0)
            active = sweep_changed = 0;
        eigen_barrier<S>();

        for (uint32_t pcol = 0; pcol < p.n; ++pcol) {
            for (uint32_t qcol = pcol + 1; qcol < p.n; ++qcol) {
                if (threadIdx.x == 0) {
                    const R app = eigen_traits<S>::real(
                        eigen_symmetric_get(a, p.lda, p.uplo, pcol, pcol));
                    const R aqq = eigen_traits<S>::real(
                        eigen_symmetric_get(a, p.lda, p.uplo, qcol, qcol));
                    const S apq = eigen_symmetric_get(a, p.lda, p.uplo,
                                                     pcol, qcol);
                    const R magnitude = eigen_traits<S>::magnitude(apq);
                    const R scale = eigen_max3(
                        eigen_traits<S>::magnitude(
                            eigen_traits<S>::from_real(app)),
                        eigen_traits<S>::magnitude(
                            eigen_traits<S>::from_real(aqq)), magnitude);
                    const R scaled_magnitude =
                        scale == R(0) ? R(0) : magnitude / scale;
                    if (scale > R(0) &&
                        (syevj ? magnitude > R(0) && scaled_magnitude > R(0) :
                         scaled_magnitude > eigen_traits<S>::epsilon())) {
                        const R tau = ((aqq / scale) - (app / scale)) /
                                      (R(2) * scaled_magnitude);
                        const R abs_tau = tau < R(0) ? -tau : tau;
                        const R sign = tau < R(0) ? R(-1) : R(1);
                        R tangent;
                        if (abs_tau > R(1)) {
                            const R reciprocal = R(1) / abs_tau;
                            tangent = sign * reciprocal /
                                (R(1) + eigen_traits<S>::sqrt(
                                    R(1) + reciprocal * reciprocal));
                        } else {
                            tangent = sign /
                                (abs_tau + eigen_traits<S>::sqrt(
                                    R(1) + abs_tau * abs_tau));
                        }
                        const R cosine = R(1) /
                            eigen_traits<S>::sqrt(R(1) + tangent * tangent);
                        rotation[0] = cosine;
                        rotation[1] = tangent * cosine;
                        rotation[2] = tangent * magnitude;
                        phase = eigen_traits<S>::phase(apq, magnitude);
                        active = 1;
                        sweep_changed = 1;
                    } else {
                        active = 0;
                    }
                }
                eigen_barrier<S>();

                if (active) {
                    const R cosine = rotation[0];
                    const R sine = rotation[1];
                    const S conjugate_phase = eigen_traits<S>::conjugate(phase);
                    for (uint32_t row = threadIdx.x; row < p.n;
                         row += NVK_CUSOLVER_EIGEN_THREADS) {
                        if (row == pcol || row == qcol)
                            continue;
                        const S akp = eigen_symmetric_get(a, p.lda, p.uplo,
                                                          row, pcol);
                        const S akq = eigen_symmetric_get(a, p.lda, p.uplo,
                                                          row, qcol);
                        const S new_kp = eigen_traits<S>::subtract(
                            eigen_traits<S>::scale(akp, cosine),
                            eigen_traits<S>::scale(
                                eigen_traits<S>::multiply(conjugate_phase, akq),
                                sine));
                        const S new_kq = eigen_traits<S>::add(
                            eigen_traits<S>::scale(
                                eigen_traits<S>::multiply(phase, akp), sine),
                            eigen_traits<S>::scale(akq, cosine));
                        eigen_symmetric_set(a, p.lda, p.uplo, row, pcol, new_kp);
                        eigen_symmetric_set(a, p.lda, p.uplo, row, qcol, new_kq);
                    }
                    eigen_barrier<S>();
                    if (threadIdx.x == 0) {
                        const R app = eigen_traits<S>::real(
                            eigen_symmetric_get(a, p.lda, p.uplo, pcol, pcol));
                        const R aqq = eigen_traits<S>::real(
                            eigen_symmetric_get(a, p.lda, p.uplo, qcol, qcol));
                        eigen_symmetric_set(a, p.lda, p.uplo, pcol, pcol,
                            eigen_traits<S>::from_real(app - rotation[2]));
                        eigen_symmetric_set(a, p.lda, p.uplo, qcol, qcol,
                            eigen_traits<S>::from_real(aqq + rotation[2]));
                        eigen_symmetric_set(a, p.lda, p.uplo, pcol, qcol,
                            eigen_traits<S>::zero());
                    }
                    eigen_barrier<S>();

                    if (p.jobz) {
                        for (uint32_t row = threadIdx.x; row < p.n;
                             row += NVK_CUSOLVER_EIGEN_THREADS) {
                            const uint64_t ip = row + (uint64_t)pcol * p.n;
                            const uint64_t iq = row + (uint64_t)qcol * p.n;
                            const S vp = work[ip];
                            const S vq = work[iq];
                            work[ip] = eigen_traits<S>::subtract(
                                eigen_traits<S>::scale(vp, cosine),
                                eigen_traits<S>::scale(
                                    eigen_traits<S>::multiply(conjugate_phase, vq),
                                    sine));
                            work[iq] = eigen_traits<S>::add(
                                eigen_traits<S>::scale(
                                    eigen_traits<S>::multiply(phase, vp), sine),
                                eigen_traits<S>::scale(vq, cosine));
                        }
                        eigen_barrier<S>();
                    }
                }
            }
        }

        if (threadIdx.x == 0) {
            executed_sweeps = sweep + 1;
            if (syevj) {
                residual_scale = residual_sum_squares = R(0);
                for (uint32_t row = 0; row < p.n; ++row) {
                    for (uint32_t column = row + 1; column < p.n; ++column) {
                        const R magnitude = eigen_traits<S>::magnitude(
                            eigen_symmetric_get(a, p.lda, p.uplo,
                                                row, column));
                        eigen_lassq_add(magnitude, &residual_scale,
                                        &residual_sum_squares);
                        eigen_lassq_add(magnitude, &residual_scale,
                                        &residual_sum_squares);
                    }
                }
                if (matrix_scale == R(0)) {
                    converged = residual_scale == R(0);
                } else if (residual_scale == R(0)) {
                    converged = 1;
                } else {
                    const R relative_residual =
                        (residual_scale / matrix_scale) *
                        eigen_traits<S>::sqrt(residual_sum_squares /
                                              matrix_sum_squares);
                    converged = tolerance == R(0) ? residual_scale == R(0) :
                        relative_residual <= tolerance;
                }
            } else {
                converged = sweep_changed == 0;
            }
        }
        eigen_barrier<S>();
        if (converged)
            break;
    }

    /* Count residual off-diagonals after the bounded cyclic iteration. */
    if (threadIdx.x == 0 && !syevj) {
        uint32_t remaining = 0;
        for (uint32_t row = 0; row < p.n; ++row) {
            const R diagonal = eigen_traits<S>::magnitude(
                eigen_traits<S>::from_real(eigen_traits<S>::real(
                    eigen_symmetric_get(a, p.lda, p.uplo, row, row))));
            for (uint32_t column = row + 1; column < p.n; ++column) {
                const R other_diagonal = eigen_traits<S>::magnitude(
                    eigen_traits<S>::from_real(eigen_traits<S>::real(
                        eigen_symmetric_get(a, p.lda, p.uplo,
                                            column, column))));
                const R magnitude = eigen_traits<S>::magnitude(
                    eigen_symmetric_get(a, p.lda, p.uplo, row, column));
                const R scale = eigen_max3(diagonal, other_diagonal, magnitude);
                if (scale > R(0) &&
                    magnitude / scale > eigen_traits<S>::epsilon())
                    ++remaining;
            }
        }
        unconverged = remaining;
        converged = remaining == 0;
    }
    eigen_barrier<S>();

    /* Single-matrix syevj is always ordered; batched ordering is configurable. */
    const bool sort_eigenvalues = !syevj ||
        !(p.flags & NVK_CUSOLVER_EIGEN_FLAG_BATCHED) || p.sort_eig;
    for (uint32_t column = 0; sort_eigenvalues && column < p.n; ++column) {
        if (threadIdx.x == 0) {
            uint32_t best = column;
            R minimum = eigen_traits<S>::real(eigen_symmetric_get(
                a, p.lda, p.uplo, column, column));
            for (uint32_t candidate = column + 1; candidate < p.n; ++candidate) {
                const R value = eigen_traits<S>::real(eigen_symmetric_get(
                    a, p.lda, p.uplo, candidate, candidate));
                if (value < minimum) {
                    minimum = value;
                    best = candidate;
                }
            }
            sort_index = best;
            if (best != column) {
                const R current = eigen_traits<S>::real(eigen_symmetric_get(
                    a, p.lda, p.uplo, column, column));
                eigen_symmetric_set(a, p.lda, p.uplo, column, column,
                    eigen_traits<S>::from_real(minimum));
                eigen_symmetric_set(a, p.lda, p.uplo, best, best,
                    eigen_traits<S>::from_real(current));
            }
        }
        eigen_barrier<S>();
        if (p.jobz && sort_index != column) {
            for (uint32_t row = threadIdx.x; row < p.n;
                 row += NVK_CUSOLVER_EIGEN_THREADS) {
                const uint64_t left = row + (uint64_t)column * p.n;
                const uint64_t right = row + (uint64_t)sort_index * p.n;
                eigen_traits<S>::swap(&work[left], &work[right]);
            }
        }
        eigen_barrier<S>();
    }

    if (threadIdx.x == 0) {
        for (uint32_t index = 0; index < p.n; ++index) {
            const R value = eigen_traits<S>::real(eigen_symmetric_get(
                a, p.lda, p.uplo, index, index));
            w[index] = value;
        }
        if (syevj) {
            const R residual = residual_scale == R(0) ? R(0) :
                residual_scale * eigen_traits<S>::sqrt(residual_sum_squares);
            unconverged = converged ? 0 : p.n + 1;
            *info = (int32_t)unconverged;
            if (p.residual)
                *((double *)p.residual) = (double)residual;
            if (p.sweeps)
                *((int32_t *)p.sweeps) = (int32_t)executed_sweeps;
        } else {
            *info = converged ? 0 : (int32_t)unconverged;
        }
    }

    if (p.jobz) {
        const uint64_t elements = (uint64_t)p.n * p.n;
        for (uint64_t index = threadIdx.x; index < elements;
             index += NVK_CUSOLVER_EIGEN_THREADS) {
            const uint32_t row = (uint32_t)(index % p.n);
            const uint32_t column = (uint32_t)(index / p.n);
            a[row + (uint64_t)column * p.lda] = work[index];
        }
    } else {
        for (uint64_t index = threadIdx.x; index < (uint64_t)p.n * p.n;
             index += NVK_CUSOLVER_EIGEN_THREADS) {
            const uint32_t row = (uint32_t)(index % p.n);
            const uint32_t column = (uint32_t)(index / p.n);
            if (row != column && (p.uplo ? row <= column : row >= column))
                a[row + (uint64_t)column * p.lda] = eigen_traits<S>::zero();
        }
    }
}

extern "C" __attribute__((global)) void nvk_cusolver_ssyevd(
    nvk_cusolver_eigen_params p) { eigen_jacobi<float>(p); }
extern "C" __attribute__((global)) void nvk_cusolver_dsyevd(
    nvk_cusolver_eigen_params p) { eigen_jacobi<double>(p); }
extern "C" __attribute__((global)) void nvk_cusolver_cheevd(
    nvk_cusolver_eigen_params p) { eigen_jacobi<cuComplex>(p); }
extern "C" __attribute__((global)) void nvk_cusolver_zheevd(
    nvk_cusolver_eigen_params p) { eigen_jacobi<cuDoubleComplex>(p); }
extern "C" __attribute__((global)) void nvk_cusolver_ssyevj(
    nvk_cusolver_eigen_params p) { eigen_jacobi<float>(p); }
extern "C" __attribute__((global)) void nvk_cusolver_dsyevj(
    nvk_cusolver_eigen_params p) { eigen_jacobi<double>(p); }
extern "C" __attribute__((global)) void nvk_cusolver_cheevj(
    nvk_cusolver_eigen_params p) { eigen_jacobi<cuComplex>(p); }
extern "C" __attribute__((global)) void nvk_cusolver_zheevj(
    nvk_cusolver_eigen_params p) { eigen_jacobi<cuDoubleComplex>(p); }
