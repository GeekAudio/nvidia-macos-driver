#include "gesvd_abi.h"

#define NVK_DEVICE static __attribute__((device, always_inline)) inline

NVK_DEVICE float gesvd_abs(float value) { return __builtin_fabsf(value); }
NVK_DEVICE double gesvd_abs(double value) { return __builtin_fabs(value); }
NVK_DEVICE float gesvd_sqrt(float value) { return __builtin_sqrtf(value); }
NVK_DEVICE double gesvd_sqrt(double value) { return __builtin_sqrt(value); }
NVK_DEVICE float gesvd_epsilon(float) { return 1.1920928955078125e-7f; }
NVK_DEVICE double gesvd_epsilon(double) { return 2.2204460492503131e-16; }

template <typename T>
NVK_DEVICE T gesvd_max(T left, T right) {
    return left > right ? left : right;
}

template <typename T>
NVK_DEVICE T gesvd_column_norm(const T *matrix, uint32_t rows, uint32_t ld,
                               uint32_t column) {
    T scale = T(0);
    for (uint32_t row = 0; row < rows; ++row)
        scale = gesvd_max(scale, gesvd_abs(matrix[row + (uint64_t)column * ld]));
    if (scale == T(0))
        return T(0);
    T sum = T(0);
    for (uint32_t row = 0; row < rows; ++row) {
        const T value = matrix[row + (uint64_t)column * ld] / scale;
        sum += value * value;
    }
    return scale * gesvd_sqrt(sum);
}

template <typename T>
NVK_DEVICE void gesvd_fill_orthogonal_column(T *u, uint32_t rows, uint32_t ldu,
                                             uint32_t column) {
    T best_norm2 = T(-1);
    uint32_t best_axis = 0;
    for (uint32_t axis = 0; axis < rows; ++axis) {
        T norm2 = T(1);
        for (uint32_t prior = 0; prior < column; ++prior) {
            const T component = u[axis + (uint64_t)prior * ldu];
            norm2 -= component * component;
        }
        if (norm2 > best_norm2) {
            best_norm2 = norm2;
            best_axis = axis;
        }
    }
    for (uint32_t row = 0; row < rows; ++row)
        u[row + (uint64_t)column * ldu] = row == best_axis ? T(1) : T(0);
    for (uint32_t prior = 0; prior < column; ++prior) {
        const T coefficient = u[best_axis + (uint64_t)prior * ldu];
        for (uint32_t row = 0; row < rows; ++row)
            u[row + (uint64_t)column * ldu] -=
                coefficient * u[row + (uint64_t)prior * ldu];
    }
    const T norm = gesvd_column_norm(u, rows, ldu, column);
    if (norm != T(0))
        for (uint32_t row = 0; row < rows; ++row)
            u[row + (uint64_t)column * ldu] /= norm;
}

template <typename T>
NVK_DEVICE void gesvd(const nvk_cusolver_gesvd_params &p) {
    if (blockIdx.x != 0 || blockDim.x != NVK_CUSOLVER_GESVD_THREADS || threadIdx.x != 0)
        return;

    T *a = (T *)p.a;
    T *s = (T *)p.s;
    T *u = (T *)p.u;
    T *vt = (T *)p.vt;
    T *work = (T *)p.work;
    T *rwork = (T *)p.rwork;
    int32_t *info = (int32_t *)p.info;
    const uint32_t m = p.m, n = p.n;
    const uint64_t b_count = (uint64_t)m * n;
    T *b = work;
    T *v = work;
    if (b_count)
        v += b_count;

    *info = 0;
    if (n == 0)
        return;

    for (uint32_t column = 0; column < n; ++column) {
        for (uint32_t row = 0; row < m; ++row)
            b[row + (uint64_t)column * m] = a[row + (uint64_t)column * p.lda];
        for (uint32_t row = 0; row < n; ++row)
            v[row + (uint64_t)column * n] = row == column ? T(1) : T(0);
    }

    const T tolerance = T(4) * gesvd_epsilon(T(0));
    bool converged = false;
    for (uint32_t sweep = 0; sweep < NVK_CUSOLVER_GESVD_MAX_SWEEPS; ++sweep) {
        bool changed = false;
        for (uint32_t left = 0; left < n; ++left) {
            for (uint32_t right = left + 1; right < n; ++right) {
                T scale = T(0);
                for (uint32_t row = 0; row < m; ++row) {
                    scale = gesvd_max(scale, gesvd_abs(b[row + (uint64_t)left * m]));
                    scale = gesvd_max(scale, gesvd_abs(b[row + (uint64_t)right * m]));
                }
                if (scale == T(0))
                    continue;
                T alpha = T(0), beta = T(0), gamma = T(0);
                for (uint32_t row = 0; row < m; ++row) {
                    const T x = b[row + (uint64_t)left * m] / scale;
                    const T y = b[row + (uint64_t)right * m] / scale;
                    alpha += x * x;
                    beta += y * y;
                    gamma += x * y;
                }
                if (gesvd_abs(gamma) <= tolerance * gesvd_sqrt(alpha * beta))
                    continue;

                const T zeta = (beta - alpha) / (T(2) * gamma);
                const T sign = zeta < T(0) ? T(-1) : T(1);
                const T tangent = sign / (gesvd_abs(zeta) + gesvd_sqrt(T(1) + zeta * zeta));
                const T cosine = T(1) / gesvd_sqrt(T(1) + tangent * tangent);
                const T sine = cosine * tangent;
                for (uint32_t row = 0; row < m; ++row) {
                    const uint64_t ix = row + (uint64_t)left * m;
                    const uint64_t iy = row + (uint64_t)right * m;
                    const T x = b[ix], y = b[iy];
                    b[ix] = cosine * x - sine * y;
                    b[iy] = sine * x + cosine * y;
                }
                for (uint32_t row = 0; row < n; ++row) {
                    const uint64_t ix = row + (uint64_t)left * n;
                    const uint64_t iy = row + (uint64_t)right * n;
                    const T x = v[ix], y = v[iy];
                    v[ix] = cosine * x - sine * y;
                    v[iy] = sine * x + cosine * y;
                }
                changed = true;
            }
        }
        if (!changed) {
            converged = true;
            break;
        }
    }

    for (uint32_t column = 0; column < n; ++column)
        s[column] = gesvd_column_norm(b, m, m, column);

    for (uint32_t left = 0; left < n; ++left) {
        uint32_t best = left;
        for (uint32_t right = left + 1; right < n; ++right)
            if (s[right] > s[best])
                best = right;
        if (best != left) {
            const T singular = s[left];
            s[left] = s[best];
            s[best] = singular;
            for (uint32_t row = 0; row < m; ++row) {
                const uint64_t ix = row + (uint64_t)left * m;
                const uint64_t iy = row + (uint64_t)best * m;
                const T value = b[ix]; b[ix] = b[iy]; b[iy] = value;
            }
            for (uint32_t row = 0; row < n; ++row) {
                const uint64_t ix = row + (uint64_t)left * n;
                const uint64_t iy = row + (uint64_t)best * n;
                const T value = v[ix]; v[ix] = v[iy]; v[iy] = value;
            }
        }
    }

    if (p.jobu == 'A' || p.jobu == 'S' || p.jobu == 'O') {
        T *out_u = p.jobu == 'O' ? a : u;
        const uint32_t ldu = p.jobu == 'O' ? p.lda : p.ldu;
        const uint32_t columns = p.jobu == 'A' ? m : n;
        const T zero_cutoff = s[0] * tolerance * T(m + n);
        for (uint32_t column = 0; column < n; ++column) {
            if (s[column] <= zero_cutoff) {
                gesvd_fill_orthogonal_column(out_u, m, ldu, column);
            } else {
                for (uint32_t row = 0; row < m; ++row)
                    out_u[row + (uint64_t)column * ldu] =
                        b[row + (uint64_t)column * m] / s[column];
            }
        }
        for (uint32_t column = n; column < columns; ++column)
            gesvd_fill_orthogonal_column(out_u, m, ldu, column);
    }

    if (p.jobvt == 'A' || p.jobvt == 'S' || p.jobvt == 'O') {
        T *out_vt = p.jobvt == 'O' ? a : vt;
        const uint32_t ldvt = p.jobvt == 'O' ? p.lda : p.ldvt;
        for (uint32_t column = 0; column < n; ++column)
            for (uint32_t row = 0; row < n; ++row)
                out_vt[row + (uint64_t)column * ldvt] =
                    v[column + (uint64_t)row * n];
    }

    if (p.jobu == 'N' && p.jobvt == 'N')
        for (uint32_t column = 0; column < n; ++column)
            for (uint32_t row = 0; row < m; ++row)
                a[row + (uint64_t)column * p.lda] = T(0);

    if (!converged) {
        int32_t unresolved = 0;
        for (uint32_t left = 0; left + 1 < n; ++left) {
            T largest_residual = T(0), largest_scale = T(0);
            bool left_unresolved = false;
            for (uint32_t right = left + 1; right < n; ++right) {
                T scale = T(0);
                for (uint32_t row = 0; row < m; ++row) {
                    scale = gesvd_max(scale, gesvd_abs(b[row + (uint64_t)left * m]));
                    scale = gesvd_max(scale, gesvd_abs(b[row + (uint64_t)right * m]));
                }
                if (scale == T(0))
                    continue;
                T alpha = T(0), beta = T(0), gamma = T(0);
                for (uint32_t row = 0; row < m; ++row) {
                    const T x = b[row + (uint64_t)left * m] / scale;
                    const T y = b[row + (uint64_t)right * m] / scale;
                    alpha += x * x;
                    beta += y * y;
                    gamma += x * y;
                }
                const T residual = gesvd_abs(gamma);
                if (residual > largest_residual) {
                    largest_residual = residual;
                    largest_scale = scale;
                }
                if (residual > tolerance * gesvd_sqrt(alpha * beta))
                    left_unresolved = true;
            }
            if (rwork)
                rwork[left] = largest_residual * largest_scale * largest_scale;
            if (left_unresolved)
                ++unresolved;
        }
        *info = unresolved ? unresolved : 1;
    }
}

extern "C" __global__ void nvk_cusolver_sgesvd(
    nvk_cusolver_gesvd_params params) {
    gesvd<float>(params);
}

extern "C" __global__ void nvk_cusolver_dgesvd(
    nvk_cusolver_gesvd_params params) {
    gesvd<double>(params);
}
