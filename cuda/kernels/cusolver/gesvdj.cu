#include "gesvdj_abi.h"
#include "../../include/cuComplex.h"

template <typename S> struct gesvdj_traits;

static __attribute__((device, always_inline)) inline void gesvdj_barrier() {
    asm volatile("bar.sync 0;" ::: "memory");
}

template <> struct gesvdj_traits<float> {
    typedef float real_type;
    static __attribute__((device, always_inline)) inline float real(float x) { return x; }
    static __attribute__((device, always_inline)) inline float imag(float) { return 0.0f; }
    static __attribute__((device, always_inline)) inline float make(double r, double) { return (float)r; }
    static __attribute__((device, always_inline)) inline float add(float a, float b) { return a + b; }
    static __attribute__((device, always_inline)) inline float sub(float a, float b) { return a - b; }
    static __attribute__((device, always_inline)) inline float mul(float a, float b) { return a * b; }
    static __attribute__((device, always_inline)) inline float scale(float a, double b) { return a * (float)b; }
    static __attribute__((device, always_inline)) inline float conj(float a) { return a; }
    static __attribute__((device, always_inline)) inline void swap(float *a, float *b) { const float t=*a; *a=*b; *b=t; }
    static __attribute__((device, always_inline)) inline float eps() { return 1.1920928955078125e-7f; }
};

template <> struct gesvdj_traits<double> {
    typedef double real_type;
    static __attribute__((device, always_inline)) inline double real(double x) { return x; }
    static __attribute__((device, always_inline)) inline double imag(double) { return 0.0; }
    static __attribute__((device, always_inline)) inline double make(double r, double) { return r; }
    static __attribute__((device, always_inline)) inline double add(double a, double b) { return a + b; }
    static __attribute__((device, always_inline)) inline double sub(double a, double b) { return a - b; }
    static __attribute__((device, always_inline)) inline double mul(double a, double b) { return a * b; }
    static __attribute__((device, always_inline)) inline double scale(double a, double b) { return a * b; }
    static __attribute__((device, always_inline)) inline double conj(double a) { return a; }
    static __attribute__((device, always_inline)) inline void swap(double *a, double *b) { const double t=*a; *a=*b; *b=t; }
    static __attribute__((device, always_inline)) inline double eps() { return 2.2204460492503131e-16; }
};

template <> struct gesvdj_traits<cuComplex> {
    typedef float real_type;
    static __attribute__((device, always_inline)) inline float real(cuComplex x) { return x.x; }
    static __attribute__((device, always_inline)) inline float imag(cuComplex x) { return x.y; }
    static __attribute__((device, always_inline)) inline cuComplex make(double r, double i) { return {(float)r, (float)i}; }
    static __attribute__((device, always_inline)) inline cuComplex add(cuComplex a, cuComplex b) { return {a.x + b.x, a.y + b.y}; }
    static __attribute__((device, always_inline)) inline cuComplex sub(cuComplex a, cuComplex b) { return {a.x - b.x, a.y - b.y}; }
    static __attribute__((device, always_inline)) inline cuComplex mul(cuComplex a, cuComplex b) { return {a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x}; }
    static __attribute__((device, always_inline)) inline cuComplex scale(cuComplex a, double b) { return {(float)(a.x*b), (float)(a.y*b)}; }
    static __attribute__((device, always_inline)) inline cuComplex conj(cuComplex a) { return {a.x, -a.y}; }
    static __attribute__((device, always_inline)) inline void swap(cuComplex *a, cuComplex *b) { const float r=a->x, i=a->y; a->x=b->x; a->y=b->y; b->x=r; b->y=i; }
    static __attribute__((device, always_inline)) inline float eps() { return 1.1920928955078125e-7f; }
};

template <> struct gesvdj_traits<cuDoubleComplex> {
    typedef double real_type;
    static __attribute__((device, always_inline)) inline double real(cuDoubleComplex x) { return x.x; }
    static __attribute__((device, always_inline)) inline double imag(cuDoubleComplex x) { return x.y; }
    static __attribute__((device, always_inline)) inline cuDoubleComplex make(double r, double i) { return {r, i}; }
    static __attribute__((device, always_inline)) inline cuDoubleComplex add(cuDoubleComplex a, cuDoubleComplex b) { return {a.x+b.x, a.y+b.y}; }
    static __attribute__((device, always_inline)) inline cuDoubleComplex sub(cuDoubleComplex a, cuDoubleComplex b) { return {a.x-b.x, a.y-b.y}; }
    static __attribute__((device, always_inline)) inline cuDoubleComplex mul(cuDoubleComplex a, cuDoubleComplex b) { return {a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x}; }
    static __attribute__((device, always_inline)) inline cuDoubleComplex scale(cuDoubleComplex a, double b) { return {a.x*b, a.y*b}; }
    static __attribute__((device, always_inline)) inline cuDoubleComplex conj(cuDoubleComplex a) { return {a.x, -a.y}; }
    static __attribute__((device, always_inline)) inline void swap(cuDoubleComplex *a, cuDoubleComplex *b) { const double r=a->x, i=a->y; a->x=b->x; a->y=b->y; b->x=r; b->y=i; }
    static __attribute__((device, always_inline)) inline double eps() { return 2.2204460492503131e-16; }
};

template <typename S>
static __attribute__((device, always_inline)) inline double gesvdj_abs2(S x) {
    const double r = (double)gesvdj_traits<S>::real(x);
    const double i = (double)gesvdj_traits<S>::imag(x);
    return r*r + i*i;
}

template <typename S>
static __attribute__((device, always_inline)) inline double gesvdj_abs(S x) {
    const double real_part = __builtin_fabs((double)gesvdj_traits<S>::real(x));
    const double imag_part = __builtin_fabs((double)gesvdj_traits<S>::imag(x));
    return real_part > imag_part ? real_part : imag_part;
}

template <typename S>
static __attribute__((device, always_inline)) inline S gesvdj_load_a(
    const S *a, uint64_t lda, uint64_t row, uint64_t column, bool wide) {
    if (!wide)
        return a[row + column * lda];
    return gesvdj_traits<S>::conj(a[column + row * lda]);
}

#define NVK_GESVDJ_ENTRY(symbol, scalar) \
extern "C" __attribute__((global)) void symbol(nvk_cusolver_gesvdj_params p) { gesvdj_compute_kernel<scalar>(p); }
#define NVK_GESVDJ_FINISH_ENTRY(symbol, scalar) \
extern "C" __attribute__((global)) void symbol(nvk_cusolver_gesvdj_params p) { gesvdj_finish_kernel<scalar>(p); }

template <typename S>
static __attribute__((device, always_inline)) inline double gesvdj_column_norm2(
    const S *matrix, uint64_t ld, uint64_t rows, uint64_t column) {
    double norm2 = 0.0;
    for (uint64_t r = 0; r < rows; ++r)
        norm2 += gesvdj_abs2(matrix[r + column * ld]);
    return norm2;
}

template <typename S>
static __attribute__((device, always_inline)) inline void gesvdj_project_column(
    S *matrix, uint64_t ld, uint64_t rows, uint64_t column, uint64_t basis) {
    double dot_r = 0.0, dot_i = 0.0;
    for (uint64_t r = 0; r < rows; ++r) {
        const S x = matrix[r + basis * ld];
        const S y = matrix[r + column * ld];
        dot_r += (double)gesvdj_traits<S>::real(x) * (double)gesvdj_traits<S>::real(y) +
                 (double)gesvdj_traits<S>::imag(x) * (double)gesvdj_traits<S>::imag(y);
        dot_i += (double)gesvdj_traits<S>::real(x) * (double)gesvdj_traits<S>::imag(y) -
                 (double)gesvdj_traits<S>::imag(x) * (double)gesvdj_traits<S>::real(y);
    }
    const S coefficient = gesvdj_traits<S>::make(dot_r, dot_i);
    for (uint64_t r = 0; r < rows; ++r)
        matrix[r + column * ld] = gesvdj_traits<S>::sub(
            matrix[r + column * ld],
            gesvdj_traits<S>::mul(matrix[r + basis * ld], coefficient));
}

template <typename S>
static __attribute__((device, always_inline)) inline void gesvdj_seed_column(
    S *matrix, uint64_t ld, uint64_t rows, uint64_t column,
    uint64_t factor_columns, uint64_t k,
    const typename gesvdj_traits<S>::real_type *singular) {
    const double threshold = 64.0 * (double)gesvdj_traits<S>::eps();
    bool selected = false;
    for (uint64_t candidate = 0; candidate < rows && !selected; ++candidate) {
        for (uint64_t r = 0; r < rows; ++r)
            matrix[r + column * ld] = gesvdj_traits<S>::make(r == candidate ? 1.0 : 0.0, 0.0);
        for (uint64_t basis = 0; basis < factor_columns; ++basis) {
            if (basis != column && (basis < column ||
                                    (basis < k && singular[basis] > 0)))
                gesvdj_project_column(matrix, ld, rows, column, basis);
        }
        const double norm = __builtin_sqrt(
            gesvdj_column_norm2(matrix, ld, rows, column));
        if (norm > threshold) {
            for (uint64_t r = 0; r < rows; ++r)
                matrix[r + column * ld] = gesvdj_traits<S>::scale(
                    matrix[r + column * ld], 1.0 / norm);
            selected = true;
        }
    }
    if (!selected)
        for (uint64_t r = 0; r < rows; ++r)
            matrix[r + column * ld] = gesvdj_traits<S>::make(0.0, 0.0);
}

template <typename S>
static __attribute__((device)) void gesvdj_finish_kernel(
    const nvk_cusolver_gesvdj_params &p) {
    const uint64_t index = blockIdx.x;
    const uint64_t m = p.m, n = p.n;
    const uint64_t k = m < n ? m : n;
    const bool wide = m < n;
    const uint64_t rows = wide ? n : m;
    const uint64_t cols = p.econ ? k : (wide ? n : m);
    const uint64_t tid = threadIdx.x;
    if (index >= p.batch_size || blockDim.x != NVK_CUSOLVER_GESVDJ_THREADS)
        return;

    S *work = (S *)(uintptr_t)p.work + index * p.workspace_per_matrix;
    S *b = work;
    S *q = b + rows * k;
    const uint64_t factor_ld = wide ? p.ldv : p.ldu;
    const uint64_t q_ld = wide ? p.ldu : p.ldv;
    const uint64_t factor_address = wide ? p.v : p.u;
    const uint64_t q_address = wide ? p.u : p.v;
    S *factor = factor_address ? (S *)(uintptr_t)factor_address + index * factor_ld * cols : (S *)0;
    S *q_output = q_address ? (S *)(uintptr_t)q_address + index * q_ld * k : (S *)0;
    typedef typename gesvdj_traits<S>::real_type R;
    R *singular = p.s ? (R *)(uintptr_t)p.s + index * k : (R *)0;
    const uint64_t q_elements = k * k;

    for (uint64_t linear = tid; linear < rows * k; linear += blockDim.x) {
        const uint64_t row = linear % rows;
        const uint64_t column = linear / rows;
        factor[row + column * factor_ld] = b[linear];
    }
    for (uint64_t linear = tid; linear < q_elements; linear += blockDim.x) {
        const uint64_t row = linear % k;
        const uint64_t column = linear / k;
        q_output[row + column * q_ld] = q[linear];
    }
    gesvdj_barrier();
    if (tid == 0) {
        const double threshold = 64.0 * (double)gesvdj_traits<S>::eps();
        for (uint64_t column = 0; column < cols; ++column) {
            bool use_seed = column >= k;
            if (column < k) {
                double norm = __builtin_sqrt(gesvdj_column_norm2(
                    factor, factor_ld, rows, column));
                if (norm > 0.0) {
                for (uint64_t row = 0; row < rows; ++row)
                    factor[row + column * factor_ld] = gesvdj_traits<S>::scale(
                        factor[row + column * factor_ld], 1.0 / norm);
                } else {
                    use_seed = true;
                }
            }
            if (use_seed)
            gesvdj_seed_column(factor, factor_ld, rows, column, cols, k, singular);
        }
    }
}

template <typename S>
static __attribute__((device)) void gesvdj_compute_kernel(
    const nvk_cusolver_gesvdj_params &p) {
    typedef typename gesvdj_traits<S>::real_type R;
    const uint64_t index = blockIdx.x;
    const uint64_t m = p.m, n = p.n;
    const uint64_t k = m < n ? m : n;
    const bool wide = m < n;
    const uint64_t rows = wide ? n : m;
    const uint64_t cols = k;
    const uint32_t tid = threadIdx.x;
    if (index >= p.batch_size || blockDim.x != NVK_CUSOLVER_GESVDJ_THREADS)
        return;

    const uint64_t a_stride = p.lda * n;
    const uint64_t s_stride = k;
    const uint64_t elements_b = rows * cols;
    S *work = (S *)(uintptr_t)p.work + index * p.workspace_per_matrix;
    S *b = work;
    S *q = p.vector_mode ? b + elements_b : (S *)0;
    S *a = p.a ? (S *)(uintptr_t)p.a + index * a_stride : (S *)0;
    R *singular = p.s ? (R *)(uintptr_t)p.s + index * s_stride : (R *)0;
    int32_t *info = (int32_t *)(uintptr_t)p.info + index;

    __shared__ double reduction[4][NVK_CUSOLVER_GESVDJ_THREADS];
    __shared__ double pair[8];
    __shared__ uint32_t rotate_pair;
    __shared__ uint32_t sweep_changed;
    __shared__ uint32_t converged;
    __shared__ uint32_t executed_sweeps;

    double local_scale = 0.0;
    for (uint64_t linear = tid; linear < elements_b; linear += blockDim.x) {
        const uint64_t row = linear % rows;
        const uint64_t column = linear / rows;
        const S value = gesvdj_load_a(a, p.lda, row, column, wide);
        b[linear] = value;
        const double magnitude = gesvdj_abs(value);
        if (magnitude > local_scale)
            local_scale = magnitude;
    }
    reduction[0][tid] = local_scale;
    gesvdj_barrier();
    if (tid == 0) {
        double scale = 0.0;
        for (uint32_t lane = 0; lane < NVK_CUSOLVER_GESVDJ_THREADS; ++lane)
            if (reduction[0][lane] > scale) scale = reduction[0][lane];
        pair[0] = scale;
        pair[4] = k > 1 ? 1.0 : 0.0;
        converged = 1;
        executed_sweeps = 0;
    }
    gesvdj_barrier();
    const double matrix_scale = pair[0];
    for (uint64_t linear = tid; linear < elements_b; linear += blockDim.x)
        b[linear] = matrix_scale > 0.0 ?
            gesvdj_traits<S>::scale(b[linear], 1.0 / matrix_scale) :
            gesvdj_traits<S>::make(0.0, 0.0);
    if (p.vector_mode) {
        for (uint64_t linear = tid; linear < k * k; linear += blockDim.x) {
            const uint64_t row = linear % k;
            const uint64_t column = linear / k;
            q[linear] = gesvdj_traits<S>::make(row == column ? 1.0 : 0.0, 0.0);
        }
    }
    gesvdj_barrier();

    const double tolerance = p.tolerance;
    const double pair_tolerance = tolerance / __builtin_sqrt((double)(k > 1 ? k - 1 : 1));
    if (k > 1 && p.max_sweeps == 0)
        converged = 0;
    for (uint32_t sweep = 0; sweep < p.max_sweeps && k > 1; ++sweep) {
        if (tid == 0) {
            sweep_changed = 0;
            pair[5] = 0.0;
        }
        gesvdj_barrier();
        for (uint64_t left = 0; left + 1 < k; ++left) {
            for (uint64_t right = left + 1; right < k; ++right) {
                double alpha = 0.0, beta = 0.0, gamma_r = 0.0, gamma_i = 0.0;
                for (uint64_t row = tid; row < rows; row += blockDim.x) {
                    const S x = b[row + left * rows];
                    const S y = b[row + right * rows];
                    const double xr = (double)gesvdj_traits<S>::real(x);
                    const double xi = (double)gesvdj_traits<S>::imag(x);
                    const double yr = (double)gesvdj_traits<S>::real(y);
                    const double yi = (double)gesvdj_traits<S>::imag(y);
                    alpha += xr*xr + xi*xi;
                    beta += yr*yr + yi*yi;
                    gamma_r += xr*yr + xi*yi;
                    gamma_i += xr*yi - xi*yr;
                }
                reduction[0][tid] = alpha;
                reduction[1][tid] = beta;
                reduction[2][tid] = gamma_r;
                reduction[3][tid] = gamma_i;
                gesvdj_barrier();
                if (tid == 0) {
                    alpha = beta = gamma_r = gamma_i = 0.0;
                    for (uint32_t lane = 0; lane < NVK_CUSOLVER_GESVDJ_THREADS; ++lane) {
                        alpha += reduction[0][lane];
                        beta += reduction[1][lane];
                        gamma_r += reduction[2][lane];
                        gamma_i += reduction[3][lane];
                    }
                    const double gamma = __builtin_sqrt(gamma_r*gamma_r + gamma_i*gamma_i);
                    const double denominator = __builtin_sqrt(alpha * beta);
                    const double relative = denominator > 0.0 ? gamma / denominator : 0.0;
                    if (relative > pair[5]) pair[5] = relative;
                    if (relative > pair_tolerance && gamma > 0.0) {
                        const double tau = (beta - alpha) / (2.0 * gamma);
                        const double sign = tau < 0.0 ? -1.0 : 1.0;
                        const double t = sign / (__builtin_fabs(tau) + __builtin_sqrt(1.0 + tau*tau));
                        const double c = 1.0 / __builtin_sqrt(1.0 + t*t);
                        pair[0] = c;
                        pair[1] = t * c;
                        pair[2] = gamma_r / gamma;
                        pair[3] = -gamma_i / gamma;
                        rotate_pair = 1;
                        sweep_changed = 1;
                    } else {
                        rotate_pair = 0;
                    }
                }
                gesvdj_barrier();
                if (rotate_pair) {
                    const double c = pair[0], s = pair[1];
                    const S phase = gesvdj_traits<S>::make(pair[2], pair[3]);
                    const S inverse_phase = gesvdj_traits<S>::conj(phase);
                    for (uint64_t row = tid; row < rows; row += blockDim.x) {
                        const uint64_t x_index = row + left * rows;
                        const uint64_t y_index = row + right * rows;
                        const S x = b[x_index];
                        const S y = gesvdj_traits<S>::mul(b[y_index], phase);
                        b[x_index] = gesvdj_traits<S>::sub(
                            gesvdj_traits<S>::scale(x, c), gesvdj_traits<S>::scale(y, s));
                        b[y_index] = gesvdj_traits<S>::mul(
                            gesvdj_traits<S>::add(gesvdj_traits<S>::scale(x, s),
                                                  gesvdj_traits<S>::scale(y, c)),
                            inverse_phase);
                    }
                    if (p.vector_mode) {
                        for (uint64_t row = tid; row < k; row += blockDim.x) {
                            const uint64_t x_index = row + left * k;
                            const uint64_t y_index = row + right * k;
                            const S x = q[x_index];
                            const S y = gesvdj_traits<S>::mul(q[y_index], phase);
                            q[x_index] = gesvdj_traits<S>::sub(
                                gesvdj_traits<S>::scale(x, c), gesvdj_traits<S>::scale(y, s));
                            q[y_index] = gesvdj_traits<S>::mul(
                                gesvdj_traits<S>::add(gesvdj_traits<S>::scale(x, s),
                                                      gesvdj_traits<S>::scale(y, c)),
                                inverse_phase);
                        }
                    }
                }
                gesvdj_barrier();
            }
        }
        if (tid == 0) {
            executed_sweeps = sweep + 1;
            converged = !sweep_changed;
            pair[4] = pair[5];
        }
        gesvdj_barrier();
        if (converged)
            break;
    }

    if (tid == 0) {
        double residual2 = 0.0;
        double matrix_norm2 = 0.0;
        for (uint64_t column = 0; column < k; ++column)
            matrix_norm2 += gesvdj_column_norm2(b, rows, rows, column);
        for (uint64_t left = 0; left + 1 < k; ++left) {
            for (uint64_t right = left + 1; right < k; ++right) {
                double alpha = 0.0, beta = 0.0, gamma_r = 0.0, gamma_i = 0.0;
                for (uint64_t row = 0; row < rows; ++row) {
                    const S x = b[row + left * rows];
                    const S y = b[row + right * rows];
                    const double xr = (double)gesvdj_traits<S>::real(x);
                    const double xi = (double)gesvdj_traits<S>::imag(x);
                    const double yr = (double)gesvdj_traits<S>::real(y);
                    const double yi = (double)gesvdj_traits<S>::imag(y);
                    alpha += xr*xr + xi*xi;
                    beta += yr*yr + yi*yi;
                    gamma_r += xr*yr + xi*yi;
                    gamma_i += xr*yi - xi*yr;
                }
                const double gamma = __builtin_sqrt(gamma_r*gamma_r + gamma_i*gamma_i);
                if (alpha > 0.0 && beta > 0.0)
                    residual2 += gamma * gamma * (1.0 / alpha + 1.0 / beta);
            }
        }
        const double residual = matrix_scale * __builtin_sqrt(residual2);
        const double matrix_norm = matrix_scale * __builtin_sqrt(matrix_norm2);
        pair[4] = residual;
        converged = residual <= tolerance * matrix_norm;
    }

    if (tid == 0) {
        for (uint64_t column = 0; column < k; ++column) {
            double norm2 = gesvdj_column_norm2(b, rows, rows, column);
            const double norm = __builtin_sqrt(norm2);
            singular[column] = (R)(matrix_scale * norm);
        }
        if (!p.batched || p.sort_values) {
            for (uint64_t left = 0; left < k; ++left) {
                uint64_t best = left;
                for (uint64_t right = left + 1; right < k; ++right)
                    if (singular[right] > singular[best]) best = right;
                if (best != left) {
                    const R temporary_s = singular[left];
                    singular[left] = singular[best];
                    singular[best] = temporary_s;
                    for (uint64_t row = 0; row < rows; ++row) {
                        gesvdj_traits<S>::swap(&b[row + left * rows],
                                               &b[row + best * rows]);
                    }
                    if (p.vector_mode) {
                        for (uint64_t row = 0; row < k; ++row) {
                            gesvdj_traits<S>::swap(&q[row + left * k],
                                                   &q[row + best * k]);
                        }
                    }
                }
            }
        }
        for (uint64_t column = 0; column < k; ++column) {
            const double norm = __builtin_sqrt(gesvdj_column_norm2(b, rows, rows, column));
            if (norm > 0.0)
                for (uint64_t row = 0; row < rows; ++row)
                    b[row + column * rows] = gesvdj_traits<S>::scale(
                        b[row + column * rows], 1.0 / norm);
        }
        *info = converged ? 0 : (int32_t)(k + 1);
        if (p.residual) *(double *)(uintptr_t)p.residual = pair[4];
        if (p.sweeps) *(int32_t *)(uintptr_t)p.sweeps = (int32_t)executed_sweeps;
    }
}

NVK_GESVDJ_ENTRY(nvk_cusolver_sgesvdj_compute, float)
NVK_GESVDJ_ENTRY(nvk_cusolver_dgesvdj_compute, double)
NVK_GESVDJ_ENTRY(nvk_cusolver_cgesvdj_compute, cuComplex)
NVK_GESVDJ_ENTRY(nvk_cusolver_zgesvdj_compute, cuDoubleComplex)
NVK_GESVDJ_FINISH_ENTRY(nvk_cusolver_sgesvdj_finish, float)
NVK_GESVDJ_FINISH_ENTRY(nvk_cusolver_dgesvdj_finish, double)
NVK_GESVDJ_FINISH_ENTRY(nvk_cusolver_cgesvdj_finish, cuComplex)
NVK_GESVDJ_FINISH_ENTRY(nvk_cusolver_zgesvdj_finish, cuDoubleComplex)
#undef NVK_GESVDJ_FINISH_ENTRY
#undef NVK_GESVDJ_ENTRY
