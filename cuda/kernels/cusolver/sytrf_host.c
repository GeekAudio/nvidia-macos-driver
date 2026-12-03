#include "sytrf_host.h"

#include "../../include/cuComplex.h"

#include <complex.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <vecLib/clapack.h>

_Static_assert(sizeof(__CLPK_integer) == sizeof(int32_t), "Accelerate LAPACK uses 32-bit pivots");
_Static_assert(sizeof(__CLPK_complex) == sizeof(cuComplex), "complex single storage ABI");
_Static_assert(sizeof(__CLPK_doublecomplex) == sizeof(cuDoubleComplex), "complex double storage ABI");

static int workspace_query_s(int n, int *lwork)
{
    if (!lwork || n < 0)
        return -1;
    if (n == 0) {
        *lwork = 1;
        return 0;
    }
    char uplo = 'L';
    __CLPK_integer nn = n, lda = n, query_size = -1, info = 0, pivot = 1;
    float a = 0.0f, query = 0.0f;
    (void)ssytrf_(&uplo, &nn, &a, &lda, &pivot, &query, &query_size, &info);
    if (info != 0 || !isfinite(query) || query < n || query >= 2147483648.0f)
        return -1;
    *lwork = (int)ceilf(query);
    return 0;
}

static int workspace_query_d(int n, int *lwork)
{
    if (!lwork || n < 0)
        return -1;
    if (n == 0) {
        *lwork = 1;
        return 0;
    }
    char uplo = 'L';
    __CLPK_integer nn = n, lda = n, query_size = -1, info = 0, pivot = 1;
    double a = 0.0, query = 0.0;
    (void)dsytrf_(&uplo, &nn, &a, &lda, &pivot, &query, &query_size, &info);
    if (info != 0 || !isfinite(query) || query < n || query > (double)INT_MAX)
        return -1;
    *lwork = (int)ceil(query);
    return 0;
}

static int workspace_query_c(int n, int *lwork)
{
    if (!lwork || n < 0)
        return -1;
    if (n == 0) {
        *lwork = 1;
        return 0;
    }
    char uplo = 'L';
    __CLPK_integer nn = n, lda = n, query_size = -1, info = 0, pivot = 1;
    __CLPK_complex a = {0.0f, 0.0f}, query = {0.0f, 0.0f};
    (void)csytrf_(&uplo, &nn, &a, &lda, &pivot, &query, &query_size, &info);
    if (info != 0 || !isfinite(query.r) || query.r < n || query.r >= 2147483648.0f)
        return -1;
    *lwork = (int)ceilf(query.r);
    return 0;
}

static int workspace_query_z(int n, int *lwork)
{
    if (!lwork || n < 0)
        return -1;
    if (n == 0) {
        *lwork = 1;
        return 0;
    }
    char uplo = 'L';
    __CLPK_integer nn = n, lda = n, query_size = -1, info = 0, pivot = 1;
    __CLPK_doublecomplex a = {0.0, 0.0}, query = {0.0, 0.0};
    (void)zsytrf_(&uplo, &nn, &a, &lda, &pivot, &query, &query_size, &info);
    if (info != 0 || !isfinite(query.r) || query.r < n || query.r > (double)INT_MAX)
        return -1;
    *lwork = (int)ceil(query.r);
    return 0;
}

int nvk_cusolver_sytrf_host_workspace_size(cudaDataType type, int n, int *lwork)
{
    switch (type) {
    case CUDA_R_32F: return workspace_query_s(n, lwork);
    case CUDA_R_64F: return workspace_query_d(n, lwork);
    case CUDA_C_32F: return workspace_query_c(n, lwork);
    case CUDA_C_64F: return workspace_query_z(n, lwork);
    default: return -1;
    }
}

static int no_pivot_ssytrf(char uplo, int n, float *a, int lda, int *info)
{
    *info = 0;
    if (uplo == 'L') {
        for (int k = 0; k < n; ++k) {
            const float d = a[k + (size_t)k * lda];
            if (d == 0.0f) { *info = k + 1; return 0; }
            for (int i = k + 1; i < n; ++i)
                a[i + (size_t)k * lda] /= d;
            for (int j = k + 1; j < n; ++j) {
                for (int i = j; i < n; ++i)
                    a[i + (size_t)j * lda] -=
                        a[i + (size_t)k * lda] * d * a[j + (size_t)k * lda];
            }
        }
    } else {
        for (int k = n - 1; k >= 0; --k) {
            const float d = a[k + (size_t)k * lda];
            if (d == 0.0f) { *info = k + 1; return 0; }
            for (int i = 0; i < k; ++i)
                a[i + (size_t)k * lda] /= d;
            for (int j = 0; j < k; ++j) {
                for (int i = 0; i <= j; ++i)
                    a[i + (size_t)j * lda] -=
                        a[i + (size_t)k * lda] * d * a[j + (size_t)k * lda];
            }
        }
    }
    return 0;
}

static int no_pivot_dsytrf(char uplo, int n, double *a, int lda, int *info)
{
    *info = 0;
    if (uplo == 'L') {
        for (int k = 0; k < n; ++k) {
            const double d = a[k + (size_t)k * lda];
            if (d == 0.0) { *info = k + 1; return 0; }
            for (int i = k + 1; i < n; ++i)
                a[i + (size_t)k * lda] /= d;
            for (int j = k + 1; j < n; ++j) {
                for (int i = j; i < n; ++i)
                    a[i + (size_t)j * lda] -=
                        a[i + (size_t)k * lda] * d * a[j + (size_t)k * lda];
            }
        }
    } else {
        for (int k = n - 1; k >= 0; --k) {
            const double d = a[k + (size_t)k * lda];
            if (d == 0.0) { *info = k + 1; return 0; }
            for (int i = 0; i < k; ++i)
                a[i + (size_t)k * lda] /= d;
            for (int j = 0; j < k; ++j) {
                for (int i = 0; i <= j; ++i)
                    a[i + (size_t)j * lda] -=
                        a[i + (size_t)k * lda] * d * a[j + (size_t)k * lda];
            }
        }
    }
    return 0;
}

static int no_pivot_csytrf(char uplo, int n, cuComplex *a, int lda, int *info)
{
    *info = 0;
    if (uplo == 'L') {
        for (int k = 0; k < n; ++k) {
            const float complex d = a[k + (size_t)k * lda].x +
                                    a[k + (size_t)k * lda].y * I;
            if (crealf(d) == 0.0f && cimagf(d) == 0.0f) { *info = k + 1; return 0; }
            for (int i = k + 1; i < n; ++i) {
                const size_t at = i + (size_t)k * lda;
                const float complex v = a[at].x + a[at].y * I;
                const float complex q = v / d;
                a[at] = (cuComplex){crealf(q), cimagf(q)};
            }
            for (int j = k + 1; j < n; ++j) {
                const float complex lj = a[j + (size_t)k * lda].x +
                                         a[j + (size_t)k * lda].y * I;
                for (int i = j; i < n; ++i) {
                    const size_t at = i + (size_t)j * lda;
                    const float complex li = a[i + (size_t)k * lda].x +
                                             a[i + (size_t)k * lda].y * I;
                    const float complex old = a[at].x + a[at].y * I;
                    const float complex next = old - li * d * lj;
                    a[at] = (cuComplex){crealf(next), cimagf(next)};
                }
            }
        }
    } else {
        for (int k = n - 1; k >= 0; --k) {
            const float complex d = a[k + (size_t)k * lda].x +
                                    a[k + (size_t)k * lda].y * I;
            if (crealf(d) == 0.0f && cimagf(d) == 0.0f) { *info = k + 1; return 0; }
            for (int i = 0; i < k; ++i) {
                const size_t at = (size_t)i + (size_t)k * lda;
                const float complex v = a[at].x + a[at].y * I;
                const float complex q = v / d;
                a[at] = (cuComplex){crealf(q), cimagf(q)};
            }
            for (int j = 0; j < k; ++j) {
                const float complex uj = a[j + (size_t)k * lda].x +
                                         a[j + (size_t)k * lda].y * I;
                for (int i = 0; i <= j; ++i) {
                    const size_t at = i + (size_t)j * lda;
                    const float complex ui = a[i + (size_t)k * lda].x +
                                             a[i + (size_t)k * lda].y * I;
                    const float complex old = a[at].x + a[at].y * I;
                    const float complex next = old - ui * d * uj;
                    a[at] = (cuComplex){crealf(next), cimagf(next)};
                }
            }
        }
    }
    return 0;
}

static int no_pivot_zsytrf(char uplo, int n, cuDoubleComplex *a, int lda, int *info)
{
    *info = 0;
    if (uplo == 'L') {
        for (int k = 0; k < n; ++k) {
            const double complex d = a[k + (size_t)k * lda].x +
                                     a[k + (size_t)k * lda].y * I;
            if (creal(d) == 0.0 && cimag(d) == 0.0) { *info = k + 1; return 0; }
            for (int i = k + 1; i < n; ++i) {
                const size_t at = i + (size_t)k * lda;
                const double complex v = a[at].x + a[at].y * I;
                const double complex q = v / d;
                a[at] = (cuDoubleComplex){creal(q), cimag(q)};
            }
            for (int j = k + 1; j < n; ++j) {
                const double complex lj = a[j + (size_t)k * lda].x +
                                          a[j + (size_t)k * lda].y * I;
                for (int i = j; i < n; ++i) {
                    const size_t at = i + (size_t)j * lda;
                    const double complex li = a[i + (size_t)k * lda].x +
                                              a[i + (size_t)k * lda].y * I;
                    const double complex old = a[at].x + a[at].y * I;
                    const double complex next = old - li * d * lj;
                    a[at] = (cuDoubleComplex){creal(next), cimag(next)};
                }
            }
        }
    } else {
        for (int k = n - 1; k >= 0; --k) {
            const double complex d = a[k + (size_t)k * lda].x +
                                     a[k + (size_t)k * lda].y * I;
            if (creal(d) == 0.0 && cimag(d) == 0.0) { *info = k + 1; return 0; }
            for (int i = 0; i < k; ++i) {
                const size_t at = (size_t)i + (size_t)k * lda;
                const double complex v = a[at].x + a[at].y * I;
                const double complex q = v / d;
                a[at] = (cuDoubleComplex){creal(q), cimag(q)};
            }
            for (int j = 0; j < k; ++j) {
                const double complex uj = a[j + (size_t)k * lda].x +
                                          a[j + (size_t)k * lda].y * I;
                for (int i = 0; i <= j; ++i) {
                    const size_t at = i + (size_t)j * lda;
                    const double complex ui = a[i + (size_t)k * lda].x +
                                              a[i + (size_t)k * lda].y * I;
                    const double complex old = a[at].x + a[at].y * I;
                    const double complex next = old - ui * d * uj;
                    a[at] = (cuDoubleComplex){creal(next), cimag(next)};
                }
            }
        }
    }
    return 0;
}

#define DEFINE_REAL_FACTOR(NAME, TYPE, LAPACK, NOPIVOT) \
static int factor_##NAME(char uplo, int n, TYPE *a, int lda, int32_t *ipiv, int *out_info) \
{ \
    if (!ipiv) return NOPIVOT(uplo, n, a, lda, out_info); \
    int work_count; \
    if (workspace_query_##NAME(n, &work_count) != 0) return -1; \
    TYPE *work = calloc((size_t)work_count, sizeof(*work)); \
    __CLPK_integer *pivots = calloc((size_t)n, sizeof(*pivots)); \
    if (!work || !pivots) { free(work); free(pivots); return -1; } \
    __CLPK_integer nn = n, ll = lda, lw = work_count, info = 0; \
    (void)LAPACK(&uplo, &nn, a, &ll, pivots, work, &lw, &info); \
    for (int i = 0; i < n; ++i) ipiv[i] = (int32_t)pivots[i]; \
    free(work); free(pivots); \
    *out_info = (int)info; \
    return 0; \
}

DEFINE_REAL_FACTOR(s, float, ssytrf_, no_pivot_ssytrf)
DEFINE_REAL_FACTOR(d, double, dsytrf_, no_pivot_dsytrf)

static int factor_c(char uplo, int n, cuComplex *a, int lda, int32_t *ipiv, int *out_info)
{
    if (!ipiv)
        return no_pivot_csytrf(uplo, n, a, lda, out_info);
    int work_count;
    if (workspace_query_c(n, &work_count) != 0)
        return -1;
    const size_t elements = ((size_t)n - 1) * (size_t)lda + (size_t)n;
    __CLPK_complex *matrix = calloc(elements ? elements : 1, sizeof(*matrix));
    __CLPK_complex *work = calloc((size_t)work_count, sizeof(*work));
    __CLPK_integer *pivots = calloc((size_t)n, sizeof(*pivots));
    if (!matrix || !work || !pivots) {
        free(matrix); free(work); free(pivots);
        return -1;
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const size_t at = (size_t)i + (size_t)j * lda;
            matrix[at].r = a[at].x;
            matrix[at].i = a[at].y;
        }
    }
    __CLPK_integer nn = n, ll = lda, lw = work_count, info = 0;
    (void)csytrf_(&uplo, &nn, matrix, &ll, pivots, work, &lw, &info);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const size_t at = (size_t)i + (size_t)j * lda;
            a[at].x = matrix[at].r;
            a[at].y = matrix[at].i;
        }
    }
    for (int i = 0; i < n; ++i) ipiv[i] = (int32_t)pivots[i];
    free(matrix); free(work); free(pivots);
    *out_info = (int)info;
    return 0;
}

static int factor_z(char uplo, int n, cuDoubleComplex *a, int lda, int32_t *ipiv,
                    int *out_info)
{
    if (!ipiv)
        return no_pivot_zsytrf(uplo, n, a, lda, out_info);
    int work_count;
    if (workspace_query_z(n, &work_count) != 0)
        return -1;
    const size_t elements = ((size_t)n - 1) * (size_t)lda + (size_t)n;
    __CLPK_doublecomplex *matrix = calloc(elements ? elements : 1, sizeof(*matrix));
    __CLPK_doublecomplex *work = calloc((size_t)work_count, sizeof(*work));
    __CLPK_integer *pivots = calloc((size_t)n, sizeof(*pivots));
    if (!matrix || !work || !pivots) {
        free(matrix); free(work); free(pivots);
        return -1;
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const size_t at = (size_t)i + (size_t)j * lda;
            matrix[at].r = a[at].x;
            matrix[at].i = a[at].y;
        }
    }
    __CLPK_integer nn = n, ll = lda, lw = work_count, info = 0;
    (void)zsytrf_(&uplo, &nn, matrix, &ll, pivots, work, &lw, &info);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const size_t at = (size_t)i + (size_t)j * lda;
            a[at].x = matrix[at].r;
            a[at].y = matrix[at].i;
        }
    }
    for (int i = 0; i < n; ++i) ipiv[i] = (int32_t)pivots[i];
    free(matrix); free(work); free(pivots);
    *out_info = (int)info;
    return 0;
}

int nvk_cusolver_sytrf_host_factor(cudaDataType type, char uplo, int n, void *a,
                                   int lda, int32_t *ipiv, int *info)
{
    if (!info || (uplo != 'L' && uplo != 'U') || n < 0 || lda < (n ? n : 1))
        return -1;
    *info = 0;
    if (n == 0)
        return 0;
    if (!a)
        return -1;
    switch (type) {
    case CUDA_R_32F: return factor_s(uplo, n, a, lda, ipiv, info);
    case CUDA_R_64F: return factor_d(uplo, n, a, lda, ipiv, info);
    case CUDA_C_32F: return factor_c(uplo, n, a, lda, ipiv, info);
    case CUDA_C_64F: return factor_z(uplo, n, a, lda, ipiv, info);
    default: return -1;
    }
}

int nvk_cusolver_sytrf_host_validate_pivots(char uplo, int n, const int64_t *ipiv)
{
    if (!ipiv)
        return 0;
    if (n < 0 || (uplo != 'L' && uplo != 'U'))
        return -1;
    if (uplo == 'L') {
        for (int k = 0; k < n;) {
            const int64_t p = ipiv[k];
            if (p > 0) {
                if (p < (int64_t)k + 1 || p > n)
                    return -1;
                ++k;
            } else {
                if (p < -((int64_t)n) || k + 1 >= n || ipiv[k + 1] != p)
                    return -1;
                k += 2;
            }
        }
    } else {
        for (int k = n - 1; k >= 0;) {
            const int64_t p = ipiv[k];
            if (p > 0) {
                if (p > (int64_t)k + 1)
                    return -1;
                --k;
            } else {
                if (p < -((int64_t)n) || k == 0 || ipiv[k - 1] != p)
                    return -1;
                k -= 2;
            }
        }
    }
    return 0;
}

static int pivots_to_lapack(int n, const int64_t *source, __CLPK_integer *target)
{
    for (int i = 0; i < n; ++i) {
        const int64_t p = source ? source[i] : (int64_t)i + 1;
        if (p < INT32_MIN || p > INT32_MAX)
            return -1;
        target[i] = (__CLPK_integer)p;
    }
    return 0;
}

#define DEFINE_REAL_SOLVE(NAME, TYPE, LAPACK) \
static int solve_##NAME(char uplo, int n, int nrhs, const void *a, int lda, \
                        const int64_t *ipiv, void *b, int ldb, int *out_info) \
{ \
    __CLPK_integer *pivots = calloc((size_t)n, sizeof(*pivots)); \
    if (!pivots) return -1; \
    if (pivots_to_lapack(n, ipiv, pivots) != 0) { free(pivots); return -1; } \
    __CLPK_integer nn = n, rr = nrhs, ll_a = lda, ll_b = ldb, info = 0; \
    (void)LAPACK(&uplo, &nn, &rr, (TYPE *)a, &ll_a, pivots, (TYPE *)b, &ll_b, &info); \
    free(pivots); \
    *out_info = (int)info; \
    return 0; \
}

DEFINE_REAL_SOLVE(s, float, ssytrs_)
DEFINE_REAL_SOLVE(d, double, dsytrs_)

static int solve_c(char uplo, int n, int nrhs, const cuComplex *a, int lda,
                   const int64_t *ipiv, cuComplex *b, int ldb, int *out_info)
{
    const size_t a_count = ((size_t)n - 1) * (size_t)lda + (size_t)n;
    const size_t b_count = ((size_t)nrhs - 1) * (size_t)ldb + (size_t)n;
    __CLPK_complex *matrix = calloc(a_count ? a_count : 1, sizeof(*matrix));
    __CLPK_complex *rhs = calloc(b_count ? b_count : 1, sizeof(*rhs));
    __CLPK_integer *pivots = calloc((size_t)n, sizeof(*pivots));
    if (!matrix || !rhs || !pivots) {
        free(matrix); free(rhs); free(pivots);
        return -1;
    }
    if (pivots_to_lapack(n, ipiv, pivots) != 0) {
        free(matrix); free(rhs); free(pivots);
        return -1;
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const size_t at = (size_t)i + (size_t)j * lda;
            matrix[at].r = a[at].x;
            matrix[at].i = a[at].y;
        }
    }
    for (int j = 0; j < nrhs; ++j) {
        for (int i = 0; i < n; ++i) {
            const size_t at = (size_t)i + (size_t)j * ldb;
            rhs[at].r = b[at].x;
            rhs[at].i = b[at].y;
        }
    }
    __CLPK_integer nn = n, rr = nrhs, ll_a = lda, ll_b = ldb, info = 0;
    (void)csytrs_(&uplo, &nn, &rr, matrix, &ll_a, pivots, rhs, &ll_b, &info);
    for (int j = 0; j < nrhs; ++j) {
        for (int i = 0; i < n; ++i) {
            const size_t at = (size_t)i + (size_t)j * ldb;
            b[at].x = rhs[at].r;
            b[at].y = rhs[at].i;
        }
    }
    free(matrix); free(rhs); free(pivots);
    *out_info = (int)info;
    return 0;
}

static int solve_z(char uplo, int n, int nrhs, const cuDoubleComplex *a, int lda,
                   const int64_t *ipiv, cuDoubleComplex *b, int ldb, int *out_info)
{
    const size_t a_count = ((size_t)n - 1) * (size_t)lda + (size_t)n;
    const size_t b_count = ((size_t)nrhs - 1) * (size_t)ldb + (size_t)n;
    __CLPK_doublecomplex *matrix = calloc(a_count ? a_count : 1, sizeof(*matrix));
    __CLPK_doublecomplex *rhs = calloc(b_count ? b_count : 1, sizeof(*rhs));
    __CLPK_integer *pivots = calloc((size_t)n, sizeof(*pivots));
    if (!matrix || !rhs || !pivots) {
        free(matrix); free(rhs); free(pivots);
        return -1;
    }
    if (pivots_to_lapack(n, ipiv, pivots) != 0) {
        free(matrix); free(rhs); free(pivots);
        return -1;
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const size_t at = (size_t)i + (size_t)j * lda;
            matrix[at].r = a[at].x;
            matrix[at].i = a[at].y;
        }
    }
    for (int j = 0; j < nrhs; ++j) {
        for (int i = 0; i < n; ++i) {
            const size_t at = (size_t)i + (size_t)j * ldb;
            rhs[at].r = b[at].x;
            rhs[at].i = b[at].y;
        }
    }
    __CLPK_integer nn = n, rr = nrhs, ll_a = lda, ll_b = ldb, info = 0;
    (void)zsytrs_(&uplo, &nn, &rr, matrix, &ll_a, pivots, rhs, &ll_b, &info);
    for (int j = 0; j < nrhs; ++j) {
        for (int i = 0; i < n; ++i) {
            const size_t at = (size_t)i + (size_t)j * ldb;
            b[at].x = rhs[at].r;
            b[at].y = rhs[at].i;
        }
    }
    free(matrix); free(rhs); free(pivots);
    *out_info = (int)info;
    return 0;
}

int nvk_cusolver_sytrs_host_solve(cudaDataType type, char uplo, int n, int nrhs,
                                  const void *a, int lda, const int64_t *ipiv,
                                  void *b, int ldb, int *info)
{
    if (!info || (uplo != 'L' && uplo != 'U') || n < 0 || nrhs < 0 ||
        lda < (n ? n : 1) || ldb < (n ? n : 1))
        return -1;
    *info = 0;
    if (!n || !nrhs)
        return 0;
    if (!a || !b || nvk_cusolver_sytrf_host_validate_pivots(uplo, n, ipiv) != 0)
        return -1;
    switch (type) {
    case CUDA_R_32F: return solve_s(uplo, n, nrhs, a, lda, ipiv, b, ldb, info);
    case CUDA_R_64F: return solve_d(uplo, n, nrhs, a, lda, ipiv, b, ldb, info);
    case CUDA_C_32F: return solve_c(uplo, n, nrhs, a, lda, ipiv, b, ldb, info);
    case CUDA_C_64F: return solve_z(uplo, n, nrhs, a, lda, ipiv, b, ldb, info);
    default: return -1;
    }
}

#pragma clang diagnostic pop
