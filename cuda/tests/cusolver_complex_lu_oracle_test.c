#include "cusolver_complex_lu_oracle.h"

#include <cuComplex.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void load_components(const void *data, int fp64, size_t index,
                            double *real, double *imag)
{
    if (fp64) {
        const cuDoubleComplex value = ((const cuDoubleComplex *)data)[index];
        *real = value.x;
        *imag = value.y;
    } else {
        const cuComplex value = ((const cuComplex *)data)[index];
        *real = value.x;
        *imag = value.y;
    }
}

static int check_factor(int fp64, int m, int n)
{
    const int lda = m + 2;
    const size_t width = fp64 ? sizeof(cuDoubleComplex) : sizeof(cuComplex);
    const size_t count = (size_t)lda * (size_t)n;
    void *a = calloc(count, width);
    void *original = calloc(count, width);
    void *permuted = calloc(count, width);
    int *pivots = calloc((size_t)(m < n ? m : n), sizeof(*pivots));
    if (!a || !original || !permuted || !pivots)
        goto fail;
    nvk_complex_lu_fill(a, fp64, m, n, lda, 1);
    nvk_complex_lu_fill(original, fp64, m, n, lda, 1);
    if (nvk_complex_lu_factor(a, fp64, m, n, lda, pivots, 1) != 0)
        goto fail;
    if (pivots[0] == 1)
        goto fail;
    memcpy(permuted, original, count * width);
    for (int k = 0; k < (m < n ? m : n); ++k) {
        const int pivot = pivots[k] - 1;
        for (int column = 0; column < n; ++column) {
            const size_t first = (size_t)k + (size_t)column * (size_t)lda;
            const size_t second = (size_t)pivot + (size_t)column * (size_t)lda;
            if (fp64) {
                cuDoubleComplex *values = (cuDoubleComplex *)permuted;
                const cuDoubleComplex temporary = values[first];
                values[first] = values[second];
                values[second] = temporary;
            } else {
                cuComplex *values = (cuComplex *)permuted;
                const cuComplex temporary = values[first];
                values[first] = values[second];
                values[second] = temporary;
            }
        }
    }

    double max_error = 0.0;
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < m; ++row) {
            double expected_x = 0.0;
            double expected_y = 0.0;
            for (int k = 0; k <= (row < column ? row : column) && k < m && k < n; ++k) {
                const size_t lower_index = (size_t)row + (size_t)k * (size_t)lda;
                const size_t upper_index = (size_t)k + (size_t)column * (size_t)lda;
                double lr, li, ur, ui;
                if (fp64) {
                    const cuDoubleComplex l = ((const cuDoubleComplex *)a)[lower_index];
                    const cuDoubleComplex u = ((const cuDoubleComplex *)a)[upper_index];
                    lr = row == k ? 1.0 : l.x; li = row == k ? 0.0 : l.y;
                    ur = u.x; ui = u.y;
                } else {
                    const cuComplex l = ((const cuComplex *)a)[lower_index];
                    const cuComplex u = ((const cuComplex *)a)[upper_index];
                    lr = row == k ? 1.0 : l.x; li = row == k ? 0.0 : l.y;
                    ur = u.x; ui = u.y;
                }
                expected_x += lr * ur - li * ui;
                expected_y += lr * ui + li * ur;
            }
            const size_t target_index = (size_t)row +
                                        (size_t)column * (size_t)lda;
            double target_x, target_y;
            load_components(permuted, fp64, target_index, &target_x, &target_y);
            const double residual = hypot(expected_x - target_x,
                                          expected_y - target_y);
            if (residual > max_error)
                max_error = residual;
        }
    }
    if (max_error > (fp64 ? 1e-11 : 5e-5))
        goto fail;
    free(a); free(original); free(permuted); free(pivots);
    return 1;
fail:
    free(a); free(original); free(permuted); free(pivots);
    return 0;
}

static int check_solve(int fp64, int trans, int no_pivot)
{
    const int n = 5, nrhs = 3, lda = 7, ldb = 8;
    const size_t width = fp64 ? sizeof(cuDoubleComplex) : sizeof(cuComplex);
    const size_t a_count = (size_t)lda * n;
    const size_t b_count = (size_t)ldb * nrhs;
    void *a = calloc(a_count, width);
    void *b = calloc(b_count, width);
    void *x = calloc(b_count, width);
    int pivots[5] = {0};
    if (!a || !b || !x)
        goto fail;
    nvk_complex_lu_fill(a, fp64, n, n, lda, !no_pivot);
    nvk_complex_lu_fill_solution(x, fp64, n, nrhs, ldb);
    nvk_complex_lu_make_rhs(b, fp64, a, trans, n, nrhs, lda, ldb);
    if (nvk_complex_lu_factor(a, fp64, n, n, lda,
                              no_pivot ? NULL : pivots, !no_pivot) != 0)
        goto fail;
    if (nvk_complex_lu_solve(b, fp64, trans, n, nrhs, a, lda,
                             no_pivot ? NULL : pivots, ldb) != 0)
        goto fail;
    for (int rhs = 0; rhs < nrhs; ++rhs) {
        for (int row = 0; row < n; ++row) {
            const size_t index = (size_t)row + (size_t)rhs * ldb;
            if (nvk_complex_lu_distance(b, x, fp64, index) >
                (fp64 ? 3e-11 : 7e-5))
                goto fail;
        }
    }
    free(a); free(b); free(x);
    return 1;
fail:
    free(a); free(b); free(x);
    return 0;
}

int main(void)
{
    for (int fp64 = 0; fp64 <= 1; ++fp64) {
        if (!check_factor(fp64, 5, 3) || !check_factor(fp64, 3, 5)) {
            fprintf(stderr, "complex getrf CPU oracle failed fp64=%d\n", fp64);
            return 1;
        }
        for (int trans = 0; trans <= 2; ++trans) {
            if (!check_solve(fp64, trans, 0)) {
                fprintf(stderr, "complex getrs CPU oracle failed fp64=%d trans=%d\n",
                        fp64, trans);
                return 1;
            }
        }
        if (!check_solve(fp64, 0, 1)) {
            fprintf(stderr, "complex getrs no-pivot oracle failed fp64=%d\n", fp64);
            return 1;
        }
    }
    puts("complex C/Z getrf/getrs CPU oracle passed for rectangular, pivoted, N/T/C cases");
    return 0;
}
