#include "cusolver_complex_cholesky_oracle.h"

#include <stdio.h>
#include <stdlib.h>

static void fail(const char *message)
{
    fprintf(stderr, "FAIL complex Cholesky CPU oracle: %s\n", message);
    exit(1);
}

static void check_factor(void *matrix, int fp64, int batch, int upper)
{
    const int n = NVK_COMPLEX_CHOLESKY_N;
    const int lda = NVK_COMPLEX_CHOLESKY_LDA;
    const int expected_info = batch == NVK_COMPLEX_CHOLESKY_BATCH - 1 ? 2 : 0;
    if (nvk_complex_cholesky_cpu_factor(matrix, fp64, n, lda, upper) !=
        expected_info)
        fail("factorization info mismatch");
    if (!expected_info) {
        for (int column = 0; column < n; ++column) {
            for (int row = 0; row < n; ++row) {
                if ((!upper && row >= column) || (upper && row <= column)) {
                    const int factor_row = upper ? column : row;
                    const int factor_column = upper ? row : column;
                    nvk_complex_oracle_value expected =
                        nvk_complex_cholesky_factor_value(
                            batch, factor_row, factor_column);
                    if (upper)
                        expected.y = -expected.y;
                    const nvk_complex_oracle_value actual =
                        nvk_complex_cholesky_load(
                            matrix, fp64, (size_t)column * lda + row);
                    if (!nvk_complex_cholesky_close(actual, expected, fp64)) {
                        fprintf(stderr,
                                "factor mismatch fp64=%d batch=%d upper=%d row=%d col=%d actual=(%.17g,%.17g) expected=(%.17g,%.17g)\\n",
                                fp64, batch, upper, row, column, actual.x,
                                actual.y, expected.x, expected.y);
                        fail("factor value mismatch");
                    }
                } else {
                    const nvk_complex_oracle_value actual =
                        nvk_complex_cholesky_load(
                            matrix, fp64, (size_t)column * lda + row);
                    if (!nvk_complex_cholesky_close(actual,
                                                    (nvk_complex_oracle_value){
                                                        31415.125, -7.25},
                                                    fp64))
                        fail("unused triangle changed");
                }
            }
        }
    }
    for (int column = 0; column < n; ++column) {
        for (int row = n; row < lda; ++row) {
            const nvk_complex_oracle_value actual =
                nvk_complex_cholesky_load(
                    matrix, fp64, (size_t)column * lda + row);
            if (!nvk_complex_cholesky_close(actual,
                    (nvk_complex_oracle_value){-27182.625, 19.5}, fp64))
                fail("matrix padding changed");
        }
    }
}

int main(void)
{
    const int n = NVK_COMPLEX_CHOLESKY_N;
    const int lda = NVK_COMPLEX_CHOLESKY_LDA;
    const int ldb = NVK_COMPLEX_CHOLESKY_LDB;
    const int nrhs = NVK_COMPLEX_CHOLESKY_NRHS;
    for (int fp64 = 0; fp64 <= 1; ++fp64) {
        const size_t width = fp64 ? 2 * sizeof(double) : 2 * sizeof(float);
        for (int upper = 0; upper <= 1; ++upper) {
            for (int batch = 0; batch < NVK_COMPLEX_CHOLESKY_BATCH; ++batch) {
                void *matrix = calloc((size_t)lda * n, width);
                if (!matrix)
                    fail("factor matrix allocation failed");
                nvk_complex_cholesky_fill_matrix(
                    matrix, fp64, batch, n, lda, upper);
                check_factor(matrix, fp64, batch, upper);
                free(matrix);
            }

            for (int batch = 0;
                 batch < NVK_COMPLEX_CHOLESKY_BATCH_SOLVE; ++batch) {
                void *matrix = calloc((size_t)lda * n, width);
                void *rhs = calloc((size_t)ldb * nrhs, width);
                if (!matrix || !rhs)
                    fail("solve buffers allocation failed");
                nvk_complex_cholesky_fill_matrix(
                    matrix, fp64, batch, n, lda, upper);
                nvk_complex_cholesky_fill_rhs(
                    rhs, fp64, batch, n, ldb, nrhs);
                if (nvk_complex_cholesky_cpu_factor(
                        matrix, fp64, n, lda, upper) != 0)
                    fail("SPD complex matrix did not factorize");
                nvk_complex_cholesky_cpu_solve(
                    matrix, rhs, fp64, n, lda, ldb, nrhs, upper);
                for (int column = 0; column < nrhs; ++column) {
                    for (int row = 0; row < n; ++row) {
                        const nvk_complex_oracle_value actual =
                            nvk_complex_cholesky_load(
                                rhs, fp64, (size_t)column * ldb + row);
                        const nvk_complex_oracle_value expected =
                            nvk_complex_cholesky_solution_value(
                                batch, row, column);
                        if (!nvk_complex_cholesky_close(
                                actual, expected, fp64))
                            fail("triangular solve mismatch");
                    }
                    for (int row = n; row < ldb; ++row) {
                        const nvk_complex_oracle_value actual =
                            nvk_complex_cholesky_load(
                                rhs, fp64, (size_t)column * ldb + row);
                        if (!nvk_complex_cholesky_close(actual,
                                (nvk_complex_oracle_value){9182.375, -11.25},
                                fp64))
                            fail("RHS padding changed");
                    }
                }
                free(rhs);
                free(matrix);
            }
        }
    }
    puts("complex Cholesky CPU oracle passed (C/Z, lower/upper, potrf/potrs)");
    return 0;
}
