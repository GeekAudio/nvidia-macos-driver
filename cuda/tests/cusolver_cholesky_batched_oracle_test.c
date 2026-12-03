#include "cusolver_cholesky_batched_oracle.h"

#include <stdio.h>
#include <stdlib.h>

static void fail(const char *message)
{
    fprintf(stderr, "FAIL batched Cholesky CPU oracle: %s\n", message);
    exit(1);
}

int main(void)
{
    const int n = NVK_CUSOLVER_BATCHED_N;
    const int lda = NVK_CUSOLVER_BATCHED_LDA;
    const int ldb = NVK_CUSOLVER_BATCHED_LDB;
    for (int fp64 = 0; fp64 <= 1; ++fp64) {
        const size_t width = fp64 ? sizeof(double) : sizeof(float);
        for (int upper = 0; upper <= 1; ++upper) {
            for (int batch = 0; batch < NVK_CUSOLVER_BATCHED_COUNT; ++batch) {
                void *matrix = calloc((size_t)lda * n, width);
                if (!matrix)
                    fail("matrix allocation failed");
                nvk_cholesky_batched_fill_matrix(matrix, fp64, batch,
                                                  n, lda, upper);
                const int expected_info = batch ==
                    NVK_CUSOLVER_BATCHED_COUNT - 1 ? 2 : 0;
                if (nvk_cholesky_batched_cpu_factor(
                        matrix, fp64, n, lda, upper) != expected_info)
                    fail("factorization info mismatch");
                if (!expected_info) {
                    for (int row = 0; row < n; ++row) {
                        for (int column = 0; column < n; ++column) {
                            if ((!upper && row >= column) ||
                                (upper && row <= column)) {
                                const int factor_row = upper ? column : row;
                                const int factor_column = upper ? row : column;
                                const double expected =
                                    nvk_cholesky_batched_factor_value(
                                        batch, factor_row, factor_column);
                                const double actual = nvk_cholesky_batched_load(
                                    matrix, fp64, (size_t)column * lda + row);
                                if (!nvk_cholesky_batched_close(
                                        actual, expected, fp64))
                                    fail("factor value mismatch");
                            }
                        }
                    }
                }
                for (int column = 0; column < n; ++column) {
                    for (int row = n; row < lda; ++row) {
                        if (nvk_cholesky_batched_load(
                                matrix, fp64,
                                (size_t)column * lda + row) != -27182.625)
                            fail("matrix padding guard changed");
                    }
                }
                free(matrix);
            }

            for (int batch = 0;
                 batch < NVK_CUSOLVER_BATCHED_SOLVE_COUNT; ++batch) {
                void *matrix = calloc((size_t)lda * n, width);
                void *rhs = calloc((size_t)ldb, width);
                if (!matrix || !rhs)
                    fail("solve allocation failed");
                nvk_cholesky_batched_fill_matrix(matrix, fp64, batch,
                                                  n, lda, upper);
                nvk_cholesky_batched_fill_rhs(rhs, fp64, batch, n, ldb);
                if (nvk_cholesky_batched_cpu_factor(
                        matrix, fp64, n, lda, upper) != 0)
                    fail("SPD matrix did not factorize");
                nvk_cholesky_batched_cpu_solve(matrix, rhs, fp64,
                                               n, lda, ldb, upper);
                for (int row = 0; row < n; ++row) {
                    const double actual = nvk_cholesky_batched_load(
                        rhs, fp64, (size_t)row);
                    if (!nvk_cholesky_batched_close(
                            actual,
                            nvk_cholesky_batched_solution_value(batch, row),
                            fp64))
                        fail("triangular solve value mismatch");
                }
                for (int row = n; row < ldb; ++row) {
                    if (nvk_cholesky_batched_load(
                            rhs, fp64, (size_t)row) != 9182.375)
                        fail("RHS padding guard changed");
                }
                free(rhs);
                free(matrix);
            }
        }
    }
    puts("cuSOLVER batched Cholesky CPU oracle passed (S/D, lower/upper, info, guards)");
    return 0;
}
