#include "cublas_trsm_typed_oracle.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kM = 3, kN = 2, kLd = 5 };

static nvk_trsm_test_value
stored_a_value(int row, int column, int diag, int is_complex)
{
    nvk_trsm_test_value value;
    if (row == column) {
        value.real = 1.75 + 0.25 * row;
        value.imag = is_complex ? 0.2 * (row + 1) : 0.0;
    } else {
        value.real = 0.07 * (1 + 2 * row - column);
        value.imag = is_complex ? 0.025 * (row + column + 1) : 0.0;
    }
    if (diag == 1 && row == column) {
        value.real = NAN;
        value.imag = NAN;
    }
    return value;
}

static int
run_case(int is_double, int is_complex,
        int side, int uplo, int trans, int diag)
{
    const int m = kM;
    const int n = kN;
    const int order = side == 0 ? m : n;
    const size_t scalar_bytes = (is_double ? sizeof(double) : sizeof(float)) *
                                (is_complex ? 2u : 1u);
    const size_t matrix_bytes = (size_t)kLd * (size_t)order * scalar_bytes;
    const size_t rhs_bytes = (size_t)kLd * (size_t)n * scalar_bytes;
    void *a = malloc(matrix_bytes);
    void *b = malloc(rhs_bytes);
    void *expected = malloc(rhs_bytes);
    const nvk_trsm_test_value alpha = { 0.75, is_complex ? -0.2 : 0.0 };
    int passed = 0;
    if (!a || !b || !expected)
        goto cleanup;

    for (int column = 0; column < order; ++column) {
        for (int row = 0; row < kLd; ++row) {
            nvk_trsm_test_value value = { NAN, NAN };
            if (row < order &&
                ((uplo == 1 && row <= column) ||
                 (uplo == 0 && row >= column)))
                value = stored_a_value(row, column, diag, is_complex);
            nvk_trsm_test_store(a, (size_t)row + (size_t)column * kLd,
                                is_double, is_complex, value);
        }
    }
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < kLd; ++row) {
            const nvk_trsm_test_value sentinel = { -999.25, 333.5 };
            nvk_trsm_test_store(b, (size_t)row + (size_t)column * kLd,
                                is_double, is_complex, sentinel);
        }
    }
    nvk_trsm_test_form_rhs(a, b, 0, m, n, kLd, kLd,
                           side, uplo, trans, diag,
                           is_double, is_complex, alpha);
    memcpy(expected, b, rhs_bytes);
    nvk_trsm_test_solve(a, expected, m, n, kLd, kLd,
                        side, uplo, trans, diag,
                        is_double, is_complex, alpha);
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < m; ++row) {
            const size_t index = (size_t)row + (size_t)column * kLd;
            const nvk_trsm_test_value got =
                nvk_trsm_test_load(expected, index, is_double, is_complex);
            const nvk_trsm_test_value reference =
                nvk_trsm_test_solution_value(0, row, column, is_complex);
            if (!nvk_trsm_test_close(got, reference, is_double)) {
                fprintf(stderr, "CPU TRSM oracle mismatch type=%d%d side=%d uplo=%d trans=%d diag=%d row=%d col=%d\n",
                        is_double, is_complex, side, uplo, trans, diag, row, column);
                goto cleanup;
            }
        }
    }
    passed = 1;
cleanup:
    free(expected);
    free(b);
    free(a);
    return passed;
}

int
main(void)
{
    int passed = 1;
    for (int is_double = 0; is_double <= 1; ++is_double) {
        for (int is_complex = 0; is_complex <= 1; ++is_complex) {
            for (int side = 0; side <= 1; ++side) {
                for (int uplo = 0; uplo <= 1; ++uplo) {
                    for (int trans = 0; trans <= 2; ++trans) {
                        for (int diag = 0; diag <= 1; ++diag) {
                            if (!run_case(is_double, is_complex, side, uplo,
                                          trans, diag))
                                passed = 0;
                        }
                    }
                }
            }
        }
    }
    if (passed)
        puts("PASS: CPU TRSM oracle S/D/C/Z left/right upper/lower N/T/C unit/non-unit");
    return passed ? 0 : 1;
}
