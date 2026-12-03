#include "cusolver_complex_geqrf_oracle.h"
#include "cusolver_complex_ungqr_oracle.h"
#include "../include/cuComplex.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int run_case(int fp64, int m, int factor_columns, int output_columns,
                    int k)
{
    const int lda = m + 2;
    const int allocated_columns = factor_columns > output_columns
        ? factor_columns : output_columns;
    const size_t width = nvk_complex_ungqr_element_size(fp64);
    const size_t elements = (size_t)lda * (size_t)allocated_columns;
    const size_t bytes = elements * width;
    const size_t tau_bytes = (size_t)(m < factor_columns ? m : factor_columns) * width;
    const double guard_real = 12345.75;
    const double guard_imag = -23456.5;
    void *original = calloc(bytes ? bytes : 1, 1);
    void *factor = calloc(bytes ? bytes : 1, 1);
    void *tau = calloc(tau_bytes ? tau_bytes : 1, 1);
    void *q = calloc(bytes ? bytes : 1, 1);
    if (!original || !factor || !tau || !q) {
        free(original); free(factor); free(tau); free(q);
        return 0;
    }

    nvk_complex_geqrf_fill(factor, fp64, m, factor_columns, lda);
    memcpy(original, factor, bytes);
    nvk_complex_geqrf_factor(factor, tau, fp64, m, factor_columns, lda);
    for (size_t index = 0; index < elements; ++index) {
        if (fp64)
            ((cuDoubleComplex *)q)[index] =
                (cuDoubleComplex){guard_real, guard_imag};
        else
            ((cuComplex *)q)[index] =
                (cuComplex){(float)guard_real, (float)guard_imag};
    }

    int ok = nvk_complex_ungqr_cpu_reference(
            q, factor, tau, fp64, m, output_columns, k, lda) &&
        nvk_complex_ungqr_verify("complex UNGQR CPU oracle", q, factor, tau,
            original, fp64, m, output_columns, k, lda);
    if (!ok) {
        fprintf(stderr, "FAIL CPU UNGQR oracle m=%d factor_n=%d n=%d k=%d\n",
                m, factor_columns, output_columns, k);
    }

    for (int column = 0; ok && column < output_columns; ++column) {
        for (int row = m; row < lda; ++row) {
            const size_t index = (size_t)row + (size_t)column * lda;
            if (fp64) {
                const cuDoubleComplex value = ((cuDoubleComplex *)q)[index];
                if (value.x != guard_real || value.y != guard_imag)
                    ok = 0;
            } else {
                const cuComplex value = ((cuComplex *)q)[index];
                if (value.x != (float)guard_real || value.y != (float)guard_imag)
                    ok = 0;
            }
        }
    }

    free(original); free(factor); free(tau); free(q);
    return ok;
}

int main(void)
{
    if (!run_case(0, 5, 3, 3, 3) || !run_case(1, 5, 3, 3, 3) ||
        !run_case(0, 4, 4, 4, 2) || !run_case(1, 4, 4, 4, 2) ||
        !run_case(0, 4, 3, 2, 0) || !run_case(1, 4, 3, 2, 0))
        return EXIT_FAILURE;
    puts("cuSOLVER complex UNGQR CPU oracle: PASS");
    return EXIT_SUCCESS;
}
