#include "cusolver_eigen_fixture.h"
#include "cusolver_eigen_oracle.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int sentinel_equal(const void *a, int complex_values, int fp64,
                          size_t index)
{
    const double complex value = nvk_cusolver_eigen_load(
        a, complex_values, fp64, index);
    return creal(value) == 1105.25 &&
           (!complex_values || cimag(value) == -905.5);
}

static int check_case(int complex_values, int fp64, int upper, int n,
                      double matrix_scale)
{
    const int lda = n + 2;
    const size_t a_count = (size_t)lda * n;
    const size_t element_size =
        nvk_cusolver_eigen_element_size(complex_values, fp64);
    void *a = malloc(a_count * element_size);
    double *values = calloc((size_t)n, sizeof(*values));
    double complex *vectors = calloc((size_t)n * n, sizeof(*vectors));
    double complex *matrix = calloc((size_t)n * n, sizeof(*matrix));
    double complex *source = calloc((size_t)n * n, sizeof(*source));
    if (!a || !values || !vectors || !matrix || !source)
        goto fail;

    nvk_cusolver_eigen_fill_matrix(source, n, matrix_scale);
    for (size_t index = 0; index < a_count; ++index)
        nvk_cusolver_eigen_store(a, complex_values, fp64, index,
                                 1105.25 - I * 905.5);
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < n; ++row) {
            if (upper ? row <= column : row >= column) {
                const size_t index = (size_t)row + (size_t)column * lda;
                nvk_cusolver_eigen_store(a, complex_values, fp64, index,
                    source[(size_t)row * n + column]);
            }
        }
    }

    for (int row = 0; row < n; ++row) {
        for (int column = 0; column < n; ++column) {
            const int stored = upper ? row <= column : row >= column;
            source[(size_t)row * n + column] = stored
                ? nvk_cusolver_eigen_load(a, complex_values, fp64,
                    (size_t)row + (size_t)column * lda)
                : conj(nvk_cusolver_eigen_load(a, complex_values, fp64,
                    (size_t)column + (size_t)row * lda));
        }
    }

    if (!nvk_cusolver_eigen_oracle(a, complex_values, fp64, n, lda, upper,
                                   values, vectors, matrix)) {
        fprintf(stderr, "CPU oracle did not converge complex=%d fp64=%d upper=%d n=%d\n",
                complex_values, fp64, upper, n);
        goto fail;
    }

    double norm_a = 0.0;
    double residual = 0.0;
    double orthogonality = 0.0;
    for (int row = 0; row < n; ++row) {
        for (int column = 0; column < n; ++column) {
            const double complex value = source[(size_t)row * n + column];
            norm_a += creal(value * conj(value));
            double complex product = 0.0;
            for (int inner = 0; inner < n; ++inner)
                product += source[(size_t)row * n + inner] *
                           vectors[(size_t)inner * n + column];
            const double complex difference = product -
                values[column] * vectors[(size_t)row * n + column];
            residual += creal(difference * conj(difference));

            double complex dot = 0.0;
            for (int inner = 0; inner < n; ++inner)
                dot += conj(vectors[(size_t)inner * n + row]) *
                       vectors[(size_t)inner * n + column];
            if (row == column)
                dot -= 1.0;
            const double error = cabs(dot);
            if (error > orthogonality)
                orthogonality = error;
        }
        if (row && values[row] < values[row - 1]) {
            fprintf(stderr, "CPU oracle eigenvalues not sorted\n");
            goto fail;
        }
    }
    residual = sqrt(residual) / (norm_a > 0.0 ? sqrt(norm_a) : 1.0);
    if (residual > 2e-12 || orthogonality > 2e-12) {
        fprintf(stderr,
                "CPU oracle residual/orthogonality failure: %.3e / %.3e\n",
                residual, orthogonality);
        goto fail;
    }
    for (int column = 0; column < n; ++column) {
        for (int row = n; row < lda; ++row) {
            if (!sentinel_equal(a, complex_values, fp64,
                                (size_t)row + (size_t)column * lda)) {
                fprintf(stderr, "CPU fixture changed A padding\n");
                goto fail;
            }
        }
    }

    const char *solver = complex_values ? (fp64 ? "Zheevd" : "Cheevd")
                                        : (fp64 ? "Dsyevd" : "Ssyevd");
    printf("PASS CPU oracle %s upper=%d n=%d scale=%.1e residual=%.3e orth=%.3e\n",
           solver, upper, n, matrix_scale, residual, orthogonality);
    free(source);
    free(matrix);
    free(vectors);
    free(values);
    free(a);
    return 1;

fail:
    free(source);
    free(matrix);
    free(vectors);
    free(values);
    free(a);
    return 0;
}

int main(void)
{
    const double scales[] = {1e-12, 1.0, 1e12, 1e38};
    for (int complex_values = 0; complex_values <= 1; ++complex_values)
        for (int fp64 = 0; fp64 <= 1; ++fp64)
            for (int upper = 0; upper <= 1; ++upper)
                for (size_t scale = 0; scale < sizeof(scales) / sizeof(scales[0]);
                     ++scale)
                    if (!check_case(complex_values, fp64, upper, 1, scales[scale]) ||
                        !check_case(complex_values, fp64, upper, 2, scales[scale]) ||
                        !check_case(complex_values, fp64, upper, 5, scales[scale]))
                        return 1;
    return 0;
}
