#include "cusolver_gesvda_oracle.h"

#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void make_matrix(double complex *a, int lda, int complex_values,
                        double sigma0, double sigma1, double sigma2)
{
    const int m = 5, n = 3;
    double complex q[m * n];
    double complex v[n * n];
    memset(q, 0, sizeof(q));
    memset(v, 0, sizeof(v));
    const double half = 1.0 / sqrt(2.0);
    q[0 * n + 0] = 1.0;
    q[1 * n + 1] = half;
    q[2 * n + 1] = complex_values ? I * half : half;
    q[3 * n + 2] = 0.8;
    q[4 * n + 2] = 0.6;

    const double cosine = cos(0.37), sine = sin(0.37);
    const double complex phase = complex_values
        ? cos(0.51) + I * sin(0.51) : 1.0;
    v[0 * n + 0] = cosine;
    v[1 * n + 0] = sine * phase;
    v[0 * n + 1] = -sine * conj(phase);
    v[1 * n + 1] = cosine;
    v[2 * n + 2] = 1.0;
    const double singular[] = {sigma0, sigma1, sigma2};

    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < lda; ++row)
            a[row + (size_t)column * lda] = row < m ? 0.0 : 1901.0 - I * 79.0;
        for (int row = 0; row < m; ++row) {
            double complex value = 0.0;
            for (int k = 0; k < n; ++k)
                value += q[row * n + k] * singular[k] *
                         conj(v[column * n + k]);
            a[row + (size_t)column * lda] = value;
        }
    }
}

static int check_case(int complex_values, int rank)
{
    const int m = 5, n = 3, lda = 7, ldu = 8, ldv = 5;
    double complex a[lda * n];
    double singular[rank + 1];
    double complex u[ldu * rank];
    double complex v[ldv * rank];
    make_matrix(a, lda, complex_values, 5.0, 2.5, 0.9);
    for (size_t i = 0; i < sizeof(u) / sizeof(u[0]); ++i)
        u[i] = 823.5 - I * 91.25;
    for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); ++i)
        v[i] = 823.5 - I * 91.25;
    for (size_t i = 0; i < sizeof(singular) / sizeof(singular[0]); ++i)
        singular[i] = -123.0;
    double residual = -1.0;
    if (!nvk_cusolver_gesvda_oracle(a, m, n, lda, rank, singular, u, ldu,
                                   v, ldv, &residual))
        return 0;
    if (fabs(singular[0] - 5.0) > 1e-9 ||
        (rank > 1 && fabs(singular[1] - 2.5) > 1e-9) ||
        !(fabs(residual) < 1e-9) || singular[rank] != -123.0)
        return 0;
    for (int column = 0; column < rank; ++column) {
        for (int row = 0; row < rank; ++row) {
            double complex dot_u = 0.0, dot_v = 0.0;
            for (int k = 0; k < m; ++k)
                dot_u += conj(u[k + (size_t)row * ldu]) *
                         u[k + (size_t)column * ldu];
            for (int k = 0; k < n; ++k)
                dot_v += conj(v[k + (size_t)row * ldv]) *
                         v[k + (size_t)column * ldv];
            const double expected = row == column ? 1.0 : 0.0;
            if (cabs(dot_u - expected) > 1e-9 ||
                cabs(dot_v - expected) > 1e-9)
                return 0;
        }
    }
    double complex q[15] = {0}, right_vectors[9] = {0};
    const double half = 1.0 / sqrt(2.0);
    q[0 * n + 0] = 1.0;
    q[1 * n + 1] = half;
    q[2 * n + 1] = complex_values ? I * half : half;
    q[3 * n + 2] = 0.8;
    q[4 * n + 2] = 0.6;
    const double cosine = cos(0.37), sine = sin(0.37);
    const double complex phase = complex_values
        ? cos(0.51) + I * sin(0.51) : 1.0;
    right_vectors[0 * n + 0] = cosine;
    right_vectors[1 * n + 0] = sine * phase;
    right_vectors[0 * n + 1] = -sine * conj(phase);
    right_vectors[1 * n + 1] = cosine;
    right_vectors[2 * n + 2] = 1.0;
    const double known_singular[] = {5.0, 2.5, 0.9};
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < m; ++row) {
            double complex approximation = 0.0;
            for (int k = 0; k < rank; ++k)
                approximation += u[row + (size_t)k * ldu] * singular[k] *
                    conj(v[column + (size_t)k * ldv]);
            double complex expected = 0.0;
            for (int k = 0; k < rank; ++k)
                expected += q[row * n + k] * known_singular[k] *
                    conj(right_vectors[column * n + k]);
            if (cabs(approximation - expected) > 1e-12)
                return 0;
        }
    }
    for (int column = 0; column < rank; ++column) {
        for (int row = m; row < ldu; ++row)
            if (u[row + (size_t)column * ldu] != 823.5 - I * 91.25)
                return 0;
        for (int row = n; row < ldv; ++row)
            if (v[row + (size_t)column * ldv] != 823.5 - I * 91.25)
                return 0;
    }
    return 1;
}

int main(void)
{
    if (!check_case(0, 3) || !check_case(1, 3) ||
        !check_case(0, 2) || !check_case(1, 2)) {
        fprintf(stderr, "cuSOLVER gesvda CPU oracle failed\n");
        return 1;
    }
    puts("cuSOLVER gesvda CPU oracle passed for real/complex full and truncated ranks");
    return 0;
}
