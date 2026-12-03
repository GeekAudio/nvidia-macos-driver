#include "cusolver_complex_geqrf_oracle.h"

#include "../include/cuComplex.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void)
{
    static const int shapes[][2] = {{7, 5}, {5, 7}, {5, 5}, {0, 3}, {3, 0}};
    for (int fp64 = 0; fp64 <= 1; ++fp64) {
        const size_t width = nvk_complex_geqrf_element_size(fp64);
        for (size_t shape = 0; shape < sizeof(shapes) / sizeof(shapes[0]);
             ++shape) {
            const int m = shapes[shape][0];
            const int n = shapes[shape][1];
            const int lda = (m ? m : 1) + 2;
            const size_t count = (size_t)lda * (size_t)n;
            const int steps = m < n ? m : n;
            void *matrix = calloc(count ? count : 1, width);
            void *original = calloc(count ? count : 1, width);
            void *tau = calloc(steps ? (size_t)steps : 1, width);
            if (!matrix || !original || !tau) {
                fprintf(stderr, "FAIL complex QR oracle allocation\n");
                free(tau);
                free(original);
                free(matrix);
                return 1;
            }
            nvk_complex_geqrf_fill(matrix, fp64, m, n, lda);
            memcpy(original, matrix, count * width);
            nvk_complex_geqrf_factor(matrix, tau, fp64, m, n, lda);
            char label[64];
            (void)snprintf(label, sizeof(label), "C/Z %s %dx%d",
                           fp64 ? "FP64" : "FP32", m, n);
            if (!nvk_complex_geqrf_verify(label, matrix, tau, original,
                                          fp64, m, n, lda)) {
                free(tau);
                free(original);
                free(matrix);
                return 1;
            }
            free(tau);
            free(original);
            free(matrix);
        }
        for (int real_diagonal = 0; real_diagonal <= 1; ++real_diagonal) {
            const int m = 5;
            const int n = 5;
            const int lda = m + 2;
            const size_t count = (size_t)lda * (size_t)n;
            const size_t width = nvk_complex_geqrf_element_size(fp64);
            void *matrix = calloc(count, width);
            void *original = calloc(count, width);
            void *tau = calloc((size_t)m, width);
            if (!matrix || !original || !tau) {
                fprintf(stderr, "FAIL complex QR diagonal oracle allocation\n");
                free(tau);
                free(original);
                free(matrix);
                return 1;
            }
            nvk_complex_geqrf_fill_diagonal(matrix, fp64, m, n, lda,
                                             real_diagonal);
            memcpy(original, matrix, count * width);
            nvk_complex_geqrf_factor(matrix, tau, fp64, m, n, lda);
            char label[64];
            (void)snprintf(label, sizeof(label),
                           "C/Z %s diagonal %s",
                           fp64 ? "FP64" : "FP32",
                           real_diagonal ? "real" : "complex");
            if (!nvk_complex_geqrf_verify(label, matrix, tau, original,
                                          fp64, m, n, lda)) {
                free(tau);
                free(original);
                free(matrix);
                return 1;
            }
            for (int k = 0; k < m; ++k) {
                const double tau_real = fp64
                    ? ((const cuDoubleComplex *)tau)[k].x
                    : ((const cuComplex *)tau)[k].x;
                const double tau_imag = fp64
                    ? ((const cuDoubleComplex *)tau)[k].y
                    : ((const cuComplex *)tau)[k].y;
                if ((real_diagonal &&
                     (tau_real != 0.0 || tau_imag != 0.0)) ||
                    (!real_diagonal && tau_imag == 0.0)) {
                    fprintf(stderr, "FAIL %s: reflector tau edge case\n",
                            label);
                    free(tau);
                    free(original);
                    free(matrix);
                    return 1;
                }
            }
            free(tau);
            free(original);
            free(matrix);
        }
    }
    puts("complex QR CPU oracle passed (C/Z, shapes, diagonal phases, guards)");
    return 0;
}
