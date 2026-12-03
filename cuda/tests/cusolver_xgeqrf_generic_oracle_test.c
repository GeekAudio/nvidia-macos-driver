#include "cusolver_xgeqrf_generic_oracle.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void)
{
    static const int shapes[][2] = {{7, 5}, {5, 7}, {0, 5}, {5, 0}, {0, 0}};
    for (int fp64 = 0; fp64 <= 1; ++fp64) {
        const size_t width = nvk_xgeqrf_oracle_scalar_size(fp64);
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
                fprintf(stderr, "FAIL QR oracle allocation\n");
                free(tau);
                free(original);
                free(matrix);
                return 1;
            }
            nvk_xgeqrf_oracle_fill(matrix, fp64, m, n, lda);
            memcpy(original, matrix, count * width);
            nvk_xgeqrf_oracle_factor(matrix, tau, fp64, m, n, lda);
            char label[64];
            (void)snprintf(label, sizeof(label), "%s %dx%d",
                           fp64 ? "FP64" : "FP32", m, n);
            if (!nvk_xgeqrf_oracle_verify(label, matrix, tau, original,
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
    }
    puts("Xgeqrf CPU QR oracle passed (FP32/FP64, tall/wide/empty, guards)");
    return 0;
}
