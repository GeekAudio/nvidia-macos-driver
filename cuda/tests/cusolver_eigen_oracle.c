#include "cusolver_eigen_oracle.h"

#include "../include/cuComplex.h"

#include <float.h>
#include <math.h>
#include <stdint.h>

double complex nvk_cusolver_eigen_load(const void *data, int complex_values,
                                       int fp64, size_t index)
{
    if (complex_values && fp64) {
        const cuDoubleComplex value = ((const cuDoubleComplex *)data)[index];
        return value.x + I * value.y;
    }
    if (complex_values) {
        const cuComplex value = ((const cuComplex *)data)[index];
        return (double)value.x + I * (double)value.y;
    }
    if (fp64)
        return ((const double *)data)[index];
    return ((const float *)data)[index];
}

void nvk_cusolver_eigen_store(void *data, int complex_values, int fp64,
                              size_t index, double complex value)
{
    if (complex_values && fp64) {
        ((cuDoubleComplex *)data)[index] = (cuDoubleComplex){
            creal(value), cimag(value)};
    } else if (complex_values) {
        ((cuComplex *)data)[index] = (cuComplex){
            (float)creal(value), (float)cimag(value)};
    } else if (fp64) {
        ((double *)data)[index] = creal(value);
    } else {
        ((float *)data)[index] = (float)creal(value);
    }
}

int nvk_cusolver_eigen_oracle(const void *a, int complex_values, int fp64,
                              int n, int lda, int upper, double *values,
                              double complex *vectors, double complex *matrix)
{
    if (!a || !values || !vectors || !matrix || n < 0 || lda < (n ? n : 1))
        return 0;
    for (int row = 0; row < n; ++row) {
        for (int column = 0; column < n; ++column) {
            const int stored = upper ? row <= column : row >= column;
            if (stored) {
                matrix[(size_t)row * n + column] = nvk_cusolver_eigen_load(
                    a, complex_values, fp64,
                    (size_t)row + (size_t)column * (size_t)lda);
            } else {
                matrix[(size_t)row * n + column] = conj(nvk_cusolver_eigen_load(
                    a, complex_values, fp64,
                    (size_t)column + (size_t)row * (size_t)lda));
            }
            vectors[(size_t)row * n + column] = row == column ? 1.0 : 0.0;
        }
    }

    int converged = 1;
    for (int sweep = 0; sweep < 64; ++sweep) {
        int changed = 0;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const size_t pp = (size_t)p * n + p;
                const size_t qq = (size_t)q * n + q;
                const size_t pq = (size_t)p * n + q;
                const double app = creal(matrix[pp]);
                const double aqq = creal(matrix[qq]);
                const double complex apq = matrix[pq];
                const double magnitude = cabs(apq);
                const double scale = fmax(fmax(fabs(app), fabs(aqq)), magnitude);
                const double scaled_magnitude = scale == 0.0
                    ? 0.0 : magnitude / scale;
                if (scale == 0.0 || scaled_magnitude <= DBL_EPSILON)
                    continue;

                const double tau = ((aqq / scale) - (app / scale)) /
                                   (2.0 * scaled_magnitude);
                const double abs_tau = fabs(tau);
                const double sign = signbit(tau) ? -1.0 : 1.0;
                const double tangent = abs_tau > 1.0
                    ? sign * (1.0 / abs_tau) /
                        (1.0 + sqrt(1.0 + (1.0 / abs_tau) * (1.0 / abs_tau)))
                    : sign / (abs_tau + sqrt(1.0 + abs_tau * abs_tau));
                const double cosine = 1.0 / sqrt(1.0 + tangent * tangent);
                const double sine = tangent * cosine;
                const double complex phase = apq / magnitude;
                const double complex conjugate_phase = conj(phase);

                for (int row = 0; row < n; ++row) {
                    if (row == p || row == q)
                        continue;
                    const double complex akp = matrix[(size_t)row * n + p];
                    const double complex akq = matrix[(size_t)row * n + q];
                    const double complex new_kp =
                        cosine * akp - sine * conjugate_phase * akq;
                    const double complex new_kq =
                        sine * phase * akp + cosine * akq;
                    matrix[(size_t)row * n + p] = new_kp;
                    matrix[(size_t)p * n + row] = conj(new_kp);
                    matrix[(size_t)row * n + q] = new_kq;
                    matrix[(size_t)q * n + row] = conj(new_kq);
                }
                matrix[pp] = app - tangent * magnitude;
                matrix[qq] = aqq + tangent * magnitude;
                matrix[pq] = matrix[(size_t)q * n + p] = 0.0;

                for (int row = 0; row < n; ++row) {
                    const size_t ip = (size_t)row * n + p;
                    const size_t iq = (size_t)row * n + q;
                    const double complex vp = vectors[ip];
                    const double complex vq = vectors[iq];
                    vectors[ip] = cosine * vp - sine * conjugate_phase * vq;
                    vectors[iq] = sine * phase * vp + cosine * vq;
                }
                changed = 1;
            }
        }
        if (!changed) {
            converged = 1;
            break;
        }
        converged = 0;
    }

    for (int column = 0; column < n; ++column) {
        int best = column;
        for (int candidate = column + 1; candidate < n; ++candidate) {
            if (creal(matrix[(size_t)candidate * n + candidate]) <
                creal(matrix[(size_t)best * n + best]))
                best = candidate;
        }
        if (best != column) {
            const double diagonal = creal(matrix[(size_t)column * n + column]);
            matrix[(size_t)column * n + column] =
                creal(matrix[(size_t)best * n + best]);
            matrix[(size_t)best * n + best] = diagonal;
            for (int row = 0; row < n; ++row) {
                const size_t left = (size_t)row * n + column;
                const size_t right = (size_t)row * n + best;
                const double complex temporary = vectors[left];
                vectors[left] = vectors[right];
                vectors[right] = temporary;
            }
        }
    }
    for (int index = 0; index < n; ++index)
        values[index] = creal(matrix[(size_t)index * n + index]);
    return converged;
}
