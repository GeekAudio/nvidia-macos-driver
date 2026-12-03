/* CPU reference and FFT-index oracle for cuDNN medium FFT causal-conv1d backward. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { BATCH = 2, DIM = 3, SEQ_LEN = 256, KERNEL_SIZE = 128 };
enum { ELEMENTS = BATCH * DIM * SEQ_LEN };
enum { WEIGHTS = DIM * KERNEL_SIZE };
enum { TILE_COUNT = SEQ_LEN / KERNEL_SIZE };
enum { FFT_LEN = 2 * KERNEL_SIZE };

#ifndef NVK_CUDNN_FFT_CAUSAL_BWD_ORACLE_NO_MAIN
typedef struct fft_complex64 {
  double real;
  double imag;
} fft_complex64;
#endif

static size_t x_index(int n, int d, int t) {
  return ((size_t)n * DIM + (size_t)d) * SEQ_LEN + (size_t)t;
}

static void fill_fixture(float *x, float *weight, float *dy) {
  for (int i = 0; i < ELEMENTS; ++i) {
    x[i] = (float)((i * 17) % 31 - 15) * 0.019f;
    dy[i] = (float)((i * 11) % 29 - 14) * 0.023f;
  }
  for (int i = 0; i < WEIGHTS; ++i)
    weight[i] = (float)((i * 13) % 23 - 11) * 0.011f;
}

static void backward_reference(const float *x, const float *weight,
                               const float *dy, float *dx, float *dweight) {
  for (int n = 0; n < BATCH; ++n)
    for (int d = 0; d < DIM; ++d)
      for (int t = 0; t < SEQ_LEN; ++t) {
        double sum = 0.0;
        const int end = t + KERNEL_SIZE < SEQ_LEN ? t + KERNEL_SIZE : SEQ_LEN;
        for (int j = 0; j < end - t; ++j)
          sum += (double)dy[x_index(n, d, t + j)] *
                 weight[(size_t)d * KERNEL_SIZE + (size_t)j];
        dx[x_index(n, d, t)] = (float)sum;
      }

  for (int d = 0; d < DIM; ++d)
    for (int j = 0; j < KERNEL_SIZE; ++j) {
      double sum = 0.0;
      for (int n = 0; n < BATCH; ++n)
        for (int t = j; t < SEQ_LEN; ++t)
          sum += (double)dy[x_index(n, d, t)] *
                 x[x_index(n, d, t - j)];
      dweight[(size_t)d * KERNEL_SIZE + (size_t)j] = (float)sum;
    }
}

#ifndef NVK_CUDNN_FFT_CAUSAL_BWD_ORACLE_NO_MAIN
static void dft_real(const float *input, fft_complex64 *spectrum) {
  const double tau = 6.283185307179586476925286766559;
  for (int k = 0; k < FFT_LEN; ++k) {
    fft_complex64 sum = {0.0, 0.0};
    for (int n = 0; n < FFT_LEN; ++n) {
      const double angle = -tau * (double)k * (double)n / FFT_LEN;
      sum.real += (double)input[n] * cos(angle);
      sum.imag += (double)input[n] * sin(angle);
    }
    spectrum[k] = sum;
  }
}

static void inverse_dft_real(const fft_complex64 *spectrum, float *output) {
  const double tau = 6.283185307179586476925286766559;
  for (int n = 0; n < FFT_LEN; ++n) {
    double sum = 0.0;
    for (int k = 0; k < FFT_LEN; ++k) {
      const double angle = tau * (double)k * (double)n / FFT_LEN;
      sum += spectrum[k].real * cos(angle) -
             spectrum[k].imag * sin(angle);
    }
    output[n] = (float)(sum / FFT_LEN);
  }
}

static fft_complex64 multiply_conjugate(fft_complex64 a, fft_complex64 b) {
  const fft_complex64 result = {a.real * b.real + a.imag * b.imag,
                                a.imag * b.real - a.real * b.imag};
  return result;
}

/* Mirrors the GPU R2C -> pointwise conjugate product -> C2R tile path. */
static void backward_fft_tile_path(const float *x, const float *weight,
                                   const float *dy, float *dx,
                                   float *dweight) {
  fft_complex64 filter_spectrum[FFT_LEN];
  fft_complex64 spectrum_a[FFT_LEN];
  fft_complex64 spectrum_b[FFT_LEN];
  float real_input[FFT_LEN], real_output[FFT_LEN];
  float partials[BATCH * TILE_COUNT * DIM * KERNEL_SIZE];

  for (int d = 0; d < DIM; ++d) {
    for (int i = 0; i < FFT_LEN; ++i)
      real_input[i] = i < KERNEL_SIZE
                          ? weight[(size_t)d * KERNEL_SIZE + (size_t)i]
                          : 0.0f;
    dft_real(real_input, filter_spectrum);

    for (int n = 0; n < BATCH; ++n)
      for (int tile = 0; tile < TILE_COUNT; ++tile) {
        const int base = tile * KERNEL_SIZE;
        for (int i = 0; i < FFT_LEN; ++i)
          real_input[i] = base + i < SEQ_LEN
                              ? dy[x_index(n, d, base + i)]
                              : 0.0f;
        dft_real(real_input, spectrum_a);
        for (int k = 0; k < FFT_LEN; ++k)
          spectrum_a[k] = multiply_conjugate(spectrum_a[k],
                                             filter_spectrum[k]);
        inverse_dft_real(spectrum_a, real_output);
        for (int i = 0; i < KERNEL_SIZE; ++i)
          dx[x_index(n, d, base + i)] = real_output[i];

        for (int i = 0; i < FFT_LEN; ++i) {
          const int t = base - KERNEL_SIZE + i;
          real_input[i] = t >= 0 && t < SEQ_LEN ? x[x_index(n, d, t)] : 0.0f;
        }
        dft_real(real_input, spectrum_a);
        for (int i = 0; i < FFT_LEN; ++i)
          real_input[i] = i < KERNEL_SIZE
                              ? dy[x_index(n, d, base + i)]
                              : 0.0f;
        dft_real(real_input, spectrum_b);
        for (int k = 0; k < FFT_LEN; ++k)
          spectrum_a[k] = multiply_conjugate(spectrum_a[k], spectrum_b[k]);
        inverse_dft_real(spectrum_a, real_output);

        const size_t partial_base =
            (((size_t)n * TILE_COUNT + (size_t)tile) * DIM + (size_t)d) *
            KERNEL_SIZE;
        for (int j = 0; j < KERNEL_SIZE; ++j)
          partials[partial_base + (size_t)j] =
              real_output[KERNEL_SIZE - j];
      }
  }

  for (int d = 0; d < DIM; ++d)
    for (int j = 0; j < KERNEL_SIZE; ++j) {
      double sum = 0.0;
      for (int n = 0; n < BATCH; ++n)
        for (int tile = 0; tile < TILE_COUNT; ++tile) {
          const size_t index =
              (((size_t)n * TILE_COUNT + (size_t)tile) * DIM + (size_t)d) *
                  KERNEL_SIZE +
              (size_t)j;
          sum += partials[index];
        }
      dweight[(size_t)d * KERNEL_SIZE + (size_t)j] = (float)sum;
    }
}

#endif

#ifndef NVK_CUDNN_FFT_CAUSAL_BWD_ORACLE_NO_MAIN
static void check_close(const char *name, size_t index, float actual,
                        float expected) {
  const float tolerance = 4.0e-5f * (1.0f + fabsf(expected));
  if (!isfinite(actual) || fabsf(actual - expected) > tolerance) {
    fprintf(stderr, "%s[%zu] got %.9g, expected %.9g (tol %.3g)\n",
            name, index, actual, expected, tolerance);
    exit(EXIT_FAILURE);
  }
}

#endif

#ifndef NVK_CUDNN_FFT_CAUSAL_BWD_ORACLE_NO_MAIN
int main(void) {
  float x[ELEMENTS], weight[WEIGHTS], dy[ELEMENTS];
  float expected_dx[ELEMENTS], expected_dw[WEIGHTS];
  float fft_dx[ELEMENTS], fft_dw[WEIGHTS];
  fill_fixture(x, weight, dy);
  backward_reference(x, weight, dy, expected_dx, expected_dw);
  for (int i = 0; i < ELEMENTS; ++i)
    fft_dx[i] = -11.0f;
  for (int i = 0; i < WEIGHTS; ++i)
    fft_dw[i] = 13.0f;
  backward_fft_tile_path(x, weight, dy, fft_dx, fft_dw);
  for (int i = 0; i < ELEMENTS; ++i)
    check_close("dx", (size_t)i, fft_dx[i], expected_dx[i]);
  for (int i = 0; i < WEIGHTS; ++i)
    check_close("dweight", (size_t)i, fft_dw[i], expected_dw[i]);
  puts("FFT causal convolution backward CPU oracle passed (dx, dweight overwrite)");
  return EXIT_SUCCESS;
}
#endif
