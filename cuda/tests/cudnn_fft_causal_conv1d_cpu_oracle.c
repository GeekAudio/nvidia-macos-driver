/*
 * CPU oracle for NVIDIA cuDNN 9.28.1 FFT causal-conv1d forward semantics.
 * The official API stores weights in FIR order: weight[0] multiplies x[t].
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

enum { BATCH = 2, DIM = 3, SEQ_LEN = 256, KERNEL_SIZE = 128 };
enum { X_COUNT = BATCH * DIM * SEQ_LEN, WEIGHT_COUNT = DIM * KERNEL_SIZE };
enum { FFT_LEN = 2 * KERNEL_SIZE, FFT_HALF_LEN = KERNEL_SIZE + 1 };
enum { TILE_COUNT = SEQ_LEN / KERNEL_SIZE };

typedef struct fft_complex64 {
  double real;
  double imag;
} fft_complex64;

static size_t tensor_index(int batch, int channel, int time) {
  return ((size_t)batch * DIM + (size_t)channel) * SEQ_LEN + (size_t)time;
}

static void fill_fixture(float *x, float *weight) {
  for (int index = 0; index < X_COUNT; ++index)
    x[index] = ((index * 17) % 31 - 15) * 0.019f;
  for (int index = 0; index < WEIGHT_COUNT; ++index)
    weight[index] = ((index * 13) % 23 - 11) * 0.011f;
}

static void forward_reference(const float *x, const float *weight, float *y) {
  for (int n = 0; n < BATCH; ++n)
    for (int d = 0; d < DIM; ++d)
      for (int t = 0; t < SEQ_LEN; ++t) {
        float sum = 0.0f;
        const int taps = t + 1 < KERNEL_SIZE ? t + 1 : KERNEL_SIZE;
        for (int j = 0; j < taps; ++j)
          sum += x[tensor_index(n, d, t - j)] *
                 weight[(size_t)d * KERNEL_SIZE + (size_t)j];
        y[tensor_index(n, d, t)] = sum;
      }
}

static fft_complex64 multiply_complex(fft_complex64 a, fft_complex64 b) {
  const fft_complex64 product = {a.real * b.real - a.imag * b.imag,
                                 a.real * b.imag + a.imag * b.real};
  return product;
}

static void forward_dft_real(const float *input, fft_complex64 *spectrum) {
  const double tau = 6.283185307179586476925286766559;
  for (int k = 0; k < FFT_LEN; ++k) {
    fft_complex64 sum = {0.0, 0.0};
    for (int n = 0; n < FFT_LEN; ++n) {
      const double angle = -tau * (double)k * (double)n / (double)FFT_LEN;
      sum.real += (double)input[n] * cos(angle);
      sum.imag += (double)input[n] * sin(angle);
    }
    spectrum[k] = sum;
  }
}

static void inverse_dft_real(const fft_complex64 *half_spectrum,
                             float *output) {
  fft_complex64 full_spectrum[FFT_LEN];
  for (int k = 0; k < FFT_HALF_LEN; ++k)
    full_spectrum[k] = half_spectrum[k];
  for (int k = FFT_HALF_LEN; k < FFT_LEN; ++k) {
    full_spectrum[k].real = full_spectrum[FFT_LEN - k].real;
    full_spectrum[k].imag = -full_spectrum[FFT_LEN - k].imag;
  }
  const double tau = 6.283185307179586476925286766559;
  for (int n = 0; n < FFT_LEN; ++n) {
    double sum = 0.0;
    for (int k = 0; k < FFT_LEN; ++k) {
      const double angle = tau * (double)k * (double)n / (double)FFT_LEN;
      sum += full_spectrum[k].real * cos(angle) -
             full_spectrum[k].imag * sin(angle);
    }
    output[n] = (float)(sum / (double)FFT_LEN);
  }
}

static void verify_overlap_add(const float *x, const float *weight,
                               const float *expected) {
  float filter_padded[FFT_LEN] = {0.0f};
  float input_tile[FFT_LEN];
  float inverse[FFT_LEN];
  float partial[BATCH * DIM * TILE_COUNT * FFT_LEN];
  float overlap_add[X_COUNT];
  fft_complex64 filter_spectrum[FFT_LEN];
  fft_complex64 input_spectrum[FFT_LEN];
  fft_complex64 product_spectrum[FFT_LEN];

  for (int d = 0; d < DIM; ++d) {
    for (int j = 0; j < KERNEL_SIZE; ++j)
      filter_padded[j] = weight[(size_t)d * KERNEL_SIZE + (size_t)j];
    for (int j = KERNEL_SIZE; j < FFT_LEN; ++j)
      filter_padded[j] = 0.0f;
    forward_dft_real(filter_padded, filter_spectrum);
    for (int n = 0; n < BATCH; ++n)
      for (int tile = 0; tile < TILE_COUNT; ++tile) {
        for (int j = 0; j < KERNEL_SIZE; ++j)
          input_tile[j] =
              x[tensor_index(n, d, tile * KERNEL_SIZE + j)];
        for (int j = KERNEL_SIZE; j < FFT_LEN; ++j)
          input_tile[j] = 0.0f;
        forward_dft_real(input_tile, input_spectrum);
        for (int k = 0; k < FFT_HALF_LEN; ++k)
          product_spectrum[k] =
              multiply_complex(input_spectrum[k], filter_spectrum[k]);
        inverse_dft_real(product_spectrum, inverse);
        const size_t tile_base =
            (((size_t)n * DIM + (size_t)d) * TILE_COUNT + (size_t)tile) *
            FFT_LEN;
        for (int j = 0; j < FFT_LEN; ++j)
          partial[tile_base + (size_t)j] = inverse[j];
      }
  }

  for (int n = 0; n < BATCH; ++n)
    for (int d = 0; d < DIM; ++d)
      for (int t = 0; t < SEQ_LEN; ++t) {
        const int tile = t / KERNEL_SIZE;
        const int offset = t % KERNEL_SIZE;
        const size_t tile_base =
            (((size_t)n * DIM + (size_t)d) * TILE_COUNT + (size_t)tile) *
            FFT_LEN;
        float value = partial[tile_base + (size_t)offset];
        if (tile > 0)
          value += partial[tile_base - FFT_LEN + (size_t)offset +
                           KERNEL_SIZE];
        overlap_add[tensor_index(n, d, t)] = value;
      }

  for (int index = 0; index < X_COUNT; ++index) {
    const float tolerance = 3.0e-5f * (1.0f + fabsf(expected[index]));
    if (!isfinite(overlap_add[index]) ||
        fabsf(overlap_add[index] - expected[index]) > tolerance) {
      fprintf(stderr,
              "overlap-add[%d]: got %.9g, expected %.9g, tol %.3g\n",
              index, overlap_add[index], expected[index], tolerance);
      exit(EXIT_FAILURE);
    }
  }
}

#ifndef NVK_CUDNN_FFT_CAUSAL_ORACLE_NO_MAIN
int main(void) {
  float x[X_COUNT], weight[WEIGHT_COUNT], y[X_COUNT];
  fill_fixture(x, weight);
  forward_reference(x, weight, y);
  verify_overlap_add(x, weight, y);

  /* An impulse at t=0 must reveal weight[0], weight[1], ... in output order. */
  for (int index = 0; index < X_COUNT; ++index)
    x[index] = 0.0f;
  x[tensor_index(0, 0, 0)] = 1.0f;
  for (int index = 0; index < WEIGHT_COUNT; ++index)
    weight[index] = 0.0f;
  for (int j = 0; j < KERNEL_SIZE; ++j)
    weight[j] = 0.001f * (float)(j + 1);
  forward_reference(x, weight, y);
  for (int t = 0; t < KERNEL_SIZE; ++t) {
    const float expected = 0.001f * (float)(t + 1);
    if (!isfinite(y[tensor_index(0, 0, t)]) ||
        fabsf(y[tensor_index(0, 0, t)] - expected) > 1.0e-7f) {
      fprintf(stderr, "FIR orientation mismatch at t=%d\n", t);
      return EXIT_FAILURE;
    }
  }
  puts("FFT causal convolution CPU oracle passed (FIR orientation and left padding)");
  return EXIT_SUCCESS;
}
#endif
