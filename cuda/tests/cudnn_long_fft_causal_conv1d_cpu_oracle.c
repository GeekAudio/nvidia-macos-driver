/*
 * CPU oracle for the FP32 full-sequence cuDNN LongFFT causal-conv1d formulas.
 * The forward call saves X and W spectra; backward consumes those saved
 * spectra, matching the reserve-space dependency of the public API.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { BATCH = 2, DIM = 2, SEQ_LEN = 4096, FFT_LEN = 2 * SEQ_LEN };
enum { HALF_BINS = FFT_LEN / 2 + 1 };

typedef struct complex_f32 {
  float real;
  float imag;
} complex_f32;

typedef struct reserve_state {
  complex_f32 x_spectrum[BATCH][DIM][HALF_BINS];
  complex_f32 weight_spectrum[DIM][HALF_BINS];
} reserve_state;

static size_t tensor_index(int n, int c, int t) {
  return ((size_t)n * DIM + (size_t)c) * SEQ_LEN + (size_t)t;
}

#ifndef NVK_LONGFFT_ORACLE_DIRECT_ONLY
static void fft(complex_f32 *values, int length, int inverse) {
  for (int i = 1, j = 0; i < length; ++i) {
    int bit = length >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const complex_f32 temporary = values[i];
      values[i] = values[j];
      values[j] = temporary;
    }
  }

  const float tau = 6.28318530717958647692f;
  for (int span = 2; span <= length; span <<= 1) {
    const float angle = (inverse ? tau : -tau) / (float)span;
    const complex_f32 step = {cosf(angle), sinf(angle)};
    for (int first = 0; first < length; first += span) {
      complex_f32 twiddle = {1.0f, 0.0f};
      const int half = span >> 1;
      for (int offset = 0; offset < half; ++offset) {
        const complex_f32 even = values[first + offset];
        const complex_f32 odd_value = values[first + offset + half];
        const complex_f32 odd = {
            odd_value.real * twiddle.real - odd_value.imag * twiddle.imag,
            odd_value.real * twiddle.imag + odd_value.imag * twiddle.real};
        values[first + offset].real = even.real + odd.real;
        values[first + offset].imag = even.imag + odd.imag;
        values[first + offset + half].real = even.real - odd.real;
        values[first + offset + half].imag = even.imag - odd.imag;
        const complex_f32 next = {
            twiddle.real * step.real - twiddle.imag * step.imag,
            twiddle.real * step.imag + twiddle.imag * step.real};
        twiddle = next;
      }
    }
  }
}

static void rfft(const float *input, complex_f32 *half_spectrum) {
  complex_f32 full[FFT_LEN];
  for (int i = 0; i < FFT_LEN; ++i) {
    full[i].real = input[i];
    full[i].imag = 0.0f;
  }
  fft(full, FFT_LEN, 0);
  memcpy(half_spectrum, full, sizeof(complex_f32) * HALF_BINS);
}

static void irfft_raw(const complex_f32 *half_spectrum,
                      complex_f32 *full_spectrum) {
  memcpy(full_spectrum, half_spectrum,
         sizeof(complex_f32) * HALF_BINS);
  for (int k = HALF_BINS; k < FFT_LEN; ++k) {
    full_spectrum[k].real = full_spectrum[FFT_LEN - k].real;
    full_spectrum[k].imag = -full_spectrum[FFT_LEN - k].imag;
  }
  fft(full_spectrum, FFT_LEN, 1);
}
#endif

static void fill_inputs(float *x, float *weight, float *dy) {
  for (int i = 0; i < BATCH * DIM * SEQ_LEN; ++i) {
    const int x_code = (i * 37 + 19) % 101 - 50;
    const int dy_code = (i * 29 + 7) % 97 - 48;
    x[i] = (float)x_code * 0.001f;
    dy[i] = (float)dy_code * 0.0009f;
  }
  for (int i = 0; i < DIM * SEQ_LEN; ++i) {
    const int code = (i * 23 + 11) % 89 - 44;
    weight[i] = (float)code * 0.0008f;
  }
}

#ifndef NVK_LONGFFT_ORACLE_DIRECT_ONLY
static void long_fft_forward(const float *x, const float *weight, float *y,
                             reserve_state *reserve) {
  float padded[FFT_LEN];
  complex_f32 product[HALF_BINS];
  complex_f32 inverse[FFT_LEN];
  for (int c = 0; c < DIM; ++c) {
    for (int n = 0; n < BATCH; ++n) {
      for (int t = 0; t < SEQ_LEN; ++t)
        padded[t] = x[tensor_index(n, c, t)];
      memset(padded + SEQ_LEN, 0, sizeof(float) * SEQ_LEN);
      rfft(padded, reserve->x_spectrum[n][c]);
    }
    for (int t = 0; t < SEQ_LEN; ++t)
      padded[t] = weight[(size_t)c * SEQ_LEN + (size_t)t];
    memset(padded + SEQ_LEN, 0, sizeof(float) * SEQ_LEN);
    rfft(padded, reserve->weight_spectrum[c]);

    for (int n = 0; n < BATCH; ++n) {
      for (int k = 0; k < HALF_BINS; ++k) {
        const complex_f32 a = reserve->x_spectrum[n][c][k];
        const complex_f32 b = reserve->weight_spectrum[c][k];
        product[k].real = a.real * b.real - a.imag * b.imag;
        product[k].imag = a.real * b.imag + a.imag * b.real;
      }
      irfft_raw(product, inverse);
      for (int t = 0; t < SEQ_LEN; ++t)
        y[tensor_index(n, c, t)] = inverse[t].real / (float)FFT_LEN;
    }
  }
}

static void long_fft_backward(const float *dy, const reserve_state *reserve,
                             float *dx, float *dweight) {
  float padded[FFT_LEN];
  complex_f32 dy_spectrum[BATCH][HALF_BINS];
  complex_f32 product[HALF_BINS];
  complex_f32 inverse[FFT_LEN];

  for (int c = 0; c < DIM; ++c) {
    for (int n = 0; n < BATCH; ++n) {
      for (int t = 0; t < SEQ_LEN; ++t)
        padded[t] = dy[tensor_index(n, c, t)];
      memset(padded + SEQ_LEN, 0, sizeof(float) * SEQ_LEN);
      rfft(padded, dy_spectrum[n]);
    }

    for (int n = 0; n < BATCH; ++n) {
      for (int k = 0; k < HALF_BINS; ++k) {
        const complex_f32 a = dy_spectrum[n][k];
        const complex_f32 b = reserve->weight_spectrum[c][k];
        product[k].real = a.real * b.real + a.imag * b.imag;
        product[k].imag = a.imag * b.real - a.real * b.imag;
      }
      irfft_raw(product, inverse);
      for (int t = 0; t < SEQ_LEN; ++t)
        dx[tensor_index(n, c, t)] = inverse[t].real / (float)FFT_LEN;
    }

    float weight_gradient[SEQ_LEN] = {0.0f};
    for (int n = 0; n < BATCH; ++n) {
        for (int k = 0; k < HALF_BINS; ++k) {
          const complex_f32 a = reserve->x_spectrum[n][c][k];
          const complex_f32 b = dy_spectrum[n][k];
          product[k].real = a.real * b.real + a.imag * b.imag;
          product[k].imag = a.real * b.imag - a.imag * b.real;
        }
        irfft_raw(product, inverse);
        for (int tap = 0; tap < SEQ_LEN; ++tap)
          weight_gradient[tap] += inverse[tap].real / (float)FFT_LEN;
    }
    for (int tap = 0; tap < SEQ_LEN; ++tap)
      dweight[(size_t)c * SEQ_LEN + (size_t)tap] = weight_gradient[tap];
  }
}
#endif

static void direct_reference(const float *x, const float *weight,
                             const float *dy, float *y, float *dx,
                             float *dweight) {
  for (int c = 0; c < DIM; ++c) {
    for (int n = 0; n < BATCH; ++n) {
      for (int t = 0; t < SEQ_LEN; ++t) {
        double sum = 0.0;
        for (int tap = 0; tap <= t; ++tap)
          sum += (double)x[tensor_index(n, c, t - tap)] *
                 weight[(size_t)c * SEQ_LEN + (size_t)tap];
        y[tensor_index(n, c, t)] = (float)sum;
      }
      for (int t = 0; t < SEQ_LEN; ++t) {
        double sum = 0.0;
        for (int tap = 0; tap < SEQ_LEN - t; ++tap)
          sum += (double)dy[tensor_index(n, c, t + tap)] *
                 weight[(size_t)c * SEQ_LEN + (size_t)tap];
        dx[tensor_index(n, c, t)] = (float)sum;
      }
    }
    for (int tap = 0; tap < SEQ_LEN; ++tap) {
      double sum = 0.0;
      for (int n = 0; n < BATCH; ++n)
        for (int t = 0; t < SEQ_LEN - tap; ++t)
          sum += (double)x[tensor_index(n, c, t)] *
                 dy[tensor_index(n, c, t + tap)];
      dweight[(size_t)c * SEQ_LEN + (size_t)tap] = (float)sum;
    }
  }
}

#ifndef NVK_LONGFFT_ORACLE_DIRECT_ONLY
static float maximum_absolute_error(const float *actual, const float *expected,
                                    size_t count) {
  float maximum = 0.0f;
  for (size_t i = 0; i < count; ++i) {
    const float error = fabsf(actual[i] - expected[i]);
    if (error > maximum)
      maximum = error;
  }
  return maximum;
}
#endif

#ifndef NVK_CUDNN_LONGFFT_ORACLE_NO_MAIN
int main(void) {
  const size_t tensor_count = (size_t)BATCH * DIM * SEQ_LEN;
  const size_t filter_count = (size_t)DIM * SEQ_LEN;
  float *x = calloc(tensor_count, sizeof(float));
  float *weight = calloc(filter_count, sizeof(float));
  float *dy = calloc(tensor_count, sizeof(float));
  float *actual_y = calloc(tensor_count, sizeof(float));
  float *actual_dx = calloc(tensor_count, sizeof(float));
  float *actual_dweight = calloc(filter_count, sizeof(float));
  float *expected_y = calloc(tensor_count, sizeof(float));
  float *expected_dx = calloc(tensor_count, sizeof(float));
  float *expected_dweight = calloc(filter_count, sizeof(float));
  reserve_state *reserve = calloc(1, sizeof(*reserve));
  if (!x || !weight || !dy || !actual_y || !actual_dx || !actual_dweight ||
      !expected_y || !expected_dx || !expected_dweight || !reserve) {
    fputs("LongFFT CPU oracle allocation failed\n", stderr);
    return 2;
  }

  fill_inputs(x, weight, dy);
  long_fft_forward(x, weight, actual_y, reserve);
  long_fft_backward(dy, reserve, actual_dx, actual_dweight);
  direct_reference(x, weight, dy, expected_y, expected_dx, expected_dweight);

  const float y_error = maximum_absolute_error(actual_y, expected_y,
                                               tensor_count);
  const float dx_error = maximum_absolute_error(actual_dx, expected_dx,
                                                tensor_count);
  const float dw_error = maximum_absolute_error(actual_dweight,
                                                expected_dweight,
                                                filter_count);
  printf("LongFFT FP32 CPU oracle: L=%d batch=%d dim=%d; max abs errors "
         "y=%g dx=%g dweight=%g\n",
         SEQ_LEN, BATCH, DIM, y_error, dx_error, dw_error);
  if (y_error > 2.0e-4f || dx_error > 2.0e-4f || dw_error > 2.0e-4f) {
    fputs("LongFFT CPU oracle mismatch\n", stderr);
    return 1;
  }
  puts("PASS LongFFT forward and reserve-backed gradients match direct causal convolution");
  return 0;
}
#endif
