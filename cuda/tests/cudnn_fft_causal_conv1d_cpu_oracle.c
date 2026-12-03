/*
 * CPU oracle for NVIDIA cuDNN 9.28.1 FFT causal-conv1d forward semantics.
 * The official API stores weights in FIR order: weight[0] multiplies x[t].
 */
#include <math.h>
#include <stdint.h>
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

static float fft_oracle_half_to_float(uint16_t half) {
  const uint32_t sign = (uint32_t)(half & 0x8000u) << 16;
  uint32_t exponent = (half >> 10) & 0x1fu;
  uint32_t fraction = half & 0x03ffu;
  uint32_t bits;
  if (exponent == 0) {
    if (fraction == 0) {
      bits = sign;
    } else {
      int shift = 0;
      while ((fraction & 0x0400u) == 0) {
        fraction <<= 1;
        ++shift;
      }
      fraction &= 0x03ffu;
      bits = sign | ((uint32_t)(127 - 14 - shift) << 23) | (fraction << 13);
    }
  } else if (exponent == 0x1fu) {
    bits = sign | 0x7f800000u | (fraction << 13);
  } else {
    bits = sign | ((exponent + 112u) << 23) | (fraction << 13);
  }
  union { uint32_t bits; float value; } converted = {bits};
  return converted.value;
}

static uint16_t fft_oracle_float_to_half(float value) {
  union { uint32_t bits; float value; } source = {0};
  source.value = value;
  const uint32_t sign = (source.bits >> 16) & 0x8000u;
  const uint32_t exponent = (source.bits >> 23) & 0xffu;
  uint32_t fraction = source.bits & 0x007fffffu;
  if (exponent == 0xffu) {
    if (fraction == 0)
      return (uint16_t)(sign | 0x7c00u);
    uint32_t payload = fraction >> 13;
    if (payload == 0)
      payload = 1;
    return (uint16_t)(sign | 0x7c00u | payload);
  }
  int half_exponent = (int)exponent - 127 + 15;
  if (half_exponent >= 31)
    return (uint16_t)(sign | 0x7c00u);
  if (half_exponent <= 0) {
    if (half_exponent < -10)
      return (uint16_t)sign;
    fraction |= 0x00800000u;
    const int shift = 14 - half_exponent;
    uint32_t result = fraction >> shift;
    const uint32_t remainder = fraction & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1);
    if (remainder > halfway || (remainder == halfway && (result & 1u)))
      ++result;
    return (uint16_t)(sign | result);
  }
  uint32_t half_fraction = fraction >> 13;
  const uint32_t remainder = fraction & 0x1fffu;
  if (remainder > 0x1000u ||
      (remainder == 0x1000u && (half_fraction & 1u))) {
    ++half_fraction;
    if (half_fraction == 0x0400u) {
      half_fraction = 0;
      ++half_exponent;
      if (half_exponent >= 31)
        return (uint16_t)(sign | 0x7c00u);
    }
  }
  return (uint16_t)(sign | ((uint32_t)half_exponent << 10) | half_fraction);
}

static float fft_oracle_bfloat16_to_float(uint16_t bfloat16) {
  union { uint32_t bits; float value; } converted = {
      (uint32_t)bfloat16 << 16};
  return converted.value;
}

static uint16_t fft_oracle_float_to_bfloat16(float value) {
  union { uint32_t bits; float value; } source = {0};
  source.value = value;
  const uint32_t exponent = source.bits & 0x7f800000u;
  const uint32_t fraction = source.bits & 0x007fffffu;
  if (exponent == 0x7f800000u && fraction != 0) {
    uint16_t result = (uint16_t)(source.bits >> 16);
    if ((result & 0x007fu) == 0)
      result |= 1u;
    return result;
  }
  source.bits += 0x7fffu + ((source.bits >> 16) & 1u);
  return (uint16_t)(source.bits >> 16);
}

static void fill_fixture_f64(double *x, double *weight) {
  for (int index = 0; index < X_COUNT; ++index)
    x[index] = (double)((index * 17) % 31 - 15) * 0.019;
  for (int index = 0; index < WEIGHT_COUNT; ++index)
    weight[index] = (double)((index * 13) % 23 - 11) * 0.011;
}

static void forward_reference_f64(const double *x, const double *weight,
                                  double *y) {
  for (int n = 0; n < BATCH; ++n)
    for (int d = 0; d < DIM; ++d)
      for (int t = 0; t < SEQ_LEN; ++t) {
        double sum = 0.0;
        const int taps = t + 1 < KERNEL_SIZE ? t + 1 : KERNEL_SIZE;
        for (int j = 0; j < taps; ++j)
          sum += x[tensor_index(n, d, t - j)] *
                 weight[(size_t)d * KERNEL_SIZE + (size_t)j];
        y[tensor_index(n, d, t)] = sum;
      }
}

static float fft_oracle_decode_low_precision(uint16_t value, int data_type) {
  return data_type == 2 ? fft_oracle_half_to_float(value)
                        : fft_oracle_bfloat16_to_float(value);
}

static uint16_t fft_oracle_encode_low_precision(float value, int data_type) {
  return data_type == 2 ? fft_oracle_float_to_half(value)
                        : fft_oracle_float_to_bfloat16(value);
}

static void fill_fixture_low_precision(uint16_t *x, uint16_t *weight,
                                       int data_type) {
  for (int index = 0; index < X_COUNT; ++index) {
    const float value = (float)((index * 17) % 31 - 15) * 0.019f;
    x[index] = fft_oracle_encode_low_precision(value, data_type);
  }
  for (int index = 0; index < WEIGHT_COUNT; ++index) {
    const float value = (float)((index * 13) % 23 - 11) * 0.011f;
    weight[index] = fft_oracle_encode_low_precision(value, data_type);
  }
}

static void forward_reference_low_precision(const uint16_t *x,
                                            const uint16_t *weight,
                                            float *y, int data_type) {
  for (int n = 0; n < BATCH; ++n)
    for (int d = 0; d < DIM; ++d)
      for (int t = 0; t < SEQ_LEN; ++t) {
        float sum = 0.0f;
        const int taps = t + 1 < KERNEL_SIZE ? t + 1 : KERNEL_SIZE;
        for (int j = 0; j < taps; ++j)
          sum += fft_oracle_decode_low_precision(
                     x[tensor_index(n, d, t - j)], data_type) *
                 fft_oracle_decode_low_precision(
                     weight[(size_t)d * KERNEL_SIZE + (size_t)j], data_type);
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

  double x64[X_COUNT], weight64[WEIGHT_COUNT], y64[X_COUNT];
  fill_fixture_f64(x64, weight64);
  forward_reference_f64(x64, weight64, y64);
  if (!isfinite(y64[tensor_index(BATCH - 1, DIM - 1, SEQ_LEN - 1)]))
    return EXIT_FAILURE;
  for (int index = 0; index < X_COUNT; ++index)
    x64[index] = 0.0;
  for (int index = 0; index < WEIGHT_COUNT; ++index)
    weight64[index] = 0.0;
  x64[tensor_index(0, 0, 0)] = 2.0;
  weight64[0] = 0.5;
  weight64[1] = -0.25;
  forward_reference_f64(x64, weight64, y64);
  if (y64[tensor_index(0, 0, 0)] != 1.0 ||
      y64[tensor_index(0, 0, 1)] != -0.5 ||
      y64[tensor_index(0, 0, 2)] != 0.0) {
    fputs("FP64 direct oracle impulse check failed\n", stderr);
    return EXIT_FAILURE;
  }
  for (int data_type = 2; data_type <= 9; data_type += 7) {
    uint16_t x16[X_COUNT], weight16[WEIGHT_COUNT];
    float y16[X_COUNT];
    fill_fixture_low_precision(x16, weight16, data_type);
    forward_reference_low_precision(x16, weight16, y16, data_type);
    for (int index = 0; index < X_COUNT; ++index)
      if (!isfinite(y16[index]))
        return EXIT_FAILURE;
    for (int index = 0; index < X_COUNT; ++index)
      x16[index] = fft_oracle_encode_low_precision(0.0f, data_type);
    for (int index = 0; index < WEIGHT_COUNT; ++index)
      weight16[index] = fft_oracle_encode_low_precision(0.0f, data_type);
    x16[tensor_index(0, 0, 0)] =
        fft_oracle_encode_low_precision(2.0f, data_type);
    weight16[0] = fft_oracle_encode_low_precision(0.5f, data_type);
    weight16[1] = fft_oracle_encode_low_precision(-0.25f, data_type);
    forward_reference_low_precision(x16, weight16, y16, data_type);
    if (y16[tensor_index(0, 0, 0)] != 1.0f ||
        y16[tensor_index(0, 0, 1)] != -0.5f ||
        y16[tensor_index(0, 0, 2)] != 0.0f) {
      fprintf(stderr, "%s direct oracle impulse check failed\n",
              data_type == 2 ? "FP16" : "BF16");
      return EXIT_FAILURE;
    }
    if (data_type == 2) {
      for (unsigned bits = 0; bits <= UINT16_MAX; ++bits) {
        const uint16_t value = (uint16_t)bits;
        const float decoded = fft_oracle_half_to_float(value);
        const uint16_t encoded = fft_oracle_float_to_half(decoded);
        const unsigned exponent = (bits >> 10) & 0x1fu;
        const unsigned fraction = bits & 0x03ffu;
        if (exponent != 0x1fu || fraction == 0) {
          if (encoded != value) {
            fprintf(stderr, "FP16 conversion roundtrip failed: 0x%04x\n",
                    value);
            return EXIT_FAILURE;
          }
        }
      }
    } else {
      for (unsigned bits = 0; bits <= UINT16_MAX; ++bits) {
        const uint16_t value = (uint16_t)bits;
        const uint16_t encoded =
            fft_oracle_float_to_bfloat16(fft_oracle_bfloat16_to_float(value));
        const unsigned exponent = (bits >> 7) & 0xffu;
        const unsigned fraction = bits & 0x007fu;
        if (exponent != 0xffu || fraction == 0) {
          if (encoded != value) {
            fprintf(stderr, "BF16 conversion roundtrip failed: 0x%04x\n",
                    value);
            return EXIT_FAILURE;
          }
        }
      }
    }
  }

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
  puts("FFT causal convolution CPU oracle passed (FIR orientation, FP64, "
       "FP16/BF16, and left padding)");
  return EXIT_SUCCESS;
}
#endif
