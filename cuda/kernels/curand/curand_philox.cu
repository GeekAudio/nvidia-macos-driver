#include "curand_philox_abi.h"
#include "../philox4x32.h"

#include <stdint.h>

static __attribute__((device, always_inline)) inline uint32_t
nvk_curand_word(uint64_t output_word, uint64_t seed) {
  const nvk_philox_words words =
      nvk_philox4x32(output_word >> 2, 0, seed);
  switch (output_word & 3u) {
  case 0: return words.x;
  case 1: return words.y;
  case 2: return words.z;
  default: return words.w;
  }
}

static __attribute__((device, always_inline)) inline float
nvk_curand_open_uniform_f32(uint32_t value) {
  return ((float)(value >> 8) + 0.5f) * 0x1.0p-24f;
}

static __attribute__((device, always_inline)) inline double
nvk_curand_open_uniform_f64(uint32_t high, uint32_t low) {
  const uint64_t bits = ((uint64_t)(high >> 5) << 26) | (low >> 6);
  return ((double)bits + 0.5) * 0x1.0p-53;
}

static __attribute__((device, always_inline)) inline float
nvk_curand_normal_f32(uint64_t pair_index, uint64_t seed, uint32_t component) {
  float x = 0.0f;
  float y = 0.0f;
  float radius_squared = 0.0f;
  unsigned attempt = 0;
  for (; attempt < 256; ++attempt) {
    const nvk_philox_words words =
        nvk_philox4x32(attempt, pair_index, seed);
    x = 2.0f * nvk_curand_open_uniform_f32(words.x) - 1.0f;
    y = 2.0f * nvk_curand_open_uniform_f32(words.y) - 1.0f;
    radius_squared = x * x + y * y;
    if (radius_squared > 0.0f && radius_squared < 1.0f)
      break;
  }
  if (attempt == 256) {
    x = 0.5f;
    y = 0.25f;
    radius_squared = x * x + y * y;
  }
  float log2_radius = 0.0f;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(log2_radius)
      : "f"(radius_squared));
  float scale = 0.0f;
  const float scale_squared =
      (-2.0f * 0x1.62e430p-1f * log2_radius) / radius_squared;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(scale)
      : "f"(scale_squared));
  return (component == 0u ? x : y) * scale;
}

static __attribute__((device, always_inline)) inline double
nvk_curand_log_f64(double value) {
  union {
    double value;
    uint64_t bits;
  } representation = {.value = value};
  const uint64_t exponent_bits = (representation.bits >> 52) & 0x7ffu;
  const int exponent = (int)exponent_bits - 1022;
  const uint64_t mantissa_bits =
      (representation.bits & UINT64_C(0x000fffffffffffff)) |
      UINT64_C(0x3fe0000000000000);
  union {
    double value;
    uint64_t bits;
  } mantissa = {.bits = mantissa_bits};
  const double z = (mantissa.value - 1.0) / (mantissa.value + 1.0);
  const double z_squared = z * z;
  double term = z;
  double sum = term;
  for (unsigned denominator = 3; denominator <= 27; denominator += 2) {
    term *= z_squared;
    sum += term / (double)denominator;
  }
  return 2.0 * sum + (double)exponent * 0x1.62e42fefa39efp-1;
}

static __attribute__((device, always_inline)) inline double
nvk_curand_sqrt_f64(double value) {
  double result = 0.0;
  asm("sqrt.rn.f64 %0, %1;" : "=d"(result) : "d"(value));
  return result;
}

static __attribute__((device, always_inline)) inline double
nvk_curand_normal_f64(uint64_t pair_index, uint64_t seed,
                      uint32_t component) {
  double x = 0.0;
  double y = 0.0;
  double radius_squared = 0.0;
  unsigned attempt = 0;
  for (; attempt < 256; ++attempt) {
    const nvk_philox_words words =
        nvk_philox4x32(attempt, pair_index, seed);
    x = 2.0 * nvk_curand_open_uniform_f64(words.x, words.y) - 1.0;
    y = 2.0 * nvk_curand_open_uniform_f64(words.z, words.w) - 1.0;
    radius_squared = x * x + y * y;
    if (radius_squared > 0.0 && radius_squared < 1.0)
      break;
  }
  if (attempt == 256) {
    x = 0.5;
    y = 0.25;
    radius_squared = x * x + y * y;
  }
  const double scale_squared =
      (-2.0 * nvk_curand_log_f64(radius_squared)) / radius_squared;
  const double scale = nvk_curand_sqrt_f64(scale_squared);
  return (component == 0u ? x : y) * scale;
}

static __attribute__((device, always_inline)) inline float
nvk_curand_exp_f32(float value) {
  float result = 0.0f;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(result)
      : "f"(value * 0x1.715476p+0f));
  return result;
}

static __attribute__((device, always_inline)) inline double
nvk_curand_exp_f64(double value) {
  if (value > 0x1.62e42fefa39efp+9)
    return __builtin_huge_val();
  if (value <= -745.1332191019411)
    return 0.0;

  const double scaled = value * 0x1.71547652b82fep+0;
  int exponent = (int)scaled;
  if ((double)exponent > scaled)
    --exponent;
  const double remainder =
      value - (double)exponent * 0x1.62e42fefa39efp-1;
  double term = 1.0;
  double exponential = 1.0;
  for (unsigned order = 1; order <= 20; ++order) {
    term *= remainder / (double)order;
    exponential += term;
  }

  double power_of_two = 0.0;
  union {
    double value;
    uint64_t bits;
  } scale;
  if (exponent >= -1022) {
    scale.bits = (uint64_t)(exponent + 1023) << 52;
  } else if (exponent == -1075) {
    scale.bits = UINT64_C(1);
  } else if (exponent >= -1074) {
    scale.bits = UINT64_C(1) << (unsigned)(exponent + 1074);
  } else {
    return 0.0;
  }
  power_of_two = scale.value;
  return exponential * power_of_two;
}

extern "C" __global__ void
nvk_curand_philox_generate(nvk_curand_philox_params params) {
  const uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const bool normal_f32 =
      params.mode == NVK_CURAND_PHILOX_MODE_NORMAL_F32 ||
      params.mode == NVK_CURAND_PHILOX_MODE_LOGNORMAL_F32;
  const bool normal_f64 =
      params.mode == NVK_CURAND_PHILOX_MODE_NORMAL_F64 ||
      params.mode == NVK_CURAND_PHILOX_MODE_LOGNORMAL_F64;
  if ((normal_f32 || normal_f64) && index < params.count) {
    const uint64_t output_word = params.offset + index;
    const uint64_t pair_index = output_word >> 1;
    const uint32_t component = (uint32_t)(output_word & 1u);
    if (normal_f32) {
      const float sample = (float)params.mean + (float)params.stddev *
          nvk_curand_normal_f32(pair_index, params.seed, component);
      const float result = params.mode == NVK_CURAND_PHILOX_MODE_LOGNORMAL_F32
                               ? nvk_curand_exp_f32(sample)
                               : sample;
      ((float *)(uintptr_t)params.output)[index] = result;
    } else {
      const double sample = params.mean + params.stddev *
          nvk_curand_normal_f64(pair_index, params.seed, component);
      const double result = params.mode == NVK_CURAND_PHILOX_MODE_LOGNORMAL_F64
                                ? nvk_curand_exp_f64(sample)
                                : sample;
      ((double *)(uintptr_t)params.output)[index] = result;
    }
    return;
  }
  if (index >= params.count)
    return;

  const uint64_t words_per_output =
      params.mode == NVK_CURAND_PHILOX_MODE_UNIFORM_F64 ? 2u : 1u;
  const uint64_t output_word = params.offset + index * words_per_output;
  const uint32_t value = nvk_curand_word(output_word, params.seed);

  if (params.mode == NVK_CURAND_PHILOX_MODE_UNIFORM_F32) {
    /* The top 24 bits select one of 2^24 equally spaced values in (0, 1]. */
    const float uniform = ((float)(value >> 8) + 1.0f) * 0x1.0p-24f;
    ((float *)(uintptr_t)params.output)[index] = uniform;
  } else if (params.mode == NVK_CURAND_PHILOX_MODE_UNIFORM_F64) {
    const uint32_t low = nvk_curand_word(output_word + 1u, params.seed);
    const uint64_t bits = ((uint64_t)(value >> 5) << 26) | (low >> 6);
    const double uniform = ((double)bits + 1.0) * 0x1.0p-53;
    ((double *)(uintptr_t)params.output)[index] = uniform;
  } else {
    ((uint32_t *)(uintptr_t)params.output)[index] = value;
  }
}
