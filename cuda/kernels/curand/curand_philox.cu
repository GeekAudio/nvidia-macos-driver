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
nvk_curand_open_uniform(uint32_t value) {
  return ((float)(value >> 8) + 0.5f) * 0x1.0p-24f;
}

extern "C" __global__ void
nvk_curand_philox_generate(nvk_curand_philox_params params) {
  const uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const bool normal = params.mode == NVK_CURAND_PHILOX_MODE_NORMAL_F32;
  if (normal) {
    if (index >= params.count)
      return;

    /* Treat every normal result as one output-word slot. Adjacent slots share
       a Box-Muller pair, so odd skipahead offsets preserve the same sequence. */
    const uint64_t output_word = params.offset + index;
    const uint64_t pair_index = output_word >> 1;
    const uint32_t component = (uint32_t)(output_word & 1u);

    float x = 0.0f;
    float y = 0.0f;
    float radius_squared = 0.0f;
    unsigned attempt = 0;
    for (; attempt < 256; ++attempt) {
      const nvk_philox_words words =
          nvk_philox4x32(attempt, pair_index, params.seed);
      x = 2.0f * nvk_curand_open_uniform(words.x) - 1.0f;
      y = 2.0f * nvk_curand_open_uniform(words.y) - 1.0f;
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
    float *output = (float *)(uintptr_t)params.output;
    output[index] = params.mean +
                    params.stddev * ((component == 0u ? x : y) * scale);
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
