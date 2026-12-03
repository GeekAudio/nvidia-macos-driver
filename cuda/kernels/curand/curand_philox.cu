#include "curand_philox_abi.h"
#include "../philox4x32.h"

#include <stdint.h>

extern "C" __global__ void
nvk_curand_philox_generate(nvk_curand_philox_params params) {
  const uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= params.count)
    return;

  const uint64_t output_word = params.offset + index;
  const nvk_philox_words words =
      nvk_philox4x32(output_word >> 2, 0, params.seed);
  uint32_t value;
  switch (output_word & 3u) {
  case 0: value = words.x; break;
  case 1: value = words.y; break;
  case 2: value = words.z; break;
  default: value = words.w; break;
  }

  if (params.mode == NVK_CURAND_PHILOX_MODE_UNIFORM_F32) {
    /* The top 24 bits select one of 2^24 equally spaced values in (0, 1]. */
    const float uniform = ((float)(value >> 8) + 1.0f) * 0x1.0p-24f;
    ((float *)(uintptr_t)params.output)[index] = uniform;
  } else {
    ((uint32_t *)(uintptr_t)params.output)[index] = value;
  }
}
