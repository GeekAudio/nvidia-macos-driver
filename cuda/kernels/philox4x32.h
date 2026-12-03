#ifndef NVK_CUDA_PHILOX4X32_H
#define NVK_CUDA_PHILOX4X32_H

#include <stdint.h>

struct nvk_philox_words {
  uint32_t x, y, z, w;
};

/* Random123 Philox4x32-10. Callers define their own mapping from tensor
   coordinates to the counter and subsequence. */
static __attribute__((device, always_inline)) inline nvk_philox_words
nvk_philox4x32(uint64_t counter, uint64_t subsequence, uint64_t seed) {
  nvk_philox_words result = {(uint32_t)counter, (uint32_t)(counter >> 32),
                             (uint32_t)subsequence, (uint32_t)(subsequence >> 32)};
  uint32_t key_lo = (uint32_t)seed, key_hi = (uint32_t)(seed >> 32);
  for (unsigned round = 0; round < 10; ++round) {
    const uint64_t product_x = UINT64_C(0xd2511f53) * result.x;
    const uint64_t product_z = UINT64_C(0xcd9e8d57) * result.z;
    result = {(uint32_t)(product_z >> 32) ^ result.y ^ key_lo, (uint32_t)product_z,
              (uint32_t)(product_x >> 32) ^ result.w ^ key_hi, (uint32_t)product_x};
    key_lo += UINT32_C(0x9e3779b9);
    key_hi += UINT32_C(0xbb67ae85);
  }
  return result;
}

#endif
