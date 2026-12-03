#ifndef NVK_CURAND_PHILOX_ABI_H
#define NVK_CURAND_PHILOX_ABI_H

#include <stddef.h>
#include <stdint.h>

/* One by-value argument for the native Philox generation kernel. Offset is
 * measured in 32-bit output words; callers own its mapping to Philox counters. */
typedef struct nvk_curand_philox_params {
  uint64_t output;
  uint64_t seed;
  uint64_t offset;
  uint32_t count;
  uint32_t mode;
  double mean;
  double stddev;
} nvk_curand_philox_params;

enum {
  NVK_CURAND_PHILOX_MODE_U32 = 0,
  NVK_CURAND_PHILOX_MODE_UNIFORM_F32 = 1,
  NVK_CURAND_PHILOX_MODE_UNIFORM_F64 = 2,
  NVK_CURAND_PHILOX_MODE_NORMAL_F32 = 3,
  NVK_CURAND_PHILOX_MODE_NORMAL_F64 = 4,
  NVK_CURAND_PHILOX_MODE_LOGNORMAL_F32 = 5,
  NVK_CURAND_PHILOX_MODE_LOGNORMAL_F64 = 6,
  NVK_CURAND_PHILOX_BLOCK_SIZE = 128
};

#if defined(__cplusplus)
static_assert(sizeof(nvk_curand_philox_params) == 48,
              "cuRAND Philox launch ABI size");
static_assert(alignof(nvk_curand_philox_params) == 8,
              "cuRAND Philox launch ABI alignment");
#define NVK_CURAND_PHILOX_ASSERT_OFFSET(field, value) \
  static_assert(offsetof(nvk_curand_philox_params, field) == value, \
                "cuRAND Philox launch ABI offset: " #field)
#else
_Static_assert(sizeof(nvk_curand_philox_params) == 48,
               "cuRAND Philox launch ABI size");
_Static_assert(_Alignof(nvk_curand_philox_params) == 8,
               "cuRAND Philox launch ABI alignment");
#define NVK_CURAND_PHILOX_ASSERT_OFFSET(field, value) \
  _Static_assert(offsetof(nvk_curand_philox_params, field) == value, \
                 "cuRAND Philox launch ABI offset: " #field)
#endif

NVK_CURAND_PHILOX_ASSERT_OFFSET(output, 0);
NVK_CURAND_PHILOX_ASSERT_OFFSET(seed, 8);
NVK_CURAND_PHILOX_ASSERT_OFFSET(offset, 16);
NVK_CURAND_PHILOX_ASSERT_OFFSET(count, 24);
NVK_CURAND_PHILOX_ASSERT_OFFSET(mode, 28);
NVK_CURAND_PHILOX_ASSERT_OFFSET(mean, 32);
NVK_CURAND_PHILOX_ASSERT_OFFSET(stddev, 40);

#undef NVK_CURAND_PHILOX_ASSERT_OFFSET

#endif
