#include "../cublaslt_overlap.h"

#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

static bool
brute_force_overlap(uint64_t inner, uint64_t outer, uint64_t ld,
                    uint64_t batch_stride, uint32_t batch_count)
{
  bool seen[4096];
  memset(seen, 0, sizeof(seen));
  for (uint32_t batch = 0; batch < batch_count; ++batch) {
    for (uint64_t row = 0; row < outer; ++row) {
      for (uint64_t column = 0; column < inner; ++column) {
        uint64_t address = (uint64_t)batch * batch_stride + row * ld + column;
        assert(address < sizeof(seen));
        if (seen[address])
          return true;
        seen[address] = true;
      }
    }
  }
  return false;
}

static void
test_small_geometry_against_oracle(void)
{
  for (uint64_t inner = 1; inner <= 4; ++inner) {
    for (uint64_t outer = 1; outer <= 4; ++outer) {
      for (uint64_t ld = inner; ld <= inner + 3; ++ld) {
        for (uint64_t stride = 0; stride <= 20; ++stride) {
          for (uint32_t batches = 2; batches <= 5; ++batches) {
            bool actual = nvk_cublaslt_output_batches_overlap_geometry(
                inner, outer, ld, stride, batches);
            bool expected =
                brute_force_overlap(inner, outer, ld, stride, batches);
            assert(actual == expected);
          }
        }
      }
    }
  }
}

static void
test_extreme_interleaves_are_bounded(void)
{
  /* These layouts require billions of candidate batch distances under the
   * previous scan. The first is disjoint; the second collides only at a late
   * distance. Both must be decided from the modular count, without walking
   * the batch range. */
  assert(!nvk_cublaslt_output_batches_overlap_geometry(
      1, 2, UINT64_C(1) << 32, 1, INT32_MAX));
  assert(nvk_cublaslt_output_batches_overlap_geometry(
      1, 2, (uint64_t)INT32_MAX - 2, 1, INT32_MAX));

  assert(nvk_cublaslt_output_batches_overlap_geometry(2, 3, 5, 0, 2));
  assert(nvk_cublaslt_output_batches_overlap_geometry(3, 2, 2, 1, 2));
  assert(!nvk_cublaslt_output_batches_overlap_geometry(2, 3, 5, 7, 8));
}

int
main(void)
{
  test_small_geometry_against_oracle();
  test_extreme_interleaves_are_bounded();
  puts("cuBLASLt overlap checks passed");
  return 0;
}
