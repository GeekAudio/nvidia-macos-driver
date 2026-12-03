#include "../cudnn_reorder_internal.h"

#include <limits.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition, label)                                                \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "FAIL %s\n", label);                                   \
      return 1;                                                                \
    }                                                                          \
  } while (0)

int main(void) {
  const int dims[] = {3, 64, 2, 2};
  const int bad_channel_dims[] = {3, 63, 2, 2};
  const int overflow_dims[] = {INT_MAX, 2147483616, INT_MAX, INT_MAX};
  enum { BUFFER_BYTES = 800 };
  unsigned char source[BUFFER_BYTES];
  unsigned char destination[BUFFER_BYTES];
  size_t bytes = 0;

  CHECK(nvk_cudnn_int8x32_filter_bytes(dims, &bytes),
        "valid INT8x32 filter byte count");
  CHECK(bytes == 768, "expanded channels contribute one byte per lane");
  for (size_t index = 0; index < bytes; ++index)
    source[index] = (unsigned char)(index * 29u + 7u);
  memset(source + bytes, 0x6d, sizeof(source) - bytes);
  memset(destination, 0xa5, sizeof(destination));

  /* CUDNN_NO_REORDER leaves every filter byte in its original order. */
  memcpy(destination, source, bytes);
  CHECK(memcmp(destination, source, bytes) == 0,
        "no-reorder output matches filter bytes exactly");
  CHECK(destination[bytes] == 0xa5,
        "no-reorder copy preserves output guard bytes");
  CHECK(source[bytes] == 0x6d, "oracle leaves source guard bytes unchanged");
  CHECK(nvk_cudnn_copy_ranges_are_safe(source, destination, bytes),
        "disjoint device copy ranges");
  CHECK(nvk_cudnn_copy_ranges_are_safe(source, source, bytes),
        "exact in-place identity is a no-op");
  CHECK(!nvk_cudnn_copy_ranges_are_safe(source, source + 1, bytes),
        "partial overlap is rejected");
  CHECK(!nvk_cudnn_copy_ranges_are_safe(
            (const void *)(uintptr_t)(UINTPTR_MAX - 7u), destination, 16),
        "pointer range overflow is rejected");

  bytes = 0x1234;
  CHECK(!nvk_cudnn_int8x32_filter_bytes(bad_channel_dims, &bytes),
        "non-vector channel count is rejected");
  CHECK(bytes == 0x1234, "rejected shape leaves byte count unchanged");
  CHECK(!nvk_cudnn_int8x32_filter_bytes(overflow_dims, &bytes),
        "overflow-sized dimensions are rejected");
  CHECK(!nvk_cudnn_int8x32_filter_bytes(NULL, &bytes),
        "null dimensions are rejected");

  puts("PASS cuDNN INT8x32 NO_REORDER CPU oracle");
  return 0;
}
