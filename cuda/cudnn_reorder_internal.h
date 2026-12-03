#ifndef NVK_CUDNN_REORDER_INTERNAL_H
#define NVK_CUDNN_REORDER_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* cuDNN's INT8x32 filter dimensions count the expanded INT8 channel lanes. */
static inline bool nvk_cudnn_int8x32_filter_bytes(const int dimensions[4],
                                                  size_t *bytes_out) {
  if (!dimensions || !bytes_out || dimensions[1] <= 0 ||
      dimensions[1] % 32 != 0)
    return false;

  size_t bytes = 1;
  for (int axis = 0; axis < 4; ++axis) {
    if (dimensions[axis] <= 0 ||
        (size_t)dimensions[axis] > SIZE_MAX / bytes)
      return false;
    bytes *= (size_t)dimensions[axis];
  }
  *bytes_out = bytes;
  return true;
}

/* Device-to-device copies reject partial overlap; exact in-place is a no-op. */
static inline bool nvk_cudnn_copy_ranges_are_safe(const void *source,
                                                   void *destination,
                                                   size_t bytes) {
  if (!source || !destination || bytes == 0)
    return false;
  const uintptr_t src = (uintptr_t)source;
  const uintptr_t dst = (uintptr_t)destination;
  if (src == dst)
    return true;
  if (bytes > UINTPTR_MAX - src || bytes > UINTPTR_MAX - dst)
    return false;
  return src + bytes <= dst || dst + bytes <= src;
}

#endif
