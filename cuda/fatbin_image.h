#ifndef NVK_CUDA_FATBIN_IMAGE_H
#define NVK_CUDA_FATBIN_IMAGE_H

#include <stddef.h>
#include <stdint.h>

enum {
    NVK_FATBIN_IMAGE_SUCCESS = 0,
    NVK_FATBIN_IMAGE_INVALID = -1,
    NVK_FATBIN_IMAGE_UNSUPPORTED = -2,
};

/* Parse a CUDA fatbin whose start and available byte count are both known.
 * Returns an uncompressed ELF cubin for sm_86 only. The output pointer borrows
 * storage from `fatbin` and remains valid for as long as that buffer does. */
int nvk_fatbin_find_cubin(const uint8_t *fatbin,
                          size_t fatbin_size,
                          const uint8_t **cubin,
                          size_t *cubin_size);

#endif
