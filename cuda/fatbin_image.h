#ifndef NVK_CUDA_FATBIN_IMAGE_H
#define NVK_CUDA_FATBIN_IMAGE_H

#include <stddef.h>
#include <stdint.h>

enum {
    NVK_FATBIN_IMAGE_SUCCESS = 0,
    NVK_FATBIN_IMAGE_INVALID = -1,
    NVK_FATBIN_IMAGE_UNSUPPORTED = -2,
    NVK_FATBIN_IMAGE_NO_MEMORY = -3,
};

/* Parse a CUDA fatbin whose start and available byte count are both known.
 * Returns an uncompressed ELF cubin for sm_86 only. The output pointer borrows
 * storage from `fatbin` and remains valid for as long as that buffer does. */
int nvk_fatbin_find_cubin(const uint8_t *fatbin,
                          size_t fatbin_size,
                          const uint8_t **cubin,
                          size_t *cubin_size);

enum nvk_fatbin_module_kind {
    NVK_FATBIN_MODULE_CUBIN,
    NVK_FATBIN_MODULE_PTX,
};

struct nvk_fatbin_module_image {
    enum nvk_fatbin_module_kind kind;
    const uint8_t *data;
    size_t size;
    uint8_t *storage;
    uint32_t ptx_version;
};

/* Prefer a native sm_86 cubin, then the highest compatible PTX target.
 * PTX size excludes the terminator and any alignment padding. The view borrows
 * the input unless storage is non-null, in which case the caller frees storage. */
int nvk_fatbin_select_module(const uint8_t *fatbin,
                             size_t fatbin_size,
                             struct nvk_fatbin_module_image *image);

#endif
