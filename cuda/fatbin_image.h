#ifndef NVK_CUDA_FATBIN_IMAGE_H
#define NVK_CUDA_FATBIN_IMAGE_H

#include <stddef.h>
#include <stdint.h>

#define CUDA_FATBIN_MAGIC UINT32_C(0xba55ed50)
#define CUDA_FATBIN_VERSION 1
#define CUDA_FATBIN_HEADER_SIZE 16u
#define CUDA_FATBIN_MAX_HEADER_SIZE 4096u
/* Maximum declared payload bytes after the outer header. */
#define CUDA_FATBIN_MAX_SIZE (256u * 1024u * 1024u)

enum {
    NVK_FATBIN_IMAGE_SUCCESS = 0,
    NVK_FATBIN_IMAGE_INVALID = -1,
    NVK_FATBIN_IMAGE_UNSUPPORTED = -2,
    NVK_FATBIN_IMAGE_NO_MEMORY = -3,
};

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

/* Prefer an exact native cubin, then the highest compatible PTX target.
 * PTX size excludes the terminator and any alignment padding. The view borrows
 * the input unless storage is non-null, in which case the caller frees storage. */
int nvk_fatbin_select_module(const uint8_t *fatbin,
                             size_t fatbin_size, unsigned target_sm,
                             struct nvk_fatbin_module_image *image);

#endif
