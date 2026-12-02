#ifndef NVK_CUDA_PTX_LOADER_H
#define NVK_CUDA_PTX_LOADER_H

#include <stddef.h>
#include <stdint.h>

enum {
    NVK_PTX_SUCCESS = 0,
    NVK_PTX_INVALID_SOURCE = 1,
    NVK_PTX_COMPILER_NOT_FOUND = 2,
    NVK_PTX_ERROR = 3
};

/* Compile an in-memory PTX source with its verified caller-provided length.
 * The caller owns *image on success. */
int nvk_ptx_compile_memory(const char *source,
                           size_t source_size,
                           uint8_t **image,
                           size_t *image_size,
                           char *error,
                           size_t error_capacity);

/* Compile a PTX source file to a checked sm_86 cubin with the optional,
 * explicitly configured nvJitLink helper. The caller owns *image on success. */
int nvk_ptx_compile_file(const char *path,
                         uint8_t **image,
                         size_t *image_size,
                         char *error,
                         size_t error_capacity);

#endif
