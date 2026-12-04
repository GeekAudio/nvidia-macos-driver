#ifndef NVK_CUDA_MODULE_IMAGE_INTERNAL_H
#define NVK_CUDA_MODULE_IMAGE_INTERNAL_H

#include "cuda_subset.h"

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct nvk_cuda_jit_log {
    char *buffer;
    size_t capacity;
    void **size_slot;
};

struct nvk_cuda_jit_logs {
    struct nvk_cuda_jit_log info;
    struct nvk_cuda_jit_log error;
    bool verbose;
    char diagnostic[512];
};

CUresult nvk_cuda_parse_jit_logs(unsigned count,
                                 CUjit_option *options,
                                 void **values,
                                 struct nvk_cuda_jit_logs *logs);
void nvk_cuda_write_jit_logs(struct nvk_cuda_jit_logs *logs, CUresult result);

/* Materialize supported CUDA module inputs as an owned, normalized sm_86
 * cubin. These helpers do not require a current CUDA context. */
CUresult nvk_cuda_library_cubin_from_data(const void *code,
                                          char *diagnostic,
                                          size_t diagnostic_size,
                                          uint8_t **cubin,
                                          size_t *size);
CUresult nvk_cuda_library_cubin_from_file(const char *path,
                                          char *diagnostic,
                                          size_t diagnostic_size,
                                          uint8_t **cubin,
                                          size_t *size);

#ifdef __cplusplus
}
#endif

#endif
