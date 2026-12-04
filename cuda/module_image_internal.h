#ifndef NVK_CUDA_MODULE_IMAGE_INTERNAL_H
#define NVK_CUDA_MODULE_IMAGE_INTERNAL_H

#include "cuda_subset.h"
#include "ptx_loader.h"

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
    nvk_ptx_compile_options compile_options;
    char diagnostic[512];
};

CUresult nvk_cuda_parse_jit_logs(unsigned count,
                                 CUjit_option *options,
                                 void **values,
                                 struct nvk_cuda_jit_logs *logs);
void nvk_cuda_write_jit_logs(struct nvk_cuda_jit_logs *logs, CUresult result);

/* Driver selection uses the mapped device once initialized. Runtime
 * registration can run earlier, in which case it uses the build's target. */
unsigned nvk_cuda_module_sm(void);

/* Materialize supported CUDA module inputs as an owned, normalized native
 * cubin. These helpers do not require a current CUDA context. */
CUresult nvk_cuda_library_cubin_from_data_with_options(
    const void *code, const nvk_ptx_compile_options *options,
    char *diagnostic, size_t diagnostic_size, uint8_t **cubin, size_t *size);
CUresult nvk_cuda_library_cubin_from_file_with_options(
    const char *path, const nvk_ptx_compile_options *options,
    char *diagnostic, size_t diagnostic_size, uint8_t **cubin, size_t *size);

#ifdef __cplusplus
}
#endif

#endif
