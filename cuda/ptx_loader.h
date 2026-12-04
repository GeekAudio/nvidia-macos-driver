#ifndef NVK_CUDA_PTX_LOADER_H
#define NVK_CUDA_PTX_LOADER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    NVK_PTX_SUCCESS = 0,
    NVK_PTX_INVALID_SOURCE = 1,
    NVK_PTX_COMPILER_NOT_FOUND = 2,
    NVK_PTX_ERROR = 3
};

enum {
    /* Match nvJitLink's stable input values used by CUDA 12.x. */
    NVK_PTX_LINK_INPUT_CUBIN = 1,
    NVK_PTX_LINK_INPUT_PTX = 2,
    NVK_PTX_LINK_MAX_INPUTS = 64
};

typedef struct nvk_ptx_link_input {
    int type;
    const void *data;
    size_t size;
    const char *name;
} nvk_ptx_link_input;

typedef struct nvk_ptx_compile_options {
    bool generate_debug_info;
    bool generate_line_info;
    bool has_max_registers;
    uint32_t max_registers;
    bool verbose;
    /* Caller-owned bounded info output, used only for verbose PTX JIT. */
    char *info_log;
    size_t info_log_capacity;
} nvk_ptx_compile_options;

/* Link ordered PTX and/or sm_86 cubin inputs using the optional nvJitLink
 * sidecar. PTX sizes include exactly one final NUL; cubin sizes are exact.
 * The input aggregate is bounded to 256 MiB (PTX payload to 16 MiB), output
 * to 256 MiB, and the helper to 60 seconds. Target is fixed at sm_86. Debug
 * and line-information generation, a maximum register count and verbose
 * logging are configurable; other linker options are not accepted.
 * On success, caller owns *image_out and must free it. Logs are independently
 * bounded/NUL-terminated when their buffers and capacities are provided. */
int nvk_ptx_link_memory_with_options(const nvk_ptx_link_input *inputs,
                                    size_t input_count,
                                    bool verbose,
                                    const nvk_ptx_compile_options *options,
                                    uint8_t **image_out,
                                    size_t *image_size_out,
                                    float *wall_time_ms_out,
                                    char *info_log,
                                    size_t info_log_capacity,
                                    char *error_log,
                                    size_t error_log_capacity);

/* Compile a length-delimited PTX source without its final NUL. A fatbin entry
 * can supply the version as major:minor in the high and low 16-bit halves when
 * the source omits its .version directive. Pass zero for plain PTX sources.
 * The caller owns *image on success. */
int nvk_ptx_compile_memory(const char *source,
                           size_t source_size,
                           uint32_t embedded_version,
                           uint8_t **image,
                           size_t *image_size,
                           char *error,
                           size_t error_capacity);

int nvk_ptx_compile_memory_with_options(
    const char *source, size_t source_size, uint32_t embedded_version,
    const nvk_ptx_compile_options *options,
    uint8_t **image, size_t *image_size, char *error, size_t error_capacity);

/* Compile a PTX source file to a checked sm_86 cubin with the optional,
 * explicitly configured nvJitLink helper. The caller owns *image on success. */
int nvk_ptx_compile_file(const char *path,
                         uint8_t **image,
                         size_t *image_size,
                         char *error,
                         size_t error_capacity);

#endif
