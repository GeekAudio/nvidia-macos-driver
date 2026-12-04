#ifndef NVK_CUDA_LAUNCH_PARAMS_INTERNAL_H
#define NVK_CUDA_LAUNCH_PARAMS_INTERNAL_H

#include "cuda_subset.h"

#include <stdbool.h>
#include <string.h>

#define CUDA_KERNEL_MAX_PARAMETERS 256u

struct CudaKernelParameter {
    uint32_t offset;
    uint32_t size;
};

/* Decode the CUDA Driver packed-parameter `extra` convention into a borrowed
 * pointer per argument. The caller must consume or copy these pointers before
 * the packed buffer is released. CUDA Graph callers copy them into node-owned
 * storage; direct launches consume them while recording the launch command. */
static inline CUresult nvk_cuda_kernel_arguments_from_extra(
    void **extra, uint32_t parameter_count,
    const struct CudaKernelParameter *metadata,
    void **arguments, size_t argument_capacity)
{
    if (!extra || (parameter_count &&
                   (!metadata || !arguments || argument_capacity < parameter_count)))
        return CUDA_ERROR_INVALID_VALUE;

    const void *buffer = NULL;
    size_t buffer_size = 0;
    bool has_buffer = false;
    bool has_size = false;
    bool terminated = false;
    size_t index = 0;

    /* CUDA 12.9 defines exactly two option keys. Two key/value pairs plus the
     * terminator fit in five slots; do not walk an unbounded caller array. */
    for (size_t pair = 0; pair < 2; ++pair) {
        const uintptr_t key = (uintptr_t)extra[index];
        if (key == CU_LAUNCH_PARAM_END_AS_INT) {
            terminated = true;
            break;
        }
        void *value = extra[index + 1];
        if (key == CU_LAUNCH_PARAM_BUFFER_POINTER_AS_INT) {
            if (has_buffer)
                return CUDA_ERROR_INVALID_VALUE;
            has_buffer = true;
            buffer = value;
        } else if (key == CU_LAUNCH_PARAM_BUFFER_SIZE_AS_INT) {
            if (has_size || !value)
                return CUDA_ERROR_INVALID_VALUE;
            has_size = true;
            memcpy(&buffer_size, value, sizeof(buffer_size));
        } else {
            return CUDA_ERROR_INVALID_VALUE;
        }
        index += 2;
    }

    if (!terminated && (uintptr_t)extra[index] != CU_LAUNCH_PARAM_END_AS_INT)
        return CUDA_ERROR_INVALID_VALUE;
    const uintptr_t base = (uintptr_t)buffer;
    if (buffer_size && (!buffer || buffer_size - 1 > UINTPTR_MAX - base))
        return CUDA_ERROR_INVALID_VALUE;

    /* Per CUDA's ABI, a BUFFER_POINTER without BUFFER_SIZE has no effect. */
    if (parameter_count && (!has_buffer || !has_size || !buffer || !buffer_size))
        return CUDA_ERROR_INVALID_VALUE;

    for (uint32_t i = 0; i < parameter_count; ++i) {
        const size_t offset = metadata[i].offset;
        const size_t size = metadata[i].size;
        if (!size)
            return CUDA_ERROR_NOT_SUPPORTED;
        if (offset > buffer_size || size > buffer_size - offset)
            return CUDA_ERROR_INVALID_VALUE;
        arguments[i] = (void *)(base + offset);
    }
    return CUDA_SUCCESS;
}

#endif
