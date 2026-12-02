#ifndef NVK_CUDA_RUNTIME_H
#define NVK_CUDA_RUNTIME_H

#include <cuda_runtime_api.h>

#if defined(__has_include)
#if __has_include(<vector_types.h>)
#include <vector_types.h>
#endif
#endif

#ifndef __VECTOR_TYPES_H__
#define __VECTOR_TYPES_H__
typedef struct uint3 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
} uint3;

typedef struct dim3 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
#ifdef __cplusplus

    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz)
    {
    }

    constexpr dim3(uint3 value) : x(value.x), y(value.y), z(value.z)
    {
    }

    constexpr operator uint3() const
    {
        return uint3{x, y, z};
    }
#endif
} dim3;
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* This launch path accepts registered, uncompressed sm_86 ELF entries. */
cudaError_t CUDARTAPI cudaLaunchKernel(const void *function,
                                      dim3 grid,
                                      dim3 block,
                                      void **arguments,
                                      size_t shared_memory_bytes,
                                      cudaStream_t stream);

/* Legacy host launch ABI emitted by Clang's CUDA host-only lowering. */
cudaError_t CUDARTAPI cudaConfigureCall(dim3 grid,
                                        dim3 block,
                                        size_t shared_memory_bytes
#ifdef __cplusplus
                                        = 0
#endif
                                        ,
                                        cudaStream_t stream
#ifdef __cplusplus
                                        = nullptr
#endif
                                        );
cudaError_t CUDARTAPI cudaSetupArgument(const void *argument,
                                        size_t size,
                                        size_t offset);
cudaError_t CUDARTAPI cudaLaunch(const char *host_stub);

void **CUDARTAPI __cudaRegisterFatBinary(void *fat_binary_wrapper);
void CUDARTAPI __cudaRegisterFatBinaryEnd(void **fat_binary_handle);
void CUDARTAPI __cudaUnregisterFatBinary(void **fat_binary_handle);
void CUDARTAPI __cudaRegisterFunction(void **fat_binary_handle,
                                     const char *host_function,
                                     char *device_function,
                                     const char *device_name,
                                     int thread_limit,
                                     uint3 *thread_id,
                                     uint3 *block_id,
                                     dim3 *block_dimension,
                                     dim3 *grid_dimension,
                                     int *warp_size);

#ifdef __cplusplus
}
#endif

#endif
