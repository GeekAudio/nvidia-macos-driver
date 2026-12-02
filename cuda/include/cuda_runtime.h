#ifndef NVK_CUDA_RUNTIME_H
#define NVK_CUDA_RUNTIME_H

#include <cuda_runtime_api.h>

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

/* CUDA 12.9 host launch-configuration ABI used by modern CUDA launch lowering. */
unsigned CUDARTAPI __cudaPushCallConfiguration(dim3 grid,
                                               dim3 block
#ifdef __cplusplus
                                               = dim3(1, 1, 1)
#endif
                                               ,
                                               size_t shared_memory_bytes
#ifdef __cplusplus
                                               = 0
#endif
                                               ,
                                               struct CUstream_st *stream
#ifdef __cplusplus
                                               = nullptr
#endif
                                               );
cudaError_t CUDARTAPI __cudaPopCallConfiguration(dim3 *grid,
                                                 dim3 *block,
                                                 size_t *shared_memory_bytes,
                                                 void *stream);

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
