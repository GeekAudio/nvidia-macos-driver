#ifndef NVK_CUDA_RUNTIME_H
#define NVK_CUDA_RUNTIME_H

/* NVRTC supplies CUDA device builtins. These declarations are for host code. */
#if !defined(__CUDACC_RTC__)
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
cudaError_t CUDARTAPI cudaLaunchKernel_ptsz(const void *function,
                                           dim3 grid, dim3 block, void **arguments,
                                           size_t shared_memory_bytes, cudaStream_t stream);
#if defined(CUDA_API_PER_THREAD_DEFAULT_STREAM) && !defined(cudaLaunchKernel)
#define cudaLaunchKernel cudaLaunchKernel_ptsz
#endif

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
void CUDARTAPI __cudaRegisterVar(void **fat_binary_handle,
                                char *host_variable,
                                char *device_address,
                                const char *device_name,
                                int external,
                                size_t size,
                                int constant,
                                int global);

#ifdef __cplusplus
}

template <class T>
inline cudaError_t cudaFuncSetAttribute(T *function, enum cudaFuncAttribute attribute, int value)
{
    return ::cudaFuncSetAttribute(reinterpret_cast<const void *>(function), attribute, value);
}

template <class T>
inline cudaError_t cudaFuncGetAttributes(struct cudaFuncAttributes *attributes, T *function)
{
    return ::cudaFuncGetAttributes(attributes, reinterpret_cast<const void *>(function));
}

template <class T>
inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    int *numBlocks, T function, int blockSize, size_t dynamicSharedMemoryBytes)
{
    return ::cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        numBlocks, reinterpret_cast<const void *>(function), blockSize,
        dynamicSharedMemoryBytes, cudaOccupancyDefault);
}

template <class T>
inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *numBlocks, T function, int blockSize, size_t dynamicSharedMemoryBytes,
    unsigned int flags)
{
    return ::cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        numBlocks, reinterpret_cast<const void *>(function), blockSize,
        dynamicSharedMemoryBytes, flags);
}
#endif

#endif /* !__CUDACC_RTC__ */

#endif
