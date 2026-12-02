#ifndef NVK_CUDA_RUNTIME_API_H
#define NVK_CUDA_RUNTIME_API_H

/* Experimental subset of NVIDIA's CUDA Runtime API. This header intentionally
 * does not define CUDART_VERSION: the implementation is a small ABI subset,
 * not an NVIDIA CUDA release. */
#include <stddef.h>

#if defined(_WIN32)
#define CUDARTAPI __stdcall
#else
#define CUDARTAPI
#endif
#define CUDART_CB

#ifdef __cplusplus
extern "C" {
#endif

typedef enum cudaError {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInitializationError = 3,
    cudaErrorCudartUnloading = 4,
    cudaErrorInvalidDeviceFunction = 98,
    cudaErrorNoDevice = 100,
    cudaErrorInvalidDevicePointer = 17,
    cudaErrorInvalidDevice = 101,
    cudaErrorInvalidMemcpyDirection = 21,
    cudaErrorInvalidResourceHandle = 400,
    cudaErrorDeviceUninitialized = 201,
    cudaErrorInvalidKernelImage = 200,
    cudaErrorUnknown = 999,
    cudaErrorNotSupported = 801
} cudaError_t;

typedef enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4
} cudaMemcpyKind;

/* CUDA's stable attribute numbers with verified NVK mappings. Other device
 * attributes return cudaErrorNotSupported. */
typedef enum cudaDeviceAttr {
    cudaDevAttrMaxThreadsPerBlock = 1,
    cudaDevAttrMaxBlockDimX = 2,
    cudaDevAttrMaxBlockDimY = 3,
    cudaDevAttrMaxBlockDimZ = 4,
    cudaDevAttrMaxGridDimX = 5,
    cudaDevAttrMaxGridDimY = 6,
    cudaDevAttrMaxGridDimZ = 7,
    cudaDevAttrMaxSharedMemoryPerBlock = 8,
    cudaDevAttrWarpSize = 10,
    cudaDevAttrComputeCapabilityMajor = 75,
    cudaDevAttrComputeCapabilityMinor = 76
} cudaDeviceAttr;

/* Streams are opaque. This implementation accepts only the default stream
 * for synchronous work. */
typedef struct CUstream_st *cudaStream_t;

cudaError_t CUDARTAPI cudaGetDeviceCount(int *count);
cudaError_t CUDARTAPI cudaGetDevice(int *device);
cudaError_t CUDARTAPI cudaSetDevice(int device);
cudaError_t CUDARTAPI cudaDeviceGetAttribute(int *value,
                                             enum cudaDeviceAttr attribute,
                                             int device);

cudaError_t CUDARTAPI cudaMalloc(void **device_pointer, size_t bytes);
cudaError_t CUDARTAPI cudaFree(void *device_pointer);
cudaError_t CUDARTAPI cudaMemcpy(void *destination,
                                 const void *source,
                                 size_t bytes,
                                 cudaMemcpyKind kind);
cudaError_t CUDARTAPI cudaMemset(void *device_pointer, int value, size_t bytes);
cudaError_t CUDARTAPI cudaDeviceSynchronize(void);

cudaError_t CUDARTAPI cudaGetLastError(void);
cudaError_t CUDARTAPI cudaPeekAtLastError(void);
const char *CUDARTAPI cudaGetErrorName(cudaError_t error);
const char *CUDARTAPI cudaGetErrorString(cudaError_t error);

#ifdef __cplusplus
}

template <typename T>
inline cudaError_t cudaMalloc(T **device_pointer, size_t bytes)
{
    return ::cudaMalloc(reinterpret_cast<void **>(device_pointer), bytes);
}
#endif

#endif
