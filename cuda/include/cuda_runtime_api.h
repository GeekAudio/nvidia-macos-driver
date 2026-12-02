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
    cudaErrorNotReady = 600,
    cudaErrorInvalidResourceHandle = 400,
    cudaErrorDeviceUninitialized = 201,
    cudaErrorInvalidKernelImage = 200,
    cudaErrorUnknown = 999,
    cudaErrorNotSupported = 801
} cudaError_t;

#if defined(__cplusplus)
static_assert(cudaErrorNotReady == 600, "CUDA Runtime cudaErrorNotReady ABI");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(cudaErrorNotReady == 600, "CUDA Runtime cudaErrorNotReady ABI");
#endif

typedef enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4
} cudaMemcpyKind;

#define cudaHostAllocDefault 0x00
#define cudaHostAllocPortable 0x01
#define cudaHostAllocMapped 0x02
#define cudaHostAllocWriteCombined 0x04

#if defined(__cplusplus)
static_assert(cudaHostAllocDefault == 0 && cudaHostAllocPortable == 1 &&
              cudaHostAllocMapped == 2 && cudaHostAllocWriteCombined == 4,
              "CUDA Runtime host allocation flag ABI");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(cudaHostAllocDefault == 0 && cudaHostAllocPortable == 1 &&
               cudaHostAllocMapped == 2 && cudaHostAllocWriteCombined == 4,
               "CUDA Runtime host allocation flag ABI");
#endif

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

/* Streams and events are opaque CUDA Runtime handles. */
typedef struct CUstream_st *cudaStream_t;
typedef struct CUevent_st *cudaEvent_t;

enum cudaStreamFlags {
    cudaStreamDefault = 0x00,
    cudaStreamNonBlocking = 0x01
};

enum cudaEventFlags {
    cudaEventDefault = 0x00,
    cudaEventBlockingSync = 0x01,
    cudaEventDisableTiming = 0x02,
    cudaEventInterprocess = 0x04
};

cudaError_t CUDARTAPI cudaGetDeviceCount(int *count);
cudaError_t CUDARTAPI cudaGetDevice(int *device);
cudaError_t CUDARTAPI cudaSetDevice(int device);
cudaError_t CUDARTAPI cudaDeviceGetAttribute(int *value,
                                             enum cudaDeviceAttr attribute,
                                             int device);

cudaError_t CUDARTAPI cudaMalloc(void **device_pointer, size_t bytes);
cudaError_t CUDARTAPI cudaFree(void *device_pointer);
cudaError_t CUDARTAPI cudaHostAlloc(void **host_pointer,
                                    size_t bytes,
                                    unsigned int flags);
cudaError_t CUDARTAPI cudaMallocHost(void **host_pointer, size_t bytes);
cudaError_t CUDARTAPI cudaFreeHost(void *host_pointer);
cudaError_t CUDARTAPI cudaMemcpy(void *destination,
                                 const void *source,
                                 size_t bytes,
                                 cudaMemcpyKind kind);
#ifdef __cplusplus
#define NVK_CUDART_DEFAULT_STREAM = nullptr
#define NVK_CUDART_DEFAULT_FLAGS = 0
#else
#define NVK_CUDART_DEFAULT_STREAM
#define NVK_CUDART_DEFAULT_FLAGS
#endif
cudaError_t CUDARTAPI cudaMemcpyAsync(void *destination,
                                      const void *source,
                                      size_t bytes,
                                      cudaMemcpyKind kind,
                                      cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaMemset(void *device_pointer, int value, size_t bytes);
cudaError_t CUDARTAPI cudaMemsetAsync(void *device_pointer,
                                      int value,
                                      size_t bytes,
                                      cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaDeviceSynchronize(void);

cudaError_t CUDARTAPI cudaStreamCreate(cudaStream_t *stream);
cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t *stream,
                                                unsigned int flags);
cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream);
cudaError_t CUDARTAPI cudaStreamQuery(cudaStream_t stream);
cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream);
cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t stream,
                                          cudaEvent_t event,
                                          unsigned int flags NVK_CUDART_DEFAULT_FLAGS);

cudaError_t CUDARTAPI cudaEventCreate(cudaEvent_t *event);
cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t *event,
                                               unsigned int flags);
cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event);
cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t event,
                                      cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
#undef NVK_CUDART_DEFAULT_FLAGS
#undef NVK_CUDART_DEFAULT_STREAM
cudaError_t CUDARTAPI cudaEventQuery(cudaEvent_t event);
cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t event);
cudaError_t CUDARTAPI cudaEventElapsedTime(float *milliseconds,
                                           cudaEvent_t start,
                                           cudaEvent_t end);

cudaError_t CUDARTAPI cudaStreamGetFlags(cudaStream_t stream,
                                         unsigned int *flags);
cudaError_t CUDARTAPI cudaStreamGetPriority(cudaStream_t stream, int *priority);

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

template <typename T>
inline cudaError_t cudaHostAlloc(T **host_pointer, size_t bytes, unsigned int flags)
{
    return ::cudaHostAlloc(reinterpret_cast<void **>(host_pointer), bytes, flags);
}

template <typename T>
inline cudaError_t cudaMallocHost(T **host_pointer,
                                  size_t bytes,
                                  unsigned int flags = cudaHostAllocDefault)
{
    return ::cudaHostAlloc(reinterpret_cast<void **>(host_pointer), bytes, flags);
}
#endif

#endif
