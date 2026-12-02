#include "include/cuda_runtime_api.h"

#include "cuda_subset.h"
#include "runtime_internal.h"

#include <stdint.h>
#include <string.h>

static _Thread_local cudaError_t g_last_error = cudaSuccess;
static _Thread_local int g_current_device = 0;

static cudaError_t remember_error(cudaError_t error)
{
    if (error != cudaSuccess)
        g_last_error = error;
    return error;
}

cudaError_t nvkCudaRuntimeSetLastError(cudaError_t error)
{
    if (error != cudaSuccess)
        g_last_error = error;
    return error;
}

static cudaError_t from_driver(CUresult result)
{
    switch (result) {
    case CUDA_SUCCESS:
        return cudaSuccess;
    case CUDA_ERROR_INVALID_VALUE:
        return cudaErrorInvalidValue;
    case CUDA_ERROR_OUT_OF_MEMORY:
        return cudaErrorMemoryAllocation;
    case CUDA_ERROR_NOT_INITIALIZED:
    case CUDA_ERROR_DEINITIALIZED:
        return cudaErrorInitializationError;
    case CUDA_ERROR_NO_DEVICE:
        return cudaErrorNoDevice;
    case CUDA_ERROR_INVALID_DEVICE:
        return cudaErrorInvalidDevice;
    case CUDA_ERROR_INVALID_IMAGE:
        return cudaErrorInvalidKernelImage;
    case CUDA_ERROR_INVALID_CONTEXT:
        return cudaErrorDeviceUninitialized;
    case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;
    case CUDA_ERROR_NOT_READY:
        return cudaErrorNotReady;
    case CUDA_ERROR_NOT_SUPPORTED:
        return cudaErrorNotSupported;
    default:
        return cudaErrorUnknown;
    }
}

static cudaError_t from_device_pointer_result(CUresult result)
{
    if (result == CUDA_ERROR_INVALID_VALUE)
        return cudaErrorInvalidDevicePointer;
    return from_driver(result);
}

static cudaError_t initialize_runtime(void)
{
    return from_driver(cuInit(0));
}

cudaError_t cuda_runtime_ensure_context(void)
{
    CUcontext current = NULL;
    CUdevice device = 0;
    CUresult result = cuInit(0);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));

    result = cuCtxGetCurrent(&current);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));
    if (current)
        return cudaSuccess;

    result = cuDeviceGet(&device, g_current_device);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));

    result = cuCtxCreate_v2(&current, 0, device);
    return remember_error(from_driver(result));
}

cudaError_t CUDARTAPI cudaGetDeviceCount(int *count)
{
    if (!count)
        return remember_error(cudaErrorInvalidValue);

    cudaError_t error = initialize_runtime();
    if (error != cudaSuccess)
        return remember_error(error);

    return remember_error(from_driver(cuDeviceGetCount(count)));
}

cudaError_t CUDARTAPI cudaGetDevice(int *device)
{
    if (!device)
        return remember_error(cudaErrorInvalidValue);

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    *device = g_current_device;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaSetDevice(int device)
{
    if (device != 0)
        return remember_error(cudaErrorInvalidDevice);

    g_current_device = device;
    return cuda_runtime_ensure_context();
}

cudaError_t CUDARTAPI cudaDeviceGetAttribute(int *value,
                                              enum cudaDeviceAttr attribute,
                                              int device)
{
    if (!value)
        return remember_error(cudaErrorInvalidValue);
    if (device != 0)
        return remember_error(cudaErrorInvalidDevice);

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    CUresult result = cuDeviceGetAttribute(value,
                                           (CUdevice_attribute)attribute,
                                           (CUdevice)device);
    return remember_error(from_driver(result));
}

cudaError_t CUDARTAPI cudaMalloc(void **device_pointer, size_t bytes)
{
    if (!device_pointer || bytes == 0)
        return remember_error(cudaErrorInvalidValue);

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    CUdeviceptr address = 0;
    CUresult result = cuMemAlloc_v2(&address, bytes);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));

    *device_pointer = (void *)(uintptr_t)address;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaFree(void *device_pointer)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    if (!device_pointer)
        return cudaSuccess;

    CUresult result = cuMemFree_v2((CUdeviceptr)(uintptr_t)device_pointer);
    return remember_error(from_device_pointer_result(result));
}

cudaError_t CUDARTAPI cudaMemcpy(void *destination,
                                  const void *source,
                                  size_t bytes,
                                  cudaMemcpyKind kind)
{
    if (kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault)
        return remember_error(cudaErrorInvalidMemcpyDirection);
    if (kind == cudaMemcpyDefault)
        return remember_error(cudaErrorNotSupported);
    if (bytes == 0)
        return cudaSuccess;
    if (!destination || !source)
        return remember_error(cudaErrorInvalidValue);

    if (kind == cudaMemcpyHostToHost) {
        memmove(destination, source, bytes);
        return cudaSuccess;
    }

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    CUdeviceptr destination_device = (CUdeviceptr)(uintptr_t)destination;
    CUdeviceptr source_device = (CUdeviceptr)(uintptr_t)source;
    CUresult result;

    switch (kind) {
    case cudaMemcpyHostToDevice:
        result = cuMemcpyHtoD_v2(destination_device, source, bytes);
        break;
    case cudaMemcpyDeviceToHost:
        result = cuMemcpyDtoH_v2(destination, source_device, bytes);
        break;
    case cudaMemcpyDeviceToDevice:
        result = cuMemcpyDtoD_v2(destination_device, source_device, bytes);
        break;
    default:
        return remember_error(cudaErrorInvalidMemcpyDirection);
    }

    return remember_error(from_device_pointer_result(result));
}

cudaError_t CUDARTAPI cudaMemset(void *device_pointer, int value, size_t bytes)
{
    if (bytes == 0)
        return cudaSuccess;
    if (!device_pointer)
        return remember_error(cudaErrorInvalidValue);

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    CUresult result = cuMemsetD8_v2((CUdeviceptr)(uintptr_t)device_pointer,
                                    (unsigned char)value,
                                    bytes);
    return remember_error(from_device_pointer_result(result));
}

cudaError_t CUDARTAPI cudaDeviceSynchronize(void)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    return remember_error(from_driver(cuCtxSynchronize()));
}

cudaError_t CUDARTAPI cudaStreamCreate(cudaStream_t *stream)
{
    return cudaStreamCreateWithFlags(stream, cudaStreamDefault);
}

cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t *stream,
                                                unsigned int flags)
{
    if (!stream)
        return remember_error(cudaErrorInvalidValue);
    *stream = NULL;

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    CUstream driver_stream = NULL;
    CUresult result = cuStreamCreate(&driver_stream, flags);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));
    *stream = driver_stream;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuStreamDestroy(stream)));
}

cudaError_t CUDARTAPI cudaStreamQuery(cudaStream_t stream)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUresult result = cuStreamQuery(stream);
    /* Polling an unfinished operation is a normal status, not a new sticky
     * Runtime error. Preserve any previous error until cudaGetLastError. */
    if (result == CUDA_ERROR_NOT_READY)
        return cudaErrorNotReady;
    return remember_error(from_driver(result));
}

cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuStreamSynchronize(stream)));
}

cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t stream,
                                          cudaEvent_t event,
                                          unsigned int flags)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(
        cuStreamWaitEvent(stream, event, flags)));
}

cudaError_t CUDARTAPI cudaStreamGetFlags(cudaStream_t stream,
                                         unsigned int *flags)
{
    if (!flags)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuStreamGetFlags(stream, flags)));
}

cudaError_t CUDARTAPI cudaStreamGetPriority(cudaStream_t stream, int *priority)
{
    if (!priority)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuStreamGetPriority(stream, priority)));
}

cudaError_t CUDARTAPI cudaEventCreate(cudaEvent_t *event)
{
    return cudaEventCreateWithFlags(event, cudaEventDefault);
}

cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t *event,
                                               unsigned int flags)
{
    if (!event)
        return remember_error(cudaErrorInvalidValue);
    *event = NULL;

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    CUevent driver_event = NULL;
    CUresult result = cuEventCreate(&driver_event, flags);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));
    *event = driver_event;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuEventDestroy(event)));
}

cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t event, cudaStream_t stream)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuEventRecord(event, stream)));
}

cudaError_t CUDARTAPI cudaEventQuery(cudaEvent_t event)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUresult result = cuEventQuery(event);
    /* Match cudaStreamQuery's non-error polling behavior. */
    if (result == CUDA_ERROR_NOT_READY)
        return cudaErrorNotReady;
    return remember_error(from_driver(result));
}

cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t event)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuEventSynchronize(event)));
}

cudaError_t CUDARTAPI cudaEventElapsedTime(float *milliseconds,
                                           cudaEvent_t start,
                                           cudaEvent_t end)
{
    if (!milliseconds || !start || !end)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuEventElapsedTime(milliseconds, start, end)));
}

cudaError_t CUDARTAPI cudaGetLastError(void)
{
    cudaError_t error = g_last_error;
    g_last_error = cudaSuccess;
    return error;
}

cudaError_t CUDARTAPI cudaPeekAtLastError(void)
{
    return g_last_error;
}

const char *CUDARTAPI cudaGetErrorName(cudaError_t error)
{
    switch (error) {
    case cudaSuccess: return "cudaSuccess";
    case cudaErrorInvalidValue: return "cudaErrorInvalidValue";
    case cudaErrorMemoryAllocation: return "cudaErrorMemoryAllocation";
    case cudaErrorInitializationError: return "cudaErrorInitializationError";
    case cudaErrorCudartUnloading: return "cudaErrorCudartUnloading";
    case cudaErrorInvalidDevicePointer: return "cudaErrorInvalidDevicePointer";
    case cudaErrorInvalidDeviceFunction: return "cudaErrorInvalidDeviceFunction";
    case cudaErrorNoDevice: return "cudaErrorNoDevice";
    case cudaErrorInvalidDevice: return "cudaErrorInvalidDevice";
    case cudaErrorInvalidMemcpyDirection: return "cudaErrorInvalidMemcpyDirection";
    case cudaErrorNotReady: return "cudaErrorNotReady";
    case cudaErrorDeviceUninitialized: return "cudaErrorDeviceUninitialized";
    case cudaErrorInvalidKernelImage: return "cudaErrorInvalidKernelImage";
    case cudaErrorInvalidResourceHandle: return "cudaErrorInvalidResourceHandle";
    case cudaErrorNotSupported: return "cudaErrorNotSupported";
    case cudaErrorUnknown: return "cudaErrorUnknown";
    default: return "unrecognized error code";
    }
}

const char *CUDARTAPI cudaGetErrorString(cudaError_t error)
{
    switch (error) {
    case cudaSuccess: return "no error";
    case cudaErrorInvalidValue: return "one or more arguments are outside the supported range";
    case cudaErrorMemoryAllocation: return "device memory allocation failed";
    case cudaErrorInitializationError: return "the CUDA driver compatibility layer could not initialize";
    case cudaErrorCudartUnloading: return "CUDA Runtime calls are unavailable during process shutdown";
    case cudaErrorInvalidDevicePointer: return "a device pointer is invalid or out of range";
    case cudaErrorInvalidDeviceFunction: return "the kernel has no compatible image for this GPU";
    case cudaErrorNoDevice: return "no supported NVIDIA device was found";
    case cudaErrorInvalidDevice: return "the requested CUDA device index is invalid";
    case cudaErrorInvalidMemcpyDirection: return "the requested memory-copy direction is invalid";
    case cudaErrorNotReady: return "the requested stream or event has unfinished GPU work";
    case cudaErrorDeviceUninitialized: return "there is no valid current CUDA context";
    case cudaErrorInvalidKernelImage: return "the kernel image is not a supported cubin";
    case cudaErrorInvalidResourceHandle: return "a CUDA resource handle is invalid";
    case cudaErrorNotSupported: return "the requested CUDA Runtime API operation is not supported";
    case cudaErrorUnknown: return "the NVK backend reported an unknown error";
    default: return "unrecognized error code";
    }
}
