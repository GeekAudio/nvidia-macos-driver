#include "runtime_internal.h"

#include <limits.h>
#include <stdint.h>

enum {
    NVK_CUDA_MEM_ATTACH_GLOBAL = 0x01,
    NVK_CUDA_MEM_ATTACH_HOST = 0x02
};

static cudaError_t
remember_capability_error(cudaError_t error)
{
    return nvkCudaRuntimeSetLastError(error);
}

static cudaError_t
get_runtime_device_count(int *count)
{
    return cudaGetDeviceCount(count);
}

cudaError_t CUDARTAPI
cudaDeviceCanAccessPeer(int *can_access_peer, int device, int peer_device)
{
    if (!can_access_peer)
        return remember_capability_error(cudaErrorInvalidValue);

    int device_count = 0;
    cudaError_t error = get_runtime_device_count(&device_count);
    if (error != cudaSuccess)
        return remember_capability_error(error);
    if (device < 0 || device >= device_count ||
        peer_device < 0 || peer_device >= device_count)
        return remember_capability_error(cudaErrorInvalidDevice);

    /* There is no distinct peer device in the current single-GPU backend.
     * A self-pair is a valid ordinal query, but cannot enable peer mapping. */
    *can_access_peer = 0;
    return cudaSuccess;
}

cudaError_t CUDARTAPI
cudaDeviceEnablePeerAccess(int peer_device, unsigned int flags)
{
    if (flags != 0)
        return remember_capability_error(cudaErrorInvalidValue);

    int device_count = 0;
    cudaError_t error = get_runtime_device_count(&device_count);
    if (error != cudaSuccess)
        return remember_capability_error(error);
    if (peer_device < 0 || peer_device >= device_count)
        return remember_capability_error(cudaErrorInvalidDevice);

    int current_device = -1;
    error = cudaGetDevice(&current_device);
    if (error != cudaSuccess)
        return remember_capability_error(error);

    int can_access_peer = 0;
    error = cudaDeviceCanAccessPeer(&can_access_peer, current_device,
                                   peer_device);
    if (error != cudaSuccess)
        return remember_capability_error(error);
    if (!can_access_peer)
        return remember_capability_error(cudaErrorInvalidDevice);

    /* The query currently reports no peer mapping capability. Keep this
     * explicit in case the device inventory grows before peer mapping does. */
    return remember_capability_error(cudaErrorNotSupported);
}

cudaError_t CUDARTAPI
cudaMallocManaged(void **device_pointer, size_t bytes, unsigned int flags)
{
    if (!device_pointer || bytes == 0 ||
        (flags != NVK_CUDA_MEM_ATTACH_GLOBAL &&
         flags != NVK_CUDA_MEM_ATTACH_HOST))
        return remember_capability_error(cudaErrorInvalidValue);

    int device = -1;
    cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess)
        return remember_capability_error(error);

    struct cudaDeviceProp properties;
    error = cudaGetDeviceProperties_v2(&properties, device);
    if (error != cudaSuccess)
        return remember_capability_error(error);

    /* This runtime has no unified-memory allocator. In particular, the
     * current device advertises managedMemory == 0, so it must not return a
     * device-only allocation under the managed-memory contract. */
    if (!properties.managedMemory)
        return remember_capability_error(cudaErrorNotSupported);
    (void)bytes;
    /* The SDK does not yet implement managed allocation even if a future
     * backend reports the capability. */
    return remember_capability_error(cudaErrorNotSupported);
}

cudaError_t CUDARTAPI
cudaLaunchCooperativeKernel(const void *function,
                            dim3 grid,
                            dim3 block,
                            void **arguments,
                            size_t shared_memory_bytes,
                            cudaStream_t stream)
{
    (void)arguments;

    if (!function)
        return remember_capability_error(cudaErrorInvalidDeviceFunction);
    if (grid.x == 0 || grid.y == 0 || grid.z == 0 ||
        block.x == 0 || block.y == 0 || block.z == 0)
        return remember_capability_error(cudaErrorInvalidConfiguration);
    if (shared_memory_bytes > UINT_MAX)
        return remember_capability_error(cudaErrorInvalidValue);

    int device = -1;
    cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess)
        return remember_capability_error(error);

    struct cudaDeviceProp properties;
    error = cudaGetDeviceProperties_v2(&properties, device);
    if (error != cudaSuccess)
        return remember_capability_error(error);

    if (grid.x > (unsigned int)properties.maxGridSize[0] ||
        grid.y > (unsigned int)properties.maxGridSize[1] ||
        grid.z > (unsigned int)properties.maxGridSize[2] ||
        block.x > (unsigned int)properties.maxThreadsDim[0] ||
        block.y > (unsigned int)properties.maxThreadsDim[1] ||
        block.z > (unsigned int)properties.maxThreadsDim[2])
        return remember_capability_error(cudaErrorInvalidConfiguration);

    uint64_t thread_count = (uint64_t)block.x * block.y * block.z;
    if (thread_count > (uint64_t)properties.maxThreadsPerBlock ||
        shared_memory_bytes > properties.sharedMemPerBlockOptin)
        return remember_capability_error(cudaErrorInvalidConfiguration);

    unsigned int stream_flags = 0;
    error = cudaStreamGetFlags(stream, &stream_flags);
    if (error != cudaSuccess)
        return remember_capability_error(error);

    int cooperative_launch = properties.cooperativeLaunch;
    if (cooperative_launch == 0)
        return remember_capability_error(cudaErrorNotSupported);

    /* A cooperative kernel launcher is not implemented, including for a
     * future device that reports capability. Never fall back to ordinary
     * launch: that would silently break grid-wide synchronization semantics. */
    return remember_capability_error(cudaErrorNotSupported);
}
