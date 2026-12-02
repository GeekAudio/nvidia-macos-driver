#include "include/cuda_runtime_api.h"
#include "cuda_subset.h"

#include <limits.h>

enum { NVK_CUDART_ENTRYPOINT_VERSION = 12090 };

cudaError_t CUDARTAPI cudaGetDriverEntryPointByVersion(
    const char *symbol,
    void **funcPtr,
    unsigned int cudaVersion,
    unsigned long long flags,
    enum cudaDriverEntryPointQueryResult *driverStatus)
{
    CUdriverProcAddressQueryResult found;
    const int version = cudaVersion > INT_MAX ? INT_MAX : (int)cudaVersion;
    CUresult result = cuGetProcAddress_v2(symbol, funcPtr, version, flags, &found);
    if (result != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    if (driverStatus)
        *driverStatus = (enum cudaDriverEntryPointQueryResult)found;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGetDriverEntryPoint(
    const char *symbol,
    void **funcPtr,
    unsigned long long flags,
    enum cudaDriverEntryPointQueryResult *driverStatus)
{
    return cudaGetDriverEntryPointByVersion(symbol, funcPtr,
                                             NVK_CUDART_ENTRYPOINT_VERSION,
                                             flags, driverStatus);
}

/* With the per-thread header redirects, a default flag selects PTDS.
 * Explicit flags have precedence. */
cudaError_t CUDARTAPI cudaGetDriverEntryPointByVersion_ptsz(
    const char *symbol,
    void **funcPtr,
    unsigned int cudaVersion,
    unsigned long long flags,
    enum cudaDriverEntryPointQueryResult *driverStatus)
{
    if (flags == cudaEnableDefault)
        flags = cudaEnablePerThreadDefaultStream;
    return cudaGetDriverEntryPointByVersion(symbol, funcPtr, cudaVersion,
                                             flags, driverStatus);
}

cudaError_t CUDARTAPI cudaGetDriverEntryPoint_ptsz(
    const char *symbol,
    void **funcPtr,
    unsigned long long flags,
    enum cudaDriverEntryPointQueryResult *driverStatus)
{
    if (flags == cudaEnableDefault)
        flags = cudaEnablePerThreadDefaultStream;
    return cudaGetDriverEntryPoint(symbol, funcPtr, flags, driverStatus);
}
