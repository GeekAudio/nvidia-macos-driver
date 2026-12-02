#define CUDA_SUBSET_NO_V2_SOURCE_ALIASES
#include "cuda_subset.h"

#include <stdbool.h>
#include <string.h>

CUresult cuCtxCreate_v3(CUcontext *context, CUexecAffinityParam *params, int count,
                        unsigned int flags, CUdevice device)
{
    if (!context || count < 0 || (count && !params))
        return CUDA_ERROR_INVALID_VALUE;
    if (count)
        return CUDA_ERROR_NOT_SUPPORTED;
    return cuCtxCreate_v2(context, flags, device);
}

CUresult cuCtxCreate_v4(CUcontext *context, CUctxCreateParams *params,
                        unsigned int flags, CUdevice device)
{
    if (!context)
        return CUDA_ERROR_INVALID_VALUE;
    if (params) {
        if (params->cigParams && (params->execAffinityParams || params->numExecAffinityParams))
            return CUDA_ERROR_INVALID_VALUE;
        if (params->cigParams)
            return CUDA_ERROR_NOT_SUPPORTED;
        return cuCtxCreate_v3(context, params->execAffinityParams,
                              params->numExecAffinityParams, flags, device);
    }
    return cuCtxCreate_v2(context, flags, device);
}

/* The driver has distinct queue serials for the legacy and per-thread default
 * streams. Explicit handles survive a per-thread lookup unchanged. */
static CUstream per_thread(CUstream stream)
{
    return stream ? stream : CU_STREAM_PER_THREAD;
}

CUresult cuLaunchKernel_ptsz(CUfunction function, unsigned gx, unsigned gy, unsigned gz,
                            unsigned bx, unsigned by, unsigned bz, unsigned shared,
                            CUstream stream, void **parameters, void **extra)
{
    return cuLaunchKernel(function, gx, gy, gz, bx, by, bz, shared, per_thread(stream),
                          parameters, extra);
}

CUresult cuMemcpyHtoDAsync_v2_ptsz(CUdeviceptr dst, const void *src, size_t bytes, CUstream stream)
{
    return cuMemcpyHtoDAsync_v2(dst, src, bytes, per_thread(stream));
}

CUresult cuMemcpyDtoHAsync_v2_ptsz(void *dst, CUdeviceptr src, size_t bytes, CUstream stream)
{
    return cuMemcpyDtoHAsync_v2(dst, src, bytes, per_thread(stream));
}

CUresult cuMemcpyDtoDAsync_v2_ptsz(CUdeviceptr dst, CUdeviceptr src, size_t bytes, CUstream stream)
{
    return cuMemcpyDtoDAsync_v2(dst, src, bytes, per_thread(stream));
}

CUresult cuMemsetD8Async_ptsz(CUdeviceptr dst, unsigned char value, size_t bytes, CUstream stream)
{
    return cuMemsetD8Async(dst, value, bytes, per_thread(stream));
}

CUresult cuStreamQuery_ptsz(CUstream stream) { return cuStreamQuery(per_thread(stream)); }
CUresult cuStreamSynchronize_ptsz(CUstream stream) { return cuStreamSynchronize(per_thread(stream)); }

CUresult cuStreamGetFlags_ptsz(CUstream stream, unsigned *flags)
{
    return cuStreamGetFlags(per_thread(stream), flags);
}

CUresult cuStreamGetPriority_ptsz(CUstream stream, int *priority)
{
    return cuStreamGetPriority(per_thread(stream), priority);
}

CUresult cuStreamGetCtx_ptsz(CUstream stream, CUcontext *context)
{
    return cuStreamGetCtx(per_thread(stream), context);
}

CUresult cuStreamGetCtx_v2_ptsz(CUstream stream, CUcontext *context, CUgreenCtx *green)
{
    return cuStreamGetCtx_v2(per_thread(stream), context, green);
}

CUresult cuEventRecord_ptsz(CUevent event, CUstream stream)
{
    return cuEventRecord(event, per_thread(stream));
}

CUresult cuStreamWaitEvent_ptsz(CUstream stream, CUevent event, unsigned flags)
{
    return cuStreamWaitEvent(per_thread(stream), event, flags);
}

CUresult cuMemcpyHtoD_v2_ptds(CUdeviceptr dst, const void *src, size_t bytes)
{
    return cuMemcpyHtoD_v2(dst, src, bytes);
}

CUresult cuMemcpyDtoH_v2_ptds(void *dst, CUdeviceptr src, size_t bytes)
{
    return cuMemcpyDtoH_v2(dst, src, bytes);
}

CUresult cuMemcpyDtoD_v2_ptds(CUdeviceptr dst, CUdeviceptr src, size_t bytes)
{
    return cuMemcpyDtoD_v2(dst, src, bytes);
}

CUresult cuMemsetD8_v2_ptds(CUdeviceptr dst, unsigned char value, size_t bytes)
{
    return cuMemsetD8_v2(dst, value, bytes);
}

typedef struct {
    const char *base;
    const char *exported;
    int since;
    void *legacy;
    void *per_thread;
} Entry;

/* Version thresholds are the corresponding PFN_* typedef versions from the
 * CUDA 12.9 cudaTypedefs.h. Entries with multiple ABIs select the newest
 * applicable signature. Old 32-bit pointer/size ABIs are never substituted.
 * Darwin x86-64 uses one address representation for code and data pointers. */
#define API(name, version) { #name, #name, version, (void *)name, NULL }
#define VERSIONED(base, impl, version) { #base, #impl, version, (void *)impl, NULL }
#define STREAM(base, impl, version, ptsz) { #base, #impl, version, (void *)impl, (void *)ptsz }

static const Entry entries[] = {
    VERSIONED(cuCtxCreate, cuCtxCreate_v2, 3020),
    VERSIONED(cuCtxCreate, cuCtxCreate_v3, 11040),
    VERSIONED(cuCtxCreate, cuCtxCreate_v4, 12050),
    VERSIONED(cuCtxDestroy, cuCtxDestroy_v2, 4000),
    API(cuCtxGetCurrent, 4000),
    API(cuCtxGetDevice, 2000),
    API(cuCtxGetFlags, 7000),
    API(cuCtxGetId, 12000),
    VERSIONED(cuCtxPopCurrent, cuCtxPopCurrent_v2, 4000),
    VERSIONED(cuCtxPushCurrent, cuCtxPushCurrent_v2, 4000),
    API(cuCtxSetCurrent, 4000),
    API(cuCtxSetFlags, 12010),
    API(cuCtxSynchronize, 2000),
    API(cuDeviceComputeCapability, 2000),
    API(cuDeviceGet, 2000),
    API(cuDeviceGetAttribute, 2000),
    API(cuDeviceGetByPCIBusId, 4010),
    API(cuDeviceGetCount, 2000),
    API(cuDeviceGetName, 2000),
    API(cuDeviceGetPCIBusId, 4010),
    API(cuDeviceGetUuid, 9020),
    VERSIONED(cuDeviceGetUuid, cuDeviceGetUuid_v2, 11040),
    API(cuDevicePrimaryCtxGetState, 7000),
    VERSIONED(cuDevicePrimaryCtxRelease, cuDevicePrimaryCtxRelease_v2, 11000),
    API(cuDevicePrimaryCtxRetain, 7000),
    VERSIONED(cuDevicePrimaryCtxSetFlags, cuDevicePrimaryCtxSetFlags_v2, 11000),
    VERSIONED(cuDeviceTotalMem, cuDeviceTotalMem_v2, 3020),
    API(cuDriverGetVersion, 2020),
    API(cuEventCreate, 2000),
    VERSIONED(cuEventDestroy, cuEventDestroy_v2, 4000),
    API(cuEventQuery, 2000),
    STREAM(cuEventRecord, cuEventRecord, 2000, cuEventRecord_ptsz),
    API(cuEventSynchronize, 2000),
    API(cuFuncGetAttribute, 2020),
    API(cuFuncGetParamInfo, 12040),
    API(cuFuncSetAttribute, 9000),
    API(cuGetErrorName, 6000),
    API(cuGetErrorString, 6000),
    API(cuGetProcAddress, 11030),
    VERSIONED(cuGetProcAddress, cuGetProcAddress_v2, 12000),
    API(cuInit, 2000),
    STREAM(cuLaunchKernel, cuLaunchKernel, 4000, cuLaunchKernel_ptsz),
    VERSIONED(cuLinkAddData, cuLinkAddData_v2, 6050),
    VERSIONED(cuLinkAddFile, cuLinkAddFile_v2, 6050),
    API(cuLinkComplete, 5050),
    VERSIONED(cuLinkCreate, cuLinkCreate_v2, 6050),
    API(cuLinkDestroy, 5050),
    VERSIONED(cuMemAlloc, cuMemAlloc_v2, 3020),
    VERSIONED(cuMemAllocHost, cuMemAllocHost_v2, 3020),
    VERSIONED(cuMemAllocPitch, cuMemAllocPitch_v2, 3020),
    VERSIONED(cuMemFree, cuMemFree_v2, 3020),
    API(cuMemFreeHost, 2000),
    VERSIONED(cuMemGetAddressRange, cuMemGetAddressRange_v2, 3020),
    VERSIONED(cuMemGetInfo, cuMemGetInfo_v2, 3020),
    API(cuMemHostAlloc, 2020),
    VERSIONED(cuMemHostGetDevicePointer, cuMemHostGetDevicePointer_v2, 3020),
    VERSIONED(cuMemHostRegister, cuMemHostRegister_v2, 6050),
    API(cuMemHostUnregister, 4000),
    /* Synchronous transfers drain this device's shared queue before return. */
    STREAM(cuMemcpyDtoD, cuMemcpyDtoD_v2, 3020, cuMemcpyDtoD_v2_ptds),
    STREAM(cuMemcpyDtoDAsync, cuMemcpyDtoDAsync_v2, 3020, cuMemcpyDtoDAsync_v2_ptsz),
    STREAM(cuMemcpyDtoH, cuMemcpyDtoH_v2, 3020, cuMemcpyDtoH_v2_ptds),
    STREAM(cuMemcpyDtoHAsync, cuMemcpyDtoHAsync_v2, 3020, cuMemcpyDtoHAsync_v2_ptsz),
    STREAM(cuMemcpyHtoD, cuMemcpyHtoD_v2, 3020, cuMemcpyHtoD_v2_ptds),
    STREAM(cuMemcpyHtoDAsync, cuMemcpyHtoDAsync_v2, 3020, cuMemcpyHtoDAsync_v2_ptsz),
    STREAM(cuMemsetD8, cuMemsetD8_v2, 3020, cuMemsetD8_v2_ptds),
    STREAM(cuMemsetD8Async, cuMemsetD8Async, 3020, cuMemsetD8Async_ptsz),
    API(cuModuleGetFunction, 2000),
    API(cuModuleLoad, 2000),
    API(cuModuleLoadData, 2000),
    API(cuModuleLoadDataEx, 2010),
    API(cuModuleUnload, 2000),
    API(cuPointerGetAttribute, 4000),
    API(cuStreamCreate, 2000),
    API(cuStreamCreateWithPriority, 5050),
    VERSIONED(cuStreamDestroy, cuStreamDestroy_v2, 4000),
    STREAM(cuStreamGetCtx, cuStreamGetCtx, 9020, cuStreamGetCtx_ptsz),
    STREAM(cuStreamGetCtx, cuStreamGetCtx_v2, 12050, cuStreamGetCtx_v2_ptsz),
    STREAM(cuStreamGetFlags, cuStreamGetFlags, 5050, cuStreamGetFlags_ptsz),
    STREAM(cuStreamGetPriority, cuStreamGetPriority, 5050, cuStreamGetPriority_ptsz),
    STREAM(cuStreamQuery, cuStreamQuery, 2000, cuStreamQuery_ptsz),
    STREAM(cuStreamSynchronize, cuStreamSynchronize, 2000, cuStreamSynchronize_ptsz),
    STREAM(cuStreamWaitEvent, cuStreamWaitEvent, 3020, cuStreamWaitEvent_ptsz)
};

CUresult cuGetProcAddress_v2(const char *symbol, void **function, int version,
                             uint64_t flags, CUdriverProcAddressQueryResult *status)
{
    if (function)
        *function = NULL;
    if (!symbol || !function || version <= 0 ||
        (flags != CU_GET_PROC_ADDRESS_DEFAULT && flags != CU_GET_PROC_ADDRESS_LEGACY_STREAM &&
         flags != CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM))
        return CUDA_ERROR_INVALID_VALUE;

    const Entry *best = NULL;
    CUdriverProcAddressQueryResult found = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    for (size_t i = 0; i < sizeof(entries) / sizeof(entries[0]); ++i) {
        const Entry *entry = &entries[i];
        if (strcmp(symbol, entry->base) && strcmp(symbol, entry->exported))
            continue;
        found = CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT;
        if (entry->since <= version && version <= 12090 &&
            (!best || best->since < entry->since))
            best = entry;
    }
    if (best) {
        bool use_ptsz = flags == CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM && version >= 7000;
        *function = use_ptsz && best->per_thread ? best->per_thread : best->legacy;
        found = CU_GET_PROC_ADDRESS_SUCCESS;
    }
    if (status)
        *status = found;
    return CUDA_SUCCESS;
}

CUresult cuGetProcAddress(const char *symbol, void **function, int version, uint64_t flags)
{
    CUresult result = cuGetProcAddress_v2(symbol, function, version, flags, NULL);
    if (result == CUDA_SUCCESS && !*function)
        return CUDA_ERROR_NOT_FOUND;
    return result;
}
