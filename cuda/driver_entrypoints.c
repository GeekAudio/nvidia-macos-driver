#define CUDA_SUBSET_NO_V2_SOURCE_ALIASES
#include "cuda_subset.h"
#include "cupti_activity_bridge.h"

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

CUresult cuLaunchHostFunc_ptsz(CUstream stream, CUhostFn function, void *data)
{
    return cuLaunchHostFunc(per_thread(stream), function, data);
}

CUresult cuLaunchKernel_ptsz(CUfunction function, unsigned gx, unsigned gy, unsigned gz,
                            unsigned bx, unsigned by, unsigned bz, unsigned shared,
                            CUstream stream, void **parameters, void **extra)
{
    return nvk_cuda_launch_kernel_with_cbid(
        NVK_CUPTI_DRIVER_CID_CU_LAUNCH_KERNEL_PTSZ,
        function, gx, gy, gz, bx, by, bz, shared, per_thread(stream),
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

CUresult cuMemsetD16Async_ptsz(CUdeviceptr dst, unsigned short value,
                               size_t elements, CUstream stream)
{
    return cuMemsetD16Async(dst, value, elements, per_thread(stream));
}

CUresult cuMemsetD32Async_ptsz(CUdeviceptr dst, unsigned int value,
                               size_t elements, CUstream stream)
{
    return cuMemsetD32Async(dst, value, elements, per_thread(stream));
}

CUresult cuMemsetD2D8Async_ptsz(CUdeviceptr destination, size_t pitch,
                               unsigned char value, size_t width, size_t height,
                               CUstream stream)
{
    return cuMemsetD2D8Async(destination, pitch, value, width, height,
                             per_thread(stream));
}

CUresult cuMemsetD2D16Async_ptsz(CUdeviceptr destination, size_t pitch,
                                unsigned short value, size_t width, size_t height,
                                CUstream stream)
{
    return cuMemsetD2D16Async(destination, pitch, value, width, height,
                              per_thread(stream));
}

CUresult cuMemsetD2D32Async_ptsz(CUdeviceptr destination, size_t pitch,
                                unsigned int value, size_t width, size_t height,
                                CUstream stream)
{
    return cuMemsetD2D32Async(destination, pitch, value, width, height,
                              per_thread(stream));
}

CUresult cuMemAllocAsync_ptsz(CUdeviceptr *out, size_t bytes, CUstream stream)
{
    return cuMemAllocAsync(out, bytes, per_thread(stream));
}

CUresult cuMemAllocFromPoolAsync_ptsz(CUdeviceptr *out, size_t bytes, CUmemoryPool pool,
                                      CUstream stream)
{
    return cuMemAllocFromPoolAsync(out, bytes, pool, per_thread(stream));
}

CUresult cuMemFreeAsync_ptsz(CUdeviceptr pointer, CUstream stream)
{
    return cuMemFreeAsync(pointer, per_thread(stream));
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

CUresult cuStreamGetId_ptsz(CUstream stream, unsigned long long *stream_id)
{
    return cuStreamGetId(per_thread(stream), stream_id);
}

CUresult cuStreamGetDevice_ptsz(CUstream stream, CUdevice *device)
{
    return cuStreamGetDevice(per_thread(stream), device);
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

CUresult cuEventRecordWithFlags_ptsz(CUevent event, CUstream stream, unsigned int flags)
{
    return cuEventRecordWithFlags(event, per_thread(stream), flags);
}

CUresult cuStreamWaitEvent_ptsz(CUstream stream, CUevent event, unsigned flags)
{
    return cuStreamWaitEvent(per_thread(stream), event, flags);
}

CUresult cuStreamBeginCapture(CUstream stream)
{
    return cuStreamBeginCapture_v2(stream, CU_STREAM_CAPTURE_MODE_GLOBAL);
}
CUresult cuStreamBeginCapture_ptsz(CUstream stream) { return cuStreamBeginCapture(per_thread(stream)); }
CUresult cuStreamBeginCapture_v2_ptsz(CUstream stream, CUstreamCaptureMode mode)
{
    return cuStreamBeginCapture_v2(per_thread(stream), mode);
}
CUresult cuStreamBeginCaptureToGraph_ptsz(CUstream stream, CUgraph graph,
    const CUgraphNode *dependencies, const CUgraphEdgeData *dependency_data,
    size_t count, CUstreamCaptureMode mode)
{
    return cuStreamBeginCaptureToGraph(per_thread(stream), graph, dependencies,
                                       dependency_data, count, mode);
}
CUresult cuStreamEndCapture_ptsz(CUstream stream, CUgraph *graph)
{
    return cuStreamEndCapture(per_thread(stream), graph);
}
CUresult cuStreamIsCapturing_ptsz(CUstream stream, CUstreamCaptureStatus *status)
{
    return cuStreamIsCapturing(per_thread(stream), status);
}
CUresult cuStreamGetCaptureInfo(CUstream stream, CUstreamCaptureStatus *status, unsigned long long *id)
{
    return cuStreamGetCaptureInfo_v2(stream, status, id, NULL, NULL, NULL);
}
CUresult cuStreamGetCaptureInfo_ptsz(CUstream stream, CUstreamCaptureStatus *status, unsigned long long *id)
{
    return cuStreamGetCaptureInfo(per_thread(stream), status, id);
}
CUresult cuStreamGetCaptureInfo_v2_ptsz(CUstream stream, CUstreamCaptureStatus *status,
    unsigned long long *id, CUgraph *graph, const CUgraphNode **dependencies, size_t *count)
{
    return cuStreamGetCaptureInfo_v2(per_thread(stream), status, id, graph, dependencies, count);
}
CUresult cuStreamGetCaptureInfo_v3_ptsz(CUstream stream, CUstreamCaptureStatus *status,
    unsigned long long *id, CUgraph *graph, const CUgraphNode **dependencies,
    const CUgraphEdgeData **edge_data, size_t *count)
{
    return cuStreamGetCaptureInfo_v3(per_thread(stream), status, id, graph, dependencies,
                                     edge_data, count);
}
CUresult cuStreamUpdateCaptureDependencies_ptsz(CUstream stream,
    CUgraphNode *dependencies, size_t count, unsigned int flags)
{
    return cuStreamUpdateCaptureDependencies(per_thread(stream), dependencies,
                                              count, flags);
}
CUresult cuStreamUpdateCaptureDependencies_v2_ptsz(CUstream stream,
    CUgraphNode *dependencies, const CUgraphEdgeData *dependency_data,
    size_t count, unsigned int flags)
{
    return cuStreamUpdateCaptureDependencies_v2(per_thread(stream), dependencies,
                                                dependency_data, count, flags);
}

CUresult cuGraphLaunch_ptsz(CUgraphExec exec, CUstream stream)
{
    return cuGraphLaunch(exec, per_thread(stream));
}
CUresult cuGraphInstantiate_v2(CUgraphExec *exec, CUgraph graph, CUgraphNode *error_node,
                               char *log, size_t bytes)
{
    if (error_node)
        *error_node = NULL;
    if (log && bytes)
        log[0] = 0;
    return cuGraphInstantiateWithFlags(exec, graph, 0);
}
CUresult cuGraphInstantiate(CUgraphExec *exec, CUgraph graph, CUgraphNode *error_node,
                            char *log, size_t bytes)
{
    return cuGraphInstantiate_v2(exec, graph, error_node, log, bytes);
}

CUresult cuGraphExecUpdate(CUgraphExec exec, CUgraph graph, CUgraphNode *error_node,
                           CUgraphExecUpdateResult *out)
{
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    CUgraphExecUpdateResultInfo info;
    CUresult status = cuGraphExecUpdate_v2(exec, graph, &info);
    *out = info.result;
    if (error_node)
        *error_node = info.errorNode;
    return status;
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
    API(cuProfilerStart, 4000),
    API(cuProfilerStop, 4000),
    API(cuCtxGetDevice, 2000),
    API(cuCtxGetFlags, 7000),
    API(cuCtxGetId, 12000),
    API(cuCtxGetStreamPriorityRange, 5050),
    VERSIONED(cuCtxPopCurrent, cuCtxPopCurrent_v2, 4000),
    VERSIONED(cuCtxPushCurrent, cuCtxPushCurrent_v2, 4000),
    API(cuCtxSetCurrent, 4000),
    API(cuCtxSetFlags, 12010),
    API(cuCtxSynchronize, 2000),
    API(cuDeviceComputeCapability, 2000),
    API(cuDeviceGet, 2000),
    API(cuDeviceGetAttribute, 2000),
    API(cuDeviceGetByPCIBusId, 4010),
    API(cuDeviceGetDefaultMemPool, 11020),
    API(cuDeviceGetMemPool, 11020),
    API(cuDeviceSetMemPool, 11020),
    API(cuDeviceGetCount, 2000),
    API(cuDeviceGraphMemTrim, 11040),
    API(cuDeviceGetGraphMemAttribute, 11040),
    API(cuDeviceSetGraphMemAttribute, 11040),
    API(cuDeviceGetName, 2000),
    API(cuDeviceGetPCIBusId, 4010),
    API(cuDeviceGetUuid, 9020),
    VERSIONED(cuDeviceGetUuid, cuDeviceGetUuid_v2, 11040),
    API(cuDevicePrimaryCtxGetState, 7000),
    VERSIONED(cuDevicePrimaryCtxReset, cuDevicePrimaryCtxReset, 7000),
    VERSIONED(cuDevicePrimaryCtxReset, cuDevicePrimaryCtxReset_v2, 11000),
    VERSIONED(cuDevicePrimaryCtxRelease, cuDevicePrimaryCtxRelease, 7000),
    VERSIONED(cuDevicePrimaryCtxRelease, cuDevicePrimaryCtxRelease_v2, 11000),
    API(cuDevicePrimaryCtxRetain, 7000),
    VERSIONED(cuDevicePrimaryCtxSetFlags, cuDevicePrimaryCtxSetFlags, 7000),
    VERSIONED(cuDevicePrimaryCtxSetFlags, cuDevicePrimaryCtxSetFlags_v2, 11000),
    VERSIONED(cuDeviceTotalMem, cuDeviceTotalMem_v2, 3020),
    API(cuDriverGetVersion, 2020),
    API(cuEventCreate, 2000),
    VERSIONED(cuEventDestroy, cuEventDestroy_v2, 4000),
    API(cuEventElapsedTime, 2000),
    VERSIONED(cuEventElapsedTime, cuEventElapsedTime_v2, 12080),
    API(cuEventQuery, 2000),
    STREAM(cuEventRecord, cuEventRecord, 2000, cuEventRecord_ptsz),
    STREAM(cuEventRecordWithFlags, cuEventRecordWithFlags, 11010, cuEventRecordWithFlags_ptsz),
    API(cuEventSynchronize, 2000),
    API(cuFuncGetAttribute, 2020),
    API(cuFuncGetModule, 11000),
    API(cuFuncGetName, 12030),
    API(cuFuncGetParamInfo, 12040),
    API(cuFuncSetAttribute, 9000),
    API(cuGetErrorName, 6000),
    API(cuGetErrorString, 6000),
    API(cuGetExportTable, 2000),
    API(cuGetProcAddress, 11030),
    VERSIONED(cuGetProcAddress, cuGetProcAddress_v2, 12000),
    API(cuGraphAddEmptyNode, 10000),
    API(cuGraphAddMemsetNode, 10000),
    API(cuGraphAddHostNode, 10000),
    API(cuGraphHostNodeGetParams, 10000),
    API(cuGraphHostNodeSetParams, 10000),
    API(cuGraphAddEventRecordNode, 11010),
    API(cuGraphAddEventWaitNode, 11010),
    API(cuGraphEventRecordNodeGetEvent, 11010),
    API(cuGraphEventRecordNodeSetEvent, 11010),
    API(cuGraphExecEventRecordNodeSetEvent, 11010),
    API(cuGraphEventWaitNodeGetEvent, 11010),
    API(cuGraphEventWaitNodeSetEvent, 11010),
    API(cuGraphExecEventWaitNodeSetEvent, 11010),
    API(cuGraphCreate, 10000),
    API(cuGraphDestroy, 10000),
    API(cuGraphDestroyNode, 10000),
    API(cuGraphClone, 10000),
    API(cuGraphRetainUserObject, 11030),
    API(cuGraphReleaseUserObject, 11030),
    API(cuGraphNodeFindInClone, 10000),
    API(cuGraphAddChildGraphNode, 10000),
    API(cuGraphAddKernelNode, 10000),
    VERSIONED(cuGraphAddKernelNode, cuGraphAddKernelNode_v2, 12000),
    API(cuGraphKernelNodeGetParams, 10000),
    VERSIONED(cuGraphKernelNodeGetParams, cuGraphKernelNodeGetParams_v2, 12000),
    API(cuGraphKernelNodeSetParams, 10000),
    VERSIONED(cuGraphKernelNodeSetParams, cuGraphKernelNodeSetParams_v2, 12000),
    API(cuGraphChildGraphNodeGetGraph, 10000),
    API(cuGraphDebugDotPrint, 11030),
    API(cuGraphExecDestroy, 10000),
    API(cuGraphExecChildGraphNodeSetParams, 11010),
    API(cuGraphExecKernelNodeSetParams, 10010),
    API(cuGraphExecHostNodeSetParams, 10020),
    VERSIONED(cuGraphExecKernelNodeSetParams, cuGraphExecKernelNodeSetParams_v2, 12000),
    API(cuGraphExecUpdate, 10020),
    VERSIONED(cuGraphExecUpdate, cuGraphExecUpdate_v2, 12000),
    API(cuGraphAddDependencies, 10000),
    VERSIONED(cuGraphAddDependencies, cuGraphAddDependencies_v2, 12030),
    API(cuGraphGetEdges, 10000),
    VERSIONED(cuGraphGetEdges, cuGraphGetEdges_v2, 12030),
    API(cuGraphGetNodes, 10000),
    API(cuGraphGetRootNodes, 10000),
    API(cuGraphNodeGetDependencies, 10000),
    VERSIONED(cuGraphNodeGetDependencies, cuGraphNodeGetDependencies_v2, 12030),
    API(cuGraphNodeGetDependentNodes, 10000),
    VERSIONED(cuGraphNodeGetDependentNodes, cuGraphNodeGetDependentNodes_v2, 12030),
    API(cuGraphRemoveDependencies, 10000),
    VERSIONED(cuGraphRemoveDependencies, cuGraphRemoveDependencies_v2, 12030),
    API(cuGraphAddMemAllocNode, 11040),
    API(cuGraphAddMemFreeNode, 11040),
    API(cuGraphMemAllocNodeGetParams, 11040),
    API(cuGraphMemFreeNodeGetParams, 11040),
    API(cuGraphMemsetNodeGetParams, 10000),
    API(cuGraphMemsetNodeSetParams, 10000),
    API(cuGraphExecMemsetNodeSetParams, 10020),
    API(cuGraphInstantiate, 10000),
    VERSIONED(cuGraphInstantiate, cuGraphInstantiate_v2, 11000),
    VERSIONED(cuGraphInstantiate, cuGraphInstantiateWithFlags, 11040),
    STREAM(cuGraphLaunch, cuGraphLaunch, 10000, cuGraphLaunch_ptsz),
    API(cuGraphNodeGetType, 10000),
    API(cuGraphNodeSetEnabled, 11060),
    API(cuGraphNodeGetEnabled, 11060),
    API(cuGraphNodeSetParams, 12030),
    API(cuGraphKernelNodeGetAttribute, 11000),
    API(cuUserObjectCreate, 11030),
    API(cuUserObjectRetain, 11030),
    API(cuUserObjectRelease, 11030),
    API(cuInit, 2000),
    API(cuIpcGetEventHandle, 4010),
    API(cuIpcOpenEventHandle, 4010),
    API(cuKernelGetAttribute, 12000),
    API(cuKernelSetAttribute, 12000),
    API(cuKernelGetFunction, 12000),
    API(cuKernelGetLibrary, 12050),
    API(cuKernelGetName, 12030),
    API(cuKernelGetParamInfo, 12040),
    STREAM(cuLaunchHostFunc, cuLaunchHostFunc, 10000, cuLaunchHostFunc_ptsz),
    STREAM(cuLaunchKernel, cuLaunchKernel, 4000, cuLaunchKernel_ptsz),
    VERSIONED(cuLinkAddData, cuLinkAddData_v2, 6050),
    VERSIONED(cuLinkAddFile, cuLinkAddFile_v2, 6050),
    API(cuLinkComplete, 5050),
    VERSIONED(cuLinkCreate, cuLinkCreate_v2, 6050),
    API(cuLinkDestroy, 5050),
    API(cuLibraryEnumerateKernels, 12040),
    API(cuLibraryGetGlobal, 12000),
    API(cuLibraryGetKernel, 12000),
    API(cuLibraryGetKernelCount, 12040),
    API(cuLibraryGetModule, 12000),
    API(cuLibraryLoadData, 12000),
    API(cuLibraryLoadFromFile, 12000),
    API(cuLibraryUnload, 12000),
    VERSIONED(cuMemAlloc, cuMemAlloc_v2, 3020),
    VERSIONED(cuMemAllocHost, cuMemAllocHost_v2, 3020),
    VERSIONED(cuMemAllocPitch, cuMemAllocPitch_v2, 3020),
    VERSIONED(cuMemFree, cuMemFree_v2, 3020),
    STREAM(cuMemAllocAsync, cuMemAllocAsync, 11020, cuMemAllocAsync_ptsz),
    STREAM(cuMemAllocFromPoolAsync, cuMemAllocFromPoolAsync, 11020, cuMemAllocFromPoolAsync_ptsz),
    STREAM(cuMemFreeAsync, cuMemFreeAsync, 11020, cuMemFreeAsync_ptsz),
    API(cuMemAddressReserve, 10020),
    API(cuMemAddressFree, 10020),
    API(cuMemCreate, 10020),
    API(cuMemRelease, 10020),
    API(cuMemMap, 10020),
    API(cuMemUnmap, 10020),
    API(cuMemSetAccess, 10020),
    API(cuMemGetAccess, 10020),
    API(cuMemGetAllocationGranularity, 10020),
    API(cuMemGetAllocationPropertiesFromHandle, 10020),
    API(cuMemRetainAllocationHandle, 11000),
    API(cuMemPoolCreate, 11020),
    API(cuMemPoolDestroy, 11020),
    API(cuMemPoolGetAccess, 11020),
    API(cuMemPoolGetAttribute, 11020),
    API(cuMemPoolSetAccess, 11020),
    API(cuMemPoolSetAttribute, 11020),
    API(cuMemPoolTrimTo, 11020),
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
    STREAM(cuMemcpy2D, cuMemcpy2D_v2, 3020, cuMemcpy2D_v2_ptds),
    STREAM(cuMemcpy2DUnaligned, cuMemcpy2DUnaligned_v2, 3020, cuMemcpy2DUnaligned_v2_ptds),
    STREAM(cuMemcpy2DAsync, cuMemcpy2DAsync_v2, 3020, cuMemcpy2DAsync_v2_ptsz),
    STREAM(cuMemcpy3D, cuMemcpy3D_v2, 3020, cuMemcpy3D_v2_ptds),
    STREAM(cuMemcpy3DAsync, cuMemcpy3DAsync_v2, 3020, cuMemcpy3DAsync_v2_ptsz),
    STREAM(cuMemsetD8, cuMemsetD8_v2, 3020, cuMemsetD8_v2_ptds),
    API(cuMemsetD16, 2000),
    API(cuMemsetD32, 2000),
    STREAM(cuMemsetD16, cuMemsetD16_v2, 3020, cuMemsetD16_v2_ptds),
    STREAM(cuMemsetD32, cuMemsetD32_v2, 3020, cuMemsetD32_v2_ptds),
    STREAM(cuMemsetD8Async, cuMemsetD8Async, 3020, cuMemsetD8Async_ptsz),
    STREAM(cuMemsetD16Async, cuMemsetD16Async, 3020, cuMemsetD16Async_ptsz),
    STREAM(cuMemsetD32Async, cuMemsetD32Async, 3020, cuMemsetD32Async_ptsz),
    API(cuMemsetD2D8, 2000),
    STREAM(cuMemsetD2D8, cuMemsetD2D8_v2, 3020, cuMemsetD2D8_v2_ptds),
    STREAM(cuMemsetD2D8Async, cuMemsetD2D8Async, 3020, cuMemsetD2D8Async_ptsz),
    API(cuMemsetD2D16, 2000),
    STREAM(cuMemsetD2D16, cuMemsetD2D16_v2, 3020, cuMemsetD2D16_v2_ptds),
    STREAM(cuMemsetD2D16Async, cuMemsetD2D16Async, 3020, cuMemsetD2D16Async_ptsz),
    API(cuMemsetD2D32, 2000),
    STREAM(cuMemsetD2D32, cuMemsetD2D32_v2, 3020, cuMemsetD2D32_v2_ptds),
    STREAM(cuMemsetD2D32Async, cuMemsetD2D32Async, 3020, cuMemsetD2D32Async_ptsz),
    API(cuModuleGetFunction, 2000),
    API(cuModuleGetFunctionCount, 12040),
    API(cuModuleEnumerateFunctions, 12040),
    API(cuModuleGetLoadingMode, 11070),
    VERSIONED(cuModuleGetGlobal, cuModuleGetGlobal_v2, 3020),
    API(cuModuleLoad, 2000),
    API(cuModuleLoadData, 2000),
    API(cuModuleLoadDataEx, 2010),
    API(cuModuleUnload, 2000),
    API(cuPointerGetAttribute, 4000),
    STREAM(cuStreamBeginCapture, cuStreamBeginCapture, 10000, cuStreamBeginCapture_ptsz),
    STREAM(cuStreamBeginCapture, cuStreamBeginCapture_v2, 10010, cuStreamBeginCapture_v2_ptsz),
    STREAM(cuStreamBeginCaptureToGraph, cuStreamBeginCaptureToGraph, 12030,
           cuStreamBeginCaptureToGraph_ptsz),
    API(cuStreamCreate, 2000),
    API(cuStreamCreateWithPriority, 5050),
    VERSIONED(cuStreamDestroy, cuStreamDestroy_v2, 4000),
    STREAM(cuStreamEndCapture, cuStreamEndCapture, 10000, cuStreamEndCapture_ptsz),
    STREAM(cuStreamGetCaptureInfo, cuStreamGetCaptureInfo, 10010, cuStreamGetCaptureInfo_ptsz),
    STREAM(cuStreamGetCaptureInfo, cuStreamGetCaptureInfo_v2, 11030, cuStreamGetCaptureInfo_v2_ptsz),
    STREAM(cuStreamGetCaptureInfo, cuStreamGetCaptureInfo_v3, 12030, cuStreamGetCaptureInfo_v3_ptsz),
    STREAM(cuStreamGetCtx, cuStreamGetCtx, 9020, cuStreamGetCtx_ptsz),
    STREAM(cuStreamGetCtx, cuStreamGetCtx_v2, 12050, cuStreamGetCtx_v2_ptsz),
    STREAM(cuStreamGetId, cuStreamGetId, 12000, cuStreamGetId_ptsz),
    STREAM(cuStreamGetDevice, cuStreamGetDevice, 12080, cuStreamGetDevice_ptsz),
    STREAM(cuStreamGetFlags, cuStreamGetFlags, 5050, cuStreamGetFlags_ptsz),
    STREAM(cuStreamGetPriority, cuStreamGetPriority, 5050, cuStreamGetPriority_ptsz),
    STREAM(cuStreamIsCapturing, cuStreamIsCapturing, 10000, cuStreamIsCapturing_ptsz),
    STREAM(cuStreamQuery, cuStreamQuery, 2000, cuStreamQuery_ptsz),
    STREAM(cuStreamSynchronize, cuStreamSynchronize, 2000, cuStreamSynchronize_ptsz),
    STREAM(cuStreamUpdateCaptureDependencies, cuStreamUpdateCaptureDependencies, 11030,
           cuStreamUpdateCaptureDependencies_ptsz),
    STREAM(cuStreamUpdateCaptureDependencies, cuStreamUpdateCaptureDependencies_v2, 12030,
           cuStreamUpdateCaptureDependencies_v2_ptsz),
    STREAM(cuStreamWaitEvent, cuStreamWaitEvent, 3020, cuStreamWaitEvent_ptsz),
    API(cuThreadExchangeStreamCaptureMode, 10010)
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
