#include "include/cuda_runtime_api.h"

#include "cuda_subset.h"

#include <stdbool.h>
#include <string.h>

/* This runtime subset is based on the CUDA 12.9 ABI. Do not resolve a
 * requested future ABI until its exact signatures have been verified. */
enum { NVK_CUDART_ENTRYPOINT_VERSION = 12090 };

typedef enum DriverEntryPointId {
    DRIVER_ENTRY_CU_DEVICE_GET,
    DRIVER_ENTRY_CU_DEVICE_GET_PCI_BUS_ID,
    DRIVER_ENTRY_CU_DEVICE_GET_BY_PCI_BUS_ID,
    DRIVER_ENTRY_CU_FUNC_SET_ATTRIBUTE,
    DRIVER_ENTRY_CU_MEM_ALLOC_PITCH,
    DRIVER_ENTRY_CU_DEVICE_GET_UUID,
    DRIVER_ENTRY_CU_DEVICE_GET_UUID_V2,
    DRIVER_ENTRY_CU_DRIVER_GET_VERSION,
    DRIVER_ENTRY_CU_CTX_GET_CURRENT,
    DRIVER_ENTRY_CU_CTX_GET_DEVICE,
    DRIVER_ENTRY_CU_CTX_POP_CURRENT,
    DRIVER_ENTRY_CU_CTX_PUSH_CURRENT,
    DRIVER_ENTRY_CU_CTX_SET_CURRENT,
    DRIVER_ENTRY_CU_DEVICE_PRIMARY_CTX_RETAIN,
    DRIVER_ENTRY_CU_MEM_GET_INFO,
    DRIVER_ENTRY_CU_MEM_HOST_REGISTER,
    DRIVER_ENTRY_CU_MEM_HOST_UNREGISTER,
    DRIVER_ENTRY_CU_MEM_HOST_GET_DEVICE_POINTER,
    DRIVER_ENTRY_CU_STREAM_GET_CTX,
    DRIVER_ENTRY_CU_STREAM_GET_CTX_V2,
    DRIVER_ENTRY_CU_LINK_CREATE,
    DRIVER_ENTRY_CU_LINK_ADD_DATA,
    DRIVER_ENTRY_CU_LINK_ADD_FILE,
    DRIVER_ENTRY_CU_LINK_COMPLETE,
    DRIVER_ENTRY_CU_LINK_DESTROY
} DriverEntryPointId;

/* POSIX platforms used by this project represent function and object pointers
 * with the same size. Keeping the function pointer types in this union avoids
 * guessing a callable signature when returning an entry point. */
typedef union DriverEntryPointAddress {
    void *object;
    CUresult (*device_get)(CUdevice *, int);
    CUresult (*device_get_uuid)(CUuuid *, CUdevice);
    CUresult (*func_set_attribute)(CUfunction, CUfunction_attribute, int);
    CUresult (*pci_get_id)(char *, int, CUdevice);
    CUresult (*pci_get_device)(CUdevice *, const char *);
    CUresult (*mem_alloc_pitch)(CUdeviceptr *, size_t *, size_t, size_t, unsigned int);
    CUresult (*driver_get_version)(int *);
    CUresult (*ctx_get_current)(CUcontext *);
    CUresult (*ctx_get_device)(CUdevice *);
    CUresult (*ctx_pop_current)(CUcontext *);
    CUresult (*ctx_push_current)(CUcontext);
    CUresult (*ctx_set_current)(CUcontext);
    CUresult (*device_primary_ctx_retain)(CUcontext *, CUdevice);
    CUresult (*mem_get_info)(size_t *, size_t *);
    CUresult (*mem_host_register)(void *, size_t, unsigned int);
    CUresult (*mem_host_unregister)(void *);
    CUresult (*mem_host_get_device_pointer)(CUdeviceptr *, void *, unsigned int);
    CUresult (*stream_get_ctx)(CUstream, CUcontext *);
    CUresult (*stream_get_ctx_v2)(CUstream, CUcontext *, CUgreenCtx *);
    CUresult (*link_create)(unsigned int, CUjit_option *, void **, CUlinkState *);
    CUresult (*link_add_data)(CUlinkState, CUjitInputType, void *, size_t,
                              const char *, unsigned int, CUjit_option *, void **);
    CUresult (*link_add_file)(CUlinkState, CUjitInputType, const char *,
                              unsigned int, CUjit_option *, void **);
    CUresult (*link_complete)(CUlinkState, void **, size_t *);
    CUresult (*link_destroy)(CUlinkState);
} DriverEntryPointAddress;

_Static_assert(sizeof(DriverEntryPointAddress) == sizeof(void *),
               "Driver function pointers must match the platform pointer ABI");

static bool valid_entrypoint_flags(unsigned long long flags)
{
    return flags == cudaEnableDefault ||
           flags == cudaEnableLegacyStream ||
           flags == cudaEnablePerThreadDefaultStream;
}

static bool lookup_driver_entrypoint(const char *symbol,
                                     DriverEntryPointId *entrypoint,
                                     unsigned int *introduced_version)
{
    if (strcmp(symbol, "cuDeviceGet") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_DEVICE_GET;
        *introduced_version = 2000;
    } else if (strcmp(symbol, "cuDeviceGetPCIBusId") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_DEVICE_GET_PCI_BUS_ID;
        *introduced_version = 4010;
    } else if (strcmp(symbol, "cuDeviceGetByPCIBusId") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_DEVICE_GET_BY_PCI_BUS_ID;
        *introduced_version = 4010;
    } else if (strcmp(symbol, "cuFuncSetAttribute") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_FUNC_SET_ATTRIBUTE;
        *introduced_version = 9000;
    } else if (strcmp(symbol, "cuMemAllocPitch") == 0) {
        /* The earlier entry point uses 32-bit sizes and device pointers. */
        *entrypoint = DRIVER_ENTRY_CU_MEM_ALLOC_PITCH;
        *introduced_version = 3020;
    } else if (strcmp(symbol, "cuDeviceGetUuid") == 0) {
        /* cudaTypedefs.h declares the base entrypoint at 9.2 and a newer
         * same-signature UUID entrypoint at 11.4. */
        *entrypoint = DRIVER_ENTRY_CU_DEVICE_GET_UUID;
        *introduced_version = 9020;
    } else if (strcmp(symbol, "cuDeviceGetUuid_v2") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_DEVICE_GET_UUID_V2;
        *introduced_version = 11040;
    } else if (strcmp(symbol, "cuDriverGetVersion") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_DRIVER_GET_VERSION;
        *introduced_version = 2020;
    } else if (strcmp(symbol, "cuCtxGetCurrent") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_CTX_GET_CURRENT;
        *introduced_version = 4000;
    } else if (strcmp(symbol, "cuCtxGetDevice") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_CTX_GET_DEVICE;
        *introduced_version = 2000;
    } else if (strcmp(symbol, "cuCtxPopCurrent") == 0 ||
               strcmp(symbol, "cuCtxPopCurrent_v2") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_CTX_POP_CURRENT;
        *introduced_version = 4000;
    } else if (strcmp(symbol, "cuCtxPushCurrent") == 0 ||
               strcmp(symbol, "cuCtxPushCurrent_v2") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_CTX_PUSH_CURRENT;
        *introduced_version = 4000;
    } else if (strcmp(symbol, "cuCtxSetCurrent") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_CTX_SET_CURRENT;
        *introduced_version = 4000;
    } else if (strcmp(symbol, "cuDevicePrimaryCtxRetain") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_DEVICE_PRIMARY_CTX_RETAIN;
        *introduced_version = 7000;
    } else if (strcmp(symbol, "cuMemGetInfo") == 0 ||
               strcmp(symbol, "cuMemGetInfo_v2") == 0) {
        /* The public PFN_cuMemGetInfo_v3020 ABI uses size_t outputs. */
        *entrypoint = DRIVER_ENTRY_CU_MEM_GET_INFO;
        *introduced_version = 3020;
    } else if (strcmp(symbol, "cuMemHostRegister") == 0 ||
               strcmp(symbol, "cuMemHostRegister_v2") == 0) {
        /* CUDA 6.5 introduced the current v2 host-registration ABI. */
        *entrypoint = DRIVER_ENTRY_CU_MEM_HOST_REGISTER;
        *introduced_version = 6050;
    } else if (strcmp(symbol, "cuMemHostUnregister") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_MEM_HOST_UNREGISTER;
        *introduced_version = 4000;
    } else if (strcmp(symbol, "cuMemHostGetDevicePointer") == 0 ||
               strcmp(symbol, "cuMemHostGetDevicePointer_v2") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_MEM_HOST_GET_DEVICE_POINTER;
        *introduced_version = 3020;
    } else if (strcmp(symbol, "cuStreamGetCtx") == 0) {
        /* CUDA 12.5 introduced the three-argument cuStreamGetCtx_v2 ABI. */
        *entrypoint = DRIVER_ENTRY_CU_STREAM_GET_CTX;
        *introduced_version = 9020;
    } else if (strcmp(symbol, "cuStreamGetCtx_v2") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_STREAM_GET_CTX_V2;
        *introduced_version = 12050;
    } else if (strcmp(symbol, "cuLinkCreate") == 0 ||
               strcmp(symbol, "cuLinkCreate_v2") == 0) {
        /* Resolve only the ABI exposed by current CUDA 6.5+ headers. Older
         * internal typedefs alone do not establish historical availability. */
        *entrypoint = DRIVER_ENTRY_CU_LINK_CREATE;
        *introduced_version = 6050;
    } else if (strcmp(symbol, "cuLinkAddData") == 0 ||
               strcmp(symbol, "cuLinkAddData_v2") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_LINK_ADD_DATA;
        *introduced_version = 6050;
    } else if (strcmp(symbol, "cuLinkAddFile") == 0 ||
               strcmp(symbol, "cuLinkAddFile_v2") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_LINK_ADD_FILE;
        *introduced_version = 6050;
    } else if (strcmp(symbol, "cuLinkComplete") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_LINK_COMPLETE;
        *introduced_version = 5050;
    } else if (strcmp(symbol, "cuLinkDestroy") == 0) {
        *entrypoint = DRIVER_ENTRY_CU_LINK_DESTROY;
        *introduced_version = 5050;
    } else {
        return false;
    }
    return true;
}

static void *driver_entrypoint_address(DriverEntryPointId entrypoint,
                                      unsigned int cuda_version)
{
    DriverEntryPointAddress address = { .object = NULL };

    switch (entrypoint) {
    case DRIVER_ENTRY_CU_DEVICE_GET:
        address.device_get = cuDeviceGet;
        break;
    case DRIVER_ENTRY_CU_DEVICE_GET_PCI_BUS_ID:
        address.pci_get_id = cuDeviceGetPCIBusId;
        break;
    case DRIVER_ENTRY_CU_DEVICE_GET_BY_PCI_BUS_ID:
        address.pci_get_device = cuDeviceGetByPCIBusId;
        break;
    case DRIVER_ENTRY_CU_FUNC_SET_ATTRIBUTE:
        address.func_set_attribute = cuFuncSetAttribute;
        break;
    case DRIVER_ENTRY_CU_MEM_ALLOC_PITCH:
        address.mem_alloc_pitch = cuMemAllocPitch_v2;
        break;
    case DRIVER_ENTRY_CU_DEVICE_GET_UUID:
        address.device_get_uuid = cuda_version >= 11040
                                      ? cuDeviceGetUuid_v2
                                      : cuDeviceGetUuid;
        break;
    case DRIVER_ENTRY_CU_DEVICE_GET_UUID_V2:
        address.device_get_uuid = cuDeviceGetUuid_v2;
        break;
    case DRIVER_ENTRY_CU_DRIVER_GET_VERSION:
        address.driver_get_version = cuDriverGetVersion;
        break;
    case DRIVER_ENTRY_CU_CTX_GET_CURRENT:
        address.ctx_get_current = cuCtxGetCurrent;
        break;
    case DRIVER_ENTRY_CU_CTX_GET_DEVICE:
        address.ctx_get_device = cuCtxGetDevice;
        break;
    case DRIVER_ENTRY_CU_CTX_POP_CURRENT:
        address.ctx_pop_current = cuCtxPopCurrent_v2;
        break;
    case DRIVER_ENTRY_CU_CTX_PUSH_CURRENT:
        address.ctx_push_current = cuCtxPushCurrent_v2;
        break;
    case DRIVER_ENTRY_CU_CTX_SET_CURRENT:
        address.ctx_set_current = cuCtxSetCurrent;
        break;
    case DRIVER_ENTRY_CU_DEVICE_PRIMARY_CTX_RETAIN:
        address.device_primary_ctx_retain = cuDevicePrimaryCtxRetain;
        break;
    case DRIVER_ENTRY_CU_MEM_GET_INFO:
        address.mem_get_info = cuMemGetInfo_v2;
        break;
    case DRIVER_ENTRY_CU_MEM_HOST_REGISTER:
        address.mem_host_register = cuMemHostRegister_v2;
        break;
    case DRIVER_ENTRY_CU_MEM_HOST_UNREGISTER:
        address.mem_host_unregister = cuMemHostUnregister;
        break;
    case DRIVER_ENTRY_CU_MEM_HOST_GET_DEVICE_POINTER:
        address.mem_host_get_device_pointer = cuMemHostGetDevicePointer_v2;
        break;
    case DRIVER_ENTRY_CU_STREAM_GET_CTX:
        if (cuda_version >= 12050)
            address.stream_get_ctx_v2 = cuStreamGetCtx_v2;
        else
            address.stream_get_ctx = cuStreamGetCtx;
        break;
    case DRIVER_ENTRY_CU_STREAM_GET_CTX_V2:
        address.stream_get_ctx_v2 = cuStreamGetCtx_v2;
        break;
    case DRIVER_ENTRY_CU_LINK_CREATE:
        address.link_create = cuLinkCreate_v2;
        break;
    case DRIVER_ENTRY_CU_LINK_ADD_DATA:
        address.link_add_data = cuLinkAddData_v2;
        break;
    case DRIVER_ENTRY_CU_LINK_ADD_FILE:
        address.link_add_file = cuLinkAddFile_v2;
        break;
    case DRIVER_ENTRY_CU_LINK_COMPLETE:
        address.link_complete = cuLinkComplete;
        break;
    case DRIVER_ENTRY_CU_LINK_DESTROY:
        address.link_destroy = cuLinkDestroy;
        break;
    }
    return address.object;
}

cudaError_t CUDARTAPI cudaGetDriverEntryPointByVersion(
    const char *symbol,
    void **funcPtr,
    unsigned int cudaVersion,
    unsigned long long flags,
    enum cudaDriverEntryPointQueryResult *driverStatus)
{
    DriverEntryPointId entrypoint;
    unsigned int introduced_version;

    if (funcPtr)
        *funcPtr = NULL;
    if (!symbol || !funcPtr || cudaVersion == 0 ||
        !valid_entrypoint_flags(flags))
        return cudaErrorInvalidValue;

    if (!lookup_driver_entrypoint(symbol, &entrypoint, &introduced_version)) {
        if (driverStatus)
            *driverStatus = cudaDriverEntryPointSymbolNotFound;
        return cudaSuccess;
    }

    if (cudaVersion < introduced_version ||
        cudaVersion > NVK_CUDART_ENTRYPOINT_VERSION) {
        if (driverStatus)
            *driverStatus = cudaDriverEntryPointVersionNotSufficent;
        return cudaSuccess;
    }

    *funcPtr = driver_entrypoint_address(entrypoint, cudaVersion);
    if (!*funcPtr) {
        if (driverStatus)
            *driverStatus = cudaDriverEntryPointSymbolNotFound;
        return cudaSuccess;
    }

    if (driverStatus)
        *driverStatus = cudaDriverEntryPointSuccess;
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

/* CUDA's public header redirects these names when the caller requests
 * per-thread default-stream semantics. The subset treats the special stream
 * handles equivalently, so the same validated resolver serves both modes. */
cudaError_t CUDARTAPI cudaGetDriverEntryPointByVersion_ptsz(
    const char *symbol,
    void **funcPtr,
    unsigned int cudaVersion,
    unsigned long long flags,
    enum cudaDriverEntryPointQueryResult *driverStatus)
{
    return cudaGetDriverEntryPointByVersion(symbol, funcPtr, cudaVersion,
                                             flags, driverStatus);
}

cudaError_t CUDARTAPI cudaGetDriverEntryPoint_ptsz(
    const char *symbol,
    void **funcPtr,
    unsigned long long flags,
    enum cudaDriverEntryPointQueryResult *driverStatus)
{
    return cudaGetDriverEntryPoint(symbol, funcPtr, flags, driverStatus);
}
