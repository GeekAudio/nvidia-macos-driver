#ifndef NVK_CUDA_RUNTIME_API_H
#define NVK_CUDA_RUNTIME_API_H

/* Experimental subset of NVIDIA's CUDA Runtime API. This header intentionally
 * does not define CUDART_VERSION: the implementation is a small ABI subset,
 * not an NVIDIA CUDA release. */
#include <stddef.h>

#if defined(__has_include)
#if __has_include(<vector_types.h>)
#include <vector_types.h>
#endif
#endif

#ifndef __VECTOR_TYPES_H__
#define __VECTOR_TYPES_H__
typedef struct uint3 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
} uint3;

typedef struct dim3 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
#ifdef __cplusplus
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
    constexpr dim3(uint3 value) : x(value.x), y(value.y), z(value.z) {}
    constexpr operator uint3() const { return uint3{x, y, z}; }
#endif
} dim3;
#endif

#if defined(_WIN32)
#define CUDARTAPI __stdcall
#define CUDART_CB __stdcall
#else
#define CUDARTAPI
#define CUDART_CB
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum cudaError {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorInvalidConfiguration = 9,
    cudaErrorInvalidPitchValue = 12,
    cudaErrorInvalidSymbol = 13,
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
    cudaErrorIllegalState = 401,
    cudaErrorLossyQuery = 402,
    cudaErrorPeerAccessAlreadyEnabled = 704,
    cudaErrorPeerAccessNotEnabled = 705,
    cudaErrorContextIsDestroyed = 709,
    cudaErrorDeviceUninitialized = 201,
    cudaErrorInvalidKernelImage = 200,
    cudaErrorNoKernelImageForDevice = 209,
    cudaErrorInvalidPtx = 218,
    cudaErrorJitCompilerNotFound = 221,
    cudaErrorUnsupportedPtxVersion = 222,
    cudaErrorFileNotFound = 301,
    cudaErrorOperatingSystem = 304,
    cudaErrorSymbolNotFound = 500,
    cudaErrorUnknown = 999,
    cudaErrorHostMemoryAlreadyRegistered = 712,
    cudaErrorHostMemoryNotRegistered = 713,
    cudaErrorNotPermitted = 800,
    cudaErrorNotSupported = 801,
    cudaErrorStreamCaptureUnsupported = 900,
    cudaErrorStreamCaptureInvalidated = 901,
    cudaErrorStreamCaptureMerge = 902,
    cudaErrorStreamCaptureUnmatched = 903,
    cudaErrorStreamCaptureUnjoined = 904,
    cudaErrorStreamCaptureIsolation = 905,
    cudaErrorStreamCaptureImplicit = 906,
    cudaErrorCapturedEvent = 907,
    cudaErrorStreamCaptureWrongThread = 908,
    cudaErrorGraphExecUpdateFailure = 910
} cudaError_t;

/* CUDA Driver entry-point query flags and results (CUDA Runtime 12.9 ABI). */
enum cudaGetDriverEntryPointFlags {
    cudaEnableDefault = 0x0,
    cudaEnableLegacyStream = 0x1,
    cudaEnablePerThreadDefaultStream = 0x2
};

enum cudaDriverEntryPointQueryResult {
    cudaDriverEntryPointSuccess = 0,
    cudaDriverEntryPointSymbolNotFound = 1,
    cudaDriverEntryPointVersionNotSufficent = 2
};

#if defined(__cplusplus)
static_assert(cudaErrorNotReady == 600, "CUDA Runtime cudaErrorNotReady ABI");
static_assert(cudaErrorInvalidConfiguration == 9,
              "CUDA Runtime cudaErrorInvalidConfiguration ABI");
static_assert(cudaErrorInvalidSymbol == 13,
              "CUDA Runtime cudaErrorInvalidSymbol ABI");
static_assert(cudaErrorPeerAccessAlreadyEnabled == 704 &&
              cudaErrorPeerAccessNotEnabled == 705,
              "CUDA Runtime peer access error ABI");
static_assert(cudaErrorContextIsDestroyed == 709,
              "CUDA Runtime context-destroyed error ABI");
static_assert(cudaErrorLossyQuery == 402,
              "CUDA Runtime cudaErrorLossyQuery ABI");
static_assert(cudaErrorNoKernelImageForDevice == 209 &&
              cudaErrorFileNotFound == 301 &&
              cudaErrorSymbolNotFound == 500 &&
              cudaErrorNotPermitted == 800,
              "CUDA Runtime library/kernel error ABI");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(cudaErrorNotReady == 600, "CUDA Runtime cudaErrorNotReady ABI");
_Static_assert(cudaErrorInvalidConfiguration == 9,
               "CUDA Runtime cudaErrorInvalidConfiguration ABI");
_Static_assert(cudaErrorInvalidSymbol == 13,
               "CUDA Runtime cudaErrorInvalidSymbol ABI");
_Static_assert(cudaErrorPeerAccessAlreadyEnabled == 704 &&
               cudaErrorPeerAccessNotEnabled == 705,
               "CUDA Runtime peer access error ABI");
_Static_assert(cudaErrorContextIsDestroyed == 709,
               "CUDA Runtime context-destroyed error ABI");
_Static_assert(cudaErrorLossyQuery == 402,
               "CUDA Runtime cudaErrorLossyQuery ABI");
_Static_assert(cudaErrorNoKernelImageForDevice == 209 &&
               cudaErrorFileNotFound == 301 &&
               cudaErrorSymbolNotFound == 500 &&
               cudaErrorNotPermitted == 800,
               "CUDA Runtime library/kernel error ABI");
#endif

typedef enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4
} cudaMemcpyKind;

/* CUDA Runtime 3D linear-memory copy parameter ABI. */
typedef struct cudaArray *cudaArray_t;
typedef const struct cudaArray *cudaArray_const_t;

struct cudaPitchedPtr {
    void *ptr;
    size_t pitch;
    size_t xsize;
    size_t ysize;
};

struct cudaExtent {
    size_t width;
    size_t height;
    size_t depth;
};

struct cudaPos {
    size_t x;
    size_t y;
    size_t z;
};

struct cudaMemcpy3DParms {
    cudaArray_t srcArray;
    struct cudaPos srcPos;
    struct cudaPitchedPtr srcPtr;
    cudaArray_t dstArray;
    struct cudaPos dstPos;
    struct cudaPitchedPtr dstPtr;
    struct cudaExtent extent;
    cudaMemcpyKind kind;
};

static inline struct cudaPitchedPtr make_cudaPitchedPtr(void *pointer,
                                                        size_t pitch,
                                                        size_t xsize,
                                                        size_t ysize)
{
    struct cudaPitchedPtr result = { pointer, pitch, xsize, ysize };
    return result;
}

static inline struct cudaExtent make_cudaExtent(size_t width,
                                                size_t height,
                                                size_t depth)
{
    struct cudaExtent result = { width, height, depth };
    return result;
}

static inline struct cudaPos make_cudaPos(size_t x, size_t y, size_t z)
{
    struct cudaPos result = { x, y, z };
    return result;
}

#define cudaDeviceScheduleAuto         0x00
#define cudaDeviceScheduleSpin         0x01
#define cudaDeviceScheduleYield        0x02
#define cudaDeviceScheduleBlockingSync 0x04
#define cudaDeviceBlockingSync         0x04
#define cudaDeviceScheduleMask         0x07
#define cudaDeviceMapHost              0x08
#define cudaDeviceLmemResizeToMax      0x10
#define cudaDeviceSyncMemops           0x80
#define cudaDeviceMask                 0xff
#define cudaInitDeviceFlagsAreValid    0x01
#define cudaHostRegisterDefault        0x00
#define cudaHostRegisterPortable       0x01
#define cudaHostRegisterMapped         0x02
#define cudaHostRegisterIoMemory       0x04
#define cudaHostRegisterReadOnly       0x08

#define cudaHostAllocDefault 0x00
#define cudaHostAllocPortable 0x01
#define cudaHostAllocMapped 0x02
#define cudaHostAllocWriteCombined 0x04
#define cudaMemAttachGlobal 0x01
#define cudaMemAttachHost 0x02
#define cudaMemAttachSingle 0x04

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
    cudaDevAttrMaxPitch = 11,
    cudaDevAttrMultiProcessorCount = 16,
    cudaDevAttrKernelExecTimeout = 17,
    cudaDevAttrStreamPrioritiesSupported = 78,
    cudaDevAttrManagedMemory = 83,
    cudaDevAttrMemoryPoolsSupported = 115,
    cudaDevAttrMemoryPoolSupportedHandleTypes = 119,
    cudaDevAttrIpcEventSupport = 125,
    cudaDevAttrHostNumaMemoryPoolsSupported = 142,
    cudaDevAttrPciBusId = 33,
    cudaDevAttrPciDeviceId = 34,
    cudaDevAttrTccDriver = 35,
    cudaDevAttrUnifiedAddressing = 41,
    cudaDevAttrPciDomainId = 50,
    cudaDevAttrMaxSharedMemoryPerMultiprocessor = 81,
    cudaDevAttrComputeCapabilityMajor = 75,
    cudaDevAttrComputeCapabilityMinor = 76,
    cudaDevAttrSingleToDoublePrecisionPerfRatio = 87,
    cudaDevAttrCooperativeLaunch = 95,
    cudaDevAttrMaxSharedMemoryPerBlockOptin = 97
} cudaDeviceAttr;

/* CUDA Runtime 12.9 x86_64 ABI. Fields whose values cannot be established by
 * this NVK implementation are returned as zero by cudaGetDeviceProperties_v2.
 * The reserved tail is part of the binary layout. */
#ifndef CU_UUID_HAS_BEEN_DEFINED
#define CU_UUID_HAS_BEEN_DEFINED
typedef struct CUuuid_st {
    char bytes[16];
} CUuuid;
#endif
typedef struct CUuuid_st cudaUUID_t;

typedef struct cudaDeviceProp {
    char name[256];
    cudaUUID_t uuid;
    char luid[8];
    unsigned int luidDeviceNodeMask;
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int regsPerBlock;
    int warpSize;
    size_t memPitch;
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
    int clockRate;
    size_t totalConstMem;
    int major;
    int minor;
    size_t textureAlignment;
    size_t texturePitchAlignment;
    int deviceOverlap;
    int multiProcessorCount;
    int kernelExecTimeoutEnabled;
    int integrated;
    int canMapHostMemory;
    int computeMode;
    int maxTexture1D;
    int maxTexture1DMipmap;
    int maxTexture1DLinear;
    int maxTexture2D[2];
    int maxTexture2DMipmap[2];
    int maxTexture2DLinear[3];
    int maxTexture2DGather[2];
    int maxTexture3D[3];
    int maxTexture3DAlt[3];
    int maxTextureCubemap;
    int maxTexture1DLayered[2];
    int maxTexture2DLayered[3];
    int maxTextureCubemapLayered[2];
    int maxSurface1D;
    int maxSurface2D[2];
    int maxSurface3D[3];
    int maxSurface1DLayered[2];
    int maxSurface2DLayered[3];
    int maxSurfaceCubemap;
    int maxSurfaceCubemapLayered[2];
    size_t surfaceAlignment;
    int concurrentKernels;
    int ECCEnabled;
    int pciBusID;
    int pciDeviceID;
    int pciDomainID;
    int tccDriver;
    int asyncEngineCount;
    int unifiedAddressing;
    int memoryClockRate;
    int memoryBusWidth;
    int l2CacheSize;
    int persistingL2CacheMaxSize;
    int maxThreadsPerMultiProcessor;
    int streamPrioritiesSupported;
    int globalL1CacheSupported;
    int localL1CacheSupported;
    size_t sharedMemPerMultiprocessor;
    int regsPerMultiprocessor;
    int managedMemory;
    int isMultiGpuBoard;
    int multiGpuBoardGroupID;
    int hostNativeAtomicSupported;
    int singleToDoublePrecisionPerfRatio;
    int pageableMemoryAccess;
    int concurrentManagedAccess;
    int computePreemptionSupported;
    int canUseHostPointerForRegisteredMem;
    int cooperativeLaunch;
    int cooperativeMultiDeviceLaunch;
    size_t sharedMemPerBlockOptin;
    int pageableMemoryAccessUsesHostPageTables;
    int directManagedMemAccessFromHost;
    int maxBlocksPerMultiProcessor;
    int accessPolicyMaxWindowSize;
    size_t reservedSharedMemPerBlock;
    int hostRegisterSupported;
    int sparseCudaArraySupported;
    int hostRegisterReadOnlySupported;
    int timelineSemaphoreInteropSupported;
    int memoryPoolsSupported;
    int gpuDirectRDMASupported;
    unsigned int gpuDirectRDMAFlushWritesOptions;
    int gpuDirectRDMAWritesOrdering;
    unsigned int memoryPoolSupportedHandleTypes;
    int deferredMappingCudaArraySupported;
    int ipcEventSupported;
    int clusterLaunch;
    int unifiedFunctionPointers;
    int reserved[63];
} cudaDeviceProp;

#if defined(__cplusplus)
static_assert(sizeof(cudaDeviceProp) == 1032, "CUDA 12.9 device properties ABI");
static_assert(alignof(cudaDeviceProp) == 8, "CUDA 12.9 device properties alignment");
static_assert(offsetof(cudaDeviceProp, totalGlobalMem) == 288,
              "CUDA 12.9 device properties field offset");
static_assert(offsetof(cudaDeviceProp, maxThreadsPerBlock) == 320,
              "CUDA 12.9 device properties field offset");
static_assert(offsetof(cudaDeviceProp, reserved) == 780,
              "CUDA 12.9 reserved fields offset");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(cudaDeviceProp) == 1032, "CUDA 12.9 device properties ABI");
_Static_assert(_Alignof(cudaDeviceProp) == 8, "CUDA 12.9 device properties alignment");
_Static_assert(offsetof(cudaDeviceProp, totalGlobalMem) == 288,
               "CUDA 12.9 device properties field offset");
_Static_assert(offsetof(cudaDeviceProp, maxThreadsPerBlock) == 320,
               "CUDA 12.9 device properties field offset");
_Static_assert(offsetof(cudaDeviceProp, reserved) == 780,
               "CUDA 12.9 reserved fields offset");
#endif

/* CUDA 12.9 public function attributes on x86_64. */
struct cudaFuncAttributes {
    size_t sharedSizeBytes;
    size_t constSizeBytes;
    size_t localSizeBytes;
    int maxThreadsPerBlock;
    int numRegs;
    int ptxVersion;
    int binaryVersion;
    int cacheModeCA;
    int maxDynamicSharedSizeBytes;
    int preferredShmemCarveout;
    int clusterDimMustBeSet;
    int requiredClusterWidth;
    int requiredClusterHeight;
    int requiredClusterDepth;
    int clusterSchedulingPolicyPreference;
    int nonPortableClusterSizeAllowed;
    int reserved[16];
};
enum cudaFuncAttribute {
    cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
    cudaFuncAttributePreferredSharedMemoryCarveout = 9,
    cudaFuncAttributeClusterDimMustBeSet = 10,
    cudaFuncAttributeRequiredClusterWidth = 11,
    cudaFuncAttributeRequiredClusterHeight = 12,
    cudaFuncAttributeRequiredClusterDepth = 13,
    cudaFuncAttributeNonPortableClusterSizeAllowed = 14,
    cudaFuncAttributeClusterSchedulingPolicyPreference = 15,
    cudaFuncAttributeMax = 16
};
#ifndef cudaOccupancyDefault
#define cudaOccupancyDefault 0x00
#endif
#ifndef cudaOccupancyDisableCachingOverride
#define cudaOccupancyDisableCachingOverride 0x01
#endif
cudaError_t CUDARTAPI cudaFuncSetAttribute(const void *function,
                                          enum cudaFuncAttribute attribute, int value);
cudaError_t CUDARTAPI cudaFuncGetAttributes(struct cudaFuncAttributes *attributes,
                                           const void *function);
cudaError_t CUDARTAPI cudaFuncGetName(const char **name, const void *function);
cudaError_t CUDARTAPI cudaFuncGetParamInfo(const void *function,
                                           size_t paramIndex,
                                           size_t *paramOffset,
                                           size_t *paramSize);
cudaError_t CUDARTAPI cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    int *numBlocks, const void *function, int blockSize,
    size_t dynamicSharedMemoryBytes);
cudaError_t CUDARTAPI cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *numBlocks, const void *function, int blockSize,
    size_t dynamicSharedMemoryBytes, unsigned int flags);

/* Streams and events are opaque CUDA Runtime handles. */
typedef struct CUstream_st *cudaStream_t;
#define cudaStreamLegacy ((cudaStream_t)0x1)
#define cudaStreamPerThread ((cudaStream_t)0x2)
typedef struct CUevent_st *cudaEvent_t;
typedef struct CUmemoryPool_st *cudaMemPool_t;

/* CUDA Runtime 12.9 handles and option enums used by the library API. */
typedef struct CUkern_st *cudaKernel_t;
typedef struct CUlib_st *cudaLibrary_t;

enum cudaJitOption {
    cudaJitMaxRegisters = 0,
    cudaJitThreadsPerBlock = 1,
    cudaJitWallTime = 2,
    cudaJitInfoLogBuffer = 3,
    cudaJitInfoLogBufferSizeBytes = 4,
    cudaJitErrorLogBuffer = 5,
    cudaJitErrorLogBufferSizeBytes = 6,
    cudaJitOptimizationLevel = 7,
    cudaJitFallbackStrategy = 10,
    cudaJitGenerateDebugInfo = 11,
    cudaJitLogVerbose = 12,
    cudaJitGenerateLineInfo = 13,
    cudaJitCacheMode = 14,
    cudaJitPositionIndependentCode = 30,
    cudaJitMinCtaPerSm = 31,
    cudaJitMaxThreadsPerBlock = 32,
    cudaJitOverrideDirectiveValues = 33
};

enum cudaLibraryOption {
    cudaLibraryHostUniversalFunctionAndDataTable = 0,
    cudaLibraryBinaryIsPreserved = 1
};

enum cudaMemAllocationType {
    cudaMemAllocationTypeInvalid = 0,
    cudaMemAllocationTypePinned = 1,
    cudaMemAllocationTypeMax = 0x7fffffff
};
enum cudaMemAllocationHandleType {
    cudaMemHandleTypeNone = 0,
    cudaMemHandleTypePosixFileDescriptor = 1,
    cudaMemHandleTypeWin32 = 2,
    cudaMemHandleTypeWin32Kmt = 4,
    cudaMemHandleTypeFabric = 8
};
enum cudaMemLocationType {
    cudaMemLocationTypeInvalid = 0,
    cudaMemLocationTypeDevice = 1,
    cudaMemLocationTypeHost = 2,
    cudaMemLocationTypeHostNuma = 3,
    cudaMemLocationTypeHostNumaCurrent = 4
};
enum cudaMemAccessFlags {
    cudaMemAccessFlagsProtNone = 0,
    cudaMemAccessFlagsProtRead = 1,
    cudaMemAccessFlagsProtReadWrite = 3
};
enum cudaMemPoolAttr {
    cudaMemPoolReuseFollowEventDependencies = 1,
    cudaMemPoolReuseAllowOpportunistic = 2,
    cudaMemPoolReuseAllowInternalDependencies = 3,
    cudaMemPoolAttrReleaseThreshold = 4,
    cudaMemPoolAttrReservedMemCurrent = 5,
    cudaMemPoolAttrReservedMemHigh = 6,
    cudaMemPoolAttrUsedMemCurrent = 7,
    cudaMemPoolAttrUsedMemHigh = 8,
};
struct cudaMemLocation {
    enum cudaMemLocationType type;
    int id;
};
struct cudaMemAccessDesc {
    struct cudaMemLocation location;
    enum cudaMemAccessFlags flags;
};
struct cudaMemPoolProps {
    enum cudaMemAllocationType allocType;
    enum cudaMemAllocationHandleType handleTypes;
    struct cudaMemLocation location;
    void *win32SecurityAttributes;
    size_t maxSize;
    unsigned short usage;
    unsigned char reserved[54];
};

typedef struct CUgraph_st *cudaGraph_t;
typedef struct CUgraphExec_st *cudaGraphExec_t;
typedef struct CUuserObject_st *cudaUserObject_t;
typedef void (CUDART_CB *cudaHostFn_t)(void *userData);

struct cudaHostNodeParams {
    cudaHostFn_t fn;
    void *userData;
};

struct cudaHostNodeParamsV2 {
    cudaHostFn_t fn;
    void *userData;
};

typedef struct cudaIpcEventHandle_st {
    char reserved[64];
} cudaIpcEventHandle_t;

enum cudaUserObjectFlags {
    cudaUserObjectNoDestructorSync = 0x1
};

enum cudaUserObjectRetainFlags {
    cudaGraphUserObjectMove = 0x1
};

struct cudaKernelNodeParams {
    void *func;
    dim3 gridDim;
    dim3 blockDim;
    unsigned int sharedMemBytes;
    void **kernelParams;
    void **extra;
};

enum cudaGraphExecUpdateResult {
    cudaGraphExecUpdateSuccess = 0,
    cudaGraphExecUpdateError = 1,
    cudaGraphExecUpdateErrorTopologyChanged = 2,
    cudaGraphExecUpdateErrorNodeTypeChanged = 3,
    cudaGraphExecUpdateErrorFunctionChanged = 4,
    cudaGraphExecUpdateErrorParametersChanged = 5,
    cudaGraphExecUpdateErrorNotSupported = 6,
    cudaGraphExecUpdateErrorUnsupportedFunctionChange = 7,
    cudaGraphExecUpdateErrorAttributesChanged = 8
};

typedef struct cudaGraphEdgeData {
    unsigned char from_port, to_port, type;
    unsigned char reserved[5];
} cudaGraphEdgeData;

typedef enum cudaGraphNodeType {
    cudaGraphNodeTypeKernel = 0,
    cudaGraphNodeTypeMemcpy = 1,
    cudaGraphNodeTypeMemset = 2,
    cudaGraphNodeTypeHost = 3,
    cudaGraphNodeTypeGraph = 4,
    cudaGraphNodeTypeEmpty = 5,
    cudaGraphNodeTypeWaitEvent = 6,
    cudaGraphNodeTypeEventRecord = 7,
    cudaGraphNodeTypeMemAlloc = 10,
    cudaGraphNodeTypeMemFree = 11
} cudaGraphNodeType;

enum cudaGraphChildGraphNodeOwnership {
    cudaGraphChildGraphOwnershipClone = 0,
    cudaGraphChildGraphOwnershipMove = 1
};

struct cudaChildGraphNodeParams {
    cudaGraph_t graph;
    enum cudaGraphChildGraphNodeOwnership ownership;
};

struct cudaGraphNodeParams {
    enum cudaGraphNodeType type;
    int reserved0[3];
    union {
        long long reserved1[29];
        struct cudaHostNodeParamsV2 host;
        struct cudaChildGraphNodeParams graph;
        char asBytes[232];
    };
    long long reserved2;
};
enum cudaGraphDebugDotFlags {
    cudaGraphDebugDotFlagsVerbose = 1 << 0,
    cudaGraphDebugDotFlagsKernelNodeParams = 1 << 2,
    cudaGraphDebugDotFlagsMemcpyNodeParams = 1 << 3,
    cudaGraphDebugDotFlagsMemsetNodeParams = 1 << 4,
    cudaGraphDebugDotFlagsHostNodeParams = 1 << 5,
    cudaGraphDebugDotFlagsEventNodeParams = 1 << 6,
    cudaGraphDebugDotFlagsExtSemasSignalNodeParams = 1 << 7,
    cudaGraphDebugDotFlagsExtSemasWaitNodeParams = 1 << 8,
    cudaGraphDebugDotFlagsKernelNodeAttributes = 1 << 9,
    cudaGraphDebugDotFlagsHandles = 1 << 10,
    cudaGraphDebugDotFlagsConditionalNodeParams = 1 << 15
};
typedef struct CUgraphNode_st *cudaGraphNode_t;
struct cudaMemAllocNodeParams {
    struct cudaMemPoolProps poolProps;
    const struct cudaMemAccessDesc *accessDescs;
    size_t accessDescCount;
    size_t bytesize;
    void *dptr;
};

typedef struct cudaMemsetParams {
    void *dst;
    size_t pitch;
    unsigned int value;
    unsigned int elementSize;
    size_t width;
    size_t height;
} cudaMemsetParams;

enum cudaGraphMemAttributeType {
    cudaGraphMemAttrUsedMemCurrent = 0,
    cudaGraphMemAttrUsedMemHigh = 1,
    cudaGraphMemAttrReservedMemCurrent = 2,
    cudaGraphMemAttrReservedMemHigh = 3
};

enum cudaGraphInstantiateFlags {
    cudaGraphInstantiateFlagAutoFreeOnLaunch = 1
};
typedef struct CUgraphDeviceUpdatableNode_st *cudaGraphDeviceNode_t;

typedef struct cudaGraphExecUpdateResultInfo_st {
    enum cudaGraphExecUpdateResult result;
    cudaGraphNode_t errorNode, errorFromNode;
} cudaGraphExecUpdateResultInfo;

enum cudaAccessProperty {
    cudaAccessPropertyNormal = 0,
    cudaAccessPropertyStreaming = 1,
    cudaAccessPropertyPersisting = 2
};

struct cudaAccessPolicyWindow {
    void *base_ptr;
    size_t num_bytes;
    float hitRatio;
    enum cudaAccessProperty hitProp;
    enum cudaAccessProperty missProp;
};

enum cudaSynchronizationPolicy {
    cudaSyncPolicyAuto = 1,
    cudaSyncPolicySpin = 2,
    cudaSyncPolicyYield = 3,
    cudaSyncPolicyBlockingSync = 4
};

enum cudaClusterSchedulingPolicy {
    cudaClusterSchedulingPolicyDefault = 0,
    cudaClusterSchedulingPolicySpread = 1,
    cudaClusterSchedulingPolicyLoadBalancing = 2
};

enum cudaLaunchMemSyncDomain {
    cudaLaunchMemSyncDomainDefault = 0,
    cudaLaunchMemSyncDomainRemote = 1
};

typedef struct cudaLaunchMemSyncDomainMap_st {
    unsigned char default_;
    unsigned char remote;
} cudaLaunchMemSyncDomainMap;

typedef enum cudaLaunchAttributeID {
    cudaLaunchAttributeIgnore = 0,
    cudaLaunchAttributeAccessPolicyWindow = 1,
    cudaLaunchAttributeCooperative = 2,
    cudaLaunchAttributeSynchronizationPolicy = 3,
    cudaLaunchAttributeClusterDimension = 4,
    cudaLaunchAttributeClusterSchedulingPolicyPreference = 5,
    cudaLaunchAttributeProgrammaticStreamSerialization = 6,
    cudaLaunchAttributeProgrammaticEvent = 7,
    cudaLaunchAttributePriority = 8,
    cudaLaunchAttributeMemSyncDomainMap = 9,
    cudaLaunchAttributeMemSyncDomain = 10,
    cudaLaunchAttributePreferredClusterDimension = 11,
    cudaLaunchAttributeLaunchCompletionEvent = 12,
    cudaLaunchAttributeDeviceUpdatableKernelNode = 13,
    cudaLaunchAttributePreferredSharedMemoryCarveout = 14
} cudaLaunchAttributeID;

typedef union cudaLaunchAttributeValue {
    char pad[64];
    struct cudaAccessPolicyWindow accessPolicyWindow;
    int cooperative;
    enum cudaSynchronizationPolicy syncPolicy;
    struct { unsigned int x, y, z; } clusterDim;
    enum cudaClusterSchedulingPolicy clusterSchedulingPolicyPreference;
    int programmaticStreamSerializationAllowed;
    struct { cudaEvent_t event; int flags; int triggerAtBlockStart; } programmaticEvent;
    int priority;
    cudaLaunchMemSyncDomainMap memSyncDomainMap;
    enum cudaLaunchMemSyncDomain memSyncDomain;
    struct { unsigned int x, y, z; } preferredClusterDim;
    struct { cudaEvent_t event; int flags; } launchCompletionEvent;
    struct { int deviceUpdatable; cudaGraphDeviceNode_t devNode; } deviceUpdatableKernelNode;
    unsigned int sharedMemCarveout;
} cudaLaunchAttributeValue;

typedef cudaLaunchAttributeID cudaKernelNodeAttrID;
typedef cudaLaunchAttributeValue cudaKernelNodeAttrValue;
#define cudaKernelNodeAttributeCooperative cudaLaunchAttributeCooperative
#define cudaKernelNodeAttributeClusterDimension cudaLaunchAttributeClusterDimension
#define cudaKernelNodeAttributePriority cudaLaunchAttributePriority

typedef struct cudaLaunchAttribute_st {
    cudaLaunchAttributeID id;
    char pad[8 - sizeof(cudaLaunchAttributeID)];
    cudaLaunchAttributeValue val;
} cudaLaunchAttribute;

typedef struct cudaLaunchConfig_st {
    dim3 gridDim;
    dim3 blockDim;
    size_t dynamicSmemBytes;
    cudaStream_t stream;
    cudaLaunchAttribute *attrs;
    unsigned int numAttrs;
} cudaLaunchConfig_t;

#if defined(__cplusplus)
static_assert(sizeof(cudaLaunchAttributeValue) == 64,
              "CUDA 12.9 launch attribute value ABI");
static_assert(sizeof(cudaLaunchAttribute) == 72,
              "CUDA 12.9 launch attribute ABI");
static_assert(offsetof(cudaLaunchAttribute, val) == 8,
              "CUDA 12.9 launch attribute value offset");
static_assert(sizeof(cudaLaunchConfig_t) == 56,
              "CUDA 12.9 launch configuration ABI");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(cudaLaunchAttributeValue) == 64,
               "CUDA 12.9 launch attribute value ABI");
_Static_assert(sizeof(cudaLaunchAttribute) == 72,
               "CUDA 12.9 launch attribute ABI");
_Static_assert(offsetof(cudaLaunchAttribute, val) == 8,
               "CUDA 12.9 launch attribute value offset");
_Static_assert(sizeof(cudaLaunchConfig_t) == 56,
               "CUDA 12.9 launch configuration ABI");
#endif

typedef enum cudaStreamCaptureMode {
    cudaStreamCaptureModeGlobal = 0,
    cudaStreamCaptureModeThreadLocal = 1,
    cudaStreamCaptureModeRelaxed = 2
} cudaStreamCaptureMode;

typedef enum cudaStreamCaptureStatus {
    cudaStreamCaptureStatusNone = 0,
    cudaStreamCaptureStatusActive = 1,
    cudaStreamCaptureStatusInvalidated = 2
} cudaStreamCaptureStatus;

enum cudaStreamUpdateCaptureDependenciesFlags {
    cudaStreamAddCaptureDependencies = 0,
    cudaStreamSetCaptureDependencies = 1
};

typedef enum cudaMemoryType {
    cudaMemoryTypeUnregistered = 0,
    cudaMemoryTypeHost = 1,
    cudaMemoryTypeDevice = 2,
    cudaMemoryTypeManaged = 3
} cudaMemoryType;

struct cudaPointerAttributes {
    enum cudaMemoryType type;
    int device;
    void *devicePointer;
    void *hostPointer;
};
cudaError_t CUDARTAPI cudaPointerGetAttributes(struct cudaPointerAttributes *attributes,
                                                const void *pointer);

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

#define cudaEventRecordDefault  0x00
#define cudaEventRecordExternal 0x01
#define cudaEventWaitDefault    0x00
#define cudaEventWaitExternal   0x01

cudaError_t CUDARTAPI cudaGetDeviceCount(int *count);
cudaError_t CUDARTAPI cudaDriverGetVersion(int *version);
cudaError_t CUDARTAPI cudaRuntimeGetVersion(int *version);
cudaError_t CUDARTAPI cudaGetDevice(int *device);
cudaError_t CUDARTAPI cudaSetDeviceFlags(unsigned int flags);
cudaError_t CUDARTAPI cudaGetDeviceFlags(unsigned int *flags);
cudaError_t CUDARTAPI cudaSetDevice(int device);
cudaError_t CUDARTAPI cudaInitDevice(int device, unsigned int device_flags,
                                       unsigned int flags);
cudaError_t CUDARTAPI cudaDeviceGetPCIBusId(char *pci_bus_id, int length, int device);
cudaError_t CUDARTAPI cudaDeviceGetByPCIBusId(int *device, const char *pci_bus_id);
cudaError_t CUDARTAPI cudaDeviceCanAccessPeer(int *can_access_peer,
                                              int device,
                                              int peer_device);
cudaError_t CUDARTAPI cudaDeviceEnablePeerAccess(int peer_device,
                                                  unsigned int flags);
cudaError_t CUDARTAPI cudaDeviceGetAttribute(int *value,
                                             enum cudaDeviceAttr attribute,
                                             int device);
cudaError_t CUDARTAPI cudaGetDeviceProperties_v2(struct cudaDeviceProp *prop,
                                                  int device);
#define cudaGetDeviceProperties cudaGetDeviceProperties_v2

cudaError_t CUDARTAPI cudaGetKernel(cudaKernel_t *kernel,
                                    const void *entry_function_address);
cudaError_t CUDARTAPI cudaLibraryLoadData(
    cudaLibrary_t *library, const void *code,
    enum cudaJitOption *jit_options, void **jit_option_values,
    unsigned int num_jit_options,
    enum cudaLibraryOption *library_options, void **library_option_values,
    unsigned int num_library_options);
cudaError_t CUDARTAPI cudaLibraryLoadFromFile(
    cudaLibrary_t *library, const char *file_name,
    enum cudaJitOption *jit_options, void **jit_option_values,
    unsigned int num_jit_options,
    enum cudaLibraryOption *library_options, void **library_option_values,
    unsigned int num_library_options);
cudaError_t CUDARTAPI cudaLibraryUnload(cudaLibrary_t library);
cudaError_t CUDARTAPI cudaLibraryGetKernel(cudaKernel_t *kernel,
                                           cudaLibrary_t library,
                                           const char *name);
cudaError_t CUDARTAPI cudaLibraryGetGlobal(void **device_pointer,
                                          size_t *bytes,
                                          cudaLibrary_t library,
                                          const char *name);
cudaError_t CUDARTAPI cudaLibraryGetKernelCount(unsigned int *count,
                                                cudaLibrary_t library);
cudaError_t CUDARTAPI cudaLibraryEnumerateKernels(cudaKernel_t *kernels,
                                                  unsigned int num_kernels,
                                                  cudaLibrary_t library);
cudaError_t CUDARTAPI cudaKernelSetAttributeForDevice(
    cudaKernel_t kernel, enum cudaFuncAttribute attribute, int value,
    int device);

cudaError_t CUDARTAPI cudaLaunchKernel(const void *function, dim3 grid, dim3 block,
                                      void **arguments, size_t shared_memory_bytes,
                                      cudaStream_t stream);
cudaError_t CUDARTAPI cudaLaunchKernel_ptsz(const void *function, dim3 grid, dim3 block,
                                           void **arguments, size_t shared_memory_bytes,
                                           cudaStream_t stream);
cudaError_t CUDARTAPI cudaLaunchKernelExC(const cudaLaunchConfig_t *config,
                                          const void *function,
                                          void **arguments);
cudaError_t CUDARTAPI cudaLaunchKernelExC_ptsz(const cudaLaunchConfig_t *config,
                                               const void *function, void **arguments);
cudaError_t CUDARTAPI cudaLaunchCooperativeKernel(const void *function,
                                                  dim3 grid,
                                                  dim3 block,
                                                  void **arguments,
                                                  size_t shared_memory_bytes,
                                                  cudaStream_t stream);
cudaError_t CUDARTAPI cudaLaunchCooperativeKernel_ptsz(const void *function,
                                                       dim3 grid, dim3 block,
                                                       void **arguments,
                                                       size_t shared_memory_bytes,
                                                       cudaStream_t stream);

cudaError_t CUDARTAPI cudaMallocPitch(void **device_pointer, size_t *pitch,
                                      size_t width, size_t height);
cudaError_t CUDARTAPI cudaMalloc3D(struct cudaPitchedPtr *pitched_device_pointer,
                                   struct cudaExtent extent);
cudaError_t CUDARTAPI cudaMalloc(void **device_pointer, size_t bytes);
cudaError_t CUDARTAPI cudaDeviceGetDefaultMemPool(cudaMemPool_t *pool, int device);
cudaError_t CUDARTAPI cudaDeviceGetMemPool(cudaMemPool_t *pool, int device);
cudaError_t CUDARTAPI cudaDeviceSetMemPool(int device, cudaMemPool_t pool);
cudaError_t CUDARTAPI cudaMemPoolCreate(cudaMemPool_t *pool, const struct cudaMemPoolProps *props);
cudaError_t CUDARTAPI cudaMemPoolDestroy(cudaMemPool_t pool);
cudaError_t CUDARTAPI cudaMemPoolTrimTo(cudaMemPool_t pool, size_t keep);
cudaError_t CUDARTAPI cudaMemPoolGetAttribute(cudaMemPool_t pool, enum cudaMemPoolAttr attribute, void *value);
cudaError_t CUDARTAPI cudaMemPoolSetAttribute(cudaMemPool_t pool, enum cudaMemPoolAttr attribute, void *value);
cudaError_t CUDARTAPI cudaMemPoolSetAccess(cudaMemPool_t pool, const struct cudaMemAccessDesc *descs, size_t count);
cudaError_t CUDARTAPI cudaMemPoolGetAccess(enum cudaMemAccessFlags *flags, cudaMemPool_t pool,
                                           struct cudaMemLocation *location);
cudaError_t CUDARTAPI cudaMallocAsync(void **out, size_t bytes, cudaStream_t stream);
cudaError_t CUDARTAPI cudaMallocFromPoolAsync(void **out, size_t bytes, cudaMemPool_t pool, cudaStream_t stream);
cudaError_t CUDARTAPI cudaFreeAsync(void *pointer, cudaStream_t stream);
cudaError_t CUDARTAPI cudaMallocManaged(void **device_pointer, size_t bytes,
                                        unsigned int flags);
cudaError_t CUDARTAPI cudaFree(void *device_pointer);
cudaError_t CUDARTAPI cudaMemGetInfo(size_t *free_bytes, size_t *total_bytes);
cudaError_t CUDARTAPI cudaHostAlloc(void **host_pointer,
                                    size_t bytes,
                                    unsigned int flags);
cudaError_t CUDARTAPI cudaHostRegister(void *pointer, size_t bytes, unsigned int flags);
cudaError_t CUDARTAPI cudaHostUnregister(void *pointer);
cudaError_t CUDARTAPI cudaHostGetDevicePointer(void **device_pointer,
                                               void *host_pointer,
                                               unsigned int flags);
cudaError_t CUDARTAPI cudaMallocHost(void **host_pointer, size_t bytes);
cudaError_t CUDARTAPI cudaFreeHost(void *host_pointer);
cudaError_t CUDARTAPI cudaMemcpy(void *destination,
                                 const void *source,
                                 size_t bytes,
                                 cudaMemcpyKind kind);
cudaError_t CUDARTAPI cudaMemcpy_ptds(void *destination, const void *source,
                                      size_t bytes, cudaMemcpyKind kind);
#if defined(__cplusplus)
#define NVK_CUDART_SYMBOL_OFFSET = 0
#define NVK_CUDART_SYMBOL_TO_KIND = cudaMemcpyHostToDevice
#define NVK_CUDART_SYMBOL_FROM_KIND = cudaMemcpyDeviceToHost
#else
#define NVK_CUDART_SYMBOL_OFFSET
#define NVK_CUDART_SYMBOL_TO_KIND
#define NVK_CUDART_SYMBOL_FROM_KIND
#endif
cudaError_t CUDARTAPI cudaGetSymbolAddress(void **device_pointer,
                                           const void *symbol);
cudaError_t CUDARTAPI cudaGetSymbolSize(size_t *size, const void *symbol);
cudaError_t CUDARTAPI cudaMemcpyToSymbol(const void *symbol, const void *source,
                                         size_t count,
                                         size_t offset NVK_CUDART_SYMBOL_OFFSET,
                                         cudaMemcpyKind kind NVK_CUDART_SYMBOL_TO_KIND);
cudaError_t CUDARTAPI cudaMemcpyToSymbol_ptds(
    const void *symbol, const void *source, size_t count,
    size_t offset NVK_CUDART_SYMBOL_OFFSET,
    cudaMemcpyKind kind NVK_CUDART_SYMBOL_TO_KIND);
cudaError_t CUDARTAPI cudaMemcpyFromSymbol(void *destination, const void *symbol,
                                           size_t count,
                                           size_t offset NVK_CUDART_SYMBOL_OFFSET,
                                           cudaMemcpyKind kind NVK_CUDART_SYMBOL_FROM_KIND);
cudaError_t CUDARTAPI cudaMemcpyFromSymbol_ptds(
    void *destination, const void *symbol, size_t count,
    size_t offset NVK_CUDART_SYMBOL_OFFSET,
    cudaMemcpyKind kind NVK_CUDART_SYMBOL_FROM_KIND);
#undef NVK_CUDART_SYMBOL_OFFSET
#undef NVK_CUDART_SYMBOL_TO_KIND
#undef NVK_CUDART_SYMBOL_FROM_KIND
#ifdef __cplusplus
#define NVK_CUDART_DEFAULT_STREAM = nullptr
#define NVK_CUDART_DEFAULT_FLAGS = 0
#define NVK_CUDART_DEFAULT_COUNT(value) = value
#else
#define NVK_CUDART_DEFAULT_STREAM
#define NVK_CUDART_DEFAULT_FLAGS
#define NVK_CUDART_DEFAULT_COUNT(value)
#endif
cudaError_t CUDARTAPI cudaMemcpy2D(void *destination, size_t destination_pitch,
                                  const void *source, size_t source_pitch,
                                  size_t width, size_t height, cudaMemcpyKind kind);
cudaError_t CUDARTAPI cudaMemcpy2D_ptds(void *destination, size_t destination_pitch,
                                       const void *source, size_t source_pitch,
                                       size_t width, size_t height, cudaMemcpyKind kind);
cudaError_t CUDARTAPI cudaMemcpy2DAsync(void *destination, size_t destination_pitch,
                                       const void *source, size_t source_pitch,
                                       size_t width, size_t height, cudaMemcpyKind kind,
                                       cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaMemcpy2DAsync_ptsz(void *destination, size_t destination_pitch,
                                            const void *source, size_t source_pitch,
                                            size_t width, size_t height, cudaMemcpyKind kind,
                                            cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
/* This Runtime subset supports cudaMemcpy3D pointer endpoints only. */
cudaError_t CUDARTAPI cudaMemcpy3D(const struct cudaMemcpy3DParms *parameters);
cudaError_t CUDARTAPI cudaMemcpy3D_ptds(
    const struct cudaMemcpy3DParms *parameters);
cudaError_t CUDARTAPI cudaMemcpy3DAsync(
    const struct cudaMemcpy3DParms *parameters,
    cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaMemcpy3DAsync_ptsz(
    const struct cudaMemcpy3DParms *parameters,
    cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaMemcpyAsync(void *destination,
                                      const void *source,
                                      size_t bytes,
                                      cudaMemcpyKind kind,
                                      cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaMemcpyAsync_ptsz(void *destination, const void *source, size_t bytes,
                                           cudaMemcpyKind kind,
                                           cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaMemcpyToSymbolAsync(
    const void *symbol, const void *source, size_t count,
    size_t offset
#if defined(__cplusplus)
        = 0
#endif
    , cudaMemcpyKind kind
#if defined(__cplusplus)
        = cudaMemcpyHostToDevice
#endif
    , cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaMemcpyToSymbolAsync_ptsz(
    const void *symbol, const void *source, size_t count,
    size_t offset
#if defined(__cplusplus)
        = 0
#endif
    , cudaMemcpyKind kind
#if defined(__cplusplus)
        = cudaMemcpyHostToDevice
#endif
    , cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaMemcpyFromSymbolAsync(
    void *destination, const void *symbol, size_t count,
    size_t offset
#if defined(__cplusplus)
        = 0
#endif
    , cudaMemcpyKind kind
#if defined(__cplusplus)
        = cudaMemcpyDeviceToHost
#endif
    , cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaMemcpyFromSymbolAsync_ptsz(
    void *destination, const void *symbol, size_t count,
    size_t offset
#if defined(__cplusplus)
        = 0
#endif
    , cudaMemcpyKind kind
#if defined(__cplusplus)
        = cudaMemcpyDeviceToHost
#endif
    , cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaMemcpyPeerAsync(void *destination, int destination_device,
                                          const void *source, int source_device,
                                          size_t bytes, cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaMemset(void *device_pointer, int value, size_t bytes);
cudaError_t CUDARTAPI cudaMemset_ptds(void *device_pointer, int value, size_t bytes);
cudaError_t CUDARTAPI cudaMemsetAsync(void *device_pointer,
                                      int value,
                                      size_t bytes,
                                      cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaMemsetAsync_ptsz(void *device_pointer, int value, size_t bytes,
                                           cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaMemset2D(void *pointer, size_t pitch, int value,
                                   size_t width, size_t height);
cudaError_t CUDARTAPI cudaMemset2D_ptds(void *pointer, size_t pitch, int value,
                                        size_t width, size_t height);
cudaError_t CUDARTAPI cudaMemset2DAsync(void *pointer, size_t pitch, int value,
                                        size_t width, size_t height,
                                        cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaMemset2DAsync_ptsz(void *pointer, size_t pitch,
    int value, size_t width, size_t height,
    cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaMemset3D(struct cudaPitchedPtr pitched, int value,
                                   struct cudaExtent extent);
cudaError_t CUDARTAPI cudaMemset3D_ptds(struct cudaPitchedPtr pitched, int value,
                                        struct cudaExtent extent);
cudaError_t CUDARTAPI cudaMemset3DAsync(struct cudaPitchedPtr pitched, int value,
    struct cudaExtent extent, cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaMemset3DAsync_ptsz(struct cudaPitchedPtr pitched,
    int value, struct cudaExtent extent,
    cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaDeviceReset(void);
cudaError_t CUDARTAPI cudaThreadExit(void);
cudaError_t CUDARTAPI cudaDeviceSynchronize(void);

cudaError_t CUDARTAPI cudaDeviceGetStreamPriorityRange(int *least_priority, int *greatest_priority);
cudaError_t CUDARTAPI cudaStreamCreate(cudaStream_t *stream);
cudaError_t CUDARTAPI cudaStreamCreateWithPriority(cudaStream_t *stream,
                                                   unsigned int flags, int priority);
cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t *stream,
                                                unsigned int flags);
cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream);
cudaError_t CUDARTAPI cudaStreamQuery(cudaStream_t stream);
cudaError_t CUDARTAPI cudaStreamQuery_ptsz(cudaStream_t stream);
cudaError_t CUDARTAPI cudaStreamBeginCapture(cudaStream_t stream, enum cudaStreamCaptureMode mode);
cudaError_t CUDARTAPI cudaStreamBeginCaptureToGraph(
    cudaStream_t stream, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
    const cudaGraphEdgeData *dependency_data, size_t num_dependencies,
    enum cudaStreamCaptureMode mode);
cudaError_t CUDARTAPI cudaStreamBeginCaptureToGraph_ptsz(
    cudaStream_t stream, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
    const cudaGraphEdgeData *dependency_data, size_t num_dependencies,
    enum cudaStreamCaptureMode mode);
cudaError_t CUDARTAPI cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t *graph);
cudaError_t CUDARTAPI cudaStreamBeginCapture_ptsz(cudaStream_t stream, enum cudaStreamCaptureMode mode);
cudaError_t CUDARTAPI cudaStreamEndCapture_ptsz(cudaStream_t stream, cudaGraph_t *graph);
cudaError_t CUDARTAPI cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *mode);
cudaError_t CUDARTAPI cudaGraphCreate(cudaGraph_t *graph, unsigned int flags);
cudaError_t CUDARTAPI cudaGraphDestroy(cudaGraph_t graph);
cudaError_t CUDARTAPI cudaUserObjectCreate(cudaUserObject_t *object_out,
                                           void *ptr,
                                           cudaHostFn_t destroy,
                                           unsigned int initialRefcount,
                                           unsigned int flags);
cudaError_t CUDARTAPI cudaUserObjectRetain(
    cudaUserObject_t object,
    unsigned int count NVK_CUDART_DEFAULT_COUNT(1));
cudaError_t CUDARTAPI cudaUserObjectRelease(
    cudaUserObject_t object,
    unsigned int count NVK_CUDART_DEFAULT_COUNT(1));
cudaError_t CUDARTAPI cudaGraphRetainUserObject(
    cudaGraph_t graph, cudaUserObject_t object,
    unsigned int count NVK_CUDART_DEFAULT_COUNT(1),
    unsigned int flags NVK_CUDART_DEFAULT_COUNT(0));
cudaError_t CUDARTAPI cudaGraphReleaseUserObject(
    cudaGraph_t graph, cudaUserObject_t object,
    unsigned int count NVK_CUDART_DEFAULT_COUNT(1));
cudaError_t CUDARTAPI cudaGraphDestroyNode(cudaGraphNode_t node);
cudaError_t CUDARTAPI cudaGraphClone(cudaGraph_t *clone, cudaGraph_t original_graph);
cudaError_t CUDARTAPI cudaGraphNodeFindInClone(cudaGraphNode_t *clone_node,
                                               cudaGraphNode_t original_node,
                                               cudaGraph_t cloned_graph);
cudaError_t CUDARTAPI cudaGraphAddChildGraphNode(
    cudaGraphNode_t *out, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
    size_t count, cudaGraph_t child_graph);
cudaError_t CUDARTAPI cudaGraphChildGraphNodeGetGraph(
    cudaGraphNode_t node, cudaGraph_t *child_graph);
cudaError_t CUDARTAPI cudaGraphAddHostNode(
    cudaGraphNode_t *out, cudaGraph_t graph,
    const cudaGraphNode_t *dependencies, size_t count,
    const struct cudaHostNodeParams *params);
cudaError_t CUDARTAPI cudaGraphHostNodeGetParams(
    cudaGraphNode_t node, struct cudaHostNodeParams *params);
cudaError_t CUDARTAPI cudaGraphHostNodeSetParams(
    cudaGraphNode_t node, const struct cudaHostNodeParams *params);
cudaError_t CUDARTAPI cudaGraphAddKernelNode(
    cudaGraphNode_t *node, cudaGraph_t graph,
    const cudaGraphNode_t *dependencies, size_t count,
    const struct cudaKernelNodeParams *params);
cudaError_t CUDARTAPI cudaGraphKernelNodeGetParams(
    cudaGraphNode_t node, struct cudaKernelNodeParams *params);
cudaError_t CUDARTAPI cudaGraphKernelNodeSetParams(
    cudaGraphNode_t node, const struct cudaKernelNodeParams *params);
cudaError_t CUDARTAPI cudaGraphAddEmptyNode(cudaGraphNode_t *node, cudaGraph_t graph,
                                            const cudaGraphNode_t *dependencies, size_t count);
cudaError_t CUDARTAPI cudaGraphAddMemsetNode(
    cudaGraphNode_t *node, cudaGraph_t graph,
    const cudaGraphNode_t *dependencies, size_t count,
    const struct cudaMemsetParams *params);
cudaError_t CUDARTAPI cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t *nodes, size_t *count);
cudaError_t CUDARTAPI cudaGraphGetRootNodes(
    cudaGraph_t graph, cudaGraphNode_t *root_nodes, size_t *count);
cudaError_t CUDARTAPI cudaGraphDebugDotPrint(cudaGraph_t graph, const char *path, unsigned int flags);
cudaError_t CUDARTAPI cudaGraphGetEdges(cudaGraph_t graph, cudaGraphNode_t *from,
                                        cudaGraphNode_t *to, size_t *count);
cudaError_t CUDARTAPI cudaGraphGetEdges_v2(cudaGraph_t graph, cudaGraphNode_t *from, cudaGraphNode_t *to,
    cudaGraphEdgeData *edge_data, size_t *count);
cudaError_t CUDARTAPI cudaGraphNodeGetDependencies(cudaGraphNode_t node,
                                                    cudaGraphNode_t *dependencies,
                                                    size_t *count);
cudaError_t CUDARTAPI cudaGraphNodeGetDependencies_v2(cudaGraphNode_t node,
                                                       cudaGraphNode_t *dependencies,
                                                       cudaGraphEdgeData *edge_data,
                                                       size_t *count);
cudaError_t CUDARTAPI cudaGraphNodeGetDependentNodes(cudaGraphNode_t node,
                                                      cudaGraphNode_t *dependents,
                                                      size_t *count);
cudaError_t CUDARTAPI cudaGraphNodeGetDependentNodes_v2(cudaGraphNode_t node,
                                                         cudaGraphNode_t *dependents,
                                                         cudaGraphEdgeData *edge_data,
                                                         size_t *count);
cudaError_t CUDARTAPI cudaGraphAddDependencies(cudaGraph_t graph,
                                                const cudaGraphNode_t *from,
                                                const cudaGraphNode_t *to,
                                                size_t count);
cudaError_t CUDARTAPI cudaGraphAddDependencies_v2(cudaGraph_t graph,
                                                   const cudaGraphNode_t *from,
                                                   const cudaGraphNode_t *to,
                                                   const cudaGraphEdgeData *edge_data,
                                                   size_t count);
cudaError_t CUDARTAPI cudaGraphRemoveDependencies(cudaGraph_t graph,
                                                   const cudaGraphNode_t *from,
                                                   const cudaGraphNode_t *to,
                                                   size_t count);
cudaError_t CUDARTAPI cudaGraphRemoveDependencies_v2(cudaGraph_t graph,
                                                      const cudaGraphNode_t *from,
                                                      const cudaGraphNode_t *to,
                                                      const cudaGraphEdgeData *edge_data,
                                                      size_t count);
cudaError_t CUDARTAPI cudaStreamGetCaptureInfo_v3(cudaStream_t stream, enum cudaStreamCaptureStatus *status,
    unsigned long long *id, cudaGraph_t *graph, const cudaGraphNode_t **dependencies,
    const cudaGraphEdgeData **edge_data, size_t *count);
cudaError_t CUDARTAPI cudaStreamUpdateCaptureDependencies(
    cudaStream_t stream, cudaGraphNode_t *dependencies, size_t count,
    unsigned int flags NVK_CUDART_DEFAULT_FLAGS);
cudaError_t CUDARTAPI cudaStreamUpdateCaptureDependencies_v2(
    cudaStream_t stream, cudaGraphNode_t *dependencies,
    const cudaGraphEdgeData *dependency_data, size_t count,
    unsigned int flags NVK_CUDART_DEFAULT_FLAGS);
cudaError_t CUDARTAPI cudaGraphAddMemAllocNode(cudaGraphNode_t *out, cudaGraph_t graph,
                                              const cudaGraphNode_t *dependencies, size_t count,
                                              struct cudaMemAllocNodeParams *params);
cudaError_t CUDARTAPI cudaGraphAddMemFreeNode(cudaGraphNode_t *out, cudaGraph_t graph,
                                             const cudaGraphNode_t *dependencies, size_t count,
                                             void *pointer);
cudaError_t CUDARTAPI cudaGraphMemAllocNodeGetParams(cudaGraphNode_t node,
                                                    struct cudaMemAllocNodeParams *out);
cudaError_t CUDARTAPI cudaGraphMemFreeNodeGetParams(cudaGraphNode_t node, void **out);
cudaError_t CUDARTAPI cudaGraphMemsetNodeGetParams(cudaGraphNode_t node,
                                                    cudaMemsetParams *out);
cudaError_t CUDARTAPI cudaGraphMemsetNodeSetParams(
    cudaGraphNode_t node, const struct cudaMemsetParams *params);
cudaError_t CUDARTAPI cudaGraphExecMemsetNodeSetParams(
    cudaGraphExec_t exec, cudaGraphNode_t node,
    const struct cudaMemsetParams *params);
cudaError_t CUDARTAPI cudaDeviceGraphMemTrim(int device);
cudaError_t CUDARTAPI cudaDeviceGetGraphMemAttribute(int device, enum cudaGraphMemAttributeType attr,
                                                     void *value);
cudaError_t CUDARTAPI cudaDeviceSetGraphMemAttribute(int device, enum cudaGraphMemAttributeType attr,
                                                     void *value);
cudaError_t CUDARTAPI cudaGraphAddEventRecordNode(
    cudaGraphNode_t *out, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
    size_t count, cudaEvent_t event);
cudaError_t CUDARTAPI cudaGraphAddEventWaitNode(
    cudaGraphNode_t *out, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
    size_t count, cudaEvent_t event);
cudaError_t CUDARTAPI cudaGraphEventRecordNodeGetEvent(
    cudaGraphNode_t node, cudaEvent_t *event);
cudaError_t CUDARTAPI cudaGraphEventRecordNodeSetEvent(
    cudaGraphNode_t node, cudaEvent_t event);
cudaError_t CUDARTAPI cudaGraphExecEventRecordNodeSetEvent(
    cudaGraphExec_t exec, cudaGraphNode_t node, cudaEvent_t event);
cudaError_t CUDARTAPI cudaGraphEventWaitNodeGetEvent(
    cudaGraphNode_t node, cudaEvent_t *event);
cudaError_t CUDARTAPI cudaGraphEventWaitNodeSetEvent(
    cudaGraphNode_t node, cudaEvent_t event);
cudaError_t CUDARTAPI cudaGraphExecEventWaitNodeSetEvent(
    cudaGraphExec_t exec, cudaGraphNode_t node, cudaEvent_t event);
cudaError_t CUDARTAPI cudaGraphNodeGetType(cudaGraphNode_t node, enum cudaGraphNodeType *type);
cudaError_t CUDARTAPI cudaGraphNodeSetEnabled(cudaGraphExec_t exec,
                                              cudaGraphNode_t node,
                                              unsigned int isEnabled);
cudaError_t CUDARTAPI cudaGraphNodeGetEnabled(cudaGraphExec_t exec,
                                              cudaGraphNode_t node,
                                              unsigned int *isEnabled);
cudaError_t CUDARTAPI cudaGraphNodeSetParams(cudaGraphNode_t node, struct cudaGraphNodeParams *params);
cudaError_t CUDARTAPI cudaGraphKernelNodeGetAttribute(cudaGraphNode_t node, cudaKernelNodeAttrID attribute,
                                                      cudaKernelNodeAttrValue *value);
cudaError_t CUDARTAPI cudaGraphInstantiate(cudaGraphExec_t *exec, cudaGraph_t graph,
#ifdef __cplusplus
                                            unsigned long long flags = 0);
#else
                                            unsigned long long flags);
#endif
cudaError_t CUDARTAPI cudaGraphInstantiateWithFlags(cudaGraphExec_t *exec, cudaGraph_t graph,
                                                    unsigned long long flags);
cudaError_t CUDARTAPI cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream);
cudaError_t CUDARTAPI cudaGraphLaunch_ptsz(cudaGraphExec_t exec, cudaStream_t stream);
cudaError_t CUDARTAPI cudaGraphExecDestroy(cudaGraphExec_t exec);
cudaError_t CUDARTAPI cudaGraphExecKernelNodeSetParams(
    cudaGraphExec_t exec, cudaGraphNode_t node,
    const struct cudaKernelNodeParams *params);
cudaError_t CUDARTAPI cudaGraphExecHostNodeSetParams(
    cudaGraphExec_t exec, cudaGraphNode_t node,
    const struct cudaHostNodeParams *params);
cudaError_t CUDARTAPI cudaGraphExecChildGraphNodeSetParams(
    cudaGraphExec_t exec, cudaGraphNode_t node, cudaGraph_t child_graph);
cudaError_t CUDARTAPI cudaGraphExecUpdate(cudaGraphExec_t exec, cudaGraph_t graph,
                                         cudaGraphExecUpdateResultInfo *info);
cudaError_t CUDARTAPI cudaStreamIsCapturing(cudaStream_t stream,
                                           enum cudaStreamCaptureStatus *status);
cudaError_t CUDARTAPI cudaStreamIsCapturing_ptsz(cudaStream_t stream,
                                                enum cudaStreamCaptureStatus *status);
cudaError_t CUDARTAPI cudaStreamGetCaptureInfo_v2(
    cudaStream_t stream, enum cudaStreamCaptureStatus *status,
    unsigned long long *id NVK_CUDART_DEFAULT_STREAM,
    cudaGraph_t *graph NVK_CUDART_DEFAULT_STREAM,
    const cudaGraphNode_t **dependencies NVK_CUDART_DEFAULT_STREAM,
    size_t *dependency_count NVK_CUDART_DEFAULT_STREAM);
#define cudaStreamGetCaptureInfo cudaStreamGetCaptureInfo_v2
cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream);
cudaError_t CUDARTAPI cudaStreamSynchronize_ptsz(cudaStream_t stream);
cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t stream,
                                          cudaEvent_t event,
                                          unsigned int flags NVK_CUDART_DEFAULT_FLAGS);
cudaError_t CUDARTAPI cudaStreamWaitEvent_ptsz(cudaStream_t stream, cudaEvent_t event,
                                               unsigned int flags NVK_CUDART_DEFAULT_FLAGS);
cudaError_t CUDARTAPI cudaStreamUpdateCaptureDependencies_ptsz(
    cudaStream_t stream, cudaGraphNode_t *dependencies, size_t count,
    unsigned int flags);
cudaError_t CUDARTAPI cudaStreamUpdateCaptureDependencies_v2_ptsz(
    cudaStream_t stream, cudaGraphNode_t *dependencies,
    const cudaGraphEdgeData *dependency_data, size_t count, unsigned int flags);

cudaError_t CUDARTAPI cudaEventCreate(cudaEvent_t *event);
cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t *event,
                                               unsigned int flags);
cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event);
cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t event,
                                      cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaEventRecord_ptsz(cudaEvent_t event,
                                           cudaStream_t stream NVK_CUDART_DEFAULT_STREAM);
cudaError_t CUDARTAPI cudaEventRecordWithFlags(cudaEvent_t event,
                                               cudaStream_t stream NVK_CUDART_DEFAULT_STREAM,
                                               unsigned int flags NVK_CUDART_DEFAULT_FLAGS);
cudaError_t CUDARTAPI cudaEventRecordWithFlags_ptsz(cudaEvent_t event,
                                                    cudaStream_t stream NVK_CUDART_DEFAULT_STREAM,
                                                    unsigned int flags NVK_CUDART_DEFAULT_FLAGS);
#undef NVK_CUDART_DEFAULT_FLAGS
#undef NVK_CUDART_DEFAULT_STREAM
cudaError_t CUDARTAPI cudaEventQuery(cudaEvent_t event);
cudaError_t CUDARTAPI cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void *userData);
cudaError_t CUDARTAPI cudaLaunchHostFunc_ptsz(cudaStream_t stream, cudaHostFn_t fn, void *userData);
cudaError_t CUDARTAPI cudaIpcGetEventHandle(cudaIpcEventHandle_t *handle, cudaEvent_t event);
cudaError_t CUDARTAPI cudaIpcOpenEventHandle(cudaEvent_t *event, cudaIpcEventHandle_t handle);
cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t event);
cudaError_t CUDARTAPI cudaEventElapsedTime(float *milliseconds,
                                           cudaEvent_t start,
                                           cudaEvent_t end);
cudaError_t CUDARTAPI cudaEventElapsedTime_v2(float *milliseconds,
                                              cudaEvent_t start,
                                              cudaEvent_t end);

cudaError_t CUDARTAPI cudaStreamGetFlags(cudaStream_t stream,
                                         unsigned int *flags);
cudaError_t CUDARTAPI cudaStreamGetPriority(cudaStream_t stream, int *priority);
cudaError_t CUDARTAPI cudaStreamGetId(cudaStream_t stream,
                                      unsigned long long *stream_id);
cudaError_t CUDARTAPI cudaStreamGetDevice(cudaStream_t stream, int *device);
cudaError_t CUDARTAPI cudaStreamGetFlags_ptsz(cudaStream_t stream, unsigned int *flags);
cudaError_t CUDARTAPI cudaStreamGetPriority_ptsz(cudaStream_t stream, int *priority);
cudaError_t CUDARTAPI cudaStreamGetId_ptsz(cudaStream_t stream,
                                           unsigned long long *stream_id);
cudaError_t CUDARTAPI cudaStreamGetDevice_ptsz(cudaStream_t stream, int *device);

cudaError_t CUDARTAPI cudaGetLastError(void);
cudaError_t CUDARTAPI cudaPeekAtLastError(void);
const char *CUDARTAPI cudaGetErrorName(cudaError_t error);
const char *CUDARTAPI cudaGetErrorString(cudaError_t error);

cudaError_t CUDARTAPI cudaGetDriverEntryPoint(
    const char *symbol,
    void **funcPtr,
    unsigned long long flags,
#if defined(__cplusplus)
    enum cudaDriverEntryPointQueryResult *driverStatus = NULL);
#else
    enum cudaDriverEntryPointQueryResult *driverStatus);
#endif

cudaError_t CUDARTAPI cudaGetDriverEntryPointByVersion(
    const char *symbol,
    void **funcPtr,
    unsigned int cudaVersion,
    unsigned long long flags,
#if defined(__cplusplus)
    enum cudaDriverEntryPointQueryResult *driverStatus = NULL);
#else
    enum cudaDriverEntryPointQueryResult *driverStatus);
#endif

cudaError_t CUDARTAPI cudaGetDriverEntryPoint_ptsz(
    const char *symbol,
    void **funcPtr,
    unsigned long long flags,
#if defined(__cplusplus)
    enum cudaDriverEntryPointQueryResult *driverStatus = NULL);
#else
    enum cudaDriverEntryPointQueryResult *driverStatus);
#endif

cudaError_t CUDARTAPI cudaGetDriverEntryPointByVersion_ptsz(
    const char *symbol,
    void **funcPtr,
    unsigned int cudaVersion,
    unsigned long long flags,
#if defined(__cplusplus)
    enum cudaDriverEntryPointQueryResult *driverStatus = NULL);
#else
    enum cudaDriverEntryPointQueryResult *driverStatus);
#endif

#if defined(CUDA_API_PER_THREAD_DEFAULT_STREAM)
#define cudaMemcpy cudaMemcpy_ptds
#define cudaMemcpyToSymbol cudaMemcpyToSymbol_ptds
#define cudaMemcpyFromSymbol cudaMemcpyFromSymbol_ptds
#define cudaMemcpyAsync cudaMemcpyAsync_ptsz
#define cudaMemcpyToSymbolAsync cudaMemcpyToSymbolAsync_ptsz
#define cudaMemcpyFromSymbolAsync cudaMemcpyFromSymbolAsync_ptsz
#define cudaMemcpy2D cudaMemcpy2D_ptds
#define cudaMemcpy2DAsync cudaMemcpy2DAsync_ptsz
#define cudaMemcpy3D cudaMemcpy3D_ptds
#define cudaMemcpy3DAsync cudaMemcpy3DAsync_ptsz
#define cudaMemset cudaMemset_ptds
#define cudaMemsetAsync cudaMemsetAsync_ptsz
#define cudaMemset2D cudaMemset2D_ptds
#define cudaMemset2DAsync cudaMemset2DAsync_ptsz
#define cudaMemset3D cudaMemset3D_ptds
#define cudaMemset3DAsync cudaMemset3DAsync_ptsz
#define cudaStreamQuery cudaStreamQuery_ptsz
#define cudaStreamSynchronize cudaStreamSynchronize_ptsz
#define cudaStreamGetFlags cudaStreamGetFlags_ptsz
#define cudaStreamGetPriority cudaStreamGetPriority_ptsz
#define cudaStreamGetId cudaStreamGetId_ptsz
#define cudaStreamGetDevice cudaStreamGetDevice_ptsz
#define cudaStreamBeginCapture cudaStreamBeginCapture_ptsz
#define cudaStreamBeginCaptureToGraph cudaStreamBeginCaptureToGraph_ptsz
#define cudaStreamEndCapture cudaStreamEndCapture_ptsz
#define cudaStreamIsCapturing cudaStreamIsCapturing_ptsz
#define cudaStreamWaitEvent cudaStreamWaitEvent_ptsz
#define cudaStreamUpdateCaptureDependencies cudaStreamUpdateCaptureDependencies_ptsz
#define cudaStreamUpdateCaptureDependencies_v2 cudaStreamUpdateCaptureDependencies_v2_ptsz
#define cudaEventRecord cudaEventRecord_ptsz
#define cudaEventRecordWithFlags cudaEventRecordWithFlags_ptsz
#define cudaGraphLaunch cudaGraphLaunch_ptsz
#define cudaLaunchKernelExC cudaLaunchKernelExC_ptsz
#define cudaLaunchKernel cudaLaunchKernel_ptsz
#define cudaLaunchHostFunc cudaLaunchHostFunc_ptsz
#define cudaLaunchCooperativeKernel cudaLaunchCooperativeKernel_ptsz
#define cudaGetDriverEntryPoint cudaGetDriverEntryPoint_ptsz
#define cudaGetDriverEntryPointByVersion cudaGetDriverEntryPointByVersion_ptsz
#endif

#ifdef __cplusplus
}

inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t *exec, cudaGraph_t graph,
                                       cudaGraphNode_t *error_node, char *log, size_t log_size)
{
    if (error_node)
        *error_node = nullptr;
    if (log && log_size)
        log[0] = 0;
    return ::cudaGraphInstantiate(exec, graph, 0);
}

template <typename T>
inline cudaError_t cudaGetSymbolAddress(void **device_pointer, const T &symbol)
{
    return ::cudaGetSymbolAddress(device_pointer,
                                  reinterpret_cast<const void *>(&symbol));
}

template <typename T>
inline cudaError_t cudaGetSymbolSize(size_t *size, const T &symbol)
{
    return ::cudaGetSymbolSize(size, reinterpret_cast<const void *>(&symbol));
}

template <typename T>
inline cudaError_t cudaMemcpyToSymbol(
    const T &symbol, const void *source, size_t count, size_t offset = 0,
    cudaMemcpyKind kind = cudaMemcpyHostToDevice)
{
    return ::cudaMemcpyToSymbol(reinterpret_cast<const void *>(&symbol), source,
                                count, offset, kind);
}

template <typename T>
inline cudaError_t cudaMemcpyFromSymbol(
    void *destination, const T &symbol, size_t count, size_t offset = 0,
    cudaMemcpyKind kind = cudaMemcpyDeviceToHost)
{
    return ::cudaMemcpyFromSymbol(destination,
                                  reinterpret_cast<const void *>(&symbol),
                                  count, offset, kind);
}

template <typename T>
inline cudaError_t cudaMemcpyToSymbolAsync(
    const T &symbol, const void *source, size_t count, size_t offset = 0,
    cudaMemcpyKind kind = cudaMemcpyHostToDevice,
    cudaStream_t stream = nullptr)
{
    return ::cudaMemcpyToSymbolAsync(reinterpret_cast<const void *>(&symbol),
                                     source, count, offset, kind, stream);
}

template <typename T>
inline cudaError_t cudaMemcpyFromSymbolAsync(
    void *destination, const T &symbol, size_t count, size_t offset = 0,
    cudaMemcpyKind kind = cudaMemcpyDeviceToHost,
    cudaStream_t stream = nullptr)
{
    return ::cudaMemcpyFromSymbolAsync(destination,
                                       reinterpret_cast<const void *>(&symbol),
                                       count, offset, kind, stream);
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
inline cudaError_t cudaHostGetDevicePointer(T **device_pointer,
                                            T *host_pointer,
                                            unsigned int flags)
{
    return ::cudaHostGetDevicePointer(reinterpret_cast<void **>(device_pointer),
                                      host_pointer, flags);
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
