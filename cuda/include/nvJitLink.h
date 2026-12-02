#ifndef nvJitLink_INCLUDED
#define nvJitLink_INCLUDED

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    NVJITLINK_SUCCESS = 0,
    NVJITLINK_ERROR_UNRECOGNIZED_OPTION,
    NVJITLINK_ERROR_MISSING_ARCH,
    NVJITLINK_ERROR_INVALID_INPUT,
    NVJITLINK_ERROR_PTX_COMPILE,
    NVJITLINK_ERROR_NVVM_COMPILE,
    NVJITLINK_ERROR_INTERNAL,
    NVJITLINK_ERROR_THREADPOOL,
    NVJITLINK_ERROR_UNRECOGNIZED_INPUT,
    NVJITLINK_ERROR_FINALIZE,
#ifdef NEW_ERROR_CODES
    NVJITLINK_ERROR_NULL_INPUT,
    NVJITLINK_ERROR_INCOMPATIBLE_OPTIONS,
    NVJITLINK_ERROR_INCORRECT_INPUT_TYPE,
    NVJITLINK_ERROR_ARCH_MISMATCH,
    NVJITLINK_ERROR_OUTDATED_LIBRARY,
    NVJITLINK_ERROR_MISSING_FATBIN
#endif
} nvJitLinkResult;

#ifndef NEW_ERROR_CODES
#define NVJITLINK_ERROR_NULL_INPUT NVJITLINK_ERROR_INVALID_INPUT
#define NVJITLINK_ERROR_INCOMPATIBLE_OPTIONS NVJITLINK_ERROR_INVALID_INPUT
#define NVJITLINK_ERROR_INCORRECT_INPUT_TYPE NVJITLINK_ERROR_INVALID_INPUT
#define NVJITLINK_ERROR_ARCH_MISMATCH NVJITLINK_ERROR_INTERNAL
#define NVJITLINK_ERROR_OUTDATED_LIBRARY NVJITLINK_ERROR_INTERNAL
#define NVJITLINK_ERROR_MISSING_FATBIN NVJITLINK_ERROR_INVALID_INPUT
#endif

typedef enum {
    NVJITLINK_INPUT_NONE = 0,
    NVJITLINK_INPUT_CUBIN = 1,
    NVJITLINK_INPUT_PTX,
    NVJITLINK_INPUT_LTOIR,
    NVJITLINK_INPUT_FATBIN,
    NVJITLINK_INPUT_OBJECT,
    NVJITLINK_INPUT_LIBRARY,
    NVJITLINK_INPUT_INDEX,
    NVJITLINK_INPUT_ANY = 10
} nvJitLinkInputType;

typedef struct nvJitLink *nvJitLinkHandle;

/* CUDA 12.9 ABI entry points. The ordinary API names below are inline
 * wrappers, matching NVIDIA's versioned public header. */
nvJitLinkResult __nvJitLinkCreate_12_9(
    nvJitLinkHandle *handle, uint32_t numOptions, const char **options);
nvJitLinkResult __nvJitLinkDestroy_12_9(nvJitLinkHandle *handle);
nvJitLinkResult __nvJitLinkAddData_12_9(
    nvJitLinkHandle handle, nvJitLinkInputType inputType, const void *data,
    size_t size, const char *name);
nvJitLinkResult __nvJitLinkAddFile_12_9(
    nvJitLinkHandle handle, nvJitLinkInputType inputType,
    const char *fileName);
nvJitLinkResult __nvJitLinkComplete_12_9(nvJitLinkHandle handle);
nvJitLinkResult __nvJitLinkGetLinkedCubinSize_12_9(
    nvJitLinkHandle handle, size_t *size);
nvJitLinkResult __nvJitLinkGetLinkedCubin_12_9(
    nvJitLinkHandle handle, void *cubin);
nvJitLinkResult __nvJitLinkGetLinkedPtxSize_12_9(
    nvJitLinkHandle handle, size_t *size);
nvJitLinkResult __nvJitLinkGetLinkedPtx_12_9(
    nvJitLinkHandle handle, char *ptx);
nvJitLinkResult __nvJitLinkGetErrorLogSize_12_9(
    nvJitLinkHandle handle, size_t *size);
nvJitLinkResult __nvJitLinkGetErrorLog_12_9(
    nvJitLinkHandle handle, char *log);
nvJitLinkResult __nvJitLinkGetInfoLogSize_12_9(
    nvJitLinkHandle handle, size_t *size);
nvJitLinkResult __nvJitLinkGetInfoLog_12_9(
    nvJitLinkHandle handle, char *log);
nvJitLinkResult nvJitLinkVersion(unsigned int *major, unsigned int *minor);

#ifndef NVJITLINK_NO_INLINE
static inline nvJitLinkResult
nvJitLinkCreate(nvJitLinkHandle *handle, uint32_t numOptions,
                const char **options)
{
    return __nvJitLinkCreate_12_9(handle, numOptions, options);
}

static inline nvJitLinkResult
nvJitLinkDestroy(nvJitLinkHandle *handle)
{
    return __nvJitLinkDestroy_12_9(handle);
}

static inline nvJitLinkResult
nvJitLinkAddData(nvJitLinkHandle handle, nvJitLinkInputType inputType,
                 const void *data, size_t size, const char *name)
{
    return __nvJitLinkAddData_12_9(handle, inputType, data, size, name);
}

static inline nvJitLinkResult
nvJitLinkAddFile(nvJitLinkHandle handle, nvJitLinkInputType inputType,
                 const char *fileName)
{
    return __nvJitLinkAddFile_12_9(handle, inputType, fileName);
}

static inline nvJitLinkResult
nvJitLinkComplete(nvJitLinkHandle handle)
{
    return __nvJitLinkComplete_12_9(handle);
}

static inline nvJitLinkResult
nvJitLinkGetLinkedCubinSize(nvJitLinkHandle handle, size_t *size)
{
    return __nvJitLinkGetLinkedCubinSize_12_9(handle, size);
}

static inline nvJitLinkResult
nvJitLinkGetLinkedCubin(nvJitLinkHandle handle, void *cubin)
{
    return __nvJitLinkGetLinkedCubin_12_9(handle, cubin);
}

static inline nvJitLinkResult
nvJitLinkGetLinkedPtxSize(nvJitLinkHandle handle, size_t *size)
{
    return __nvJitLinkGetLinkedPtxSize_12_9(handle, size);
}

static inline nvJitLinkResult
nvJitLinkGetLinkedPtx(nvJitLinkHandle handle, char *ptx)
{
    return __nvJitLinkGetLinkedPtx_12_9(handle, ptx);
}

static inline nvJitLinkResult
nvJitLinkGetErrorLogSize(nvJitLinkHandle handle, size_t *size)
{
    return __nvJitLinkGetErrorLogSize_12_9(handle, size);
}

static inline nvJitLinkResult
nvJitLinkGetErrorLog(nvJitLinkHandle handle, char *log)
{
    return __nvJitLinkGetErrorLog_12_9(handle, log);
}

static inline nvJitLinkResult
nvJitLinkGetInfoLogSize(nvJitLinkHandle handle, size_t *size)
{
    return __nvJitLinkGetInfoLogSize_12_9(handle, size);
}

static inline nvJitLinkResult
nvJitLinkGetInfoLog(nvJitLinkHandle handle, char *log)
{
    return __nvJitLinkGetInfoLog_12_9(handle, log);
}
#endif

#ifdef __cplusplus
}
#endif

#endif /* nvJitLink_INCLUDED */
