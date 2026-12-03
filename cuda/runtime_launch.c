#include <cuda_runtime.h>

#include "cuda_subset.h"
#include "fatbin_image.h"
#include "runtime_internal.h"

#include <pthread.h>
#include <stdbool.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_FATBIN_WRAPPER_MAGIC UINT32_C(0x466243b1)
#define CUDA_FATBIN_VERSION 1
#define CUDA_FATBIN_HEADER_SIZE 16
#define CUDA_FATBIN_MAX_SIZE (256u * 1024u * 1024u)
#define CUDA_LEGACY_MAX_ARGUMENTS 256u
#define CUDA_LEGACY_MAX_PARAMETER_BYTES 65536u

typedef struct FatbinWrapper {
    uint32_t magic;
    uint32_t version;
    const uint8_t *data;
    const void *filename_or_fatbins;
} FatbinWrapper;

typedef struct CudaRegistration CudaRegistration;

typedef struct CudaKernelRegistration {
    const char *host_function;
    char *device_function;
    CUcontext context;
    CUfunction function;
    struct CudaKernelRegistration *next;
} CudaKernelRegistration;

typedef struct CudaRegisteredModule {
    CUcontext context;
    CUmodule module;
    struct CudaRegisteredModule *next;
} CudaRegisteredModule;

typedef struct CudaGlobalRegistration {
    const void *host_variable;
    char *device_name;
    size_t size;
    int external;
    int constant;
    int global;
    struct CudaGlobalRegistration *next;
} CudaGlobalRegistration;

struct CudaRegistration {
    void **handle;
    uint8_t *cubin;
    size_t cubin_size;
    CudaRegisteredModule *modules;
    CudaKernelRegistration *kernels;
    CudaGlobalRegistration *globals;
    CudaRegistration *next;
};

static pthread_mutex_t g_registration_lock = PTHREAD_MUTEX_INITIALIZER;
static CudaRegistration *g_registrations;

typedef struct CudaLegacyArgument {
    uint32_t offset;
    size_t size;
    void *bytes;
} CudaLegacyArgument;

typedef struct CudaLegacyLaunch {
    bool configured;
    dim3 grid;
    dim3 block;
    size_t shared_memory_bytes;
    cudaStream_t stream;
    size_t argument_count;
    CudaLegacyArgument arguments[CUDA_LEGACY_MAX_ARGUMENTS];
} CudaLegacyLaunch;

static _Thread_local CudaLegacyLaunch g_legacy_launch;

typedef struct CudaLaunchConfiguration {
    dim3 grid;
    dim3 block;
    size_t shared_memory_bytes;
    cudaStream_t stream;
    struct CudaLaunchConfiguration *previous;
} CudaLaunchConfiguration;

static _Thread_local CudaLaunchConfiguration *g_launch_configurations;

static uint32_t read_u32_le(const uint8_t *bytes)
{
    return (uint32_t)bytes[0] |
           ((uint32_t)bytes[1] << 8) |
           ((uint32_t)bytes[2] << 16) |
           ((uint32_t)bytes[3] << 24);
}

/* The input comes from a compiler-generated static fatbin wrapper. Its
 * declared size is still checked before any entry or payload is traversed. */
static CUresult find_sm86_cubin(const void *wrapper_pointer,
                                const uint8_t **cubin,
                                size_t *cubin_size)
{
    const FatbinWrapper *wrapper = wrapper_pointer;
    const uint8_t *fatbin;
    uint16_t header_size;
    uint64_t fat_size;
    uint64_t total_size;

    if (!wrapper || !cubin || !cubin_size)
        return CUDA_ERROR_INVALID_VALUE;

    if (wrapper->magic != CUDA_FATBIN_WRAPPER_MAGIC)
        return CUDA_ERROR_INVALID_IMAGE;
    if (wrapper->version != 1)
        return CUDA_ERROR_NOT_SUPPORTED;
    if (!wrapper->data)
        return CUDA_ERROR_INVALID_IMAGE;

    fatbin = wrapper->data;
    header_size = (uint16_t)fatbin[6] | ((uint16_t)fatbin[7] << 8);
    fat_size = (uint64_t)read_u32_le(fatbin + 8) |
               ((uint64_t)read_u32_le(fatbin + 12) << 32);
    if (header_size < CUDA_FATBIN_HEADER_SIZE || header_size > 4096 ||
        fat_size == 0 || fat_size > CUDA_FATBIN_MAX_SIZE ||
        fat_size > SIZE_MAX - header_size)
        return CUDA_ERROR_INVALID_IMAGE;

    total_size = (uint64_t)header_size + fat_size;
    if (total_size > SIZE_MAX)
        return CUDA_ERROR_INVALID_IMAGE;

    switch (nvk_fatbin_find_cubin(fatbin, (size_t)total_size, cubin, cubin_size)) {
    case NVK_FATBIN_IMAGE_SUCCESS:
        return CUDA_SUCCESS;
    case NVK_FATBIN_IMAGE_UNSUPPORTED:
        return CUDA_ERROR_NOT_SUPPORTED;
    default:
        return CUDA_ERROR_INVALID_IMAGE;
    }
}

static CudaRegistration *find_registration_locked(void **handle)
{
    for (CudaRegistration *item = g_registrations; item; item = item->next)
        if (item->handle == handle)
            return item;
    return NULL;
}

static CudaKernelRegistration *find_kernel_locked(CudaRegistration *registration,
                                                   const void *host_function)
{
    for (CudaKernelRegistration *item = registration->kernels; item; item = item->next)
        if ((const void *)item->host_function == host_function)
            return item;
    return NULL;
}

static CudaGlobalRegistration *find_global_locked(CudaRegistration *registration,
                                                   const void *host_variable)
{
    for (CudaGlobalRegistration *item = registration->globals; item; item = item->next)
        if (item->host_variable == host_variable)
            return item;
    return NULL;
}

static cudaError_t map_driver_error(CUresult result)
{
    switch (result) {
    case CUDA_SUCCESS:
        return cudaSuccess;
    case CUDA_ERROR_INVALID_VALUE:
        return cudaErrorInvalidValue;
    case CUDA_ERROR_OUT_OF_MEMORY:
        return cudaErrorMemoryAllocation;
    case CUDA_ERROR_NO_DEVICE:
        return cudaErrorNoDevice;
    case CUDA_ERROR_INVALID_DEVICE:
        return cudaErrorInvalidDevice;
    case CUDA_ERROR_INVALID_IMAGE:
    case CUDA_ERROR_NOT_FOUND:
        return cudaErrorInvalidDeviceFunction;
    case CUDA_ERROR_INVALID_CONTEXT:
    case CUDA_ERROR_NOT_INITIALIZED:
        return cudaErrorDeviceUninitialized;
    case CUDA_ERROR_CONTEXT_IS_DESTROYED:
        return cudaErrorContextIsDestroyed;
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

void **__cudaRegisterFatBinary(void *fat_binary_wrapper)
{
    const uint8_t *image = NULL;
    size_t image_size = 0;
    CudaRegistration *registration;
    CUresult result = find_sm86_cubin(fat_binary_wrapper, &image, &image_size);

    if (result != CUDA_SUCCESS) {
        nvkCudaRuntimeSetLastError(map_driver_error(result));
        return NULL;
    }

    registration = calloc(1, sizeof(*registration));
    if (!registration) {
        nvkCudaRuntimeSetLastError(cudaErrorMemoryAllocation);
        return NULL;
    }

    registration->cubin = malloc(image_size);
    if (!registration->cubin) {
        free(registration);
        nvkCudaRuntimeSetLastError(cudaErrorMemoryAllocation);
        return NULL;
    }
    memcpy(registration->cubin, image, image_size);
    registration->cubin_size = image_size;
    registration->handle = (void **)registration;

    pthread_mutex_lock(&g_registration_lock);
    registration->next = g_registrations;
    g_registrations = registration;
    pthread_mutex_unlock(&g_registration_lock);

    nvkCudaRuntimeSetLastError(cudaSuccess);
    return registration->handle;
}

void __cudaRegisterFatBinaryEnd(void **fat_binary_handle)
{
    pthread_mutex_lock(&g_registration_lock);
    bool valid = find_registration_locked(fat_binary_handle) != NULL;
    pthread_mutex_unlock(&g_registration_lock);
    nvkCudaRuntimeSetLastError(valid ? cudaSuccess : cudaErrorInvalidResourceHandle);
}

void __cudaRegisterFunction(void **fat_binary_handle,
                            const char *host_function,
                            char *device_function,
                            const char *device_name,
                            int thread_limit,
                            uint3 *thread_id,
                            uint3 *block_id,
                            dim3 *block_dimension,
                            dim3 *grid_dimension,
                            int *warp_size)
{
    CudaRegistration *registration;
    CudaKernelRegistration *kernel;
    const char *name = device_name && *device_name ? device_name : device_function;

    (void)thread_limit;
    (void)thread_id;
    (void)block_id;
    (void)block_dimension;
    (void)grid_dimension;
    (void)warp_size;

    if (!host_function || !name || !*name) {
        nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
        return;
    }

    kernel = calloc(1, sizeof(*kernel));
    if (!kernel) {
        nvkCudaRuntimeSetLastError(cudaErrorMemoryAllocation);
        return;
    }
    size_t name_size = strlen(name) + 1;
    kernel->device_function = malloc(name_size);
    if (!kernel->device_function) {
        free(kernel);
        nvkCudaRuntimeSetLastError(cudaErrorMemoryAllocation);
        return;
    }
    memcpy(kernel->device_function, name, name_size);
    kernel->host_function = host_function;

    pthread_mutex_lock(&g_registration_lock);
    registration = find_registration_locked(fat_binary_handle);
    if (!registration) {
        pthread_mutex_unlock(&g_registration_lock);
        free(kernel->device_function);
        free(kernel);
        nvkCudaRuntimeSetLastError(cudaErrorInvalidResourceHandle);
        return;
    }

    CudaKernelRegistration *existing = find_kernel_locked(registration, host_function);
    if (existing) {
        if (strcmp(existing->device_function, kernel->device_function) == 0) {
            pthread_mutex_unlock(&g_registration_lock);
            free(kernel->device_function);
            free(kernel);
            nvkCudaRuntimeSetLastError(cudaSuccess);
            return;
        }
        pthread_mutex_unlock(&g_registration_lock);
        free(kernel->device_function);
        free(kernel);
        nvkCudaRuntimeSetLastError(cudaErrorInvalidDeviceFunction);
        return;
    }

    kernel->next = registration->kernels;
    registration->kernels = kernel;
    pthread_mutex_unlock(&g_registration_lock);
    nvkCudaRuntimeSetLastError(cudaSuccess);
}

void CUDARTAPI __cudaRegisterVar(void **fat_binary_handle,
                                char *host_variable,
                                char *device_address,
                                const char *device_name,
                                int external,
                                size_t size,
                                int constant,
                                int global)
{
    const char *name = device_name && *device_name ? device_name : device_address;
    CudaGlobalRegistration *item;
    CudaRegistration *registration;

    if (!fat_binary_handle || !host_variable || !name || !*name) {
        nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
        return;
    }

    item = calloc(1, sizeof(*item));
    if (!item) {
        nvkCudaRuntimeSetLastError(cudaErrorMemoryAllocation);
        return;
    }
    size_t name_size = strlen(name) + 1;
    item->device_name = malloc(name_size);
    if (!item->device_name) {
        free(item);
        nvkCudaRuntimeSetLastError(cudaErrorMemoryAllocation);
        return;
    }
    memcpy(item->device_name, name, name_size);
    item->host_variable = host_variable;
    item->size = size;
    item->external = external;
    item->constant = constant;
    item->global = global;

    pthread_mutex_lock(&g_registration_lock);
    registration = find_registration_locked(fat_binary_handle);
    if (!registration) {
        pthread_mutex_unlock(&g_registration_lock);
        free(item->device_name);
        free(item);
        nvkCudaRuntimeSetLastError(cudaErrorInvalidResourceHandle);
        return;
    }

    CudaGlobalRegistration *existing = find_global_locked(registration, host_variable);
    if (existing) {
        bool identical = existing->size == item->size &&
                         existing->external == item->external &&
                         existing->constant == item->constant &&
                         existing->global == item->global &&
                         strcmp(existing->device_name, item->device_name) == 0;
        pthread_mutex_unlock(&g_registration_lock);
        free(item->device_name);
        free(item);
        nvkCudaRuntimeSetLastError(identical ? cudaSuccess : cudaErrorInvalidSymbol);
        return;
    }

    item->next = registration->globals;
    registration->globals = item;
    pthread_mutex_unlock(&g_registration_lock);
    nvkCudaRuntimeSetLastError(cudaSuccess);
}

static void destroy_registration(CudaRegistration *registration)
{
    CudaKernelRegistration *kernel = registration->kernels;
    CudaGlobalRegistration *global = registration->globals;

    while (registration->modules) {
        CudaRegisteredModule *loaded = registration->modules;
        CUcontext current;
        if (cuCtxGetCurrent(&current) == CUDA_SUCCESS) {
            if (current == loaded->context) {
                (void)cuModuleUnload(loaded->module);
            } else if (cuCtxPushCurrent_v2(loaded->context) == CUDA_SUCCESS) {
                (void)cuModuleUnload(loaded->module);
                (void)cuCtxPopCurrent_v2(&current);
            }
        }
        registration->modules = loaded->next;
        free(loaded);
    }

    while (kernel) {
        CudaKernelRegistration *next = kernel->next;
        free(kernel->device_function);
        free(kernel);
        kernel = next;
    }
    while (global) {
        CudaGlobalRegistration *next = global->next;
        free(global->device_name);
        free(global);
        global = next;
    }
    free(registration->cubin);
    free(registration);
}

void __cudaUnregisterFatBinary(void **fat_binary_handle)
{
    CudaRegistration **link;
    CudaRegistration *removed = NULL;

    pthread_mutex_lock(&g_registration_lock);
    for (link = &g_registrations; *link; link = &(*link)->next) {
        if ((*link)->handle != fat_binary_handle)
            continue;
        removed = *link;
        *link = removed->next;
        break;
    }
    pthread_mutex_unlock(&g_registration_lock);

    if (!removed) {
        nvkCudaRuntimeSetLastError(cudaErrorInvalidResourceHandle);
        return;
    }

    destroy_registration(removed);
    nvkCudaRuntimeSetLastError(cudaSuccess);
}

static cudaError_t resolve_registered_module_locked(CudaRegistration *registration,
                                                    CUcontext current,
                                                    CUmodule *module)
{
    CUresult result;
    if (!registration || !module)
        return cudaErrorInvalidValue;

    CudaRegisteredModule **link = &registration->modules;
    while (*link && (*link)->context != current) {
        unsigned long long context_id;
        if (cuCtxGetId((*link)->context, &context_id) == CUDA_ERROR_INVALID_CONTEXT) {
            CudaRegisteredModule *stale = *link;
            *link = stale->next;
            free(stale);
        } else {
            link = &(*link)->next;
        }
    }

    if (!*link) {
        CudaRegisteredModule *loaded = calloc(1, sizeof(*loaded));
        if (!loaded)
            return cudaErrorMemoryAllocation;
        result = nvkCuModuleLoadCubin(&loaded->module, registration->cubin,
                                      registration->cubin_size);
        if (result != CUDA_SUCCESS) {
            free(loaded);
            return map_driver_error(result);
        }
        loaded->context = current;
        *link = loaded;
    }

    *module = (*link)->module;
    return cudaSuccess;
}

static cudaError_t resolve_kernel_function_locked(CudaRegistration *registration,
                                                  CudaKernelRegistration *kernel)
{
    CUcontext current;
    CUresult result = cuCtxGetCurrent(&current);
    if (result != CUDA_SUCCESS)
        return map_driver_error(result);
    if (kernel->context == current && kernel->function)
        return cudaSuccess;

    CUmodule module;
    cudaError_t error = resolve_registered_module_locked(registration, current, &module);
    if (error != cudaSuccess)
        return error;

    CUfunction function;
    result = cuModuleGetFunction(&function, module, kernel->device_function);
    if (result == CUDA_SUCCESS) {
        kernel->context = current;
        kernel->function = function;
    }
    return map_driver_error(result);
}

cudaError_t nvkCudaRuntimeWithGlobal(
    const void *host_variable,
    cudaError_t (*operation)(CUdeviceptr address, size_t size, void *data),
    void *data)
{
    CudaRegistration *owner = NULL;
    CudaGlobalRegistration *global = NULL;
    CUcontext current;
    CUresult driver_result;
    cudaError_t error;

    if (!host_variable || !operation)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);

    error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return nvkCudaRuntimeSetLastError(error);

    driver_result = cuCtxGetCurrent(&current);
    if (driver_result != CUDA_SUCCESS)
        return nvkCudaRuntimeSetLastError(map_driver_error(driver_result));

    pthread_mutex_lock(&g_registration_lock);
    for (CudaRegistration *registration = g_registrations;
         registration; registration = registration->next) {
        CudaGlobalRegistration *candidate = find_global_locked(registration,
                                                                host_variable);
        if (!candidate)
            continue;
        if (owner) {
            owner = NULL;
            global = NULL;
            error = cudaErrorInvalidSymbol;
            goto done;
        }
        owner = registration;
        global = candidate;
    }

    if (!owner || !global) {
        error = cudaErrorInvalidSymbol;
        goto done;
    }

    CUmodule module;
    error = resolve_registered_module_locked(owner, current, &module);
    if (error != cudaSuccess)
        goto done;

    CUdeviceptr address = 0;
    size_t symbol_size = 0;
    driver_result = cuModuleGetGlobal_v2(&address, &symbol_size, module,
                                         global->device_name);
    if (driver_result == CUDA_ERROR_NOT_FOUND) {
        error = cudaErrorInvalidSymbol;
        goto done;
    }
    if (driver_result != CUDA_SUCCESS) {
        error = map_driver_error(driver_result);
        goto done;
    }
    if (!address || !symbol_size ||
        (global->size != 0 && global->size != symbol_size)) {
        error = cudaErrorInvalidSymbol;
        goto done;
    }

    error = operation(address, symbol_size, data);

done:
    pthread_mutex_unlock(&g_registration_lock);
    return nvkCudaRuntimeSetLastError(error);
}

/* Invoke internal queries while registration_lock keeps the owning module alive. */
cudaError_t nvkCudaRuntimeWithFunction(
    const void *host_function,
    cudaError_t (*operation)(CUfunction function, void *data),
    void *data)
{
    CudaRegistration *registration = NULL;
    CudaKernelRegistration *kernel = NULL;
    cudaError_t result;

    if (!host_function || !operation)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);

    result = cuda_runtime_ensure_context();
    if (result != cudaSuccess)
        return nvkCudaRuntimeSetLastError(result);

    pthread_mutex_lock(&g_registration_lock);
    for (registration = g_registrations; registration; registration = registration->next) {
        kernel = find_kernel_locked(registration, host_function);
        if (kernel)
            break;
    }
    if (!registration || !kernel) {
        result = cudaErrorInvalidDeviceFunction;
    } else {
        result = resolve_kernel_function_locked(registration, kernel);
        if (result == cudaSuccess)
            result = operation(kernel->function, data);
    }
    pthread_mutex_unlock(&g_registration_lock);
    return nvkCudaRuntimeSetLastError(result);
}

struct CudaRuntimeParamInfoQuery {
    size_t param_index;
    size_t *param_offset;
    size_t *param_size;
};

static cudaError_t query_function_param_info(CUfunction function, void *data)
{
    struct CudaRuntimeParamInfoQuery *query = data;
    return map_driver_error(cuFuncGetParamInfo(function, query->param_index,
                                                query->param_offset,
                                                query->param_size));
}

cudaError_t CUDARTAPI cudaFuncGetParamInfo(const void *function,
                                           size_t paramIndex,
                                           size_t *paramOffset,
                                           size_t *paramSize)
{
    if (!function || !paramOffset || !paramSize)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);

    struct CudaRuntimeParamInfoQuery query = {
        .param_index = paramIndex,
        .param_offset = paramOffset,
        .param_size = paramSize
    };
    cudaError_t result = nvkCudaRuntimeWithFunction(function,
                                                     query_function_param_info,
                                                     &query);
    /* The Runtime API documents invalid queries as cudaErrorInvalidValue. */
    if (result == cudaErrorInvalidDeviceFunction)
        result = cudaErrorInvalidValue;
    return nvkCudaRuntimeSetLastError(result);
}

static void clear_legacy_launch(void)
{
    for (size_t index = 0; index < g_legacy_launch.argument_count; ++index)
        free(g_legacy_launch.arguments[index].bytes);
    memset(&g_legacy_launch, 0, sizeof(g_legacy_launch));
}

cudaError_t nvkCudaRuntimeResetLaunchState(CUcontext context, bool unload_modules)
{
    CUresult result = CUDA_SUCCESS;
    pthread_mutex_lock(&g_registration_lock);
    for (CudaRegistration *item = g_registrations; item && result == CUDA_SUCCESS;
         item = item->next) {
        CudaRegisteredModule **link = &item->modules;
        while (*link && (*link)->context != context)
            link = &(*link)->next;
        if (!*link)
            continue;
        CudaRegisteredModule *loaded = *link;
        if (unload_modules)
            result = cuModuleUnload(loaded->module);
        if (result != CUDA_SUCCESS)
            break;
        *link = loaded->next;
        free(loaded);
        for (CudaKernelRegistration *kernel = item->kernels; kernel; kernel = kernel->next) {
            if (kernel->context == context) {
                kernel->context = NULL;
                kernel->function = NULL;
            }
        }
    }
    pthread_mutex_unlock(&g_registration_lock);
    if (result != CUDA_SUCCESS)
        return map_driver_error(result);

    clear_legacy_launch();
    while (g_launch_configurations) {
        CudaLaunchConfiguration *configuration = g_launch_configurations;
        g_launch_configurations = configuration->previous;
        free(configuration);
    }
    return cudaSuccess;
}

cudaError_t cudaConfigureCall(dim3 grid,
                              dim3 block,
                              size_t shared_memory_bytes,
                              cudaStream_t stream)
{
    clear_legacy_launch();
    if (!grid.x || !grid.y || !grid.z || !block.x || !block.y || !block.z ||
        shared_memory_bytes > UINT_MAX)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    g_legacy_launch.configured = true;
    g_legacy_launch.grid = grid;
    g_legacy_launch.block = block;
    g_legacy_launch.shared_memory_bytes = shared_memory_bytes;
    g_legacy_launch.stream = stream;
    return nvkCudaRuntimeSetLastError(cudaSuccess);
}

cudaError_t cudaSetupArgument(const void *argument, size_t size, size_t offset)
{
    CudaLegacyArgument *stored;

    if (!g_legacy_launch.configured || !argument || size == 0 ||
        size > CUDA_LEGACY_MAX_PARAMETER_BYTES ||
        offset > CUDA_LEGACY_MAX_PARAMETER_BYTES - size ||
        g_legacy_launch.argument_count == CUDA_LEGACY_MAX_ARGUMENTS)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);

    for (size_t index = 0; index < g_legacy_launch.argument_count; ++index) {
        const CudaLegacyArgument *previous = &g_legacy_launch.arguments[index];
        const size_t previous_end = (size_t)previous->offset + previous->size;
        const size_t current_end = offset + size;
        if (offset < previous_end && previous->offset < current_end)
            return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    }

    void *copy = malloc(size);
    if (!copy)
        return nvkCudaRuntimeSetLastError(cudaErrorMemoryAllocation);
    memcpy(copy, argument, size);

    stored = &g_legacy_launch.arguments[g_legacy_launch.argument_count++];
    stored->offset = (uint32_t)offset;
    stored->size = size;
    stored->bytes = copy;
    return nvkCudaRuntimeSetLastError(cudaSuccess);
}

cudaError_t cudaLaunch(const char *host_stub)
{
    CudaRegistration *registration = NULL;
    CudaKernelRegistration *kernel = NULL;
    void *ordered_arguments[CUDA_LEGACY_MAX_ARGUMENTS] = {0};
    void *padded_storage[CUDA_LEGACY_MAX_ARGUMENTS] = {0};
    bool argument_assigned[CUDA_LEGACY_MAX_ARGUMENTS] = {false};
    uint32_t parameter_count = 0;
    cudaError_t result = cudaSuccess;

    if (!g_legacy_launch.configured || !host_stub) {
        result = cudaErrorInvalidValue;
        goto done;
    }
    result = cuda_runtime_ensure_context();
    if (result != cudaSuccess)
        goto done;

    pthread_mutex_lock(&g_registration_lock);
    for (registration = g_registrations; registration; registration = registration->next) {
        kernel = find_kernel_locked(registration, host_stub);
        if (kernel)
            break;
    }
    if (!registration || !kernel) {
        result = cudaErrorInvalidDeviceFunction;
        goto unlock;
    }

    result = resolve_kernel_function_locked(registration, kernel);
    if (result != cudaSuccess)
        goto unlock;

    CUresult driver_result = nvkCuFunctionGetParameterCount(kernel->function,
                                                             &parameter_count);
    if (driver_result != CUDA_SUCCESS) {
        result = map_driver_error(driver_result);
        goto unlock;
    }
    if (parameter_count > CUDA_LEGACY_MAX_ARGUMENTS ||
        parameter_count != g_legacy_launch.argument_count) {
        result = cudaErrorInvalidValue;
        goto unlock;
    }

    for (size_t argument_index = 0;
         argument_index < g_legacy_launch.argument_count;
         ++argument_index) {
        const CudaLegacyArgument *argument = &g_legacy_launch.arguments[argument_index];
        bool matched = false;

        for (uint32_t ordinal = 0; ordinal < parameter_count; ++ordinal) {
            uint32_t expected_offset = 0;
            uint32_t expected_size = 0;
            driver_result = nvkCuFunctionGetParameterInfo(kernel->function,
                                                           ordinal,
                                                           &expected_offset,
                                                           &expected_size);
            if (driver_result != CUDA_SUCCESS) {
                result = map_driver_error(driver_result);
                goto unlock;
            }
            if (argument->offset != expected_offset)
                continue;
            if (argument_assigned[ordinal]) {
                result = cudaErrorInvalidValue;
                goto unlock;
            }
            if (expected_size == 0) {
                result = cudaErrorNotSupported;
                goto unlock;
            }
            if (argument->size > expected_size ||
                (argument->size != expected_size && expected_size != 4)) {
                result = cudaErrorInvalidValue;
                goto unlock;
            }
            argument_assigned[ordinal] = true;
            if (argument->size == expected_size) {
                ordered_arguments[ordinal] = argument->bytes;
            } else {
                padded_storage[ordinal] = calloc(1, expected_size);
                if (!padded_storage[ordinal]) {
                    result = cudaErrorMemoryAllocation;
                    goto unlock;
                }
                memcpy(padded_storage[ordinal], argument->bytes, argument->size);
                ordered_arguments[ordinal] = padded_storage[ordinal];
            }
            matched = true;
            break;
        }
        if (!matched) {
            result = cudaErrorInvalidValue;
            goto unlock;
        }
    }
    for (uint32_t ordinal = 0; ordinal < parameter_count; ++ordinal) {
        if (!argument_assigned[ordinal]) {
            result = cudaErrorInvalidValue;
            goto unlock;
        }
    }

    driver_result = cuLaunchKernel(kernel->function,
                                   g_legacy_launch.grid.x,
                                   g_legacy_launch.grid.y,
                                   g_legacy_launch.grid.z,
                                   g_legacy_launch.block.x,
                                   g_legacy_launch.block.y,
                                   g_legacy_launch.block.z,
                                   (unsigned int)g_legacy_launch.shared_memory_bytes,
                                   g_legacy_launch.stream,
                                   parameter_count ? ordered_arguments : NULL,
                                   NULL);
    result = map_driver_error(driver_result);

unlock:
    pthread_mutex_unlock(&g_registration_lock);
done:
    for (size_t index = 0; index < CUDA_LEGACY_MAX_ARGUMENTS; ++index)
        free(padded_storage[index]);
    clear_legacy_launch();
    return nvkCudaRuntimeSetLastError(result);
}

cudaError_t cudaLaunchKernel(const void *function,
                             dim3 grid,
                             dim3 block,
                             void **arguments,
                             size_t shared_memory_bytes,
                             cudaStream_t stream)
{
    CudaRegistration *registration = NULL;
    CudaKernelRegistration *kernel = NULL;
    cudaError_t result;

    if (!function || !grid.x || !grid.y || !grid.z ||
        !block.x || !block.y || !block.z)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    if (shared_memory_bytes > UINT_MAX)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    result = cuda_runtime_ensure_context();
    if (result != cudaSuccess)
        return nvkCudaRuntimeSetLastError(result);

    pthread_mutex_lock(&g_registration_lock);
    for (registration = g_registrations; registration; registration = registration->next) {
        kernel = find_kernel_locked(registration, function);
        if (kernel)
            break;
    }
    if (!registration || !kernel) {
        pthread_mutex_unlock(&g_registration_lock);
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidDeviceFunction);
    }

    result = resolve_kernel_function_locked(registration, kernel);
    if (result != cudaSuccess) {
        pthread_mutex_unlock(&g_registration_lock);
        return nvkCudaRuntimeSetLastError(result);
    }

    CUresult driver_result = cuLaunchKernel(kernel->function,
                                            grid.x, grid.y, grid.z,
                                            block.x, block.y, block.z,
                                            (unsigned int)shared_memory_bytes,
                                            stream, arguments, NULL);
    pthread_mutex_unlock(&g_registration_lock);

    result = map_driver_error(driver_result);
    return nvkCudaRuntimeSetLastError(result);
}

cudaError_t CUDARTAPI cudaLaunchKernel_ptsz(const void *function,
                                            dim3 grid,
                                            dim3 block,
                                            void **arguments,
                                            size_t shared_memory_bytes,
                                            cudaStream_t stream)
{
    return cudaLaunchKernel(function, grid, block, arguments,
                            shared_memory_bytes,
                            stream ? stream : cudaStreamPerThread);
}

unsigned CUDARTAPI __cudaPushCallConfiguration(dim3 grid,
                                               dim3 block,
                                               size_t shared_memory_bytes,
                                               struct CUstream_st *stream)
{
    CudaLaunchConfiguration *configuration;
    cudaError_t error = cudaSuccess;

    if (!grid.x || !grid.y || !grid.z || !block.x || !block.y || !block.z) {
        error = cudaErrorInvalidConfiguration;
    } else if (shared_memory_bytes > UINT_MAX) {
        error = cudaErrorInvalidValue;
    } else {
        configuration = malloc(sizeof(*configuration));
        if (!configuration) {
            error = cudaErrorMemoryAllocation;
        } else {
            configuration->grid = grid;
            configuration->block = block;
            configuration->shared_memory_bytes = shared_memory_bytes;
            configuration->stream = stream;
            configuration->previous = g_launch_configurations;
            g_launch_configurations = configuration;
        }
    }

    nvkCudaRuntimeSetLastError(error);
    return (unsigned)error;
}

cudaError_t CUDARTAPI __cudaPopCallConfiguration(dim3 *grid,
                                                 dim3 *block,
                                                 size_t *shared_memory_bytes,
                                                 void *stream)
{
    CudaLaunchConfiguration *configuration = g_launch_configurations;

    if (!grid || !block || !shared_memory_bytes || !stream)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    if (!configuration)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidConfiguration);

    *grid = configuration->grid;
    *block = configuration->block;
    *shared_memory_bytes = configuration->shared_memory_bytes;
    *(cudaStream_t *)stream = configuration->stream;
    g_launch_configurations = configuration->previous;
    free(configuration);
    return nvkCudaRuntimeSetLastError(cudaSuccess);
}

static cudaError_t launch_kernel_ex(const cudaLaunchConfig_t *config,
                                    const void *function,
                                    void **arguments,
                                    bool per_thread_default)
{
    if (!config || !function)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    if (!config->gridDim.x || !config->gridDim.y || !config->gridDim.z ||
        !config->blockDim.x || !config->blockDim.y || !config->blockDim.z)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidConfiguration);
    if (config->dynamicSmemBytes > UINT_MAX)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    if (config->numAttrs && !config->attrs)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);

    for (unsigned int index = 0; index < config->numAttrs; ++index) {
        const int attribute = (int)config->attrs[index].id;
        if (attribute == cudaLaunchAttributeIgnore)
            continue;
        if (attribute >= cudaLaunchAttributeAccessPolicyWindow &&
            attribute <= cudaLaunchAttributePreferredSharedMemoryCarveout)
            return nvkCudaRuntimeSetLastError(cudaErrorNotSupported);
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    }

    cudaStream_t stream = config->stream;
    if (per_thread_default && !stream)
        stream = cudaStreamPerThread;
    return cudaLaunchKernel(function, config->gridDim, config->blockDim,
                            arguments, config->dynamicSmemBytes, stream);
}

cudaError_t CUDARTAPI cudaLaunchKernelExC(const cudaLaunchConfig_t *config,
                                          const void *function,
                                          void **arguments)
{
    return launch_kernel_ex(config, function, arguments, false);
}

cudaError_t CUDARTAPI cudaLaunchKernelExC_ptsz(const cudaLaunchConfig_t *config,
                                               const void *function,
                                               void **arguments)
{
    return launch_kernel_ex(config, function, arguments, true);
}

cudaError_t CUDARTAPI cudaLaunchCooperativeKernel_ptsz(
    const void *function,
    dim3 grid,
    dim3 block,
    void **arguments,
    size_t shared_memory_bytes,
    cudaStream_t stream)
{
    return cudaLaunchCooperativeKernel(
        function, grid, block, arguments, shared_memory_bytes,
        stream ? stream : cudaStreamPerThread);
}
