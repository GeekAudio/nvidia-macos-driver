#include <cuda_runtime.h>

#include "cuda_subset.h"
#include "fatbin_image.h"
#include "cupti_activity_bridge.h"
#include "runtime_internal.h"

#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_LEGACY_MAX_ARGUMENTS 256u
#define CUDA_LEGACY_MAX_PARAMETER_BYTES 65536u

typedef struct CudaRegistration CudaRegistration;
typedef struct nvk_cuda_registered_module CudaRegisteredModule;

typedef struct CudaKernelRegistration {
    const char *host_function;
    char *device_function;
    CUcontext context;
    CUfunction function;
    struct CudaKernelRegistration *next;
} CudaKernelRegistration;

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
    struct nvk_fatbin_module_image image;
    CUlibrary library;
    bool unregister_pending;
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

static CudaRegistration *find_registration_locked(void **handle)
{
    for (CudaRegistration *item = g_registrations; item; item = item->next)
        if (item->handle == handle && !item->unregister_pending)
            return item;
    return NULL;
}

static CudaKernelRegistration *find_kernel_locked(CudaRegistration *registration,
                                                   const void *host_function)
{
    if (registration->unregister_pending)
        return NULL;
    for (CudaKernelRegistration *item = registration->kernels; item; item = item->next)
        if ((const void *)item->host_function == host_function)
            return item;
    return NULL;
}

static bool has_registered_host_kernel(const void *host_function)
{
    bool found = false;
    pthread_mutex_lock(&g_registration_lock);
    for (CudaRegistration *registration = g_registrations;
         registration; registration = registration->next) {
        if (find_kernel_locked(registration, host_function)) {
            found = true;
            break;
        }
    }
    pthread_mutex_unlock(&g_registration_lock);
    return found;
}

static CudaGlobalRegistration *find_global_locked(CudaRegistration *registration,
                                                   const void *host_variable)
{
    if (registration->unregister_pending)
        return NULL;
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
    case CUDA_ERROR_INVALID_PTX:
        return cudaErrorInvalidPtx;
    case CUDA_ERROR_JIT_COMPILER_NOT_FOUND:
        return cudaErrorJitCompilerNotFound;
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
    case CUDA_ERROR_NOT_PERMITTED:
        return cudaErrorNotPermitted;
    default:
        return nvkCudaRuntimeFromDriver(result);
    }
}

void **__cudaRegisterFatBinary(void *fat_binary_wrapper)
{
    struct nvk_fatbin_module_image selected = {0};
    CudaRegistration *registration;
    CUresult result = nvkCuSelectFatbinImage(fat_binary_wrapper, &selected);

    if (result != CUDA_SUCCESS) {
        free(selected.storage);
        nvkCudaRuntimeSetLastError(map_driver_error(result));
        return NULL;
    }

    registration = calloc(1, sizeof(*registration));
    if (!registration) {
        free(selected.storage);
        nvkCudaRuntimeSetLastError(cudaErrorMemoryAllocation);
        return NULL;
    }

    /* The compiler wrapper can disappear when its host module is unloaded. */
    registration->image = selected;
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

/* Unload ordinary modules while retaining enough state to retry a partial
 * teardown if context synchronization or stream capture prevents an unload. */
static CUresult unload_registered_modules_locked(CudaRegistration *registration)
{
    CudaRegisteredModule **link = &registration->modules;
    while (*link) {
        CudaRegisteredModule *loaded = *link;
        unsigned long long context_id = 0;
        CUresult result = cuCtxGetId(loaded->context, &context_id);
        if (result == CUDA_ERROR_INVALID_CONTEXT ||
            result == CUDA_ERROR_CONTEXT_IS_DESTROYED) {
            *link = loaded->next;
            free(loaded);
            continue;
        }
        if (result != CUDA_SUCCESS)
            return result;

        CUcontext current = NULL;
        result = cuCtxGetCurrent(&current);
        if (result != CUDA_SUCCESS)
            return result;
        bool pushed = current != loaded->context;
        if (pushed) {
            result = cuCtxPushCurrent_v2(loaded->context);
            if (result != CUDA_SUCCESS)
                return result;
        }

        result = cuModuleUnload(loaded->module);
        CUresult pop_result = CUDA_SUCCESS;
        if (pushed) {
            CUcontext popped = NULL;
            pop_result = cuCtxPopCurrent_v2(&popped);
            if (pop_result == CUDA_SUCCESS && popped != loaded->context)
                pop_result = CUDA_ERROR_INVALID_CONTEXT;
        }

        if (result == CUDA_SUCCESS) {
            *link = loaded->next;
            free(loaded);
        } else {
            return result;
        }
        if (pop_result != CUDA_SUCCESS)
            return pop_result;
    }
    return CUDA_SUCCESS;
}

static void free_registration(CudaRegistration *registration)
{
    CudaKernelRegistration *kernel = registration->kernels;
    CudaGlobalRegistration *global = registration->globals;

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
    free(registration->image.storage);
    free(registration);
}

void __cudaUnregisterFatBinary(void **fat_binary_handle)
{
    CudaRegistration **link;
    CudaRegistration *removed = NULL;
    cudaError_t error = cudaSuccess;

    pthread_mutex_lock(&g_registration_lock);
    for (link = &g_registrations; *link; link = &(*link)->next) {
        if ((*link)->handle != fat_binary_handle)
            continue;
        CudaRegistration *registration = *link;
        registration->unregister_pending = true;
        CUresult result = CUDA_SUCCESS;
        if (registration->library) {
            result = nvkCuRuntimeLibraryUnload(registration->library);
            if (result == CUDA_SUCCESS)
                registration->library = NULL;
        }
        if (result == CUDA_SUCCESS)
            result = unload_registered_modules_locked(registration);
        if (result != CUDA_SUCCESS) {
            error = map_driver_error(result);
            break;
        }

        removed = registration;
        *link = removed->next;
        removed->next = NULL;
        break;
    }
    pthread_mutex_unlock(&g_registration_lock);

    if (!removed) {
        nvkCudaRuntimeSetLastError(error != cudaSuccess ? error :
                                   cudaErrorInvalidResourceHandle);
        return;
    }

    free_registration(removed);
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
        result = nvkCuModuleLoadFatbinImage(&loaded->module, &registration->image);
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

static cudaError_t resolve_registration_module_locked(CudaRegistration *registration,
                                                      CUcontext current,
                                                      CUmodule *module)
{
    if (!registration || !module)
        return cudaErrorInvalidValue;
    if (!registration->library)
        return resolve_registered_module_locked(registration, current, module);

    CUcontext active = NULL;
    CUresult result = cuCtxGetCurrent(&active);
    if (result != CUDA_SUCCESS)
        return map_driver_error(result);
    if (active != current)
        return cudaErrorInvalidResourceHandle;
    return map_driver_error(cuLibraryGetModule(module, registration->library));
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
    cudaError_t error = resolve_registration_module_locked(registration, current,
                                                           &module);
    if (error != cudaSuccess) {
        const char *example =
            registration->kernels ? registration->kernels->device_function : "(none)";
        fprintf(stderr,
                "cuda_subset diagnostic: module resolve failed for kernel '%s' "
                "(module example '%s', image %zu bytes): %s\n",
                kernel->device_function, example, registration->image.size,
                cudaGetErrorString(error));
        return error;
    }

    CUfunction function;
    result = cuModuleGetFunction(&function, module, kernel->device_function);
    if (result == CUDA_SUCCESS) {
        kernel->context = current;
        kernel->function = function;
    } else {
        fprintf(stderr,
                "cuda_subset diagnostic: module function lookup failed for kernel "
                "'%s' (image %zu bytes): %s\n",
                kernel->device_function, registration->image.size,
                cudaGetErrorString(map_driver_error(result)));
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
    error = resolve_registration_module_locked(owner, current, &module);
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
cudaError_t nvkCudaRuntimeWithFunctionEx(
    const void *host_function,
    cudaError_t (*operation)(CUfunction function,
                             NvkCudaGraphRuntimeFunctionKind kind,
                             void *data),
    void *data)
{
    CudaRegistration *registration = NULL;
    CudaKernelRegistration *kernel = NULL;
    cudaError_t result;

    if (!host_function || !operation)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);

    if (!has_registered_host_kernel(host_function)) {
        CUlibrary library = NULL;
        CUresult driver_result = cuKernelGetLibrary(&library,
                                                     (CUkernel)host_function);
        if (driver_result == CUDA_SUCCESS) {
            result = cuda_runtime_ensure_context();
            if (result != cudaSuccess)
                return nvkCudaRuntimeSetLastError(result);

            CUfunction function = NULL;
            driver_result = cuKernelGetFunction(&function,
                                                 (CUkernel)host_function);
            result = driver_result == CUDA_SUCCESS
                ? operation(function, NVK_CUDA_GRAPH_RUNTIME_FUNCTION_KERNEL,
                            data) : map_driver_error(driver_result);
            return nvkCudaRuntimeSetLastError(result);
        }
        if (driver_result != CUDA_ERROR_INVALID_HANDLE &&
            driver_result != CUDA_ERROR_INVALID_VALUE)
            return nvkCudaRuntimeSetLastError(map_driver_error(driver_result));
    }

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
            result = operation(kernel->function,
                               NVK_CUDA_GRAPH_RUNTIME_FUNCTION_HOST, data);
    }
    pthread_mutex_unlock(&g_registration_lock);
    return nvkCudaRuntimeSetLastError(result);
}

struct RuntimeFunctionLegacyCallback {
    cudaError_t (*operation)(CUfunction function, void *data);
    void *data;
};

static cudaError_t runtime_function_legacy_callback(
    CUfunction function, NvkCudaGraphRuntimeFunctionKind kind, void *opaque)
{
    struct RuntimeFunctionLegacyCallback *callback = opaque;
    (void)kind;
    return callback->operation(function, callback->data);
}

cudaError_t nvkCudaRuntimeWithFunction(
    const void *host_function,
    cudaError_t (*operation)(CUfunction function, void *data),
    void *data)
{
    if (!operation)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    struct RuntimeFunctionLegacyCallback callback = {
        .operation = operation,
        .data = data
    };
    return nvkCudaRuntimeWithFunctionEx(host_function,
                                        runtime_function_legacy_callback,
                                        &callback);
}

static void free_registered_module_tracking(CudaRegistration *registration)
{
    while (registration->modules) {
        CudaRegisteredModule *module = registration->modules;
        registration->modules = module->next;
        free(module);
    }
}

static cudaError_t prune_stale_registered_modules_locked(
    CudaRegistration *registration)
{
    CudaRegisteredModule **link = &registration->modules;
    while (*link) {
        unsigned long long context_id = 0;
        CUresult result = cuCtxGetId((*link)->context, &context_id);
        if (result == CUDA_ERROR_INVALID_CONTEXT ||
            result == CUDA_ERROR_CONTEXT_IS_DESTROYED) {
            CudaRegisteredModule *stale = *link;
            *link = stale->next;
            free(stale);
            continue;
        }
        if (result != CUDA_SUCCESS)
            return map_driver_error(result);
        link = &(*link)->next;
    }
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGetKernel(cudaKernel_t *kernel_out,
                                    const void *entry_function_address)
{
    if (!kernel_out || !entry_function_address)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);

    cudaError_t result = cuda_runtime_ensure_context();
    if (result != cudaSuccess)
        return nvkCudaRuntimeSetLastError(result);

    CUcontext current = NULL;
    CUresult driver_result = cuCtxGetCurrent(&current);
    if (driver_result != CUDA_SUCCESS)
        return nvkCudaRuntimeSetLastError(map_driver_error(driver_result));

    pthread_mutex_lock(&g_registration_lock);
    CudaRegistration *registration = NULL;
    CudaKernelRegistration *registered_kernel = NULL;
    for (registration = g_registrations; registration;
         registration = registration->next) {
        registered_kernel = find_kernel_locked(registration,
                                               entry_function_address);
        if (registered_kernel)
            break;
    }

    if (!registration || !registered_kernel) {
        result = cudaErrorInvalidDeviceFunction;
        goto done;
    }

    if (!registration->library) {
        result = prune_stale_registered_modules_locked(registration);
        if (result != cudaSuccess)
            goto done;

        CUmodule current_module = NULL;
        result = resolve_registered_module_locked(registration, current,
                                                  &current_module);
        if (result != cudaSuccess)
            goto done;

        CUlibrary adopted_library = NULL;
        driver_result = nvkCuRuntimeLibraryAdopt(&adopted_library,
                                                  current_module,
                                                  registration->modules);
        if (driver_result != CUDA_SUCCESS) {
            result = map_driver_error(driver_result);
            goto done;
        }
        registration->library = adopted_library;
        free_registered_module_tracking(registration);
    }

    CUkernel driver_kernel = NULL;
    driver_result = cuLibraryGetKernel(&driver_kernel, registration->library,
                                       registered_kernel->device_function);
    if (driver_result == CUDA_SUCCESS)
        *kernel_out = (cudaKernel_t)driver_kernel;
    result = map_driver_error(driver_result);

done:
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

    if (!has_registered_host_kernel(function)) {
        CUlibrary library = NULL;
        CUresult driver_result = cuKernelGetLibrary(&library,
                                                    (CUkernel)function);
        if (driver_result == CUDA_SUCCESS) {
            size_t offset = 0;
            size_t size = 0;
            driver_result = cuKernelGetParamInfo((CUkernel)function, paramIndex,
                                                  &offset, &size);
            if (driver_result == CUDA_SUCCESS) {
                *paramOffset = offset;
                *paramSize = size;
            }
            return nvkCudaRuntimeSetLastError(map_driver_error(driver_result));
        }
        if (driver_result != CUDA_ERROR_INVALID_HANDLE &&
            driver_result != CUDA_ERROR_INVALID_VALUE)
            return nvkCudaRuntimeSetLastError(map_driver_error(driver_result));
    }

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

cudaError_t CUDARTAPI cudaFuncGetName(const char **name_out,
                                      const void *function)
{
    if (!name_out || !function)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);

    pthread_mutex_lock(&g_registration_lock);
    for (CudaRegistration *registration = g_registrations;
         registration; registration = registration->next) {
        CudaKernelRegistration *kernel = find_kernel_locked(registration, function);
        if (!kernel)
            continue;
        *name_out = kernel->device_function;
        pthread_mutex_unlock(&g_registration_lock);
        return nvkCudaRuntimeSetLastError(cudaSuccess);
    }
    pthread_mutex_unlock(&g_registration_lock);

    CUlibrary library = NULL;
    CUresult driver_result = cuKernelGetLibrary(&library, (CUkernel)function);
    if (driver_result == CUDA_SUCCESS) {
        const char *name = NULL;
        driver_result = cuKernelGetName(&name, (CUkernel)function);
        if (driver_result == CUDA_SUCCESS)
            *name_out = name;
        return nvkCudaRuntimeSetLastError(map_driver_error(driver_result));
    }
    if (driver_result != CUDA_ERROR_INVALID_HANDLE &&
        driver_result != CUDA_ERROR_INVALID_VALUE)
        return nvkCudaRuntimeSetLastError(map_driver_error(driver_result));
    return nvkCudaRuntimeSetLastError(cudaErrorInvalidDeviceFunction);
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
        if (item->library) {
            if (unload_modules)
                result = nvkCuRuntimeLibraryResetContext(item->library, context);
            if (result != CUDA_SUCCESS)
                break;
            for (CudaKernelRegistration *kernel = item->kernels;
                 kernel; kernel = kernel->next) {
                if (kernel->context == context) {
                    kernel->context = NULL;
                    kernel->function = NULL;
                }
            }
            continue;
        }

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

static CUresult launch_runtime_kernel(
    const void *runtime_token, NvkCudaGraphRuntimeFunctionKind token_kind,
    CUfunction function, unsigned int grid_x, unsigned int grid_y,
    unsigned int grid_z, unsigned int block_x, unsigned int block_y,
    unsigned int block_z, unsigned int shared_memory_bytes, CUstream stream,
    void **arguments, void **extra)
{
    NvkCudaGraphRuntimeFunctionToken previous = {0};
    nvkCudaGraphRuntimeFunctionScopeEnter(runtime_token, token_kind, &previous);
    CUresult result = cuLaunchKernel(function,
                                     grid_x, grid_y, grid_z,
                                     block_x, block_y, block_z,
                                     shared_memory_bytes, stream,
                                     arguments, extra);
    nvkCudaGraphRuntimeFunctionScopeLeave(&previous);
    return result;
}

static cudaError_t cuda_launch_legacy_impl(const char *host_stub)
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

    driver_result = launch_runtime_kernel(
        host_stub, NVK_CUDA_GRAPH_RUNTIME_FUNCTION_HOST, kernel->function,
        g_legacy_launch.grid.x, g_legacy_launch.grid.y, g_legacy_launch.grid.z,
        g_legacy_launch.block.x, g_legacy_launch.block.y, g_legacy_launch.block.z,
        (unsigned int)g_legacy_launch.shared_memory_bytes,
        g_legacy_launch.stream,
        parameter_count ? ordered_arguments : NULL, NULL);
    result = map_driver_error(driver_result);

unlock:
    pthread_mutex_unlock(&g_registration_lock);
done:
    for (size_t index = 0; index < CUDA_LEGACY_MAX_ARGUMENTS; ++index)
        free(padded_storage[index]);
    clear_legacy_launch();
    return nvkCudaRuntimeSetLastError(result);
}

cudaError_t cudaLaunch(const char *host_stub)
{
    struct nvk_cuda_activity_scope scope;
    nvkCudaActivityScopeBegin(&scope, NVK_CUPTI_ACTIVITY_KIND_RUNTIME, 13);
    cudaError_t result = cuda_launch_legacy_impl(host_stub);
    nvkCudaActivityScopeEnd(&scope, (uint32_t)result);
    return result;
}

static cudaError_t cuda_launch_kernel_impl(const void *function,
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

    CUresult driver_result;
    if (!has_registered_host_kernel(function)) {
        CUlibrary library = NULL;
        driver_result = cuKernelGetLibrary(&library, (CUkernel)function);
        if (driver_result == CUDA_SUCCESS) {
            /* Explicit streams identify their context and allow contextless
             * CUkernel launch. Runtime default streams need the current Runtime
             * context initialized before dispatching through the Driver API. */
            if (!stream || stream == cudaStreamLegacy ||
                stream == cudaStreamPerThread) {
                result = cuda_runtime_ensure_context();
                if (result != cudaSuccess)
                    return nvkCudaRuntimeSetLastError(result);
            }
            driver_result = launch_runtime_kernel(
                function, NVK_CUDA_GRAPH_RUNTIME_FUNCTION_KERNEL,
                (CUfunction)function,
                grid.x, grid.y, grid.z, block.x, block.y, block.z,
                (unsigned int)shared_memory_bytes,
                (CUstream)stream, arguments, NULL);
            return nvkCudaRuntimeSetLastError(map_driver_error(driver_result));
        }
        if (driver_result != CUDA_ERROR_INVALID_HANDLE &&
            driver_result != CUDA_ERROR_INVALID_VALUE)
            return nvkCudaRuntimeSetLastError(map_driver_error(driver_result));
    }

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

    driver_result = launch_runtime_kernel(
        function, NVK_CUDA_GRAPH_RUNTIME_FUNCTION_HOST, kernel->function,
        grid.x, grid.y, grid.z, block.x, block.y, block.z,
        (unsigned int)shared_memory_bytes, stream, arguments, NULL);
    pthread_mutex_unlock(&g_registration_lock);

    result = map_driver_error(driver_result);
    return nvkCudaRuntimeSetLastError(result);
}

static cudaError_t cuda_launch_kernel_with_cbid(
    uint32_t cbid, const void *function, dim3 grid, dim3 block,
    void **arguments, size_t shared_memory_bytes, cudaStream_t stream)
{
    struct nvk_cuda_activity_scope scope;
    nvkCudaActivityScopeBegin(&scope, NVK_CUPTI_ACTIVITY_KIND_RUNTIME, cbid);
    cudaError_t result = cuda_launch_kernel_impl(
        function, grid, block, arguments, shared_memory_bytes, stream);
    /* Runtime's registration lock is released by the implementation first.
     * CUPTI may deliver callbacks while appending this outermost scope. */
    nvkCudaActivityScopeEnd(&scope, (uint32_t)result);
    return result;
}

cudaError_t cudaLaunchKernel(const void *function,
                             dim3 grid,
                             dim3 block,
                             void **arguments,
                             size_t shared_memory_bytes,
                             cudaStream_t stream)
{
    return cuda_launch_kernel_with_cbid(
        NVK_CUPTI_RUNTIME_CID_CUDA_LAUNCH_KERNEL, function, grid, block,
        arguments, shared_memory_bytes, stream);
}

cudaError_t CUDARTAPI cudaLaunchKernel_ptsz(const void *function,
                                            dim3 grid,
                                            dim3 block,
                                            void **arguments,
                                            size_t shared_memory_bytes,
                                            cudaStream_t stream)
{
    return cuda_launch_kernel_with_cbid(
        NVK_CUPTI_RUNTIME_CID_CUDA_LAUNCH_KERNEL_PTSZ, function, grid, block,
        arguments, shared_memory_bytes,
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
                                    bool per_thread_default,
                                    uint32_t cbid)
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
    return cuda_launch_kernel_with_cbid(
        cbid, function, config->gridDim, config->blockDim, arguments,
        config->dynamicSmemBytes, stream);
}

cudaError_t CUDARTAPI cudaLaunchKernelExC(const cudaLaunchConfig_t *config,
                                          const void *function,
                                          void **arguments)
{
    return launch_kernel_ex(config, function, arguments, false,
                            NVK_CUPTI_RUNTIME_CID_CUDA_LAUNCH_KERNEL_EX_C);
}

cudaError_t CUDARTAPI cudaLaunchKernelExC_ptsz(const cudaLaunchConfig_t *config,
                                               const void *function,
                                               void **arguments)
{
    return launch_kernel_ex(config, function, arguments, true,
                            NVK_CUPTI_RUNTIME_CID_CUDA_LAUNCH_KERNEL_EX_C_PTSZ);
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
