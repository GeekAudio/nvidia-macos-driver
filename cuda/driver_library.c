#include "driver_library_internal.h"

#include "cuda_graph_internal.h"
#include "cubin_entries.h"
#include "driver_state_lock.h"
#include "module_image_internal.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

struct CUlib_st {
    CUlibrary handle;
    uint8_t *image;
    size_t size;
    char **names;
    unsigned int count;
    bool compiler_owned;
    int *max_dynamic_shared_values;
    struct CUlib_st *next;
    CUkernel kernels[];
};

static struct CUlib_st *g_libraries;
static CUmoduleLoadingMode g_loading_mode;

static CUmoduleLoadingMode loading_mode(void)
{
    if (!g_loading_mode) {
        const char *mode = getenv("CUDA_MODULE_LOADING");
        g_loading_mode = mode && strcmp(mode, "EAGER") == 0
                             ? CU_MODULE_EAGER_LOADING : CU_MODULE_LAZY_LOADING;
    }
    return g_loading_mode;
}

CUresult cuModuleGetLoadingMode(CUmoduleLoadingMode *mode)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!mode)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = nvk_cuda_library_require_initialized();
    if (result == CUDA_SUCCESS)
        *mode = loading_mode();
    return result;
}

CUresult nvk_cuda_library_prepare_context(CUcontext storage)
{
    if (!g_libraries || loading_mode() != CU_MODULE_EAGER_LOADING)
        return CUDA_SUCCESS;
    for (struct CUlib_st *library = g_libraries; library; library = library->next) {
        if (library->compiler_owned)
            continue;
        CUresult result = nvk_cuda_library_load_in_context(library->handle, library->image,
                                                            library->size, storage);
        if (result != CUDA_SUCCESS)
            return result;
    }
    return CUDA_SUCCESS;
}

static struct CUlib_st *find_library(CUlibrary handle)
{
    for (struct CUlib_st *library = g_libraries; library; library = library->next)
        if (library->handle == handle)
            return library;
    return NULL;
}

static const char *find_kernel_index(CUkernel handle, struct CUlib_st **owner,
                                     unsigned int *kernel_index)
{
    for (struct CUlib_st *library = g_libraries; library; library = library->next) {
        for (unsigned int index = 0; index < library->count; ++index) {
            if (library->kernels[index] == handle) {
                *owner = library;
                if (kernel_index)
                    *kernel_index = index;
                return library->names[index];
            }
        }
    }
    return NULL;
}

static const char *find_kernel(CUkernel handle, struct CUlib_st **owner)
{
    return find_kernel_index(handle, owner, NULL);
}

void nvk_cuda_library_forget_kernel_settings(CUlibrary handle)
{
    struct CUlib_st *library = find_library(handle);
    if (!library)
        return;
    free(library->max_dynamic_shared_values);
    library->max_dynamic_shared_values = NULL;
}

int nvk_cuda_library_get_dynamic_shared_setting(CUlibrary handle, const char *name,
                                                 int *value)
{
    if (!name || !value)
        return 0;
    struct CUlib_st *library = find_library(handle);
    if (!library || !library->max_dynamic_shared_values)
        return 0;
    for (unsigned int index = 0; index < library->count; ++index) {
        if (strcmp(library->names[index], name) == 0 &&
            library->max_dynamic_shared_values[index] >= 0) {
            *value = library->max_dynamic_shared_values[index];
            return 1;
        }
    }
    return 0;
}

static void free_names(char **names, unsigned int count)
{
    for (unsigned int index = 0; index < count; ++index)
        free(names[index]);
    free(names);
}

static CUresult register_library(CUlibrary *handle, uint8_t *image, size_t size,
                                  bool compiler_owned)
{
    char **names = NULL;
    unsigned int count = 0;
    CUresult result = nvk_cuda_library_validate_image(image, size);
    if (result == CUDA_SUCCESS)
        result = nvk_cuda_cubin_kernel_names(image, size, &names, &count);
    if (result != CUDA_SUCCESS)
        return result;

    struct CUlib_st *library = calloc(1, sizeof(*library) + sizeof(CUkernel) * count);
    if (!library) {
        free_names(names, count);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    library->handle = nvk_cuda_handle_token();
    if (!library->handle) {
        free(library);
        free_names(names, count);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    for (unsigned int index = 0; index < count; ++index) {
        library->kernels[index] = nvk_cuda_handle_token();
        if (!library->kernels[index]) {
            free(library);
            free_names(names, count);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }
    library->image = image;
    library->size = size;
    library->names = names;
    library->count = count;
    library->compiler_owned = compiler_owned;
    if (!compiler_owned && loading_mode() == CU_MODULE_EAGER_LOADING) {
        result = nvk_cuda_library_load_in_existing_contexts(library->handle, image, size);
        if (result != CUDA_SUCCESS) {
            free_names(names, count);
            free(library);
            return result;
        }
    }
    library->next = g_libraries;
    g_libraries = library;
    *handle = library->handle;
    return CUDA_SUCCESS;
}

static CUresult load_library(CUlibrary *library, const void *input, bool from_file,
                             CUjit_option *jit_options, void **jit_values,
                             unsigned int jit_count, CUlibraryOption *options,
                             unsigned int option_count)
{
    CUresult result = nvk_cuda_library_require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    if (!library || !input)
        return CUDA_ERROR_INVALID_VALUE;
    *library = NULL;
    if (option_count > CU_LIBRARY_NUM_OPTIONS || (option_count && !options))
        return CUDA_ERROR_INVALID_VALUE;
    unsigned int seen = 0;
    for (unsigned int index = 0; index < option_count; ++index) {
        if (options[index] < 0 || options[index] >= CU_LIBRARY_NUM_OPTIONS)
            return CUDA_ERROR_INVALID_VALUE;
        unsigned int bit = 1u << options[index];
        if (seen & bit)
            return CUDA_ERROR_INVALID_VALUE;
        seen |= bit;
        if (options[index] == CU_LIBRARY_HOST_UNIVERSAL_FUNCTION_AND_DATA_TABLE)
            return CUDA_ERROR_NOT_SUPPORTED;
        if (from_file && options[index] == CU_LIBRARY_BINARY_IS_PRESERVED)
            return CUDA_ERROR_INVALID_VALUE;
    }

    struct nvk_cuda_jit_logs logs = {0};
    result = nvk_cuda_parse_jit_logs(jit_count, jit_options, jit_values, &logs);
    if (result != CUDA_SUCCESS)
        return result;
    uint8_t *image = NULL;
    size_t size = 0;
    if (from_file)
        result = nvk_cuda_library_cubin_from_file_with_options(
            input, &logs.compile_options, logs.diagnostic,
            sizeof(logs.diagnostic), &image, &size);
    else
        result = nvk_cuda_library_cubin_from_data_with_options(
            input, &logs.compile_options, logs.diagnostic,
            sizeof(logs.diagnostic), &image, &size);
    if (result == CUDA_SUCCESS)
        result = register_library(library, image, size, false);
    if (result != CUDA_SUCCESS)
        free(image);
    nvk_cuda_write_jit_logs(&logs, result);
    return result;
}

CUresult cuLibraryLoadData(CUlibrary *library, const void *code,
                           CUjit_option *jit_options, void **jit_values, unsigned int jit_count,
                           CUlibraryOption *options, void **values, unsigned int option_count)
{
    NVK_CUDA_DRIVER_GUARD();
    (void)values;
    return load_library(library, code, false, jit_options, jit_values, jit_count,
                        options, option_count);
}

CUresult cuLibraryLoadFromFile(CUlibrary *library, const char *path,
                               CUjit_option *jit_options, void **jit_values, unsigned int jit_count,
                               CUlibraryOption *options, void **values, unsigned int option_count)
{
    NVK_CUDA_DRIVER_GUARD();
    (void)values;
    return load_library(library, path, true, jit_options, jit_values, jit_count,
                        options, option_count);
}

CUresult nvkCuRuntimeLibraryAdopt(CUlibrary *library, CUmodule current_module,
                                  const struct nvk_cuda_registered_module *modules)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!library || !modules)
        return CUDA_ERROR_INVALID_VALUE;
    *library = NULL;
    CUresult result = nvk_cuda_library_require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    const uint8_t *source;
    size_t size;
    result = nvk_cuda_library_runtime_image(current_module, modules, &source, &size);
    if (result != CUDA_SUCCESS)
        return result;
    uint8_t *image = malloc(size);
    if (!image)
        return CUDA_ERROR_OUT_OF_MEMORY;
    memcpy(image, source, size);
    result = register_library(library, image, size, true);
    if (result == CUDA_SUCCESS)
        nvk_cuda_library_adopt_runtime_modules(*library, modules);
    else
        free(image);
    return result;
}

CUresult nvkCuRuntimeLibraryResetContext(CUlibrary handle, CUcontext context)
{
    NVK_CUDA_DRIVER_GUARD();
    struct CUlib_st *library = find_library(handle);
    if (!library || !library->compiler_owned)
        return CUDA_ERROR_INVALID_HANDLE;
    return nvk_cuda_library_reset_runtime_context(handle, context);
}

static CUresult unload_library(CUlibrary handle, bool compiler_owned)
{
    CUresult result = nvk_cuda_library_require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    struct CUlib_st **link = &g_libraries;
    while (*link && (*link)->handle != handle)
        link = &(*link)->next;
    if (!*link)
        return CUDA_ERROR_INVALID_VALUE;
    if ((*link)->compiler_owned != compiler_owned)
        return CUDA_ERROR_NOT_PERMITTED;

    result = nvk_cuda_library_unload_modules(handle);
    if (result != CUDA_SUCCESS)
        return result;
    struct CUlib_st *library = *link;
    nvk_cuda_library_forget_kernel_settings(handle);
    *link = library->next;
    free_names(library->names, library->count);
    free(library->image);
    free(library);
    return CUDA_SUCCESS;
}

CUresult cuLibraryUnload(CUlibrary handle)
{
    NVK_CUDA_DRIVER_GUARD();
    return unload_library(handle, false);
}

CUresult nvkCuRuntimeLibraryUnload(CUlibrary handle)
{
    NVK_CUDA_DRIVER_GUARD();
    return unload_library(handle, true);
}

CUresult cuLibraryGetKernel(CUkernel *kernel, CUlibrary handle, const char *name)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!kernel || !name || !*name)
        return CUDA_ERROR_INVALID_VALUE;
    struct CUlib_st *library = find_library(handle);
    if (!library)
        return CUDA_ERROR_INVALID_HANDLE;
    for (unsigned int index = 0; index < library->count; ++index) {
        if (strcmp(library->names[index], name) == 0) {
            *kernel = library->kernels[index];
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_NOT_FOUND;
}

CUresult cuLibraryGetKernelCount(unsigned int *count, CUlibrary handle)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!count)
        return CUDA_ERROR_INVALID_VALUE;
    struct CUlib_st *library = find_library(handle);
    if (!library)
        return CUDA_ERROR_INVALID_HANDLE;
    *count = library->count;
    return CUDA_SUCCESS;
}

CUresult cuLibraryEnumerateKernels(CUkernel *kernels, unsigned int count, CUlibrary handle)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!kernels && count)
        return CUDA_ERROR_INVALID_VALUE;
    struct CUlib_st *library = find_library(handle);
    if (!library)
        return CUDA_ERROR_INVALID_HANDLE;
    if (count > library->count)
        count = library->count;
    if (count)
        memcpy(kernels, library->kernels, sizeof(*kernels) * count);
    return CUDA_SUCCESS;
}

CUresult cuLibraryGetModule(CUmodule *module, CUlibrary handle)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!module)
        return CUDA_ERROR_INVALID_VALUE;
    struct CUlib_st *library = find_library(handle);
    if (!library)
        return CUDA_ERROR_INVALID_HANDLE;
    return nvk_cuda_library_materialize(handle, library->image, library->size, NULL, module);
}

CUresult cuLibraryGetGlobal(CUdeviceptr *address, size_t *size, CUlibrary handle,
                            const char *name)
{
    NVK_CUDA_DRIVER_GUARD();
    if ((!address && !size) || !name || !*name)
        return CUDA_ERROR_INVALID_VALUE;
    CUmodule module;
    CUresult result = cuLibraryGetModule(&module, handle);
    if (result != CUDA_SUCCESS)
        return result;
    result = cuModuleGetGlobal_v2(address, size, module, name);
    if (result == CUDA_ERROR_NOT_SUPPORTED) {
        struct CUlib_st *library = find_library(handle);
        if (!nvk_cuda_cubin_has_data_symbol(library->image, library->size, name))
            return CUDA_ERROR_NOT_FOUND;
    }
    return result;
}

int nvk_cuda_library_has_kernel(CUkernel kernel)
{
    struct CUlib_st *library;
    return find_kernel(kernel, &library) != NULL;
}

CUresult nvk_cuda_library_resolve_kernel(CUfunction *function, CUkernel kernel, CUcontext context)
{
    struct CUlib_st *library;
    const char *name = find_kernel(kernel, &library);
    if (!name)
        return CUDA_ERROR_INVALID_HANDLE;
    CUmodule module;
    CUresult result = nvk_cuda_library_materialize(library->handle, library->image,
                                                    library->size, context, &module);
    if (result != CUDA_SUCCESS)
        return result;
    return nvk_cuda_library_module_function(function, module, context, name);
}

CUresult cuKernelGetFunction(CUfunction *function, CUkernel kernel)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!function)
        return CUDA_ERROR_INVALID_VALUE;
    return nvk_cuda_library_resolve_kernel(function, kernel, NULL);
}

CUresult cuKernelGetName(const char **name, CUkernel kernel)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!name || !kernel)
        return CUDA_ERROR_INVALID_VALUE;
    struct CUlib_st *library;
    const char *found = find_kernel(kernel, &library);
    if (!found)
        return CUDA_ERROR_INVALID_HANDLE;
    *name = found;
    return CUDA_SUCCESS;
}

CUresult cuKernelGetLibrary(CUlibrary *handle, CUkernel kernel)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!handle)
        return CUDA_ERROR_INVALID_VALUE;
    struct CUlib_st *library;
    if (!find_kernel(kernel, &library))
        return CUDA_ERROR_INVALID_HANDLE;
    *handle = library->handle;
    return CUDA_SUCCESS;
}

CUresult cuKernelGetParamInfo(CUkernel kernel, size_t index, size_t *offset, size_t *size)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!offset)
        return CUDA_ERROR_INVALID_VALUE;
    struct CUlib_st *library;
    const char *name = find_kernel(kernel, &library);
    if (!name)
        return CUDA_ERROR_INVALID_VALUE;
    return nvk_cuda_library_kernel_param(library->image, library->size, name, index, offset, size);
}

CUresult cuKernelGetAttribute(int *value, CUfunction_attribute attribute,
                               CUkernel kernel, CUdevice device)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!value)
        return CUDA_ERROR_INVALID_VALUE;
    struct CUlib_st *library;
    const char *name = find_kernel(kernel, &library);
    if (!name)
        return CUDA_ERROR_INVALID_HANDLE;
    CUresult result = nvk_cuda_library_kernel_attribute(library->image, library->size,
                                                        name, value, attribute, device);
    if (result == CUDA_SUCCESS &&
        attribute == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) {
        int configured;
        if (nvk_cuda_library_get_dynamic_shared_setting(library->handle, name,
                                                        &configured))
            *value = configured;
    }
    return result;
}

CUresult cuKernelSetAttribute(CUfunction_attribute attribute, int value,
                              CUkernel kernel, CUdevice device)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult result = nvk_cuda_library_require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    if (device != 0)
        return CUDA_ERROR_INVALID_DEVICE;

    const int attribute_id = (int)attribute;
    if (attribute_id < 0 || attribute_id > 15)
        return CUDA_ERROR_INVALID_VALUE;
    if (attribute_id < CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)
        return CUDA_ERROR_INVALID_VALUE;
    if (attribute_id != CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)
        return CUDA_ERROR_NOT_SUPPORTED;
    if (value < 0)
        return CUDA_ERROR_INVALID_VALUE;

    struct CUlib_st *library;
    unsigned int index;
    const char *name = find_kernel_index(kernel, &library, &index);
    if (!name)
        return CUDA_ERROR_INVALID_HANDLE;

    int static_bytes = 0;
    result = nvk_cuda_library_kernel_attribute(library->image, library->size, name,
                                                &static_bytes,
                                                CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                                                device);
    if (result != CUDA_SUCCESS)
        return result;
    int device_limit = 0;
    result = cuDeviceGetAttribute(&device_limit,
                                  CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                                  device);
    if (result != CUDA_SUCCESS)
        return result;
    if (static_bytes < 0 || static_bytes > device_limit ||
        value > device_limit - static_bytes)
        return CUDA_ERROR_INVALID_VALUE;

    if (!library->max_dynamic_shared_values) {
        int *values = malloc(sizeof(*values) * library->count);
        if (!values)
            return CUDA_ERROR_OUT_OF_MEMORY;
        for (unsigned int kernel_index = 0; kernel_index < library->count; ++kernel_index)
            values[kernel_index] = -1;
        library->max_dynamic_shared_values = values;
    }
    library->max_dynamic_shared_values[index] = value;
    nvk_cuda_library_set_live_dynamic_shared(library->handle, name, value);
    return CUDA_SUCCESS;
}
