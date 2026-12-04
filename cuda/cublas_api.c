#define _DARWIN_C_SOURCE 1
#include "cubin_elf.h"

#include "include/cublas_v2.h"
#include "include/cuda_runtime_api.h"

#include "cuda_subset.h"
#include "kernels/cublas/strsm_batched_abi.h"
#include "kernels/cublas/lu_batched_abi.h"
#include "kernels/cublas/geqrf_batched_abi.h"
#include "kernels/cublas/gels_batched_abi.h"
#include "kernels/cublas/trsm_typed_abi.h"
#include "kernels/cublas/reductions_abi.h"
#include "kernels/cublas/reductions_double_abi.h"
#include "kernels/cublas/reductions_complex_abi.h"
#include "kernels/cublas/vectors_abi.h"
#include "kernels/cublas/vectors_double_abi.h"
#include "kernels/cublaslt/gemm_batched_ptrarray_abi.h"
#include "kernels/cublas/gemm_double_abi.h"
#include "kernels/cublas/gemm_complex_abi.h"
#include "kernels/cublas/gemv_complex_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CUBLAS_MAGIC UINT64_C(0x4e564b4355424c41)
#define CUBLAS_GEMM_CUBIN_ENV "NVK_CUDA_GEMM_CUBIN"
#define GEMM_KERNEL_NAME "tinyblas_gemm_f32"
#define CUBLAS_GEMM_DOUBLE_CUBIN_ENV "NVK_CUBLAS_GEMM_DOUBLE_CUBIN"
#define CUBLAS_GEMM_DOUBLE_KERNEL_NAME "nvk_cublas_gemm_f64"
#define CUBLAS_GEMM_COMPLEX_CUBIN_ENV "NVK_CUBLAS_GEMM_COMPLEX_CUBIN"
#define CUBLAS_GEMM_C32_KERNEL_NAME "nvk_cublas_gemm_c32"
#define CUBLAS_GEMM_C64_KERNEL_NAME "nvk_cublas_gemm_c64"
#define CUBLAS_BATCHED_GEMM_CUBIN_ENV "NVK_CUBLAS_GEMM_BATCHED_EX_CUBIN"
#define CUBLAS_BATCHED_GEMM_KERNEL_NAME "nvk_cublas_gemm_batched_ptrarray"
#define CUBLAS_STRSM_BATCHED_CUBIN_ENV "NVK_CUBLAS_STRSM_BATCHED_CUBIN"
#define CUBLAS_STRSM_BATCHED_KERNEL_NAME "nvk_cublas_strsm_batched"
#define CUBLAS_LU_BATCHED_CUBIN_ENV "NVK_CUBLAS_LU_BATCHED_CUBIN"
#define CUBLAS_SGETRF_BATCHED_KERNEL_NAME "nvk_cublas_sgetrf_batched"
#define CUBLAS_DGETRF_BATCHED_KERNEL_NAME "nvk_cublas_dgetrf_batched"
#define CUBLAS_CGETRF_BATCHED_KERNEL_NAME "nvk_cublas_cgetrf_batched"
#define CUBLAS_ZGETRF_BATCHED_KERNEL_NAME "nvk_cublas_zgetrf_batched"
#define CUBLAS_SGETRS_BATCHED_KERNEL_NAME "nvk_cublas_sgetrs_batched"
#define CUBLAS_DGETRS_BATCHED_KERNEL_NAME "nvk_cublas_dgetrs_batched"
#define CUBLAS_CGETRS_BATCHED_KERNEL_NAME "nvk_cublas_cgetrs_batched"
#define CUBLAS_ZGETRS_BATCHED_KERNEL_NAME "nvk_cublas_zgetrs_batched"
#define CUBLAS_GEQRF_BATCHED_CUBIN_ENV "NVK_CUBLAS_GEQRF_BATCHED_CUBIN"
#define CUBLAS_GELS_BATCHED_CUBIN_ENV "NVK_CUBLAS_GELS_BATCHED_CUBIN"
#define CUBLAS_TRSM_TYPED_CUBIN_ENV "NVK_CUBLAS_TRSM_TYPED_CUBIN"
#define CUBLAS_TRSM_S32_KERNEL_NAME "nvk_cublas_trsm_s32"
#define CUBLAS_TRSM_D64_KERNEL_NAME "nvk_cublas_trsm_d64"
#define CUBLAS_TRSM_C32_KERNEL_NAME "nvk_cublas_trsm_c32"
#define CUBLAS_TRSM_Z64_KERNEL_NAME "nvk_cublas_trsm_z64"
#define CUBLAS_VECTORS_CUBIN_ENV "NVK_CUBLAS_VECTORS_CUBIN"
#define CUBLAS_VECTORS_DOUBLE_CUBIN_ENV "NVK_CUBLAS_VECTORS_DOUBLE_CUBIN"
#define CUBLAS_REDUCTIONS_CUBIN_ENV "NVK_CUBLAS_REDUCTIONS_CUBIN"
#define CUBLAS_REDUCTIONS_DOUBLE_CUBIN_ENV "NVK_CUBLAS_REDUCTIONS_DOUBLE_CUBIN"
#define CUBLAS_REDUCTIONS_COMPLEX_CUBIN_ENV "NVK_CUBLAS_REDUCTIONS_COMPLEX_CUBIN"
#define CUBLAS_REDUCE_PARTIAL_KERNEL_NAME "nvk_cublas_reduce_f32_partial"
#define CUBLAS_REDUCE_FINAL_KERNEL_NAME "nvk_cublas_reduce_f32_final"
#define CUBLAS_REDUCE_F64_PARTIAL_KERNEL_NAME "nvk_cublas_reduce_f64_partial"
#define CUBLAS_REDUCE_F64_FINAL_KERNEL_NAME "nvk_cublas_reduce_f64_final"
#define CUBLAS_REDUCE_C32_PARTIAL_KERNEL_NAME "nvk_cublas_reduce_c32_partial"
#define CUBLAS_REDUCE_C32_FINAL_KERNEL_NAME "nvk_cublas_reduce_c32_final"
#define CUBLAS_REDUCE_C64_PARTIAL_KERNEL_NAME "nvk_cublas_reduce_c64_partial"
#define CUBLAS_REDUCE_C64_FINAL_KERNEL_NAME "nvk_cublas_reduce_c64_final"
#define CUBLAS_VECTOR_HOST_KERNEL_NAME "nvk_cublas_vector_f32_host"
#define CUBLAS_VECTOR_DEVICE_KERNEL_NAME "nvk_cublas_vector_f32_device"
#define CUBLAS_GEMV_HOST_KERNEL_NAME "nvk_cublas_gemv_f32_host"
#define CUBLAS_GEMV_DEVICE_KERNEL_NAME "nvk_cublas_gemv_f32_device"
#define CUBLAS_VECTOR_F64_HOST_KERNEL_NAME "nvk_cublas_vector_f64_host"
#define CUBLAS_VECTOR_F64_DEVICE_KERNEL_NAME "nvk_cublas_vector_f64_device"
#define CUBLAS_GEMV_F64_HOST_KERNEL_NAME "nvk_cublas_gemv_f64_host"
#define CUBLAS_GEMV_F64_DEVICE_KERNEL_NAME "nvk_cublas_gemv_f64_device"
#define CUBLAS_GEMV_COMPLEX_CUBIN_ENV "NVK_CUBLAS_GEMV_COMPLEX_CUBIN"
#define CUBLAS_GEMV_C32_KERNEL_NAME "nvk_cublas_gemv_c32"
#define CUBLAS_GEMV_C64_KERNEL_NAME "nvk_cublas_gemv_c64"

struct cublasContext {
    uint64_t magic;
    CUcontext context;
    CUmodule module;
    CUfunction gemm;
    CUmodule gemm_double_module;
    CUfunction gemm_double;
    CUmodule gemm_complex_module;
    CUfunction gemm_c32;
    CUfunction gemm_c64;
    CUmodule batched_module;
    CUfunction batched_gemm;
    CUmodule strsm_module;
    CUfunction strsm_batched;
    CUmodule lu_batched_module;
    CUfunction sgetrf_batched;
    CUfunction dgetrf_batched;
    CUfunction cgetrf_batched;
    CUfunction zgetrf_batched;
    CUfunction sgetrs_batched;
    CUfunction dgetrs_batched;
    CUfunction cgetrs_batched;
    CUfunction zgetrs_batched;
    CUmodule geqrf_batched_module;
    CUfunction geqrf_batched[4];
    CUmodule gels_batched_module;
    CUfunction gels_batched[4];
    CUmodule trsm_typed_module;
    CUfunction trsm_s32;
    CUfunction trsm_d64;
    CUfunction trsm_c32;
    CUfunction trsm_z64;
    CUmodule vectors_module;
    CUfunction vector_f32_host;
    CUfunction vector_f32_device;
    CUfunction gemv_f32_host;
    CUfunction gemv_f32_device;
    CUmodule vectors_double_module;
    CUfunction vector_f64_host;
    CUfunction vector_f64_device;
    CUfunction gemv_f64_host;
    CUfunction gemv_f64_device;
    CUmodule gemv_complex_module;
    CUfunction gemv_c32;
    CUfunction gemv_c64;
    CUmodule reductions_module;
    CUfunction reduce_f32_partial;
    CUfunction reduce_f32_final;
    float *reductions_scratch;
    bool reductions_pending;
    CUmodule reductions_double_module;
    CUfunction reduce_f64_partial;
    CUfunction reduce_f64_final;
    double *reductions_double_scratch;
    bool reductions_double_pending;
    CUmodule reductions_complex_module;
    CUfunction reduce_c32_partial;
    CUfunction reduce_c32_final;
    CUfunction reduce_c64_partial;
    CUfunction reduce_c64_final;
    /* Serializes mutable settings, lazy modules, and scratch for this handle. */
    pthread_mutex_t call_mutex;
    size_t active_calls;
    bool destroying;
    cublasPointerMode_t pointer_mode;
    cublasMath_t math_mode;
    cudaStream_t stream;
    void *workspace;
    size_t workspace_size;
    bool workspace_is_set;
    struct cublasContext *next;
};

static cublasHandle_t g_handles;
/* The registry lock protects list membership and the short-lived call leases.
 * It is always released before taking a handle mutex or entering CUDA APIs. */
static pthread_mutex_t g_handles_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_handles_idle = PTHREAD_COND_INITIALIZER;

typedef struct cublas_handle_scope {
    cublasHandle_t handle;
    bool locked;
} cublas_handle_scope;

static int
handles_lock(void)
{
    return pthread_mutex_lock(&g_handles_mutex);
}

static void
handles_unlock(void)
{
    (void)pthread_mutex_unlock(&g_handles_mutex);
}

static void
release_handle_reference(cublasHandle_t handle)
{
    if (!handle || handles_lock() != 0)
        return;
    if (handle->active_calls > 0) {
        --handle->active_calls;
        if (handle->active_calls == 0)
            (void)pthread_cond_broadcast(&g_handles_idle);
    }
    handles_unlock();
}

static void
release_handle_scope(cublas_handle_scope *scope)
{
    if (!scope || !scope->locked || !scope->handle)
        return;
    (void)pthread_mutex_unlock(&scope->handle->call_mutex);
    release_handle_reference(scope->handle);
    scope->handle = NULL;
    scope->locked = false;
}

static cublasHandle_t
find_handle(cublasHandle_t candidate)
{
    for (cublasHandle_t handle = g_handles; handle; handle = handle->next)
        if (handle == candidate && handle->magic == CUBLAS_MAGIC)
            return handle;
    return NULL;
}

static cublasStatus_t
validate_handle(cublasHandle_t candidate, cublasHandle_t *handle_out,
                cublas_handle_scope *scope)
{
    cublasHandle_t handle = NULL;
    CUcontext current = NULL;
    CUresult result;
    if (handle_out)
        *handle_out = NULL;
    if (!scope)
        return CUBLAS_STATUS_INVALID_VALUE;
    scope->handle = NULL;
    scope->locked = false;

    result = cuInit(0);
    if (result == CUDA_ERROR_NOT_SUPPORTED)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (result != CUDA_SUCCESS || cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
        !current)
        return CUBLAS_STATUS_NOT_INITIALIZED;

    if (handles_lock() != 0)
        return CUBLAS_STATUS_INTERNAL_ERROR;
    handle = find_handle(candidate);
    if (!handle || handle->destroying || current != handle->context) {
        handles_unlock();
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if (handle->active_calls == SIZE_MAX) {
        handles_unlock();
        return CUBLAS_STATUS_INTERNAL_ERROR;
    }
    ++handle->active_calls;
    handles_unlock();

    if (pthread_mutex_lock(&handle->call_mutex) != 0) {
        release_handle_reference(handle);
        return CUBLAS_STATUS_INTERNAL_ERROR;
    }
    scope->handle = handle;
    scope->locked = true;

    if (handle_out)
        *handle_out = handle;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
map_driver_error(CUresult result)
{
    if (result == CUDA_SUCCESS)
        return CUBLAS_STATUS_SUCCESS;
    if (result == CUDA_ERROR_OUT_OF_MEMORY)
        return CUBLAS_STATUS_ALLOC_FAILED;
    if (result == CUDA_ERROR_NOT_SUPPORTED)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (result == CUDA_ERROR_INVALID_VALUE || result == CUDA_ERROR_INVALID_HANDLE ||
        result == CUDA_ERROR_INVALID_CONTEXT || result == CUDA_ERROR_INVALID_DEVICE)
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_EXECUTION_FAILED;
}

static cublasStatus_t
map_runtime_error(cudaError_t result)
{
    if (result == cudaSuccess)
        return CUBLAS_STATUS_SUCCESS;
    if (result == cudaErrorMemoryAllocation)
        return CUBLAS_STATUS_ALLOC_FAILED;
    if (result == cudaErrorInvalidValue || result == cudaErrorInvalidDevicePointer)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (result == cudaErrorNotSupported)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    return CUBLAS_STATUS_EXECUTION_FAILED;
}

static bool
size_multiply(size_t a, size_t b, size_t *result)
{
    if (a != 0 && b > SIZE_MAX / a)
        return false;
    *result = a * b;
    return true;
}

static bool
known_cuda_data_type(cudaDataType type)
{
    switch (type) {
    case CUDA_R_16F: case CUDA_C_16F:
    case CUDA_R_16BF: case CUDA_C_16BF:
    case CUDA_R_32F: case CUDA_C_32F:
    case CUDA_R_64F: case CUDA_C_64F:
    case CUDA_R_4I: case CUDA_C_4I:
    case CUDA_R_4U: case CUDA_C_4U:
    case CUDA_R_8I: case CUDA_C_8I:
    case CUDA_R_8U: case CUDA_C_8U:
    case CUDA_R_16I: case CUDA_C_16I:
    case CUDA_R_16U: case CUDA_C_16U:
    case CUDA_R_32I: case CUDA_C_32I:
    case CUDA_R_32U: case CUDA_C_32U:
    case CUDA_R_64I: case CUDA_C_64I:
    case CUDA_R_64U: case CUDA_C_64U:
    case CUDA_R_8F_E4M3: case CUDA_R_8F_E5M2:
    case CUDA_R_8F_UE8M0: case CUDA_R_6F_E2M3:
    case CUDA_R_6F_E3M2: case CUDA_R_4F_E2M1:
        return true;
    default:
        return false;
    }
}

static bool
known_compute_type(cublasComputeType_t type)
{
    switch (type) {
    case CUBLAS_COMPUTE_16F:
    case CUBLAS_COMPUTE_16F_PEDANTIC:
    case CUBLAS_COMPUTE_32F:
    case CUBLAS_COMPUTE_32F_PEDANTIC:
    case CUBLAS_COMPUTE_64F:
    case CUBLAS_COMPUTE_64F_PEDANTIC:
    case CUBLAS_COMPUTE_32I:
    case CUBLAS_COMPUTE_32I_PEDANTIC:
    case CUBLAS_COMPUTE_32F_FAST_16F:
    case CUBLAS_COMPUTE_32F_FAST_16BF:
    case CUBLAS_COMPUTE_32F_FAST_TF32:
    case CUBLAS_COMPUTE_32F_EMULATED_16BFX9:
        return true;
    default:
        return false;
    }
}

static bool
known_gemm_algorithm(cublasGemmAlgo_t algorithm)
{
    int value = (int)algorithm;
    return value == CUBLAS_GEMM_DEFAULT ||
           (value >= CUBLAS_GEMM_ALGO0 && value <= CUBLAS_GEMM_ALGO23) ||
           value == CUBLAS_GEMM_DEFAULT_TENSOR_OP ||
           (value >= CUBLAS_GEMM_ALGO0_TENSOR_OP &&
            value <= CUBLAS_GEMM_ALGO15_TENSOR_OP);
}

static bool
supported_real_type(cudaDataType type)
{
    return type == CUDA_R_32F || type == CUDA_R_16F || type == CUDA_R_16BF;
}

static bool
matrix_span(int rows, int columns, int leading_dimension, size_t element_size,
            size_t *bytes_out)
{
    size_t last_column_offset;
    size_t elements;

    if (rows <= 0 || columns <= 0 || leading_dimension < rows)
        return false;
    if (!size_multiply((size_t)(columns - 1), (size_t)leading_dimension,
                       &last_column_offset) ||
        last_column_offset > SIZE_MAX - (size_t)rows)
        return false;
    elements = last_column_offset + (size_t)rows;
    return size_multiply(elements, element_size, bytes_out);
}

static bool
device_range_contains(CUdeviceptr pointer, size_t bytes)
{
    CUdeviceptr allocation_base = 0;
    size_t allocation_size = 0;
    CUresult result;
    uint64_t offset;

    if (!pointer)
        return false;
    result = cuMemGetAddressRange_v2(&allocation_base, &allocation_size, pointer);
    if (result != CUDA_SUCCESS || pointer < allocation_base)
        return false;
    offset = pointer - allocation_base;
    return offset <= allocation_size && bytes <= allocation_size - (size_t)offset;
}

static bool
find_gemm_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/macuda/gemm.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/macuda/gemm.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/macuda/gemm.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/macuda/gemm.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_GEMM_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t i = 0; i < sizeof(relatives) / sizeof(relatives[0]); i++) {
        int length = snprintf(path, capacity, "%s/%s", library_path, relatives[i]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_gemm_double_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/gemm_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/gemm_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/gemm_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/gemm_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_GEMM_DOUBLE_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s", library_path,
                              relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_gemm_complex_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/gemm_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/gemm_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/gemm_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/gemm_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_GEMM_COMPLEX_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s", library_path,
                              relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_batched_gemm_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublaslt/gemm_batched_ptrarray.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublaslt/gemm_batched_ptrarray.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublaslt/gemm_batched_ptrarray.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublaslt/gemm_batched_ptrarray.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_BATCHED_GEMM_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s",
                              library_path, relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_vectors_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/vectors.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/vectors.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/vectors.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/vectors.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_VECTORS_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t i = 0; i < sizeof(relatives) / sizeof(relatives[0]); i++) {
        int length = snprintf(path, capacity, "%s/%s", library_path, relatives[i]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_vectors_double_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/vectors_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/vectors_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/vectors_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/vectors_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_VECTORS_DOUBLE_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s", library_path,
                              relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_reductions_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/reductions.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/reductions.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/reductions.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/reductions.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_REDUCTIONS_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s",
                              library_path, relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_reductions_double_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/reductions_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/reductions_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/reductions_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/reductions_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_REDUCTIONS_DOUBLE_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s", library_path,
                              relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_gemv_complex_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/gemv_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/gemv_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/gemv_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/gemv_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_GEMV_COMPLEX_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s", library_path,
                              relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_reductions_complex_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/reductions_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/reductions_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/reductions_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/reductions_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_REDUCTIONS_COMPLEX_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s", library_path,
                              relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_strsm_batched_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/strsm_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/strsm_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/strsm_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/strsm_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_STRSM_BATCHED_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s",
                              library_path, relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_geqrf_batched_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/geqrf_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/geqrf_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/geqrf_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/geqrf_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_GEQRF_BATCHED_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s",
                              library_path, relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_gels_batched_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/gels_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/gels_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/gels_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/gels_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_GELS_BATCHED_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s",
                              library_path, relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_trsm_typed_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/trsm_typed.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/trsm_typed.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/trsm_typed.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/trsm_typed.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_TRSM_TYPED_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s", library_path,
                              relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static cublasStatus_t
ensure_batched_gemm_kernel(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction function = NULL;
    CUresult result;

    if (handle->batched_gemm)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_batched_gemm_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&function, module,
                                     CUBLAS_BATCHED_GEMM_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->batched_module = module;
    handle->batched_gemm = function;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_gemm_double_kernel(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction function = NULL;
    CUresult result;

    if (handle->gemm_double)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_gemm_double_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&function, module,
                                     CUBLAS_GEMM_DOUBLE_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->gemm_double_module = module;
    handle->gemm_double = function;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_gemm_complex_kernels(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction c32 = NULL;
    CUfunction c64 = NULL;
    CUresult result;

    if (handle->gemm_c32 && handle->gemm_c64)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_gemm_complex_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&c32, module, CUBLAS_GEMM_C32_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&c64, module, CUBLAS_GEMM_C64_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->gemm_complex_module = module;
    handle->gemm_c32 = c32;
    handle->gemm_c64 = c64;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_gemv_complex_kernels(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction c32 = NULL;
    CUfunction c64 = NULL;
    CUresult result;

    if (handle->gemv_c32 && handle->gemv_c64)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_gemv_complex_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&c32, module, CUBLAS_GEMV_C32_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&c64, module, CUBLAS_GEMV_C64_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->gemv_complex_module = module;
    handle->gemv_c32 = c32;
    handle->gemv_c64 = c64;
    return CUBLAS_STATUS_SUCCESS;
}

static bool
find_lu_batched_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/lu_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/lu_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/lu_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/lu_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_LU_BATCHED_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }
    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';
    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s", library_path, relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static cublasStatus_t
ensure_lu_batched_kernels(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction sgetrf = NULL, dgetrf = NULL, cgetrf = NULL, zgetrf = NULL;
    CUfunction sgetrs = NULL, dgetrs = NULL, cgetrs = NULL, zgetrs = NULL;
    CUresult result;

    if (handle->sgetrf_batched && handle->dgetrf_batched &&
        handle->cgetrf_batched && handle->zgetrf_batched &&
        handle->sgetrs_batched && handle->dgetrs_batched &&
        handle->cgetrs_batched && handle->zgetrs_batched)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_lu_batched_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;
    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&sgetrf, module, CUBLAS_SGETRF_BATCHED_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&dgetrf, module, CUBLAS_DGETRF_BATCHED_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&cgetrf, module, CUBLAS_CGETRF_BATCHED_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&zgetrf, module, CUBLAS_ZGETRF_BATCHED_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&sgetrs, module, CUBLAS_SGETRS_BATCHED_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&dgetrs, module, CUBLAS_DGETRS_BATCHED_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&cgetrs, module, CUBLAS_CGETRS_BATCHED_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&zgetrs, module, CUBLAS_ZGETRS_BATCHED_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }
    handle->lu_batched_module = module;
    handle->sgetrf_batched = sgetrf;
    handle->dgetrf_batched = dgetrf;
    handle->cgetrf_batched = cgetrf;
    handle->zgetrf_batched = zgetrf;
    handle->sgetrs_batched = sgetrs;
    handle->dgetrs_batched = dgetrs;
    handle->cgetrs_batched = cgetrs;
    handle->zgetrs_batched = zgetrs;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_strsm_batched_kernel(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction function = NULL;
    CUresult result;

    if (handle->strsm_batched)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_strsm_batched_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&function, module,
                                     CUBLAS_STRSM_BATCHED_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->strsm_module = module;
    handle->strsm_batched = function;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_geqrf_batched_kernels(cublasHandle_t handle)
{
    static const char *const entries[] = {
        "nvk_cublas_sgeqrf_batched", "nvk_cublas_dgeqrf_batched",
        "nvk_cublas_cgeqrf_batched", "nvk_cublas_zgeqrf_batched"
    };
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction functions[4] = {NULL, NULL, NULL, NULL};
    CUresult result;

    if (handle->geqrf_batched[0] && handle->geqrf_batched[1] &&
        handle->geqrf_batched[2] && handle->geqrf_batched[3])
        return CUBLAS_STATUS_SUCCESS;
    if (!find_geqrf_batched_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    for (size_t index = 0; result == CUDA_SUCCESS && index < 4; ++index)
        result = cuModuleGetFunction(&functions[index], module, entries[index]);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->geqrf_batched_module = module;
    memcpy(handle->geqrf_batched, functions, sizeof(functions));
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_gels_batched_kernels(cublasHandle_t handle)
{
    static const char *const entries[] = {
        "nvk_cublas_sgels_batched", "nvk_cublas_dgels_batched",
        "nvk_cublas_cgels_batched", "nvk_cublas_zgels_batched"
    };
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction functions[4] = {NULL, NULL, NULL, NULL};
    CUresult result;

    if (handle->gels_batched[0] && handle->gels_batched[1] &&
        handle->gels_batched[2] && handle->gels_batched[3])
        return CUBLAS_STATUS_SUCCESS;
    if (!find_gels_batched_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    for (size_t index = 0; result == CUDA_SUCCESS && index < 4; ++index)
        result = cuModuleGetFunction(&functions[index], module, entries[index]);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->gels_batched_module = module;
    memcpy(handle->gels_batched, functions, sizeof(functions));
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_trsm_typed_kernels(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction s32 = NULL;
    CUfunction d64 = NULL;
    CUfunction c32 = NULL;
    CUfunction z64 = NULL;
    CUresult result;

    if (handle->trsm_s32 && handle->trsm_d64 &&
        handle->trsm_c32 && handle->trsm_z64)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_trsm_typed_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&s32, module, CUBLAS_TRSM_S32_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&d64, module, CUBLAS_TRSM_D64_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&c32, module, CUBLAS_TRSM_C32_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&z64, module, CUBLAS_TRSM_Z64_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->trsm_typed_module = module;
    handle->trsm_s32 = s32;
    handle->trsm_d64 = d64;
    handle->trsm_c32 = c32;
    handle->trsm_z64 = z64;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_vectors_kernels(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction vector_host = NULL;
    CUfunction vector_device = NULL;
    CUfunction gemv_host = NULL;
    CUfunction gemv_device = NULL;
    CUresult result;

    if (handle->vector_f32_host && handle->vector_f32_device &&
        handle->gemv_f32_host && handle->gemv_f32_device)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_vectors_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&vector_host, module,
                                     CUBLAS_VECTOR_HOST_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&vector_device, module,
                                     CUBLAS_VECTOR_DEVICE_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&gemv_host, module,
                                     CUBLAS_GEMV_HOST_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&gemv_device, module,
                                     CUBLAS_GEMV_DEVICE_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->vectors_module = module;
    handle->vector_f32_host = vector_host;
    handle->vector_f32_device = vector_device;
    handle->gemv_f32_host = gemv_host;
    handle->gemv_f32_device = gemv_device;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_vectors_double_kernels(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction vector_host = NULL;
    CUfunction vector_device = NULL;
    CUfunction gemv_host = NULL;
    CUfunction gemv_device = NULL;
    CUresult result;

    if (handle->vector_f64_host && handle->vector_f64_device &&
        handle->gemv_f64_host && handle->gemv_f64_device)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_vectors_double_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&vector_host, module,
                                     CUBLAS_VECTOR_F64_HOST_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&vector_device, module,
                                     CUBLAS_VECTOR_F64_DEVICE_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&gemv_host, module,
                                     CUBLAS_GEMV_F64_HOST_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&gemv_device, module,
                                     CUBLAS_GEMV_F64_DEVICE_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->vectors_double_module = module;
    handle->vector_f64_host = vector_host;
    handle->vector_f64_device = vector_device;
    handle->gemv_f64_host = gemv_host;
    handle->gemv_f64_device = gemv_device;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_reduction_kernels(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction partial = NULL;
    CUfunction final = NULL;
    CUresult result;

    if (handle->reduce_f32_partial && handle->reduce_f32_final)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_reductions_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&partial, module,
                                     CUBLAS_REDUCE_PARTIAL_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&final, module,
                                     CUBLAS_REDUCE_FINAL_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->reductions_module = module;
    handle->reduce_f32_partial = partial;
    handle->reduce_f32_final = final;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_reduction_double_kernels(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction partial = NULL;
    CUfunction final = NULL;
    CUresult result;

    if (handle->reduce_f64_partial && handle->reduce_f64_final)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_reductions_double_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&partial, module,
                                     CUBLAS_REDUCE_F64_PARTIAL_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&final, module,
                                     CUBLAS_REDUCE_F64_FINAL_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->reductions_double_module = module;
    handle->reduce_f64_partial = partial;
    handle->reduce_f64_final = final;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_reduction_complex_kernels(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction c32_partial = NULL;
    CUfunction c32_final = NULL;
    CUfunction c64_partial = NULL;
    CUfunction c64_final = NULL;
    CUresult result;

    if (handle->reduce_c32_partial && handle->reduce_c32_final &&
        handle->reduce_c64_partial && handle->reduce_c64_final)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_reductions_complex_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&c32_partial, module,
                                     CUBLAS_REDUCE_C32_PARTIAL_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&c32_final, module,
                                     CUBLAS_REDUCE_C32_FINAL_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&c64_partial, module,
                                     CUBLAS_REDUCE_C64_PARTIAL_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&c64_final, module,
                                     CUBLAS_REDUCE_C64_FINAL_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->reductions_complex_module = module;
    handle->reduce_c32_partial = c32_partial;
    handle->reduce_c32_final = c32_final;
    handle->reduce_c64_partial = c64_partial;
    handle->reduce_c64_final = c64_final;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_reduction_scratch(cublasHandle_t handle)
{
    const size_t count = NVK_CUBLAS_REDUCE_MAX_BLOCKS;
    const size_t bytes = (count * 3 + 1) * sizeof(float);
    if (handle->reductions_scratch)
        return CUBLAS_STATUS_SUCCESS;
    return map_runtime_error(cudaMalloc((void **)&handle->reductions_scratch, bytes));
}

static cublasStatus_t
ensure_reduction_double_scratch(cublasHandle_t handle)
{
    const size_t count = NVK_CUBLAS_REDUCE_MAX_BLOCKS;
    const size_t bytes = (count * 3 + 1) * sizeof(double);
    if (handle->reductions_double_scratch)
        return CUBLAS_STATUS_SUCCESS;
    return map_runtime_error(cudaMalloc(
        (void **)&handle->reductions_double_scratch, bytes));
}

static const char *
status_name(cublasStatus_t status)
{
    switch (status) {
    case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
    case CUBLAS_STATUS_LICENSE_ERROR: return "CUBLAS_STATUS_LICENSE_ERROR";
    default: return "CUBLAS_STATUS_UNKNOWN";
    }
}

cublasStatus_t
cublasCreate_v2(cublasHandle_t *handle_out)
{
    cublasHandle_t handle;
    CUresult driver_result;
    char cubin_path[PATH_MAX];

    if (!handle_out)
        return CUBLAS_STATUS_INVALID_VALUE;
    *handle_out = NULL;

    if (cudaFree(NULL) != 0)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    handle = calloc(1, sizeof(*handle));
    if (!handle)
        return CUBLAS_STATUS_ALLOC_FAILED;
    if (pthread_mutex_init(&handle->call_mutex, NULL) != 0) {
        free(handle);
        return CUBLAS_STATUS_ALLOC_FAILED;
    }

    driver_result = cuCtxGetCurrent(&handle->context);
    if (driver_result != CUDA_SUCCESS || !handle->context) {
        pthread_mutex_destroy(&handle->call_mutex);
        free(handle);
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if (!find_gemm_cubin(cubin_path, sizeof(cubin_path))) {
        pthread_mutex_destroy(&handle->call_mutex);
        free(handle);
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }

    driver_result = cuModuleLoad(&handle->module, cubin_path);
    if (driver_result == CUDA_SUCCESS)
        driver_result = cuModuleGetFunction(&handle->gemm, handle->module,
                                            GEMM_KERNEL_NAME);
    if (driver_result != CUDA_SUCCESS) {
        if (handle->module)
            (void)cuModuleUnload(handle->module);
        pthread_mutex_destroy(&handle->call_mutex);
        free(handle);
        return map_driver_error(driver_result);
    }

    handle->magic = CUBLAS_MAGIC;
    handle->pointer_mode = CUBLAS_POINTER_MODE_HOST;
    handle->math_mode = CUBLAS_DEFAULT_MATH;
    if (handles_lock() != 0) {
        (void)cuModuleUnload(handle->module);
        pthread_mutex_destroy(&handle->call_mutex);
        free(handle);
        return CUBLAS_STATUS_INTERNAL_ERROR;
    }
    handle->next = g_handles;
    g_handles = handle;
    handles_unlock();
    *handle_out = handle;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasDestroy_v2(cublasHandle_t candidate)
{
    cublasHandle_t handle = NULL;
    cublasHandle_t *link;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    CUcontext current = NULL;
    CUresult init_result = cuInit(0);
    if (init_result == CUDA_ERROR_NOT_SUPPORTED)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (init_result != CUDA_SUCCESS ||
        cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    if (handles_lock() != 0)
        return CUBLAS_STATUS_INTERNAL_ERROR;
    handle = find_handle(candidate);
    if (!handle || handle->destroying || current != handle->context) {
        handles_unlock();
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    handle->destroying = true;
    while (handle->active_calls != 0) {
        if (pthread_cond_wait(&g_handles_idle, &g_handles_mutex) != 0) {
            handle->destroying = false;
            handles_unlock();
            return CUBLAS_STATUS_INTERNAL_ERROR;
        }
    }
    handles_unlock();

    if (cuCtxSynchronize() != CUDA_SUCCESS) {
        status = CUBLAS_STATUS_EXECUTION_FAILED;
        goto restore_handle;
    }

    if (handle->gemm_double_module) {
        CUresult result = cuModuleUnload(handle->gemm_double_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->gemm_double_module = NULL;
        handle->gemm_double = NULL;
    }

    if (handle->gemm_complex_module) {
        CUresult result = cuModuleUnload(handle->gemm_complex_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->gemm_complex_module = NULL;
        handle->gemm_c32 = NULL;
        handle->gemm_c64 = NULL;
    }

    if (handle->batched_module) {
        CUresult result = cuModuleUnload(handle->batched_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->batched_module = NULL;
        handle->batched_gemm = NULL;
    }

    if (handle->strsm_module) {
        CUresult result = cuModuleUnload(handle->strsm_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->strsm_module = NULL;
        handle->strsm_batched = NULL;
    }

    if (handle->lu_batched_module) {
        CUresult result = cuModuleUnload(handle->lu_batched_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->lu_batched_module = NULL;
        handle->sgetrf_batched = NULL;
        handle->dgetrf_batched = NULL;
        handle->cgetrf_batched = NULL;
        handle->zgetrf_batched = NULL;
        handle->sgetrs_batched = NULL;
        handle->dgetrs_batched = NULL;
        handle->cgetrs_batched = NULL;
        handle->zgetrs_batched = NULL;
    }

    if (handle->geqrf_batched_module) {
        CUresult result = cuModuleUnload(handle->geqrf_batched_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->geqrf_batched_module = NULL;
        memset(handle->geqrf_batched, 0, sizeof(handle->geqrf_batched));
    }

    if (handle->gels_batched_module) {
        CUresult result = cuModuleUnload(handle->gels_batched_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->gels_batched_module = NULL;
        memset(handle->gels_batched, 0, sizeof(handle->gels_batched));
    }

    if (handle->trsm_typed_module) {
        CUresult result = cuModuleUnload(handle->trsm_typed_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->trsm_typed_module = NULL;
        handle->trsm_s32 = NULL;
        handle->trsm_d64 = NULL;
        handle->trsm_c32 = NULL;
        handle->trsm_z64 = NULL;
    }

    if (handle->vectors_module) {
        CUresult result = cuModuleUnload(handle->vectors_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->vectors_module = NULL;
        handle->vector_f32_host = NULL;
        handle->vector_f32_device = NULL;
        handle->gemv_f32_host = NULL;
        handle->gemv_f32_device = NULL;
    }

    if (handle->gemv_complex_module) {
        CUresult result = cuModuleUnload(handle->gemv_complex_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->gemv_complex_module = NULL;
        handle->gemv_c32 = NULL;
        handle->gemv_c64 = NULL;
    }

    if (handle->vectors_double_module) {
        CUresult result = cuModuleUnload(handle->vectors_double_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->vectors_double_module = NULL;
        handle->vector_f64_host = NULL;
        handle->vector_f64_device = NULL;
        handle->gemv_f64_host = NULL;
        handle->gemv_f64_device = NULL;
    }

    if (handle->reductions_scratch) {
        cudaError_t runtime_result = cudaFree(handle->reductions_scratch);
        if (runtime_result != cudaSuccess) {
            status = map_runtime_error(runtime_result);
            goto restore_handle;
        }
        handle->reductions_scratch = NULL;
        handle->reductions_pending = false;
    }

    if (handle->reductions_double_scratch) {
        cudaError_t runtime_result = cudaFree(handle->reductions_double_scratch);
        if (runtime_result != cudaSuccess) {
            status = map_runtime_error(runtime_result);
            goto restore_handle;
        }
        handle->reductions_double_scratch = NULL;
        handle->reductions_double_pending = false;
    }

    if (handle->reductions_module) {
        CUresult module_result = cuModuleUnload(handle->reductions_module);
        if (module_result != CUDA_SUCCESS) {
            status = map_driver_error(module_result);
            goto restore_handle;
        }
        handle->reductions_module = NULL;
        handle->reduce_f32_partial = NULL;
        handle->reduce_f32_final = NULL;
    }

    if (handle->reductions_double_module) {
        CUresult module_result = cuModuleUnload(handle->reductions_double_module);
        if (module_result != CUDA_SUCCESS) {
            status = map_driver_error(module_result);
            goto restore_handle;
        }
        handle->reductions_double_module = NULL;
        handle->reduce_f64_partial = NULL;
        handle->reduce_f64_final = NULL;
    }

    if (handle->reductions_complex_module) {
        CUresult module_result = cuModuleUnload(handle->reductions_complex_module);
        if (module_result != CUDA_SUCCESS) {
            status = map_driver_error(module_result);
            goto restore_handle;
        }
        handle->reductions_complex_module = NULL;
        handle->reduce_c32_partial = NULL;
        handle->reduce_c32_final = NULL;
        handle->reduce_c64_partial = NULL;
        handle->reduce_c64_final = NULL;
    }

    CUresult result = cuModuleUnload(handle->module);
    if (result != CUDA_SUCCESS) {
        status = map_driver_error(result);
        goto restore_handle;
    }

    if (handles_lock() != 0) {
        status = CUBLAS_STATUS_INTERNAL_ERROR;
        goto restore_handle;
    }
    link = &g_handles;
    while (*link && *link != handle)
        link = &(*link)->next;
    if (!*link) {
        handles_unlock();
        status = CUBLAS_STATUS_NOT_INITIALIZED;
        goto restore_handle;
    }
    *link = handle->next;
    handle->magic = 0;
    handles_unlock();
    pthread_mutex_destroy(&handle->call_mutex);
    free(handle);
    return CUBLAS_STATUS_SUCCESS;

restore_handle:
    if (handles_lock() == 0) {
        handle->destroying = false;
        handles_unlock();
    }
    return status;
}

cublasStatus_t
cublasSetPointerMode_v2(cublasHandle_t candidate, cublasPointerMode_t mode)
{
    cublasHandle_t handle;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (mode != CUBLAS_POINTER_MODE_HOST && mode != CUBLAS_POINTER_MODE_DEVICE)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    handle->pointer_mode = mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasGetPointerMode_v2(cublasHandle_t candidate, cublasPointerMode_t *mode)
{
    cublasHandle_t handle;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (!mode)
        return CUBLAS_STATUS_INVALID_VALUE;
    *mode = handle->pointer_mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasSetStream_v2(cublasHandle_t candidate, cudaStream_t stream)
{
    cublasHandle_t handle;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (stream) {
        unsigned int flags = 0;
        CUresult result = cuStreamGetFlags((CUstream)stream, &flags);
        if (result != CUDA_SUCCESS)
            return map_driver_error(result);
    }
    if ((handle->reductions_pending || handle->reductions_double_pending) &&
        handle->stream != stream) {
        CUresult result = cuStreamSynchronize((CUstream)handle->stream);
        if (result != CUDA_SUCCESS)
            return map_driver_error(result);
        handle->reductions_pending = false;
        handle->reductions_double_pending = false;
    }
    handle->stream = stream;
    /* NVIDIA documents this as unconditional, including when the same stream
     * is selected again. A subsequent SetWorkspace call is required to opt
     * back into a user-owned buffer. */
    handle->workspace = NULL;
    handle->workspace_size = 0;
    handle->workspace_is_set = false;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasGetStream_v2(cublasHandle_t candidate, cudaStream_t *stream)
{
    cublasHandle_t handle;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (!stream)
        return CUBLAS_STATUS_INVALID_VALUE;
    *stream = handle->stream;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasSetWorkspace_v2(cublasHandle_t candidate,
                      void *workspace,
                      size_t workspace_size_in_bytes)
{
    cublasHandle_t handle;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    if (workspace_size_in_bytes != 0 && !workspace)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (workspace && ((uintptr_t)workspace & (uintptr_t)255) != 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (workspace && !device_range_contains((CUdeviceptr)(uintptr_t)workspace,
                                            workspace_size_in_bytes))
        return CUBLAS_STATUS_INVALID_VALUE;

    /* This subset's GEMM kernel needs no scratch storage. Keep the real
     * handle configuration and validate the caller's device range so that
     * clients can use the standard API safely. */
    handle->workspace = workspace;
    handle->workspace_size = workspace_size_in_bytes;
    handle->workspace_is_set = true;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasSetMathMode(cublasHandle_t candidate, cublasMath_t mode)
{
    cublasHandle_t handle;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    if (mode == CUBLAS_DEFAULT_MATH || mode == CUBLAS_TF32_TENSOR_OP_MATH) {
        handle->math_mode = mode;
        return CUBLAS_STATUS_SUCCESS;
    }

    /* Known modes and reduced-precision flags outside this subset are
     * deliberately rejected. Unknown bits are invalid enum values. */
    if (mode == CUBLAS_TENSOR_OP_MATH || mode == CUBLAS_PEDANTIC_MATH ||
        mode == CUBLAS_FP32_EMULATED_BF16X9_MATH ||
        mode == CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION ||
        ((int)mode >= 0 && (((unsigned int)mode & ~23u) == 0)))
        return CUBLAS_STATUS_NOT_SUPPORTED;
    return CUBLAS_STATUS_INVALID_VALUE;
}

cublasStatus_t
cublasGetMathMode(cublasHandle_t candidate, cublasMath_t *mode)
{
    cublasHandle_t handle;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (!mode)
        return CUBLAS_STATUS_INVALID_VALUE;
    *mode = handle->math_mode;
    return CUBLAS_STATUS_SUCCESS;
}

struct gemm_plan {
    cublasHandle_t handle;
    int m, n, k;
    int lda, ldb, ldc;
    int op_a, op_b;
    int input_dtype, output_dtype;
    size_t a_element_size, b_element_size, c_element_size;
    size_t a_bytes, b_bytes, c_bytes;
    float alpha, beta;
    unsigned int grid_x, grid_y;
    bool use_inputs;
    bool no_op;
};

static cublasStatus_t
prepare_gemm(cublasHandle_t candidate,
             cublasOperation_t transa,
             cublasOperation_t transb,
             int m,
             int n,
             int k,
             const void *alpha,
             cudaDataType a_type,
             int lda,
             cudaDataType b_type,
             int ldb,
             const void *beta,
             cudaDataType c_type,
             int ldc,
             cublasComputeType_t compute_type,
             cublasGemmAlgo_t algorithm,
             struct gemm_plan *plan,
             cublas_handle_scope *scope)
{
    cublasStatus_t status;
    cublasHandle_t handle;
    int a_rows, a_columns, b_rows, b_columns;

    status = validate_handle(candidate, &handle, scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (!known_cuda_data_type(a_type) || !known_cuda_data_type(b_type) ||
        !known_cuda_data_type(c_type))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (!supported_real_type(a_type) || !supported_real_type(b_type) ||
        !supported_real_type(c_type))
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (a_type != b_type || (c_type != CUDA_R_32F && c_type != a_type))
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (!known_compute_type(compute_type) || !known_gemm_algorithm(algorithm))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (compute_type != CUBLAS_COMPUTE_32F || algorithm != CUBLAS_GEMM_DEFAULT)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (handle->pointer_mode != CUBLAS_POINTER_MODE_HOST)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if ((transa != CUBLAS_OP_N && transa != CUBLAS_OP_T && transa != CUBLAS_OP_C) ||
        (transb != CUBLAS_OP_N && transb != CUBLAS_OP_T && transb != CUBLAS_OP_C) ||
        m < 0 || n < 0 || k < 0 || !alpha || !beta)
        return CUBLAS_STATUS_INVALID_VALUE;

    memset(plan, 0, sizeof(*plan));
    plan->handle = handle;
    plan->m = m;
    plan->n = n;
    plan->k = k;
    plan->lda = lda;
    plan->ldb = ldb;
    plan->ldc = ldc;
    plan->alpha = *(const float *)alpha;
    plan->beta = *(const float *)beta;
    plan->no_op = m == 0 || n == 0;
    plan->use_inputs = !plan->no_op && plan->alpha != 0.0f && k != 0;
    plan->op_a = transa == CUBLAS_OP_N ? 0 : 1;
    plan->op_b = transb == CUBLAS_OP_N ? 0 : 1;
    plan->grid_x = ((unsigned int)m + 15u) / 16u;
    plan->grid_y = ((unsigned int)n + 15u) / 16u;

    switch (a_type) {
    case CUDA_R_32F:
        plan->input_dtype = (int)NVK_GEMM_TYPE_F32;
        plan->a_element_size = sizeof(float);
        plan->b_element_size = sizeof(float);
        break;
    case CUDA_R_16F:
        plan->input_dtype = (int)NVK_GEMM_TYPE_F16;
        plan->a_element_size = sizeof(uint16_t);
        plan->b_element_size = sizeof(uint16_t);
        break;
    case CUDA_R_16BF:
        plan->input_dtype = (int)NVK_GEMM_TYPE_BF16;
        plan->a_element_size = sizeof(uint16_t);
        plan->b_element_size = sizeof(uint16_t);
        break;
    default:
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    plan->c_element_size = c_type == CUDA_R_32F ? sizeof(float) : sizeof(uint16_t);
    plan->output_dtype = c_type == CUDA_R_32F
                             ? (int)NVK_GEMM_TYPE_F32
                             : c_type == CUDA_R_16F
                                   ? (int)NVK_GEMM_TYPE_F16
                                   : (int)NVK_GEMM_TYPE_BF16;

    a_rows = transa == CUBLAS_OP_N ? m : k;
    a_columns = transa == CUBLAS_OP_N ? k : m;
    b_rows = transb == CUBLAS_OP_N ? k : n;
    b_columns = transb == CUBLAS_OP_N ? n : k;
    if (lda < (a_rows > 1 ? a_rows : 1) ||
        ldb < (b_rows > 1 ? b_rows : 1) ||
        ldc < (m > 1 ? m : 1))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (plan->no_op)
        return CUBLAS_STATUS_SUCCESS;

    if (!matrix_span(m, n, ldc, plan->c_element_size, &plan->c_bytes))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (plan->use_inputs) {
        if (!matrix_span(a_rows, a_columns, lda, plan->a_element_size,
                         &plan->a_bytes) ||
            !matrix_span(b_rows, b_columns, ldb, plan->b_element_size,
                         &plan->b_bytes) ||
            plan->a_bytes / plan->a_element_size - 1 > (size_t)INT_MAX ||
            plan->b_bytes / plan->b_element_size - 1 > (size_t)INT_MAX)
            return CUBLAS_STATUS_INVALID_VALUE;
    }
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
validate_gemm_addresses(const struct gemm_plan *plan,
                        CUdeviceptr device_a,
                        CUdeviceptr device_b,
                        CUdeviceptr device_c)
{
    if (plan->no_op)
        return CUBLAS_STATUS_SUCCESS;
    if (!device_range_contains(device_c, plan->c_bytes))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (plan->use_inputs &&
        (!device_range_contains(device_a, plan->a_bytes) ||
         !device_range_contains(device_b, plan->b_bytes)))
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
submit_gemm(const struct gemm_plan *plan,
            CUdeviceptr device_a,
            CUdeviceptr device_b,
            CUdeviceptr device_c)
{
    int kernel_m = plan->m, kernel_n = plan->n;
    int kernel_k = plan->use_inputs ? plan->k : 0;
    int kernel_lda = plan->lda, kernel_ldb = plan->ldb, kernel_ldc = plan->ldc;
    int op_a = plan->op_a, op_b = plan->op_b;
    int input_dtype = plan->input_dtype, output_dtype = plan->output_dtype;
    float kernel_alpha = kernel_k == 0 ? 1.0f : plan->alpha;
    float kernel_beta = plan->beta;
    void *parameters[] = {
        &device_a, &device_b, &device_c,
        &kernel_m, &kernel_n, &kernel_k,
        &kernel_lda, &kernel_ldb, &kernel_ldc,
        &kernel_alpha, &kernel_beta,
        &op_a, &op_b, &input_dtype, &output_dtype
    };
    CUresult result;

    result = cuLaunchKernel(plan->handle->gemm,
                            plan->grid_x, plan->grid_y, 1,
                            16, 16, 1,
                            0, (CUstream)plan->handle->stream, parameters, NULL);
    return map_driver_error(result);
}

static bool
batch_device_pointer(CUdeviceptr base,
                     long long stride,
                     int batch_index,
                     size_t element_size,
                     CUdeviceptr *pointer_out)
{
    uint64_t stride_elements;
    uint64_t element_offset;
    uint64_t byte_offset;
    uint64_t index = (uint64_t)batch_index;

    if (!pointer_out || stride == 0 || batch_index < 0 || element_size == 0)
        return false;
    if (stride < 0)
        stride_elements = (uint64_t)(-(stride + 1)) + 1u;
    else
        stride_elements = (uint64_t)stride;
    if (index != 0 && stride_elements > UINT64_MAX / index)
        return false;
    element_offset = stride_elements * index;
    if (element_offset > UINT64_MAX / (uint64_t)element_size)
        return false;
    byte_offset = element_offset * (uint64_t)element_size;

    if (stride < 0) {
        if (base < byte_offset)
            return false;
        *pointer_out = base - byte_offset;
    } else {
        if (base > UINT64_MAX - byte_offset)
            return false;
        *pointer_out = base + byte_offset;
    }
    return true;
}

static uint64_t
stride_magnitude(long long stride)
{
    if (stride < 0)
        return (uint64_t)(-(stride + 1)) + 1u;
    return (uint64_t)stride;
}

static bool
c_batches_overlap(const struct gemm_plan *plan,
                  long long stride_c,
                  int batch_count)
{
    uint64_t stride = stride_magnitude(stride_c);
    uint64_t span_elements = (uint64_t)(plan->c_bytes / plan->c_element_size);
    uint64_t max_batch_delta;
    uint64_t max_column_delta = (uint64_t)(plan->n - 1);
    uint64_t row_overlap = (uint64_t)(plan->m - 1);
    uint64_t leading_dimension = (uint64_t)plan->ldc;

    if (batch_count <= 1 || stride >= span_elements)
        return false;

    /* Non-neighboring matrices can collide even when adjacent batches do not.
     * No collision is possible once the pointer displacement reaches beyond
     * the span containing the last matrix element. */
    max_batch_delta = (span_elements - 1) / stride;
    if (max_batch_delta > (uint64_t)(batch_count - 1))
        max_batch_delta = (uint64_t)(batch_count - 1);

    for (uint64_t distance = 1; distance <= max_batch_delta; distance++) {
        uint64_t delta = distance * stride;
        uint64_t column_delta = delta / leading_dimension;
        uint64_t row_delta = delta % leading_dimension;

        if (column_delta <= max_column_delta && row_delta <= row_overlap)
            return true;
        if (row_delta != 0 && column_delta < max_column_delta &&
            leading_dimension - row_delta <= row_overlap)
            return true;
    }
    return false;
}

static cublasStatus_t
gemm_ex(cublasHandle_t candidate,
        cublasOperation_t transa,
        cublasOperation_t transb,
        int m,
        int n,
        int k,
        const void *alpha,
        const void *a,
        cudaDataType a_type,
        int lda,
        const void *b,
        cudaDataType b_type,
        int ldb,
        const void *beta,
        void *c,
        cudaDataType c_type,
        int ldc,
        cublasComputeType_t compute_type,
        cublasGemmAlgo_t algorithm)
{
    struct gemm_plan plan;
    cublas_handle_scope scope __attribute__((cleanup(release_handle_scope))) = {0};
    CUdeviceptr device_a = (CUdeviceptr)(uintptr_t)a;
    CUdeviceptr device_b = (CUdeviceptr)(uintptr_t)b;
    CUdeviceptr device_c = (CUdeviceptr)(uintptr_t)c;
    cublasStatus_t status = prepare_gemm(candidate, transa, transb, m, n, k,
                                         alpha, a_type, lda, b_type, ldb,
                                         beta, c_type, ldc,
                                         compute_type, algorithm, &plan, &scope);
    if (status != CUBLAS_STATUS_SUCCESS || plan.no_op)
        return status;
    status = validate_gemm_addresses(&plan, device_a, device_b, device_c);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    return submit_gemm(&plan, device_a, device_b, device_c);
}

static cublasStatus_t
gemm_strided_batched_ex(cublasHandle_t candidate,
                        cublasOperation_t transa,
                        cublasOperation_t transb,
                        int m,
                        int n,
                        int k,
                        const void *alpha,
                        const void *a,
                        cudaDataType a_type,
                        int lda,
                        long long stride_a,
                        const void *b,
                        cudaDataType b_type,
                        int ldb,
                        long long stride_b,
                        const void *beta,
                        void *c,
                        cudaDataType c_type,
                        int ldc,
                        long long stride_c,
                        int batch_count,
                        cublasComputeType_t compute_type,
                        cublasGemmAlgo_t algorithm)
{
    struct gemm_plan plan;
    cublas_handle_scope scope __attribute__((cleanup(release_handle_scope))) = {0};
    CUdeviceptr base_a = (CUdeviceptr)(uintptr_t)a;
    CUdeviceptr base_b = (CUdeviceptr)(uintptr_t)b;
    CUdeviceptr base_c = (CUdeviceptr)(uintptr_t)c;
    cublasStatus_t status;

    status = prepare_gemm(candidate, transa, transb, m, n, k,
                          alpha, a_type, lda, b_type, ldb,
                          beta, c_type, ldc, compute_type, algorithm, &plan,
                          &scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (batch_count < 0 || stride_a == 0 || stride_b == 0 || stride_c == 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (batch_count == 0 || plan.no_op)
        return CUBLAS_STATUS_SUCCESS;

    if (c_batches_overlap(&plan, stride_c, batch_count))
        return CUBLAS_STATUS_INVALID_VALUE;

    /* Validate every addressed matrix before the first asynchronous launch. */
    for (int index = 0; index < batch_count; index++) {
        CUdeviceptr device_a = base_a;
        CUdeviceptr device_b = base_b;
        CUdeviceptr device_c;

        if (!batch_device_pointer(base_c, stride_c, index,
                                  plan.c_element_size, &device_c))
            return CUBLAS_STATUS_INVALID_VALUE;
        if (plan.use_inputs &&
            (!batch_device_pointer(base_a, stride_a, index,
                                   plan.a_element_size, &device_a) ||
             !batch_device_pointer(base_b, stride_b, index,
                                   plan.b_element_size, &device_b)))
            return CUBLAS_STATUS_INVALID_VALUE;
        status = validate_gemm_addresses(&plan, device_a, device_b, device_c);
        if (status != CUBLAS_STATUS_SUCCESS)
            return status;
    }

    for (int index = 0; index < batch_count; index++) {
        CUdeviceptr device_a = base_a;
        CUdeviceptr device_b = base_b;
        CUdeviceptr device_c;

        if (!batch_device_pointer(base_c, stride_c, index,
                                  plan.c_element_size, &device_c))
            return CUBLAS_STATUS_INVALID_VALUE;
        if (plan.use_inputs &&
            (!batch_device_pointer(base_a, stride_a, index,
                                   plan.a_element_size, &device_a) ||
             !batch_device_pointer(base_b, stride_b, index,
                                   plan.b_element_size, &device_b)))
            return CUBLAS_STATUS_INVALID_VALUE;
        status = submit_gemm(&plan, device_a, device_b, device_c);
        if (status != CUBLAS_STATUS_SUCCESS)
            return status;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasGemmEx(cublasHandle_t handle,
             cublasOperation_t transa,
             cublasOperation_t transb,
             int m,
             int n,
             int k,
             const void *alpha,
             const void *a,
             cudaDataType a_type,
             int lda,
             const void *b,
             cudaDataType b_type,
             int ldb,
             const void *beta,
             void *c,
             cudaDataType c_type,
             int ldc,
             cublasComputeType_t compute_type,
             cublasGemmAlgo_t algorithm)
{
    return gemm_ex(handle, transa, transb, m, n, k,
                   alpha, a, a_type, lda, b, b_type, ldb,
                   beta, c, c_type, ldc, compute_type, algorithm);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgemmEx(cublasHandle_t handle, cublasOperation_t transa,
              cublasOperation_t transb, int m, int n, int k,
              const float *alpha, const void *a, cudaDataType a_type, int lda,
              const void *b, cudaDataType b_type, int ldb, const float *beta,
              void *c, cudaDataType c_type, int ldc)
{
    return gemm_ex(handle, transa, transb, m, n, k,
                   alpha, a, a_type, lda, b, b_type, ldb, beta, c, c_type, ldc,
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

cublasStatus_t
cublasSgemmStridedBatched(cublasHandle_t handle,
                          cublasOperation_t transa,
                          cublasOperation_t transb,
                          int m,
                          int n,
                          int k,
                          const float *alpha,
                          const float *a,
                          int lda,
                          long long int stride_a,
                          const float *b,
                          int ldb,
                          long long int stride_b,
                          const float *beta,
                          float *c,
                          int ldc,
                          long long int stride_c,
                          int batch_count)
{
    return gemm_strided_batched_ex(handle, transa, transb, m, n, k,
                                   alpha, a, CUDA_R_32F, lda, stride_a,
                                   b, CUDA_R_32F, ldb, stride_b,
                                   beta, c, CUDA_R_32F, ldc, stride_c,
                                   batch_count, CUBLAS_COMPUTE_32F,
                                   CUBLAS_GEMM_DEFAULT);
}

cublasStatus_t
cublasGemmStridedBatchedEx(cublasHandle_t handle,
                           cublasOperation_t transa,
                           cublasOperation_t transb,
                           int m,
                           int n,
                           int k,
                           const void *alpha,
                           const void *a,
                           cudaDataType a_type,
                           int lda,
                           long long int stride_a,
                           const void *b,
                           cudaDataType b_type,
                           int ldb,
                           long long int stride_b,
                           const void *beta,
                           void *c,
                           cudaDataType c_type,
                           int ldc,
                           long long int stride_c,
                           int batch_count,
                           cublasComputeType_t compute_type,
                           cublasGemmAlgo_t algorithm)
{
    return gemm_strided_batched_ex(handle, transa, transb, m, n, k,
                                   alpha, a, a_type, lda, stride_a,
                                   b, b_type, ldb, stride_b,
                                   beta, c, c_type, ldc, stride_c,
                                   batch_count, compute_type, algorithm);
}

cublasStatus_t
cublasSgemm_v2(cublasHandle_t handle,
               cublasOperation_t transa,
               cublasOperation_t transb,
               int m,
               int n,
               int k,
               const float *alpha,
               const float *a,
               int lda,
               const float *b,
               int ldb,
               const float *beta,
               float *c,
               int ldc)
{
    return gemm_ex(handle, transa, transb, m, n, k,
                   alpha, a, CUDA_R_32F, lda,
                   b, CUDA_R_32F, ldb,
                   beta, c, CUDA_R_32F, ldc,
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

struct dgemm_plan {
    cublasHandle_t handle;
    int m, n, k;
    int lda, ldb, ldc;
    uint32_t op_a, op_b;
    int batch_count;
    long long stride_a, stride_b, stride_c;
    size_t a_bytes, b_bytes, c_bytes;
    size_t matrix_elements, total_elements;
    double alpha, beta;
    bool no_op;
    bool read_inputs;
};

static bool
dgemm_batch_range(CUdeviceptr base,
                  long long stride,
                  int batch_count,
                  size_t matrix_bytes,
                  CUdeviceptr *range_start,
                  size_t *range_bytes)
{
    uint64_t batches_after_first;
    uint64_t offset_elements;
    size_t offset_bytes;

    if (!range_start || !range_bytes || batch_count <= 0 || matrix_bytes == 0 ||
        (batch_count > 1 && stride == 0))
        return false;
    if (batch_count == 1) {
        *range_start = base;
        *range_bytes = matrix_bytes;
        return true;
    }
    batches_after_first = (uint64_t)(batch_count - 1);
    if (batches_after_first != 0 &&
        stride_magnitude(stride) > UINT64_MAX / batches_after_first)
        return false;
    offset_elements = stride_magnitude(stride) * batches_after_first;
    if (offset_elements > SIZE_MAX / sizeof(double))
        return false;
    offset_bytes = (size_t)offset_elements * sizeof(double);
    if (offset_bytes > SIZE_MAX - matrix_bytes)
        return false;
    *range_bytes = offset_bytes + matrix_bytes;

    if (stride < 0) {
        if (base < offset_bytes)
            return false;
        *range_start = base - offset_bytes;
    } else {
        *range_start = base;
        if (base > UINT64_MAX - offset_bytes)
            return false;
    }
    return true;
}

static cublasStatus_t
prepare_dgemm(cublasHandle_t candidate,
              cublasOperation_t transa,
              cublasOperation_t transb,
              int m,
              int n,
              int k,
              const double *alpha,
              int lda,
              long long stride_a,
              int ldb,
              long long stride_b,
              const double *beta,
              int ldc,
              long long stride_c,
              int batch_count,
              bool strided,
              struct dgemm_plan *plan,
              cublas_handle_scope *scope)
{
    cublasHandle_t handle;
    cublasStatus_t status = validate_handle(candidate, &handle, scope);
    int a_rows, a_columns, b_rows, b_columns;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (!plan || !alpha || !beta ||
        (transa != CUBLAS_OP_N && transa != CUBLAS_OP_T && transa != CUBLAS_OP_C) ||
        (transb != CUBLAS_OP_N && transb != CUBLAS_OP_T && transb != CUBLAS_OP_C) ||
        m < 0 || n < 0 || k < 0 || batch_count < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (strided && (stride_a == 0 || stride_b == 0 || stride_c == 0))
        return CUBLAS_STATUS_INVALID_VALUE;

    memset(plan, 0, sizeof(*plan));
    plan->handle = handle;
    plan->m = m;
    plan->n = n;
    plan->k = k;
    plan->lda = lda;
    plan->ldb = ldb;
    plan->ldc = ldc;
    plan->op_a = transa == CUBLAS_OP_N ? 0u : 1u;
    plan->op_b = transb == CUBLAS_OP_N ? 0u : 1u;
    plan->batch_count = strided ? batch_count : 1;
    plan->stride_a = strided ? stride_a : 0;
    plan->stride_b = strided ? stride_b : 0;
    plan->stride_c = strided ? stride_c : 0;
    plan->no_op = m == 0 || n == 0 || plan->batch_count == 0;
    plan->alpha = 0.0;
    plan->beta = 0.0;
    plan->read_inputs = true;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
        plan->alpha = *alpha;
        plan->beta = *beta;
        plan->read_inputs = plan->alpha != 0.0;
    } else if (handle->pointer_mode != CUBLAS_POINTER_MODE_DEVICE) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    a_rows = transa == CUBLAS_OP_N ? m : k;
    a_columns = transa == CUBLAS_OP_N ? k : m;
    b_rows = transb == CUBLAS_OP_N ? k : n;
    b_columns = transb == CUBLAS_OP_N ? n : k;
    if (lda < (a_rows > 1 ? a_rows : 1) ||
        ldb < (b_rows > 1 ? b_rows : 1) ||
        ldc < (m > 1 ? m : 1))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (plan->no_op)
        return CUBLAS_STATUS_SUCCESS;

    if (!matrix_span(m, n, ldc, sizeof(double), &plan->c_bytes) ||
        !size_multiply((size_t)m, (size_t)n, &plan->matrix_elements) ||
        !size_multiply(plan->matrix_elements, (size_t)plan->batch_count,
                       &plan->total_elements))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (plan->read_inputs && k != 0 &&
        (!matrix_span(a_rows, a_columns, lda, sizeof(double), &plan->a_bytes) ||
         !matrix_span(b_rows, b_columns, ldb, sizeof(double), &plan->b_bytes)))
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
validate_dgemm_addresses(const struct dgemm_plan *plan,
                         const double *alpha,
                         const double *a,
                         const double *b,
                         const double *beta,
                         double *c)
{
    CUdeviceptr range_start;
    size_t range_bytes;
    CUdeviceptr device_a = (CUdeviceptr)(uintptr_t)a;
    CUdeviceptr device_b = (CUdeviceptr)(uintptr_t)b;
    CUdeviceptr device_c = (CUdeviceptr)(uintptr_t)c;
    struct gemm_plan output_plan;

    if (plan->no_op)
        return CUBLAS_STATUS_SUCCESS;
    if (plan->handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        CUdeviceptr device_alpha = (CUdeviceptr)(uintptr_t)alpha;
        CUdeviceptr device_beta = (CUdeviceptr)(uintptr_t)beta;
        if ((device_alpha & (sizeof(double) - 1u)) != 0 ||
            (device_beta & (sizeof(double) - 1u)) != 0 ||
            !device_range_contains(device_alpha, sizeof(double)) ||
            !device_range_contains(device_beta, sizeof(double)))
            return CUBLAS_STATUS_INVALID_VALUE;
    }
    if ((device_c & (sizeof(double) - 1u)) != 0 ||
        (plan->read_inputs && plan->k != 0 &&
         (((device_a & (sizeof(double) - 1u)) != 0) ||
          ((device_b & (sizeof(double) - 1u)) != 0))))
        return CUBLAS_STATUS_INVALID_VALUE;

    memset(&output_plan, 0, sizeof(output_plan));
    output_plan.m = plan->m;
    output_plan.n = plan->n;
    output_plan.ldc = plan->ldc;
    output_plan.c_bytes = plan->c_bytes;
    output_plan.c_element_size = sizeof(double);
    if (plan->batch_count > 1 &&
        c_batches_overlap(&output_plan, plan->stride_c, plan->batch_count))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (!dgemm_batch_range(device_c, plan->stride_c, plan->batch_count,
                           plan->c_bytes, &range_start, &range_bytes) ||
        !device_range_contains(range_start, range_bytes))
        return CUBLAS_STATUS_INVALID_VALUE;

    if (plan->read_inputs && plan->k != 0) {
        if (!dgemm_batch_range(device_a, plan->stride_a, plan->batch_count,
                               plan->a_bytes, &range_start, &range_bytes) ||
            !device_range_contains(range_start, range_bytes) ||
            !dgemm_batch_range(device_b, plan->stride_b, plan->batch_count,
                               plan->b_bytes, &range_start, &range_bytes) ||
            !device_range_contains(range_start, range_bytes))
            return CUBLAS_STATUS_INVALID_VALUE;
    }
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
submit_dgemm(const struct dgemm_plan *plan,
             const double *alpha,
             const double *a,
             const double *b,
             const double *beta,
             double *c)
{
    const CUdeviceptr device_a = (CUdeviceptr)(uintptr_t)a;
    const CUdeviceptr device_b = (CUdeviceptr)(uintptr_t)b;
    const CUdeviceptr device_c = (CUdeviceptr)(uintptr_t)c;
    const bool device_scalars = plan->handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE;
    const unsigned int grid_x = ((unsigned int)plan->m + 15u) / 16u;
    cublasStatus_t status = ensure_gemm_double_kernel(plan->handle);

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    for (uint64_t batch_base = 0;
         batch_base < (uint64_t)plan->batch_count;) {
        uint64_t batches_left = (uint64_t)plan->batch_count - batch_base;
        unsigned int grid_z = (unsigned int)(batches_left < 65535u
                                                  ? batches_left : 65535u);
        for (uint64_t column_base = 0;
             column_base < (uint64_t)plan->n;) {
            uint64_t columns_left = (uint64_t)plan->n - column_base;
            unsigned int grid_y = (unsigned int)((columns_left + 15u) / 16u);
            nvk_cublas_gemm_f64_params params;
            void *kernel_parameters[] = { &params };
            CUresult driver_result;

            if (grid_y > 65535u)
                grid_y = 65535u;
            memset(&params, 0, sizeof(params));
            params.a = (uint64_t)device_a;
            params.b = (uint64_t)device_b;
            params.c = (uint64_t)device_c;
            params.alpha_pointer = device_scalars ? (uint64_t)(uintptr_t)alpha : 0;
            params.beta_pointer = device_scalars ? (uint64_t)(uintptr_t)beta : 0;
            params.m = (uint32_t)plan->m;
            params.n = (uint32_t)plan->n;
            params.k = (uint32_t)plan->k;
            params.lda = (uint32_t)plan->lda;
            params.ldb = (uint32_t)plan->ldb;
            params.ldc = (uint32_t)plan->ldc;
            params.op_a = plan->op_a;
            params.op_b = plan->op_b;
            params.batch_count = (uint32_t)plan->batch_count;
            params.stride_a = (int64_t)plan->stride_a;
            params.stride_b = (int64_t)plan->stride_b;
            params.stride_c = (int64_t)plan->stride_c;
            params.batch_base = batch_base;
            params.column_base = column_base;
            params.alpha_value = device_scalars ? 0.0 : plan->alpha;
            params.beta_value = device_scalars ? 0.0 : plan->beta;
            params.pointer_mode = device_scalars ? 1u : 0u;
            params.read_inputs = plan->read_inputs ? 1u : 0u;

            driver_result = cuLaunchKernel(plan->handle->gemm_double,
                                           grid_x, grid_y, grid_z,
                                           16, 16, 1,
                                           0, (CUstream)plan->handle->stream,
                                           kernel_parameters, NULL);
            if (driver_result != CUDA_SUCCESS)
                return map_driver_error(driver_result);
            column_base += (uint64_t)grid_y * 16u;
        }
        batch_base += grid_z;
    }
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
dgemm_impl(cublasHandle_t handle,
           cublasOperation_t transa,
           cublasOperation_t transb,
           int m,
           int n,
           int k,
           const double *alpha,
           const double *a,
           int lda,
           long long stride_a,
           const double *b,
           int ldb,
           long long stride_b,
           const double *beta,
           double *c,
           int ldc,
           long long stride_c,
           int batch_count,
           bool strided)
{
    struct dgemm_plan plan;
    cublas_handle_scope scope __attribute__((cleanup(release_handle_scope))) = {0};
    cublasStatus_t status = prepare_dgemm(handle, transa, transb, m, n, k,
                                          alpha, lda, stride_a,
                                          ldb, stride_b, beta, ldc,
                                          stride_c, batch_count, strided, &plan,
                                          &scope);
    if (status != CUBLAS_STATUS_SUCCESS || plan.no_op)
        return status;
    status = validate_dgemm_addresses(&plan, alpha, a, b, beta, c);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    return submit_dgemm(&plan, alpha, a, b, beta, c);
}

cublasStatus_t
cublasDgemm_v2(cublasHandle_t handle,
               cublasOperation_t transa,
               cublasOperation_t transb,
               int m,
               int n,
               int k,
               const double *alpha,
               const double *a,
               int lda,
               const double *b,
               int ldb,
               const double *beta,
               double *c,
               int ldc)
{
    return dgemm_impl(handle, transa, transb, m, n, k,
                      alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0,
                      1, false);
}

cublasStatus_t
cublasDgemmStridedBatched(cublasHandle_t handle,
                          cublasOperation_t transa,
                          cublasOperation_t transb,
                          int m,
                          int n,
                          int k,
                          const double *alpha,
                          const double *a,
                          int lda,
                          long long int stride_a,
                          const double *b,
                          int ldb,
                          long long int stride_b,
                          const double *beta,
                          double *c,
                          int ldc,
                          long long int stride_c,
                          int batch_count)
{
    return dgemm_impl(handle, transa, transb, m, n, k,
                      alpha, a, lda, stride_a, b, ldb, stride_b,
                      beta, c, ldc, stride_c, batch_count, true);
}

struct complex_gemm_plan {
    cublasHandle_t handle;
    int m, n, k;
    int lda, ldb, ldc;
    uint32_t op_a, op_b;
    int batch_count;
    long long stride_a, stride_b, stride_c;
    size_t element_size;
    size_t a_bytes, b_bytes, c_bytes;
    size_t matrix_elements, total_elements;
    double alpha_real, alpha_imag;
    double beta_real, beta_imag;
    bool is_double;
    bool no_op;
    bool read_inputs;
};

static bool
complex_batch_range(CUdeviceptr base,
                    long long stride,
                    int batch_count,
                    size_t element_size,
                    size_t matrix_bytes,
                    CUdeviceptr *range_start,
                    size_t *range_bytes)
{
    uint64_t batches_after_first;
    uint64_t offset_elements;
    size_t offset_bytes;

    if (!range_start || !range_bytes || batch_count <= 0 ||
        element_size == 0 || matrix_bytes == 0 ||
        (batch_count > 1 && stride == 0))
        return false;
    if (batch_count == 1) {
        *range_start = base;
        *range_bytes = matrix_bytes;
        return true;
    }
    batches_after_first = (uint64_t)(batch_count - 1);
    if (stride_magnitude(stride) > UINT64_MAX / batches_after_first)
        return false;
    offset_elements = stride_magnitude(stride) * batches_after_first;
    if (offset_elements > SIZE_MAX / element_size)
        return false;
    offset_bytes = (size_t)offset_elements * element_size;
    if (offset_bytes > SIZE_MAX - matrix_bytes)
        return false;
    *range_bytes = offset_bytes + matrix_bytes;
    if (stride < 0) {
        if (base < offset_bytes)
            return false;
        *range_start = base - offset_bytes;
    } else {
        *range_start = base;
        if (base > UINT64_MAX - offset_bytes)
            return false;
    }
    return true;
}

static cublasStatus_t
prepare_complex_gemm(cublasHandle_t candidate,
                     cublasOperation_t transa,
                     cublasOperation_t transb,
                     int m,
                     int n,
                     int k,
                     const void *alpha,
                     int lda,
                     long long stride_a,
                     int ldb,
                     long long stride_b,
                     const void *beta,
                     int ldc,
                     long long stride_c,
                     int batch_count,
                     bool is_double,
                     bool strided,
                     struct complex_gemm_plan *plan,
                     cublas_handle_scope *scope)
{
    cublasHandle_t handle;
    cublasStatus_t status = validate_handle(candidate, &handle, scope);
    int a_rows, a_columns, b_rows, b_columns;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (!plan || !alpha || !beta ||
        (transa != CUBLAS_OP_N && transa != CUBLAS_OP_T && transa != CUBLAS_OP_C) ||
        (transb != CUBLAS_OP_N && transb != CUBLAS_OP_T && transb != CUBLAS_OP_C) ||
        m < 0 || n < 0 || k < 0 || batch_count < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (strided && (stride_a == 0 || stride_b == 0 || stride_c == 0))
        return CUBLAS_STATUS_INVALID_VALUE;

    memset(plan, 0, sizeof(*plan));
    plan->handle = handle;
    plan->m = m;
    plan->n = n;
    plan->k = k;
    plan->lda = lda;
    plan->ldb = ldb;
    plan->ldc = ldc;
    plan->op_a = (uint32_t)transa;
    plan->op_b = (uint32_t)transb;
    plan->batch_count = strided ? batch_count : 1;
    plan->stride_a = strided ? stride_a : 0;
    plan->stride_b = strided ? stride_b : 0;
    plan->stride_c = strided ? stride_c : 0;
    plan->element_size = is_double ? sizeof(cuDoubleComplex) : sizeof(cuComplex);
    plan->is_double = is_double;
    plan->no_op = m == 0 || n == 0 || plan->batch_count == 0;
    plan->read_inputs = true;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
        if (is_double) {
            const cuDoubleComplex *alpha_value = (const cuDoubleComplex *)alpha;
            const cuDoubleComplex *beta_value = (const cuDoubleComplex *)beta;
            plan->alpha_real = alpha_value->x;
            plan->alpha_imag = alpha_value->y;
            plan->beta_real = beta_value->x;
            plan->beta_imag = beta_value->y;
        } else {
            const cuComplex *alpha_value = (const cuComplex *)alpha;
            const cuComplex *beta_value = (const cuComplex *)beta;
            plan->alpha_real = alpha_value->x;
            plan->alpha_imag = alpha_value->y;
            plan->beta_real = beta_value->x;
            plan->beta_imag = beta_value->y;
        }
        plan->read_inputs = plan->alpha_real != 0.0 || plan->alpha_imag != 0.0;
    } else if (handle->pointer_mode != CUBLAS_POINTER_MODE_DEVICE) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    a_rows = transa == CUBLAS_OP_N ? m : k;
    a_columns = transa == CUBLAS_OP_N ? k : m;
    b_rows = transb == CUBLAS_OP_N ? k : n;
    b_columns = transb == CUBLAS_OP_N ? n : k;
    if (lda < (a_rows > 1 ? a_rows : 1) ||
        ldb < (b_rows > 1 ? b_rows : 1) ||
        ldc < (m > 1 ? m : 1))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (plan->no_op)
        return CUBLAS_STATUS_SUCCESS;

    if (!matrix_span(m, n, ldc, plan->element_size, &plan->c_bytes) ||
        !size_multiply((size_t)m, (size_t)n, &plan->matrix_elements) ||
        !size_multiply(plan->matrix_elements, (size_t)plan->batch_count,
                       &plan->total_elements))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (plan->read_inputs && k != 0 &&
        (!matrix_span(a_rows, a_columns, lda, plan->element_size, &plan->a_bytes) ||
         !matrix_span(b_rows, b_columns, ldb, plan->element_size, &plan->b_bytes)))
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
validate_complex_gemm_addresses(const struct complex_gemm_plan *plan,
                                const void *alpha,
                                const void *a,
                                const void *b,
                                const void *beta,
                                void *c)
{
    CUdeviceptr range_start;
    size_t range_bytes;
    CUdeviceptr device_a = (CUdeviceptr)(uintptr_t)a;
    CUdeviceptr device_b = (CUdeviceptr)(uintptr_t)b;
    CUdeviceptr device_c = (CUdeviceptr)(uintptr_t)c;
    struct gemm_plan output_plan;

    if (plan->no_op)
        return CUBLAS_STATUS_SUCCESS;
    if (plan->handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        CUdeviceptr device_alpha = (CUdeviceptr)(uintptr_t)alpha;
        CUdeviceptr device_beta = (CUdeviceptr)(uintptr_t)beta;
        if ((device_alpha & (plan->element_size - 1u)) != 0 ||
            (device_beta & (plan->element_size - 1u)) != 0 ||
            !device_range_contains(device_alpha, plan->element_size) ||
            !device_range_contains(device_beta, plan->element_size))
            return CUBLAS_STATUS_INVALID_VALUE;
    }
    if ((device_c & (plan->element_size - 1u)) != 0 ||
        (plan->read_inputs && plan->k != 0 &&
         (((device_a & (plan->element_size - 1u)) != 0) ||
          ((device_b & (plan->element_size - 1u)) != 0))))
        return CUBLAS_STATUS_INVALID_VALUE;

    memset(&output_plan, 0, sizeof(output_plan));
    output_plan.m = plan->m;
    output_plan.n = plan->n;
    output_plan.ldc = plan->ldc;
    output_plan.c_bytes = plan->c_bytes;
    output_plan.c_element_size = plan->element_size;
    if (plan->batch_count > 1 &&
        c_batches_overlap(&output_plan, plan->stride_c, plan->batch_count))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (!complex_batch_range(device_c, plan->stride_c, plan->batch_count,
                             plan->element_size, plan->c_bytes,
                             &range_start, &range_bytes) ||
        !device_range_contains(range_start, range_bytes))
        return CUBLAS_STATUS_INVALID_VALUE;

    if (plan->read_inputs && plan->k != 0) {
        if (!complex_batch_range(device_a, plan->stride_a, plan->batch_count,
                                 plan->element_size, plan->a_bytes,
                                 &range_start, &range_bytes) ||
            !device_range_contains(range_start, range_bytes) ||
            !complex_batch_range(device_b, plan->stride_b, plan->batch_count,
                                 plan->element_size, plan->b_bytes,
                                 &range_start, &range_bytes) ||
            !device_range_contains(range_start, range_bytes))
            return CUBLAS_STATUS_INVALID_VALUE;
    }
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
submit_complex_gemm(const struct complex_gemm_plan *plan,
                    const void *alpha,
                    const void *a,
                    const void *b,
                    const void *beta,
                    void *c)
{
    const CUdeviceptr device_a = (CUdeviceptr)(uintptr_t)a;
    const CUdeviceptr device_b = (CUdeviceptr)(uintptr_t)b;
    const CUdeviceptr device_c = (CUdeviceptr)(uintptr_t)c;
    const bool device_scalars = plan->handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE;
    const unsigned int grid_x = ((unsigned int)plan->m + 15u) / 16u;
    cublasStatus_t status = ensure_gemm_complex_kernels(plan->handle);

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    for (uint64_t batch_base = 0;
         batch_base < (uint64_t)plan->batch_count;) {
        uint64_t batches_left = (uint64_t)plan->batch_count - batch_base;
        unsigned int grid_z = (unsigned int)(batches_left < 65535u
                                                  ? batches_left : 65535u);
        for (uint64_t column_base = 0;
             column_base < (uint64_t)plan->n;) {
            uint64_t columns_left = (uint64_t)plan->n - column_base;
            unsigned int grid_y = (unsigned int)((columns_left + 15u) / 16u);
            CUresult driver_result;

            if (grid_y > 65535u)
                grid_y = 65535u;
            if (plan->is_double) {
                nvk_cublas_gemm_c64_params params;
                void *kernel_parameters[] = { &params };
                memset(&params, 0, sizeof(params));
                params.a = (uint64_t)device_a;
                params.b = (uint64_t)device_b;
                params.c = (uint64_t)device_c;
                params.alpha_pointer = device_scalars ? (uint64_t)(uintptr_t)alpha : 0;
                params.beta_pointer = device_scalars ? (uint64_t)(uintptr_t)beta : 0;
                params.m = (uint32_t)plan->m;
                params.n = (uint32_t)plan->n;
                params.k = (uint32_t)plan->k;
                params.lda = (uint32_t)plan->lda;
                params.ldb = (uint32_t)plan->ldb;
                params.ldc = (uint32_t)plan->ldc;
                params.op_a = plan->op_a;
                params.op_b = plan->op_b;
                params.batch_count = (uint32_t)plan->batch_count;
                params.stride_a = (int64_t)plan->stride_a;
                params.stride_b = (int64_t)plan->stride_b;
                params.stride_c = (int64_t)plan->stride_c;
                params.batch_base = batch_base;
                params.column_base = column_base;
                params.alpha_real = device_scalars ? 0.0 : plan->alpha_real;
                params.alpha_imag = device_scalars ? 0.0 : plan->alpha_imag;
                params.beta_real = device_scalars ? 0.0 : plan->beta_real;
                params.beta_imag = device_scalars ? 0.0 : plan->beta_imag;
                params.pointer_mode = device_scalars ? 1u : 0u;
                params.read_inputs = plan->read_inputs ? 1u : 0u;
                driver_result = cuLaunchKernel(plan->handle->gemm_c64,
                                               grid_x, grid_y, grid_z,
                                               16, 16, 1,
                                               0, (CUstream)plan->handle->stream,
                                               kernel_parameters, NULL);
            } else {
                nvk_cublas_gemm_c32_params params;
                void *kernel_parameters[] = { &params };
                memset(&params, 0, sizeof(params));
                params.a = (uint64_t)device_a;
                params.b = (uint64_t)device_b;
                params.c = (uint64_t)device_c;
                params.alpha_pointer = device_scalars ? (uint64_t)(uintptr_t)alpha : 0;
                params.beta_pointer = device_scalars ? (uint64_t)(uintptr_t)beta : 0;
                params.m = (uint32_t)plan->m;
                params.n = (uint32_t)plan->n;
                params.k = (uint32_t)plan->k;
                params.lda = (uint32_t)plan->lda;
                params.ldb = (uint32_t)plan->ldb;
                params.ldc = (uint32_t)plan->ldc;
                params.op_a = plan->op_a;
                params.op_b = plan->op_b;
                params.batch_count = (uint32_t)plan->batch_count;
                params.stride_a = (int64_t)plan->stride_a;
                params.stride_b = (int64_t)plan->stride_b;
                params.stride_c = (int64_t)plan->stride_c;
                params.batch_base = batch_base;
                params.column_base = column_base;
                params.alpha_real = device_scalars ? 0.0f : (float)plan->alpha_real;
                params.alpha_imag = device_scalars ? 0.0f : (float)plan->alpha_imag;
                params.beta_real = device_scalars ? 0.0f : (float)plan->beta_real;
                params.beta_imag = device_scalars ? 0.0f : (float)plan->beta_imag;
                params.pointer_mode = device_scalars ? 1u : 0u;
                params.read_inputs = plan->read_inputs ? 1u : 0u;
                driver_result = cuLaunchKernel(plan->handle->gemm_c32,
                                               grid_x, grid_y, grid_z,
                                               16, 16, 1,
                                               0, (CUstream)plan->handle->stream,
                                               kernel_parameters, NULL);
            }
            if (driver_result != CUDA_SUCCESS)
                return map_driver_error(driver_result);
            column_base += (uint64_t)grid_y * 16u;
        }
        batch_base += grid_z;
    }
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
complex_gemm_impl(cublasHandle_t handle,
                  cublasOperation_t transa,
                  cublasOperation_t transb,
                  int m,
                  int n,
                  int k,
                  const void *alpha,
                  const void *a,
                  int lda,
                  long long stride_a,
                  const void *b,
                  int ldb,
                  long long stride_b,
                  const void *beta,
                  void *c,
                  int ldc,
                  long long stride_c,
                  int batch_count,
                  bool is_double,
                  bool strided)
{
    struct complex_gemm_plan plan;
    cublas_handle_scope scope __attribute__((cleanup(release_handle_scope))) = {0};
    cublasStatus_t status = prepare_complex_gemm(
        handle, transa, transb, m, n, k, alpha, lda, stride_a,
        ldb, stride_b, beta, ldc, stride_c, batch_count,
        is_double, strided, &plan, &scope);
    if (status != CUBLAS_STATUS_SUCCESS || plan.no_op)
        return status;
    status = validate_complex_gemm_addresses(&plan, alpha, a, b, beta, c);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    return submit_complex_gemm(&plan, alpha, a, b, beta, c);
}

cublasStatus_t
cublasCgemm_v2(cublasHandle_t handle,
               cublasOperation_t transa,
               cublasOperation_t transb,
               int m,
               int n,
               int k,
               const cuComplex *alpha,
               const cuComplex *a,
               int lda,
               const cuComplex *b,
               int ldb,
               const cuComplex *beta,
               cuComplex *c,
               int ldc)
{
    return complex_gemm_impl(handle, transa, transb, m, n, k,
                             alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0,
                             1, false, false);
}

cublasStatus_t
cublasZgemm_v2(cublasHandle_t handle,
               cublasOperation_t transa,
               cublasOperation_t transb,
               int m,
               int n,
               int k,
               const cuDoubleComplex *alpha,
               const cuDoubleComplex *a,
               int lda,
               const cuDoubleComplex *b,
               int ldb,
               const cuDoubleComplex *beta,
               cuDoubleComplex *c,
               int ldc)
{
    return complex_gemm_impl(handle, transa, transb, m, n, k,
                             alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0,
                             1, true, false);
}

cublasStatus_t
cublasCgemmStridedBatched(cublasHandle_t handle,
                          cublasOperation_t transa,
                          cublasOperation_t transb,
                          int m,
                          int n,
                          int k,
                          const cuComplex *alpha,
                          const cuComplex *a,
                          int lda,
                          long long int stride_a,
                          const cuComplex *b,
                          int ldb,
                          long long int stride_b,
                          const cuComplex *beta,
                          cuComplex *c,
                          int ldc,
                          long long int stride_c,
                          int batch_count)
{
    return complex_gemm_impl(handle, transa, transb, m, n, k,
                             alpha, a, lda, stride_a, b, ldb, stride_b,
                             beta, c, ldc, stride_c, batch_count, false, true);
}

cublasStatus_t
cublasZgemmStridedBatched(cublasHandle_t handle,
                          cublasOperation_t transa,
                          cublasOperation_t transb,
                          int m,
                          int n,
                          int k,
                          const cuDoubleComplex *alpha,
                          const cuDoubleComplex *a,
                          int lda,
                          long long int stride_a,
                          const cuDoubleComplex *b,
                          int ldb,
                          long long int stride_b,
                          const cuDoubleComplex *beta,
                          cuDoubleComplex *c,
                          int ldc,
                          long long int stride_c,
                          int batch_count)
{
    return complex_gemm_impl(handle, transa, transb, m, n, k,
                             alpha, a, lda, stride_a, b, ldb, stride_b,
                             beta, c, ldc, stride_c, batch_count, true, true);
}

static bool
vector_span_bytes(int count, int increment, size_t *bytes_out)
{
    uint64_t magnitude;
    size_t elements;

    if (count <= 0 || increment == 0 || !bytes_out)
        return false;
    magnitude = increment < 0
        ? (uint64_t)(-(int64_t)increment)
        : (uint64_t)increment;
    if (!size_multiply((size_t)(count - 1), (size_t)magnitude, &elements) ||
        elements == SIZE_MAX)
        return false;
    elements++;
    return size_multiply(elements, sizeof(float), bytes_out);
}

static cublasStatus_t
read_or_defer_scalar(cublasHandle_t handle,
                     const float *scalar,
                     uint64_t *device_pointer_out,
                     float *host_value_out)
{
    CUdeviceptr pointer = (CUdeviceptr)(uintptr_t)scalar;

    if (!scalar || !device_pointer_out || !host_value_out)
        return CUBLAS_STATUS_INVALID_VALUE;
    *device_pointer_out = 0;
    *host_value_out = 0.0f;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        if ((pointer & 3u) != 0 || !device_range_contains(pointer, sizeof(float)))
            return CUBLAS_STATUS_INVALID_VALUE;
        *device_pointer_out = (uint64_t)pointer;
    } else {
        memcpy(host_value_out, scalar, sizeof(*host_value_out));
    }
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
validate_float_vector(CUdeviceptr pointer, int count, int increment)
{
    size_t bytes;

    if ((pointer & 3u) != 0 ||
        !vector_span_bytes(count, increment, &bytes) ||
        !device_range_contains(pointer, bytes))
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_SUCCESS;
}

static bool
double_vector_span_bytes(int count, int increment, size_t *bytes_out)
{
    uint64_t magnitude;
    size_t elements;

    if (count <= 0 || increment == 0 || !bytes_out)
        return false;
    magnitude = increment < 0
        ? (uint64_t)(-(int64_t)increment)
        : (uint64_t)increment;
    if (!size_multiply((size_t)(count - 1), (size_t)magnitude, &elements) ||
        elements == SIZE_MAX)
        return false;
    elements++;
    return size_multiply(elements, sizeof(double), bytes_out);
}

static cublasStatus_t
read_or_defer_double_scalar(cublasHandle_t handle,
                            const double *scalar,
                            uint64_t *device_pointer_out,
                            double *host_value_out)
{
    CUdeviceptr pointer = (CUdeviceptr)(uintptr_t)scalar;

    if (!scalar || !device_pointer_out || !host_value_out)
        return CUBLAS_STATUS_INVALID_VALUE;
    *device_pointer_out = 0;
    *host_value_out = 0.0;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        if ((pointer & 7u) != 0 || !device_range_contains(pointer, sizeof(double)))
            return CUBLAS_STATUS_INVALID_VALUE;
        *device_pointer_out = (uint64_t)pointer;
    } else {
        memcpy(host_value_out, scalar, sizeof(*host_value_out));
    }
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
validate_double_vector(CUdeviceptr pointer, int count, int increment)
{
    size_t bytes;

    if ((pointer & 7u) != 0 ||
        !double_vector_span_bytes(count, increment, &bytes) ||
        !device_range_contains(pointer, bytes))
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_SUCCESS;
}

static bool
complex_vector_span_bytes(int count,
                          int increment,
                          size_t element_size,
                          size_t *bytes_out)
{
    uint64_t magnitude;
    size_t elements;

    if (count <= 0 || increment == 0 || element_size == 0 || !bytes_out)
        return false;
    magnitude = increment < 0
        ? (uint64_t)(-(int64_t)increment)
        : (uint64_t)increment;
    if (!size_multiply((size_t)(count - 1), (size_t)magnitude, &elements) ||
        elements == SIZE_MAX)
        return false;
    elements++;
    return size_multiply(elements, element_size, bytes_out);
}

static cublasStatus_t
validate_complex_vector(CUdeviceptr pointer,
                        int count,
                        int increment,
                        size_t element_size)
{
    size_t bytes;

    if (element_size == 0 || (pointer & (element_size - 1u)) != 0 ||
        !complex_vector_span_bytes(count, increment, element_size, &bytes) ||
        !device_range_contains(pointer, bytes))
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasSaxpy_v2(cublasHandle_t candidate,
               int n,
               const float *alpha,
               const float *x,
               int incx,
               float *y,
               int incy)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    nvk_cublas_vector_f32_host_params host_parameters;
    nvk_cublas_vector_f32_device_params device_parameters;
    CUfunction function;
    uint64_t alpha_pointer;
    float alpha_value;
    size_t grid_blocks;
    void *kernel_parameters[1];
    CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    CUdeviceptr device_y = (CUdeviceptr)(uintptr_t)y;
    CUresult driver_result;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (n < 0 || incx == 0 || incy == 0 || !alpha)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0)
        return CUBLAS_STATUS_SUCCESS;

    status = read_or_defer_scalar(handle, alpha, &alpha_pointer, &alpha_value);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST && alpha_value == 0.0f)
        return CUBLAS_STATUS_SUCCESS;

    status = validate_float_vector(device_x, n, incx);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = validate_float_vector(device_y, n, incy);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    status = ensure_vectors_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        memset(&device_parameters, 0, sizeof(device_parameters));
        device_parameters.x = (uint64_t)device_x;
        device_parameters.y = (uint64_t)device_y;
        device_parameters.scalar_pointer = alpha_pointer;
        device_parameters.n = (uint32_t)n;
        device_parameters.incx = incx;
        device_parameters.incy = incy;
        device_parameters.operation = NVK_CUBLAS_VECTOR_AXPY;
        kernel_parameters[0] = &device_parameters;
        function = handle->vector_f32_device;
    } else {
        memset(&host_parameters, 0, sizeof(host_parameters));
        host_parameters.x = (uint64_t)device_x;
        host_parameters.y = (uint64_t)device_y;
        host_parameters.n = (uint32_t)n;
        host_parameters.incx = incx;
        host_parameters.incy = incy;
        host_parameters.operation = NVK_CUBLAS_VECTOR_AXPY;
        host_parameters.scalar_value = alpha_value;
        kernel_parameters[0] = &host_parameters;
        function = handle->vector_f32_host;
    }
    grid_blocks = ((size_t)n + 127u) / 128u;
    driver_result = cuLaunchKernel(function,
                                   (unsigned int)grid_blocks, 1, 1,
                                   128, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

cublasStatus_t
cublasSscal_v2(cublasHandle_t candidate,
               int n,
               const float *alpha,
               float *x,
               int incx)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    nvk_cublas_vector_f32_host_params host_parameters;
    nvk_cublas_vector_f32_device_params device_parameters;
    CUfunction function;
    uint64_t alpha_pointer;
    float alpha_value;
    size_t grid_blocks;
    void *kernel_parameters[1];
    CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    CUresult driver_result;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (n < 0 || incx == 0 || !alpha)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0)
        return CUBLAS_STATUS_SUCCESS;

    status = read_or_defer_scalar(handle, alpha, &alpha_pointer, &alpha_value);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST && alpha_value == 1.0f)
        return CUBLAS_STATUS_SUCCESS;

    status = validate_float_vector(device_x, n, incx);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = ensure_vectors_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        memset(&device_parameters, 0, sizeof(device_parameters));
        device_parameters.x = (uint64_t)device_x;
        device_parameters.scalar_pointer = alpha_pointer;
        device_parameters.n = (uint32_t)n;
        device_parameters.incx = incx;
        device_parameters.operation = NVK_CUBLAS_VECTOR_SCAL;
        kernel_parameters[0] = &device_parameters;
        function = handle->vector_f32_device;
    } else {
        memset(&host_parameters, 0, sizeof(host_parameters));
        host_parameters.x = (uint64_t)device_x;
        host_parameters.n = (uint32_t)n;
        host_parameters.incx = incx;
        host_parameters.operation = NVK_CUBLAS_VECTOR_SCAL;
        host_parameters.scalar_value = alpha_value;
        kernel_parameters[0] = &host_parameters;
        function = handle->vector_f32_host;
    }
    grid_blocks = ((size_t)n + 127u) / 128u;
    driver_result = cuLaunchKernel(function,
                                   (unsigned int)grid_blocks, 1, 1,
                                   128, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

static cublasStatus_t
gemv_f32_with_handle(cublasHandle_t handle,
               cublasOperation_t trans,
               int m,
               int n,
               const float *alpha,
               const float *a,
               int lda,
               const float *x,
               int incx,
               const float *beta,
               float *y,
               int incy,
               bool submit,
               bool *uses_inputs_out,
               bool *no_op_out)
{
    cublasStatus_t status;
    nvk_cublas_gemv_f32_host_params host_parameters;
    nvk_cublas_gemv_f32_device_params device_parameters;
    CUfunction function;
    uint64_t alpha_pointer;
    uint64_t beta_pointer;
    float alpha_value;
    float beta_value;
    int output_count;
    int inner_count;
    size_t y_bytes;
    size_t x_bytes = 0;
    size_t a_bytes = 0;
    size_t grid_blocks;
    bool use_inputs;
    CUdeviceptr device_a = (CUdeviceptr)(uintptr_t)a;
    CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    CUdeviceptr device_y = (CUdeviceptr)(uintptr_t)y;
    void *kernel_parameters[1];
    CUresult driver_result;

    if (uses_inputs_out)
        *uses_inputs_out = false;
    if (no_op_out)
        *no_op_out = false;
    if ((trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C) ||
        m < 0 || n < 0 || lda < (m > 1 ? m : 1) ||
        incx == 0 || incy == 0 || !alpha || !beta)
        return CUBLAS_STATUS_INVALID_VALUE;

    output_count = trans == CUBLAS_OP_N ? m : n;
    inner_count = trans == CUBLAS_OP_N ? n : m;
    if (output_count == 0) {
        if (no_op_out)
            *no_op_out = true;
        return CUBLAS_STATUS_SUCCESS;
    }

    status = read_or_defer_scalar(handle, alpha, &alpha_pointer, &alpha_value);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = read_or_defer_scalar(handle, beta, &beta_pointer, &beta_value);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    use_inputs = inner_count > 0 &&
        (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE || alpha_value != 0.0f);
    if (uses_inputs_out)
        *uses_inputs_out = use_inputs;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST &&
        alpha_value == 0.0f && beta_value == 1.0f) {
        if (no_op_out)
            *no_op_out = true;
        return CUBLAS_STATUS_SUCCESS;
    }

    if ((device_y & 3u) != 0 ||
        !vector_span_bytes(output_count, incy, &y_bytes) ||
        !device_range_contains(device_y, y_bytes))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (use_inputs) {
        if ((device_x & 3u) != 0 ||
            !vector_span_bytes(inner_count, incx, &x_bytes) ||
            !matrix_span(m, n, lda, sizeof(float), &a_bytes) ||
            !device_range_contains(device_x, x_bytes) ||
            !device_range_contains(device_a, a_bytes))
            return CUBLAS_STATUS_INVALID_VALUE;
    }

    if (!submit)
        return CUBLAS_STATUS_SUCCESS;

    status = ensure_vectors_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        memset(&device_parameters, 0, sizeof(device_parameters));
        device_parameters.a = (uint64_t)device_a;
        device_parameters.x = (uint64_t)device_x;
        device_parameters.y = (uint64_t)device_y;
        device_parameters.alpha_pointer = alpha_pointer;
        device_parameters.beta_pointer = beta_pointer;
        device_parameters.m = (uint32_t)m;
        device_parameters.n = (uint32_t)n;
        device_parameters.lda = (uint32_t)lda;
        device_parameters.incx = incx;
        device_parameters.incy = incy;
        device_parameters.trans = trans == CUBLAS_OP_N ? 0u : 1u;
        kernel_parameters[0] = &device_parameters;
        function = handle->gemv_f32_device;
    } else {
        memset(&host_parameters, 0, sizeof(host_parameters));
        host_parameters.a = (uint64_t)device_a;
        host_parameters.x = (uint64_t)device_x;
        host_parameters.y = (uint64_t)device_y;
        host_parameters.m = (uint32_t)m;
        host_parameters.n = (uint32_t)n;
        host_parameters.lda = (uint32_t)lda;
        host_parameters.incx = incx;
        host_parameters.incy = incy;
        host_parameters.trans = trans == CUBLAS_OP_N ? 0u : 1u;
        host_parameters.alpha_value = alpha_value;
        host_parameters.beta_value = beta_value;
        kernel_parameters[0] = &host_parameters;
        function = handle->gemv_f32_host;
    }
    grid_blocks = ((size_t)output_count + 127u) / 128u;
    driver_result = cuLaunchKernel(function,
                                   (unsigned int)grid_blocks, 1, 1,
                                   128, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}
CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgemv_v2(cublasHandle_t candidate,
               cublasOperation_t trans,
               int m,
               int n,
               const float *alpha,
               const float *a,
               int lda,
               const float *x,
               int incx,
               const float *beta,
               float *y,
               int incy)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    return gemv_f32_with_handle(handle, trans, m, n, alpha, a, lda, x, incx,
                                beta, y, incy, true, NULL, NULL);
}


cublasStatus_t
cublasDaxpy_v2(cublasHandle_t candidate,
               int n,
               const double *alpha,
               const double *x,
               int incx,
               double *y,
               int incy)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    nvk_cublas_vector_f64_host_params host_parameters;
    nvk_cublas_vector_f64_device_params device_parameters;
    CUfunction function;
    uint64_t alpha_pointer;
    double alpha_value;
    size_t grid_blocks;
    void *kernel_parameters[1];
    CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    CUdeviceptr device_y = (CUdeviceptr)(uintptr_t)y;
    CUresult driver_result;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (n < 0 || incx == 0 || incy == 0 || !alpha)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0)
        return CUBLAS_STATUS_SUCCESS;

    status = read_or_defer_double_scalar(handle, alpha, &alpha_pointer,
                                         &alpha_value);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST && alpha_value == 0.0)
        return CUBLAS_STATUS_SUCCESS;

    status = validate_double_vector(device_x, n, incx);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = validate_double_vector(device_y, n, incy);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = ensure_vectors_double_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        memset(&device_parameters, 0, sizeof(device_parameters));
        device_parameters.x = (uint64_t)device_x;
        device_parameters.y = (uint64_t)device_y;
        device_parameters.scalar_pointer = alpha_pointer;
        device_parameters.n = (uint32_t)n;
        device_parameters.incx = incx;
        device_parameters.incy = incy;
        device_parameters.operation = NVK_CUBLAS_VECTOR_AXPY;
        kernel_parameters[0] = &device_parameters;
        function = handle->vector_f64_device;
    } else {
        memset(&host_parameters, 0, sizeof(host_parameters));
        host_parameters.x = (uint64_t)device_x;
        host_parameters.y = (uint64_t)device_y;
        host_parameters.n = (uint32_t)n;
        host_parameters.incx = incx;
        host_parameters.incy = incy;
        host_parameters.operation = NVK_CUBLAS_VECTOR_AXPY;
        host_parameters.scalar_value = alpha_value;
        kernel_parameters[0] = &host_parameters;
        function = handle->vector_f64_host;
    }
    grid_blocks = ((size_t)n + 127u) / 128u;
    driver_result = cuLaunchKernel(function,
                                   (unsigned int)grid_blocks, 1, 1,
                                   128, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

cublasStatus_t
cublasDscal_v2(cublasHandle_t candidate,
               int n,
               const double *alpha,
               double *x,
               int incx)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    nvk_cublas_vector_f64_host_params host_parameters;
    nvk_cublas_vector_f64_device_params device_parameters;
    CUfunction function;
    uint64_t alpha_pointer;
    double alpha_value;
    size_t grid_blocks;
    void *kernel_parameters[1];
    CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    CUresult driver_result;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (n < 0 || incx == 0 || !alpha)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0)
        return CUBLAS_STATUS_SUCCESS;

    status = read_or_defer_double_scalar(handle, alpha, &alpha_pointer,
                                         &alpha_value);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST && alpha_value == 1.0)
        return CUBLAS_STATUS_SUCCESS;

    status = validate_double_vector(device_x, n, incx);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = ensure_vectors_double_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        memset(&device_parameters, 0, sizeof(device_parameters));
        device_parameters.x = (uint64_t)device_x;
        device_parameters.scalar_pointer = alpha_pointer;
        device_parameters.n = (uint32_t)n;
        device_parameters.incx = incx;
        device_parameters.operation = NVK_CUBLAS_VECTOR_SCAL;
        kernel_parameters[0] = &device_parameters;
        function = handle->vector_f64_device;
    } else {
        memset(&host_parameters, 0, sizeof(host_parameters));
        host_parameters.x = (uint64_t)device_x;
        host_parameters.n = (uint32_t)n;
        host_parameters.incx = incx;
        host_parameters.operation = NVK_CUBLAS_VECTOR_SCAL;
        host_parameters.scalar_value = alpha_value;
        kernel_parameters[0] = &host_parameters;
        function = handle->vector_f64_host;
    }
    grid_blocks = ((size_t)n + 127u) / 128u;
    driver_result = cuLaunchKernel(function,
                                   (unsigned int)grid_blocks, 1, 1,
                                   128, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

static cublasStatus_t
gemv_f64_with_handle(cublasHandle_t handle,
               cublasOperation_t trans,
               int m,
               int n,
               const double *alpha,
               const double *a,
               int lda,
               const double *x,
               int incx,
               const double *beta,
               double *y,
               int incy,
               bool submit,
               bool *uses_inputs_out,
               bool *no_op_out)
{
    cublasStatus_t status;
    nvk_cublas_gemv_f64_host_params host_parameters;
    nvk_cublas_gemv_f64_device_params device_parameters;
    CUfunction function;
    uint64_t alpha_pointer;
    uint64_t beta_pointer;
    double alpha_value;
    double beta_value;
    int output_count;
    int inner_count;
    size_t y_bytes;
    size_t x_bytes = 0;
    size_t a_bytes = 0;
    size_t grid_blocks;
    bool use_inputs;
    CUdeviceptr device_a = (CUdeviceptr)(uintptr_t)a;
    CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    CUdeviceptr device_y = (CUdeviceptr)(uintptr_t)y;
    void *kernel_parameters[1];
    CUresult driver_result;

    if (uses_inputs_out)
        *uses_inputs_out = false;
    if (no_op_out)
        *no_op_out = false;
    if ((trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C) ||
        m < 0 || n < 0 || lda < (m > 1 ? m : 1) ||
        incx == 0 || incy == 0 || !alpha || !beta)
        return CUBLAS_STATUS_INVALID_VALUE;

    output_count = trans == CUBLAS_OP_N ? m : n;
    inner_count = trans == CUBLAS_OP_N ? n : m;
    if (output_count == 0) {
        if (no_op_out)
            *no_op_out = true;
        return CUBLAS_STATUS_SUCCESS;
    }

    status = read_or_defer_double_scalar(handle, alpha, &alpha_pointer,
                                         &alpha_value);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = read_or_defer_double_scalar(handle, beta, &beta_pointer,
                                         &beta_value);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    use_inputs = inner_count > 0 &&
        (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE || alpha_value != 0.0);
    if (uses_inputs_out)
        *uses_inputs_out = use_inputs;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST &&
        alpha_value == 0.0 && beta_value == 1.0) {
        if (no_op_out)
            *no_op_out = true;
        return CUBLAS_STATUS_SUCCESS;
    }

    if ((device_y & 7u) != 0 ||
        !double_vector_span_bytes(output_count, incy, &y_bytes) ||
        !device_range_contains(device_y, y_bytes))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (use_inputs) {
        if ((device_x & 7u) != 0 ||
            !double_vector_span_bytes(inner_count, incx, &x_bytes) ||
            !matrix_span(m, n, lda, sizeof(double), &a_bytes) ||
            (device_a & 7u) != 0 ||
            !device_range_contains(device_x, x_bytes) ||
            !device_range_contains(device_a, a_bytes))
            return CUBLAS_STATUS_INVALID_VALUE;
    }

    if (!submit)
        return CUBLAS_STATUS_SUCCESS;

    status = ensure_vectors_double_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        memset(&device_parameters, 0, sizeof(device_parameters));
        device_parameters.a = (uint64_t)device_a;
        device_parameters.x = (uint64_t)device_x;
        device_parameters.y = (uint64_t)device_y;
        device_parameters.alpha_pointer = alpha_pointer;
        device_parameters.beta_pointer = beta_pointer;
        device_parameters.m = (uint32_t)m;
        device_parameters.n = (uint32_t)n;
        device_parameters.lda = (uint32_t)lda;
        device_parameters.incx = incx;
        device_parameters.incy = incy;
        device_parameters.trans = trans == CUBLAS_OP_N ? 0u : 1u;
        kernel_parameters[0] = &device_parameters;
        function = handle->gemv_f64_device;
    } else {
        memset(&host_parameters, 0, sizeof(host_parameters));
        host_parameters.a = (uint64_t)device_a;
        host_parameters.x = (uint64_t)device_x;
        host_parameters.y = (uint64_t)device_y;
        host_parameters.m = (uint32_t)m;
        host_parameters.n = (uint32_t)n;
        host_parameters.lda = (uint32_t)lda;
        host_parameters.incx = incx;
        host_parameters.incy = incy;
        host_parameters.trans = trans == CUBLAS_OP_N ? 0u : 1u;
        host_parameters.alpha_value = alpha_value;
        host_parameters.beta_value = beta_value;
        kernel_parameters[0] = &host_parameters;
        function = handle->gemv_f64_host;
    }
    grid_blocks = ((size_t)output_count + 127u) / 128u;
    driver_result = cuLaunchKernel(function,
                                   (unsigned int)grid_blocks, 1, 1,
                                   128, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}
CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDgemv_v2(cublasHandle_t candidate,
               cublasOperation_t trans,
               int m,
               int n,
               const double *alpha,
               const double *a,
               int lda,
               const double *x,
               int incx,
               const double *beta,
               double *y,
               int incy)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    return gemv_f64_with_handle(handle, trans, m, n, alpha, a, lda, x, incx,
                                beta, y, incy, true, NULL, NULL);
}


static cublasStatus_t
complex_gemv_with_handle(cublasHandle_t handle,
                  cublasOperation_t trans,
                  int m,
                  int n,
                  const void *alpha,
                  const void *a,
                  int lda,
                  const void *x,
                  int incx,
                  const void *beta,
                  void *y,
                  int incy,
                  bool is_double,
                  bool submit,
                  bool *uses_inputs_out,
                  bool *no_op_out)
{
    cublasStatus_t status;
    const size_t element_size = is_double ? sizeof(cuDoubleComplex) : sizeof(cuComplex);
    const size_t scalar_alignment = element_size;
    CUdeviceptr device_alpha = (CUdeviceptr)(uintptr_t)alpha;
    CUdeviceptr device_beta = (CUdeviceptr)(uintptr_t)beta;
    CUdeviceptr device_a = (CUdeviceptr)(uintptr_t)a;
    CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    CUdeviceptr device_y = (CUdeviceptr)(uintptr_t)y;
    double alpha_real = 0.0;
    double alpha_imag = 0.0;
    double beta_real = 0.0;
    double beta_imag = 0.0;
    int output_count;
    int inner_count;
    size_t x_bytes = 0;
    size_t a_bytes = 0;
    size_t grid_blocks;
    bool use_inputs;
    void *kernel_parameters[1];
    CUresult driver_result;

    if (uses_inputs_out)
        *uses_inputs_out = false;
    if (no_op_out)
        *no_op_out = false;
    if ((trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C) ||
        m < 0 || n < 0 || lda < (m > 1 ? m : 1) ||
        incx == 0 || incy == 0 || !alpha || !beta)
        return CUBLAS_STATUS_INVALID_VALUE;

    output_count = trans == CUBLAS_OP_N ? m : n;
    inner_count = trans == CUBLAS_OP_N ? n : m;
    if (output_count == 0) {
        if (no_op_out)
            *no_op_out = true;
        return CUBLAS_STATUS_SUCCESS;
    }

    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        if ((device_alpha & (scalar_alignment - 1u)) != 0 ||
            (device_beta & (scalar_alignment - 1u)) != 0 ||
            !device_range_contains(device_alpha, element_size) ||
            !device_range_contains(device_beta, element_size))
            return CUBLAS_STATUS_INVALID_VALUE;
    } else if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
        if (is_double) {
            cuDoubleComplex alpha_value;
            cuDoubleComplex beta_value;
            memcpy(&alpha_value, alpha, sizeof(alpha_value));
            memcpy(&beta_value, beta, sizeof(beta_value));
            alpha_real = alpha_value.x;
            alpha_imag = alpha_value.y;
            beta_real = beta_value.x;
            beta_imag = beta_value.y;
        } else {
            cuComplex alpha_value;
            cuComplex beta_value;
            memcpy(&alpha_value, alpha, sizeof(alpha_value));
            memcpy(&beta_value, beta, sizeof(beta_value));
            alpha_real = alpha_value.x;
            alpha_imag = alpha_value.y;
            beta_real = beta_value.x;
            beta_imag = beta_value.y;
        }
    } else {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    use_inputs = inner_count > 0 &&
        (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE ||
         alpha_real != 0.0 || alpha_imag != 0.0);
    if (uses_inputs_out)
        *uses_inputs_out = use_inputs;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST &&
        alpha_real == 0.0 && alpha_imag == 0.0 &&
        beta_real == 1.0 && beta_imag == 0.0) {
        if (no_op_out)
            *no_op_out = true;
        return CUBLAS_STATUS_SUCCESS;
    }

    status = validate_complex_vector(device_y, output_count, incy, element_size);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (use_inputs) {
        if (!complex_vector_span_bytes(inner_count, incx, element_size, &x_bytes) ||
            !matrix_span(m, n, lda, element_size, &a_bytes) ||
            (device_x & (element_size - 1u)) != 0 ||
            (device_a & (element_size - 1u)) != 0 ||
            !device_range_contains(device_x, x_bytes) ||
            !device_range_contains(device_a, a_bytes))
            return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (!submit)
        return CUBLAS_STATUS_SUCCESS;

    status = ensure_gemv_complex_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    if (is_double) {
        nvk_cublas_gemv_c64_params parameters;
        memset(&parameters, 0, sizeof(parameters));
        parameters.a = (uint64_t)device_a;
        parameters.x = (uint64_t)device_x;
        parameters.y = (uint64_t)device_y;
        parameters.alpha_pointer = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE
            ? (uint64_t)device_alpha : 0;
        parameters.beta_pointer = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE
            ? (uint64_t)device_beta : 0;
        parameters.m = (uint32_t)m;
        parameters.n = (uint32_t)n;
        parameters.lda = (uint32_t)lda;
        parameters.incx = incx;
        parameters.incy = incy;
        parameters.trans = (uint32_t)trans;
        parameters.pointer_mode = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE ? 1u : 0u;
        parameters.use_inputs = use_inputs ? 1u : 0u;
        parameters.alpha_real = alpha_real;
        parameters.alpha_imag = alpha_imag;
        parameters.beta_real = beta_real;
        parameters.beta_imag = beta_imag;
        kernel_parameters[0] = &parameters;
        grid_blocks = ((size_t)output_count + 127u) / 128u;
        driver_result = cuLaunchKernel(handle->gemv_c64,
                                       (unsigned int)grid_blocks, 1, 1,
                                       128, 1, 1, 0,
                                       (CUstream)handle->stream,
                                       kernel_parameters, NULL);
    } else {
        nvk_cublas_gemv_c32_params parameters;
        memset(&parameters, 0, sizeof(parameters));
        parameters.a = (uint64_t)device_a;
        parameters.x = (uint64_t)device_x;
        parameters.y = (uint64_t)device_y;
        parameters.alpha_pointer = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE
            ? (uint64_t)device_alpha : 0;
        parameters.beta_pointer = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE
            ? (uint64_t)device_beta : 0;
        parameters.m = (uint32_t)m;
        parameters.n = (uint32_t)n;
        parameters.lda = (uint32_t)lda;
        parameters.incx = incx;
        parameters.incy = incy;
        parameters.trans = (uint32_t)trans;
        parameters.pointer_mode = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE ? 1u : 0u;
        parameters.use_inputs = use_inputs ? 1u : 0u;
        parameters.alpha_real = (float)alpha_real;
        parameters.alpha_imag = (float)alpha_imag;
        parameters.beta_real = (float)beta_real;
        parameters.beta_imag = (float)beta_imag;
        kernel_parameters[0] = &parameters;
        grid_blocks = ((size_t)output_count + 127u) / 128u;
        driver_result = cuLaunchKernel(handle->gemv_c32,
                                       (unsigned int)grid_blocks, 1, 1,
                                       128, 1, 1, 0,
                                       (CUstream)handle->stream,
                                       kernel_parameters, NULL);
    }
    return map_driver_error(driver_result);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCgemv_v2(cublasHandle_t candidate,
               cublasOperation_t trans,
               int m,
               int n,
               const cuComplex *alpha,
               const cuComplex *a,
               int lda,
               const cuComplex *x,
               int incx,
               const cuComplex *beta,
               cuComplex *y,
               int incy)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    return complex_gemv_with_handle(handle, trans, m, n, alpha, a, lda, x, incx,
                                    beta, y, incy, false, true, NULL, NULL);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZgemv_v2(cublasHandle_t candidate,
               cublasOperation_t trans,
               int m,
               int n,
               const cuDoubleComplex *alpha,
               const cuDoubleComplex *a,
               int lda,
               const cuDoubleComplex *x,
               int incx,
               const cuDoubleComplex *beta,
               cuDoubleComplex *y,
               int incy)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    return complex_gemv_with_handle(handle, trans, m, n, alpha, a, lda, x, incx,
                                    beta, y, incy, true, true, NULL, NULL);
}



typedef cublasStatus_t (*gemv_batch_dispatch_fn)(
    cublasHandle_t handle, cublasOperation_t trans, int m, int n,
    const void *alpha, const void *a, int lda,
    const void *x, int incx, const void *beta, void *y, int incy,
    bool submit, bool *uses_inputs_out, bool *no_op_out);

static cublasStatus_t
gemv_f32_batch_dispatch(cublasHandle_t handle, cublasOperation_t trans,
                         int m, int n, const void *alpha, const void *a,
                         int lda, const void *x, int incx, const void *beta,
                         void *y, int incy, bool submit,
                         bool *uses_inputs_out, bool *no_op_out)
{
    return gemv_f32_with_handle(handle, trans, m, n, alpha, a, lda,
                                x, incx, beta, y, incy, submit,
                                uses_inputs_out, no_op_out);
}

static cublasStatus_t
gemv_f64_batch_dispatch(cublasHandle_t handle, cublasOperation_t trans,
                         int m, int n, const void *alpha, const void *a,
                         int lda, const void *x, int incx, const void *beta,
                         void *y, int incy, bool submit,
                         bool *uses_inputs_out, bool *no_op_out)
{
    return gemv_f64_with_handle(handle, trans, m, n, alpha, a, lda,
                                x, incx, beta, y, incy, submit,
                                uses_inputs_out, no_op_out);
}

static cublasStatus_t
complex_gemv_c32_batch_dispatch(cublasHandle_t handle,
                                cublasOperation_t trans, int m, int n,
                                const void *alpha, const void *a, int lda,
                                const void *x, int incx, const void *beta,
                                void *y, int incy, bool submit,
                                bool *uses_inputs_out, bool *no_op_out)
{
    return complex_gemv_with_handle(handle, trans, m, n, alpha, a, lda,
                                     x, incx, beta, y, incy, false, submit,
                                     uses_inputs_out, no_op_out);
}

static cublasStatus_t
complex_gemv_c64_batch_dispatch(cublasHandle_t handle,
                                cublasOperation_t trans, int m, int n,
                                const void *alpha, const void *a, int lda,
                                const void *x, int incx, const void *beta,
                                void *y, int incy, bool submit,
                                bool *uses_inputs_out, bool *no_op_out)
{
    return complex_gemv_with_handle(handle, trans, m, n, alpha, a, lda,
                                     x, incx, beta, y, incy, true, submit,
                                     uses_inputs_out, no_op_out);
}

static uint64_t
gemv_greatest_common_divisor(uint64_t left, uint64_t right)
{
    while (right != 0) {
        uint64_t remainder = left % right;
        left = right;
        right = remainder;
    }
    return left;
}

/* cuBLAS requires the output vectors in a batch to be independent. */
static bool
gemv_strided_outputs_overlap(int output_count, int increment,
                             long long int stride, int batch_count)
{
    uint64_t increment_magnitude;
    uint64_t stride_step;
    uint64_t divisor;
    uint64_t first_possible_batch_distance;
    uint64_t maximum_vector_offset;

    if (batch_count <= 1 || output_count <= 1)
        return false;
    increment_magnitude = increment < 0
        ? (uint64_t)(-(int64_t)increment)
        : (uint64_t)increment;
    stride_step = stride_magnitude(stride);
    divisor = gemv_greatest_common_divisor(increment_magnitude, stride_step);
    first_possible_batch_distance = increment_magnitude / divisor;
    if (first_possible_batch_distance > (uint64_t)(batch_count - 1))
        return false;
    maximum_vector_offset = (uint64_t)(output_count - 1) * increment_magnitude;
    return first_possible_batch_distance <= maximum_vector_offset / stride_step;
}

static cublasStatus_t
gemv_strided_batched_impl(cublasHandle_t candidate,
                           cublasOperation_t trans, int m, int n,
                           const void *alpha, const void *a, int lda,
                           long long int stride_a, const void *x, int incx,
                           long long int stride_x, const void *beta, void *y,
                           int incy, long long int stride_y, int batch_count,
                           size_t element_size,
                           gemv_batch_dispatch_fn dispatch)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    CUdeviceptr base_a = (CUdeviceptr)(uintptr_t)a;
    CUdeviceptr base_x = (CUdeviceptr)(uintptr_t)x;
    CUdeviceptr base_y = (CUdeviceptr)(uintptr_t)y;
    bool uses_inputs = false;
    int output_count;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (!dispatch || element_size == 0 ||
        (trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C) ||
        m < 0 || n < 0 || lda < (m > 1 ? m : 1) ||
        incx == 0 || incy == 0 || !alpha || !beta || batch_count < 0 ||
        stride_a == 0 || stride_x == 0 || stride_y == 0)
        return CUBLAS_STATUS_INVALID_VALUE;

    if (batch_count == 0)
        return CUBLAS_STATUS_SUCCESS;
    output_count = trans == CUBLAS_OP_N ? m : n;
    if (output_count == 0)
        return CUBLAS_STATUS_SUCCESS;
    if (gemv_strided_outputs_overlap(output_count, incy, stride_y,
                                     batch_count))
        return CUBLAS_STATUS_INVALID_VALUE;

    /* Validate every batch before queuing any GEMV kernels. */
    for (int index = 0; index < batch_count; ++index) {
        CUdeviceptr device_a = base_a;
        CUdeviceptr device_x = base_x;
        CUdeviceptr device_y = base_y;
        bool batch_uses_inputs = uses_inputs;
        bool no_op = false;

        if (index > 0) {
            if (!batch_device_pointer(base_y, stride_y, index, element_size,
                                      &device_y))
                return CUBLAS_STATUS_INVALID_VALUE;
            if (uses_inputs &&
                (!batch_device_pointer(base_a, stride_a, index, element_size,
                                       &device_a) ||
                 !batch_device_pointer(base_x, stride_x, index, element_size,
                                       &device_x)))
                return CUBLAS_STATUS_INVALID_VALUE;
        }
        status = dispatch(handle, trans, m, n, alpha,
                          (const void *)(uintptr_t)device_a, lda,
                          (const void *)(uintptr_t)device_x, incx, beta,
                          (void *)(uintptr_t)device_y, incy, false,
                          &batch_uses_inputs, &no_op);
        if (status != CUBLAS_STATUS_SUCCESS)
            return status;
        if (index == 0) {
            if (no_op)
                return CUBLAS_STATUS_SUCCESS;
            uses_inputs = batch_uses_inputs;
        }
    }

    for (int index = 0; index < batch_count; ++index) {
        CUdeviceptr device_a = base_a;
        CUdeviceptr device_x = base_x;
        CUdeviceptr device_y = base_y;

        if (index > 0) {
            if (!batch_device_pointer(base_y, stride_y, index, element_size,
                                      &device_y))
                return CUBLAS_STATUS_INVALID_VALUE;
            if (uses_inputs &&
                (!batch_device_pointer(base_a, stride_a, index, element_size,
                                       &device_a) ||
                 !batch_device_pointer(base_x, stride_x, index, element_size,
                                       &device_x)))
                return CUBLAS_STATUS_INVALID_VALUE;
        }
        status = dispatch(handle, trans, m, n, alpha,
                          (const void *)(uintptr_t)device_a, lda,
                          (const void *)(uintptr_t)device_x, incx, beta,
                          (void *)(uintptr_t)device_y, incy, true, NULL, NULL);
        if (status != CUBLAS_STATUS_SUCCESS)
            return status;
    }
    return CUBLAS_STATUS_SUCCESS;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgemvStridedBatched(cublasHandle_t handle, cublasOperation_t trans,
                          int m, int n, const float *alpha, const float *a,
                          int lda, long long int stride_a, const float *x,
                          int incx, long long int stride_x, const float *beta,
                          float *y, int incy, long long int stride_y,
                          int batch_count)
{
    return gemv_strided_batched_impl(handle, trans, m, n, alpha, a, lda,
                                     stride_a, x, incx, stride_x, beta, y,
                                     incy, stride_y, batch_count, sizeof(float),
                                     gemv_f32_batch_dispatch);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDgemvStridedBatched(cublasHandle_t handle, cublasOperation_t trans,
                          int m, int n, const double *alpha, const double *a,
                          int lda, long long int stride_a, const double *x,
                          int incx, long long int stride_x, const double *beta,
                          double *y, int incy, long long int stride_y,
                          int batch_count)
{
    return gemv_strided_batched_impl(handle, trans, m, n, alpha, a, lda,
                                     stride_a, x, incx, stride_x, beta, y,
                                     incy, stride_y, batch_count, sizeof(double),
                                     gemv_f64_batch_dispatch);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCgemvStridedBatched(cublasHandle_t handle, cublasOperation_t trans,
                          int m, int n, const cuComplex *alpha,
                          const cuComplex *a, int lda, long long int stride_a,
                          const cuComplex *x, int incx, long long int stride_x,
                          const cuComplex *beta, cuComplex *y, int incy,
                          long long int stride_y, int batch_count)
{
    return gemv_strided_batched_impl(handle, trans, m, n, alpha, a, lda,
                                     stride_a, x, incx, stride_x, beta, y,
                                     incy, stride_y, batch_count,
                                     sizeof(cuComplex),
                                     complex_gemv_c32_batch_dispatch);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZgemvStridedBatched(cublasHandle_t handle, cublasOperation_t trans,
                          int m, int n, const cuDoubleComplex *alpha,
                          const cuDoubleComplex *a, int lda,
                          long long int stride_a, const cuDoubleComplex *x,
                          int incx, long long int stride_x,
                          const cuDoubleComplex *beta, cuDoubleComplex *y,
                          int incy, long long int stride_y, int batch_count)
{
    return gemv_strided_batched_impl(handle, trans, m, n, alpha, a, lda,
                                     stride_a, x, incx, stride_x, beta, y,
                                     incy, stride_y, batch_count,
                                     sizeof(cuDoubleComplex),
                                     complex_gemv_c64_batch_dispatch);
}

static cublasStatus_t
cublas_reduce_f32(cublasHandle_t candidate,
                  int n,
                  const float *x,
                  int incx,
                  const float *y,
                  int incy,
                  float *result,
                  uint32_t mode)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    CUdeviceptr device_y = (CUdeviceptr)(uintptr_t)y;
    CUdeviceptr result_pointer = (CUdeviceptr)(uintptr_t)result;
    uint64_t partial_sums;
    uint64_t partial_scales;
    uint64_t partial_ssqs;
    uint64_t device_result;
    size_t partial_bytes;
    unsigned int partial_count;
    nvk_cublas_reduce_f32_partial_params partial_parameters;
    nvk_cublas_reduce_f32_final_params final_parameters;
    void *kernel_parameters[1];
    CUresult driver_result;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (n < 0 || incx == 0 ||
        (mode == NVK_CUBLAS_REDUCE_DOT && incy == 0) || !result)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) {
        if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
            *result = 0.0f;
            return CUBLAS_STATUS_SUCCESS;
        }
        if ((result_pointer & 3u) != 0 ||
            !device_range_contains(result_pointer, sizeof(float)))
            return CUBLAS_STATUS_INVALID_VALUE;
        return map_runtime_error(cudaMemsetAsync(result, 0, sizeof(float),
                                                  handle->stream));
    }

    status = validate_float_vector(device_x, n, incx);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (mode == NVK_CUBLAS_REDUCE_DOT) {
        status = validate_float_vector(device_y, n, incy);
        if (status != CUBLAS_STATUS_SUCCESS)
            return status;
    }
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE &&
        ((result_pointer & 3u) != 0 ||
         !device_range_contains(result_pointer, sizeof(float))))
        return CUBLAS_STATUS_INVALID_VALUE;

    status = ensure_reduction_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = ensure_reduction_scratch(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    partial_count = ((unsigned int)n + NVK_CUBLAS_REDUCE_BLOCK_SIZE - 1u) /
                    NVK_CUBLAS_REDUCE_BLOCK_SIZE;
    if (partial_count > NVK_CUBLAS_REDUCE_MAX_BLOCKS)
        partial_count = NVK_CUBLAS_REDUCE_MAX_BLOCKS;
    partial_bytes = (size_t)NVK_CUBLAS_REDUCE_MAX_BLOCKS * sizeof(float);
    partial_sums = (uint64_t)(uintptr_t)handle->reductions_scratch;
    partial_scales = partial_sums + partial_bytes;
    partial_ssqs = partial_scales + partial_bytes;
    device_result = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE
        ? (uint64_t)result_pointer
        : partial_ssqs + partial_bytes;

    memset(&partial_parameters, 0, sizeof(partial_parameters));
    partial_parameters.x = (uint64_t)device_x;
    partial_parameters.y = (uint64_t)device_y;
    partial_parameters.partial_sums = partial_sums;
    partial_parameters.partial_scales = partial_scales;
    partial_parameters.partial_ssqs = partial_ssqs;
    partial_parameters.n = (uint32_t)n;
    partial_parameters.incx = incx;
    partial_parameters.incy = mode == NVK_CUBLAS_REDUCE_DOT ? incy : 1;
    partial_parameters.mode = mode;
    kernel_parameters[0] = &partial_parameters;
    driver_result = cuLaunchKernel(handle->reduce_f32_partial,
                                   partial_count, 1, 1,
                                   NVK_CUBLAS_REDUCE_BLOCK_SIZE, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    handle->reductions_pending = true;

    memset(&final_parameters, 0, sizeof(final_parameters));
    final_parameters.partial_sums = partial_sums;
    final_parameters.partial_scales = partial_scales;
    final_parameters.partial_ssqs = partial_ssqs;
    final_parameters.result = device_result;
    final_parameters.partial_count = partial_count;
    final_parameters.mode = mode;
    kernel_parameters[0] = &final_parameters;
    driver_result = cuLaunchKernel(handle->reduce_f32_final,
                                   1, 1, 1,
                                   NVK_CUBLAS_REDUCE_BLOCK_SIZE, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);

    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
        driver_result = cuStreamSynchronize((CUstream)handle->stream);
        if (driver_result != CUDA_SUCCESS)
            return map_driver_error(driver_result);
        handle->reductions_pending = false;
        cudaError_t runtime_result = cudaMemcpy(result,
            (const void *)(uintptr_t)device_result, sizeof(float),
            cudaMemcpyDeviceToHost);
        if (runtime_result != cudaSuccess)
            return map_runtime_error(runtime_result);
    }
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
cublas_reduce_complex(cublasHandle_t candidate,
                      int n,
                      const void *x,
                      int incx,
                      const void *y,
                      int incy,
                      void *result,
                      bool is_double,
                      bool conjugate_x)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    const size_t element_size = is_double ? sizeof(cuDoubleComplex) : sizeof(cuComplex);
    const CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    const CUdeviceptr device_y = (CUdeviceptr)(uintptr_t)y;
    const CUdeviceptr result_pointer = (CUdeviceptr)(uintptr_t)result;
    uint64_t partial_real;
    uint64_t partial_imag;
    uint64_t device_result;
    size_t partial_bytes;
    unsigned int partial_count;
    nvk_cublas_reduce_complex_partial_params partial_parameters;
    nvk_cublas_reduce_complex_final_params final_parameters;
    void *kernel_parameters[1];
    CUresult driver_result;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (n < 0 || incx == 0 || incy == 0 || !result ||
        (handle->pointer_mode != CUBLAS_POINTER_MODE_HOST &&
         handle->pointer_mode != CUBLAS_POINTER_MODE_DEVICE))
        return CUBLAS_STATUS_INVALID_VALUE;

    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE &&
        ((result_pointer & (element_size - 1u)) != 0 ||
         !device_range_contains(result_pointer, element_size)))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST &&
        (result_pointer & (element_size - 1u)) != 0)
        return CUBLAS_STATUS_INVALID_VALUE;

    if (n == 0) {
        if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
            memset(result, 0, element_size);
            return CUBLAS_STATUS_SUCCESS;
        }
        cudaError_t runtime_result = cudaMemsetAsync(result, 0, element_size,
                                                      handle->stream);
        if (runtime_result == cudaSuccess) {
            if (is_double)
                handle->reductions_double_pending = true;
            else
                handle->reductions_pending = true;
        }
        return map_runtime_error(runtime_result);
    }

    status = validate_complex_vector(device_x, n, incx, element_size);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = validate_complex_vector(device_y, n, incy, element_size);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    status = ensure_reduction_complex_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = is_double ? ensure_reduction_double_scratch(handle)
                       : ensure_reduction_scratch(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    partial_count = ((uint32_t)n + NVK_CUBLAS_REDUCE_BLOCK_SIZE - 1u) /
                    NVK_CUBLAS_REDUCE_BLOCK_SIZE;
    if (partial_count > NVK_CUBLAS_REDUCE_MAX_BLOCKS)
        partial_count = NVK_CUBLAS_REDUCE_MAX_BLOCKS;
    partial_bytes = (size_t)NVK_CUBLAS_REDUCE_MAX_BLOCKS *
                    (is_double ? sizeof(double) : sizeof(float));
    if (is_double) {
        partial_real = (uint64_t)(uintptr_t)handle->reductions_double_scratch;
        partial_imag = partial_real + partial_bytes;
    } else {
        partial_real = (uint64_t)(uintptr_t)handle->reductions_scratch;
        partial_imag = partial_real + partial_bytes;
    }
    device_result = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE
        ? (uint64_t)result_pointer
        : partial_imag + partial_bytes;

    memset(&partial_parameters, 0, sizeof(partial_parameters));
    partial_parameters.x = (uint64_t)device_x;
    partial_parameters.y = (uint64_t)device_y;
    partial_parameters.partial_real = partial_real;
    partial_parameters.partial_imag = partial_imag;
    partial_parameters.n = (uint32_t)n;
    partial_parameters.incx = incx;
    partial_parameters.incy = incy;
    partial_parameters.conjugate_x = conjugate_x ? 1u : 0u;
    kernel_parameters[0] = &partial_parameters;

    CUfunction partial = is_double ? handle->reduce_c64_partial
                                   : handle->reduce_c32_partial;
    CUfunction final = is_double ? handle->reduce_c64_final
                                 : handle->reduce_c32_final;
    driver_result = cuLaunchKernel(partial, partial_count, 1, 1,
                                   NVK_CUBLAS_REDUCE_BLOCK_SIZE, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    if (is_double)
        handle->reductions_double_pending = true;
    else
        handle->reductions_pending = true;

    memset(&final_parameters, 0, sizeof(final_parameters));
    final_parameters.partial_real = partial_real;
    final_parameters.partial_imag = partial_imag;
    final_parameters.result = device_result;
    final_parameters.partial_count = partial_count;
    kernel_parameters[0] = &final_parameters;
    driver_result = cuLaunchKernel(final, 1, 1, 1,
                                   NVK_CUBLAS_REDUCE_BLOCK_SIZE, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);

    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
        driver_result = cuStreamSynchronize((CUstream)handle->stream);
        if (driver_result != CUDA_SUCCESS)
            return map_driver_error(driver_result);
        if (is_double)
            handle->reductions_double_pending = false;
        else
            handle->reductions_pending = false;
        cudaError_t runtime_result = cudaMemcpy(result,
            (const void *)(uintptr_t)device_result, element_size,
            cudaMemcpyDeviceToHost);
        if (runtime_result != cudaSuccess)
            return map_runtime_error(runtime_result);
    }
    return CUBLAS_STATUS_SUCCESS;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCdotu_v2(cublasHandle_t handle, int n,
               const cuComplex *x, int incx,
               const cuComplex *y, int incy, cuComplex *result)
{
    return cublas_reduce_complex(handle, n, x, incx, y, incy, result,
                                 false, false);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCdotc_v2(cublasHandle_t handle, int n,
               const cuComplex *x, int incx,
               const cuComplex *y, int incy, cuComplex *result)
{
    return cublas_reduce_complex(handle, n, x, incx, y, incy, result,
                                 false, true);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZdotu_v2(cublasHandle_t handle, int n,
               const cuDoubleComplex *x, int incx,
               const cuDoubleComplex *y, int incy,
               cuDoubleComplex *result)
{
    return cublas_reduce_complex(handle, n, x, incx, y, incy, result,
                                 true, false);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZdotc_v2(cublasHandle_t handle, int n,
               const cuDoubleComplex *x, int incx,
               const cuDoubleComplex *y, int incy,
               cuDoubleComplex *result)
{
    return cublas_reduce_complex(handle, n, x, incx, y, incy, result,
                                 true, true);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSdot_v2(cublasHandle_t handle, int n,
              const float *x, int incx,
              const float *y, int incy, float *result)
{
    return cublas_reduce_f32(handle, n, x, incx, y, incy, result,
                             NVK_CUBLAS_REDUCE_DOT);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSnrm2_v2(cublasHandle_t handle, int n,
               const float *x, int incx, float *result)
{
    return cublas_reduce_f32(handle, n, x, incx, NULL, 1, result,
                             NVK_CUBLAS_REDUCE_NRM2);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSasum_v2(cublasHandle_t handle, int n,
               const float *x, int incx, float *result)
{
    return cublas_reduce_f32(handle, n, x, incx, NULL, 1, result,
                             NVK_CUBLAS_REDUCE_ASUM);
}

static cublasStatus_t
cublas_reduce_f64(cublasHandle_t candidate,
                  int n,
                  const double *x,
                  int incx,
                  const double *y,
                  int incy,
                  double *result,
                  uint32_t mode)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    CUdeviceptr device_y = (CUdeviceptr)(uintptr_t)y;
    CUdeviceptr result_pointer = (CUdeviceptr)(uintptr_t)result;
    uint64_t partial_sums;
    uint64_t partial_scales;
    uint64_t partial_ssqs;
    uint64_t device_result;
    size_t partial_bytes;
    unsigned int partial_count;
    nvk_cublas_reduce_f64_partial_params partial_parameters;
    nvk_cublas_reduce_f64_final_params final_parameters;
    void *kernel_parameters[1];
    CUresult driver_result;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (n < 0 || incx == 0 ||
        (mode == NVK_CUBLAS_REDUCE_DOT && incy == 0) || !result)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) {
        if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
            *result = 0.0;
            return CUBLAS_STATUS_SUCCESS;
        }
        if ((result_pointer & 7u) != 0 ||
            !device_range_contains(result_pointer, sizeof(double)))
            return CUBLAS_STATUS_INVALID_VALUE;
        return map_runtime_error(cudaMemsetAsync(result, 0, sizeof(double),
                                                  handle->stream));
    }

    status = validate_double_vector(device_x, n, incx);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (mode == NVK_CUBLAS_REDUCE_DOT) {
        status = validate_double_vector(device_y, n, incy);
        if (status != CUBLAS_STATUS_SUCCESS)
            return status;
    }
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE &&
        ((result_pointer & 7u) != 0 ||
         !device_range_contains(result_pointer, sizeof(double))))
        return CUBLAS_STATUS_INVALID_VALUE;

    status = ensure_reduction_double_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = ensure_reduction_double_scratch(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    partial_count = ((unsigned int)n + NVK_CUBLAS_REDUCE_BLOCK_SIZE - 1u) /
                    NVK_CUBLAS_REDUCE_BLOCK_SIZE;
    if (partial_count > NVK_CUBLAS_REDUCE_MAX_BLOCKS)
        partial_count = NVK_CUBLAS_REDUCE_MAX_BLOCKS;
    partial_bytes = (size_t)NVK_CUBLAS_REDUCE_MAX_BLOCKS * sizeof(double);
    partial_sums = (uint64_t)(uintptr_t)handle->reductions_double_scratch;
    partial_scales = partial_sums + partial_bytes;
    partial_ssqs = partial_scales + partial_bytes;
    device_result = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE
        ? (uint64_t)result_pointer
        : partial_ssqs + partial_bytes;

    memset(&partial_parameters, 0, sizeof(partial_parameters));
    partial_parameters.x = (uint64_t)device_x;
    partial_parameters.y = (uint64_t)device_y;
    partial_parameters.partial_sums = partial_sums;
    partial_parameters.partial_scales = partial_scales;
    partial_parameters.partial_ssqs = partial_ssqs;
    partial_parameters.n = (uint32_t)n;
    partial_parameters.incx = incx;
    partial_parameters.incy = mode == NVK_CUBLAS_REDUCE_DOT ? incy : 1;
    partial_parameters.mode = mode;
    kernel_parameters[0] = &partial_parameters;
    driver_result = cuLaunchKernel(handle->reduce_f64_partial,
                                   partial_count, 1, 1,
                                   NVK_CUBLAS_REDUCE_BLOCK_SIZE, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    handle->reductions_double_pending = true;

    memset(&final_parameters, 0, sizeof(final_parameters));
    final_parameters.partial_sums = partial_sums;
    final_parameters.partial_scales = partial_scales;
    final_parameters.partial_ssqs = partial_ssqs;
    final_parameters.result = device_result;
    final_parameters.partial_count = partial_count;
    final_parameters.mode = mode;
    kernel_parameters[0] = &final_parameters;
    driver_result = cuLaunchKernel(handle->reduce_f64_final,
                                   1, 1, 1,
                                   NVK_CUBLAS_REDUCE_BLOCK_SIZE, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);

    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
        driver_result = cuStreamSynchronize((CUstream)handle->stream);
        if (driver_result != CUDA_SUCCESS)
            return map_driver_error(driver_result);
        handle->reductions_double_pending = false;
        cudaError_t runtime_result = cudaMemcpy(result,
            (const void *)(uintptr_t)device_result, sizeof(double),
            cudaMemcpyDeviceToHost);
        if (runtime_result != cudaSuccess)
            return map_runtime_error(runtime_result);
    }
    return CUBLAS_STATUS_SUCCESS;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDdot_v2(cublasHandle_t handle, int n,
              const double *x, int incx,
              const double *y, int incy, double *result)
{
    return cublas_reduce_f64(handle, n, x, incx, y, incy, result,
                             NVK_CUBLAS_REDUCE_DOT);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDotEx(cublasHandle_t handle, int n,
             const void *x, cudaDataType x_type, int incx,
             const void *y, cudaDataType y_type, int incy,
             void *result, cudaDataType result_type, cudaDataType execution_type)
{
    /* The typed entrypoint owns the call lease. If Destroy wins before it
     * validates the handle, the typed call safely returns NOT_INITIALIZED. */
    if (x_type == y_type && x_type == result_type && x_type == execution_type) {
        if (x_type == CUDA_R_32F)
            return cublasSdot_v2(handle, n, x, incx, y, incy, result);
        if (x_type == CUDA_R_64F)
            return cublasDdot_v2(handle, n, x, incx, y, incy, result);
    }

    cublasHandle_t live;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(handle, &live, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (!known_cuda_data_type(x_type) || !known_cuda_data_type(y_type) ||
        !known_cuda_data_type(result_type) || !known_cuda_data_type(execution_type))
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_NOT_SUPPORTED;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDnrm2_v2(cublasHandle_t handle, int n,
               const double *x, int incx, double *result)
{
    return cublas_reduce_f64(handle, n, x, incx, NULL, 1, result,
                             NVK_CUBLAS_REDUCE_NRM2);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDasum_v2(cublasHandle_t handle, int n,
               const double *x, int incx, double *result)
{
    return cublas_reduce_f64(handle, n, x, incx, NULL, 1, result,
                             NVK_CUBLAS_REDUCE_ASUM);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgemmBatched(cublasHandle_t handle,
                   cublasOperation_t transa,
                   cublasOperation_t transb,
                   int m,
                   int n,
                   int k,
                   const float *alpha,
                   const float *const a_array[],
                   int lda,
                   const float *const b_array[],
                   int ldb,
                   const float *beta,
                   float *const c_array[],
                   int ldc,
                   int batch_count)
{
    return cublasGemmBatchedEx(handle, transa, transb, m, n, k,
                               alpha,
                               (const void *const *)a_array,
                               CUDA_R_32F, lda,
                               (const void *const *)b_array,
                               CUDA_R_32F, ldb,
                               beta,
                               (void *const *)c_array,
                               CUDA_R_32F, ldc,
                               batch_count,
                               CUBLAS_COMPUTE_32F,
                               CUBLAS_GEMM_DEFAULT);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasGemmBatchedEx(cublasHandle_t candidate,
                    cublasOperation_t transa,
                    cublasOperation_t transb,
                    int m,
                    int n,
                    int k,
                    const void *alpha,
                    const void *const a_array[],
                    cudaDataType a_type,
                    int lda,
                    const void *const b_array[],
                    cudaDataType b_type,
                    int ldb,
                    const void *beta,
                    void *const c_array[],
                    cudaDataType c_type,
                    int ldc,
                    int batch_count,
                    cublasComputeType_t compute_type,
                    cublasGemmAlgo_t algorithm)
{
    struct gemm_plan plan;
    cublasHandle_t handle = NULL;
    cublasStatus_t status;
    size_t pointer_array_bytes;
    size_t output_elements;
    size_t grid_blocks;
    int max_grid_x = 0;
    CUdevice device = 0;
    CUresult driver_result;
    CUdeviceptr a_array_address = (CUdeviceptr)(uintptr_t)a_array;
    CUdeviceptr b_array_address = (CUdeviceptr)(uintptr_t)b_array;
    CUdeviceptr c_array_address = (CUdeviceptr)(uintptr_t)c_array;
    nvk_cublas_gemm_batched_ptrarray_params parameters;
    void *kernel_parameters[1];
    cublas_handle_scope scope __attribute__((cleanup(release_handle_scope))) = {0};

    status = prepare_gemm(candidate, transa, transb, m, n, k,
                          alpha, a_type, lda, b_type, ldb,
                          beta, c_type, ldc, compute_type, algorithm, &plan,
                          &scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (batch_count < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (batch_count == 0 || plan.no_op)
        return CUBLAS_STATUS_SUCCESS;
    handle = plan.handle;

    /* The pointer arrays are device-resident per the cuBLAS contract. Check
     * their backing ranges, but never copy their contents to the host: the
     * kernel consumes them after the selected stream's dependencies. Callers
     * must provide valid member pointers, and C matrices must not overlap. */
    if (!c_array || ((uintptr_t)c_array & (uintptr_t)7) != 0 ||
        !size_multiply((size_t)batch_count, sizeof(CUdeviceptr),
                       &pointer_array_bytes) ||
        !device_range_contains(c_array_address, pointer_array_bytes))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (plan.use_inputs &&
        (!a_array || !b_array ||
         ((uintptr_t)a_array & (uintptr_t)7) != 0 ||
         ((uintptr_t)b_array & (uintptr_t)7) != 0 ||
         !device_range_contains(a_array_address, pointer_array_bytes) ||
         !device_range_contains(b_array_address, pointer_array_bytes)))
        return CUBLAS_STATUS_INVALID_VALUE;

    if (!size_multiply((size_t)m, (size_t)n, &output_elements) ||
        !size_multiply(output_elements, (size_t)batch_count, &output_elements))
        return CUBLAS_STATUS_INVALID_VALUE;
    grid_blocks = output_elements / 128 + (output_elements % 128 != 0);
    if (grid_blocks == 0 || grid_blocks > UINT_MAX)
        return CUBLAS_STATUS_INVALID_VALUE;

    driver_result = cuCtxGetDevice(&device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    driver_result = cuDeviceGetAttribute(&max_grid_x,
                                         CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                         device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    if (max_grid_x <= 0 || grid_blocks > (size_t)max_grid_x)
        return CUBLAS_STATUS_INVALID_VALUE;

    status = ensure_batched_gemm_kernel(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    memset(&parameters, 0, sizeof(parameters));
    parameters.a_array = (uint64_t)a_array_address;
    parameters.b_array = (uint64_t)b_array_address;
    parameters.c_array = (uint64_t)c_array_address;
    parameters.m = (uint32_t)m;
    parameters.n = (uint32_t)n;
    parameters.k = (uint32_t)k;
    parameters.batch_count = (uint32_t)batch_count;
    parameters.lda = (uint32_t)lda;
    parameters.ldb = (uint32_t)ldb;
    parameters.ldc = (uint32_t)ldc;
    parameters.op_a = (uint32_t)plan.op_a;
    parameters.op_b = (uint32_t)plan.op_b;
    parameters.input_type = (uint32_t)plan.input_dtype;
    parameters.output_type = (uint32_t)plan.output_dtype;
    parameters.alpha = plan.alpha;
    parameters.beta = plan.beta;
    kernel_parameters[0] = &parameters;

    driver_result = cuLaunchKernel(handle->batched_gemm,
                                   (unsigned int)grid_blocks, 1, 1,
                                   128, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasStrsmBatched(cublasHandle_t candidate,
                   cublasSideMode_t side,
                   cublasFillMode_t uplo,
                   cublasOperation_t trans,
                   cublasDiagType_t diag,
                   int m,
                   int n,
                   const float *alpha,
                   const float *const a_array[],
                   int lda,
                   float *const b_array[],
                   int ldb,
                   int batch_count)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    size_t pointer_array_bytes;
    size_t vector_count;
    size_t grid_blocks;
    size_t a_matrix_bytes;
    size_t b_matrix_bytes;
    uint32_t order;
    uint32_t rhs_count;
    int max_grid_x = 0;
    CUdevice device = 0;
    CUresult driver_result;
    CUdeviceptr a_array_address = (CUdeviceptr)(uintptr_t)a_array;
    CUdeviceptr b_array_address = (CUdeviceptr)(uintptr_t)b_array;
    nvk_cublas_strsm_batched_params parameters;
    void *kernel_parameters[1];

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (handle->pointer_mode != CUBLAS_POINTER_MODE_HOST)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if ((side != CUBLAS_SIDE_LEFT && side != CUBLAS_SIDE_RIGHT) ||
        (uplo != CUBLAS_FILL_MODE_LOWER && uplo != CUBLAS_FILL_MODE_UPPER) ||
        (trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C) ||
        (diag != CUBLAS_DIAG_NON_UNIT && diag != CUBLAS_DIAG_UNIT) ||
        m < 0 || n < 0 || batch_count < 0 || !alpha)
        return CUBLAS_STATUS_INVALID_VALUE;

    order = (uint32_t)(side == CUBLAS_SIDE_LEFT ? m : n);
    rhs_count = (uint32_t)(side == CUBLAS_SIDE_LEFT ? n : m);
    if (lda < (order ? (int)order : 1) || ldb < (m ? m : 1))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (batch_count == 0 || m == 0 || n == 0)
        return CUBLAS_STATUS_SUCCESS;

    if (!matrix_span((int)order, (int)order, lda, sizeof(float),
                     &a_matrix_bytes) ||
        !matrix_span(m, n, ldb, sizeof(float), &b_matrix_bytes) ||
        a_matrix_bytes == 0 || b_matrix_bytes == 0)
        return CUBLAS_STATUS_INVALID_VALUE;

    if (!a_array || !b_array ||
        ((uintptr_t)a_array & (uintptr_t)7) != 0 ||
        ((uintptr_t)b_array & (uintptr_t)7) != 0 ||
        !size_multiply((size_t)batch_count, sizeof(CUdeviceptr),
                       &pointer_array_bytes) ||
        !device_range_contains(a_array_address, pointer_array_bytes) ||
        !device_range_contains(b_array_address, pointer_array_bytes))
        return CUBLAS_STATUS_INVALID_VALUE;

    if (!size_multiply((size_t)batch_count, (size_t)rhs_count, &vector_count) ||
        vector_count == 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    grid_blocks = vector_count / 128 + (vector_count % 128 != 0);
    if (grid_blocks == 0 || grid_blocks > UINT_MAX)
        return CUBLAS_STATUS_INVALID_VALUE;

    driver_result = cuCtxGetDevice(&device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    driver_result = cuDeviceGetAttribute(&max_grid_x,
                                         CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                         device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    if (max_grid_x <= 0 || grid_blocks > (size_t)max_grid_x)
        return CUBLAS_STATUS_INVALID_VALUE;

    status = ensure_strsm_batched_kernel(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    memset(&parameters, 0, sizeof(parameters));
    parameters.a_array = (uint64_t)a_array_address;
    parameters.b_array = (uint64_t)b_array_address;
    parameters.m = (uint32_t)m;
    parameters.n = (uint32_t)n;
    parameters.batch_count = (uint32_t)batch_count;
    parameters.lda = (uint32_t)lda;
    parameters.ldb = (uint32_t)ldb;
    parameters.side = (uint32_t)side;
    parameters.uplo = (uint32_t)uplo;
    parameters.trans = (uint32_t)trans;
    parameters.diag = (uint32_t)diag;
    parameters.alpha = *alpha;
    kernel_parameters[0] = &parameters;

    driver_result = cuLaunchKernel(handle->strsm_batched,
                                   (unsigned int)grid_blocks, 1, 1,
                                   128, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

static cublasStatus_t
cublas_geqrf_batched_impl(cublasHandle_t candidate,
                          int m,
                          int n,
                          const void *a_array,
                          int lda,
                          const void *tau_array,
                          int *info,
                          int batch_size,
                          unsigned int type)
{
    cublasHandle_t handle = NULL;
    cublasStatus_t status;
    CUdeviceptr a_array_address = (CUdeviceptr)(uintptr_t)a_array;
    CUdeviceptr tau_array_address = (CUdeviceptr)(uintptr_t)tau_array;
    size_t pointer_array_bytes;
    int max_grid_x = 0;
    CUdevice device = 0;
    nvk_cublas_geqrf_batched_params parameters;
    void *kernel_parameters[1];
    CUresult driver_result;

    if (!info)
        return CUBLAS_STATUS_INVALID_VALUE;
    *info = 0;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    if (m < 0) {
        *info = -2;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (n < 0) {
        *info = -3;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (lda < (m > 0 ? m : 1)) {
        *info = -5;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (batch_size < 0) {
        *info = -8;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (batch_size == 0 || m == 0 || n == 0)
        return CUBLAS_STATUS_SUCCESS;
    if (!a_array) {
        *info = -4;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (!tau_array) {
        *info = -6;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (type >= 4 || a_array_address % sizeof(CUdeviceptr) != 0 ||
        !size_multiply((size_t)batch_size, sizeof(CUdeviceptr),
                       &pointer_array_bytes) ||
        !device_range_contains(a_array_address, pointer_array_bytes)) {
        *info = -4;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (tau_array_address % sizeof(CUdeviceptr) != 0 ||
        !device_range_contains(tau_array_address, pointer_array_bytes)) {
        *info = -6;
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    driver_result = cuCtxGetDevice(&device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    driver_result = cuDeviceGetAttribute(&max_grid_x,
                                         CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                         device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    if (max_grid_x <= 0 || batch_size > max_grid_x) {
        *info = -8;
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    status = ensure_geqrf_batched_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    memset(&parameters, 0, sizeof(parameters));
    parameters.a_array = (uint64_t)a_array_address;
    parameters.tau_array = (uint64_t)tau_array_address;
    parameters.m = (uint32_t)m;
    parameters.n = (uint32_t)n;
    parameters.lda = (uint32_t)lda;
    parameters.batch_size = (uint32_t)batch_size;
    kernel_parameters[0] = &parameters;

    driver_result = cuLaunchKernel(handle->geqrf_batched[type],
                                   (unsigned int)batch_size, 1, 1,
                                   NVK_CUBLAS_GEQRF_BATCHED_THREADS, 1, 1,
                                   0, (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgeqrfBatched(cublasHandle_t handle,
                    int m,
                    int n,
                    float *const a_array[],
                    int lda,
                    float *const tau_array[],
                    int *info,
                    int batch_size)
{
    return cublas_geqrf_batched_impl(handle, m, n, a_array, lda, tau_array,
                                     info, batch_size, 0);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDgeqrfBatched(cublasHandle_t handle,
                    int m,
                    int n,
                    double *const a_array[],
                    int lda,
                    double *const tau_array[],
                    int *info,
                    int batch_size)
{
    return cublas_geqrf_batched_impl(handle, m, n, a_array, lda, tau_array,
                                     info, batch_size, 1);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCgeqrfBatched(cublasHandle_t handle,
                    int m,
                    int n,
                    cuComplex *const a_array[],
                    int lda,
                    cuComplex *const tau_array[],
                    int *info,
                    int batch_size)
{
    return cublas_geqrf_batched_impl(handle, m, n, a_array, lda, tau_array,
                                     info, batch_size, 2);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZgeqrfBatched(cublasHandle_t handle,
                    int m,
                    int n,
                    cuDoubleComplex *const a_array[],
                    int lda,
                    cuDoubleComplex *const tau_array[],
                    int *info,
                    int batch_size)
{
    return cublas_geqrf_batched_impl(handle, m, n, a_array, lda, tau_array,
                                     info, batch_size, 3);
}

static cublasStatus_t
cublas_gels_batched_impl(cublasHandle_t candidate,
                         cublasOperation_t trans,
                         int m,
                         int n,
                         int nrhs,
                         const void *a_array,
                         int lda,
                         const void *c_array,
                         int ldc,
                         int *info,
                         int *dev_info_array,
                         int batch_size,
                         unsigned int type)
{
    cublasHandle_t handle = NULL;
    cublasStatus_t status;
    const size_t element_size = (type == 1 || type == 3 ? sizeof(double) :
                                 sizeof(float)) *
                                (type >= 2 ? 2u : 1u);
    const CUdeviceptr a_array_address = (CUdeviceptr)(uintptr_t)a_array;
    const CUdeviceptr c_array_address = (CUdeviceptr)(uintptr_t)c_array;
    const CUdeviceptr dev_info_address =
        (CUdeviceptr)(uintptr_t)dev_info_array;
    size_t pointer_array_bytes = 0;
    size_t a_matrix_bytes = 0;
    size_t c_matrix_bytes = 0;
    size_t dev_info_bytes = 0;
    int max_grid_x = 0;
    CUdevice device = 0;
    nvk_cublas_gels_batched_params parameters;
    void *kernel_parameters[1];
    CUresult driver_result;

    if (!info)
        return CUBLAS_STATUS_INVALID_VALUE;
    *info = 0;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    if (trans != CUBLAS_OP_N)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (m < 0) {
        *info = -3;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (n < 0) {
        *info = -4;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (nrhs < 0) {
        *info = -5;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (lda < (m > 0 ? m : 1)) {
        *info = -7;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (ldc < (m > 0 ? m : 1)) {
        *info = -9;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (batch_size < 0) {
        *info = -12;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (m < n)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (type >= 4) {
        *info = -1;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (batch_size == 0)
        return CUBLAS_STATUS_SUCCESS;
    if (n == 0 && !dev_info_array)
        return CUBLAS_STATUS_SUCCESS;

    if (n > 0) {
        if (!a_array || ((uintptr_t)a_array & (uintptr_t)7) != 0 ||
            !size_multiply((size_t)batch_size, sizeof(CUdeviceptr),
                           &pointer_array_bytes) ||
            !device_range_contains(a_array_address, pointer_array_bytes)) {
            *info = -6;
            return CUBLAS_STATUS_INVALID_VALUE;
        }
        if (!matrix_span(m, n, lda, element_size, &a_matrix_bytes) ||
            a_matrix_bytes == 0) {
            *info = -7;
            return CUBLAS_STATUS_INVALID_VALUE;
        }
        if (nrhs > 0) {
            if (!c_array || ((uintptr_t)c_array & (uintptr_t)7) != 0 ||
                !device_range_contains(c_array_address, pointer_array_bytes)) {
                *info = -8;
                return CUBLAS_STATUS_INVALID_VALUE;
            }
            if (!matrix_span(m, nrhs, ldc, element_size, &c_matrix_bytes) ||
                c_matrix_bytes == 0) {
                *info = -9;
                return CUBLAS_STATUS_INVALID_VALUE;
            }
        }
    }
    if (dev_info_array &&
        (((uintptr_t)dev_info_array & (uintptr_t)3) != 0 ||
         !size_multiply((size_t)batch_size, sizeof(int), &dev_info_bytes) ||
         !device_range_contains(dev_info_address, dev_info_bytes))) {
        *info = -11;
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    driver_result = cuCtxGetDevice(&device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    driver_result = cuDeviceGetAttribute(&max_grid_x,
                                         CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                         device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    if (max_grid_x <= 0 || batch_size > max_grid_x) {
        *info = -12;
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    status = ensure_gels_batched_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    memset(&parameters, 0, sizeof(parameters));
    parameters.a_array = (uint64_t)a_array_address;
    parameters.c_array = (uint64_t)c_array_address;
    parameters.dev_info_array = (uint64_t)dev_info_address;
    parameters.m = (uint32_t)m;
    parameters.n = (uint32_t)n;
    parameters.nrhs = (uint32_t)nrhs;
    parameters.lda = (uint32_t)lda;
    parameters.ldc = (uint32_t)ldc;
    parameters.batch_size = (uint32_t)batch_size;
    kernel_parameters[0] = &parameters;

    driver_result = cuLaunchKernel(handle->gels_batched[type],
                                   (unsigned int)batch_size, 1, 1,
                                   NVK_CUBLAS_GELS_BATCHED_THREADS, 1, 1,
                                   0, (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgelsBatched(cublasHandle_t handle, cublasOperation_t trans,
                   int m, int n, int nrhs, float *const a_array[],
                   int lda, float *const c_array[], int ldc, int *info,
                   int *dev_info_array, int batch_size)
{
    return cublas_gels_batched_impl(handle, trans, m, n, nrhs, a_array,
                                    lda, c_array, ldc, info, dev_info_array,
                                    batch_size, 0);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDgelsBatched(cublasHandle_t handle, cublasOperation_t trans,
                   int m, int n, int nrhs, double *const a_array[],
                   int lda, double *const c_array[], int ldc, int *info,
                   int *dev_info_array, int batch_size)
{
    return cublas_gels_batched_impl(handle, trans, m, n, nrhs, a_array,
                                    lda, c_array, ldc, info, dev_info_array,
                                    batch_size, 1);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCgelsBatched(cublasHandle_t handle, cublasOperation_t trans,
                   int m, int n, int nrhs,
                   cuComplex *const a_array[], int lda,
                   cuComplex *const c_array[], int ldc, int *info,
                   int *dev_info_array, int batch_size)
{
    return cublas_gels_batched_impl(handle, trans, m, n, nrhs, a_array,
                                    lda, c_array, ldc, info, dev_info_array,
                                    batch_size, 2);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZgelsBatched(cublasHandle_t handle, cublasOperation_t trans,
                   int m, int n, int nrhs,
                   cuDoubleComplex *const a_array[], int lda,
                   cuDoubleComplex *const c_array[], int ldc, int *info,
                   int *dev_info_array, int batch_size)
{
    return cublas_gels_batched_impl(handle, trans, m, n, nrhs, a_array,
                                    lda, c_array, ldc, info, dev_info_array,
                                    batch_size, 3);
}

static cublasStatus_t
cublas_trsm_typed_impl(cublasHandle_t candidate,
                       cublasSideMode_t side,
                       cublasFillMode_t uplo,
                       cublasOperation_t trans,
                       cublasDiagType_t diag,
                       int m,
                       int n,
                       const void *alpha,
                       const void *a_source,
                       int lda,
                       const void *b_source,
                       int ldb,
                       int batch_count,
                       bool is_batched,
                       bool is_double,
                       bool is_complex)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    const size_t element_size = (is_double ? sizeof(double) : sizeof(float)) *
                                (is_complex ? 2u : 1u);
    const CUdeviceptr alpha_address = (CUdeviceptr)(uintptr_t)alpha;
    const CUdeviceptr a_address = (CUdeviceptr)(uintptr_t)a_source;
    const CUdeviceptr b_address = (CUdeviceptr)(uintptr_t)b_source;
    double alpha_real = 0.0;
    double alpha_imag = 0.0;
    size_t pointer_array_bytes = 0;
    size_t a_matrix_bytes = 0;
    size_t b_matrix_bytes = 0;
    size_t vector_count;
    size_t grid_blocks;
    uint32_t order;
    uint32_t rhs_count;
    int max_grid_x = 0;
    CUdevice device = 0;
    CUfunction function;
    nvk_cublas_trsm_params parameters;
    void *kernel_parameters[1];
    CUresult driver_result;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if ((side != CUBLAS_SIDE_LEFT && side != CUBLAS_SIDE_RIGHT) ||
        (uplo != CUBLAS_FILL_MODE_LOWER && uplo != CUBLAS_FILL_MODE_UPPER) ||
        (trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C) ||
        (diag != CUBLAS_DIAG_NON_UNIT && diag != CUBLAS_DIAG_UNIT) ||
        m < 0 || n < 0 || (is_batched && batch_count < 0) || !alpha)
        return CUBLAS_STATUS_INVALID_VALUE;

    if (!is_batched)
        batch_count = 1;
    order = (uint32_t)(side == CUBLAS_SIDE_LEFT ? m : n);
    rhs_count = (uint32_t)(side == CUBLAS_SIDE_LEFT ? n : m);
    if (lda < (order ? (int)order : 1) || ldb < (m ? m : 1))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (is_batched && batch_count == 0)
        return CUBLAS_STATUS_SUCCESS;
    if (m == 0 || n == 0)
        return CUBLAS_STATUS_SUCCESS;

    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        if ((alpha_address & (element_size - 1u)) != 0 ||
            !device_range_contains(alpha_address, element_size))
            return CUBLAS_STATUS_INVALID_VALUE;
    } else if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
        if (is_complex && is_double) {
            cuDoubleComplex value;
            memcpy(&value, alpha, sizeof(value));
            alpha_real = value.x;
            alpha_imag = value.y;
        } else if (is_complex) {
            cuComplex value;
            memcpy(&value, alpha, sizeof(value));
            alpha_real = value.x;
            alpha_imag = value.y;
        } else if (is_double) {
            double value;
            memcpy(&value, alpha, sizeof(value));
            alpha_real = value;
        } else {
            float value;
            memcpy(&value, alpha, sizeof(value));
            alpha_real = value;
        }
    } else {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    const bool use_a = order != 0 &&
        (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE ||
         alpha_real != 0.0 || alpha_imag != 0.0);
    if (!matrix_span(m, n, ldb, element_size, &b_matrix_bytes) ||
        b_matrix_bytes == 0)
        return CUBLAS_STATUS_INVALID_VALUE;

    if (is_batched) {
        if (!b_source || (b_address & 7u) != 0 ||
            !size_multiply((size_t)batch_count, sizeof(CUdeviceptr),
                           &pointer_array_bytes) ||
            !device_range_contains(b_address, pointer_array_bytes))
            return CUBLAS_STATUS_INVALID_VALUE;
        if (use_a && (!a_source || (a_address & 7u) != 0 ||
                      !matrix_span((int)order, (int)order, lda, element_size,
                                   &a_matrix_bytes) ||
                      !device_range_contains(a_address, pointer_array_bytes)))
            return CUBLAS_STATUS_INVALID_VALUE;
    } else {
        if ((b_address & (element_size - 1u)) != 0 ||
            !device_range_contains(b_address, b_matrix_bytes))
            return CUBLAS_STATUS_INVALID_VALUE;
        if (use_a && ((a_address & (element_size - 1u)) != 0 ||
                      !matrix_span((int)order, (int)order, lda, element_size,
                                   &a_matrix_bytes) ||
                      !device_range_contains(a_address, a_matrix_bytes)))
            return CUBLAS_STATUS_INVALID_VALUE;
    }

    if (!size_multiply((size_t)batch_count, (size_t)rhs_count, &vector_count) ||
        vector_count == 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    grid_blocks = vector_count / 128u + (vector_count % 128u != 0);
    if (grid_blocks == 0 || grid_blocks > UINT_MAX)
        return CUBLAS_STATUS_INVALID_VALUE;

    driver_result = cuCtxGetDevice(&device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    driver_result = cuDeviceGetAttribute(&max_grid_x,
                                         CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                         device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    if (max_grid_x <= 0 || grid_blocks > (size_t)max_grid_x)
        return CUBLAS_STATUS_INVALID_VALUE;

    status = ensure_trsm_typed_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    memset(&parameters, 0, sizeof(parameters));
    parameters.a_source = (uint64_t)a_address;
    parameters.b_source = (uint64_t)b_address;
    parameters.alpha_pointer = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE
        ? (uint64_t)alpha_address : 0;
    parameters.m = (uint32_t)m;
    parameters.n = (uint32_t)n;
    parameters.lda = (uint32_t)lda;
    parameters.ldb = (uint32_t)ldb;
    parameters.batch_count = (uint32_t)batch_count;
    parameters.side = (uint32_t)side;
    parameters.uplo = (uint32_t)uplo;
    parameters.trans = (uint32_t)trans;
    parameters.diag = (uint32_t)diag;
    parameters.is_batched = is_batched ? 1u : 0u;
    parameters.pointer_mode = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE ? 1u : 0u;
    parameters.use_a = use_a ? 1u : 0u;
    parameters.alpha_real = alpha_real;
    parameters.alpha_imag = alpha_imag;
    kernel_parameters[0] = &parameters;

    if (is_double)
        function = is_complex ? handle->trsm_z64 : handle->trsm_d64;
    else
        function = is_complex ? handle->trsm_c32 : handle->trsm_s32;
    driver_result = cuLaunchKernel(function,
                                   (unsigned int)grid_blocks, 1, 1,
                                   128, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

#define NVK_CUBLAS_DEFINE_TRSM_DIRECT(NAME, TYPE, DOUBLE_FLAG, COMPLEX_FLAG) \
CUBLASAPI cublasStatus_t CUBLASWINAPI \
NAME(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, \
     cublasOperation_t trans, cublasDiagType_t diag, int m, int n, \
     const TYPE *alpha, const TYPE *a, int lda, TYPE *b, int ldb) \
{ \
    return cublas_trsm_typed_impl(handle, side, uplo, trans, diag, m, n, \
                                  alpha, a, lda, b, ldb, 1, false, \
                                  DOUBLE_FLAG, COMPLEX_FLAG); \
}

NVK_CUBLAS_DEFINE_TRSM_DIRECT(cublasStrsm_v2, float, false, false)
NVK_CUBLAS_DEFINE_TRSM_DIRECT(cublasDtrsm_v2, double, true, false)
NVK_CUBLAS_DEFINE_TRSM_DIRECT(cublasCtrsm_v2, cuComplex, false, true)
NVK_CUBLAS_DEFINE_TRSM_DIRECT(cublasZtrsm_v2, cuDoubleComplex, true, true)

#undef NVK_CUBLAS_DEFINE_TRSM_DIRECT

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDtrsmBatched(cublasHandle_t handle,
                   cublasSideMode_t side, cublasFillMode_t uplo,
                   cublasOperation_t trans, cublasDiagType_t diag,
                   int m, int n, const double *alpha,
                   const double *const a_array[], int lda,
                   double *const b_array[], int ldb, int batch_count)
{
    return cublas_trsm_typed_impl(handle, side, uplo, trans, diag, m, n,
                                  alpha, a_array, lda, b_array, ldb,
                                  batch_count, true, true, false);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCtrsmBatched(cublasHandle_t handle,
                   cublasSideMode_t side, cublasFillMode_t uplo,
                   cublasOperation_t trans, cublasDiagType_t diag,
                   int m, int n, const cuComplex *alpha,
                   const cuComplex *const a_array[], int lda,
                   cuComplex *const b_array[], int ldb, int batch_count)
{
    return cublas_trsm_typed_impl(handle, side, uplo, trans, diag, m, n,
                                  alpha, a_array, lda, b_array, ldb,
                                  batch_count, true, false, true);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZtrsmBatched(cublasHandle_t handle,
                   cublasSideMode_t side, cublasFillMode_t uplo,
                   cublasOperation_t trans, cublasDiagType_t diag,
                   int m, int n, const cuDoubleComplex *alpha,
                   const cuDoubleComplex *const a_array[], int lda,
                   cuDoubleComplex *const b_array[], int ldb, int batch_count)
{
    return cublas_trsm_typed_impl(handle, side, uplo, trans, diag, m, n,
                                  alpha, a_array, lda, b_array, ldb,
                                  batch_count, true, true, true);
}

static cublasStatus_t
cublas_getrf_batched_common(cublasHandle_t candidate, int n, const void *a_array,
                            int lda, int *pivot_array, int *info_array,
                            int batch_size, bool double_precision,
                            bool complex_data)
{
    cublasHandle_t handle;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    const size_t element_size = complex_data
        ? (double_precision ? sizeof(cuDoubleComplex) : sizeof(cuComplex))
        : (double_precision ? sizeof(double) : sizeof(float));
    const CUdeviceptr a_address = (CUdeviceptr)(uintptr_t)a_array;
    const CUdeviceptr pivot_address = (CUdeviceptr)(uintptr_t)pivot_array;
    const CUdeviceptr info_address = (CUdeviceptr)(uintptr_t)info_array;
    size_t pointer_bytes, pivot_bytes, info_bytes, matrix_bytes;
    size_t grid_blocks;
    int max_grid_x = 0;
    CUdevice device = 0;
    CUfunction function;
    CUresult driver_result;
    nvk_cublas_lu_batched_params parameters;
    void *kernel_parameters[1];

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (n < 0 || batch_size < 0 || lda < (n > 0 ? n : 1))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (batch_size == 0)
        return CUBLAS_STATUS_SUCCESS;
    if (!info_array || ((uintptr_t)info_array & 3u) != 0 ||
        !size_multiply((size_t)batch_size, sizeof(int32_t), &info_bytes) ||
        !device_range_contains(info_address, info_bytes))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n > 0) {
        if (!a_array || ((uintptr_t)a_array & 7u) != 0 ||
            !size_multiply((size_t)batch_size, sizeof(CUdeviceptr), &pointer_bytes) ||
            !device_range_contains(a_address, pointer_bytes) ||
            !matrix_span(n, n, lda, element_size, &matrix_bytes))
            return CUBLAS_STATUS_INVALID_VALUE;
        if (pivot_array &&
            (!size_multiply((size_t)n, (size_t)batch_size, &pivot_bytes) ||
             !size_multiply(pivot_bytes, sizeof(int32_t), &pivot_bytes) ||
             ((uintptr_t)pivot_array & 3u) != 0 ||
             !device_range_contains(pivot_address, pivot_bytes)))
            return CUBLAS_STATUS_INVALID_VALUE;
    }
    grid_blocks = (size_t)batch_size;
    driver_result = cuCtxGetDevice(&device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    driver_result = cuDeviceGetAttribute(&max_grid_x,
                                         CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    if (max_grid_x <= 0 || grid_blocks > (size_t)max_grid_x)
        return CUBLAS_STATUS_INVALID_VALUE;
    status = ensure_lu_batched_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    function = complex_data
        ? (double_precision ? handle->zgetrf_batched : handle->cgetrf_batched)
        : (double_precision ? handle->dgetrf_batched : handle->sgetrf_batched);
    memset(&parameters, 0, sizeof(parameters));
    parameters.a_array = (uint64_t)a_address;
    parameters.pivots = (uint64_t)pivot_address;
    parameters.info_array = (uint64_t)info_address;
    parameters.n = (uint32_t)n;
    parameters.batch_size = (uint32_t)batch_size;
    parameters.lda = (uint32_t)lda;
    kernel_parameters[0] = &parameters;
    driver_result = cuLaunchKernel(function, (unsigned int)grid_blocks, 1, 1,
                                   NVK_CUBLAS_LU_THREADS, 1, 1, 0,
                                   (CUstream)handle->stream, kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

static cublasStatus_t
cublas_getrs_batched_common(cublasHandle_t candidate, cublasOperation_t trans,
                            int n, int nrhs, const void *a_array, int lda,
                            const int *pivot_array, const void *b_array, int ldb,
                            int *info, int batch_size, bool double_precision,
                            bool complex_data)
{
    cublasHandle_t handle;
    cublasStatus_t status;
    const size_t element_size = complex_data
        ? (double_precision ? sizeof(cuDoubleComplex) : sizeof(cuComplex))
        : (double_precision ? sizeof(double) : sizeof(float));
    const CUdeviceptr a_address = (CUdeviceptr)(uintptr_t)a_array;
    const CUdeviceptr b_address = (CUdeviceptr)(uintptr_t)b_array;
    const CUdeviceptr pivot_address = (CUdeviceptr)(uintptr_t)pivot_array;
    size_t pointer_bytes, pivot_bytes, a_matrix_bytes, b_matrix_bytes, work_items;
    size_t grid_blocks;
    int max_grid_x = 0;
    CUdevice device = 0;
    CUfunction function;
    CUresult driver_result;
    nvk_cublas_lu_batched_params parameters;
    void *kernel_parameters[1];

    if (info)
        *info = 0;
    if (!info)
        return CUBLAS_STATUS_INVALID_VALUE;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C) {
        *info = -2;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (n < 0) { *info = -3; return CUBLAS_STATUS_INVALID_VALUE; }
    if (nrhs < 0) { *info = -4; return CUBLAS_STATUS_INVALID_VALUE; }
    if (batch_size < 0) { *info = -11; return CUBLAS_STATUS_INVALID_VALUE; }
    if (lda < (n > 0 ? n : 1)) { *info = -6; return CUBLAS_STATUS_INVALID_VALUE; }
    if (ldb < (n > 0 ? n : 1)) { *info = -9; return CUBLAS_STATUS_INVALID_VALUE; }
    if (batch_size == 0 || n == 0 || nrhs == 0)
        return CUBLAS_STATUS_SUCCESS;
    if (!a_array || ((uintptr_t)a_array & 7u) != 0) {
        *info = -5;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (!b_array || ((uintptr_t)b_array & 7u) != 0) {
        *info = -8;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (!size_multiply((size_t)batch_size, sizeof(CUdeviceptr), &pointer_bytes) ||
        !device_range_contains(a_address, pointer_bytes)) {
        *info = -5;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (!device_range_contains(b_address, pointer_bytes)) {
        *info = -8;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (!matrix_span(n, n, lda, element_size, &a_matrix_bytes)) {
        *info = -6;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (!matrix_span(n, nrhs, ldb, element_size, &b_matrix_bytes)) {
        *info = -9;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (pivot_array &&
        (!size_multiply((size_t)n, (size_t)batch_size, &pivot_bytes) ||
         !size_multiply(pivot_bytes, sizeof(int32_t), &pivot_bytes) ||
         ((uintptr_t)pivot_array & 3u) != 0 ||
         !device_range_contains(pivot_address, pivot_bytes))) {
        *info = -7;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (!size_multiply((size_t)batch_size, (size_t)nrhs, &work_items) ||
        work_items == 0) {
        *info = -11;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    grid_blocks = work_items / NVK_CUBLAS_LU_THREADS +
                  (work_items % NVK_CUBLAS_LU_THREADS != 0);
    if (grid_blocks > UINT_MAX) {
        *info = -11;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    driver_result = cuCtxGetDevice(&device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    driver_result = cuDeviceGetAttribute(&max_grid_x,
                                         CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    if (max_grid_x <= 0 || grid_blocks > (size_t)max_grid_x) {
        *info = -11;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    status = ensure_lu_batched_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    function = complex_data
        ? (double_precision ? handle->zgetrs_batched : handle->cgetrs_batched)
        : (double_precision ? handle->dgetrs_batched : handle->sgetrs_batched);
    memset(&parameters, 0, sizeof(parameters));
    parameters.a_array = (uint64_t)a_address;
    parameters.b_array = (uint64_t)b_address;
    parameters.pivots = (uint64_t)pivot_address;
    parameters.n = (uint32_t)n;
    parameters.nrhs = (uint32_t)nrhs;
    parameters.batch_size = (uint32_t)batch_size;
    parameters.lda = (uint32_t)lda;
    parameters.ldb = (uint32_t)ldb;
    parameters.trans = (uint32_t)trans;
    kernel_parameters[0] = &parameters;
    driver_result = cuLaunchKernel(function, (unsigned int)grid_blocks, 1, 1,
                                   NVK_CUBLAS_LU_THREADS, 1, 1, 0,
                                   (CUstream)handle->stream, kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

cublasStatus_t
cublasSgetrfBatched(cublasHandle_t handle, int n, float *const a_array[],
                    int lda, int *pivot_array, int *info_array, int batch_size)
{
    return cublas_getrf_batched_common(handle, n, a_array, lda, pivot_array,
                                       info_array, batch_size, false, false);
}

cublasStatus_t
cublasDgetrfBatched(cublasHandle_t handle, int n, double *const a_array[],
                    int lda, int *pivot_array, int *info_array, int batch_size)
{
    return cublas_getrf_batched_common(handle, n, a_array, lda, pivot_array,
                                       info_array, batch_size, true, false);
}

cublasStatus_t
cublasSgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n,
                    int nrhs, const float *const a_array[], int lda,
                    const int *pivot_array, float *const b_array[], int ldb,
                    int *info, int batch_size)
{
    return cublas_getrs_batched_common(handle, trans, n, nrhs, a_array, lda,
                                       pivot_array, b_array, ldb, info,
                                       batch_size, false, false);
}

cublasStatus_t
cublasDgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n,
                    int nrhs, const double *const a_array[], int lda,
                    const int *pivot_array, double *const b_array[], int ldb,
                    int *info, int batch_size)
{
    return cublas_getrs_batched_common(handle, trans, n, nrhs, a_array, lda,
                                       pivot_array, b_array, ldb, info,
                                       batch_size, true, false);
}


cublasStatus_t
cublasCgetrfBatched(cublasHandle_t handle, int n, cuComplex *const a_array[],
                    int lda, int *pivot_array, int *info_array, int batch_size)
{
    return cublas_getrf_batched_common(handle, n, a_array, lda, pivot_array,
                                       info_array, batch_size, false, true);
}

cublasStatus_t
cublasZgetrfBatched(cublasHandle_t handle, int n, cuDoubleComplex *const a_array[],
                    int lda, int *pivot_array, int *info_array, int batch_size)
{
    return cublas_getrf_batched_common(handle, n, a_array, lda, pivot_array,
                                       info_array, batch_size, true, true);
}

cublasStatus_t
cublasCgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n,
                    int nrhs, const cuComplex *const a_array[], int lda,
                    const int *pivot_array, cuComplex *const b_array[], int ldb,
                    int *info, int batch_size)
{
    return cublas_getrs_batched_common(handle, trans, n, nrhs, a_array, lda,
                                       pivot_array, b_array, ldb, info,
                                       batch_size, false, true);
}

cublasStatus_t
cublasZgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n,
                    int nrhs, const cuDoubleComplex *const a_array[], int lda,
                    const int *pivot_array, cuDoubleComplex *const b_array[], int ldb,
                    int *info, int batch_size)
{
    return cublas_getrs_batched_common(handle, trans, n, nrhs, a_array, lda,
                                       pivot_array, b_array, ldb, info,
                                       batch_size, true, true);
}

const char *
cublasGetStatusName(cublasStatus_t status)
{
    return status_name(status);
}

const char *
cublasGetStatusString(cublasStatus_t status)
{
    switch (status) {
    case CUBLAS_STATUS_SUCCESS: return "the operation completed successfully";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "cuBLAS handle or CUDA context is not initialized";
    case CUBLAS_STATUS_ALLOC_FAILED: return "host allocation failed";
    case CUBLAS_STATUS_INVALID_VALUE: return "an argument or device address is invalid";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "the operation is unsupported by this architecture";
    case CUBLAS_STATUS_MAPPING_ERROR: return "the device allocation could not be mapped";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "the GPU operation failed";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "an internal error occurred";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "the requested cuBLAS feature is unsupported";
    case CUBLAS_STATUS_LICENSE_ERROR: return "the requested feature requires a license";
    default: return "unknown cuBLAS status";
    }
}
