#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "include/cuda_runtime_api.h"
#include "include/cusolverDn.h"
#include "kernels/cusolver/cholesky_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
    POTRF_F32, POTRF_F64, POTRS_F32, POTRS_F64, SOLVER_KERNEL_COUNT,
    SOLVER_THREADS = NVK_CUSOLVER_CHOLESKY_THREADS
};

struct cusolverDnContext {
    CUcontext context;
    unsigned long long context_id;
    CUstream stream;
    CUmodule module;
    CUfunction functions[SOLVER_KERNEL_COUNT];
    struct cusolverDnContext *next;
};

struct cusolverDnParams {
    struct cusolverDnParams *next;
};

static cusolverDnHandle_t handles;
static cusolverDnParams_t parameters;
static pthread_mutex_t parameters_lock = PTHREAD_MUTEX_INITIALIZER;

static cusolverStatus_t from_driver(CUresult result)
{
    switch (result) {
    case CUDA_SUCCESS: return CUSOLVER_STATUS_SUCCESS;
    case CUDA_ERROR_OUT_OF_MEMORY: return CUSOLVER_STATUS_ALLOC_FAILED;
    case CUDA_ERROR_NOT_INITIALIZED:
    case CUDA_ERROR_DEINITIALIZED: return CUSOLVER_STATUS_NOT_INITIALIZED;
    case CUDA_ERROR_INVALID_VALUE:
    case CUDA_ERROR_INVALID_HANDLE:
    case CUDA_ERROR_INVALID_CONTEXT: return CUSOLVER_STATUS_INVALID_VALUE;
    case CUDA_ERROR_NO_BINARY_FOR_GPU: return CUSOLVER_STATUS_ARCH_MISMATCH;
    case CUDA_ERROR_NOT_SUPPORTED: return CUSOLVER_STATUS_NOT_SUPPORTED;
    default: return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

static cusolverDnHandle_t *handle_link(cusolverDnHandle_t candidate)
{
    cusolverDnHandle_t *link = &handles;
    while (*link && *link != candidate)
        link = &(*link)->next;
    return link;
}

static cusolverStatus_t validate_handle(cusolverDnHandle_t handle)
{
    CUresult result = cuInit(0);
    if (result != CUDA_SUCCESS)
        return from_driver(result);
    if (!*handle_link(handle))
        return CUSOLVER_STATUS_NOT_INITIALIZED;
    CUcontext current;
    unsigned long long id;
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != handle->context ||
        cuCtxGetId(current, &id) != CUDA_SUCCESS || id != handle->context_id)
        return CUSOLVER_STATUS_NOT_INITIALIZED;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverGetProperty(libraryPropertyType type, int *value)
{
    if (!value)
        return CUSOLVER_STATUS_INVALID_VALUE;
    switch (type) {
    case MAJOR_VERSION: *value = CUSOLVER_VER_MAJOR; break;
    case MINOR_VERSION: *value = CUSOLVER_VER_MINOR; break;
    case PATCH_LEVEL: *value = CUSOLVER_VER_PATCH; break;
    default: return CUSOLVER_STATUS_INVALID_VALUE;
    }
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverGetVersion(int *version)
{
    if (!version)
        return CUSOLVER_STATUS_INVALID_VALUE;
    *version = CUSOLVER_VERSION;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnCreate(cusolverDnHandle_t *out)
{
    if (!out)
        return CUSOLVER_STATUS_INVALID_VALUE;
    *out = NULL;
    int device;
    if (cudaGetDevice(&device) != cudaSuccess)
        return CUSOLVER_STATUS_NOT_INITIALIZED;
    CUcontext context;
    unsigned long long id;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context ||
        cuCtxGetId(context, &id) != CUDA_SUCCESS)
        return CUSOLVER_STATUS_NOT_INITIALIZED;
    cusolverDnHandle_t handle = calloc(1, sizeof(*handle));
    if (!handle)
        return CUSOLVER_STATUS_ALLOC_FAILED;
    handle->context = context;
    handle->context_id = id;
    handle->next = handles;
    handles = handle;
    *out = handle;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnDestroy(cusolverDnHandle_t handle)
{
    CUresult result = cuInit(0);
    if (result != CUDA_SUCCESS)
        return from_driver(result);
    cusolverDnHandle_t *link = handle_link(handle);
    if (!*link)
        return CUSOLVER_STATUS_NOT_INITIALIZED;
    unsigned long long id;
    result = cuCtxGetId(handle->context, &id);
    if (result == CUDA_SUCCESS && id == handle->context_id && handle->module) {
        cusolverStatus_t status = validate_handle(handle);
        if (status != CUSOLVER_STATUS_SUCCESS)
            return status;
        result = cuModuleUnload(handle->module);
        if (result != CUDA_SUCCESS)
            return from_driver(result);
    } else if (result != CUDA_SUCCESS && result != CUDA_ERROR_INVALID_CONTEXT) {
        return from_driver(result);
    }
    *link = handle->next;
    free(handle);
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnSetStream(cusolverDnHandle_t handle, cudaStream_t stream)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    unsigned int flags;
    CUresult result = cuStreamGetFlags(stream, &flags);
    if (result == CUDA_SUCCESS)
        handle->stream = stream;
    return from_driver(result);
}

cusolverStatus_t CUSOLVERAPI cusolverDnGetStream(cusolverDnHandle_t handle, cudaStream_t *stream)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (!stream)
        return CUSOLVER_STATUS_INVALID_VALUE;
    *stream = handle->stream;
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverDnParams_t *params_link(cusolverDnParams_t candidate)
{
    cusolverDnParams_t *link = &parameters;
    while (*link && *link != candidate)
        link = &(*link)->next;
    return link;
}

static bool valid_params(cusolverDnParams_t params)
{
    if (!params)
        return true;
    pthread_mutex_lock(&parameters_lock);
    const bool valid = *params_link(params) != NULL;
    pthread_mutex_unlock(&parameters_lock);
    return valid;
}

cusolverStatus_t CUSOLVERAPI cusolverDnCreateParams(cusolverDnParams_t *out)
{
    if (!out)
        return CUSOLVER_STATUS_INVALID_VALUE;
    *out = NULL;
    cusolverDnParams_t params = calloc(1, sizeof(*params));
    if (!params)
        return CUSOLVER_STATUS_ALLOC_FAILED;
    pthread_mutex_lock(&parameters_lock);
    params->next = parameters;
    parameters = params;
    pthread_mutex_unlock(&parameters_lock);
    *out = params;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnDestroyParams(cusolverDnParams_t params)
{
    pthread_mutex_lock(&parameters_lock);
    cusolverDnParams_t *link = params_link(params);
    cusolverDnParams_t found = *link;
    if (found)
        *link = found->next;
    pthread_mutex_unlock(&parameters_lock);
    if (!found)
        return CUSOLVER_STATUS_INVALID_VALUE;
    free(found);
    return CUSOLVER_STATUS_SUCCESS;
}

static bool kernel_path(char path[PATH_MAX])
{
    const char *override = getenv("NVK_CUSOLVER_CUBIN");
    if (override && *override) {
        const int written = snprintf(path, PATH_MAX, "%s", override);
        return written > 0 && written < PATH_MAX && access(path, R_OK) == 0;
    }

    Dl_info info;
    if (!dladdr((const void *)(uintptr_t)cusolverDnCreate, &info) || !info.dli_fname)
        return false;
    const char *slash = strrchr(info.dli_fname, '/');
    if (!slash || slash - info.dli_fname >= PATH_MAX)
        return false;
    const char *const roots[] = {"../cuda/kernels/cusolver", "../kernels/cusolver"};
    for (size_t i = 0; i < sizeof(roots) / sizeof(roots[0]); ++i) {
        const int written = snprintf(path, PATH_MAX, "%.*s/%s/cholesky.sm_86.cubin",
            (int)(slash - info.dli_fname), info.dli_fname, roots[i]);
        if (written > 0 && written < PATH_MAX && access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static cusolverStatus_t prepare_kernels(cusolverDnHandle_t handle)
{
    if (handle->module)
        return CUSOLVER_STATUS_SUCCESS;
    char path[PATH_MAX];
    if (!kernel_path(path))
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    CUmodule module = NULL;
    CUresult result = cuModuleLoad(&module, path);
    if (result != CUDA_SUCCESS)
        return from_driver(result);
    static const char *const names[SOLVER_KERNEL_COUNT] = {
        "nvk_cusolver_spotrf", "nvk_cusolver_dpotrf",
        "nvk_cusolver_spotrs", "nvk_cusolver_dpotrs"
    };
    CUfunction functions[SOLVER_KERNEL_COUNT];
    for (size_t i = 0; i < SOLVER_KERNEL_COUNT && result == CUDA_SUCCESS; ++i)
        result = cuModuleGetFunction(&functions[i], module, names[i]);
    if (result != CUDA_SUCCESS) {
        (void)cuModuleUnload(module);
        return from_driver(result);
    }
    memcpy(handle->functions, functions, sizeof(functions));
    handle->module = module;
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverStatus_t launch(cusolverDnHandle_t handle, int kernel, unsigned int blocks,
                              void *params)
{
    cusolverStatus_t status = prepare_kernels(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    void *arguments[] = {params};
    return from_driver(cuLaunchKernel(handle->functions[kernel], blocks, 1, 1,
                                       SOLVER_THREADS, 1, 1, 0, handle->stream,
                                       arguments, NULL));
}

static size_t scalar_width(cudaDataType type)
{
    switch (type) {
    case CUDA_R_32F: return sizeof(float);
    case CUDA_R_64F: return sizeof(double);
    default: return 0;
    }
}

static bool device_span(const void *pointer, size_t bytes, size_t alignment)
{
    if (!bytes)
        return true;
    CUdeviceptr address = (CUdeviceptr)(uintptr_t)pointer, base;
    size_t size;
    return address && address % alignment == 0 &&
           cuMemGetAddressRange_v2(&base, &size, address) == CUDA_SUCCESS &&
           address >= base && address - base <= size && bytes <= size - (size_t)(address - base);
}

static bool matrix_span(const void *pointer, int64_t rows, int64_t columns, int64_t ld,
                        size_t width, size_t *bytes)
{
    uint64_t elements = ((uint64_t)columns - 1) * (uint64_t)ld + (uint64_t)rows;
    if (elements > SIZE_MAX / width)
        return false;
    *bytes = (size_t)elements * width;
    return device_span(pointer, *bytes, width);
}

static bool overlaps(const void *left, size_t left_bytes, const void *right, size_t right_bytes)
{
    const uintptr_t a = (uintptr_t)left, b = (uintptr_t)right;
    return left_bytes && right_bytes && (a <= b ? b - a < left_bytes : a - b < right_bytes);
}

static cusolverStatus_t write_info(cusolverDnHandle_t handle, int *info, int code)
{
    nvk_cusolver_potrf_params params = {
        .info = (uintptr_t)info, .reserved = (uint32_t)code
    };
    return launch(handle, POTRF_F32, 1, &params);
}

static cusolverStatus_t invalid_argument(cusolverDnHandle_t handle, int *info,
                                         int position, const void *a, const void *b,
                                         const void *workspace)
{
    if (device_span(info, sizeof(*info), _Alignof(int))) {
        /* A malformed matrix may not have a representable span. Report into
         * a separate info allocation without writing through a matrix alias. */
        CUdeviceptr base;
        size_t size;
        if (cuMemGetAddressRange_v2(&base, &size, (uintptr_t)info) == CUDA_SUCCESS &&
            !overlaps((void *)(uintptr_t)base, size, a, 1) &&
            !overlaps((void *)(uintptr_t)base, size, b, 1) &&
            !overlaps((void *)(uintptr_t)base, size, workspace, 1))
            (void)write_info(handle, info, -position);
    }
    return CUSOLVER_STATUS_INVALID_VALUE;
}

static bool valid_uplo(cublasFillMode_t uplo)
{
    return uplo == CUBLAS_FILL_MODE_LOWER || uplo == CUBLAS_FILL_MODE_UPPER;
}

static int factor_shape_error(cublasFillMode_t uplo, int64_t n, int64_t lda, bool generic)
{
    if (!valid_uplo(uplo))
        return generic ? 2 : 1;
    if (n < 0)
        return generic ? 3 : 2;
    if (lda < (n ? n : 1))
        return generic ? 6 : 4;
    return 0;
}

static int solve_shape_error(cublasFillMode_t uplo, int64_t n, int64_t nrhs,
                            int64_t lda, int64_t ldb, bool generic)
{
    if (!valid_uplo(uplo))
        return generic ? 2 : 1;
    if (n < 0)
        return generic ? 3 : 2;
    if (nrhs < 0)
        return generic ? 4 : 3;
    if (lda < (n ? n : 1))
        return generic ? 7 : 5;
    if (ldb < (n ? n : 1))
        return generic ? 10 : 7;
    return 0;
}

static cusolverStatus_t factor_buffer_size(cusolverDnHandle_t handle, cublasFillMode_t uplo,
                                            int64_t n, int64_t lda)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (factor_shape_error(uplo, n, lda, false))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (n > INT_MAX || lda > UINT32_MAX)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverStatus_t factor(cusolverDnHandle_t handle, cublasFillMode_t uplo,
                               int64_t n, void *a, int64_t lda, cudaDataType type,
                               cudaDataType compute_type, void *workspace, size_t bytes,
                               bool generic, int *info)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    const int argument = factor_shape_error(uplo, n, lda, generic);
    if (argument)
        return invalid_argument(handle, info, argument, a, NULL, workspace);
    const size_t width = scalar_width(type);
    if (!width || type != compute_type || n > INT_MAX || lda > UINT32_MAX)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (!device_span(info, sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;
    size_t matrix_bytes = 0;
    if (n && !matrix_span(a, n, n, lda, width, &matrix_bytes))
        return invalid_argument(handle, info, generic ? 5 : 3, a, NULL, workspace);
    if (!device_span(workspace, bytes, generic ? 1 : width))
        return invalid_argument(handle, info, generic ? 8 : 5, a, NULL, workspace);
    if (overlaps(a, matrix_bytes, info, sizeof(*info)) ||
        overlaps(workspace, bytes, info, sizeof(*info)))
        return CUSOLVER_STATUS_INVALID_VALUE;

    nvk_cusolver_potrf_params params = {
        .a = (uintptr_t)a, .info = (uintptr_t)info,
        .n = (uint32_t)n, .lda = (uint32_t)lda, .upper = uplo == CUBLAS_FILL_MODE_UPPER
    };
    return launch(handle, type == CUDA_R_32F ? POTRF_F32 : POTRF_F64, 1, &params);
}

static cusolverStatus_t solve(cusolverDnHandle_t handle, cublasFillMode_t uplo, int64_t n,
                              int64_t nrhs, const void *a, int64_t lda, void *b, int64_t ldb,
                              cudaDataType type, cudaDataType type_b, bool generic, int *info)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    const int argument = solve_shape_error(uplo, n, nrhs, lda, ldb, generic);
    if (argument)
        return invalid_argument(handle, info, argument, a, b, NULL);
    const size_t width = scalar_width(type);
    if (!width || type != type_b || n > INT_MAX || nrhs > UINT32_MAX ||
        lda > UINT32_MAX || ldb > UINT32_MAX)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (!device_span(info, sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (!n || !nrhs)
        return write_info(handle, info, 0);

    size_t a_bytes, b_bytes;
    if (!matrix_span(a, n, n, lda, width, &a_bytes))
        return invalid_argument(handle, info, generic ? 6 : 4, a, b, NULL);
    if (!matrix_span(b, n, nrhs, ldb, width, &b_bytes))
        return invalid_argument(handle, info, generic ? 9 : 6, a, b, NULL);
    if (overlaps(a, a_bytes, b, b_bytes) || overlaps(info, sizeof(*info), a, a_bytes) ||
        overlaps(info, sizeof(*info), b, b_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;
    nvk_cusolver_potrs_params params = {
        .a = (uintptr_t)a, .b = (uintptr_t)b, .info = (uintptr_t)info,
        .n = (uint32_t)n, .lda = (uint32_t)lda, .ldb = (uint32_t)ldb,
        .nrhs = (uint32_t)nrhs, .upper = uplo == CUBLAS_FILL_MODE_UPPER
    };
    const unsigned int blocks = ((uint32_t)nrhs - 1) / SOLVER_THREADS + 1;
    return launch(handle, type == CUDA_R_32F ? POTRS_F32 : POTRS_F64, blocks, &params);
}

#define DEFINE_REAL_CHOLESKY(prefix, scalar, type) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##potrf_bufferSize( \
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, scalar *a, int lda, int *lwork) \
{ \
    (void)a; \
    if (!lwork) \
        return CUSOLVER_STATUS_INVALID_VALUE; \
    cusolverStatus_t status = factor_buffer_size(handle, uplo, n, lda); \
    if (status == CUSOLVER_STATUS_SUCCESS) \
        *lwork = 0; \
    return status; \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##potrf( \
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, scalar *a, int lda, \
    scalar *workspace, int lwork, int *info) \
{ \
    if (lwork < 0) { \
        cusolverStatus_t status = validate_handle(handle); \
        if (status != CUSOLVER_STATUS_SUCCESS) \
            return status; \
        int argument = factor_shape_error(uplo, n, lda, false); \
        return invalid_argument(handle, info, argument ? argument : 6, a, NULL, workspace); \
    } \
    return factor(handle, uplo, n, a, lda, type, type, workspace, \
                  (size_t)lwork * sizeof(scalar), false, info); \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##potrs( \
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, int nrhs, \
    const scalar *a, int lda, scalar *b, int ldb, int *info) \
{ \
    return solve(handle, uplo, n, nrhs, a, lda, b, ldb, type, type, false, info); \
}

DEFINE_REAL_CHOLESKY(S, float, CUDA_R_32F)
DEFINE_REAL_CHOLESKY(D, double, CUDA_R_64F)
#undef DEFINE_REAL_CHOLESKY

cusolverStatus_t CUSOLVERAPI cusolverDnXpotrf_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    cudaDataType type_a, const void *a, int64_t lda, cudaDataType compute_type,
    size_t *device_workspace_bytes, size_t *host_workspace_bytes)
{
    (void)a;
    if (!device_workspace_bytes || !host_workspace_bytes || !valid_params(params))
        return CUSOLVER_STATUS_INVALID_VALUE;
    cusolverStatus_t status = factor_buffer_size(handle, uplo, n, lda);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (!scalar_width(type_a) || type_a != compute_type)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    *device_workspace_bytes = 0;
    *host_workspace_bytes = 0;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnXpotrf(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    cudaDataType type_a, void *a, int64_t lda, cudaDataType compute_type,
    void *device_workspace, size_t device_workspace_bytes,
    void *host_workspace, size_t host_workspace_bytes, int *info)
{
    const bool params_valid = valid_params(params);
    if (!params_valid || (host_workspace_bytes && !host_workspace)) {
        cusolverStatus_t status = validate_handle(handle);
        if (status != CUSOLVER_STATUS_SUCCESS)
            return status;
        int argument = !params_valid ? 1 : factor_shape_error(uplo, n, lda, true);
        return invalid_argument(handle, info, argument ? argument : 10,
                                a, NULL, device_workspace);
    }
    return factor(handle, uplo, n, a, lda, type_a, compute_type, device_workspace,
                  device_workspace_bytes, true, info);
}

cusolverStatus_t CUSOLVERAPI cusolverDnXpotrs(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    int64_t nrhs, cudaDataType type_a, const void *a, int64_t lda, cudaDataType type_b,
    void *b, int64_t ldb, int *info)
{
    if (!valid_params(params)) {
        cusolverStatus_t status = validate_handle(handle);
        if (status != CUSOLVER_STATUS_SUCCESS)
            return status;
        return invalid_argument(handle, info, 1, a, b, NULL);
    }
    return solve(handle, uplo, n, nrhs, a, lda, b, ldb, type_a, type_b, true, info);
}

cusolverStatus_t CUSOLVERAPI cusolverDnPotrf_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    cudaDataType type_a, const void *a, int64_t lda, cudaDataType compute_type,
    size_t *workspace_bytes)
{
    size_t host_bytes;
    return cusolverDnXpotrf_bufferSize(handle, params, uplo, n, type_a, a, lda,
                                      compute_type, workspace_bytes, &host_bytes);
}

cusolverStatus_t CUSOLVERAPI cusolverDnPotrf(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    cudaDataType type_a, void *a, int64_t lda, cudaDataType compute_type,
    void *workspace, size_t workspace_bytes, int *info)
{
    return cusolverDnXpotrf(handle, params, uplo, n, type_a, a, lda, compute_type,
                           workspace, workspace_bytes, NULL, 0, info);
}

cusolverStatus_t CUSOLVERAPI cusolverDnPotrs(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    int64_t nrhs, cudaDataType type_a, const void *a, int64_t lda, cudaDataType type_b,
    void *b, int64_t ldb, int *info)
{
    return cusolverDnXpotrs(handle, params, uplo, n, nrhs, type_a, a, lda, type_b, b, ldb, info);
}
