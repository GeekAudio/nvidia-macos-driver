#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cusparse_internal.h"
#include "kernels/cusparse/legacy_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

struct cusparseMatDescr {
    cusparseMatrixType_t type;
    cusparseFillMode_t fill_mode;
    cusparseDiagType_t diagonal_type;
    cusparseIndexBase_t index_base;
    struct cusparseMatDescr *next;
};

static pthread_mutex_t descriptor_lock = PTHREAD_MUTEX_INITIALIZER;
static cusparseMatDescr_t descriptors;

static bool valid_matrix_type(cusparseMatrixType_t type)
{
    return type >= CUSPARSE_MATRIX_TYPE_GENERAL &&
           type <= CUSPARSE_MATRIX_TYPE_TRIANGULAR;
}

static bool valid_fill_mode(cusparseFillMode_t mode)
{
    return mode == CUSPARSE_FILL_MODE_LOWER || mode == CUSPARSE_FILL_MODE_UPPER;
}

static bool valid_diag_type(cusparseDiagType_t type)
{
    return type == CUSPARSE_DIAG_TYPE_NON_UNIT || type == CUSPARSE_DIAG_TYPE_UNIT;
}

static bool valid_index_base(cusparseIndexBase_t base)
{
    return base == CUSPARSE_INDEX_BASE_ZERO || base == CUSPARSE_INDEX_BASE_ONE;
}

static cusparseMatDescr_t *descriptor_link(cusparseMatDescr_t candidate)
{
    cusparseMatDescr_t *link = &descriptors;
    while (*link && *link != candidate)
        link = &(*link)->next;
    return link;
}

cusparseStatus_t CUSPARSEAPI cusparseCreateMatDescr(cusparseMatDescr_t *descrA)
{
    if (!descrA)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *descrA = NULL;
    cusparseMatDescr_t descr = calloc(1, sizeof(*descr));
    if (!descr)
        return CUSPARSE_STATUS_ALLOC_FAILED;
    descr->type = CUSPARSE_MATRIX_TYPE_GENERAL;
    descr->fill_mode = CUSPARSE_FILL_MODE_LOWER;
    descr->diagonal_type = CUSPARSE_DIAG_TYPE_NON_UNIT;
    descr->index_base = CUSPARSE_INDEX_BASE_ZERO;
    pthread_mutex_lock(&descriptor_lock);
    descr->next = descriptors;
    descriptors = descr;
    pthread_mutex_unlock(&descriptor_lock);
    *descrA = descr;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseDestroyMatDescr(cusparseMatDescr_t descrA)
{
    if (!descrA)
        return CUSPARSE_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&descriptor_lock);
    cusparseMatDescr_t *link = descriptor_link(descrA);
    if (!*link) {
        pthread_mutex_unlock(&descriptor_lock);
        return CUSPARSE_STATUS_INVALID_VALUE;
    }
    *link = descrA->next;
    pthread_mutex_unlock(&descriptor_lock);
    free(descrA);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSetMatType(cusparseMatDescr_t descrA,
                                                cusparseMatrixType_t type)
{
    if (!valid_matrix_type(type))
        return CUSPARSE_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&descriptor_lock);
    cusparseMatDescr_t *link = descriptor_link(descrA);
    if (!descrA || !*link) {
        pthread_mutex_unlock(&descriptor_lock);
        return CUSPARSE_STATUS_INVALID_VALUE;
    }
    descrA->type = type;
    pthread_mutex_unlock(&descriptor_lock);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseMatrixType_t CUSPARSEAPI cusparseGetMatType(const cusparseMatDescr_t descrA)
{
    cusparseMatrixType_t result = CUSPARSE_MATRIX_TYPE_GENERAL;
    pthread_mutex_lock(&descriptor_lock);
    cusparseMatDescr_t *link = descriptor_link((cusparseMatDescr_t)descrA);
    if (descrA && *link)
        result = descrA->type;
    pthread_mutex_unlock(&descriptor_lock);
    return result;
}

cusparseStatus_t CUSPARSEAPI cusparseSetMatFillMode(cusparseMatDescr_t descrA,
                                                    cusparseFillMode_t fillMode)
{
    if (!valid_fill_mode(fillMode))
        return CUSPARSE_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&descriptor_lock);
    cusparseMatDescr_t *link = descriptor_link(descrA);
    if (!descrA || !*link) {
        pthread_mutex_unlock(&descriptor_lock);
        return CUSPARSE_STATUS_INVALID_VALUE;
    }
    descrA->fill_mode = fillMode;
    pthread_mutex_unlock(&descriptor_lock);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseFillMode_t CUSPARSEAPI cusparseGetMatFillMode(const cusparseMatDescr_t descrA)
{
    cusparseFillMode_t result = CUSPARSE_FILL_MODE_LOWER;
    pthread_mutex_lock(&descriptor_lock);
    cusparseMatDescr_t *link = descriptor_link((cusparseMatDescr_t)descrA);
    if (descrA && *link)
        result = descrA->fill_mode;
    pthread_mutex_unlock(&descriptor_lock);
    return result;
}

cusparseStatus_t CUSPARSEAPI cusparseSetMatDiagType(cusparseMatDescr_t descrA,
                                                   cusparseDiagType_t diagType)
{
    if (!valid_diag_type(diagType))
        return CUSPARSE_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&descriptor_lock);
    cusparseMatDescr_t *link = descriptor_link(descrA);
    if (!descrA || !*link) {
        pthread_mutex_unlock(&descriptor_lock);
        return CUSPARSE_STATUS_INVALID_VALUE;
    }
    descrA->diagonal_type = diagType;
    pthread_mutex_unlock(&descriptor_lock);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseDiagType_t CUSPARSEAPI cusparseGetMatDiagType(const cusparseMatDescr_t descrA)
{
    cusparseDiagType_t result = CUSPARSE_DIAG_TYPE_NON_UNIT;
    pthread_mutex_lock(&descriptor_lock);
    cusparseMatDescr_t *link = descriptor_link((cusparseMatDescr_t)descrA);
    if (descrA && *link)
        result = descrA->diagonal_type;
    pthread_mutex_unlock(&descriptor_lock);
    return result;
}

cusparseStatus_t CUSPARSEAPI cusparseSetMatIndexBase(cusparseMatDescr_t descrA,
                                                     cusparseIndexBase_t base)
{
    if (!valid_index_base(base))
        return CUSPARSE_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&descriptor_lock);
    cusparseMatDescr_t *link = descriptor_link(descrA);
    if (!descrA || !*link) {
        pthread_mutex_unlock(&descriptor_lock);
        return CUSPARSE_STATUS_INVALID_VALUE;
    }
    descrA->index_base = base;
    pthread_mutex_unlock(&descriptor_lock);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseIndexBase_t CUSPARSEAPI cusparseGetMatIndexBase(const cusparseMatDescr_t descrA)
{
    cusparseIndexBase_t result = CUSPARSE_INDEX_BASE_ZERO;
    pthread_mutex_lock(&descriptor_lock);
    cusparseMatDescr_t *link = descriptor_link((cusparseMatDescr_t)descrA);
    if (descrA && *link)
        result = descrA->index_base;
    pthread_mutex_unlock(&descriptor_lock);
    return result;
}

enum { LEGACY_THREADS = 256 };

typedef struct LegacyKernelSet {
    CUcontext context;
    unsigned long long context_id;
    CUmodule module;
    CUfunction identity_permutation;
    CUfunction coo2csr;
    struct LegacyKernelSet *next;
} LegacyKernelSet;

static pthread_mutex_t kernel_lock = PTHREAD_MUTEX_INITIALIZER;
static LegacyKernelSet *kernel_sets;

static cusparseStatus_t status_from_driver(CUresult result)
{
    switch (result) {
    case CUDA_SUCCESS:
        return CUSPARSE_STATUS_SUCCESS;
    case CUDA_ERROR_OUT_OF_MEMORY:
        return CUSPARSE_STATUS_ALLOC_FAILED;
    case CUDA_ERROR_NOT_INITIALIZED:
    case CUDA_ERROR_DEINITIALIZED:
        return CUSPARSE_STATUS_NOT_INITIALIZED;
    case CUDA_ERROR_INVALID_VALUE:
    case CUDA_ERROR_INVALID_HANDLE:
    case CUDA_ERROR_INVALID_CONTEXT:
        return CUSPARSE_STATUS_INVALID_VALUE;
    case CUDA_ERROR_NOT_SUPPORTED:
    case CUDA_ERROR_NO_BINARY_FOR_GPU:
    case CUDA_ERROR_INVALID_IMAGE:
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    default:
        return CUSPARSE_STATUS_EXECUTION_FAILED;
    }
}

static bool legacy_kernel_path(char path[PATH_MAX])
{
    const char *override = getenv("NVK_CUSPARSE_LEGACY_CUBIN");
    if (override && *override) {
        size_t length = strlen(override);
        if (length >= PATH_MAX)
            return false;
        memcpy(path, override, length + 1);
        return access(path, R_OK) == 0;
    }
    Dl_info info;
    if (!dladdr((const void *)(uintptr_t)cusparseCreateIdentityPermutation,
                &info) || !info.dli_fname)
        return false;
    const char *slash = strrchr(info.dli_fname, '/');
    if (!slash || slash - info.dli_fname >= PATH_MAX)
        return false;
    const char *const prefixes[] = {"../cuda/kernels/cusparse", "../kernels/cusparse"};
    for (size_t i = 0; i < sizeof(prefixes) / sizeof(prefixes[0]); ++i) {
        int written = snprintf(path, PATH_MAX, "%.*s/%s/legacy.sm_86.cubin",
            (int)(slash - info.dli_fname), info.dli_fname, prefixes[i]);
        if (written > 0 && written < PATH_MAX && access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static cusparseStatus_t prepare_legacy_kernels(LegacyKernelSet **output)
{
    CUcontext context = NULL;
    unsigned long long context_id = 0;
    CUresult result = cuCtxGetCurrent(&context);
    if (result == CUDA_SUCCESS)
        result = cuCtxGetId(context, &context_id);
    if (result != CUDA_SUCCESS)
        return status_from_driver(result);

    pthread_mutex_lock(&kernel_lock);
    for (LegacyKernelSet *item = kernel_sets; item; item = item->next) {
        if (item->context == context && item->context_id == context_id) {
            *output = item;
            pthread_mutex_unlock(&kernel_lock);
            return CUSPARSE_STATUS_SUCCESS;
        }
    }

    char path[PATH_MAX];
    if (!legacy_kernel_path(path)) {
        pthread_mutex_unlock(&kernel_lock);
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    }
    LegacyKernelSet *loaded = calloc(1, sizeof(*loaded));
    if (!loaded) {
        pthread_mutex_unlock(&kernel_lock);
        return CUSPARSE_STATUS_ALLOC_FAILED;
    }
    loaded->context = context;
    loaded->context_id = context_id;
    result = cuModuleLoad(&loaded->module, path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&loaded->identity_permutation, loaded->module,
                                     "nvk_cusparse_identity_permutation");
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&loaded->coo2csr, loaded->module,
                                     "nvk_cusparse_xcoo2csr");
    if (result != CUDA_SUCCESS) {
        if (loaded->module)
            (void)cuModuleUnload(loaded->module);
        free(loaded);
        pthread_mutex_unlock(&kernel_lock);
        return status_from_driver(result);
    }
    loaded->next = kernel_sets;
    kernel_sets = loaded;
    *output = loaded;
    pthread_mutex_unlock(&kernel_lock);
    return CUSPARSE_STATUS_SUCCESS;
}

static cusparseStatus_t validate_handle_and_stream(cusparseHandle_t handle,
                                                    cudaStream_t *stream)
{
    if (!handle || !stream)
        return CUSPARSE_STATUS_INVALID_VALUE;
    return cusparseGetStream(handle, stream);
}

cusparseStatus_t CUSPARSEAPI cusparseCreateIdentityPermutation(cusparseHandle_t handle,
                                                                int n, int *p)
{
    if (n < 0 || (n > 0 && !p))
        return CUSPARSE_STATUS_INVALID_VALUE;
    cudaStream_t stream = NULL;
    cusparseStatus_t status = validate_handle_and_stream(handle, &stream);
    if (status != CUSPARSE_STATUS_SUCCESS || n == 0)
        return status;
    size_t bytes = 0;
    if (!nvk_cusparse_device_span(p, (uint64_t)n, sizeof(*p), &bytes))
        return CUSPARSE_STATUS_INVALID_VALUE;
    LegacyKernelSet *kernels = NULL;
    status = prepare_legacy_kernels(&kernels);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    unsigned int blocks = (unsigned int)(((uint64_t)n + LEGACY_THREADS - 1) /
                                         LEGACY_THREADS);
    nvk_cusparse_identity_params params = {
        .length = n,
        .permutation = p
    };
    void *arguments[] = {&params};
    return status_from_driver(cuLaunchKernel(kernels->identity_permutation,
        blocks, 1, 1, LEGACY_THREADS, 1, 1, 0, (CUstream)stream, arguments, NULL));
}

cusparseStatus_t CUSPARSEAPI cusparseXcoo2csr(cusparseHandle_t handle,
                                              const int *cooRowInd, int nnz,
                                              int m, int *csrSortedRowPtr,
                                              cusparseIndexBase_t idxBase)
{
    if (nnz < 0 || m < 0 || !valid_index_base(idxBase) || !csrSortedRowPtr ||
        (nnz > 0 && !cooRowInd) || (nnz > INT_MAX - (int)idxBase))
        return CUSPARSE_STATUS_INVALID_VALUE;
    cudaStream_t stream = NULL;
    cusparseStatus_t status = validate_handle_and_stream(handle, &stream);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    uint64_t boundary_count = (uint64_t)m + 1;
    size_t input_bytes = 0, output_bytes = 0;
    if (!nvk_cusparse_device_span(cooRowInd, (uint64_t)nnz, sizeof(*cooRowInd),
                                  &input_bytes) ||
        !nvk_cusparse_device_span(csrSortedRowPtr, boundary_count,
                                  sizeof(*csrSortedRowPtr), &output_bytes) ||
        nvk_cusparse_overlaps(cooRowInd, input_bytes, csrSortedRowPtr,
                              output_bytes))
        return CUSPARSE_STATUS_INVALID_VALUE;
    LegacyKernelSet *kernels = NULL;
    status = prepare_legacy_kernels(&kernels);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    unsigned int blocks = (unsigned int)((boundary_count + LEGACY_THREADS - 1) /
                                         LEGACY_THREADS);
    nvk_cusparse_xcoo2csr_params params = {
        .coo_row_indices = cooRowInd,
        .nnz = nnz,
        .rows = m,
        .csr_row_offsets = csrSortedRowPtr,
        .index_base = (int32_t)idxBase
    };
    void *arguments[] = {&params};
    return status_from_driver(cuLaunchKernel(kernels->coo2csr,
        blocks, 1, 1, LEGACY_THREADS, 1, 1, 0, (CUstream)stream, arguments, NULL));
}
