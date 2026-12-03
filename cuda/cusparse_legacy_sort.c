#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cusparse_internal.h"
#include "kernels/cusparse/legacy_sort_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { COO_SORT_THREADS = 256, COO_SORT_BUFFER_BYTES_PER_ENTRY = 16,
       CSR_SORT_BUFFER_BYTES_PER_ENTRY = 16 };

typedef struct CooSortKernelSet {
    CUcontext context;
    unsigned long long context_id;
    CUmodule module;
    CUfunction merge_pass;
    CUfunction csr_merge_pass;
    struct CooSortKernelSet *next;
} CooSortKernelSet;

static pthread_mutex_t coo_sort_lock = PTHREAD_MUTEX_INITIALIZER;
static CooSortKernelSet *coo_sort_kernels;

static cusparseStatus_t sort_status_from_driver(CUresult result)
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

static bool coo_sort_kernel_path(char path[PATH_MAX])
{
    const char *override = getenv("NVK_CUSPARSE_SORT_CUBIN");
    if (override && *override) {
        size_t length = strlen(override);
        if (length >= PATH_MAX)
            return false;
        memcpy(path, override, length + 1);
        return access(path, R_OK) == 0;
    }

    Dl_info info;
    if (!dladdr((const void *)(uintptr_t)cusparseXcoosortByRow, &info) || !info.dli_fname)
        return false;
    const char *slash = strrchr(info.dli_fname, '/');
    if (!slash || slash - info.dli_fname >= PATH_MAX)
        return false;
    const char *const prefixes[] = {"../cuda/kernels/cusparse", "../kernels/cusparse"};
    for (size_t i = 0; i < sizeof(prefixes) / sizeof(prefixes[0]); ++i) {
        int written = snprintf(path, PATH_MAX, "%.*s/%s/legacy_sort.sm_86.cubin",
            (int)(slash - info.dli_fname), info.dli_fname, prefixes[i]);
        if (written > 0 && written < PATH_MAX && access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static cusparseStatus_t prepare_coo_sort_kernel(CooSortKernelSet **output)
{
    CUcontext context = NULL;
    unsigned long long context_id = 0;
    CUresult result = cuCtxGetCurrent(&context);
    if (result == CUDA_SUCCESS)
        result = cuCtxGetId(context, &context_id);
    if (result != CUDA_SUCCESS)
        return sort_status_from_driver(result);

    pthread_mutex_lock(&coo_sort_lock);
    for (CooSortKernelSet *item = coo_sort_kernels; item; item = item->next) {
        if (item->context == context && item->context_id == context_id) {
            *output = item;
            pthread_mutex_unlock(&coo_sort_lock);
            return CUSPARSE_STATUS_SUCCESS;
        }
    }

    char path[PATH_MAX];
    if (!coo_sort_kernel_path(path)) {
        pthread_mutex_unlock(&coo_sort_lock);
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    }
    CooSortKernelSet *loaded = calloc(1, sizeof(*loaded));
    if (!loaded) {
        pthread_mutex_unlock(&coo_sort_lock);
        return CUSPARSE_STATUS_ALLOC_FAILED;
    }
    loaded->context = context;
    loaded->context_id = context_id;
    result = cuModuleLoad(&loaded->module, path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&loaded->merge_pass, loaded->module,
                                     "nvk_cusparse_coosort_merge_pass");
    if (result != CUDA_SUCCESS) {
        if (loaded->module)
            (void)cuModuleUnload(loaded->module);
        free(loaded);
        pthread_mutex_unlock(&coo_sort_lock);
        return sort_status_from_driver(result);
    }
    loaded->next = coo_sort_kernels;
    coo_sort_kernels = loaded;
    *output = loaded;
    pthread_mutex_unlock(&coo_sort_lock);
    return CUSPARSE_STATUS_SUCCESS;
}

static cusparseStatus_t coo_sort_stream(cusparseHandle_t handle, cudaStream_t *stream)
{
    if (!handle || !stream)
        return CUSPARSE_STATUS_INVALID_VALUE;
    return cusparseGetStream(handle, stream);
}

static cusparseStatus_t prepare_csr_sort_kernel(CooSortKernelSet **output)
{
    cusparseStatus_t status = prepare_coo_sort_kernel(output);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;

    pthread_mutex_lock(&coo_sort_lock);
    CooSortKernelSet *kernels = *output;
    if (!kernels->csr_merge_pass) {
        CUresult result = cuModuleGetFunction(&kernels->csr_merge_pass,
            kernels->module, "nvk_cusparse_csrsort_merge_pass");
        if (result != CUDA_SUCCESS) {
            pthread_mutex_unlock(&coo_sort_lock);
            return CUSPARSE_STATUS_NOT_SUPPORTED;
        }
    }
    pthread_mutex_unlock(&coo_sort_lock);
    return CUSPARSE_STATUS_SUCCESS;
}

static bool valid_coo_sort_workspace(int nnz, const int *rows, const int *cols,
                                     const int *permutation, const void *workspace)
{
    if (nnz < 0 || (nnz > 0 && (!rows || !cols)))
        return false;
    if (nnz <= 1)
        return true;
    if (!workspace || ((uintptr_t)workspace & 127u) != 0)
        return false;

    const uint64_t elements = (uint64_t)nnz;
    size_t row_bytes = 0, column_bytes = 0, permutation_bytes = 0, workspace_bytes = 0;
    if (!nvk_cusparse_device_span(rows, elements, sizeof(*rows), &row_bytes) ||
        !nvk_cusparse_device_span(cols, elements, sizeof(*cols), &column_bytes) ||
        (permutation && !nvk_cusparse_device_span(
             permutation, elements, sizeof(*permutation), &permutation_bytes)) ||
        !nvk_cusparse_device_span(workspace, elements,
                                  COO_SORT_BUFFER_BYTES_PER_ENTRY, &workspace_bytes))
        return false;
    return !nvk_cusparse_overlaps(rows, row_bytes, cols, column_bytes) &&
           !nvk_cusparse_overlaps(rows, row_bytes, permutation, permutation_bytes) &&
           !nvk_cusparse_overlaps(cols, column_bytes, permutation, permutation_bytes) &&
           !nvk_cusparse_overlaps(workspace, workspace_bytes, rows, row_bytes) &&
           !nvk_cusparse_overlaps(workspace, workspace_bytes, cols, column_bytes) &&
           !nvk_cusparse_overlaps(workspace, workspace_bytes, permutation, permutation_bytes);
}

static cusparseStatus_t launch_coo_sort_pass(CUfunction function, CUstream stream,
    const nvk_cusparse_coosort_pass_params *params)
{
    uint64_t blocks64 = ((uint64_t)(uint32_t)params->nnz + COO_SORT_THREADS - 1) /
                        COO_SORT_THREADS;
    void *arguments[] = {(void *)params};
    return sort_status_from_driver(cuLaunchKernel(function, (unsigned int)blocks64,
        1, 1, COO_SORT_THREADS, 1, 1, 0, stream, arguments, NULL));
}

cusparseStatus_t CUSPARSEAPI cusparseXcoosort_bufferSizeExt(
    cusparseHandle_t handle, int m, int n, int nnz, const int *cooRows,
    const int *cooCols, size_t *pBufferSizeInBytes)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    (void)m;
    (void)n;
    if (!pBufferSizeInBytes || nnz < 0 || (nnz > 0 && (!cooRows || !cooCols)))
        return CUSPARSE_STATUS_INVALID_VALUE;
    cudaStream_t stream = NULL;
    cusparseStatus_t status = coo_sort_stream(handle, &stream);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (nnz <= 1) {
        *pBufferSizeInBytes = 0;
        return CUSPARSE_STATUS_SUCCESS;
    }
    size_t entries = (size_t)nnz;
    if (entries > (SIZE_MAX - 127) / COO_SORT_BUFFER_BYTES_PER_ENTRY)
        return CUSPARSE_STATUS_INVALID_VALUE;
    size_t needed = entries * COO_SORT_BUFFER_BYTES_PER_ENTRY;
    *pBufferSizeInBytes = (needed + 127u) & ~(size_t)127u;
    return CUSPARSE_STATUS_SUCCESS;
}

static cusparseStatus_t coo_sort(cusparseHandle_t handle, int m, int n, int nnz,
                                 int *cooRows, int *cooCols, int *permutation,
                                 void *workspace, int by_column)
{
    (void)m;
    (void)n;
    if (nnz < 0 || !valid_coo_sort_workspace(nnz, cooRows, cooCols,
                                             permutation, workspace))
        return CUSPARSE_STATUS_INVALID_VALUE;
    cudaStream_t stream = NULL;
    cusparseStatus_t status = coo_sort_stream(handle, &stream);
    if (status != CUSPARSE_STATUS_SUCCESS || nnz <= 1)
        return status;

    CooSortKernelSet *kernels = NULL;
    status = prepare_coo_sort_kernel(&kernels);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;

    int *temporary_rows = (int *)workspace;
    int *temporary_cols = temporary_rows + nnz;
    int *temporary_permutation = temporary_cols + nnz;
    const int *source_rows = cooRows;
    const int *source_cols = cooCols;
    const int *source_permutation = permutation;
    bool source_is_original = true;

    for (uint64_t width = 1; width < (uint64_t)nnz; width *= 2) {
        nvk_cusparse_coosort_pass_params params = {
            .input_rows = source_rows,
            .input_cols = source_cols,
            .input_permutation = source_permutation,
            .output_rows = source_is_original ? temporary_rows : cooRows,
            .output_cols = source_is_original ? temporary_cols : cooCols,
            .output_permutation = permutation
                ? (source_is_original ? temporary_permutation : permutation)
                : NULL,
            .nnz = nnz,
            .run_width = (int32_t)width,
            .by_column = by_column,
            .has_permutation = permutation != NULL
        };
        status = launch_coo_sort_pass(kernels->merge_pass, (CUstream)stream, &params);
        if (status != CUSPARSE_STATUS_SUCCESS)
            return status;
        source_is_original = !source_is_original;
        if (source_is_original) {
            source_rows = cooRows;
            source_cols = cooCols;
            source_permutation = permutation;
        } else {
            source_rows = temporary_rows;
            source_cols = temporary_cols;
            source_permutation = permutation ? temporary_permutation : NULL;
        }
    }

    if (!source_is_original) {
        nvk_cusparse_coosort_pass_params copy_params = {
            .input_rows = source_rows,
            .input_cols = source_cols,
            .input_permutation = source_permutation,
            .output_rows = cooRows,
            .output_cols = cooCols,
            .output_permutation = permutation,
            .nnz = nnz,
            .run_width = 0,
            .by_column = by_column,
            .has_permutation = permutation != NULL
        };
        status = launch_coo_sort_pass(kernels->merge_pass, (CUstream)stream,
                                      &copy_params);
    }
    return status;
}

cusparseStatus_t CUSPARSEAPI cusparseXcoosortByRow(
    cusparseHandle_t handle, int m, int n, int nnz, int *cooRows,
    int *cooCols, int *P, void *pBuffer)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    return coo_sort(handle, m, n, nnz, cooRows, cooCols, P, pBuffer, 0);
}

cusparseStatus_t CUSPARSEAPI cusparseXcoosortByColumn(
    cusparseHandle_t handle, int m, int n, int nnz, int *cooRows,
    int *cooCols, int *P, void *pBuffer)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    return coo_sort(handle, m, n, nnz, cooRows, cooCols, P, pBuffer, 1);
}

static bool valid_csr_sort_inputs(int rows, int columns, int nnz,
                                  const int *row_offsets,
                                  const int *column_indices,
                                  size_t *row_bytes, size_t *column_bytes)
{
    if (!row_bytes || !column_bytes || rows < 0 || columns < 0 || nnz < 0 ||
        !row_offsets ||
        (nnz > 0 && (!column_indices || rows == 0 || columns == 0)))
        return false;

    uint64_t row_count = (uint64_t)(uint32_t)rows + 1u;
    if (!nvk_cusparse_device_span(row_offsets, row_count,
                                  sizeof(*row_offsets), row_bytes) ||
        !nvk_cusparse_device_span(column_indices, (uint64_t)(uint32_t)nnz,
                                  sizeof(*column_indices), column_bytes))
        return false;
    return !nvk_cusparse_overlaps(row_offsets, *row_bytes,
                                  column_indices, *column_bytes);
}

static bool valid_csr_sort_workspace(int rows, int columns, int nnz,
                                     const int *row_offsets,
                                     const int *column_indices,
                                     const int *permutation,
                                     const void *workspace)
{
    size_t row_bytes = 0, column_bytes = 0;
    if (!valid_csr_sort_inputs(rows, columns, nnz, row_offsets, column_indices,
                               &row_bytes, &column_bytes))
        return false;
    if (nnz <= 1)
        return true;
    if (!workspace || ((uintptr_t)workspace & 127u) != 0)
        return false;

    const uint64_t elements = (uint64_t)(uint32_t)nnz;
    size_t permutation_bytes = 0, workspace_bytes = 0;
    if ((permutation && !nvk_cusparse_device_span(
                            permutation, elements, sizeof(*permutation),
                            &permutation_bytes)) ||
        !nvk_cusparse_device_span(workspace, elements,
                                  CSR_SORT_BUFFER_BYTES_PER_ENTRY,
                                  &workspace_bytes))
        return false;

    return !nvk_cusparse_overlaps(row_offsets, row_bytes,
                                  permutation, permutation_bytes) &&
           !nvk_cusparse_overlaps(column_indices, column_bytes,
                                  permutation, permutation_bytes) &&
           !nvk_cusparse_overlaps(workspace, workspace_bytes,
                                  row_offsets, row_bytes) &&
           !nvk_cusparse_overlaps(workspace, workspace_bytes,
                                  column_indices, column_bytes) &&
           !nvk_cusparse_overlaps(workspace, workspace_bytes,
                                  permutation, permutation_bytes);
}

static cusparseStatus_t launch_csr_sort_pass(
    CUfunction function, CUstream stream,
    const nvk_cusparse_csrsort_pass_params *params)
{
    uint64_t blocks64 = ((uint64_t)(uint32_t)params->nnz + COO_SORT_THREADS - 1) /
                        COO_SORT_THREADS;
    void *arguments[] = {(void *)params};
    return sort_status_from_driver(cuLaunchKernel(function, (unsigned int)blocks64,
        1, 1, COO_SORT_THREADS, 1, 1, 0, stream, arguments, NULL));
}

cusparseStatus_t CUSPARSEAPI cusparseXcsrsort_bufferSizeExt(
    cusparseHandle_t handle, int m, int n, int nnz, const int *csrRowPtr,
    const int *csrColInd, size_t *pBufferSizeInBytes)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    size_t row_bytes = 0, column_bytes = 0;
    if (!pBufferSizeInBytes ||
        !valid_csr_sort_inputs(m, n, nnz, csrRowPtr, csrColInd,
                               &row_bytes, &column_bytes))
        return CUSPARSE_STATUS_INVALID_VALUE;

    cudaStream_t stream = NULL;
    cusparseStatus_t status = coo_sort_stream(handle, &stream);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (nnz <= 1) {
        *pBufferSizeInBytes = 0;
        return CUSPARSE_STATUS_SUCCESS;
    }

    size_t entries = (size_t)nnz;
    if (entries > (SIZE_MAX - 127u) / CSR_SORT_BUFFER_BYTES_PER_ENTRY)
        return CUSPARSE_STATUS_INVALID_VALUE;
    size_t needed = entries * CSR_SORT_BUFFER_BYTES_PER_ENTRY;
    *pBufferSizeInBytes = (needed + 127u) & ~(size_t)127u;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseXcsrsort(
    cusparseHandle_t handle, int m, int n, int nnz,
    const cusparseMatDescr_t descrA, const int *csrRowPtr,
    int *csrColInd, int *P, void *pBuffer)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!descrA ||
        !valid_csr_sort_workspace(m, n, nnz, csrRowPtr, csrColInd, P, pBuffer))
        return CUSPARSE_STATUS_INVALID_VALUE;

    cusparseIndexBase_t index_base = cusparseGetMatIndexBase(descrA);
    if (index_base != CUSPARSE_INDEX_BASE_ZERO &&
        index_base != CUSPARSE_INDEX_BASE_ONE)
        return CUSPARSE_STATUS_INVALID_VALUE;

    cudaStream_t stream = NULL;
    cusparseStatus_t status = coo_sort_stream(handle, &stream);
    if (status != CUSPARSE_STATUS_SUCCESS || nnz <= 1)
        return status;

    CooSortKernelSet *kernels = NULL;
    status = prepare_csr_sort_kernel(&kernels);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;

    int *temporary_columns = (int *)pBuffer;
    int *temporary_permutation = temporary_columns + nnz;
    const int *source_columns = csrColInd;
    const int *source_permutation = P;
    bool source_is_original = true;

    for (uint64_t width = 1; width < (uint64_t)nnz; width *= 2u) {
        nvk_cusparse_csrsort_pass_params params = {
            .row_offsets = csrRowPtr,
            .input_columns = source_columns,
            .input_permutation = source_permutation,
            .output_columns = source_is_original ? temporary_columns : csrColInd,
            .output_permutation = P
                ? (source_is_original ? temporary_permutation : P)
                : NULL,
            .rows = m,
            .nnz = nnz,
            .run_width = (int32_t)width,
            .index_base = (int32_t)index_base,
            .has_permutation = P != NULL
        };
        status = launch_csr_sort_pass(kernels->csr_merge_pass,
                                      (CUstream)stream, &params);
        if (status != CUSPARSE_STATUS_SUCCESS)
            return status;
        source_is_original = !source_is_original;
        if (source_is_original) {
            source_columns = csrColInd;
            source_permutation = P;
        } else {
            source_columns = temporary_columns;
            source_permutation = P ? temporary_permutation : NULL;
        }
    }

    if (!source_is_original) {
        nvk_cusparse_csrsort_pass_params copy_params = {
            .row_offsets = csrRowPtr,
            .input_columns = source_columns,
            .input_permutation = source_permutation,
            .output_columns = csrColInd,
            .output_permutation = P,
            .rows = m,
            .nnz = nnz,
            .run_width = 0,
            .index_base = (int32_t)index_base,
            .has_permutation = P != NULL
        };
        status = launch_csr_sort_pass(kernels->csr_merge_pass,
                                      (CUstream)stream, &copy_params);
    }
    return status;
}
