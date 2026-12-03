#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cusparse_internal.h"

#include <dlfcn.h>
#include <limits.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { BSRMM_EXPANSION_THREADS = 256, BSRMM_VALUE_THREADS = 128 };

typedef struct BsrmmKernelSet {
    CUcontext context;
    unsigned long long context_id;
    CUmodule module;
    CUfunction validate_row_offsets;
    CUfunction row_offsets;
    CUfunction values_f32;
    CUfunction values_f64;
    struct BsrmmKernelSet *next;
} BsrmmKernelSet;

typedef struct {
    CUdeviceptr invalid_row_offsets;
    CUdeviceptr row_offsets;
    CUdeviceptr column_indices;
    CUdeviceptr values;
    CUdeviceptr workspace;
} BsrmmTemporary;

static pthread_mutex_t bsrmm_kernel_lock = PTHREAD_MUTEX_INITIALIZER;
static BsrmmKernelSet *bsrmm_kernel_sets;

static cusparseStatus_t bsrmm_from_driver(CUresult result)
{
    switch (result) {
    case CUDA_SUCCESS: return CUSPARSE_STATUS_SUCCESS;
    case CUDA_ERROR_OUT_OF_MEMORY: return CUSPARSE_STATUS_ALLOC_FAILED;
    case CUDA_ERROR_NOT_INITIALIZED:
    case CUDA_ERROR_DEINITIALIZED: return CUSPARSE_STATUS_NOT_INITIALIZED;
    case CUDA_ERROR_INVALID_VALUE:
    case CUDA_ERROR_INVALID_HANDLE:
    case CUDA_ERROR_INVALID_CONTEXT: return CUSPARSE_STATUS_INVALID_VALUE;
    case CUDA_ERROR_NOT_SUPPORTED:
    case CUDA_ERROR_NO_BINARY_FOR_GPU:
    case CUDA_ERROR_INVALID_IMAGE: return CUSPARSE_STATUS_NOT_SUPPORTED;
    default: return CUSPARSE_STATUS_EXECUTION_FAILED;
    }
}

static size_t bsrmm_scalar_width(cudaDataType type)
{
    return type == CUDA_R_32F ? sizeof(float) :
           type == CUDA_R_64F ? sizeof(double) : 0;
}

static bool bsrmm_mul_size(uint64_t left, uint64_t right, size_t *bytes)
{
    if (!bytes || (right && left > SIZE_MAX / right))
        return false;
    *bytes = (size_t)(left * right);
    return true;
}

static bool bsrmm_read_host_scalar(const void *pointer, size_t width)
{
    uint64_t value = 0;
    mach_vm_size_t copied = 0;
    return pointer && width <= sizeof(value) &&
        mach_vm_read_overwrite(mach_task_self(),
            (mach_vm_address_t)(uintptr_t)pointer, width,
            (mach_vm_address_t)(uintptr_t)&value, &copied) == KERN_SUCCESS &&
        copied == width;
}

static bool bsrmm_kernel_path(char path[PATH_MAX])
{
    const char *override = getenv("NVK_CUSPARSE_BSRMM_CUBIN");
    if (override && *override) {
        if (strlen(override) >= PATH_MAX || access(override, R_OK) != 0)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return true;
    }
    Dl_info info;
    if (!dladdr((const void *)(uintptr_t)cusparseSbsrmm, &info) || !info.dli_fname)
        return false;
    const char *slash = strrchr(info.dli_fname, '/');
    if (!slash || slash - info.dli_fname >= PATH_MAX)
        return false;
    const char *const prefixes[] = {"../kernels/cusparse", "kernels/cusparse"};
    for (size_t i = 0; i < sizeof(prefixes) / sizeof(prefixes[0]); ++i) {
        const int written = snprintf(path, PATH_MAX, "%.*s/%s/%s",
            (int)(slash - info.dli_fname), info.dli_fname, prefixes[i],
            "bsrmm_expand.sm_86.cubin");
        if (written > 0 && written < PATH_MAX && access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static cusparseStatus_t bsrmm_get_kernels(BsrmmKernelSet **out)
{
    CUcontext context = NULL;
    unsigned long long context_id = 0;
    CUresult result = cuCtxGetCurrent(&context);
    if (result != CUDA_SUCCESS || !context)
        return CUSPARSE_STATUS_NOT_INITIALIZED;
    result = cuCtxGetId(context, &context_id);
    if (result != CUDA_SUCCESS)
        return bsrmm_from_driver(result);

    pthread_mutex_lock(&bsrmm_kernel_lock);
    BsrmmKernelSet **link = &bsrmm_kernel_sets;
    while (*link) {
        BsrmmKernelSet *entry = *link;
        if (entry->context == context && entry->context_id == context_id) {
            *out = entry;
            pthread_mutex_unlock(&bsrmm_kernel_lock);
            return CUSPARSE_STATUS_SUCCESS;
        }
        unsigned long long live_id = 0;
        CUresult live = cuCtxGetId(entry->context, &live_id);
        if (live == CUDA_ERROR_INVALID_CONTEXT ||
            (live == CUDA_SUCCESS && live_id != entry->context_id)) {
            *link = entry->next;
            free(entry);
        } else {
            link = &entry->next;
        }
    }

    BsrmmKernelSet *set = calloc(1, sizeof(*set));
    if (!set) {
        pthread_mutex_unlock(&bsrmm_kernel_lock);
        return CUSPARSE_STATUS_ALLOC_FAILED;
    }
    char path[PATH_MAX];
    if (!bsrmm_kernel_path(path)) {
        free(set);
        pthread_mutex_unlock(&bsrmm_kernel_lock);
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    }
    result = cuModuleLoad(&set->module, path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&set->validate_row_offsets, set->module,
            "nvk_cusparse_bsrmm_validate_row_offsets");
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&set->row_offsets, set->module,
            "nvk_cusparse_bsrmm_expand_row_offsets");
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&set->values_f32, set->module,
            "nvk_cusparse_bsrmm_expand_values_f32");
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&set->values_f64, set->module,
            "nvk_cusparse_bsrmm_expand_values_f64");
    if (result != CUDA_SUCCESS) {
        if (set->module)
            (void)cuModuleUnload(set->module);
        free(set);
        pthread_mutex_unlock(&bsrmm_kernel_lock);
        return bsrmm_from_driver(result);
    }
    set->context = context;
    set->context_id = context_id;
    set->next = bsrmm_kernel_sets;
    bsrmm_kernel_sets = set;
    *out = set;
    pthread_mutex_unlock(&bsrmm_kernel_lock);
    return CUSPARSE_STATUS_SUCCESS;
}

static cusparseStatus_t bsrmm_allocate(CUdeviceptr *pointer, size_t bytes,
                                      CUstream stream)
{
    *pointer = 0;
    if (!bytes)
        return CUSPARSE_STATUS_SUCCESS;
    return bsrmm_from_driver(cuMemAllocAsync(pointer, bytes, stream));
}

static cusparseStatus_t bsrmm_release(BsrmmTemporary *temporary, CUstream stream)
{
    cusparseStatus_t status = CUSPARSE_STATUS_SUCCESS;
    CUdeviceptr *pointers[] = {&temporary->workspace, &temporary->values,
                               &temporary->column_indices, &temporary->row_offsets};
    for (size_t i = 0; i < sizeof(pointers) / sizeof(pointers[0]); ++i) {
        if (!*pointers[i])
            continue;
        const cusparseStatus_t current =
            bsrmm_from_driver(cuMemFreeAsync(*pointers[i], stream));
        if (status == CUSPARSE_STATUS_SUCCESS && current != CUSPARSE_STATUS_SUCCESS)
            status = current;
        *pointers[i] = 0;
    }
    if (temporary->invalid_row_offsets) {
        const cusparseStatus_t current = bsrmm_from_driver(
            cuMemFreeAsync(temporary->invalid_row_offsets, stream));
        if (status == CUSPARSE_STATUS_SUCCESS && current != CUSPARSE_STATUS_SUCCESS)
            status = current;
        temporary->invalid_row_offsets = 0;
    }
    return status;
}

static cusparseStatus_t bsrmm_run(cusparseHandle_t handle,
    cusparseDirection_t direction, cusparseOperation_t operation_a,
    cusparseOperation_t operation_b, int mb, int n, int kb, int nnzb,
    const void *alpha, const cusparseMatDescr_t matrix_a,
    const void *block_values, const int *row_offsets,
    const int *column_indices, int block_dim, const void *matrix_b,
    int leading_dimension_b, const void *beta, void *matrix_c,
    int leading_dimension_c, cudaDataType type)
{
    if (!matrix_a || !alpha || !beta || mb < 0 || n < 0 || kb < 0 ||
        nnzb < 0 || block_dim <= 0 || leading_dimension_b < 0 ||
        leading_dimension_c < 0 ||
        (direction != CUSPARSE_DIRECTION_ROW &&
         direction != CUSPARSE_DIRECTION_COLUMN) ||
        operation_a < CUSPARSE_OPERATION_NON_TRANSPOSE ||
        operation_a > CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE ||
        operation_b < CUSPARSE_OPERATION_NON_TRANSPOSE ||
        operation_b > CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (type != CUDA_R_32F && type != CUDA_R_64F)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (block_dim == 1)
        return CUSPARSE_STATUS_NOT_SUPPORTED;

    const size_t width = bsrmm_scalar_width(type);
    cudaStream_t stream = NULL;
    cusparsePointerMode_t pointer_mode;
    cusparseStatus_t status = cusparseGetStream(handle, &stream);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    status = cusparseGetPointerMode(handle, &pointer_mode);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;

    cusparseIndexBase_t base;
    status = nvk_cusparse_legacy_general_base(matrix_a, &base);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;

    const uint64_t m = (uint64_t)mb * (uint64_t)block_dim;
    const uint64_t k = (uint64_t)kb * (uint64_t)block_dim;
    if (m > INT32_MAX || k > INT32_MAX ||
        ((!mb || !kb) && nnzb != 0) ||
        (uint64_t)nnzb > (uint64_t)INT32_MAX - (uint64_t)base)
        return CUSPARSE_STATUS_INVALID_VALUE;
    const bool transpose_a = operation_a != CUSPARSE_OPERATION_NON_TRANSPOSE;
    const bool transpose_b = operation_b != CUSPARSE_OPERATION_NON_TRANSPOSE;
    const uint64_t output_rows = transpose_a ? k : m;
    const uint64_t inner = transpose_a ? m : k;
    const uint64_t b_rows = transpose_b ? (uint64_t)n : inner;
    const uint64_t b_columns = transpose_b ? inner : (uint64_t)n;
    if (leading_dimension_b < (int)(b_rows ? b_rows : 1) ||
        leading_dimension_c < (int)(output_rows ? output_rows : 1))
        return CUSPARSE_STATUS_INVALID_VALUE;

    const uint64_t block_area = (uint64_t)block_dim * (uint64_t)block_dim;
    if (nnzb && (uint64_t)nnzb > UINT64_MAX / block_area)
        return CUSPARSE_STATUS_INVALID_VALUE;
    const uint64_t scalar_nnz = (uint64_t)nnzb * block_area;
    if (scalar_nnz > (uint64_t)INT64_MAX - (uint64_t)base || m == UINT64_MAX)
        return CUSPARSE_STATUS_INVALID_VALUE;

    size_t row_offset_bytes = 0, column_index_bytes = 0, value_bytes = 0;
    size_t b_count = 0, c_count = 0, b_bytes = 0, c_bytes = 0;
    if (!bsrmm_mul_size(m + 1, sizeof(int64_t), &row_offset_bytes) ||
        !bsrmm_mul_size(scalar_nnz, sizeof(int64_t), &column_index_bytes) ||
        !bsrmm_mul_size(scalar_nnz, width, &value_bytes) ||
        !bsrmm_mul_size((uint64_t)leading_dimension_b, b_columns, &b_count) ||
        !bsrmm_mul_size(b_count, width, &b_bytes) ||
        !bsrmm_mul_size((uint64_t)leading_dimension_c, (uint64_t)n, &c_count) ||
        !bsrmm_mul_size(c_count, width, &c_bytes))
        return CUSPARSE_STATUS_INVALID_VALUE;

    size_t ignored = 0;
    if (!nvk_cusparse_device_span(row_offsets, (uint64_t)mb + 1,
                           sizeof(int32_t), &ignored) ||
        (nnzb && (!nvk_cusparse_device_span(column_indices, (uint64_t)nnzb,
                                     sizeof(int32_t), &ignored) ||
                  !nvk_cusparse_device_span(block_values, scalar_nnz, width, &ignored))) ||
        !nvk_cusparse_device_span(matrix_b, b_count, width, &ignored) ||
        !nvk_cusparse_device_span(matrix_c, c_count, width, &ignored))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (nvk_cusparse_overlaps(matrix_c, c_bytes, matrix_b, b_bytes))
        return CUSPARSE_STATUS_INVALID_VALUE;

    if (pointer_mode == CUSPARSE_POINTER_MODE_DEVICE) {
        size_t alpha_bytes = 0, beta_bytes = 0;
        if (!nvk_cusparse_device_span(alpha, 1, width, &alpha_bytes) ||
            !nvk_cusparse_device_span(beta, 1, width, &beta_bytes) ||
            nvk_cusparse_overlaps(alpha, alpha_bytes, matrix_c, c_bytes) ||
            nvk_cusparse_overlaps(beta, beta_bytes, matrix_c, c_bytes))
            return CUSPARSE_STATUS_INVALID_VALUE;
    } else if (pointer_mode == CUSPARSE_POINTER_MODE_HOST) {
        if (!bsrmm_read_host_scalar(alpha, width) ||
            !bsrmm_read_host_scalar(beta, width))
            return CUSPARSE_STATUS_INVALID_VALUE;
    } else {
        return CUSPARSE_STATUS_INVALID_VALUE;
    }

    BsrmmKernelSet *kernels = NULL;
    status = bsrmm_get_kernels(&kernels);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;

    BsrmmTemporary temporary = {0};
    const CUstream driver_stream = (CUstream)stream;
    status = bsrmm_allocate(&temporary.invalid_row_offsets,
                            sizeof(uint32_t), driver_stream);
    if (status != CUSPARSE_STATUS_SUCCESS)
        goto cleanup;
    status = bsrmm_allocate(&temporary.row_offsets, row_offset_bytes, driver_stream);
    if (status != CUSPARSE_STATUS_SUCCESS)
        goto cleanup;
    status = bsrmm_allocate(&temporary.column_indices, column_index_bytes,
                            driver_stream);
    if (status != CUSPARSE_STATUS_SUCCESS)
        goto cleanup;
    status = bsrmm_allocate(&temporary.values, value_bytes, driver_stream);
    if (status != CUSPARSE_STATUS_SUCCESS)
        goto cleanup;

    CUresult driver_result = cuMemsetD8Async(temporary.invalid_row_offsets, 0,
        sizeof(uint32_t), driver_stream);
    if (driver_result != CUDA_SUCCESS) {
        status = bsrmm_from_driver(driver_result);
        goto cleanup;
    }

    const uint32_t block_rows = (uint32_t)mb;
    const uint32_t block_columns = (uint32_t)kb;
    const uint32_t block_size = (uint32_t)block_dim;
    const uint32_t block_nnz = (uint32_t)nnzb;
    const uint32_t base_value = (uint32_t)base;
    const uint32_t validation_grid = (uint32_t)(((uint64_t)block_rows + 1 +
        BSRMM_EXPANSION_THREADS - 1) / BSRMM_EXPANSION_THREADS);
    const uint32_t row_grid = (uint32_t)((m + 1 + BSRMM_EXPANSION_THREADS - 1) /
                                         BSRMM_EXPANSION_THREADS);
    CUdeviceptr input_row_offsets = (uintptr_t)row_offsets;
    void *validation_parameters[] = {&input_row_offsets,
        &temporary.invalid_row_offsets, (void *)&block_rows,
        (void *)&base_value, (void *)&block_nnz};
    driver_result = cuLaunchKernel(kernels->validate_row_offsets,
        validation_grid, 1, 1,
        BSRMM_EXPANSION_THREADS, 1, 1, 0, driver_stream,
        validation_parameters, NULL);
    if (driver_result != CUDA_SUCCESS) {
        status = bsrmm_from_driver(driver_result);
        goto cleanup;
    }

    void *row_parameters[] = {&input_row_offsets, &temporary.row_offsets,
        &temporary.invalid_row_offsets, (void *)&block_rows,
        (void *)&block_size, (void *)&base_value, (void *)&block_nnz};
    driver_result = cuLaunchKernel(kernels->row_offsets,
        row_grid, 1, 1, BSRMM_EXPANSION_THREADS, 1, 1, 0,
        driver_stream, row_parameters, NULL);
    if (driver_result != CUDA_SUCCESS) {
        status = bsrmm_from_driver(driver_result);
        goto cleanup;
    }

    if (nnzb) {
        if (block_rows > UINT32_MAX / BSRMM_VALUE_THREADS) {
            status = CUSPARSE_STATUS_INVALID_VALUE;
            goto cleanup;
        }
        CUdeviceptr input_column_indices = (uintptr_t)column_indices;
        CUdeviceptr input_values = (uintptr_t)block_values;
        CUfunction expansion = type == CUDA_R_64F
            ? kernels->values_f64 : kernels->values_f32;
        uint32_t direction_value = direction == CUSPARSE_DIRECTION_ROW ? 0u : 1u;
        void *value_parameters[] = {&input_row_offsets, &input_column_indices,
            &input_values, &temporary.row_offsets, &temporary.invalid_row_offsets,
            &temporary.column_indices, &temporary.values, (void *)&block_rows,
            (void *)&block_columns, (void *)&block_size, (void *)&block_nnz,
            (void *)&base_value, (void *)&direction_value};
        driver_result = cuLaunchKernel(expansion, block_rows, 1, 1,
            BSRMM_VALUE_THREADS, 1, 1, 0, driver_stream, value_parameters, NULL);
        if (driver_result != CUDA_SUCCESS) {
            status = bsrmm_from_driver(driver_result);
            goto cleanup;
        }
    }

    cusparseSpMatDescr_t csr = NULL;
    cusparseConstDnMatDescr_t dense_b = NULL;
    cusparseDnMatDescr_t dense_c = NULL;
    status = cusparseCreateCsr(&csr, (int64_t)m, (int64_t)k,
        (int64_t)scalar_nnz, (void *)(uintptr_t)temporary.row_offsets,
        (void *)(uintptr_t)temporary.column_indices,
        (void *)(uintptr_t)temporary.values, CUSPARSE_INDEX_64I,
        CUSPARSE_INDEX_64I, base, type);
    if (status != CUSPARSE_STATUS_SUCCESS)
        goto descriptors_cleanup;
    status = cusparseCreateConstDnMat(&dense_b, (int64_t)b_rows,
        (int64_t)b_columns, leading_dimension_b, matrix_b, type,
        CUSPARSE_ORDER_COL);
    if (status != CUSPARSE_STATUS_SUCCESS)
        goto descriptors_cleanup;
    status = cusparseCreateDnMat(&dense_c, (int64_t)output_rows, n,
        leading_dimension_c, matrix_c, type, CUSPARSE_ORDER_COL);
    if (status != CUSPARSE_STATUS_SUCCESS)
        goto descriptors_cleanup;

    size_t workspace_bytes = 0;
    status = cusparseSpMM_bufferSize(handle, operation_a, operation_b, alpha,
        csr, dense_b, beta, dense_c, type, CUSPARSE_SPMM_ALG_DEFAULT,
        &workspace_bytes);
    if (status != CUSPARSE_STATUS_SUCCESS)
        goto descriptors_cleanup;
    if (workspace_bytes) {
        status = bsrmm_allocate(&temporary.workspace, workspace_bytes,
                                driver_stream);
        if (status != CUSPARSE_STATUS_SUCCESS)
            goto descriptors_cleanup;
    }
    status = cusparseSpMM(handle, operation_a, operation_b, alpha, csr,
        dense_b, beta, dense_c, type, CUSPARSE_SPMM_ALG_DEFAULT,
        temporary.workspace ? (void *)(uintptr_t)temporary.workspace : NULL);

descriptors_cleanup:
    if (dense_c) {
        const cusparseStatus_t current = cusparseDestroyDnMat(dense_c);
        if (status == CUSPARSE_STATUS_SUCCESS && current != CUSPARSE_STATUS_SUCCESS)
            status = current;
    }
    if (dense_b) {
        const cusparseStatus_t current = cusparseDestroyDnMat(dense_b);
        if (status == CUSPARSE_STATUS_SUCCESS && current != CUSPARSE_STATUS_SUCCESS)
            status = current;
    }
    if (csr) {
        const cusparseStatus_t current = cusparseDestroySpMat(csr);
        if (status == CUSPARSE_STATUS_SUCCESS && current != CUSPARSE_STATUS_SUCCESS)
            status = current;
    }

cleanup:
    {
        const cusparseStatus_t released = bsrmm_release(&temporary, driver_stream);
        if (status == CUSPARSE_STATUS_SUCCESS && released != CUSPARSE_STATUS_SUCCESS)
            status = released;
    }
    return status;
}

cusparseStatus_t CUSPARSEAPI cusparseSbsrmm(cusparseHandle_t handle,
    cusparseDirection_t direction, cusparseOperation_t operation_a,
    cusparseOperation_t operation_b, int mb, int n, int kb, int nnzb,
    const float *alpha, const cusparseMatDescr_t matrix_a,
    const float *block_values, const int *row_offsets,
    const int *column_indices, int block_dim, const float *matrix_b,
    int leading_dimension_b, const float *beta, float *matrix_c,
    int leading_dimension_c)
{
    return bsrmm_run(handle, direction, operation_a, operation_b, mb, n, kb,
        nnzb, alpha, matrix_a, block_values, row_offsets, column_indices,
        block_dim, matrix_b, leading_dimension_b, beta, matrix_c,
        leading_dimension_c, CUDA_R_32F);
}

cusparseStatus_t CUSPARSEAPI cusparseDbsrmm(cusparseHandle_t handle,
    cusparseDirection_t direction, cusparseOperation_t operation_a,
    cusparseOperation_t operation_b, int mb, int n, int kb, int nnzb,
    const double *alpha, const cusparseMatDescr_t matrix_a,
    const double *block_values, const int *row_offsets,
    const int *column_indices, int block_dim, const double *matrix_b,
    int leading_dimension_b, const double *beta, double *matrix_c,
    int leading_dimension_c)
{
    return bsrmm_run(handle, direction, operation_a, operation_b, mb, n, kb,
        nnzb, alpha, matrix_a, block_values, row_offsets, column_indices,
        block_dim, matrix_b, leading_dimension_b, beta, matrix_c,
        leading_dimension_c, CUDA_R_64F);
}
