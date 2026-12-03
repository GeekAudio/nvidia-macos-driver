#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cusparse_internal.h"
#include "kernels/cusparse/sddmm_abi.h"

#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    nvk_cusparse_sddmm_params parameters;
    cusparsePointerMode_t pointer_mode;
    double alpha, beta;
} SddmmCall;

static size_t sddmm_scalar_size(cudaDataType type)
{
    if (type == CUDA_R_32F)
        return sizeof(float);
    if (type == CUDA_R_64F)
        return sizeof(double);
    return 0;
}

static size_t sddmm_index_size(cusparseIndexType_t type)
{
    if (type == CUSPARSE_INDEX_32I)
        return sizeof(int32_t);
    if (type == CUSPARSE_INDEX_64I)
        return sizeof(int64_t);
    return 0;
}

static bool sddmm_storage_count(int64_t rows, int64_t columns, int64_t ld,
                                cusparseOrder_t order, uint64_t *count)
{
    if (rows < 0 || columns < 0 || ld < 0 ||
        (order != CUSPARSE_ORDER_ROW && order != CUSPARSE_ORDER_COL))
        return false;
    const uint64_t major = (uint64_t)(order == CUSPARSE_ORDER_ROW ? rows : columns);
    const uint64_t stride = (uint64_t)ld;
    if (major && stride > UINT64_MAX / major)
        return false;
    *count = major * stride;
    return *count <= SIZE_MAX;
}

static bool sddmm_read_host_scalar(const void *pointer, cudaDataType type,
                                   double *value)
{
    union { float narrow; double wide; } storage;
    mach_vm_size_t copied = 0;
    const size_t width = sddmm_scalar_size(type);
    if (!pointer || !width ||
        mach_vm_read_overwrite(mach_task_self(),
            (mach_vm_address_t)(uintptr_t)pointer, width,
            (mach_vm_address_t)(uintptr_t)&storage, &copied) != KERN_SUCCESS ||
        copied != width)
        return false;
    *value = type == CUDA_R_32F ? (double)storage.narrow : storage.wide;
    return true;
}

static bool sddmm_operation_valid(cusparseOperation_t operation)
{
    return operation == CUSPARSE_OPERATION_NON_TRANSPOSE ||
           operation == CUSPARSE_OPERATION_TRANSPOSE ||
           operation == CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE;
}

static cusparseStatus_t sddmm_validate(cusparseHandle_t handle,
    cusparseOperation_t op_a, cusparseOperation_t op_b,
    const void *alpha, cusparseConstDnMatDescr_t a_candidate,
    cusparseConstDnMatDescr_t b_candidate, const void *beta,
    cusparseSpMatDescr_t c_candidate, cudaDataType compute,
    cusparseSDDMMAlg_t algorithm, SddmmCall *call)
{
    if (!call || !alpha || !beta || !a_candidate || !b_candidate || !c_candidate ||
        !sddmm_operation_valid(op_a) || !sddmm_operation_valid(op_b))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (algorithm != CUSPARSE_SDDMM_ALG_DEFAULT ||
        (compute != CUDA_R_32F && compute != CUDA_R_64F))
        return CUSPARSE_STATUS_NOT_SUPPORTED;

    cudaStream_t stream = NULL;
    cusparseStatus_t status = cusparseGetStream(handle, &stream);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    status = cusparseGetPointerMode(handle, &call->pointer_mode);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    (void)stream;

    int64_t a_rows = 0, a_columns = 0, a_ld = 0;
    int64_t b_rows = 0, b_columns = 0, b_ld = 0;
    const void *a_values = NULL, *b_values = NULL;
    cudaDataType a_type, b_type;
    cusparseOrder_t a_order, b_order;
    status = cusparseConstDnMatGet(a_candidate, &a_rows, &a_columns, &a_ld,
                                   &a_values, &a_type, &a_order);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    status = cusparseConstDnMatGet(b_candidate, &b_rows, &b_columns, &b_ld,
                                   &b_values, &b_type, &b_order);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    int a_batch = 0, b_batch = 0;
    int64_t a_batch_stride = 0, b_batch_stride = 0;
    status = cusparseDnMatGetStridedBatch(a_candidate, &a_batch, &a_batch_stride);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    status = cusparseDnMatGetStridedBatch(b_candidate, &b_batch, &b_batch_stride);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    (void)a_batch_stride;
    (void)b_batch_stride;
    if (a_batch != 1 || b_batch != 1)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (a_type != compute || b_type != compute)
        return CUSPARSE_STATUS_NOT_SUPPORTED;

    cusparseFormat_t format;
    status = cusparseSpMatGetFormat(c_candidate, &format);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (format != CUSPARSE_FORMAT_CSR && format != CUSPARSE_FORMAT_COO)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    int c_batch = 0;
    status = cusparseSpMatGetStridedBatch(c_candidate, &c_batch);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (c_batch != 1)
        return CUSPARSE_STATUS_NOT_SUPPORTED;

    int64_t c_rows = 0, c_columns = 0, nnz = 0;
    void *c_offsets = NULL, *c_row_indices = NULL, *c_column_indices = NULL;
    void *c_values = NULL;
    cusparseIndexType_t offset_type = CUSPARSE_INDEX_32I;
    cusparseIndexType_t index_type = CUSPARSE_INDEX_32I;
    cusparseIndexBase_t base = CUSPARSE_INDEX_BASE_ZERO;
    cudaDataType c_type;
    if (format == CUSPARSE_FORMAT_CSR) {
        status = cusparseCsrGet(c_candidate, &c_rows, &c_columns, &nnz,
            &c_offsets, &c_column_indices, &c_values, &offset_type, &index_type,
            &base, &c_type);
    } else {
        status = cusparseCooGet(c_candidate, &c_rows, &c_columns, &nnz,
            &c_row_indices, &c_column_indices, &c_values, &index_type,
            &base, &c_type);
        offset_type = index_type;
    }
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (c_type != compute)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    const size_t index_width = sddmm_index_size(index_type);
    const size_t offset_width = sddmm_index_size(offset_type);
    const size_t value_width = sddmm_scalar_size(compute);
    if (!index_width || !offset_width)
        return CUSPARSE_STATUS_NOT_SUPPORTED;

    const int64_t m = op_a == CUSPARSE_OPERATION_NON_TRANSPOSE ? a_rows : a_columns;
    const int64_t k_a = op_a == CUSPARSE_OPERATION_NON_TRANSPOSE ? a_columns : a_rows;
    const int64_t k_b = op_b == CUSPARSE_OPERATION_NON_TRANSPOSE ? b_rows : b_columns;
    const int64_t n = op_b == CUSPARSE_OPERATION_NON_TRANSPOSE ? b_columns : b_rows;
    if (c_rows != m || c_columns != n || k_a != k_b)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (a_ld < (a_order == CUSPARSE_ORDER_ROW ? a_columns : a_rows) ||
        b_ld < (b_order == CUSPARSE_ORDER_ROW ? b_columns : b_rows) ||
        a_rows < 0 || a_columns < 0 || b_rows < 0 || b_columns < 0 ||
        c_rows < 0 || c_columns < 0 || nnz < 0 ||
        (base != CUSPARSE_INDEX_BASE_ZERO && base != CUSPARSE_INDEX_BASE_ONE))
        return CUSPARSE_STATUS_INVALID_VALUE;

    uint64_t a_count = 0, b_count = 0;
    if (!sddmm_storage_count(a_rows, a_columns, a_ld, a_order, &a_count) ||
        !sddmm_storage_count(b_rows, b_columns, b_ld, b_order, &b_count))
        return CUSPARSE_STATUS_INVALID_VALUE;
    size_t a_bytes = 0, b_bytes = 0, c_values_bytes = 0, c_indices_bytes = 0;
    size_t c_rows_bytes = 0, c_offsets_bytes = 0;
    if (!nvk_cusparse_device_span(a_values, a_count, value_width, &a_bytes) ||
        !nvk_cusparse_device_span(b_values, b_count, value_width, &b_bytes) ||
        !nvk_cusparse_device_span(c_values, (uint64_t)nnz, value_width, &c_values_bytes) ||
        !nvk_cusparse_device_span(c_column_indices, (uint64_t)nnz, index_width, &c_indices_bytes) ||
        (format == CUSPARSE_FORMAT_COO &&
         !nvk_cusparse_device_span(c_row_indices, (uint64_t)nnz, index_width, &c_rows_bytes)) ||
        (format == CUSPARSE_FORMAT_CSR &&
         !nvk_cusparse_device_span(c_offsets, (uint64_t)c_rows + 1u,
                             offset_width, &c_offsets_bytes)))
        return CUSPARSE_STATUS_INVALID_VALUE;

    call->alpha = 0.0;
    call->beta = 0.0;
    if (call->pointer_mode == CUSPARSE_POINTER_MODE_HOST) {
        if (!sddmm_read_host_scalar(alpha, compute, &call->alpha) ||
            !sddmm_read_host_scalar(beta, compute, &call->beta))
            return CUSPARSE_STATUS_INVALID_VALUE;
    } else {
        size_t alpha_bytes = 0, beta_bytes = 0;
        if (!nvk_cusparse_device_span(alpha, 1, value_width, &alpha_bytes) ||
            !nvk_cusparse_device_span(beta, 1, value_width, &beta_bytes) ||
            nvk_cusparse_overlaps(alpha, alpha_bytes, c_values, c_values_bytes) ||
            nvk_cusparse_overlaps(beta, beta_bytes, c_values, c_values_bytes))
            return CUSPARSE_STATUS_INVALID_VALUE;
    }
    if (nvk_cusparse_overlaps(c_values, c_values_bytes, a_values, a_bytes) ||
        nvk_cusparse_overlaps(c_values, c_values_bytes, b_values, b_bytes) ||
        nvk_cusparse_overlaps(c_values, c_values_bytes, c_column_indices, c_indices_bytes) ||
        nvk_cusparse_overlaps(c_values, c_values_bytes, c_row_indices, c_rows_bytes) ||
        nvk_cusparse_overlaps(c_values, c_values_bytes, c_offsets, c_offsets_bytes))
        return CUSPARSE_STATUS_INVALID_VALUE;

    memset(&call->parameters, 0, sizeof(call->parameters));
    nvk_cusparse_sddmm_params *p = &call->parameters;
    p->a = (uintptr_t)a_values;
    p->b = (uintptr_t)b_values;
    p->c_offsets = (uintptr_t)c_offsets;
    p->c_rows = (uintptr_t)c_row_indices;
    p->c_columns = (uintptr_t)c_column_indices;
    p->c_values = (uintptr_t)c_values;
    p->rows = (uint64_t)m;
    p->columns = (uint64_t)n;
    p->shared = (uint64_t)k_a;
    p->nonzeros = (uint64_t)nnz;
    p->a_row_stride = a_order == CUSPARSE_ORDER_ROW ? (uint64_t)a_ld : 1;
    p->a_column_stride = a_order == CUSPARSE_ORDER_ROW ? 1 : (uint64_t)a_ld;
    p->b_row_stride = b_order == CUSPARSE_ORDER_ROW ? (uint64_t)b_ld : 1;
    p->b_column_stride = b_order == CUSPARSE_ORDER_ROW ? 1 : (uint64_t)b_ld;
    p->alpha = call->alpha;
    p->beta = call->beta;
    p->c_is_coo = format == CUSPARSE_FORMAT_COO;
    p->a_transpose = op_a != CUSPARSE_OPERATION_NON_TRANSPOSE;
    p->b_transpose = op_b != CUSPARSE_OPERATION_NON_TRANSPOSE;
    p->offsets_64 = offset_type == CUSPARSE_INDEX_64I;
    p->indices_64 = index_type == CUSPARSE_INDEX_64I;
    p->index_base = (uint32_t)base;
    p->device_scalars = call->pointer_mode == CUSPARSE_POINTER_MODE_DEVICE;
    p->use_fp64 = compute == CUDA_R_64F;
    if (p->device_scalars) {
        p->alpha_device = (uintptr_t)alpha;
        p->beta_device = (uintptr_t)beta;
    }
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSDDMM_bufferSize(
    cusparseHandle_t handle, cusparseOperation_t op_a, cusparseOperation_t op_b,
    const void *alpha, cusparseConstDnMatDescr_t a, cusparseConstDnMatDescr_t b,
    const void *beta, cusparseSpMatDescr_t c, cudaDataType compute,
    cusparseSDDMMAlg_t algorithm, size_t *bytes)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!bytes)
        return CUSPARSE_STATUS_INVALID_VALUE;
    SddmmCall call;
    cusparseStatus_t status = sddmm_validate(handle, op_a, op_b, alpha, a, b,
        beta, c, compute, algorithm, &call);
    if (status == CUSPARSE_STATUS_SUCCESS)
        *bytes = 0;
    return status;
}

cusparseStatus_t CUSPARSEAPI cusparseSDDMM_preprocess(
    cusparseHandle_t handle, cusparseOperation_t op_a, cusparseOperation_t op_b,
    const void *alpha, cusparseConstDnMatDescr_t a, cusparseConstDnMatDescr_t b,
    const void *beta, cusparseSpMatDescr_t c, cudaDataType compute,
    cusparseSDDMMAlg_t algorithm, void *workspace)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    (void)workspace;
    SddmmCall call;
    return sddmm_validate(handle, op_a, op_b, alpha, a, b, beta, c,
                           compute, algorithm, &call);
}

cusparseStatus_t CUSPARSEAPI cusparseSDDMM(
    cusparseHandle_t handle, cusparseOperation_t op_a, cusparseOperation_t op_b,
    const void *alpha, cusparseConstDnMatDescr_t a, cusparseConstDnMatDescr_t b,
    const void *beta, cusparseSpMatDescr_t c, cudaDataType compute,
    cusparseSDDMMAlg_t algorithm, void *workspace)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    (void)workspace;
    SddmmCall call;
    cusparseStatus_t status = sddmm_validate(handle, op_a, op_b, alpha, a, b,
        beta, c, compute, algorithm, &call);
    if (status != CUSPARSE_STATUS_SUCCESS || !call.parameters.nonzeros)
        return status;
    return nvk_cusparse_sddmm_launch(handle, &call.parameters,
                                     call.parameters.nonzeros);
}
