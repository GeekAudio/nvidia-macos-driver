#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cusparse_internal.h"

#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    cusparseSpSVDescr_t solve;
    cusparseConstDnVecDescr_t x;
    cusparseDnVecDescr_t y;
} SpSMRhs;

typedef struct {
    cusparseHandle_t handle;
    cusparseConstSpMatDescr_t matrix_a;
    cusparseConstDnMatDescr_t matrix_b;
    cusparseDnMatDescr_t matrix_c;
    cusparseOperation_t op_a, op_b;
    cudaDataType compute_type;
    cusparseSpSMAlg_t algorithm;
    int64_t rows, rhs_count, nnz;
    int64_t a_columns, b_rows, b_columns, b_ld, c_rows, c_columns, c_ld;
    const void *a_offsets, *a_indices, *a_values, *b_values;
    void *c_values;
    cusparseIndexType_t offset_type, index_type;
    cusparseIndexBase_t base;
    cusparseFillMode_t fill_mode;
    cusparseDiagType_t diagonal_type;
    cusparseOrder_t b_order, c_order;
} SpSMSignature;

struct cusparseSpSMDescr {
    CUcontext context;
    unsigned long long context_id;
    bool analyzed;
    SpSMSignature signature;
    void *workspace;
    SpSMRhs *right_hand_sides;
    size_t right_hand_side_count;
    struct cusparseSpSMDescr *next;
};

typedef struct {
    SpSMSignature signature;
    cudaStream_t stream;
    double host_alpha;
    bool device_alpha;
    size_t a_offsets_bytes, a_indices_bytes, a_values_bytes;
    size_t b_values_bytes, c_values_bytes;
    size_t b_row_bytes, b_column_bytes, c_row_bytes, c_column_bytes;
    size_t b_scratch_bytes, c_scratch_bytes;
} SpSMCall;

static cusparseSpSMDescr_t spsm_descriptors;

static cusparseStatus_t spsm_require_owner(void)
{
    const CUresult result = nvkCuRequireContextThread();
    if (result == CUDA_SUCCESS)
        return CUSPARSE_STATUS_SUCCESS;
    if (result == CUDA_ERROR_OUT_OF_MEMORY)
        return CUSPARSE_STATUS_ALLOC_FAILED;
    if (result == CUDA_ERROR_NOT_SUPPORTED)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    return CUSPARSE_STATUS_NOT_INITIALIZED;
}

static size_t spsm_scalar_size(cudaDataType type)
{
    if (type == CUDA_R_32F)
        return sizeof(float);
    if (type == CUDA_R_64F)
        return sizeof(double);
    return 0;
}

static size_t spsm_index_size(cusparseIndexType_t type)
{
    if (type == CUSPARSE_INDEX_32I)
        return sizeof(int32_t);
    if (type == CUSPARSE_INDEX_64I)
        return sizeof(int64_t);
    return 0;
}

static bool spsm_dense_count(int64_t rows, int64_t columns, int64_t ld,
                             cusparseOrder_t order, uint64_t *count)
{
    if (rows < 0 || columns < 0 || ld < 0 ||
        (order != CUSPARSE_ORDER_ROW && order != CUSPARSE_ORDER_COL))
        return false;
    if (!rows || !columns) {
        *count = 0;
        return true;
    }
    const uint64_t major = (uint64_t)(order == CUSPARSE_ORDER_ROW ? rows : columns);
    const uint64_t minor = (uint64_t)(order == CUSPARSE_ORDER_ROW ? columns : rows);
    if (major > 1 && (uint64_t)ld > (UINT64_MAX - minor) / (major - 1))
        return false;
    *count = (major - 1) * (uint64_t)ld + minor;
    return *count <= SIZE_MAX;
}

static bool spsm_read_host_scalar(const void *pointer, cudaDataType type,
                                  double *value)
{
    union { float narrow; double wide; } storage;
    mach_vm_size_t copied = 0;
    const size_t width = spsm_scalar_size(type);
    if (!pointer || !width ||
        mach_vm_read_overwrite(mach_task_self(),
            (mach_vm_address_t)(uintptr_t)pointer, width,
            (mach_vm_address_t)(uintptr_t)&storage, &copied) != KERN_SUCCESS ||
        copied != width)
        return false;
    *value = type == CUDA_R_32F ? (double)storage.narrow : storage.wide;
    return true;
}

static bool spsm_operation_valid(cusparseOperation_t operation)
{
    return operation == CUSPARSE_OPERATION_NON_TRANSPOSE ||
           operation == CUSPARSE_OPERATION_TRANSPOSE ||
           operation == CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE;
}

static cusparseSpSMDescr_t *spsm_find_link(cusparseSpSMDescr_t candidate)
{
    cusparseSpSMDescr_t *link = &spsm_descriptors;
    while (*link && *link != candidate)
        link = &(*link)->next;
    return link;
}

static bool spsm_descriptor_context(cusparseSpSMDescr_t descriptor)
{
    if (spsm_require_owner() != CUSPARSE_STATUS_SUCCESS)
        return false;
    cusparseSpSMDescr_t *link = spsm_find_link(descriptor);
    if (!*link)
        return false;
    CUcontext current = NULL;
    unsigned long long id = 0;
    return cuCtxGetCurrent(&current) == CUDA_SUCCESS &&
           current == descriptor->context &&
           cuCtxGetId(current, &id) == CUDA_SUCCESS &&
           id == descriptor->context_id;
}

static void spsm_release_rhs(SpSMRhs *rhs, size_t count)
{
    if (!rhs)
        return;
    for (size_t i = 0; i < count; ++i) {
        if (rhs[i].solve)
            (void)cusparseSpSV_destroyDescr(rhs[i].solve);
        if (rhs[i].x)
            (void)cusparseDestroyDnVec(rhs[i].x);
        if (rhs[i].y)
            (void)cusparseDestroyDnVec(rhs[i].y);
    }
    free(rhs);
}

static cusparseStatus_t spsm_validate(cusparseHandle_t handle,
    cusparseOperation_t op_a, cusparseOperation_t op_b, const void *alpha,
    cusparseConstSpMatDescr_t matrix_a_candidate,
    cusparseConstDnMatDescr_t matrix_b_candidate,
    cusparseDnMatDescr_t matrix_c_candidate, cudaDataType compute_type,
    cusparseSpSMAlg_t algorithm, SpSMCall *call)
{
    if (!call || !alpha || !matrix_a_candidate || !matrix_b_candidate ||
        !matrix_c_candidate || !spsm_operation_valid(op_a) ||
        !spsm_operation_valid(op_b))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (algorithm != CUSPARSE_SPSM_ALG_DEFAULT ||
        (compute_type != CUDA_R_32F && compute_type != CUDA_R_64F))
        return CUSPARSE_STATUS_NOT_SUPPORTED;

    cudaStream_t stream = NULL;
    cusparsePointerMode_t pointer_mode;
    cusparseStatus_t status = cusparseGetStream(handle, &stream);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    status = cusparseGetPointerMode(handle, &pointer_mode);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    cusparseFormat_t format;
    status = cusparseSpMatGetFormat(matrix_a_candidate, &format);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (format != CUSPARSE_FORMAT_CSR)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    int a_batch = 0;
    status = cusparseSpMatGetStridedBatch(matrix_a_candidate, &a_batch);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (a_batch != 1)
        return CUSPARSE_STATUS_NOT_SUPPORTED;

    int64_t a_rows = 0, a_columns = 0, nnz = 0;
    const void *a_offsets = NULL, *a_indices = NULL, *a_values = NULL;
    cusparseIndexType_t offset_type, index_type;
    cusparseIndexBase_t base;
    cudaDataType a_type;
    status = cusparseConstCsrGet(matrix_a_candidate, &a_rows, &a_columns, &nnz,
        &a_offsets, &a_indices, &a_values, &offset_type, &index_type, &base,
        &a_type);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (a_rows != a_columns)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (a_type != compute_type)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (a_rows < 0 || nnz < 0 ||
        (base != CUSPARSE_INDEX_BASE_ZERO && base != CUSPARSE_INDEX_BASE_ONE))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (!spsm_index_size(offset_type) || !spsm_index_size(index_type))
        return CUSPARSE_STATUS_NOT_SUPPORTED;

    int64_t b_rows = 0, b_columns = 0, b_ld = 0;
    const void *b_values = NULL;
    cudaDataType b_type;
    cusparseOrder_t b_order;
    status = cusparseConstDnMatGet(matrix_b_candidate, &b_rows, &b_columns,
                                   &b_ld, &b_values, &b_type, &b_order);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    int b_batch = 0;
    int64_t b_batch_stride = 0;
    status = cusparseDnMatGetStridedBatch(matrix_b_candidate, &b_batch,
                                          &b_batch_stride);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    (void)b_batch_stride;
    if (b_batch != 1)
        return CUSPARSE_STATUS_NOT_SUPPORTED;

    int64_t c_rows = 0, c_columns = 0, c_ld = 0;
    void *c_values = NULL;
    cudaDataType c_type;
    cusparseOrder_t c_order;
    status = cusparseDnMatGet(matrix_c_candidate, &c_rows, &c_columns,
                              &c_ld, &c_values, &c_type, &c_order);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    int c_batch = 0;
    int64_t c_batch_stride = 0;
    status = cusparseDnMatGetStridedBatch(matrix_c_candidate, &c_batch,
                                          &c_batch_stride);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    (void)c_batch_stride;
    if (c_batch != 1)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (b_type != compute_type || c_type != compute_type)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (b_rows < 0 || b_columns < 0 || c_rows < 0 || c_columns < 0 ||
        b_ld < 0 || c_ld < 0)
        return CUSPARSE_STATUS_INVALID_VALUE;

    const bool trans_b = op_b != CUSPARSE_OPERATION_NON_TRANSPOSE;
    const int64_t rhs_count = trans_b ? b_rows : b_columns;
    if ((!trans_b && b_rows != a_rows) ||
        (trans_b && b_columns != a_rows) ||
        c_rows != a_rows || c_columns != rhs_count)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (b_ld < (b_order == CUSPARSE_ORDER_ROW ? b_columns : b_rows) ||
        c_ld < (c_order == CUSPARSE_ORDER_ROW ? c_columns : c_rows))
        return CUSPARSE_STATUS_INVALID_VALUE;

    cusparseFillMode_t fill_mode;
    cusparseDiagType_t diagonal_type;
    status = cusparseSpMatGetAttribute(matrix_a_candidate,
        CUSPARSE_SPMAT_FILL_MODE, &fill_mode, sizeof(fill_mode));
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    status = cusparseSpMatGetAttribute(matrix_a_candidate,
        CUSPARSE_SPMAT_DIAG_TYPE, &diagonal_type, sizeof(diagonal_type));
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;

    memset(call, 0, sizeof(*call));
    call->stream = stream;
    SpSMSignature *s = &call->signature;
    s->handle = handle;
    s->matrix_a = matrix_a_candidate;
    s->matrix_b = matrix_b_candidate;
    s->matrix_c = matrix_c_candidate;
    s->op_a = op_a;
    s->op_b = op_b;
    s->compute_type = compute_type;
    s->algorithm = algorithm;
    s->rows = a_rows;
    s->rhs_count = rhs_count;
    s->nnz = nnz;
    s->a_columns = a_columns;
    s->b_rows = b_rows;
    s->b_columns = b_columns;
    s->b_ld = b_ld;
    s->c_rows = c_rows;
    s->c_columns = c_columns;
    s->c_ld = c_ld;
    s->a_offsets = a_offsets;
    s->a_indices = a_indices;
    s->a_values = a_values;
    s->b_values = b_values;
    s->c_values = c_values;
    s->offset_type = offset_type;
    s->index_type = index_type;
    s->base = base;
    s->fill_mode = fill_mode;
    s->diagonal_type = diagonal_type;
    s->b_order = b_order;
    s->c_order = c_order;

    const size_t value_width = spsm_scalar_size(compute_type);
    if ((uint64_t)b_ld > SIZE_MAX / value_width || (uint64_t)c_ld > SIZE_MAX / value_width ||
        (uint64_t)a_rows > SIZE_MAX / value_width / 2)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    const bool b_contiguous = trans_b == (b_order == CUSPARSE_ORDER_ROW);
    const bool c_contiguous = c_order == CUSPARSE_ORDER_COL;
    call->b_row_bytes = b_contiguous ? value_width : (size_t)b_ld * value_width;
    call->b_column_bytes = b_contiguous ? (size_t)b_ld * value_width : value_width;
    call->c_row_bytes = c_contiguous ? value_width : (size_t)c_ld * value_width;
    call->c_column_bytes = c_contiguous ? (size_t)c_ld * value_width : value_width;
    if (rhs_count) {
        call->b_scratch_bytes = b_contiguous ? 0 : (size_t)a_rows * value_width;
        call->c_scratch_bytes = c_contiguous ? 0 : (size_t)a_rows * value_width;
    }
    const size_t offset_width = spsm_index_size(offset_type);
    const size_t index_width = spsm_index_size(index_type);
    uint64_t b_count = 0, c_count = 0;
    if (!spsm_dense_count(b_rows, b_columns, b_ld, b_order, &b_count) ||
        !spsm_dense_count(c_rows, c_columns, c_ld, c_order, &c_count))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (!nvk_cusparse_device_span(a_offsets, (uint64_t)a_rows + 1,
            offset_width, &call->a_offsets_bytes) ||
        (nnz && (!nvk_cusparse_device_span(a_indices, (uint64_t)nnz,
                index_width, &call->a_indices_bytes) ||
            !nvk_cusparse_device_span(a_values, (uint64_t)nnz,
                value_width, &call->a_values_bytes))) ||
        !nvk_cusparse_device_span(b_values, b_count, value_width,
                                  &call->b_values_bytes) ||
        !nvk_cusparse_device_span(c_values, c_count, value_width,
                                  &call->c_values_bytes))
        return CUSPARSE_STATUS_INVALID_VALUE;

    const bool same_view = b_values == c_values &&
        call->b_row_bytes == call->c_row_bytes &&
        call->b_column_bytes == call->c_column_bytes;
    if (nvk_cusparse_overlaps(c_values, call->c_values_bytes,
                              a_offsets, call->a_offsets_bytes) ||
        nvk_cusparse_overlaps(c_values, call->c_values_bytes,
                              a_indices, call->a_indices_bytes) ||
        nvk_cusparse_overlaps(c_values, call->c_values_bytes,
                              a_values, call->a_values_bytes) ||
        (!same_view && nvk_cusparse_overlaps(c_values, call->c_values_bytes,
                                            b_values, call->b_values_bytes)))
        return CUSPARSE_STATUS_INVALID_VALUE;

    call->device_alpha = pointer_mode == CUSPARSE_POINTER_MODE_DEVICE;
    if (call->device_alpha) {
        size_t alpha_bytes = 0;
        if (!nvk_cusparse_device_span(alpha, 1, value_width, &alpha_bytes) ||
            nvk_cusparse_overlaps(alpha, alpha_bytes, c_values,
                                  call->c_values_bytes))
            return CUSPARSE_STATUS_INVALID_VALUE;
    } else if (!spsm_read_host_scalar(alpha, compute_type, &call->host_alpha)) {
        return CUSPARSE_STATUS_INVALID_VALUE;
    }
    return CUSPARSE_STATUS_SUCCESS;
}

static bool spsm_workspace_valid(const SpSMCall *call, const void *alpha,
                                 const void *workspace)
{
    const size_t required = call->b_scratch_bytes + call->c_scratch_bytes;
    if (!required)
        return true;
    const size_t width = spsm_scalar_size(call->signature.compute_type);
    size_t workspace_bytes;
    return nvk_cusparse_device_span(workspace, required / width, width, &workspace_bytes) &&
        !nvk_cusparse_overlaps(workspace, workspace_bytes,
                              call->signature.a_offsets, call->a_offsets_bytes) &&
        !nvk_cusparse_overlaps(workspace, workspace_bytes,
                              call->signature.a_indices, call->a_indices_bytes) &&
        !nvk_cusparse_overlaps(workspace, workspace_bytes,
                              call->signature.a_values, call->a_values_bytes) &&
        !nvk_cusparse_overlaps(workspace, workspace_bytes,
                              call->signature.b_values, call->b_values_bytes) &&
        !nvk_cusparse_overlaps(workspace, workspace_bytes,
                              call->signature.c_values, call->c_values_bytes) &&
        (!call->device_alpha ||
            !nvk_cusparse_overlaps(workspace, workspace_bytes, alpha, width));
}

static cusparseStatus_t spsm_copy_column(cudaStream_t stream, size_t rows,
    size_t width, CUdeviceptr from, size_t from_pitch, CUdeviceptr to,
    size_t to_pitch)
{
    CUDA_MEMCPY2D copy = {
        .srcMemoryType = CU_MEMORYTYPE_DEVICE, .srcDevice = from, .srcPitch = from_pitch,
        .dstMemoryType = CU_MEMORYTYPE_DEVICE, .dstDevice = to, .dstPitch = to_pitch,
        .WidthInBytes = width, .Height = rows
    };
    return cuMemcpy2DAsync_v2(&copy, (CUstream)stream) == CUDA_SUCCESS
        ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_EXECUTION_FAILED;
}

static bool spsm_signature_equal(const SpSMSignature *a,
                                 const SpSMSignature *b)
{
    return a->handle == b->handle && a->matrix_a == b->matrix_a &&
        a->matrix_b == b->matrix_b && a->matrix_c == b->matrix_c &&
        a->op_a == b->op_a && a->op_b == b->op_b &&
        a->compute_type == b->compute_type && a->algorithm == b->algorithm &&
        a->rows == b->rows && a->rhs_count == b->rhs_count && a->nnz == b->nnz &&
        a->a_columns == b->a_columns && a->b_rows == b->b_rows &&
        a->b_columns == b->b_columns && a->b_ld == b->b_ld &&
        a->c_rows == b->c_rows && a->c_columns == b->c_columns &&
        a->c_ld == b->c_ld && a->a_offsets == b->a_offsets &&
        a->a_indices == b->a_indices && a->a_values == b->a_values &&
        a->b_values == b->b_values && a->c_values == b->c_values &&
        a->offset_type == b->offset_type && a->index_type == b->index_type &&
        a->base == b->base && a->fill_mode == b->fill_mode &&
        a->diagonal_type == b->diagonal_type && a->b_order == b->b_order &&
        a->c_order == b->c_order;
}

static void spsm_store_signature(cusparseSpSMDescr_t descriptor,
                                 const SpSMCall *call)
{
    descriptor->signature = call->signature;
}

cusparseStatus_t CUSPARSEAPI cusparseSpSM_createDescr(cusparseSpSMDescr_t *out)
{
    if (!out)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *out = NULL;
    cusparseStatus_t owner_status = spsm_require_owner();
    if (owner_status != CUSPARSE_STATUS_SUCCESS)
        return owner_status;
    CUcontext context = NULL;
    unsigned long long context_id = 0;
    CUresult result = cuCtxGetCurrent(&context);
    if (result != CUDA_SUCCESS || !context)
        return CUSPARSE_STATUS_NOT_INITIALIZED;
    result = cuCtxGetId(context, &context_id);
    if (result != CUDA_SUCCESS)
        return CUSPARSE_STATUS_INTERNAL_ERROR;
    cusparseSpSMDescr_t descriptor = calloc(1, sizeof(*descriptor));
    if (!descriptor)
        return CUSPARSE_STATUS_ALLOC_FAILED;
    descriptor->context = context;
    descriptor->context_id = context_id;
    descriptor->next = spsm_descriptors;
    spsm_descriptors = descriptor;
    *out = descriptor;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSpSM_destroyDescr(
    cusparseSpSMDescr_t candidate)
{
    cusparseStatus_t owner_status = spsm_require_owner();
    if (owner_status != CUSPARSE_STATUS_SUCCESS)
        return owner_status;
    cusparseSpSMDescr_t *link = spsm_find_link(candidate);
    if (!*link || !spsm_descriptor_context(candidate))
        return CUSPARSE_STATUS_INVALID_VALUE;
    *link = candidate->next;
    spsm_release_rhs(candidate->right_hand_sides,
                     candidate->right_hand_side_count);
    free(candidate);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSpSM_bufferSize(
    cusparseHandle_t handle, cusparseOperation_t op_a, cusparseOperation_t op_b,
    const void *alpha, cusparseConstSpMatDescr_t matrix_a,
    cusparseConstDnMatDescr_t matrix_b, cusparseDnMatDescr_t matrix_c,
    cudaDataType compute_type, cusparseSpSMAlg_t algorithm,
    cusparseSpSMDescr_t descriptor, size_t *buffer_size)
{
    if (!buffer_size || !descriptor || !spsm_descriptor_context(descriptor))
        return CUSPARSE_STATUS_INVALID_VALUE;
    SpSMCall call;
    cusparseStatus_t status = spsm_validate(handle, op_a, op_b, alpha, matrix_a,
        matrix_b, matrix_c, compute_type, algorithm, &call);
    if (status == CUSPARSE_STATUS_SUCCESS)
        *buffer_size = call.b_scratch_bytes + call.c_scratch_bytes;
    return status;
}

cusparseStatus_t CUSPARSEAPI cusparseSpSM_analysis(
    cusparseHandle_t handle, cusparseOperation_t op_a, cusparseOperation_t op_b,
    const void *alpha, cusparseConstSpMatDescr_t matrix_a,
    cusparseConstDnMatDescr_t matrix_b, cusparseDnMatDescr_t matrix_c,
    cudaDataType compute_type, cusparseSpSMAlg_t algorithm,
    cusparseSpSMDescr_t descriptor, void *external_buffer)
{
    if (!descriptor || !spsm_descriptor_context(descriptor))
        return CUSPARSE_STATUS_INVALID_VALUE;
    SpSMCall call;
    cusparseStatus_t status = spsm_validate(handle, op_a, op_b, alpha, matrix_a,
        matrix_b, matrix_c, compute_type, algorithm, &call);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (!spsm_workspace_valid(&call, alpha, external_buffer))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if ((uint64_t)call.signature.rhs_count > SIZE_MAX / sizeof(SpSMRhs))
        return CUSPARSE_STATUS_INVALID_VALUE;

    const size_t rhs_count = (size_t)call.signature.rhs_count;
    SpSMRhs *rhs = rhs_count ? calloc(rhs_count, sizeof(*rhs)) : NULL;
    if (rhs_count && !rhs)
        return CUSPARSE_STATUS_ALLOC_FAILED;
    for (size_t i = 0; i < rhs_count; ++i) {
        const uintptr_t x_address = call.b_scratch_bytes ? (uintptr_t)external_buffer
            : (uintptr_t)call.signature.b_values + i * call.b_column_bytes;
        const uintptr_t y_address = call.c_scratch_bytes
            ? (uintptr_t)external_buffer + call.b_scratch_bytes
            : (uintptr_t)call.signature.c_values + i * call.c_column_bytes;
        status = cusparseCreateConstDnVec(&rhs[i].x,
            call.signature.rows, (const void *)x_address, compute_type);
        if (status != CUSPARSE_STATUS_SUCCESS)
            break;
        status = cusparseCreateDnVec(&rhs[i].y, call.signature.rows,
            (void *)y_address, compute_type);
        if (status != CUSPARSE_STATUS_SUCCESS)
            break;
        status = cusparseSpSV_createDescr(&rhs[i].solve);
        if (status != CUSPARSE_STATUS_SUCCESS)
            break;
        status = cusparseSpSV_analysis(handle, op_a, alpha, matrix_a, rhs[i].x,
            rhs[i].y, compute_type, CUSPARSE_SPSV_ALG_DEFAULT, rhs[i].solve, NULL);
        if (status != CUSPARSE_STATUS_SUCCESS)
            break;
    }
    if (status != CUSPARSE_STATUS_SUCCESS) {
        spsm_release_rhs(rhs, rhs_count);
        return status;
    }

    spsm_release_rhs(descriptor->right_hand_sides,
                     descriptor->right_hand_side_count);
    descriptor->right_hand_sides = rhs;
    descriptor->right_hand_side_count = rhs_count;
    descriptor->workspace = external_buffer;
    descriptor->analyzed = true;
    spsm_store_signature(descriptor, &call);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSpSM_solve(
    cusparseHandle_t handle, cusparseOperation_t op_a, cusparseOperation_t op_b,
    const void *alpha, cusparseConstSpMatDescr_t matrix_a,
    cusparseConstDnMatDescr_t matrix_b, cusparseDnMatDescr_t matrix_c,
    cudaDataType compute_type, cusparseSpSMAlg_t algorithm,
    cusparseSpSMDescr_t descriptor)
{
    if (!descriptor || !spsm_descriptor_context(descriptor) || !descriptor->analyzed)
        return CUSPARSE_STATUS_INVALID_VALUE;
    SpSMCall call;
    cusparseStatus_t status = spsm_validate(handle, op_a, op_b, alpha, matrix_a,
        matrix_b, matrix_c, compute_type, algorithm, &call);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (!spsm_signature_equal(&descriptor->signature, &call.signature) ||
        descriptor->right_hand_side_count != (size_t)call.signature.rhs_count)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (!spsm_workspace_valid(&call, alpha, descriptor->workspace))
        return CUSPARSE_STATUS_INVALID_VALUE;

    for (size_t i = 0; i < descriptor->right_hand_side_count; ++i) {
        size_t bytes = 0;
        status = cusparseSpSV_bufferSize(handle, op_a, alpha, matrix_a,
            descriptor->right_hand_sides[i].x, descriptor->right_hand_sides[i].y,
            compute_type, CUSPARSE_SPSV_ALG_DEFAULT,
            descriptor->right_hand_sides[i].solve, &bytes);
        if (status != CUSPARSE_STATUS_SUCCESS || bytes != 0)
            return status != CUSPARSE_STATUS_SUCCESS ? status
                : CUSPARSE_STATUS_INTERNAL_ERROR;
    }
    const size_t width = spsm_scalar_size(compute_type);
    const size_t rows = (size_t)call.signature.rows;
    const CUdeviceptr scratch = (uintptr_t)descriptor->workspace;
    for (size_t i = 0; i < descriptor->right_hand_side_count; ++i) {
        if (call.b_scratch_bytes) {
            const CUdeviceptr input = (uintptr_t)call.signature.b_values + i * call.b_column_bytes;
            status = spsm_copy_column(call.stream, rows, width, input, call.b_row_bytes,
                                      scratch, width);
            if (status != CUSPARSE_STATUS_SUCCESS)
                return status;
        }
        status = cusparseSpSV_solve(handle, op_a, alpha, matrix_a,
            descriptor->right_hand_sides[i].x, descriptor->right_hand_sides[i].y,
            compute_type, CUSPARSE_SPSV_ALG_DEFAULT,
            descriptor->right_hand_sides[i].solve);
        if (status != CUSPARSE_STATUS_SUCCESS)
            return status;
        if (call.c_scratch_bytes) {
            const CUdeviceptr output = (uintptr_t)call.signature.c_values + i * call.c_column_bytes;
            status = spsm_copy_column(call.stream, rows, width, scratch + call.b_scratch_bytes,
                                      width, output, call.c_row_bytes);
            if (status != CUSPARSE_STATUS_SUCCESS)
                return status;
        }
    }
    return CUSPARSE_STATUS_SUCCESS;
}
