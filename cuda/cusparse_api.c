#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cusparse_internal.h"
#include "kernels/cusparse/spmv_abi.h"
#include "kernels/cusparse/spmm_abi.h"
#include "kernels/cusparse/coo_abi.h"
#include "kernels/cusparse/spsv_abi.h"
#include "kernels/cusparse/spgemm_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { SPMV_KERNEL, SPMM_KERNEL, SPMV_COO_KERNEL, SPMM_COO_KERNEL,
       SPSV_HOST_KERNEL, SPSV_DEVICE_KERNEL, SPGEMM_KERNEL, SDDMM_KERNEL,
       SPARSE_KERNEL_COUNT };
enum { SPARSE_MAX_BATCHES = 65535 };

typedef struct {
    CUmodule module;
    CUfunction function;
} SparseKernel;

struct cusparseContext {
    CUcontext context;
    unsigned long long context_id;
    SparseKernel kernels[SPARSE_KERNEL_COUNT];
    cudaStream_t stream;
    cusparsePointerMode_t pointer_mode;
    struct cusparseContext *next;
};

struct cusparseSpMatDescr {
    int64_t rows, columns, nnz;
    int batch_count;
    int64_t offset_batch_stride, data_batch_stride;
    const void *offsets, *indices, *values;
    cusparseIndexType_t offset_type, index_type;
    cusparseIndexBase_t base;
    cusparseFormat_t format;
    cudaDataType type;
    bool read_only;
    cusparseFillMode_t fill_mode;
    cusparseDiagType_t diagonal_type;
    struct cusparseSpMatDescr *next;
};

struct cusparseDnVecDescr {
    int64_t size;
    const void *values;
    cudaDataType type;
    bool read_only;
    struct cusparseDnVecDescr *next;
};

struct cusparseDnMatDescr {
    int64_t rows, columns, ld, batch_stride;
    const void *values;
    cudaDataType type;
    cusparseOrder_t order;
    int batch_count;
    bool read_only;
    struct cusparseDnMatDescr *next;
};

struct cusparseSpSVDescr {
    CUcontext context;
    unsigned long long context_id;
    bool analyzed;
    cusparseHandle_t handle;
    cusparseSpMatDescr_t matrix;
    cusparseDnVecDescr_t x, y;
    cusparseOperation_t operation;
    cudaDataType compute_type;
    cusparseSpSVAlg_t algorithm;
    const void *analysis_offsets, *analysis_indices, *analysis_values;
    const void *solve_values;
    bool values_updated;
    int64_t rows, nnz;
    cusparseIndexType_t offset_type, index_type;
    cusparseIndexBase_t base;
    cusparseFillMode_t fill_mode;
    cusparseDiagType_t diagonal_type;
    struct cusparseSpSVDescr *next;
};

struct cusparseSpGEMMDescr {
    CUcontext context;
    unsigned long long context_id;
    cusparseHandle_t handle;
    bool estimated;
    bool work_query;
    bool analyzed;
    bool compute_query;
    bool computed;
    bool copied;
    bool device_scalars;
    cusparseConstSpMatDescr_t matrix_a, matrix_b;
    cusparseSpMatDescr_t matrix_c;
    cusparseOperation_t operation_a, operation_b;
    cusparseSpGEMMAlg_t algorithm;
    cudaDataType compute_type;
    double alpha, beta;
    const void *alpha_device, *beta_device;
    int64_t a_rows, a_columns, a_nnz;
    int64_t b_rows, b_columns, b_nnz;
    int64_t c_input_nnz, result_nnz, num_products;
    const void *a_offsets, *a_indices, *a_values;
    const void *b_offsets, *b_indices, *b_values;
    const void *c_input_offsets, *c_input_indices, *c_input_values;
    cusparseIndexType_t a_offset_type, a_index_type;
    cusparseIndexType_t b_offset_type, b_index_type;
    cusparseIndexType_t c_offset_type, c_index_type;
    cusparseIndexBase_t a_base, b_base, c_base;
    cudaDataType value_type;
    CUdeviceptr marker, row_counts, state;
    CUdeviceptr result_offsets, result_indices, result_values;
    size_t marker_bytes, row_counts_bytes, result_offsets_bytes;
    size_t result_indices_bytes, result_values_bytes;
    const void *workspace1, *workspace2;
    size_t workspace1_size, workspace2_size;
    size_t result_offsets_offset, result_indices_offset, result_values_offset;
    struct cusparseSpGEMMDescr *next;
};

static cusparseHandle_t handles;
static cusparseSpMatDescr_t matrices;
static cusparseDnVecDescr_t vectors;
static cusparseDnMatDescr_t dense_matrices;
static cusparseSpSVDescr_t spsv_descriptors;
static cusparseSpGEMMDescr_t spgemm_descriptors;

static void spgemm_release_buffers(cusparseSpGEMMDescr_t descriptor);

static cusparseStatus_t from_driver(CUresult result)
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

#define FIND_LINK(link, head, candidate) \
    for (link = &(head); *link && *link != (candidate); link = &(*link)->next) { }

static cusparseStatus_t validate_handle(cusparseHandle_t candidate)
{
    cusparseHandle_t *link;
    FIND_LINK(link, handles, candidate);
    if (!*link)
        return CUSPARSE_STATUS_NOT_INITIALIZED;
    CUcontext context = NULL;
    unsigned long long id = 0;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context != candidate->context ||
        cuCtxGetId(context, &id) != CUDA_SUCCESS || id != candidate->context_id)
        return CUSPARSE_STATUS_NOT_INITIALIZED;
    return CUSPARSE_STATUS_SUCCESS;
}

static cusparseSpMatDescr_t matrix_record(cusparseConstSpMatDescr_t candidate)
{
    cusparseSpMatDescr_t *link;
    FIND_LINK(link, matrices, candidate);
    return *link;
}

static cusparseDnVecDescr_t vector_record(cusparseConstDnVecDescr_t candidate)
{
    cusparseDnVecDescr_t *link;
    FIND_LINK(link, vectors, candidate);
    return *link;
}

static cusparseDnMatDescr_t dense_record(cusparseConstDnMatDescr_t candidate)
{
    cusparseDnMatDescr_t *link;
    FIND_LINK(link, dense_matrices, candidate);
    return *link;
}

static size_t scalar_size(cudaDataType type)
{
    if (type == CUDA_R_32F)
        return sizeof(float);
    if (type == CUDA_R_64F)
        return sizeof(double);
    return 0;
}

static size_t index_size(cusparseIndexType_t type)
{
    if (type == CUSPARSE_INDEX_32I)
        return sizeof(int32_t);
    if (type == CUSPARSE_INDEX_64I)
        return sizeof(int64_t);
    return 0;
}

cusparseStatus_t CUSPARSEAPI cusparseCreate(cusparseHandle_t *out)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!out)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *out = NULL;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess)
        return CUSPARSE_STATUS_NOT_INITIALIZED;
    CUcontext context = NULL;
    CUresult result = cuCtxGetCurrent(&context);
    if (result != CUDA_SUCCESS || !context)
        return CUSPARSE_STATUS_NOT_INITIALIZED;
    unsigned long long id = 0;
    result = cuCtxGetId(context, &id);
    if (result != CUDA_SUCCESS)
        return from_driver(result);
    cusparseHandle_t handle = calloc(1, sizeof(*handle));
    if (!handle)
        return CUSPARSE_STATUS_ALLOC_FAILED;
    handle->context = context;
    handle->context_id = id;
    handle->next = handles;
    handles = handle;
    *out = handle;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseDestroy(cusparseHandle_t candidate)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseHandle_t *link;
    FIND_LINK(link, handles, candidate);
    if (!*link)
        return CUSPARSE_STATUS_NOT_INITIALIZED;
    unsigned long long id = 0;
    CUresult result = cuCtxGetId(candidate->context, &id);
    if (result == CUDA_SUCCESS && id == candidate->context_id) {
        cusparseStatus_t status = validate_handle(candidate);
        if (status != CUSPARSE_STATUS_SUCCESS)
            return status;
        for (size_t i = 0; i < SPARSE_KERNEL_COUNT; ++i) {
            if (!candidate->kernels[i].module)
                continue;
            result = cuModuleUnload(candidate->kernels[i].module);
            if (result != CUDA_SUCCESS)
                return from_driver(result);
            candidate->kernels[i] = (SparseKernel){0};
        }
    } else if (result != CUDA_SUCCESS && result != CUDA_ERROR_INVALID_CONTEXT) {
        return from_driver(result);
    }
    for (cusparseSpSVDescr_t descriptor = spsv_descriptors; descriptor;
         descriptor = descriptor->next) {
        if (descriptor->handle == candidate) {
            descriptor->analyzed = false;
            descriptor->handle = NULL;
            descriptor->values_updated = false;
        }
    }
    for (cusparseSpGEMMDescr_t descriptor = spgemm_descriptors; descriptor;
         descriptor = descriptor->next) {
        if (descriptor->handle == candidate) {
            spgemm_release_buffers(descriptor);
            descriptor->handle = NULL;
            descriptor->estimated = false;
            descriptor->work_query = false;
            descriptor->analyzed = false;
            descriptor->compute_query = false;
            descriptor->computed = false;
            descriptor->copied = false;
        }
    }
    *link = candidate->next;
    free(candidate);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseGetVersion(cusparseHandle_t handle, int *version)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!version)
        return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseStatus_t status = validate_handle(handle);
    if (status == CUSPARSE_STATUS_SUCCESS)
        *version = CUSPARSE_VERSION;
    return status;
}

cusparseStatus_t CUSPARSEAPI cusparseGetProperty(libraryPropertyType property, int *value)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!value)
        return CUSPARSE_STATUS_INVALID_VALUE;
    switch (property) {
    case MAJOR_VERSION: *value = CUSPARSE_VER_MAJOR; break;
    case MINOR_VERSION: *value = CUSPARSE_VER_MINOR; break;
    case PATCH_LEVEL: *value = CUSPARSE_VER_PATCH; break;
    default: return CUSPARSE_STATUS_INVALID_VALUE;
    }
    return CUSPARSE_STATUS_SUCCESS;
}

static const struct {
    const char *name;
    const char *description;
} errors[] = {
    {"CUSPARSE_STATUS_SUCCESS", "The operation completed successfully"},
    {"CUSPARSE_STATUS_NOT_INITIALIZED", "The cuSPARSE context is unavailable"},
    {"CUSPARSE_STATUS_ALLOC_FAILED", "Memory allocation failed"},
    {"CUSPARSE_STATUS_INVALID_VALUE", "Invalid cuSPARSE argument"},
    {"CUSPARSE_STATUS_ARCH_MISMATCH", "The GPU architecture is unsupported"},
    {"CUSPARSE_STATUS_MAPPING_ERROR", "GPU memory mapping failed"},
    {"CUSPARSE_STATUS_EXECUTION_FAILED", "The GPU operation failed"},
    {"CUSPARSE_STATUS_INTERNAL_ERROR", "An internal cuSPARSE error occurred"},
    {"CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED", "The sparse matrix type is unsupported"},
    {"CUSPARSE_STATUS_ZERO_PIVOT", "A zero pivot was encountered"},
    {"CUSPARSE_STATUS_NOT_SUPPORTED", "The cuSPARSE configuration is unsupported"},
    {"CUSPARSE_STATUS_INSUFFICIENT_RESOURCES", "The operation exceeded available resources"}
};

const char *CUSPARSEAPI cusparseGetErrorName(cusparseStatus_t status)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    return (unsigned)status < sizeof(errors) / sizeof(errors[0]) ? errors[status].name
                                                                 : "CUSPARSE_STATUS_UNKNOWN";
}

const char *CUSPARSEAPI cusparseGetErrorString(cusparseStatus_t status)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    return (unsigned)status < sizeof(errors) / sizeof(errors[0]) ? errors[status].description
                                                                 : "Unknown cuSPARSE error";
}

cusparseStatus_t CUSPARSEAPI cusparseSetStream(cusparseHandle_t handle, cudaStream_t stream)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseStatus_t status = validate_handle(handle);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    unsigned int flags;
    CUresult result = cuStreamGetFlags((CUstream)stream, &flags);
    if (result == CUDA_SUCCESS)
        handle->stream = stream;
    return from_driver(result);
}

cusparseStatus_t CUSPARSEAPI cusparseGetStream(cusparseHandle_t handle, cudaStream_t *stream)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!stream)
        return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseStatus_t status = validate_handle(handle);
    if (status == CUSPARSE_STATUS_SUCCESS)
        *stream = handle->stream;
    return status;
}

cusparseStatus_t CUSPARSEAPI cusparseSetPointerMode(cusparseHandle_t handle,
                                                  cusparsePointerMode_t mode)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (mode != CUSPARSE_POINTER_MODE_HOST && mode != CUSPARSE_POINTER_MODE_DEVICE)
        return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseStatus_t status = validate_handle(handle);
    if (status == CUSPARSE_STATUS_SUCCESS)
        handle->pointer_mode = mode;
    return status;
}

cusparseStatus_t CUSPARSEAPI cusparseGetPointerMode(cusparseHandle_t handle,
                                                  cusparsePointerMode_t *mode)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!mode)
        return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseStatus_t status = validate_handle(handle);
    if (status == CUSPARSE_STATUS_SUCCESS)
        *mode = handle->pointer_mode;
    return status;
}

static cusparseStatus_t create_matrix(cusparseSpMatDescr_t *out,
    int64_t rows, int64_t columns, int64_t nnz, const void *offsets,
    const void *indices, const void *values, cusparseIndexType_t offset_type,
    cusparseIndexType_t index_type, cusparseIndexBase_t base, cudaDataType type,
    cusparseFormat_t format, bool read_only)
{
    if (rows < 0 || columns < 0 || nnz < 0 ||
        (nnz != 0 && (rows == 0 || columns == 0)) ||
        (base != CUSPARSE_INDEX_BASE_ZERO && base != CUSPARSE_INDEX_BASE_ONE))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (!scalar_size(type) || !index_size(offset_type) || !index_size(index_type))
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    uint64_t physical_columns = format == CUSPARSE_FORMAT_CSR ? (uint64_t)columns :
                                format == CUSPARSE_FORMAT_CSC ? (uint64_t)rows :
                                (uint64_t)(rows > columns ? rows : columns);
    if ((format != CUSPARSE_FORMAT_COO && offset_type == CUSPARSE_INDEX_32I &&
         (uint64_t)nnz + base > INT32_MAX) ||
        (index_type == CUSPARSE_INDEX_32I && physical_columns > (uint64_t)INT32_MAX + 1 - base) ||
        (format != CUSPARSE_FORMAT_COO && offset_type == CUSPARSE_INDEX_64I &&
         (uint64_t)nnz + base > INT64_MAX))
        return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseSpMatDescr_t matrix = calloc(1, sizeof(*matrix));
    if (!matrix)
        return CUSPARSE_STATUS_ALLOC_FAILED;
    *matrix = (struct cusparseSpMatDescr){
        .rows = rows, .columns = columns, .nnz = nnz, .batch_count = 1,
        .offsets = offsets, .indices = indices,
        .values = values, .offset_type = offset_type, .index_type = index_type,
        .base = base, .format = format, .type = type, .read_only = read_only,
        .fill_mode = CUSPARSE_FILL_MODE_LOWER,
        .diagonal_type = CUSPARSE_DIAG_TYPE_NON_UNIT, .next = matrices};
    matrices = matrix;
    *out = matrix;
    return CUSPARSE_STATUS_SUCCESS;
}

#define DEFINE_MATRIX_CREATOR(name, descriptor_type, qualifier, format, read_only) \
cusparseStatus_t CUSPARSEAPI name(descriptor_type *out, int64_t rows, \
    int64_t columns, int64_t nnz, qualifier void *offsets, qualifier void *indices, \
    qualifier void *values, cusparseIndexType_t offset_type, cusparseIndexType_t index_type, \
    cusparseIndexBase_t base, cudaDataType type) \
{ \
    NVK_CUSPARSE_LOCK_SCOPE; \
    if (!out) return CUSPARSE_STATUS_INVALID_VALUE; \
    cusparseSpMatDescr_t matrix = NULL; \
    cusparseStatus_t status = create_matrix(&matrix, rows, columns, nnz, offsets, indices, \
        values, offset_type, index_type, base, type, format, read_only); \
    *out = matrix; \
    return status; \
}

DEFINE_MATRIX_CREATOR(cusparseCreateCsr, cusparseSpMatDescr_t, , CUSPARSE_FORMAT_CSR, false)
DEFINE_MATRIX_CREATOR(cusparseCreateCsc, cusparseSpMatDescr_t, , CUSPARSE_FORMAT_CSC, false)
DEFINE_MATRIX_CREATOR(cusparseCreateConstCsr, cusparseConstSpMatDescr_t, const, CUSPARSE_FORMAT_CSR, true)
DEFINE_MATRIX_CREATOR(cusparseCreateConstCsc, cusparseConstSpMatDescr_t, const, CUSPARSE_FORMAT_CSC, true)

cusparseStatus_t CUSPARSEAPI cusparseCreateCoo(cusparseSpMatDescr_t *out,
    int64_t rows, int64_t columns, int64_t nnz, void *row_indices,
    void *column_indices, void *values, cusparseIndexType_t index_type,
    cusparseIndexBase_t base, cudaDataType type)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!out)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *out = NULL;
    return create_matrix(out, rows, columns, nnz, row_indices, column_indices, values,
        index_type, index_type, base, type, CUSPARSE_FORMAT_COO, false);
}

cusparseStatus_t CUSPARSEAPI cusparseCreateConstCoo(cusparseConstSpMatDescr_t *out,
    int64_t rows, int64_t columns, int64_t nnz, const void *row_indices,
    const void *column_indices, const void *values, cusparseIndexType_t index_type,
    cusparseIndexBase_t base, cudaDataType type)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!out)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *out = NULL;
    cusparseSpMatDescr_t matrix = NULL;
    cusparseStatus_t status = create_matrix(&matrix, rows, columns, nnz, row_indices,
        column_indices, values, index_type, index_type, base, type, CUSPARSE_FORMAT_COO, true);
    *out = matrix;
    return status;
}

cusparseStatus_t CUSPARSEAPI cusparseDestroySpMat(cusparseConstSpMatDescr_t matrix)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseSpMatDescr_t *link;
    FIND_LINK(link, matrices, matrix);
    if (!*link)
        return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseSpMatDescr_t removed = *link;
    *link = removed->next;
    free(removed);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSpMatGetSize(cusparseConstSpMatDescr_t candidate,
    int64_t *rows, int64_t *columns, int64_t *nnz)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseSpMatDescr_t matrix = matrix_record(candidate);
    if (!matrix || !rows || !columns || !nnz)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *rows = matrix->rows;
    *columns = matrix->columns;
    *nnz = matrix->nnz;
    return CUSPARSE_STATUS_SUCCESS;
}

#define DEFINE_MATRIX_GETTER(name, output_type, member) \
cusparseStatus_t CUSPARSEAPI name(cusparseConstSpMatDescr_t candidate, output_type *out) \
{ \
    NVK_CUSPARSE_LOCK_SCOPE; \
    cusparseSpMatDescr_t matrix = matrix_record(candidate); \
    if (!matrix || !out) return CUSPARSE_STATUS_INVALID_VALUE; \
    *out = matrix->member; \
    return CUSPARSE_STATUS_SUCCESS; \
}

DEFINE_MATRIX_GETTER(cusparseSpMatGetFormat, cusparseFormat_t, format)
DEFINE_MATRIX_GETTER(cusparseSpMatGetIndexBase, cusparseIndexBase_t, base)
DEFINE_MATRIX_GETTER(cusparseConstSpMatGetValues, const void *, values)

cusparseStatus_t CUSPARSEAPI cusparseSpMatGetValues(cusparseSpMatDescr_t candidate, void **values)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseSpMatDescr_t matrix = matrix_record(candidate);
    if (!matrix || matrix->read_only || !values)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *values = (void *)matrix->values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSpMatSetValues(cusparseSpMatDescr_t candidate, void *values)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseSpMatDescr_t matrix = matrix_record(candidate);
    if (!matrix || matrix->read_only || (!values && matrix->nnz != 0))
        return CUSPARSE_STATUS_INVALID_VALUE;
    matrix->values = values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSpMatGetAttribute(
    cusparseConstSpMatDescr_t candidate, cusparseSpMatAttribute_t attribute,
    void *data, size_t data_size)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseSpMatDescr_t matrix = matrix_record(candidate);
    if (!matrix || !data)
        return CUSPARSE_STATUS_INVALID_VALUE;
    switch (attribute) {
    case CUSPARSE_SPMAT_FILL_MODE:
        if (data_size != sizeof(matrix->fill_mode))
            return CUSPARSE_STATUS_INVALID_VALUE;
        memcpy(data, &matrix->fill_mode, sizeof(matrix->fill_mode));
        return CUSPARSE_STATUS_SUCCESS;
    case CUSPARSE_SPMAT_DIAG_TYPE:
        if (data_size != sizeof(matrix->diagonal_type))
            return CUSPARSE_STATUS_INVALID_VALUE;
        memcpy(data, &matrix->diagonal_type, sizeof(matrix->diagonal_type));
        return CUSPARSE_STATUS_SUCCESS;
    default:
        return CUSPARSE_STATUS_INVALID_VALUE;
    }
}

cusparseStatus_t CUSPARSEAPI cusparseSpMatSetAttribute(
    cusparseSpMatDescr_t candidate, cusparseSpMatAttribute_t attribute,
    void *data, size_t data_size)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseSpMatDescr_t matrix = matrix_record(candidate);
    if (!matrix || !data || matrix->read_only)
        return CUSPARSE_STATUS_INVALID_VALUE;
    switch (attribute) {
    case CUSPARSE_SPMAT_FILL_MODE: {
        if (data_size != sizeof(cusparseFillMode_t))
            return CUSPARSE_STATUS_INVALID_VALUE;
        cusparseFillMode_t value;
        memcpy(&value, data, sizeof(value));
        if (value != CUSPARSE_FILL_MODE_LOWER && value != CUSPARSE_FILL_MODE_UPPER)
            return CUSPARSE_STATUS_INVALID_VALUE;
        matrix->fill_mode = value;
        return CUSPARSE_STATUS_SUCCESS;
    }
    case CUSPARSE_SPMAT_DIAG_TYPE: {
        if (data_size != sizeof(cusparseDiagType_t))
            return CUSPARSE_STATUS_INVALID_VALUE;
        cusparseDiagType_t value;
        memcpy(&value, data, sizeof(value));
        if (value != CUSPARSE_DIAG_TYPE_NON_UNIT && value != CUSPARSE_DIAG_TYPE_UNIT)
            return CUSPARSE_STATUS_INVALID_VALUE;
        matrix->diagonal_type = value;
        return CUSPARSE_STATUS_SUCCESS;
    }
    default:
        return CUSPARSE_STATUS_INVALID_VALUE;
    }
}

static cusparseStatus_t set_matrix_pointers(cusparseSpMatDescr_t candidate,
    void *offsets, void *indices, void *values, cusparseFormat_t format)
{
    cusparseSpMatDescr_t matrix = matrix_record(candidate);
    if (!matrix || matrix->read_only || matrix->format != format ||
        !offsets || (matrix->nnz && (!indices || !values)))
        return CUSPARSE_STATUS_INVALID_VALUE;
    matrix->offsets = offsets;
    matrix->indices = indices;
    matrix->values = values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseCsrSetPointers(cusparseSpMatDescr_t matrix,
    void *offsets, void *indices, void *values)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    return set_matrix_pointers(matrix, offsets, indices, values, CUSPARSE_FORMAT_CSR);
}

cusparseStatus_t CUSPARSEAPI cusparseCscSetPointers(cusparseSpMatDescr_t matrix,
    void *offsets, void *indices, void *values)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    return set_matrix_pointers(matrix, offsets, indices, values, CUSPARSE_FORMAT_CSC);
}

#define DEFINE_COMPRESSED_GETTER(name, descriptor_type, qualifier, expected_format, mutable) \
cusparseStatus_t CUSPARSEAPI name(descriptor_type candidate, int64_t *rows, \
    int64_t *columns, int64_t *nnz, qualifier void **offsets, qualifier void **indices, \
    qualifier void **values, cusparseIndexType_t *offset_type, cusparseIndexType_t *index_type, \
    cusparseIndexBase_t *base, cudaDataType *type) \
{ \
    NVK_CUSPARSE_LOCK_SCOPE; \
    cusparseSpMatDescr_t matrix = matrix_record(candidate); \
    if (!matrix || (mutable && matrix->read_only) || matrix->format != expected_format || \
        !rows || !columns || !nnz || !offsets || !indices || !values || !offset_type || \
        !index_type || !base || !type) \
        return CUSPARSE_STATUS_INVALID_VALUE; \
    *rows = matrix->rows; \
    *columns = matrix->columns; \
    *nnz = matrix->nnz; \
    *offsets = (qualifier void *)matrix->offsets; \
    *indices = (qualifier void *)matrix->indices; \
    *values = (qualifier void *)matrix->values; \
    *offset_type = matrix->offset_type; \
    *index_type = matrix->index_type; \
    *base = matrix->base; \
    *type = matrix->type; \
    return CUSPARSE_STATUS_SUCCESS; \
}

DEFINE_COMPRESSED_GETTER(cusparseCsrGet, cusparseSpMatDescr_t, , CUSPARSE_FORMAT_CSR, true)
DEFINE_COMPRESSED_GETTER(cusparseCscGet, cusparseSpMatDescr_t, , CUSPARSE_FORMAT_CSC, true)
DEFINE_COMPRESSED_GETTER(cusparseConstCsrGet, cusparseConstSpMatDescr_t, const, CUSPARSE_FORMAT_CSR, false)
DEFINE_COMPRESSED_GETTER(cusparseConstCscGet, cusparseConstSpMatDescr_t, const, CUSPARSE_FORMAT_CSC, false)

#define DEFINE_COO_GETTER(name, descriptor_type, qualifier, mutable) \
cusparseStatus_t CUSPARSEAPI name(descriptor_type candidate, int64_t *rows, \
    int64_t *columns, int64_t *nnz, qualifier void **row_indices, \
    qualifier void **column_indices, qualifier void **values, \
    cusparseIndexType_t *index_type, cusparseIndexBase_t *base, cudaDataType *type) \
{ \
    NVK_CUSPARSE_LOCK_SCOPE; \
    cusparseSpMatDescr_t matrix = matrix_record(candidate); \
    if (!matrix || (mutable && matrix->read_only) || matrix->format != CUSPARSE_FORMAT_COO || \
        !rows || !columns || !nnz || !row_indices || !column_indices || !values || \
        !index_type || !base || !type) \
        return CUSPARSE_STATUS_INVALID_VALUE; \
    *rows = matrix->rows; \
    *columns = matrix->columns; \
    *nnz = matrix->nnz; \
    *row_indices = (qualifier void *)matrix->offsets; \
    *column_indices = (qualifier void *)matrix->indices; \
    *values = (qualifier void *)matrix->values; \
    *index_type = matrix->index_type; \
    *base = matrix->base; \
    *type = matrix->type; \
    return CUSPARSE_STATUS_SUCCESS; \
}

DEFINE_COO_GETTER(cusparseCooGet, cusparseSpMatDescr_t, , true)
DEFINE_COO_GETTER(cusparseConstCooGet, cusparseConstSpMatDescr_t, const, false)

cusparseStatus_t CUSPARSEAPI cusparseCooSetPointers(cusparseSpMatDescr_t candidate,
    void *row_indices, void *column_indices, void *values)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseSpMatDescr_t matrix = matrix_record(candidate);
    if (!matrix || matrix->read_only || matrix->format != CUSPARSE_FORMAT_COO ||
        (matrix->nnz && (!row_indices || !column_indices || !values)))
        return CUSPARSE_STATUS_INVALID_VALUE;
    matrix->offsets = row_indices;
    matrix->indices = column_indices;
    matrix->values = values;
    return CUSPARSE_STATUS_SUCCESS;
}

static cusparseStatus_t create_vector(cusparseDnVecDescr_t *out, int64_t size,
    const void *values, cudaDataType type, bool read_only)
{
    if (size < 0)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (!scalar_size(type))
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    cusparseDnVecDescr_t vector = calloc(1, sizeof(*vector));
    if (!vector)
        return CUSPARSE_STATUS_ALLOC_FAILED;
    *vector = (struct cusparseDnVecDescr){
        .size = size, .values = values, .type = type, .read_only = read_only, .next = vectors};
    vectors = vector;
    *out = vector;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseCreateDnVec(cusparseDnVecDescr_t *out,
    int64_t size, void *values, cudaDataType type)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!out)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *out = NULL;
    return create_vector(out, size, values, type, false);
}

cusparseStatus_t CUSPARSEAPI cusparseCreateConstDnVec(cusparseConstDnVecDescr_t *out,
    int64_t size, const void *values, cudaDataType type)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!out)
        return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseDnVecDescr_t vector = NULL;
    cusparseStatus_t status = create_vector(&vector, size, values, type, true);
    *out = vector;
    return status;
}

cusparseStatus_t CUSPARSEAPI cusparseDestroyDnVec(cusparseConstDnVecDescr_t vector)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseDnVecDescr_t *link;
    FIND_LINK(link, vectors, vector);
    if (!*link)
        return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseDnVecDescr_t removed = *link;
    *link = removed->next;
    free(removed);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseConstDnVecGet(cusparseConstDnVecDescr_t candidate,
    int64_t *size, const void **values, cudaDataType *type)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseDnVecDescr_t vector = vector_record(candidate);
    if (!vector || !size || !values || !type)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *size = vector->size;
    *values = vector->values;
    *type = vector->type;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseDnVecGet(cusparseDnVecDescr_t candidate,
    int64_t *size, void **values, cudaDataType *type)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseDnVecDescr_t vector = vector_record(candidate);
    if (!vector || vector->read_only || !size || !values || !type)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *size = vector->size;
    *values = (void *)vector->values;
    *type = vector->type;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseConstDnVecGetValues(cusparseConstDnVecDescr_t candidate,
    const void **values)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseDnVecDescr_t vector = vector_record(candidate);
    if (!vector || !values)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *values = vector->values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseDnVecGetValues(cusparseDnVecDescr_t candidate, void **values)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseDnVecDescr_t vector = vector_record(candidate);
    if (!vector || vector->read_only || !values)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *values = (void *)vector->values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseDnVecSetValues(cusparseDnVecDescr_t candidate, void *values)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseDnVecDescr_t vector = vector_record(candidate);
    if (!vector || vector->read_only || (!values && vector->size != 0))
        return CUSPARSE_STATUS_INVALID_VALUE;
    vector->values = values;
    return CUSPARSE_STATUS_SUCCESS;
}

typedef struct {
    cusparseSpMatDescr_t matrix;
    cusparseDnVecDescr_t x, y;
    bool scatter;
    bool csc;
    bool coo;
    bool transpose;
} SpMV;

static cusparseStatus_t validate_spmv(cusparseHandle_t handle, cusparseOperation_t op,
    const void *alpha, cusparseConstSpMatDescr_t matrix, cusparseConstDnVecDescr_t x,
    const void *beta, cusparseDnVecDescr_t y, cudaDataType type,
    cusparseSpMVAlg_t algorithm, SpMV *call)
{
    cusparseStatus_t status = validate_handle(handle);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (op < CUSPARSE_OPERATION_NON_TRANSPOSE || op > CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE ||
        !alpha || !beta)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *call = (SpMV){.matrix = matrix_record(matrix), .x = vector_record(x), .y = vector_record(y)};
    if (!call->matrix || !call->x || !call->y || call->y->read_only)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (call->matrix->batch_count != 1 || !scalar_size(type) || call->matrix->type != type || call->x->type != type ||
        call->y->type != type)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    call->coo = call->matrix->format == CUSPARSE_FORMAT_COO;
    if (call->matrix->format != CUSPARSE_FORMAT_CSR &&
        call->matrix->format != CUSPARSE_FORMAT_CSC && !call->coo)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (algorithm != CUSPARSE_SPMV_ALG_DEFAULT &&
        (call->coo ? algorithm != CUSPARSE_SPMV_COO_ALG1 && algorithm != CUSPARSE_SPMV_COO_ALG2
                   : algorithm != CUSPARSE_SPMV_CSR_ALG1 && algorithm != CUSPARSE_SPMV_CSR_ALG2))
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    const bool transpose = op != CUSPARSE_OPERATION_NON_TRANSPOSE;
    if (call->x->size != (transpose ? matrix->rows : matrix->columns) ||
        call->y->size != (transpose ? matrix->columns : matrix->rows))
        return CUSPARSE_STATUS_INVALID_VALUE;
    call->csc = matrix->format == CUSPARSE_FORMAT_CSC;
    call->transpose = transpose;
    call->scatter = transpose != call->csc;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSpMV_bufferSize(cusparseHandle_t handle,
    cusparseOperation_t op, const void *alpha, cusparseConstSpMatDescr_t matrix,
    cusparseConstDnVecDescr_t x, const void *beta, cusparseDnVecDescr_t y,
    cudaDataType type, cusparseSpMVAlg_t algorithm, size_t *bytes)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!bytes)
        return CUSPARSE_STATUS_INVALID_VALUE;
    SpMV call;
    cusparseStatus_t status = validate_spmv(handle, op, alpha, matrix, x, beta, y, type,
                                           algorithm, &call);
    if (status == CUSPARSE_STATUS_SUCCESS)
        *bytes = 0;
    return status;
}

cusparseStatus_t CUSPARSEAPI cusparseSpMV_preprocess(cusparseHandle_t handle,
    cusparseOperation_t op, const void *alpha, cusparseConstSpMatDescr_t matrix,
    cusparseConstDnVecDescr_t x, const void *beta, cusparseDnVecDescr_t y,
    cudaDataType type, cusparseSpMVAlg_t algorithm, void *workspace)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    (void)workspace;
    // The kernels use no external scratch or cached matrix preprocessing.
    SpMV call;
    return validate_spmv(handle, op, alpha, matrix, x, beta, y, type, algorithm, &call);
}

bool nvk_cusparse_device_span(const void *data, uint64_t count, size_t width, size_t *bytes)
{
    *bytes = 0;
    if (!count)
        return true;
    if (!data || !width || (uintptr_t)data % width || count > SIZE_MAX / width)
        return false;
    CUdeviceptr address = (uintptr_t)data, base = 0;
    size_t capacity = 0, span = (size_t)count * width;
    if (cuMemGetAddressRange_v2(&base, &capacity, address) != CUDA_SUCCESS ||
        address < base || address - base > capacity || span > capacity - (size_t)(address - base))
        return false;
    *bytes = span;
    return true;
}

bool nvk_cusparse_overlaps(const void *a, size_t as, const void *b, size_t bs)
{
    if (!as || !bs)
        return false;
    uintptr_t left = (uintptr_t)a, right = (uintptr_t)b;
    return left <= right ? right - left < as : left - right < bs;
}

bool nvk_cusparse_kernel_path(char path[PATH_MAX], const char *environment,
                              const char *fixture)
{
    const char *override = getenv(environment);
    if (override && *override) {
        if (strlen(override) >= PATH_MAX || access(override, R_OK) != 0)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return true;
    }
    Dl_info info;
    if (!dladdr((const void *)(uintptr_t)cusparseCreate, &info) || !info.dli_fname)
        return false;
    const char *slash = strrchr(info.dli_fname, '/');
    if (!slash || slash - info.dli_fname >= PATH_MAX)
        return false;
    const char *const prefixes[] = {"../cuda/kernels/cusparse", "../kernels/cusparse"};
    for (size_t i = 0; i < sizeof(prefixes) / sizeof(prefixes[0]); ++i) {
        int written = snprintf(path, PATH_MAX, "%.*s/%s/%s",
            (int)(slash - info.dli_fname), info.dli_fname, prefixes[i], fixture);
        if (written > 0 && written < PATH_MAX && access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static cusparseStatus_t prepare_kernel(cusparseHandle_t handle, int index)
{
    static const struct {
        const char *environment, *fixture, *entry;
    } metadata[SPARSE_KERNEL_COUNT] = {
        [SPMV_KERNEL] = {"NVK_CUSPARSE_SPMV_CUBIN", "spmv.sm_86.cubin", "nvk_cusparse_spmv"},
        [SPMM_KERNEL] = {"NVK_CUSPARSE_SPMM_CUBIN", "spmm.sm_86.cubin", "nvk_cusparse_spmm"},
        [SPMV_COO_KERNEL] = {"NVK_CUSPARSE_SPMV_COO_CUBIN", "spmv_coo.sm_86.cubin",
                             "nvk_cusparse_spmv_coo"},
        [SPMM_COO_KERNEL] = {"NVK_CUSPARSE_SPMM_COO_CUBIN", "spmm_coo.sm_86.cubin",
                             "nvk_cusparse_spmm_coo"},
        [SPSV_HOST_KERNEL] = {"NVK_CUSPARSE_SPSV_CUBIN", "spsv.sm_86.cubin",
                              "nvk_cusparse_spsv_host"},
        [SPSV_DEVICE_KERNEL] = {"NVK_CUSPARSE_SPSV_CUBIN", "spsv.sm_86.cubin",
                                "nvk_cusparse_spsv_device"},
        [SPGEMM_KERNEL] = {"NVK_CUSPARSE_SPGEMM_CUBIN", "spgemm.sm_86.cubin",
                           "nvk_cusparse_spgemm"},
        [SDDMM_KERNEL] = {"NVK_CUSPARSE_SDDMM_CUBIN", "sddmm.sm_86.cubin",
                          "nvk_cusparse_sddmm"}};
    SparseKernel *kernel = &handle->kernels[index];
    if (kernel->function)
        return CUSPARSE_STATUS_SUCCESS;
    char path[PATH_MAX];
    if (!nvk_cusparse_kernel_path(path, metadata[index].environment,
                                  metadata[index].fixture))
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    SparseKernel loaded = {0};
    CUresult result = cuModuleLoad(&loaded.module, path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&loaded.function, loaded.module, metadata[index].entry);
    if (result != CUDA_SUCCESS) {
        if (loaded.module)
            (void)cuModuleUnload(loaded.module);
        return from_driver(result);
    }
    *kernel = loaded;
    return CUSPARSE_STATUS_SUCCESS;
}

static bool read_host_scalar(const void *data, cudaDataType type, double *result)
{
    union { float narrow; double wide; } value;
    mach_vm_size_t copied = 0;
    const size_t width = scalar_size(type);
    kern_return_t status = mach_vm_read_overwrite(mach_task_self(),
        (mach_vm_address_t)(uintptr_t)data, width, (mach_vm_address_t)(uintptr_t)&value, &copied);
    if (status != KERN_SUCCESS || copied != width)
        return false;
    *result = type == CUDA_R_32F ? value.narrow : value.wide;
    return true;
}

static cusparseStatus_t pack_scalars(cusparseHandle_t handle, cudaDataType type,
    const void *alpha, const void *beta, const void *output, size_t output_span,
    uint64_t *device_alpha, uint64_t *device_beta, double *host_alpha, double *host_beta)
{
    if (handle->pointer_mode == CUSPARSE_POINTER_MODE_DEVICE) {
        size_t alpha_size, beta_size;
        const size_t width = scalar_size(type);
        if (!nvk_cusparse_device_span(alpha, 1, width, &alpha_size) || !nvk_cusparse_device_span(beta, 1, width, &beta_size) ||
            nvk_cusparse_overlaps(alpha, alpha_size, output, output_span) ||
            nvk_cusparse_overlaps(beta, beta_size, output, output_span))
            return CUSPARSE_STATUS_INVALID_VALUE;
        *device_alpha = (uintptr_t)alpha;
        *device_beta = (uintptr_t)beta;
    } else if (!read_host_scalar(alpha, type, host_alpha) ||
               !read_host_scalar(beta, type, host_beta)) {
        return CUSPARSE_STATUS_INVALID_VALUE;
    }
    return CUSPARSE_STATUS_SUCCESS;
}

static cusparseStatus_t launch_sparse_kernel(cusparseHandle_t handle, int kernel,
                                             void *parameters, uint64_t count)
{
    if (!count)
        return CUSPARSE_STATUS_SUCCESS;
    const uint64_t grids = (count - 1) / NVK_SPMV_THREADS + 1;
    unsigned blocks = grids > 65535 ? 65535u : (unsigned)grids;
    void *args[] = {parameters};
    return from_driver(cuLaunchKernel(handle->kernels[kernel].function, blocks,
                                      1, 1, NVK_SPMV_THREADS, 1, 1,
                                      0, (CUstream)handle->stream, args, NULL));
}

cusparseStatus_t nvk_cusparse_sddmm_launch(cusparseHandle_t handle,
                                           void *parameters, uint64_t count)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!parameters)
        return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseStatus_t status = validate_handle(handle);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    status = prepare_kernel(handle, SDDMM_KERNEL);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    return launch_sparse_kernel(handle, SDDMM_KERNEL, parameters, count);
}

typedef struct {
    cusparseSpMatDescr_t matrix;
    cusparseDnVecDescr_t x, y;
    size_t x_span, y_span;
    const void *values;
    bool device_alpha;
    union {
        nvk_cusparse_spsv_host_params host;
        nvk_cusparse_spsv_device_params device;
    } parameters;
} SpSV;

static bool spsv_descriptor_context(cusparseSpSVDescr_t descriptor,
                                    unsigned long long *context_id)
{
    cusparseSpSVDescr_t *link;
    FIND_LINK(link, spsv_descriptors, descriptor);
    if (!*link)
        return false;
    CUcontext current = NULL;
    unsigned long long id = 0;
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != descriptor->context ||
        cuCtxGetId(current, &id) != CUDA_SUCCESS || id != descriptor->context_id)
        return false;
    if (context_id)
        *context_id = id;
    return true;
}

static cusparseStatus_t validate_spsv(cusparseHandle_t handle,
    cusparseOperation_t operation, const void *alpha,
    cusparseConstSpMatDescr_t matrix_candidate, cusparseConstDnVecDescr_t x_candidate,
    cusparseDnVecDescr_t y_candidate, cudaDataType compute_type,
    cusparseSpSVAlg_t algorithm, cusparseSpSVDescr_t descriptor, SpSV *call)
{
    cusparseStatus_t status = validate_handle(handle);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (!alpha || !descriptor ||
        operation < CUSPARSE_OPERATION_NON_TRANSPOSE ||
        operation > CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE)
        return CUSPARSE_STATUS_INVALID_VALUE;
    unsigned long long context_id = 0;
    if (!spsv_descriptor_context(descriptor, &context_id) ||
        context_id != handle->context_id)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (algorithm != CUSPARSE_SPSV_ALG_DEFAULT)
        return CUSPARSE_STATUS_NOT_SUPPORTED;

    call->matrix = matrix_record(matrix_candidate);
    call->x = vector_record(x_candidate);
    call->y = vector_record(y_candidate);
    if (!call->matrix || !call->x || !call->y || call->y->read_only)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (call->matrix->format != CUSPARSE_FORMAT_CSR ||
        call->matrix->batch_count != 1 ||
        call->matrix->rows != call->matrix->columns)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if ((compute_type != CUDA_R_32F && compute_type != CUDA_R_64F) ||
        call->matrix->type != compute_type || call->x->type != compute_type ||
        call->y->type != compute_type)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (call->matrix->offset_type != CUSPARSE_INDEX_32I &&
        call->matrix->offset_type != CUSPARSE_INDEX_64I)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (call->matrix->index_type != CUSPARSE_INDEX_32I &&
        call->matrix->index_type != CUSPARSE_INDEX_64I)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (call->matrix->rows < 0 || call->matrix->nnz < 0 ||
        call->x->size != call->matrix->rows || call->y->size != call->matrix->rows)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if ((call->matrix->fill_mode != CUSPARSE_FILL_MODE_LOWER &&
         call->matrix->fill_mode != CUSPARSE_FILL_MODE_UPPER) ||
        (call->matrix->diagonal_type != CUSPARSE_DIAG_TYPE_NON_UNIT &&
         call->matrix->diagonal_type != CUSPARSE_DIAG_TYPE_UNIT))
        return CUSPARSE_STATUS_INVALID_VALUE;

    const uint64_t rows = (uint64_t)call->matrix->rows;
    const uint64_t nonzeros = (uint64_t)call->matrix->nnz;
    const size_t width = scalar_size(compute_type);
    const size_t offset_width = index_size(call->matrix->offset_type);
    const size_t index_width = index_size(call->matrix->index_type);
    size_t offset_span = 0, index_span = 0, value_span = 0;
    if (rows && (!nvk_cusparse_device_span(call->matrix->offsets, rows + 1, offset_width,
                              &offset_span) ||
                 !nvk_cusparse_device_span(call->x->values, rows, width, &call->x_span) ||
                 !nvk_cusparse_device_span(call->y->values, rows, width, &call->y_span)))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (!rows) {
        call->x_span = call->y_span = 0;
    }
    if (nonzeros &&
        (!nvk_cusparse_device_span(call->matrix->indices, nonzeros, index_width, &index_span) ||
         !nvk_cusparse_device_span(call->matrix->values, nonzeros, width, &value_span)))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (nvk_cusparse_overlaps(call->matrix->offsets, offset_span, call->y->values, call->y_span) ||
        nvk_cusparse_overlaps(call->matrix->indices, index_span, call->y->values, call->y_span) ||
        nvk_cusparse_overlaps(call->matrix->values, value_span, call->y->values, call->y_span) ||
        (call->x->values != call->y->values &&
         nvk_cusparse_overlaps(call->x->values, call->x_span, call->y->values, call->y_span)))
        return CUSPARSE_STATUS_INVALID_VALUE;

    call->values = call->matrix->values;
    call->device_alpha = handle->pointer_mode == CUSPARSE_POINTER_MODE_DEVICE;
    if (call->device_alpha) {
        size_t alpha_span = 0;
        if (!nvk_cusparse_device_span(alpha, 1, width, &alpha_span) ||
            nvk_cusparse_overlaps(alpha, alpha_span, call->y->values, call->y_span))
            return CUSPARSE_STATUS_INVALID_VALUE;
    } else {
        double ignored;
        if (!read_host_scalar(alpha, compute_type, &ignored))
            return CUSPARSE_STATUS_INVALID_VALUE;
    }

    if (call->device_alpha) {
        call->parameters.device = (nvk_cusparse_spsv_device_params){
            .row_offsets = (uintptr_t)call->matrix->offsets,
            .column_indices = (uintptr_t)call->matrix->indices,
            .values = (uintptr_t)call->values,
            .x = (uintptr_t)call->x->values, .y = (uintptr_t)call->y->values,
            .alpha = (uintptr_t)alpha, .rows = rows, .nonzeros = nonzeros,
            .offsets_64 = call->matrix->offset_type == CUSPARSE_INDEX_64I,
            .indices_64 = call->matrix->index_type == CUSPARSE_INDEX_64I,
            .index_base = call->matrix->base, .use_fp64 = compute_type == CUDA_R_64F,
            .fill_mode = call->matrix->fill_mode,
            .diagonal_type = call->matrix->diagonal_type,
            .transpose = operation != CUSPARSE_OPERATION_NON_TRANSPOSE};
    } else {
        double host_alpha = 0;
        if (!read_host_scalar(alpha, compute_type, &host_alpha))
            return CUSPARSE_STATUS_INVALID_VALUE;
        call->parameters.host = (nvk_cusparse_spsv_host_params){
            .row_offsets = (uintptr_t)call->matrix->offsets,
            .column_indices = (uintptr_t)call->matrix->indices,
            .values = (uintptr_t)call->values,
            .x = (uintptr_t)call->x->values, .y = (uintptr_t)call->y->values,
            .alpha = host_alpha, .rows = rows, .nonzeros = nonzeros,
            .offsets_64 = call->matrix->offset_type == CUSPARSE_INDEX_64I,
            .indices_64 = call->matrix->index_type == CUSPARSE_INDEX_64I,
            .index_base = call->matrix->base, .use_fp64 = compute_type == CUDA_R_64F,
            .fill_mode = call->matrix->fill_mode,
            .diagonal_type = call->matrix->diagonal_type,
            .transpose = operation != CUSPARSE_OPERATION_NON_TRANSPOSE};
    }
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSpSV_createDescr(cusparseSpSVDescr_t *out)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!out)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *out = NULL;
    CUcontext context = NULL;
    unsigned long long context_id = 0;
    CUresult result = cuCtxGetCurrent(&context);
    if (result != CUDA_SUCCESS || !context)
        return CUSPARSE_STATUS_NOT_INITIALIZED;
    result = cuCtxGetId(context, &context_id);
    if (result != CUDA_SUCCESS)
        return from_driver(result);
    cusparseSpSVDescr_t descriptor = calloc(1, sizeof(*descriptor));
    if (!descriptor)
        return CUSPARSE_STATUS_ALLOC_FAILED;
    descriptor->context = context;
    descriptor->context_id = context_id;
    descriptor->next = spsv_descriptors;
    spsv_descriptors = descriptor;
    *out = descriptor;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSpSV_destroyDescr(cusparseSpSVDescr_t candidate)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseSpSVDescr_t *link;
    FIND_LINK(link, spsv_descriptors, candidate);
    if (!*link || !spsv_descriptor_context(candidate, NULL))
        return CUSPARSE_STATUS_INVALID_VALUE;
    *link = candidate->next;
    free(candidate);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSpSV_bufferSize(cusparseHandle_t handle,
    cusparseOperation_t operation, const void *alpha,
    cusparseConstSpMatDescr_t matrix, cusparseConstDnVecDescr_t x,
    cusparseDnVecDescr_t y, cudaDataType compute_type, cusparseSpSVAlg_t algorithm,
    cusparseSpSVDescr_t descriptor, size_t *bytes)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!bytes)
        return CUSPARSE_STATUS_INVALID_VALUE;
    SpSV call = {0};
    cusparseStatus_t status = validate_spsv(handle, operation, alpha, matrix, x, y,
                                             compute_type, algorithm, descriptor, &call);
    if (status == CUSPARSE_STATUS_SUCCESS)
        *bytes = 0;
    return status;
}

cusparseStatus_t CUSPARSEAPI cusparseSpSV_analysis(cusparseHandle_t handle,
    cusparseOperation_t operation, const void *alpha,
    cusparseConstSpMatDescr_t matrix, cusparseConstDnVecDescr_t x,
    cusparseDnVecDescr_t y, cudaDataType compute_type, cusparseSpSVAlg_t algorithm,
    cusparseSpSVDescr_t descriptor, void *workspace)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    (void)workspace; // This implementation has no scratch or cached matrix preprocessing.
    SpSV call = {0};
    cusparseStatus_t status = validate_spsv(handle, operation, alpha, matrix, x, y,
                                             compute_type, algorithm, descriptor, &call);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    unsigned flags;
    CUresult result = cuStreamGetFlags((CUstream)handle->stream, &flags);
    if (result != CUDA_SUCCESS)
        return from_driver(result);
    status = prepare_kernel(handle, call.device_alpha ? SPSV_DEVICE_KERNEL : SPSV_HOST_KERNEL);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;

    descriptor->analyzed = true;
    descriptor->handle = handle;
    descriptor->matrix = call.matrix;
    descriptor->x = call.x;
    descriptor->y = call.y;
    descriptor->operation = operation;
    descriptor->compute_type = compute_type;
    descriptor->algorithm = algorithm;
    descriptor->analysis_offsets = call.matrix->offsets;
    descriptor->analysis_indices = call.matrix->indices;
    descriptor->analysis_values = call.matrix->values;
    descriptor->solve_values = call.matrix->values;
    descriptor->values_updated = false;
    descriptor->rows = call.matrix->rows;
    descriptor->nnz = call.matrix->nnz;
    descriptor->offset_type = call.matrix->offset_type;
    descriptor->index_type = call.matrix->index_type;
    descriptor->base = call.matrix->base;
    descriptor->fill_mode = call.matrix->fill_mode;
    descriptor->diagonal_type = call.matrix->diagonal_type;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSpSV_solve(cusparseHandle_t handle,
    cusparseOperation_t operation, const void *alpha,
    cusparseConstSpMatDescr_t matrix, cusparseConstDnVecDescr_t x,
    cusparseDnVecDescr_t y, cudaDataType compute_type, cusparseSpSVAlg_t algorithm,
    cusparseSpSVDescr_t descriptor)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    SpSV call = {0};
    cusparseStatus_t status = validate_spsv(handle, operation, alpha, matrix, x, y,
                                             compute_type, algorithm, descriptor, &call);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (!descriptor->analyzed || descriptor->handle != handle ||
        descriptor->matrix != call.matrix || descriptor->x != call.x ||
        descriptor->y != call.y || descriptor->operation != operation ||
        descriptor->compute_type != compute_type || descriptor->algorithm != algorithm ||
        descriptor->analysis_offsets != call.matrix->offsets ||
        descriptor->analysis_indices != call.matrix->indices ||
        descriptor->rows != call.matrix->rows || descriptor->nnz != call.matrix->nnz ||
        descriptor->offset_type != call.matrix->offset_type ||
        descriptor->index_type != call.matrix->index_type ||
        descriptor->base != call.matrix->base ||
        descriptor->fill_mode != call.matrix->fill_mode ||
        descriptor->diagonal_type != call.matrix->diagonal_type ||
        (!descriptor->solve_values && descriptor->nnz) ||
        (!descriptor->values_updated &&
         call.matrix->values != descriptor->analysis_values))
        return CUSPARSE_STATUS_INVALID_VALUE;
    call.values = descriptor->solve_values;
    if (call.device_alpha)
        call.parameters.device.values = (uintptr_t)call.values;
    else
        call.parameters.host.values = (uintptr_t)call.values;
    if (!call.matrix->rows)
        return CUSPARSE_STATUS_SUCCESS;

    const size_t width = scalar_size(compute_type);
    size_t value_span = 0;
    if (call.matrix->nnz &&
        (!nvk_cusparse_device_span(call.values, (uint64_t)call.matrix->nnz, width, &value_span) ||
         nvk_cusparse_overlaps(call.values, value_span, call.y->values, call.y_span)))
        return CUSPARSE_STATUS_INVALID_VALUE;
    unsigned flags;
    CUresult result = cuStreamGetFlags((CUstream)handle->stream, &flags);
    if (result != CUDA_SUCCESS)
        return from_driver(result);
    const int kernel = call.device_alpha ? SPSV_DEVICE_KERNEL : SPSV_HOST_KERNEL;
    status = prepare_kernel(handle, kernel);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    void *parameters[] = {call.device_alpha ? (void *)&call.parameters.device
                                            : (void *)&call.parameters.host};
    return from_driver(cuLaunchKernel(handle->kernels[kernel].function, 1, 1, 1,
        1, 1, 1, 0, (CUstream)handle->stream, parameters, NULL));
}

cusparseStatus_t CUSPARSEAPI cusparseSpSV_updateMatrix(cusparseHandle_t handle,
    cusparseSpSVDescr_t descriptor, void *new_values, cusparseSpSVUpdate_t update_part)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseStatus_t status = validate_handle(handle);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (!descriptor || !spsv_descriptor_context(descriptor, NULL) ||
        descriptor->handle != handle || !descriptor->analyzed)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (update_part == CUSPARSE_SPSV_UPDATE_DIAGONAL)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (update_part != CUSPARSE_SPSV_UPDATE_GENERAL)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (!matrix_record(descriptor->matrix) || !vector_record(descriptor->x) ||
        !vector_record(descriptor->y))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (descriptor->nnz && !new_values)
        return CUSPARSE_STATUS_INVALID_VALUE;
    size_t span = 0;
    const size_t width = scalar_size(descriptor->compute_type);
    if (descriptor->nnz &&
        !nvk_cusparse_device_span(new_values, (uint64_t)descriptor->nnz, width, &span))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (descriptor->nnz) {
        size_t output_span = 0;
        if (!nvk_cusparse_device_span(descriptor->y->values, (uint64_t)descriptor->rows,
                         width, &output_span) ||
            nvk_cusparse_overlaps(new_values, span, descriptor->y->values, output_span))
            return CUSPARSE_STATUS_INVALID_VALUE;
    }
    descriptor->solve_values = new_values;
    descriptor->values_updated = true;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSpMV(cusparseHandle_t handle,
    cusparseOperation_t op, const void *alpha, cusparseConstSpMatDescr_t matrix,
    cusparseConstDnVecDescr_t x, const void *beta, cusparseDnVecDescr_t y,
    cudaDataType type, cusparseSpMVAlg_t algorithm, void *workspace)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    (void)workspace;
    SpMV call;
    cusparseStatus_t status = validate_spmv(handle, op, alpha, matrix, x, beta, y,
                                           type, algorithm, &call);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (y->size == 0)
        return CUSPARSE_STATUS_SUCCESS;

    uint64_t rows = (uint64_t)(call.coo || !call.csc ? matrix->rows : matrix->columns);
    uint64_t columns = (uint64_t)(call.coo || !call.csc ? matrix->columns : matrix->rows);
    const size_t width = scalar_size(type);
    size_t y_span;
    if (!nvk_cusparse_device_span(y->values, (uint64_t)y->size, width, &y_span))
        return CUSPARSE_STATUS_INVALID_VALUE;

    nvk_cusparse_spmv_params p = {
        .offsets = (uintptr_t)matrix->offsets, .indices = (uintptr_t)matrix->indices,
        .values = (uintptr_t)matrix->values, .x = (uintptr_t)x->values, .y = (uintptr_t)y->values,
        .rows = rows, .columns = columns, .nonzeros = (uint64_t)matrix->nnz,
        .offsets_64 = matrix->offset_type == CUSPARSE_INDEX_64I,
        .indices_64 = matrix->index_type == CUSPARSE_INDEX_64I,
        .index_base = matrix->base, .use_fp64 = type == CUDA_R_64F};
    if (matrix->nnz) {
        const struct {
            const void *data;
            uint64_t count;
            size_t width;
        } inputs[] = {
            {matrix->offsets, call.coo ? p.nonzeros : rows + 1, index_size(matrix->offset_type)},
            {matrix->indices, p.nonzeros, index_size(matrix->index_type)},
            {matrix->values, p.nonzeros, width}, {x->values, (uint64_t)x->size, width}};
        for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); ++i) {
            size_t bytes;
            if (!nvk_cusparse_device_span(inputs[i].data, inputs[i].count, inputs[i].width, &bytes) ||
                nvk_cusparse_overlaps(inputs[i].data, bytes, y->values, y_span))
                return CUSPARSE_STATUS_INVALID_VALUE;
        }
    }
    status = pack_scalars(handle, type, alpha, beta, y->values, y_span,
                          &p.device_alpha, &p.device_beta, &p.alpha, &p.beta);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;

    // Validate all inputs before either launch changes y.
    unsigned flags;
    CUresult result = cuStreamGetFlags((CUstream)handle->stream, &flags);
    if (result != CUDA_SUCCESS)
        return from_driver(result);
    const int kernel = call.coo ? SPMV_COO_KERNEL : SPMV_KERNEL;
    status = prepare_kernel(handle, kernel);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (call.coo) {
        p.operation = call.transpose ? NVK_COO_SPMV_SCALE_OUTPUT_TRANSPOSE
                                      : NVK_COO_SPMV_SCALE_OUTPUT;
        status = launch_sparse_kernel(handle, kernel, &p, (uint64_t)y->size);
        if (status != CUSPARSE_STATUS_SUCCESS || !p.nonzeros)
            return status;
        p.operation = call.transpose ? NVK_COO_SPMV_SCATTER_TRANSPOSE
                                      : NVK_COO_SPMV_SCATTER;
        return launch_sparse_kernel(handle, kernel, &p, p.nonzeros);
    }
    if (call.scatter) {
        p.operation = NVK_SPMV_SCALE_OUTPUT;
        status = launch_sparse_kernel(handle, SPMV_KERNEL, &p, columns);
        if (status != CUSPARSE_STATUS_SUCCESS || !p.nonzeros)
            return status;
    }
    p.operation = call.scatter ? NVK_SPMV_SCATTER : NVK_SPMV_DOT;
    return launch_sparse_kernel(handle, SPMV_KERNEL, &p, rows);
}

cusparseStatus_t CUSPARSEAPI cusparseSpMatGetStridedBatch(
    cusparseConstSpMatDescr_t candidate, int *batch_count)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseSpMatDescr_t matrix = matrix_record(candidate);
    if (!matrix || !batch_count)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *batch_count = matrix->batch_count;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseCsrSetStridedBatch(cusparseSpMatDescr_t candidate,
    int batch_count, int64_t offset_stride, int64_t data_stride)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseSpMatDescr_t matrix = matrix_record(candidate);
    if (!matrix || matrix->read_only || matrix->format != CUSPARSE_FORMAT_CSR ||
        batch_count < 1 || batch_count > SPARSE_MAX_BATCHES ||
        offset_stride < 0 || data_stride < 0)
        return CUSPARSE_STATUS_INVALID_VALUE;
    matrix->batch_count = batch_count;
    matrix->offset_batch_stride = offset_stride;
    matrix->data_batch_stride = data_stride;
    return CUSPARSE_STATUS_SUCCESS;
}

static cusparseStatus_t create_dense_matrix(cusparseDnMatDescr_t *out,
    int64_t rows, int64_t columns, int64_t ld, const void *values,
    cudaDataType type, cusparseOrder_t order, bool read_only)
{
    if (rows < 0 || columns < 0 ||
        (order != CUSPARSE_ORDER_COL && order != CUSPARSE_ORDER_ROW) ||
        ld < (order == CUSPARSE_ORDER_COL ? rows : columns))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (!scalar_size(type))
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    cusparseDnMatDescr_t matrix = calloc(1, sizeof(*matrix));
    if (!matrix)
        return CUSPARSE_STATUS_ALLOC_FAILED;
    *matrix = (struct cusparseDnMatDescr){
        .rows = rows, .columns = columns, .ld = ld, .values = values,
        .type = type, .order = order, .batch_count = 1,
        .read_only = read_only, .next = dense_matrices};
    dense_matrices = matrix;
    *out = matrix;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseCreateDnMat(cusparseDnMatDescr_t *out,
    int64_t rows, int64_t columns, int64_t ld, void *values,
    cudaDataType type, cusparseOrder_t order)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!out)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *out = NULL;
    return create_dense_matrix(out, rows, columns, ld, values, type, order, false);
}

cusparseStatus_t CUSPARSEAPI cusparseCreateConstDnMat(cusparseConstDnMatDescr_t *out,
    int64_t rows, int64_t columns, int64_t ld, const void *values,
    cudaDataType type, cusparseOrder_t order)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!out)
        return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseDnMatDescr_t matrix = NULL;
    cusparseStatus_t status = create_dense_matrix(&matrix, rows, columns, ld, values,
                                                   type, order, true);
    *out = matrix;
    return status;
}

cusparseStatus_t CUSPARSEAPI cusparseDestroyDnMat(cusparseConstDnMatDescr_t candidate)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseDnMatDescr_t *link;
    FIND_LINK(link, dense_matrices, candidate);
    if (!*link)
        return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseDnMatDescr_t matrix = *link;
    *link = matrix->next;
    free(matrix);
    return CUSPARSE_STATUS_SUCCESS;
}

#define DEFINE_DENSE_GETTER(name, descriptor_type, qualifier, mutable) \
cusparseStatus_t CUSPARSEAPI name(descriptor_type candidate, int64_t *rows, \
    int64_t *columns, int64_t *ld, qualifier void **values, \
    cudaDataType *type, cusparseOrder_t *order) \
{ \
    NVK_CUSPARSE_LOCK_SCOPE; \
    cusparseDnMatDescr_t matrix = dense_record(candidate); \
    if (!matrix || (mutable && matrix->read_only) || \
        !rows || !columns || !ld || !values || !type || !order) \
        return CUSPARSE_STATUS_INVALID_VALUE; \
    *rows = matrix->rows; \
    *columns = matrix->columns; \
    *ld = matrix->ld; \
    *values = (qualifier void *)matrix->values; \
    *type = matrix->type; \
    *order = matrix->order; \
    return CUSPARSE_STATUS_SUCCESS; \
}

DEFINE_DENSE_GETTER(cusparseDnMatGet, cusparseDnMatDescr_t, , true)
DEFINE_DENSE_GETTER(cusparseConstDnMatGet, cusparseConstDnMatDescr_t, const, false)

cusparseStatus_t CUSPARSEAPI cusparseDnMatGetValues(cusparseDnMatDescr_t candidate, void **values)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseDnMatDescr_t matrix = dense_record(candidate);
    if (!matrix || matrix->read_only || !values)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *values = (void *)matrix->values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseConstDnMatGetValues(cusparseConstDnMatDescr_t candidate,
                                                        const void **values)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseDnMatDescr_t matrix = dense_record(candidate);
    if (!matrix || !values)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *values = matrix->values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseDnMatSetValues(cusparseDnMatDescr_t candidate, void *values)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseDnMatDescr_t matrix = dense_record(candidate);
    if (!matrix || matrix->read_only || (!values && matrix->rows && matrix->columns))
        return CUSPARSE_STATUS_INVALID_VALUE;
    matrix->values = values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseDnMatSetStridedBatch(cusparseDnMatDescr_t candidate,
    int batch_count, int64_t batch_stride)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseDnMatDescr_t matrix = dense_record(candidate);
    if (!matrix || matrix->read_only ||
        batch_count < 1 || batch_count > SPARSE_MAX_BATCHES || batch_stride < 0)
        return CUSPARSE_STATUS_INVALID_VALUE;
    matrix->batch_count = batch_count;
    matrix->batch_stride = batch_stride;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseDnMatGetStridedBatch(cusparseConstDnMatDescr_t candidate,
    int *batch_count, int64_t *batch_stride)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseDnMatDescr_t matrix = dense_record(candidate);
    if (!matrix || !batch_count || !batch_stride)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *batch_count = matrix->batch_count;
    *batch_stride = matrix->batch_stride;
    return CUSPARSE_STATUS_SUCCESS;
}

typedef struct {
    nvk_cusparse_spmm_params parameters;
    bool scatter;
    bool coo;
    bool transpose;
    uint64_t offset_extent, sparse_extent, b_extent, c_extent;
    uint64_t output_tasks, compute_tasks, coo_scatter_tasks;
} SpMM;

static bool add_scaled_size(uint64_t size, uint64_t stride, uint64_t index, uint64_t *total)
{
    if (index && stride > (UINT64_MAX - size) / index)
        return false;
    *total = size + stride * index;
    return true;
}

static bool dense_batch_extent(cusparseConstDnMatDescr_t matrix, bool output, uint64_t *total)
{
    *total = 0;
    if (!matrix->rows || !matrix->columns)
        return true;
    const bool row_major = matrix->order == CUSPARSE_ORDER_ROW;
    const uint64_t major = row_major ? matrix->rows : matrix->columns;
    const uint64_t minor = row_major ? matrix->columns : matrix->rows;
    uint64_t single;
    if (!add_scaled_size(minor, matrix->ld, major - 1, &single) ||
        (output && matrix->batch_count > 1 && (uint64_t)matrix->batch_stride < single))
        return false;
    return add_scaled_size(single, matrix->batch_stride, matrix->batch_count - 1, total);
}

static bool task_count(uint64_t rows, uint64_t columns, uint64_t batches, uint64_t *tasks)
{
    uint64_t matrix;
    return add_scaled_size(0, rows, columns, &matrix) &&
           add_scaled_size(0, matrix, batches, tasks);
}

static cusparseStatus_t validate_spmm(cusparseHandle_t handle,
    cusparseOperation_t op_a, cusparseOperation_t op_b,
    const void *alpha, cusparseConstSpMatDescr_t a_candidate,
    cusparseConstDnMatDescr_t b_candidate, const void *beta, cusparseDnMatDescr_t c_candidate,
    cudaDataType type, cusparseSpMMAlg_t algorithm, SpMM *plan)
{
    cusparseStatus_t status = validate_handle(handle);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (!alpha || !beta || op_a < CUSPARSE_OPERATION_NON_TRANSPOSE ||
        op_a > CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE || op_b < CUSPARSE_OPERATION_NON_TRANSPOSE ||
        op_b > CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE)
        return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseSpMatDescr_t a = matrix_record(a_candidate);
    cusparseDnMatDescr_t b = dense_record(b_candidate), c = dense_record(c_candidate);
    if (!a || !b || !c || c->read_only)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (!scalar_size(type) || a->type != type || b->type != type || c->type != type)
        return CUSPARSE_STATUS_NOT_SUPPORTED;

    const bool transpose_a = op_a != CUSPARSE_OPERATION_NON_TRANSPOSE;
    const bool transpose_b = op_b != CUSPARSE_OPERATION_NON_TRANSPOSE;
    const bool coo = a->format == CUSPARSE_FORMAT_COO;
    const bool csc = a->format == CUSPARSE_FORMAT_CSC;
    const bool scatter = coo || transpose_a != csc;
    const bool supported_algorithm = algorithm == CUSPARSE_SPMM_ALG_DEFAULT ||
        (coo ? algorithm == CUSPARSE_SPMM_COO_ALG1 || algorithm == CUSPARSE_SPMM_COO_ALG2 ||
               algorithm == CUSPARSE_SPMM_COO_ALG3 || algorithm == CUSPARSE_SPMM_COO_ALG4
             : algorithm == CUSPARSE_SPMM_CSR_ALG1 || algorithm == CUSPARSE_SPMM_CSR_ALG2 ||
               (algorithm == CUSPARSE_SPMM_CSR_ALG3 && !transpose_a && !scatter &&
                op_b != CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE && c->batch_count == 1));
    if (!supported_algorithm)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (a->format != CUSPARSE_FORMAT_CSR && a->format != CUSPARSE_FORMAT_CSC && !coo)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (c->rows != (transpose_a ? a->columns : a->rows) ||
        (transpose_a ? a->rows : a->columns) != (transpose_b ? b->columns : b->rows) ||
        c->columns != (transpose_b ? b->rows : b->columns) ||
        (a->batch_count != 1 && a->batch_count != c->batch_count) ||
        (b->batch_count != 1 && b->batch_count != c->batch_count))
        return CUSPARSE_STATUS_INVALID_VALUE;

    *plan = (SpMM){.scatter = scatter, .coo = coo, .transpose = transpose_a};
    nvk_cusparse_spmm_params *p = &plan->parameters;
    const uint64_t rows = coo || !csc ? a->rows : a->columns;
    const uint64_t columns = coo || !csc ? a->columns : a->rows;
    if (!dense_batch_extent(b, false, &plan->b_extent) ||
        !dense_batch_extent(c, true, &plan->c_extent) ||
        !task_count(c->rows, c->columns, c->batch_count, &plan->output_tasks) ||
        (a->nnz && (!add_scaled_size(coo ? (uint64_t)a->nnz : rows + 1,
                                      a->offset_batch_stride, a->batch_count - 1,
                                      &plan->offset_extent) ||
                    !add_scaled_size(a->nnz, a->data_batch_stride, a->batch_count - 1,
                                      &plan->sparse_extent))) ||
        (coo ? !task_count(a->nnz, c->columns, c->batch_count, &plan->coo_scatter_tasks)
             : !task_count(rows, c->columns, c->batch_count, &plan->compute_tasks)))
        return CUSPARSE_STATUS_INVALID_VALUE;

    const bool b_row_major = b->order == CUSPARSE_ORDER_ROW;
    const bool c_row_major = c->order == CUSPARSE_ORDER_ROW;
    *p = (nvk_cusparse_spmm_params){
        .offsets = (uintptr_t)a->offsets, .indices = (uintptr_t)a->indices,
        .values = (uintptr_t)a->values, .b = (uintptr_t)b->values, .c = (uintptr_t)c->values,
        .rows = rows, .columns = columns, .nonzeros = (uint64_t)a->nnz,
        .dense_columns = (uint64_t)c->columns,
        .b_row_stride = b_row_major != transpose_b ? (uint64_t)b->ld : 1,
        .b_column_stride = b_row_major != transpose_b ? 1 : (uint64_t)b->ld,
        .c_row_stride = c_row_major ? (uint64_t)c->ld : 1,
        .c_column_stride = c_row_major ? 1 : (uint64_t)c->ld,
        .offset_batch_stride = a->batch_count == 1 ? 0 : (uint64_t)a->offset_batch_stride,
        .sparse_batch_stride = a->batch_count == 1 ? 0 : (uint64_t)a->data_batch_stride,
        .b_batch_stride = b->batch_count == 1 ? 0 : (uint64_t)b->batch_stride,
        .c_batch_stride = c->batch_count == 1 ? 0 : (uint64_t)c->batch_stride,
        .offsets_64 = a->offset_type == CUSPARSE_INDEX_64I,
        .indices_64 = a->index_type == CUSPARSE_INDEX_64I,
        .index_base = a->base, .use_fp64 = type == CUDA_R_64F, .c_row_major = c_row_major};
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSpMM_bufferSize(cusparseHandle_t handle,
    cusparseOperation_t op_a, cusparseOperation_t op_b, const void *alpha,
    cusparseConstSpMatDescr_t a, cusparseConstDnMatDescr_t b, const void *beta,
    cusparseDnMatDescr_t c, cudaDataType type, cusparseSpMMAlg_t algorithm, size_t *bytes)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!bytes)
        return CUSPARSE_STATUS_INVALID_VALUE;
    SpMM plan;
    cusparseStatus_t status = validate_spmm(handle, op_a, op_b, alpha, a, b, beta, c, type,
                                           algorithm, &plan);
    if (status == CUSPARSE_STATUS_SUCCESS)
        *bytes = 0;
    return status;
}

cusparseStatus_t CUSPARSEAPI cusparseSpMM_preprocess(cusparseHandle_t handle,
    cusparseOperation_t op_a, cusparseOperation_t op_b, const void *alpha,
    cusparseConstSpMatDescr_t a, cusparseConstDnMatDescr_t b, const void *beta,
    cusparseDnMatDescr_t c, cudaDataType type, cusparseSpMMAlg_t algorithm, void *workspace)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    (void)workspace;
    SpMM plan;
    return validate_spmm(handle, op_a, op_b, alpha, a, b, beta, c, type, algorithm, &plan);
}

cusparseStatus_t CUSPARSEAPI cusparseSpMM(cusparseHandle_t handle,
    cusparseOperation_t op_a, cusparseOperation_t op_b, const void *alpha,
    cusparseConstSpMatDescr_t a, cusparseConstDnMatDescr_t b, const void *beta,
    cusparseDnMatDescr_t c, cudaDataType type, cusparseSpMMAlg_t algorithm, void *workspace)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    (void)workspace;
    SpMM plan;
    cusparseStatus_t status = validate_spmm(handle, op_a, op_b, alpha, a, b, beta, c, type,
                                           algorithm, &plan);
    if (status != CUSPARSE_STATUS_SUCCESS || !plan.output_tasks)
        return status;

    nvk_cusparse_spmm_params *p = &plan.parameters;
    const size_t width = scalar_size(type);
    size_t c_span;
    if (!nvk_cusparse_device_span(c->values, plan.c_extent, width, &c_span))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (p->nonzeros) {
        const struct {
            const void *data;
            uint64_t count;
            size_t width;
        } inputs[] = {
            {a->offsets, plan.offset_extent, index_size(a->offset_type)},
            {a->indices, plan.sparse_extent, index_size(a->index_type)},
            {a->values, plan.sparse_extent, width}, {b->values, plan.b_extent, width}};
        for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); ++i) {
            size_t span;
            if (!nvk_cusparse_device_span(inputs[i].data, inputs[i].count, inputs[i].width, &span) ||
                nvk_cusparse_overlaps(inputs[i].data, span, c->values, c_span))
                return CUSPARSE_STATUS_INVALID_VALUE;
        }
    }
    status = pack_scalars(handle, type, alpha, beta, c->values, c_span,
                          &p->device_alpha, &p->device_beta, &p->alpha, &p->beta);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;

    unsigned flags;
    CUresult result = cuStreamGetFlags((CUstream)handle->stream, &flags);
    if (result != CUDA_SUCCESS)
        return from_driver(result);
    const int kernel = plan.coo ? SPMM_COO_KERNEL : SPMM_KERNEL;
    status = prepare_kernel(handle, kernel);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;

    if (plan.scatter) {
        p->operation = plan.coo
            ? (plan.transpose ? NVK_COO_SPMM_SCALE_OUTPUT_TRANSPOSE
                              : NVK_COO_SPMM_SCALE_OUTPUT)
            : NVK_SPMV_SCALE_OUTPUT;
        p->task_count = plan.output_tasks;
        status = launch_sparse_kernel(handle, kernel, p, p->task_count);
        if (status != CUSPARSE_STATUS_SUCCESS || !p->nonzeros)
            return status;
    }
    if (plan.coo) {
        p->operation = plan.transpose ? NVK_COO_SPMM_SCATTER_TRANSPOSE
                                      : NVK_COO_SPMM_SCATTER;
        p->task_count = plan.coo_scatter_tasks;
        return launch_sparse_kernel(handle, kernel, p, p->task_count);
    }
    p->operation = plan.scatter ? NVK_SPMV_SCATTER : NVK_SPMV_DOT;
    p->task_count = plan.compute_tasks;
    return launch_sparse_kernel(handle, SPMM_KERNEL, p, p->task_count);
}

typedef struct {
    cusparseSpMatDescr_t a, b, c;
    nvk_cusparse_spgemm_params parameters;
    double alpha, beta;
    bool device_scalars;
} SpGEMMCall;

static cusparseStatus_t spgemm_launch(cusparseHandle_t handle,
    nvk_cusparse_spgemm_params *parameters);

static bool spgemm_descriptor_context(cusparseSpGEMMDescr_t candidate,
                                      unsigned long long *context_id)
{
    cusparseSpGEMMDescr_t *link;
    FIND_LINK(link, spgemm_descriptors, candidate);
    if (!*link)
        return false;
    if (!(*link)->handle) {
        if (context_id)
            *context_id = 0;
        return true;
    }
    CUcontext current = NULL;
    unsigned long long id = 0;
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != (*link)->context ||
        cuCtxGetId(current, &id) != CUDA_SUCCESS || id != (*link)->context_id)
        return false;
    if (context_id)
        *context_id = id;
    return true;
}

static void spgemm_release_buffers(cusparseSpGEMMDescr_t descriptor)
{
    descriptor->marker = 0;
    descriptor->row_counts = 0;
    descriptor->state = 0;
    descriptor->result_offsets = 0;
    descriptor->result_indices = 0;
    descriptor->result_values = 0;
    descriptor->marker_bytes = 0;
    descriptor->row_counts_bytes = 0;
    descriptor->result_offsets_bytes = 0;
    descriptor->result_indices_bytes = 0;
    descriptor->result_values_bytes = 0;
    descriptor->result_nnz = 0;
    descriptor->num_products = 0;
    descriptor->workspace1 = NULL;
    descriptor->workspace2 = NULL;
    descriptor->workspace1_size = 0;
    descriptor->workspace2_size = 0;
    descriptor->result_offsets_offset = 0;
    descriptor->result_indices_offset = 0;
    descriptor->result_values_offset = 0;
}

static void spgemm_release_results(cusparseSpGEMMDescr_t descriptor)
{
    descriptor->result_offsets = 0;
    descriptor->result_indices = 0;
    descriptor->result_values = 0;
    descriptor->result_offsets_bytes = 0;
    descriptor->result_indices_bytes = 0;
    descriptor->result_values_bytes = 0;
    descriptor->result_offsets_offset = 0;
    descriptor->result_indices_offset = 0;
    descriptor->result_values_offset = 0;
    descriptor->workspace2 = NULL;
    descriptor->workspace2_size = 0;
}

static bool size_align_up(size_t value, size_t alignment, size_t *aligned)
{
    if (!alignment || (alignment & (alignment - 1)) || value > SIZE_MAX - (alignment - 1))
        return false;
    *aligned = (value + alignment - 1) & ~(alignment - 1);
    return true;
}

static bool spgemm_work_layout(const cusparseSpMatDescr_t c,
    size_t *marker_offset, size_t *row_counts_offset, size_t *state_offset,
    size_t *total)
{
    if ((uint64_t)c->columns > SIZE_MAX / sizeof(uint32_t) ||
        (uint64_t)c->rows + 1u > SIZE_MAX / sizeof(uint64_t))
        return false;
    const size_t marker_bytes = (size_t)c->columns * sizeof(uint32_t);
    const size_t counts_bytes = ((size_t)c->rows + 1u) * sizeof(uint64_t);
    *marker_offset = 0;
    if (!size_align_up(marker_bytes, _Alignof(uint64_t), row_counts_offset) ||
        counts_bytes > SIZE_MAX - *row_counts_offset ||
        !size_align_up(*row_counts_offset + counts_bytes,
                       _Alignof(nvk_cusparse_spgemm_state), state_offset) ||
        sizeof(nvk_cusparse_spgemm_state) > SIZE_MAX - *state_offset)
        return false;
    *total = *state_offset + sizeof(nvk_cusparse_spgemm_state);
    return true;
}

static bool spgemm_output_layout(const cusparseSpMatDescr_t c, int64_t nnz,
    size_t *offsets_offset, size_t *indices_offset, size_t *values_offset,
    size_t *offsets_bytes, size_t *indices_bytes, size_t *values_bytes,
    size_t *total)
{
    const size_t offset_width = index_size(c->offset_type);
    const size_t index_width = index_size(c->index_type);
    const size_t value_width = scalar_size(c->type);
    if (!offset_width || !index_width || !value_width || nnz < 0 ||
        (uint64_t)c->rows + 1u > SIZE_MAX / offset_width ||
        (uint64_t)nnz > SIZE_MAX / index_width ||
        (uint64_t)nnz > SIZE_MAX / value_width)
        return false;
    *offsets_offset = 0;
    *offsets_bytes = ((size_t)c->rows + 1u) * offset_width;
    if (!size_align_up(*offsets_bytes, 8, indices_offset))
        return false;
    *indices_bytes = (size_t)nnz * index_width;
    if (*indices_bytes > SIZE_MAX - *indices_offset ||
        !size_align_up(*indices_offset + *indices_bytes, 8, values_offset))
        return false;
    *values_bytes = (size_t)nnz * value_width;
    if (*values_bytes > SIZE_MAX - *values_offset)
        return false;
    *total = *values_offset + *values_bytes;
    return true;
}

static bool spgemm_scalar(cusparseHandle_t handle, const void *pointer,
                          cudaDataType type, double *host, const void **device)
{
    if (!pointer)
        return false;
    if (handle->pointer_mode == CUSPARSE_POINTER_MODE_DEVICE) {
        size_t span = 0;
        if (!nvk_cusparse_device_span(pointer, 1, scalar_size(type), &span))
            return false;
        *device = pointer;
        return true;
    }
    *device = NULL;
    return read_host_scalar(pointer, type, host);
}

static cusparseStatus_t validate_spgemm(cusparseHandle_t handle,
    cusparseOperation_t operation_a, cusparseOperation_t operation_b,
    const void *alpha, cusparseConstSpMatDescr_t a_candidate,
    cusparseConstSpMatDescr_t b_candidate, const void *beta,
    cusparseSpMatDescr_t c_candidate, cudaDataType compute_type,
    cusparseSpGEMMAlg_t algorithm, cusparseSpGEMMDescr_t descriptor,
    SpGEMMCall *call)
{
    cusparseStatus_t status = validate_handle(handle);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (!alpha || !beta || !descriptor || !call)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (operation_a != CUSPARSE_OPERATION_NON_TRANSPOSE ||
        operation_b != CUSPARSE_OPERATION_NON_TRANSPOSE ||
        (algorithm != CUSPARSE_SPGEMM_DEFAULT &&
         algorithm != CUSPARSE_SPGEMM_CSR_ALG_DETERMINITIC))
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (compute_type != CUDA_R_32F && compute_type != CUDA_R_64F)
        return CUSPARSE_STATUS_NOT_SUPPORTED;

    cusparseSpMatDescr_t a = matrix_record(a_candidate);
    cusparseSpMatDescr_t b = matrix_record(b_candidate);
    cusparseSpMatDescr_t c = matrix_record(c_candidate);
    if (!a || !b || !c || c->read_only)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (a->format != CUSPARSE_FORMAT_CSR || b->format != CUSPARSE_FORMAT_CSR ||
        c->format != CUSPARSE_FORMAT_CSR ||
        a->batch_count != 1 || b->batch_count != 1 || c->batch_count != 1 ||
        a->type != compute_type || b->type != compute_type || c->type != compute_type ||
        !index_size(a->offset_type) || !index_size(a->index_type) ||
        !index_size(b->offset_type) || !index_size(b->index_type) ||
        !index_size(c->offset_type) || !index_size(c->index_type))
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (a->columns != b->rows || c->rows != a->rows || c->columns != b->columns)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (a->rows > 4096 || b->columns > 4096 ||
        (a->rows && b->columns &&
         (uint64_t)a->rows > UINT64_C(16777216) / (uint64_t)b->columns))
        return CUSPARSE_STATUS_NOT_SUPPORTED;

    unsigned long long context_id = 0;
    if (!spgemm_descriptor_context(descriptor, &context_id) ||
        (context_id && context_id != handle->context_id))
        return CUSPARSE_STATUS_INVALID_VALUE;

    memset(call, 0, sizeof(*call));
    call->a = a;
    call->b = b;
    call->c = c;
    call->device_scalars = handle->pointer_mode == CUSPARSE_POINTER_MODE_DEVICE;
    const void *alpha_device = NULL, *beta_device = NULL;
    if (!spgemm_scalar(handle, alpha, compute_type, &call->alpha, &alpha_device) ||
        !spgemm_scalar(handle, beta, compute_type, &call->beta, &beta_device))
        return CUSPARSE_STATUS_INVALID_VALUE;

    nvk_cusparse_spgemm_params *p = &call->parameters;
    p->a_offsets = (uintptr_t)a->offsets;
    p->a_indices = (uintptr_t)a->indices;
    p->a_values = (uintptr_t)a->values;
    p->b_offsets = (uintptr_t)b->offsets;
    p->b_indices = (uintptr_t)b->indices;
    p->b_values = (uintptr_t)b->values;
    p->c_offsets = (uintptr_t)c->offsets;
    p->c_indices = (uintptr_t)c->indices;
    p->c_values = (uintptr_t)c->values;
    p->rows = (uint64_t)a->rows;
    p->columns = (uint64_t)b->columns;
    p->shared = (uint64_t)a->columns;
    p->a_nnz = (uint64_t)a->nnz;
    p->b_nnz = (uint64_t)b->nnz;
    p->c_nnz = (uint64_t)c->nnz;
    p->alpha = call->alpha;
    p->beta = call->beta;
    p->alpha_device = (uintptr_t)alpha_device;
    p->beta_device = (uintptr_t)beta_device;
    p->a_offset_64 = a->offset_type == CUSPARSE_INDEX_64I;
    p->a_index_64 = a->index_type == CUSPARSE_INDEX_64I;
    p->b_offset_64 = b->offset_type == CUSPARSE_INDEX_64I;
    p->b_index_64 = b->index_type == CUSPARSE_INDEX_64I;
    p->c_offset_64 = c->offset_type == CUSPARSE_INDEX_64I;
    p->c_index_64 = c->index_type == CUSPARSE_INDEX_64I;
    p->a_base = a->base;
    p->b_base = b->base;
    p->c_base = c->base;
    p->device_scalars = call->device_scalars;
    p->use_fp64 = compute_type == CUDA_R_64F;

    size_t span = 0;
    const size_t a_offset_width = index_size(a->offset_type);
    const size_t a_index_width = index_size(a->index_type);
    const size_t b_offset_width = index_size(b->offset_type);
    const size_t b_index_width = index_size(b->index_type);
    const size_t c_offset_width = index_size(c->offset_type);
    const size_t c_index_width = index_size(c->index_type);
    const size_t value_width = scalar_size(compute_type);
    if (!nvk_cusparse_device_span(a->offsets, (uint64_t)a->rows + 1u, a_offset_width, &span) ||
        (a->nnz && (!nvk_cusparse_device_span(a->indices, (uint64_t)a->nnz, a_index_width, &span) ||
                    !nvk_cusparse_device_span(a->values, (uint64_t)a->nnz, value_width, &span))) ||
        !nvk_cusparse_device_span(b->offsets, (uint64_t)b->rows + 1u, b_offset_width, &span) ||
        (b->nnz && (!nvk_cusparse_device_span(b->indices, (uint64_t)b->nnz, b_index_width, &span) ||
                    !nvk_cusparse_device_span(b->values, (uint64_t)b->nnz, value_width, &span))) ||
        (c->nnz && (!nvk_cusparse_device_span(c->indices, (uint64_t)c->nnz, c_index_width, &span) ||
                    !nvk_cusparse_device_span(c->values, (uint64_t)c->nnz, value_width, &span))))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if ((!call->device_scalars && call->beta != 0.0) || call->device_scalars) {
        if (c->nnz && !c->offsets &&
            (!call->device_scalars && call->beta != 0.0))
            return CUSPARSE_STATUS_INVALID_VALUE;
        if (c->offsets && !nvk_cusparse_device_span(c->offsets, (uint64_t)c->rows + 1u,
                                       c_offset_width, &span))
            return CUSPARSE_STATUS_INVALID_VALUE;
    }
    return CUSPARSE_STATUS_SUCCESS;
}

static bool spgemm_workspace_separate(const SpGEMMCall *call,
    const void *workspace, size_t workspace_size, bool include_c,
    bool include_work1, const cusparseSpGEMMDescr_t descriptor)
{
    if (!workspace || (uintptr_t)workspace % _Alignof(uint64_t))
        return false;
    const bool read_c = include_c && (call->device_scalars || call->beta != 0.0);
    const bool read_c_offsets = read_c && call->c->offsets != NULL;
    const bool read_c_values = read_c && call->c->nnz > 0;
    struct {
        const void *data;
        uint64_t count;
        size_t width;
    } inputs[] = {
        {call->a->offsets, (uint64_t)call->a->rows + 1u, index_size(call->a->offset_type)},
        {call->a->indices, (uint64_t)call->a->nnz, index_size(call->a->index_type)},
        {call->a->values, (uint64_t)call->a->nnz, scalar_size(call->a->type)},
        {call->b->offsets, (uint64_t)call->b->rows + 1u, index_size(call->b->offset_type)},
        {call->b->indices, (uint64_t)call->b->nnz, index_size(call->b->index_type)},
        {call->b->values, (uint64_t)call->b->nnz, scalar_size(call->b->type)},
        {read_c_offsets ? call->c->offsets : NULL,
            read_c_offsets ? (uint64_t)call->c->rows + 1u : 0u,
            index_size(call->c->offset_type)},
        {read_c_values ? call->c->indices : NULL,
            read_c_values ? (uint64_t)call->c->nnz : 0u,
            index_size(call->c->index_type)},
        {read_c_values ? call->c->values : NULL,
            read_c_values ? (uint64_t)call->c->nnz : 0u,
            scalar_size(call->c->type)},
        {(const void *)(uintptr_t)call->parameters.alpha_device,
            call->parameters.alpha_device ? 1u : 0u,
            scalar_size(call->c->type)},
        {(const void *)(uintptr_t)call->parameters.beta_device,
            call->parameters.beta_device ? 1u : 0u,
            scalar_size(call->c->type)}};
    for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); ++i) {
        size_t input_size = 0;
        if (inputs[i].count &&
            (!nvk_cusparse_device_span(inputs[i].data, inputs[i].count, inputs[i].width, &input_size) ||
             nvk_cusparse_overlaps(workspace, workspace_size, inputs[i].data, input_size)))
            return false;
    }
    if (include_work1 && descriptor->workspace1 &&
        nvk_cusparse_overlaps(workspace, workspace_size, descriptor->workspace1,
                 descriptor->workspace1_size))
        return false;
    return true;
}

static bool spgemm_same_call(cusparseSpGEMMDescr_t descriptor,
                             const SpGEMMCall *call,
                             cusparseOperation_t operation_a,
                             cusparseOperation_t operation_b,
                             cudaDataType compute_type,
                             cusparseSpGEMMAlg_t algorithm,
                             bool include_c_input)
{
    cusparseSpMatDescr_t a = call->a, b = call->b, c = call->c;
    return descriptor->matrix_a == a && descriptor->matrix_b == b &&
        descriptor->matrix_c == c && descriptor->operation_a == operation_a &&
        descriptor->operation_b == operation_b && descriptor->compute_type == compute_type &&
        descriptor->algorithm == algorithm && descriptor->a_rows == a->rows &&
        descriptor->a_columns == a->columns && descriptor->a_nnz == a->nnz &&
        descriptor->b_rows == b->rows && descriptor->b_columns == b->columns &&
        descriptor->b_nnz == b->nnz && descriptor->a_offsets == a->offsets &&
        descriptor->a_indices == a->indices && descriptor->a_values == a->values &&
        descriptor->b_offsets == b->offsets && descriptor->b_indices == b->indices &&
        descriptor->b_values == b->values && descriptor->a_offset_type == a->offset_type &&
        descriptor->a_index_type == a->index_type &&
        descriptor->b_offset_type == b->offset_type &&
        descriptor->b_index_type == b->index_type && descriptor->a_base == a->base &&
        descriptor->b_base == b->base && descriptor->c_offset_type == c->offset_type &&
        descriptor->c_index_type == c->index_type && descriptor->c_base == c->base &&
        descriptor->value_type == c->type && c->rows == a->rows &&
        c->columns == b->columns &&
        (!include_c_input || (descriptor->c_input_nnz == c->nnz &&
            descriptor->c_input_offsets == c->offsets &&
            descriptor->c_input_indices == c->indices &&
            descriptor->c_input_values == c->values)) &&
        descriptor->device_scalars == call->device_scalars &&
        (call->device_scalars
            ? descriptor->alpha_device == (const void *)(uintptr_t)call->parameters.alpha_device &&
              descriptor->beta_device == (const void *)(uintptr_t)call->parameters.beta_device
            : descriptor->alpha == call->alpha && descriptor->beta == call->beta);
}

static void spgemm_bind_call(cusparseSpGEMMDescr_t descriptor,
    cusparseHandle_t handle, const SpGEMMCall *call,
    cusparseOperation_t operation_a, cusparseOperation_t operation_b,
    cudaDataType compute_type, cusparseSpGEMMAlg_t algorithm)
{
    cusparseSpMatDescr_t a = call->a, b = call->b, c = call->c;
    descriptor->context = handle->context;
    descriptor->context_id = handle->context_id;
    descriptor->handle = handle;
    descriptor->operation_a = operation_a;
    descriptor->operation_b = operation_b;
    descriptor->compute_type = compute_type;
    descriptor->algorithm = algorithm;
    descriptor->matrix_a = a;
    descriptor->matrix_b = b;
    descriptor->matrix_c = c;
    descriptor->alpha = call->alpha;
    descriptor->beta = call->beta;
    descriptor->device_scalars = call->device_scalars;
    descriptor->alpha_device = (const void *)(uintptr_t)call->parameters.alpha_device;
    descriptor->beta_device = (const void *)(uintptr_t)call->parameters.beta_device;
    descriptor->a_rows = a->rows;
    descriptor->a_columns = a->columns;
    descriptor->a_nnz = a->nnz;
    descriptor->b_rows = b->rows;
    descriptor->b_columns = b->columns;
    descriptor->b_nnz = b->nnz;
    descriptor->c_input_nnz = c->nnz;
    descriptor->a_offsets = a->offsets;
    descriptor->a_indices = a->indices;
    descriptor->a_values = a->values;
    descriptor->b_offsets = b->offsets;
    descriptor->b_indices = b->indices;
    descriptor->b_values = b->values;
    descriptor->c_input_offsets = c->offsets;
    descriptor->c_input_indices = c->indices;
    descriptor->c_input_values = c->values;
    descriptor->a_offset_type = a->offset_type;
    descriptor->a_index_type = a->index_type;
    descriptor->b_offset_type = b->offset_type;
    descriptor->b_index_type = b->index_type;
    descriptor->c_offset_type = c->offset_type;
    descriptor->c_index_type = c->index_type;
    descriptor->a_base = a->base;
    descriptor->b_base = b->base;
    descriptor->c_base = c->base;
    descriptor->value_type = c->type;
    descriptor->estimated = true;
    descriptor->work_query = false;
    descriptor->analyzed = false;
    descriptor->compute_query = false;
    descriptor->computed = false;
    descriptor->copied = false;
}

cusparseStatus_t CUSPARSEAPI cusparseSpGEMM_createDescr(
    cusparseSpGEMMDescr_t *out)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!out)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *out = NULL;
    cusparseSpGEMMDescr_t descriptor = calloc(1, sizeof(*descriptor));
    if (!descriptor)
        return CUSPARSE_STATUS_ALLOC_FAILED;
    descriptor->next = spgemm_descriptors;
    spgemm_descriptors = descriptor;
    *out = descriptor;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSpGEMM_destroyDescr(
    cusparseSpGEMMDescr_t candidate)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    cusparseSpGEMMDescr_t *link;
    FIND_LINK(link, spgemm_descriptors, candidate);
    if (!*link)
        return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseSpGEMMDescr_t descriptor = *link;
    if (descriptor->handle && !spgemm_descriptor_context(descriptor, NULL))
        return CUSPARSE_STATUS_NOT_INITIALIZED;
    spgemm_release_buffers(descriptor);
    *link = descriptor->next;
    free(descriptor);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSpGEMM_getNumProducts(
    cusparseSpGEMMDescr_t descriptor, int64_t *num_products)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!num_products || !spgemm_descriptor_context(descriptor, NULL) ||
        !descriptor->analyzed)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *num_products = descriptor->num_products;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSpGEMM_workEstimation(
    cusparseHandle_t handle, cusparseOperation_t operation_a,
    cusparseOperation_t operation_b, const void *alpha,
    cusparseConstSpMatDescr_t matrix_a, cusparseConstSpMatDescr_t matrix_b,
    const void *beta, cusparseSpMatDescr_t matrix_c, cudaDataType compute_type,
    cusparseSpGEMMAlg_t algorithm, cusparseSpGEMMDescr_t descriptor,
    size_t *buffer_size, void *workspace)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!buffer_size)
        return CUSPARSE_STATUS_INVALID_VALUE;
    SpGEMMCall call;
    cusparseStatus_t status = validate_spgemm(handle, operation_a, operation_b,
        alpha, matrix_a, matrix_b, beta, matrix_c, compute_type, algorithm,
        descriptor, &call);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;

    if (descriptor->estimated && descriptor->computed)
        spgemm_release_buffers(descriptor);
    if (descriptor->estimated && !descriptor->computed &&
        !spgemm_same_call(descriptor, &call, operation_a, operation_b,
                          compute_type, algorithm, true))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (!descriptor->estimated || descriptor->computed)
        spgemm_bind_call(descriptor, handle, &call, operation_a, operation_b,
                         compute_type, algorithm);
    size_t marker_offset, row_counts_offset, state_offset, required;
    if (!spgemm_work_layout(call.c, &marker_offset, &row_counts_offset,
                            &state_offset, &required))
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (!workspace) {
        *buffer_size = required;
        return CUSPARSE_STATUS_SUCCESS;
    }
    if (*buffer_size < required)
        return CUSPARSE_STATUS_INVALID_VALUE;
    size_t workspace_span = 0;
    if (!nvk_cusparse_device_span(workspace, required, 1, &workspace_span) ||
        workspace_span != required ||
        !spgemm_workspace_separate(&call, workspace, required, true, false,
                                   descriptor))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (descriptor->analyzed) {
        if (descriptor->workspace1 != workspace)
            return CUSPARSE_STATUS_INVALID_VALUE;
        *buffer_size = required;
        return CUSPARSE_STATUS_SUCCESS;
    }
    descriptor->workspace1 = workspace;
    descriptor->workspace1_size = required;
    descriptor->marker = (CUdeviceptr)((uintptr_t)workspace + marker_offset);
    descriptor->row_counts = (CUdeviceptr)((uintptr_t)workspace + row_counts_offset);
    descriptor->state = (CUdeviceptr)((uintptr_t)workspace + state_offset);
    descriptor->marker_bytes = (size_t)call.c->columns * sizeof(uint32_t);
    descriptor->row_counts_bytes = ((size_t)call.c->rows + 1u) * sizeof(uint64_t);
    nvk_cusparse_spgemm_params parameters = call.parameters;
    parameters.phase = NVK_SPGEMM_COUNT;
    parameters.marker = descriptor->marker;
    parameters.row_counts = descriptor->row_counts;
    parameters.state = descriptor->state;
    status = spgemm_launch(handle, &parameters);
    if (status != CUSPARSE_STATUS_SUCCESS) {
        return status;
    }
    CUresult result = cuStreamSynchronize((CUstream)handle->stream);
    if (result != CUDA_SUCCESS)
        return from_driver(result);
    nvk_cusparse_spgemm_state device_state = {0};
    result = cuMemcpyDtoH_v2(&device_state, descriptor->state, sizeof(device_state));
    if (result != CUDA_SUCCESS)
        return from_driver(result);
    if (device_state.status)
        return device_state.status == 5 ? CUSPARSE_STATUS_NOT_SUPPORTED
                                       : CUSPARSE_STATUS_INVALID_VALUE;
    uint64_t output_nnz = 0;
    result = cuMemcpyDtoH_v2(&output_nnz,
        descriptor->row_counts + (uint64_t)call.c->rows * sizeof(uint64_t),
        sizeof(output_nnz));
    if (result != CUDA_SUCCESS)
        return from_driver(result);
    if (output_nnz > INT64_MAX - call.c->base ||
        (call.c->offset_type == CUSPARSE_INDEX_32I &&
         output_nnz > (uint64_t)INT32_MAX - call.c->base) ||
        output_nnz > SIZE_MAX / index_size(call.c->index_type) ||
        output_nnz > SIZE_MAX / scalar_size(compute_type))
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    descriptor->result_nnz = (int64_t)output_nnz;
    descriptor->num_products = device_state.products;
    descriptor->analyzed = true;
    *buffer_size = required;
    return CUSPARSE_STATUS_SUCCESS;
}

static cusparseStatus_t spgemm_launch(cusparseHandle_t handle,
    nvk_cusparse_spgemm_params *parameters)
{
    cusparseStatus_t status = prepare_kernel(handle, SPGEMM_KERNEL);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    void *arguments[] = {parameters};
    return from_driver(cuLaunchKernel(handle->kernels[SPGEMM_KERNEL].function,
        1, 1, 1, 1, 1, 1, 0, (CUstream)handle->stream, arguments, NULL));
}

cusparseStatus_t CUSPARSEAPI cusparseSpGEMM_compute(
    cusparseHandle_t handle, cusparseOperation_t operation_a,
    cusparseOperation_t operation_b, const void *alpha,
    cusparseConstSpMatDescr_t matrix_a, cusparseConstSpMatDescr_t matrix_b,
    const void *beta, cusparseSpMatDescr_t matrix_c, cudaDataType compute_type,
    cusparseSpGEMMAlg_t algorithm, cusparseSpGEMMDescr_t descriptor,
    size_t *buffer_size, void *workspace)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    if (!buffer_size)
        return CUSPARSE_STATUS_INVALID_VALUE;
    SpGEMMCall call;
    cusparseStatus_t status = validate_spgemm(handle, operation_a, operation_b,
        alpha, matrix_a, matrix_b, beta, matrix_c, compute_type, algorithm,
        descriptor, &call);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (!descriptor->estimated || !descriptor->analyzed ||
        descriptor->handle != handle ||
        !spgemm_same_call(descriptor, &call, operation_a, operation_b,
                          compute_type, algorithm, !descriptor->computed))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (descriptor->computed)
        return CUSPARSE_STATUS_INVALID_VALUE;
    size_t offsets_offset, indices_offset, values_offset;
    size_t offsets_bytes, indices_bytes, values_bytes, required;
    if (!spgemm_output_layout(call.c, descriptor->result_nnz,
        &offsets_offset, &indices_offset, &values_offset, &offsets_bytes,
        &indices_bytes, &values_bytes, &required))
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (!workspace) {
        *buffer_size = required;
        return CUSPARSE_STATUS_SUCCESS;
    }
    if (*buffer_size < required)
        return CUSPARSE_STATUS_INVALID_VALUE;
    size_t workspace_span = 0;
    if (!nvk_cusparse_device_span(workspace, required, 1, &workspace_span) ||
        workspace_span != required ||
        !spgemm_workspace_separate(&call, workspace, required, true, true,
                                   descriptor))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (!descriptor->workspace1 ||
        !descriptor->workspace1_size ||
        nvk_cusparse_overlaps(workspace, required, descriptor->workspace1,
                 descriptor->workspace1_size))
        return CUSPARSE_STATUS_INVALID_VALUE;

    spgemm_release_results(descriptor);
    descriptor->workspace2 = workspace;
    descriptor->workspace2_size = required;
    descriptor->result_offsets_offset = offsets_offset;
    descriptor->result_indices_offset = indices_offset;
    descriptor->result_values_offset = values_offset;
    descriptor->result_offsets_bytes = offsets_bytes;
    descriptor->result_indices_bytes = indices_bytes;
    descriptor->result_values_bytes = values_bytes;
    descriptor->result_offsets = (CUdeviceptr)((uintptr_t)workspace + offsets_offset);
    descriptor->result_indices = (CUdeviceptr)((uintptr_t)workspace + indices_offset);
    descriptor->result_values = (CUdeviceptr)((uintptr_t)workspace + values_offset);
    *buffer_size = required;
    nvk_cusparse_spgemm_params parameters = call.parameters;
    parameters.phase = NVK_SPGEMM_EMIT;
    parameters.marker = descriptor->marker;
    parameters.row_counts = descriptor->row_counts;
    parameters.state = descriptor->state;
    parameters.output_offsets = descriptor->result_offsets;
    parameters.output_indices = descriptor->result_indices;
    parameters.output_values = descriptor->result_values;
    CUresult result = cuMemsetD8_v2(descriptor->state, 0,
                                    sizeof(nvk_cusparse_spgemm_state));
    if (result != CUDA_SUCCESS) {
        spgemm_release_results(descriptor);
        return from_driver(result);
    }
    status = spgemm_launch(handle, &parameters);
    if (status != CUSPARSE_STATUS_SUCCESS) {
        spgemm_release_results(descriptor);
        return status;
    }
    result = cuStreamSynchronize((CUstream)handle->stream);
    if (result != CUDA_SUCCESS) {
        spgemm_release_results(descriptor);
        return from_driver(result);
    }
    nvk_cusparse_spgemm_state device_state = {0};
    memset(&device_state, 0, sizeof(device_state));
    result = cuMemcpyDtoH_v2(&device_state, descriptor->state, sizeof(device_state));
    if (result != CUDA_SUCCESS) {
        spgemm_release_results(descriptor);
        return from_driver(result);
    }
    if (device_state.status) {
        spgemm_release_results(descriptor);
        return CUSPARSE_STATUS_INVALID_VALUE;
    }
    call.c->nnz = descriptor->result_nnz;
    descriptor->computed = true;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSpGEMM_copy(
    cusparseHandle_t handle, cusparseOperation_t operation_a,
    cusparseOperation_t operation_b, const void *alpha,
    cusparseConstSpMatDescr_t matrix_a, cusparseConstSpMatDescr_t matrix_b,
    const void *beta, cusparseSpMatDescr_t matrix_c, cudaDataType compute_type,
    cusparseSpGEMMAlg_t algorithm, cusparseSpGEMMDescr_t descriptor)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    SpGEMMCall call;
    cusparseStatus_t status = validate_spgemm(handle, operation_a, operation_b,
        alpha, matrix_a, matrix_b, beta, matrix_c, compute_type, algorithm,
        descriptor, &call);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (!descriptor->computed || descriptor->handle != handle ||
        !spgemm_same_call(descriptor, &call, operation_a, operation_b,
                          compute_type, algorithm, false) ||
        call.c->nnz != descriptor->result_nnz || !descriptor->workspace2 ||
        !descriptor->workspace2_size)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (!call.c->offsets || (descriptor->result_nnz &&
        (!call.c->indices || !call.c->values)))
        return CUSPARSE_STATUS_INVALID_VALUE;
    size_t offsets_span = 0, indices_span = 0, values_span = 0;
    if (!nvk_cusparse_device_span(call.c->offsets, (uint64_t)call.c->rows + 1u,
                     index_size(call.c->offset_type), &offsets_span) ||
        !nvk_cusparse_device_span(call.c->indices, (uint64_t)descriptor->result_nnz,
                     index_size(call.c->index_type), &indices_span) ||
        !nvk_cusparse_device_span(call.c->values, (uint64_t)descriptor->result_nnz,
                     scalar_size(compute_type), &values_span) ||
        nvk_cusparse_overlaps(call.c->offsets, offsets_span, call.c->indices, indices_span) ||
        nvk_cusparse_overlaps(call.c->offsets, offsets_span, call.c->values, values_span) ||
        nvk_cusparse_overlaps(call.c->indices, indices_span, call.c->values, values_span) ||
        nvk_cusparse_overlaps(call.c->offsets, offsets_span, descriptor->workspace2,
                 descriptor->workspace2_size) ||
        nvk_cusparse_overlaps(call.c->indices, indices_span, descriptor->workspace2,
                 descriptor->workspace2_size) ||
        nvk_cusparse_overlaps(call.c->values, values_span, descriptor->workspace2,
                 descriptor->workspace2_size))
        return CUSPARSE_STATUS_INVALID_VALUE;

    CUresult result = cuMemcpyDtoDAsync_v2((CUdeviceptr)(uintptr_t)call.c->offsets,
        descriptor->result_offsets, descriptor->result_offsets_bytes,
        (CUstream)handle->stream);
    if (result == CUDA_SUCCESS && descriptor->result_indices_bytes)
        result = cuMemcpyDtoDAsync_v2((CUdeviceptr)(uintptr_t)call.c->indices,
            descriptor->result_indices, descriptor->result_indices_bytes,
            (CUstream)handle->stream);
    if (result == CUDA_SUCCESS && descriptor->result_values_bytes)
        result = cuMemcpyDtoDAsync_v2((CUdeviceptr)(uintptr_t)call.c->values,
            descriptor->result_values, descriptor->result_values_bytes,
            (CUstream)handle->stream);
    if (result == CUDA_SUCCESS)
        descriptor->copied = true;
    return from_driver(result);
}
