#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "include/cusparse.h"
#include "kernels/cusparse/spmv_abi.h"
#include "kernels/cusparse/spmm_abi.h"
#include "kernels/cusparse/coo_abi.h"
#include "kernels/cusparse/spsv_abi.h"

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
       SPSV_HOST_KERNEL, SPSV_DEVICE_KERNEL, SPARSE_KERNEL_COUNT };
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

static cusparseHandle_t handles;
static cusparseSpMatDescr_t matrices;
static cusparseDnVecDescr_t vectors;
static cusparseDnMatDescr_t dense_matrices;
static cusparseSpSVDescr_t spsv_descriptors;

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

#define REQUIRE_OWNER() do { \
    CUresult result = cuInit(0); \
    if (result != CUDA_SUCCESS) return from_driver(result); \
} while (0)

#define FIND_LINK(link, head, candidate) \
    for (link = &(head); *link && *link != (candidate); link = &(*link)->next) { }

static cusparseStatus_t validate_handle(cusparseHandle_t candidate)
{
    REQUIRE_OWNER();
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
    REQUIRE_OWNER();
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
    *link = candidate->next;
    free(candidate);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseGetVersion(cusparseHandle_t handle, int *version)
{
    if (!version)
        return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseStatus_t status = validate_handle(handle);
    if (status == CUSPARSE_STATUS_SUCCESS)
        *version = CUSPARSE_VERSION;
    return status;
}

cusparseStatus_t CUSPARSEAPI cusparseGetProperty(libraryPropertyType property, int *value)
{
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
    return (unsigned)status < sizeof(errors) / sizeof(errors[0]) ? errors[status].name
                                                                 : "CUSPARSE_STATUS_UNKNOWN";
}

const char *CUSPARSEAPI cusparseGetErrorString(cusparseStatus_t status)
{
    return (unsigned)status < sizeof(errors) / sizeof(errors[0]) ? errors[status].description
                                                                 : "Unknown cuSPARSE error";
}

cusparseStatus_t CUSPARSEAPI cusparseSetStream(cusparseHandle_t handle, cudaStream_t stream)
{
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
    REQUIRE_OWNER();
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
    REQUIRE_OWNER();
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
    REQUIRE_OWNER();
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
    REQUIRE_OWNER(); \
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
    REQUIRE_OWNER();
    cusparseSpMatDescr_t matrix = matrix_record(candidate);
    if (!matrix || matrix->read_only || !values)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *values = (void *)matrix->values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSpMatSetValues(cusparseSpMatDescr_t candidate, void *values)
{
    REQUIRE_OWNER();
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
    REQUIRE_OWNER();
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
    REQUIRE_OWNER();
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
    REQUIRE_OWNER();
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
    return set_matrix_pointers(matrix, offsets, indices, values, CUSPARSE_FORMAT_CSR);
}

cusparseStatus_t CUSPARSEAPI cusparseCscSetPointers(cusparseSpMatDescr_t matrix,
    void *offsets, void *indices, void *values)
{
    return set_matrix_pointers(matrix, offsets, indices, values, CUSPARSE_FORMAT_CSC);
}

#define DEFINE_COMPRESSED_GETTER(name, descriptor_type, qualifier, expected_format, mutable) \
cusparseStatus_t CUSPARSEAPI name(descriptor_type candidate, int64_t *rows, \
    int64_t *columns, int64_t *nnz, qualifier void **offsets, qualifier void **indices, \
    qualifier void **values, cusparseIndexType_t *offset_type, cusparseIndexType_t *index_type, \
    cusparseIndexBase_t *base, cudaDataType *type) \
{ \
    REQUIRE_OWNER(); \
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
    REQUIRE_OWNER(); \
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
    REQUIRE_OWNER();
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
    REQUIRE_OWNER();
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
    if (!out)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *out = NULL;
    return create_vector(out, size, values, type, false);
}

cusparseStatus_t CUSPARSEAPI cusparseCreateConstDnVec(cusparseConstDnVecDescr_t *out,
    int64_t size, const void *values, cudaDataType type)
{
    if (!out)
        return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseDnVecDescr_t vector = NULL;
    cusparseStatus_t status = create_vector(&vector, size, values, type, true);
    *out = vector;
    return status;
}

cusparseStatus_t CUSPARSEAPI cusparseDestroyDnVec(cusparseConstDnVecDescr_t vector)
{
    REQUIRE_OWNER();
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
    REQUIRE_OWNER();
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
    REQUIRE_OWNER();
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
    REQUIRE_OWNER();
    cusparseDnVecDescr_t vector = vector_record(candidate);
    if (!vector || !values)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *values = vector->values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseDnVecGetValues(cusparseDnVecDescr_t candidate, void **values)
{
    REQUIRE_OWNER();
    cusparseDnVecDescr_t vector = vector_record(candidate);
    if (!vector || vector->read_only || !values)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *values = (void *)vector->values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseDnVecSetValues(cusparseDnVecDescr_t candidate, void *values)
{
    REQUIRE_OWNER();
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
    (void)workspace;
    // The kernels use no external scratch or cached matrix preprocessing.
    SpMV call;
    return validate_spmv(handle, op, alpha, matrix, x, beta, y, type, algorithm, &call);
}

static bool device_span(const void *data, uint64_t count, size_t width, size_t *bytes)
{
    *bytes = 0;
    if (!count)
        return true;
    if (!data || (uintptr_t)data % width || count > SIZE_MAX / width)
        return false;
    CUdeviceptr address = (uintptr_t)data, base = 0;
    size_t capacity = 0, span = (size_t)count * width;
    if (cuMemGetAddressRange_v2(&base, &capacity, address) != CUDA_SUCCESS ||
        address < base || address - base > capacity || span > capacity - (size_t)(address - base))
        return false;
    *bytes = span;
    return true;
}

static bool overlaps(const void *a, size_t as, const void *b, size_t bs)
{
    if (!as || !bs)
        return false;
    uintptr_t left = (uintptr_t)a, right = (uintptr_t)b;
    return left <= right ? right - left < as : left - right < bs;
}

static bool kernel_path(char path[PATH_MAX], const char *environment, const char *fixture)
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
                                "nvk_cusparse_spsv_device"}};
    SparseKernel *kernel = &handle->kernels[index];
    if (kernel->function)
        return CUSPARSE_STATUS_SUCCESS;
    char path[PATH_MAX];
    if (!kernel_path(path, metadata[index].environment, metadata[index].fixture))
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
        if (!device_span(alpha, 1, width, &alpha_size) || !device_span(beta, 1, width, &beta_size) ||
            overlaps(alpha, alpha_size, output, output_span) ||
            overlaps(beta, beta_size, output, output_span))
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
    if (rows && (!device_span(call->matrix->offsets, rows + 1, offset_width,
                              &offset_span) ||
                 !device_span(call->x->values, rows, width, &call->x_span) ||
                 !device_span(call->y->values, rows, width, &call->y_span)))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (!rows) {
        call->x_span = call->y_span = 0;
    }
    if (nonzeros &&
        (!device_span(call->matrix->indices, nonzeros, index_width, &index_span) ||
         !device_span(call->matrix->values, nonzeros, width, &value_span)))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (overlaps(call->matrix->offsets, offset_span, call->y->values, call->y_span) ||
        overlaps(call->matrix->indices, index_span, call->y->values, call->y_span) ||
        overlaps(call->matrix->values, value_span, call->y->values, call->y_span) ||
        (call->x->values != call->y->values &&
         overlaps(call->x->values, call->x_span, call->y->values, call->y_span)))
        return CUSPARSE_STATUS_INVALID_VALUE;

    call->values = call->matrix->values;
    call->device_alpha = handle->pointer_mode == CUSPARSE_POINTER_MODE_DEVICE;
    if (call->device_alpha) {
        size_t alpha_span = 0;
        if (!device_span(alpha, 1, width, &alpha_span) ||
            overlaps(alpha, alpha_span, call->y->values, call->y_span))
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
    if (!out)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *out = NULL;
    REQUIRE_OWNER();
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
    REQUIRE_OWNER();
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
        (!device_span(call.values, (uint64_t)call.matrix->nnz, width, &value_span) ||
         overlaps(call.values, value_span, call.y->values, call.y_span)))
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
        !device_span(new_values, (uint64_t)descriptor->nnz, width, &span))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (descriptor->nnz) {
        size_t output_span = 0;
        if (!device_span(descriptor->y->values, (uint64_t)descriptor->rows,
                         width, &output_span) ||
            overlaps(new_values, span, descriptor->y->values, output_span))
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
    if (!device_span(y->values, (uint64_t)y->size, width, &y_span))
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
            if (!device_span(inputs[i].data, inputs[i].count, inputs[i].width, &bytes) ||
                overlaps(inputs[i].data, bytes, y->values, y_span))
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
    REQUIRE_OWNER();
    cusparseSpMatDescr_t matrix = matrix_record(candidate);
    if (!matrix || !batch_count)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *batch_count = matrix->batch_count;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseCsrSetStridedBatch(cusparseSpMatDescr_t candidate,
    int batch_count, int64_t offset_stride, int64_t data_stride)
{
    REQUIRE_OWNER();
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
    REQUIRE_OWNER();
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
    if (!out)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *out = NULL;
    return create_dense_matrix(out, rows, columns, ld, values, type, order, false);
}

cusparseStatus_t CUSPARSEAPI cusparseCreateConstDnMat(cusparseConstDnMatDescr_t *out,
    int64_t rows, int64_t columns, int64_t ld, const void *values,
    cudaDataType type, cusparseOrder_t order)
{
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
    REQUIRE_OWNER();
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
    REQUIRE_OWNER(); \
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
    REQUIRE_OWNER();
    cusparseDnMatDescr_t matrix = dense_record(candidate);
    if (!matrix || matrix->read_only || !values)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *values = (void *)matrix->values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseConstDnMatGetValues(cusparseConstDnMatDescr_t candidate,
                                                        const void **values)
{
    REQUIRE_OWNER();
    cusparseDnMatDescr_t matrix = dense_record(candidate);
    if (!matrix || !values)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *values = matrix->values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseDnMatSetValues(cusparseDnMatDescr_t candidate, void *values)
{
    REQUIRE_OWNER();
    cusparseDnMatDescr_t matrix = dense_record(candidate);
    if (!matrix || matrix->read_only || (!values && matrix->rows && matrix->columns))
        return CUSPARSE_STATUS_INVALID_VALUE;
    matrix->values = values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseDnMatSetStridedBatch(cusparseDnMatDescr_t candidate,
    int batch_count, int64_t batch_stride)
{
    REQUIRE_OWNER();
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
    REQUIRE_OWNER();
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
    (void)workspace;
    SpMM plan;
    return validate_spmm(handle, op_a, op_b, alpha, a, b, beta, c, type, algorithm, &plan);
}

cusparseStatus_t CUSPARSEAPI cusparseSpMM(cusparseHandle_t handle,
    cusparseOperation_t op_a, cusparseOperation_t op_b, const void *alpha,
    cusparseConstSpMatDescr_t a, cusparseConstDnMatDescr_t b, const void *beta,
    cusparseDnMatDescr_t c, cudaDataType type, cusparseSpMMAlg_t algorithm, void *workspace)
{
    (void)workspace;
    SpMM plan;
    cusparseStatus_t status = validate_spmm(handle, op_a, op_b, alpha, a, b, beta, c, type,
                                           algorithm, &plan);
    if (status != CUSPARSE_STATUS_SUCCESS || !plan.output_tasks)
        return status;

    nvk_cusparse_spmm_params *p = &plan.parameters;
    const size_t width = scalar_size(type);
    size_t c_span;
    if (!device_span(c->values, plan.c_extent, width, &c_span))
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
            if (!device_span(inputs[i].data, inputs[i].count, inputs[i].width, &span) ||
                overlaps(inputs[i].data, span, c->values, c_span))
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
