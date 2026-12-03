#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "include/cusparse.h"
#include "kernels/cusparse/spmv_abi.h"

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

struct cusparseContext {
    CUcontext context;
    unsigned long long context_id;
    CUmodule module;
    CUfunction spmv;
    cudaStream_t stream;
    cusparsePointerMode_t pointer_mode;
    struct cusparseContext *next;
};

struct cusparseSpMatDescr {
    int64_t rows, columns, nnz;
    const void *offsets, *indices, *values;
    cusparseIndexType_t offset_type, index_type;
    cusparseIndexBase_t base;
    cusparseFormat_t format;
    cudaDataType type;
    bool read_only;
    struct cusparseSpMatDescr *next;
};

struct cusparseDnVecDescr {
    int64_t size;
    const void *values;
    cudaDataType type;
    bool read_only;
    struct cusparseDnVecDescr *next;
};

static cusparseHandle_t handles;
static cusparseSpMatDescr_t matrices;
static cusparseDnVecDescr_t vectors;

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
        if (candidate->module) {
            result = cuModuleUnload(candidate->module);
            if (result != CUDA_SUCCESS)
                return from_driver(result);
        }
    } else if (result != CUDA_SUCCESS && result != CUDA_ERROR_INVALID_CONTEXT) {
        return from_driver(result);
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
    uint64_t physical_columns = (uint64_t)(format == CUSPARSE_FORMAT_CSR ? columns : rows);
    if ((offset_type == CUSPARSE_INDEX_32I && (uint64_t)nnz + base > INT32_MAX) ||
        (index_type == CUSPARSE_INDEX_32I && physical_columns > (uint64_t)INT32_MAX + 1 - base) ||
        (offset_type == CUSPARSE_INDEX_64I && (uint64_t)nnz + base > INT64_MAX))
        return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseSpMatDescr_t matrix = calloc(1, sizeof(*matrix));
    if (!matrix)
        return CUSPARSE_STATUS_ALLOC_FAILED;
    *matrix = (struct cusparseSpMatDescr){
        .rows = rows, .columns = columns, .nnz = nnz, .offsets = offsets, .indices = indices,
        .values = values, .offset_type = offset_type, .index_type = index_type,
        .base = base, .format = format, .type = type, .read_only = read_only, .next = matrices};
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
    if (!scalar_size(type) || call->matrix->type != type || call->x->type != type ||
        call->y->type != type || (algorithm != CUSPARSE_SPMV_ALG_DEFAULT &&
        algorithm != CUSPARSE_SPMV_CSR_ALG1 && algorithm != CUSPARSE_SPMV_CSR_ALG2))
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    const bool transpose = op != CUSPARSE_OPERATION_NON_TRANSPOSE;
    if (call->x->size != (transpose ? matrix->rows : matrix->columns) ||
        call->y->size != (transpose ? matrix->columns : matrix->rows))
        return CUSPARSE_STATUS_INVALID_VALUE;
    call->csc = matrix->format == CUSPARSE_FORMAT_CSC;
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

static bool kernel_path(char path[PATH_MAX])
{
    const char *override = getenv("NVK_CUSPARSE_SPMV_CUBIN");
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
    const char *const suffixes[] = {
        "../cuda/kernels/cusparse/spmv.sm_86.cubin",
        "../kernels/cusparse/spmv.sm_86.cubin"};
    for (size_t i = 0; i < sizeof(suffixes) / sizeof(suffixes[0]); ++i) {
        int written = snprintf(path, PATH_MAX, "%.*s/%s",
            (int)(slash - info.dli_fname), info.dli_fname, suffixes[i]);
        if (written > 0 && written < PATH_MAX && access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static cusparseStatus_t prepare_kernel(cusparseHandle_t handle)
{
    if (handle->spmv)
        return CUSPARSE_STATUS_SUCCESS;
    char path[PATH_MAX];
    if (!kernel_path(path))
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    CUmodule module = NULL;
    CUfunction function = NULL;
    CUresult result = cuModuleLoad(&module, path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&function, module, "nvk_cusparse_spmv");
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return from_driver(result);
    }
    handle->module = module;
    handle->spmv = function;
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

static cusparseStatus_t launch(cusparseHandle_t handle, nvk_cusparse_spmv_params *p,
    unsigned operation, uint64_t count)
{
    if (!count)
        return CUSPARSE_STATUS_SUCCESS;
    p->operation = operation;
    uint64_t grids = (count + NVK_SPMV_THREADS - 1) / NVK_SPMV_THREADS;
    unsigned blocks = grids > 65535 ? 65535u : (unsigned)grids;
    void *args[] = {p};
    return from_driver(cuLaunchKernel(handle->spmv, blocks, 1, 1, NVK_SPMV_THREADS, 1, 1,
                                      0, (CUstream)handle->stream, args, NULL));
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

    uint64_t rows = (uint64_t)(call.csc ? matrix->columns : matrix->rows);
    uint64_t columns = (uint64_t)(call.csc ? matrix->rows : matrix->columns);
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
            {matrix->offsets, rows + 1, index_size(matrix->offset_type)},
            {matrix->indices, p.nonzeros, index_size(matrix->index_type)},
            {matrix->values, p.nonzeros, width}, {x->values, (uint64_t)x->size, width}};
        for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); ++i) {
            size_t bytes;
            if (!device_span(inputs[i].data, inputs[i].count, inputs[i].width, &bytes) ||
                overlaps(inputs[i].data, bytes, y->values, y_span))
                return CUSPARSE_STATUS_INVALID_VALUE;
        }
    }
    if (handle->pointer_mode == CUSPARSE_POINTER_MODE_DEVICE) {
        size_t alpha_size, beta_size;
        if (!device_span(alpha, 1, width, &alpha_size) || !device_span(beta, 1, width, &beta_size) ||
            overlaps(alpha, alpha_size, y->values, y_span) || overlaps(beta, beta_size, y->values, y_span))
            return CUSPARSE_STATUS_INVALID_VALUE;
        p.device_alpha = (uintptr_t)alpha;
        p.device_beta = (uintptr_t)beta;
    } else if (!read_host_scalar(alpha, type, &p.alpha) ||
               !read_host_scalar(beta, type, &p.beta)) {
        return CUSPARSE_STATUS_INVALID_VALUE;
    }

    // Validate all inputs before either launch changes y.
    unsigned flags;
    CUresult result = cuStreamGetFlags((CUstream)handle->stream, &flags);
    if (result != CUDA_SUCCESS)
        return from_driver(result);
    status = prepare_kernel(handle);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (!call.scatter)
        return launch(handle, &p, NVK_SPMV_DOT, rows);
    status = launch(handle, &p, NVK_SPMV_SCALE_OUTPUT, columns);
    if (status != CUSPARSE_STATUS_SUCCESS || !p.nonzeros)
        return status;
    return launch(handle, &p, NVK_SPMV_SCATTER, rows);
}
