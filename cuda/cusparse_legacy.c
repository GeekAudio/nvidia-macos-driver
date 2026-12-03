#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cusparse_internal.h"
#include "kernels/cusparse/legacy_abi.h"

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
    NVK_CUSPARSE_LOCK_SCOPE;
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
    NVK_CUSPARSE_LOCK_SCOPE;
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
    NVK_CUSPARSE_LOCK_SCOPE;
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
    NVK_CUSPARSE_LOCK_SCOPE;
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
    NVK_CUSPARSE_LOCK_SCOPE;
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
    NVK_CUSPARSE_LOCK_SCOPE;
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
    NVK_CUSPARSE_LOCK_SCOPE;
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
    NVK_CUSPARSE_LOCK_SCOPE;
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
    NVK_CUSPARSE_LOCK_SCOPE;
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
    NVK_CUSPARSE_LOCK_SCOPE;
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
    CUfunction csrgeam2_count;
    CUfunction csrgeam2_scan;
    CUfunction csrgeam2_s;
    CUfunction csrgeam2_d;
    CUfunction csrgeam2_c;
    CUfunction csrgeam2_z;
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
    if (result == CUDA_SUCCESS) {
        // Keep the first legacy entry points usable with an older cubin, while
        // exposing CSRGEAM2 only when its complete kernel family is present.
        (void)cuModuleGetFunction(&loaded->csrgeam2_count, loaded->module,
                                  "nvk_cusparse_csrgeam2_count");
        (void)cuModuleGetFunction(&loaded->csrgeam2_scan, loaded->module,
                                  "nvk_cusparse_csrgeam2_scan");
        (void)cuModuleGetFunction(&loaded->csrgeam2_s, loaded->module,
                                  "nvk_cusparse_scsrgeam2");
        (void)cuModuleGetFunction(&loaded->csrgeam2_d, loaded->module,
                                  "nvk_cusparse_dcsrgeam2");
        (void)cuModuleGetFunction(&loaded->csrgeam2_c, loaded->module,
                                  "nvk_cusparse_ccsrgeam2");
        (void)cuModuleGetFunction(&loaded->csrgeam2_z, loaded->module,
                                  "nvk_cusparse_zcsrgeam2");
    }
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
    NVK_CUSPARSE_LOCK_SCOPE;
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
    NVK_CUSPARSE_LOCK_SCOPE;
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

typedef enum {
    GEAM2_F32,
    GEAM2_F64,
    GEAM2_C32,
    GEAM2_C64
} Geam2Type;

typedef struct {
    cudaStream_t stream;
    cusparsePointerMode_t pointer_mode;
    cusparseIndexBase_t base_a, base_b, base_c;
    size_t row_bytes, col_a_bytes, col_b_bytes;
} Geam2Inputs;

typedef struct {
    bool on_device;
    const void *alpha_device;
    const void *beta_device;
    double alpha_real, alpha_imag;
    double beta_real, beta_imag;
} Geam2Scalars;

cusparseStatus_t nvk_cusparse_legacy_general_base(
    cusparseMatDescr_t descriptor, cusparseIndexBase_t *base)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    bool found = false;
    cusparseMatrixType_t type = CUSPARSE_MATRIX_TYPE_GENERAL;
    pthread_mutex_lock(&descriptor_lock);
    cusparseMatDescr_t *link = descriptor_link(descriptor);
    if (descriptor && *link) {
        *base = (*link)->index_base;
        type = (*link)->type;
        found = true;
    }
    pthread_mutex_unlock(&descriptor_lock);
    if (!found)
        return CUSPARSE_STATUS_INVALID_VALUE;
    return type == CUSPARSE_MATRIX_TYPE_GENERAL
        ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED;
}

static size_t geam2_scalar_size(Geam2Type type)
{
    switch (type) {
    case GEAM2_F32: return sizeof(float);
    case GEAM2_F64: return sizeof(double);
    case GEAM2_C32: return sizeof(cuComplex);
    case GEAM2_C64: return sizeof(cuDoubleComplex);
    }
    return 0;
}

static size_t geam2_value_size(Geam2Type type)
{
    return geam2_scalar_size(type);
}

static bool geam2_read_host_scalar(const void *pointer, Geam2Type type,
                                  double *real, double *imag)
{
    union {
        float f32[2];
        double f64[2];
    } value;
    mach_vm_size_t copied = 0;
    const size_t width = geam2_scalar_size(type);
    if (!pointer || !width ||
        mach_vm_read_overwrite(mach_task_self(),
            (mach_vm_address_t)(uintptr_t)pointer, width,
            (mach_vm_address_t)(uintptr_t)&value, &copied) != KERN_SUCCESS ||
        copied != width)
        return false;
    switch (type) {
    case GEAM2_F32:
        *real = value.f32[0];
        *imag = 0.0;
        return true;
    case GEAM2_F64:
        *real = value.f64[0];
        *imag = 0.0;
        return true;
    case GEAM2_C32:
        *real = value.f32[0];
        *imag = value.f32[1];
        return true;
    case GEAM2_C64:
        *real = value.f64[0];
        *imag = value.f64[1];
        return true;
    }
    return false;
}

static cusparseStatus_t geam2_validate_inputs(
    cusparseHandle_t handle, int m, int n,
    const cusparseMatDescr_t descr_a, int nnz_a,
    const int *row_a, const int *col_a,
    const cusparseMatDescr_t descr_b, int nnz_b,
    const int *row_b, const int *col_b,
    const cusparseMatDescr_t descr_c, Geam2Inputs *inputs)
{
    if (!inputs || !handle || m < 0 || n < 0 || nnz_a < 0 || nnz_b < 0)
        return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseStatus_t status = validate_handle_and_stream(handle, &inputs->stream);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    status = cusparseGetPointerMode(handle, &inputs->pointer_mode);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (inputs->pointer_mode != CUSPARSE_POINTER_MODE_HOST &&
        inputs->pointer_mode != CUSPARSE_POINTER_MODE_DEVICE)
        return CUSPARSE_STATUS_INVALID_VALUE;
    status = nvk_cusparse_legacy_general_base((cusparseMatDescr_t)descr_a, &inputs->base_a);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    status = nvk_cusparse_legacy_general_base((cusparseMatDescr_t)descr_b, &inputs->base_b);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    status = nvk_cusparse_legacy_general_base((cusparseMatDescr_t)descr_c, &inputs->base_c);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if ((uint64_t)m + 1 > SIZE_MAX / sizeof(int))
        return CUSPARSE_STATUS_INVALID_VALUE;
    inputs->row_bytes = ((size_t)m + 1) * sizeof(int);
    inputs->col_a_bytes = inputs->col_b_bytes = 0;
    size_t ignored = 0;
    if (!nvk_cusparse_device_span(row_a, (uint64_t)m + 1, sizeof(int), &ignored) ||
        !nvk_cusparse_device_span(row_b, (uint64_t)m + 1, sizeof(int), &ignored) ||
        !nvk_cusparse_device_span(col_a, (uint64_t)nnz_a, sizeof(int),
                                  &inputs->col_a_bytes) ||
        !nvk_cusparse_device_span(col_b, (uint64_t)nnz_b, sizeof(int),
                                  &inputs->col_b_bytes))
        return CUSPARSE_STATUS_INVALID_VALUE;
    return CUSPARSE_STATUS_SUCCESS;
}

static cusparseStatus_t geam2_validate_scalars(
    const Geam2Inputs *inputs, Geam2Type type, const void *alpha,
    const void *beta, Geam2Scalars *scalars)
{
    if (!inputs || !scalars || !alpha || !beta)
        return CUSPARSE_STATUS_INVALID_VALUE;
    *scalars = (Geam2Scalars){0};
    if (inputs->pointer_mode == CUSPARSE_POINTER_MODE_DEVICE) {
        size_t alpha_bytes = 0, beta_bytes = 0;
        if (!nvk_cusparse_device_span(alpha, 1, geam2_scalar_size(type),
                                      &alpha_bytes) ||
            !nvk_cusparse_device_span(beta, 1, geam2_scalar_size(type),
                                      &beta_bytes))
            return CUSPARSE_STATUS_INVALID_VALUE;
        scalars->on_device = true;
        scalars->alpha_device = alpha;
        scalars->beta_device = beta;
        return CUSPARSE_STATUS_SUCCESS;
    }
    if (!geam2_read_host_scalar(alpha, type, &scalars->alpha_real,
                                &scalars->alpha_imag) ||
        !geam2_read_host_scalar(beta, type, &scalars->beta_real,
                                &scalars->beta_imag))
        return CUSPARSE_STATUS_INVALID_VALUE;
    return CUSPARSE_STATUS_SUCCESS;
}

static bool geam2_workspace_size(int m, size_t *bytes)
{
    if (!bytes || m < 0)
        return false;
    if (m == 0) {
        *bytes = 0;
        return true;
    }
    if ((uint64_t)m > (SIZE_MAX - 127) / sizeof(int))
        return false;
    const size_t raw = (size_t)m * sizeof(int);
    *bytes = (raw + 127) & ~(size_t)127;
    return true;
}

static bool geam2_workspace_valid(void *workspace, size_t bytes)
{
    if (!bytes)
        return true;
    size_t actual = 0;
    return workspace && ((uintptr_t)workspace & 127u) == 0 &&
           nvk_cusparse_device_span(workspace, bytes, 1, &actual);
}

static bool geam2_workspace_disjoint(void *workspace, size_t workspace_bytes,
    const void *row_a, size_t row_bytes, const void *col_a, size_t col_a_bytes,
    const void *row_b, const void *col_b, size_t col_b_bytes,
    const void *row_c)
{
    return !nvk_cusparse_overlaps(workspace, workspace_bytes, row_a, row_bytes) &&
           !nvk_cusparse_overlaps(workspace, workspace_bytes, col_a, col_a_bytes) &&
           !nvk_cusparse_overlaps(workspace, workspace_bytes, row_b, row_bytes) &&
           !nvk_cusparse_overlaps(workspace, workspace_bytes, col_b, col_b_bytes) &&
           !nvk_cusparse_overlaps(workspace, workspace_bytes, row_c, row_bytes);
}

static unsigned int geam2_blocks(uint64_t count)
{
    uint64_t blocks = (count + LEGACY_THREADS - 1) / LEGACY_THREADS;
    if (!blocks)
        return 1;
    return blocks > 65535 ? 65535u : (unsigned int)blocks;
}

static cusparseStatus_t geam2_buffer_size_ext(
    cusparseHandle_t handle, int m, int n, const void *alpha,
    const cusparseMatDescr_t descr_a, int nnz_a, const void *values_a,
    const int *row_a, const int *col_a, const void *beta,
    const cusparseMatDescr_t descr_b, int nnz_b, const void *values_b,
    const int *row_b, const int *col_b, const cusparseMatDescr_t descr_c,
    size_t *size_in_bytes, Geam2Type type)
{
    if (!size_in_bytes)
        return CUSPARSE_STATUS_INVALID_VALUE;
    Geam2Inputs inputs;
    cusparseStatus_t status = geam2_validate_inputs(handle, m, n,
        descr_a, nnz_a, row_a, col_a, descr_b, nnz_b, row_b, col_b,
        descr_c, &inputs);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    Geam2Scalars scalars;
    status = geam2_validate_scalars(&inputs, type, alpha, beta, &scalars);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    size_t value_bytes = 0;
    if (!nvk_cusparse_device_span(values_a, (uint64_t)nnz_a,
                                  geam2_value_size(type), &value_bytes) ||
        !nvk_cusparse_device_span(values_b, (uint64_t)nnz_b,
                                  geam2_value_size(type), &value_bytes))
        return CUSPARSE_STATUS_INVALID_VALUE;
    size_t required = 0;
    if (!geam2_workspace_size(m, &required))
        return CUSPARSE_STATUS_INVALID_VALUE;
    *size_in_bytes = required;
    return CUSPARSE_STATUS_SUCCESS;
}

#define DEFINE_CSRGEAM2_BUFFER_SIZE(NAME, TYPE, KIND) \
cusparseStatus_t CUSPARSEAPI NAME( \
    cusparseHandle_t handle, int m, int n, const TYPE *alpha, \
    const cusparseMatDescr_t descr_a, int nnz_a, const TYPE *values_a, \
    const int *row_a, const int *col_a, const TYPE *beta, \
    const cusparseMatDescr_t descr_b, int nnz_b, const TYPE *values_b, \
    const int *row_b, const int *col_b, const cusparseMatDescr_t descr_c, \
    const TYPE *values_c, const int *row_c, const int *col_c, \
    size_t *size_in_bytes) \
{ \
    NVK_CUSPARSE_LOCK_SCOPE; \
    (void)values_c; (void)row_c; (void)col_c; \
    return geam2_buffer_size_ext(handle, m, n, alpha, descr_a, nnz_a, \
        values_a, row_a, col_a, beta, descr_b, nnz_b, values_b, row_b, \
        col_b, descr_c, size_in_bytes, KIND); \
}

DEFINE_CSRGEAM2_BUFFER_SIZE(cusparseScsrgeam2_bufferSizeExt, float, GEAM2_F32)
DEFINE_CSRGEAM2_BUFFER_SIZE(cusparseDcsrgeam2_bufferSizeExt, double, GEAM2_F64)
DEFINE_CSRGEAM2_BUFFER_SIZE(cusparseCcsrgeam2_bufferSizeExt, cuComplex, GEAM2_C32)
DEFINE_CSRGEAM2_BUFFER_SIZE(cusparseZcsrgeam2_bufferSizeExt, cuDoubleComplex, GEAM2_C64)

cusparseStatus_t CUSPARSEAPI cusparseXcsrgeam2Nnz(
    cusparseHandle_t handle, int m, int n,
    const cusparseMatDescr_t descr_a, int nnz_a,
    const int *row_a, const int *col_a,
    const cusparseMatDescr_t descr_b, int nnz_b,
    const int *row_b, const int *col_b,
    const cusparseMatDescr_t descr_c, int *row_c,
    int *nnz_total_dev_host_ptr, void *workspace)
{
    NVK_CUSPARSE_LOCK_SCOPE;
    Geam2Inputs inputs;
    cusparseStatus_t status = geam2_validate_inputs(handle, m, n,
        descr_a, nnz_a, row_a, col_a, descr_b, nnz_b, row_b, col_b,
        descr_c, &inputs);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    size_t required = 0, row_c_bytes = 0, total_bytes = 0;
    if (!geam2_workspace_size(m, &required) ||
        !nvk_cusparse_device_span(row_c, (uint64_t)m + 1, sizeof(int),
                                  &row_c_bytes) ||
        !geam2_workspace_valid(workspace, required) ||
        !geam2_workspace_disjoint(workspace, required, row_a, inputs.row_bytes,
            col_a, inputs.col_a_bytes, row_b, col_b, inputs.col_b_bytes, row_c) ||
        (int64_t)nnz_a + nnz_b > INT_MAX - (int64_t)inputs.base_c ||
        nvk_cusparse_overlaps(row_c, row_c_bytes, row_a, inputs.row_bytes) ||
        nvk_cusparse_overlaps(row_c, row_c_bytes, row_b, inputs.row_bytes) ||
        nvk_cusparse_overlaps(row_c, row_c_bytes, col_a, inputs.col_a_bytes) ||
        nvk_cusparse_overlaps(row_c, row_c_bytes, col_b, inputs.col_b_bytes))
        return CUSPARSE_STATUS_INVALID_VALUE;
    int *nnz_device = NULL;
    if (nnz_total_dev_host_ptr &&
        inputs.pointer_mode == CUSPARSE_POINTER_MODE_DEVICE) {
        if (!nvk_cusparse_device_span(nnz_total_dev_host_ptr, 1, sizeof(int),
                                      &total_bytes) ||
            nvk_cusparse_overlaps(nnz_total_dev_host_ptr, total_bytes,
                                  workspace, required) ||
            nvk_cusparse_overlaps(nnz_total_dev_host_ptr, total_bytes,
                                  row_c, row_c_bytes) ||
            nvk_cusparse_overlaps(nnz_total_dev_host_ptr, total_bytes,
                                  row_a, inputs.row_bytes) ||
            nvk_cusparse_overlaps(nnz_total_dev_host_ptr, total_bytes,
                                  row_b, inputs.row_bytes) ||
            nvk_cusparse_overlaps(nnz_total_dev_host_ptr, total_bytes,
                                  col_a, inputs.col_a_bytes) ||
            nvk_cusparse_overlaps(nnz_total_dev_host_ptr, total_bytes,
                                  col_b, inputs.col_b_bytes))
            return CUSPARSE_STATUS_INVALID_VALUE;
        nnz_device = nnz_total_dev_host_ptr;
    }
    LegacyKernelSet *kernels = NULL;
    status = prepare_legacy_kernels(&kernels);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    if (!kernels->csrgeam2_count || !kernels->csrgeam2_scan)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (m > 0) {
        nvk_cusparse_geam2_count_params count_params = {
            .rows = m,
            .nnz_a = nnz_a,
            .nnz_b = nnz_b,
            .base_a = inputs.base_a,
            .base_b = inputs.base_b,
            .row_a = row_a,
            .col_a = col_a,
            .row_b = row_b,
            .col_b = col_b,
            .row_counts = workspace
        };
        void *count_arguments[] = {&count_params};
        CUresult result = cuLaunchKernel(kernels->csrgeam2_count,
            geam2_blocks((uint64_t)m), 1, 1, LEGACY_THREADS, 1, 1, 0,
            (CUstream)inputs.stream, count_arguments, NULL);
        if (result != CUDA_SUCCESS)
            return status_from_driver(result);
    }
    nvk_cusparse_geam2_scan_params scan_params = {
        .rows = m,
        .base_c = inputs.base_c,
        .row_counts = workspace,
        .row_c = row_c,
        .nnz_device = nnz_device
    };
    void *scan_arguments[] = {&scan_params};
    status = status_from_driver(cuLaunchKernel(kernels->csrgeam2_scan,
        1, 1, 1, 1, 1, 1, 0, (CUstream)inputs.stream, scan_arguments, NULL));
    if (status != CUSPARSE_STATUS_SUCCESS || !nnz_total_dev_host_ptr ||
        inputs.pointer_mode == CUSPARSE_POINTER_MODE_DEVICE)
        return status;

    int total = 0;
    if (m > 0) {
        CUresult result = cuStreamSynchronize((CUstream)inputs.stream);
        if (result == CUDA_SUCCESS)
            result = cuMemcpyDtoH_v2(&total,
                (CUdeviceptr)(uintptr_t)(row_c + m), sizeof(total));
        if (result != CUDA_SUCCESS)
            return status_from_driver(result);
        total -= inputs.base_c;
    }
    return mach_vm_write(mach_task_self(),
        (mach_vm_address_t)(uintptr_t)nnz_total_dev_host_ptr,
        (vm_offset_t)(uintptr_t)&total, sizeof(total)) == KERN_SUCCESS
        ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_INVALID_VALUE;
}

static size_t geam2_output_capacity(const void *pointer, size_t width,
                                    size_t upper_bound)
{
    const CUdeviceptr address = (uintptr_t)pointer;
    CUdeviceptr base = 0;
    size_t allocation = 0;
    if (!pointer || address % width ||
        cuMemGetAddressRange_v2(&base, &allocation, address) != CUDA_SUCCESS ||
        address < base || address - base >= allocation)
        return 0;
    const size_t available = (allocation - (size_t)(address - base)) / width;
    return available < upper_bound ? available : upper_bound;
}

static cusparseStatus_t geam2_numeric(
    cusparseHandle_t handle, int m, int n, const void *alpha,
    const cusparseMatDescr_t descr_a, int nnz_a, const void *values_a,
    const int *row_a, const int *col_a, const void *beta,
    const cusparseMatDescr_t descr_b, int nnz_b, const void *values_b,
    const int *row_b, const int *col_b, const cusparseMatDescr_t descr_c,
    void *values_c, int *row_c, int *col_c, void *workspace, Geam2Type type)
{
    Geam2Inputs inputs;
    cusparseStatus_t status = geam2_validate_inputs(handle, m, n,
        descr_a, nnz_a, row_a, col_a, descr_b, nnz_b, row_b, col_b,
        descr_c, &inputs);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    Geam2Scalars scalars;
    status = geam2_validate_scalars(&inputs, type, alpha, beta, &scalars);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;

    size_t values_a_bytes = 0, values_b_bytes = 0, row_c_bytes = 0;
    size_t value_c_bytes = 0, col_c_bytes = 0, workspace_bytes = 0;
    if (!nvk_cusparse_device_span(values_a, (uint64_t)nnz_a,
                                  geam2_value_size(type), &values_a_bytes) ||
        !nvk_cusparse_device_span(values_b, (uint64_t)nnz_b,
                                  geam2_value_size(type), &values_b_bytes) ||
        !nvk_cusparse_device_span(row_c, (uint64_t)m + 1, sizeof(int),
                                  &row_c_bytes) ||
        !geam2_workspace_size(m, &workspace_bytes) ||
        !geam2_workspace_valid(workspace, workspace_bytes) ||
        !geam2_workspace_disjoint(workspace, workspace_bytes, row_a,
            inputs.row_bytes, col_a, inputs.col_a_bytes, row_b, col_b,
            inputs.col_b_bytes, row_c))
        return CUSPARSE_STATUS_INVALID_VALUE;
    const size_t value_width = geam2_value_size(type);
    const size_t upper_bound = (size_t)nnz_a + (size_t)nnz_b;
    if (upper_bound > INT_MAX - (size_t)inputs.base_c)
        return CUSPARSE_STATUS_INVALID_VALUE;
    const size_t value_capacity = upper_bound
        ? geam2_output_capacity(values_c, value_width, upper_bound) : 0;
    const size_t index_capacity = upper_bound
        ? geam2_output_capacity(col_c, sizeof(int), upper_bound) : 0;
    const size_t output_capacity = value_capacity < index_capacity
        ? value_capacity : index_capacity;
    if (upper_bound && !output_capacity)
        return CUSPARSE_STATUS_INVALID_VALUE;
    value_c_bytes = output_capacity * value_width;
    col_c_bytes = output_capacity * sizeof(int);
    if (nvk_cusparse_overlaps(row_c, row_c_bytes, row_a, inputs.row_bytes) ||
        nvk_cusparse_overlaps(row_c, row_c_bytes, row_b, inputs.row_bytes) ||
        nvk_cusparse_overlaps(row_c, row_c_bytes, col_a, inputs.col_a_bytes) ||
        nvk_cusparse_overlaps(row_c, row_c_bytes, col_b, inputs.col_b_bytes) ||
        nvk_cusparse_overlaps(values_c, value_c_bytes, values_a, values_a_bytes) ||
        nvk_cusparse_overlaps(values_c, value_c_bytes, values_b, values_b_bytes) ||
        nvk_cusparse_overlaps(values_c, value_c_bytes, row_a, inputs.row_bytes) ||
        nvk_cusparse_overlaps(values_c, value_c_bytes, row_b, inputs.row_bytes) ||
        nvk_cusparse_overlaps(values_c, value_c_bytes, col_a, inputs.col_a_bytes) ||
        nvk_cusparse_overlaps(values_c, value_c_bytes, col_b, inputs.col_b_bytes) ||
        nvk_cusparse_overlaps(col_c, col_c_bytes, col_a, inputs.col_a_bytes) ||
        nvk_cusparse_overlaps(col_c, col_c_bytes, col_b, inputs.col_b_bytes) ||
        nvk_cusparse_overlaps(col_c, col_c_bytes, row_a, inputs.row_bytes) ||
        nvk_cusparse_overlaps(col_c, col_c_bytes, row_b, inputs.row_bytes) ||
        nvk_cusparse_overlaps(col_c, col_c_bytes, values_a, values_a_bytes) ||
        nvk_cusparse_overlaps(col_c, col_c_bytes, values_b, values_b_bytes) ||
        nvk_cusparse_overlaps(row_c, row_c_bytes, values_c, value_c_bytes) ||
        nvk_cusparse_overlaps(row_c, row_c_bytes, col_c, col_c_bytes) ||
        nvk_cusparse_overlaps(values_c, value_c_bytes, col_c, col_c_bytes))
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (scalars.on_device) {
        size_t alpha_bytes = 0, beta_bytes = 0;
        if (!nvk_cusparse_device_span(scalars.alpha_device, 1,
                geam2_scalar_size(type), &alpha_bytes) ||
            !nvk_cusparse_device_span(scalars.beta_device, 1,
                geam2_scalar_size(type), &beta_bytes) ||
            nvk_cusparse_overlaps(scalars.alpha_device, alpha_bytes,
                                  values_c, value_c_bytes) ||
            nvk_cusparse_overlaps(scalars.beta_device, beta_bytes,
                                  values_c, value_c_bytes) ||
            nvk_cusparse_overlaps(scalars.alpha_device, alpha_bytes,
                                  col_c, col_c_bytes) ||
            nvk_cusparse_overlaps(scalars.beta_device, beta_bytes,
                                  col_c, col_c_bytes) ||
            nvk_cusparse_overlaps(scalars.alpha_device, alpha_bytes,
                                  row_c, row_c_bytes) ||
            nvk_cusparse_overlaps(scalars.beta_device, beta_bytes,
                                  row_c, row_c_bytes))
            return CUSPARSE_STATUS_INVALID_VALUE;
    }
    LegacyKernelSet *kernels = NULL;
    status = prepare_legacy_kernels(&kernels);
    if (status != CUSPARSE_STATUS_SUCCESS)
        return status;
    CUfunction function = type == GEAM2_F32 ? kernels->csrgeam2_s :
        type == GEAM2_F64 ? kernels->csrgeam2_d :
        type == GEAM2_C32 ? kernels->csrgeam2_c : kernels->csrgeam2_z;
    if (!function)
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (m == 0)
        return CUSPARSE_STATUS_SUCCESS;
    nvk_cusparse_geam2_numeric_params params = {
        .rows = m,
        .base_a = inputs.base_a,
        .base_b = inputs.base_b,
        .base_c = inputs.base_c,
        .scalars_on_device = scalars.on_device ? 1 : 0,
        .nnz_a = nnz_a,
        .nnz_b = nnz_b,
        .output_capacity = (int)output_capacity,
        .row_a = row_a,
        .col_a = col_a,
        .row_b = row_b,
        .col_b = col_b,
        .row_c = row_c,
        .col_c = col_c,
        .values_a = values_a,
        .values_b = values_b,
        .values_c = values_c,
        .alpha_device = scalars.alpha_device,
        .beta_device = scalars.beta_device,
        .alpha_real = scalars.alpha_real,
        .alpha_imag = scalars.alpha_imag,
        .beta_real = scalars.beta_real,
        .beta_imag = scalars.beta_imag
    };
    void *arguments[] = {&params};
    return status_from_driver(cuLaunchKernel(function,
        geam2_blocks((uint64_t)m), 1, 1, LEGACY_THREADS, 1, 1, 0,
        (CUstream)inputs.stream, arguments, NULL));
}

#define DEFINE_CSRGEAM2_NUMERIC(NAME, TYPE, KIND) \
cusparseStatus_t CUSPARSEAPI NAME( \
    cusparseHandle_t handle, int m, int n, const TYPE *alpha, \
    const cusparseMatDescr_t descr_a, int nnz_a, const TYPE *values_a, \
    const int *row_a, const int *col_a, const TYPE *beta, \
    const cusparseMatDescr_t descr_b, int nnz_b, const TYPE *values_b, \
    const int *row_b, const int *col_b, const cusparseMatDescr_t descr_c, \
    TYPE *values_c, int *row_c, int *col_c, void *workspace) \
{ \
    NVK_CUSPARSE_LOCK_SCOPE; \
    return geam2_numeric(handle, m, n, alpha, descr_a, nnz_a, values_a, \
        row_a, col_a, beta, descr_b, nnz_b, values_b, row_b, col_b, \
        descr_c, values_c, row_c, col_c, workspace, KIND); \
}

DEFINE_CSRGEAM2_NUMERIC(cusparseScsrgeam2, float, GEAM2_F32)
DEFINE_CSRGEAM2_NUMERIC(cusparseDcsrgeam2, double, GEAM2_F64)
DEFINE_CSRGEAM2_NUMERIC(cusparseCcsrgeam2, cuComplex, GEAM2_C32)
DEFINE_CSRGEAM2_NUMERIC(cusparseZcsrgeam2, cuDoubleComplex, GEAM2_C64)
