#define _DARWIN_C_SOURCE 1

#include "include/cublas_v2.h"
#include "include/cuda_runtime_api.h"

#include "cuda_subset.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CUBLAS_MAGIC UINT64_C(0x4e564b4355424c41)
#define CUBLAS_GEMM_CUBIN_ENV "NVK_CUDA_GEMM_CUBIN"
#define GEMM_KERNEL_NAME "tinyblas_gemm_f32"

struct cublasContext {
    uint64_t magic;
    CUcontext context;
    CUmodule module;
    CUfunction gemm;
    pthread_t owner;
    cublasPointerMode_t pointer_mode;
    cudaStream_t stream;
    struct cublasContext *next;
};

static cublasHandle_t g_handles;

static cublasHandle_t
find_handle(cublasHandle_t candidate)
{
    for (cublasHandle_t handle = g_handles; handle; handle = handle->next)
        if (handle == candidate && handle->magic == CUBLAS_MAGIC)
            return handle;
    return NULL;
}

static cublasStatus_t
validate_handle(cublasHandle_t candidate, cublasHandle_t *handle_out)
{
    cublasHandle_t handle;
    CUcontext current = NULL;
    CUresult result = cuCtxGetCurrent(&current);

    /* The driver API rejects foreign threads before touching its mutable
     * context state. Do the same before traversing this handle registry. */
    if (result == CUDA_ERROR_NOT_SUPPORTED)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (result != CUDA_SUCCESS)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    handle = find_handle(candidate);
    if (!handle)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!pthread_equal(handle->owner, pthread_self()))
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (current != handle->context)
        return CUBLAS_STATUS_NOT_INITIALIZED;

    if (handle_out)
        *handle_out = handle;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
map_driver_error(CUresult result)
{
    if (result == CUDA_SUCCESS)
        return CUBLAS_STATUS_SUCCESS;
    if (result == CUDA_ERROR_OUT_OF_MEMORY)
        return CUBLAS_STATUS_ALLOC_FAILED;
    if (result == CUDA_ERROR_NOT_SUPPORTED)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (result == CUDA_ERROR_INVALID_VALUE || result == CUDA_ERROR_INVALID_HANDLE ||
        result == CUDA_ERROR_INVALID_CONTEXT || result == CUDA_ERROR_INVALID_DEVICE)
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_EXECUTION_FAILED;
}

static bool
size_multiply(size_t a, size_t b, size_t *result)
{
    if (a != 0 && b > SIZE_MAX / a)
        return false;
    *result = a * b;
    return true;
}

static bool
known_cuda_data_type(cudaDataType type)
{
    switch (type) {
    case CUDA_R_16F: case CUDA_C_16F:
    case CUDA_R_16BF: case CUDA_C_16BF:
    case CUDA_R_32F: case CUDA_C_32F:
    case CUDA_R_64F: case CUDA_C_64F:
    case CUDA_R_4I: case CUDA_C_4I:
    case CUDA_R_4U: case CUDA_C_4U:
    case CUDA_R_8I: case CUDA_C_8I:
    case CUDA_R_8U: case CUDA_C_8U:
    case CUDA_R_16I: case CUDA_C_16I:
    case CUDA_R_16U: case CUDA_C_16U:
    case CUDA_R_32I: case CUDA_C_32I:
    case CUDA_R_32U: case CUDA_C_32U:
    case CUDA_R_64I: case CUDA_C_64I:
    case CUDA_R_64U: case CUDA_C_64U:
    case CUDA_R_8F_E4M3: case CUDA_R_8F_E5M2:
    case CUDA_R_8F_UE8M0: case CUDA_R_6F_E2M3:
    case CUDA_R_6F_E3M2: case CUDA_R_4F_E2M1:
        return true;
    default:
        return false;
    }
}

static bool
known_compute_type(cublasComputeType_t type)
{
    switch (type) {
    case CUBLAS_COMPUTE_16F:
    case CUBLAS_COMPUTE_16F_PEDANTIC:
    case CUBLAS_COMPUTE_32F:
    case CUBLAS_COMPUTE_32F_PEDANTIC:
    case CUBLAS_COMPUTE_64F:
    case CUBLAS_COMPUTE_64F_PEDANTIC:
    case CUBLAS_COMPUTE_32I:
    case CUBLAS_COMPUTE_32I_PEDANTIC:
    case CUBLAS_COMPUTE_32F_FAST_16F:
    case CUBLAS_COMPUTE_32F_FAST_16BF:
    case CUBLAS_COMPUTE_32F_FAST_TF32:
    case CUBLAS_COMPUTE_32F_EMULATED_16BFX9:
        return true;
    default:
        return false;
    }
}

static bool
known_gemm_algorithm(cublasGemmAlgo_t algorithm)
{
    int value = (int)algorithm;
    return value == CUBLAS_GEMM_DEFAULT ||
           (value >= CUBLAS_GEMM_ALGO0 && value <= CUBLAS_GEMM_ALGO23) ||
           value == CUBLAS_GEMM_DEFAULT_TENSOR_OP ||
           (value >= CUBLAS_GEMM_ALGO0_TENSOR_OP &&
            value <= CUBLAS_GEMM_ALGO15_TENSOR_OP);
}

static bool
supported_real_type(cudaDataType type)
{
    return type == CUDA_R_32F || type == CUDA_R_16F || type == CUDA_R_16BF;
}

static bool
matrix_span(int rows, int columns, int leading_dimension, size_t element_size,
            size_t *bytes_out)
{
    size_t last_column_offset;
    size_t elements;

    if (rows <= 0 || columns <= 0 || leading_dimension < rows)
        return false;
    if (!size_multiply((size_t)(columns - 1), (size_t)leading_dimension,
                       &last_column_offset) ||
        last_column_offset > SIZE_MAX - (size_t)rows)
        return false;
    elements = last_column_offset + (size_t)rows;
    return size_multiply(elements, element_size, bytes_out);
}

static bool
device_range_contains(CUdeviceptr pointer, size_t bytes)
{
    CUdeviceptr allocation_base = 0;
    size_t allocation_size = 0;
    CUresult result;
    uint64_t offset;

    if (!pointer)
        return false;
    result = cuMemGetAddressRange_v2(&allocation_base, &allocation_size, pointer);
    if (result != CUDA_SUCCESS || pointer < allocation_base)
        return false;
    offset = pointer - allocation_base;
    return offset <= allocation_size && bytes <= allocation_size - (size_t)offset;
}

static bool
find_gemm_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/macuda/gemm.sm_86.cubin",
        "../kernels/macuda/gemm.sm_86.cubin",
        "kernels/macuda/gemm.sm_86.cubin",
        "../share/nvk-cuda/kernels/macuda/gemm.sm_86.cubin"
    };
    const char *override = getenv(CUBLAS_GEMM_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t i = 0; i < sizeof(relatives) / sizeof(relatives[0]); i++) {
        int length = snprintf(path, capacity, "%s/%s", library_path, relatives[i]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static const char *
status_name(cublasStatus_t status)
{
    switch (status) {
    case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
    case CUBLAS_STATUS_LICENSE_ERROR: return "CUBLAS_STATUS_LICENSE_ERROR";
    default: return "CUBLAS_STATUS_UNKNOWN";
    }
}

cublasStatus_t
cublasCreate_v2(cublasHandle_t *handle_out)
{
    cublasHandle_t handle;
    CUresult driver_result;
    char cubin_path[PATH_MAX];

    if (!handle_out)
        return CUBLAS_STATUS_INVALID_VALUE;
    *handle_out = NULL;

    if (cudaFree(NULL) != 0)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    handle = calloc(1, sizeof(*handle));
    if (!handle)
        return CUBLAS_STATUS_ALLOC_FAILED;

    driver_result = cuCtxGetCurrent(&handle->context);
    if (driver_result != CUDA_SUCCESS || !handle->context) {
        free(handle);
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if (!find_gemm_cubin(cubin_path, sizeof(cubin_path))) {
        free(handle);
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }

    driver_result = cuModuleLoad(&handle->module, cubin_path);
    if (driver_result == CUDA_SUCCESS)
        driver_result = cuModuleGetFunction(&handle->gemm, handle->module,
                                            GEMM_KERNEL_NAME);
    if (driver_result != CUDA_SUCCESS) {
        if (handle->module)
            (void)cuModuleUnload(handle->module);
        free(handle);
        return map_driver_error(driver_result);
    }

    handle->magic = CUBLAS_MAGIC;
    handle->owner = pthread_self();
    handle->pointer_mode = CUBLAS_POINTER_MODE_HOST;
    handle->next = g_handles;
    g_handles = handle;
    *handle_out = handle;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasDestroy_v2(cublasHandle_t candidate)
{
    cublasHandle_t handle;
    cublasStatus_t status = validate_handle(candidate, &handle);
    cublasHandle_t *link;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (cuCtxSynchronize() != CUDA_SUCCESS)
        return CUBLAS_STATUS_EXECUTION_FAILED;

    CUresult result = cuModuleUnload(handle->module);
    if (result != CUDA_SUCCESS)
        return map_driver_error(result);

    link = &g_handles;
    while (*link && *link != handle)
        link = &(*link)->next;
    if (!*link)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    *link = handle->next;
    handle->magic = 0;
    free(handle);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasSetPointerMode_v2(cublasHandle_t candidate, cublasPointerMode_t mode)
{
    cublasHandle_t handle;
    cublasStatus_t status = validate_handle(candidate, &handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (mode != CUBLAS_POINTER_MODE_HOST)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    handle->pointer_mode = mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasGetPointerMode_v2(cublasHandle_t candidate, cublasPointerMode_t *mode)
{
    cublasHandle_t handle;
    cublasStatus_t status = validate_handle(candidate, &handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (!mode)
        return CUBLAS_STATUS_INVALID_VALUE;
    *mode = handle->pointer_mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasSetStream_v2(cublasHandle_t candidate, cudaStream_t stream)
{
    cublasHandle_t handle;
    cublasStatus_t status = validate_handle(candidate, &handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (stream) {
        unsigned int flags = 0;
        CUresult result = cuStreamGetFlags((CUstream)stream, &flags);
        if (result != CUDA_SUCCESS)
            return map_driver_error(result);
    }
    handle->stream = stream;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasGetStream_v2(cublasHandle_t candidate, cudaStream_t *stream)
{
    cublasHandle_t handle;
    cublasStatus_t status = validate_handle(candidate, &handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (!stream)
        return CUBLAS_STATUS_INVALID_VALUE;
    *stream = handle->stream;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
gemm_ex(cublasHandle_t candidate,
        cublasOperation_t transa,
        cublasOperation_t transb,
        int m,
        int n,
        int k,
        const void *alpha,
        const void *a,
        cudaDataType a_type,
        int lda,
        const void *b,
        cudaDataType b_type,
        int ldb,
        const void *beta,
        void *c,
        cudaDataType c_type,
        int ldc,
        cublasComputeType_t compute_type,
        cublasGemmAlgo_t algorithm)
{
    cublasHandle_t handle;
    cublasStatus_t status = validate_handle(candidate, &handle);
    size_t a_bytes = 0, b_bytes = 0, c_bytes = 0;
    int a_rows, a_columns, b_rows, b_columns;
    int op_a, op_b;
    int input_dtype, output_dtype;
    size_t a_element_size, b_element_size, c_element_size;
    float alpha_value, beta_value;
    CUdeviceptr device_a = (CUdeviceptr)(uintptr_t)a;
    CUdeviceptr device_b = (CUdeviceptr)(uintptr_t)b;
    CUdeviceptr device_c = (CUdeviceptr)(uintptr_t)c;
    unsigned int grid_x, grid_y;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (!known_cuda_data_type(a_type) || !known_cuda_data_type(b_type) ||
        !known_cuda_data_type(c_type))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (!supported_real_type(a_type) || !supported_real_type(b_type) ||
        !supported_real_type(c_type))
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (a_type != b_type || (c_type != CUDA_R_32F && c_type != a_type))
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (!known_compute_type(compute_type) || !known_gemm_algorithm(algorithm))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (compute_type != CUBLAS_COMPUTE_32F || algorithm != CUBLAS_GEMM_DEFAULT)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (handle->pointer_mode != CUBLAS_POINTER_MODE_HOST)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if ((transa != CUBLAS_OP_N && transa != CUBLAS_OP_T && transa != CUBLAS_OP_C) ||
        (transb != CUBLAS_OP_N && transb != CUBLAS_OP_T && transb != CUBLAS_OP_C) ||
        m < 0 || n < 0 || k < 0 || !alpha || !beta)
        return CUBLAS_STATUS_INVALID_VALUE;

    switch (a_type) {
    case CUDA_R_32F:
        input_dtype = 0;
        a_element_size = sizeof(float);
        b_element_size = sizeof(float);
        break;
    case CUDA_R_16F:
        input_dtype = 1;
        a_element_size = sizeof(uint16_t);
        b_element_size = sizeof(uint16_t);
        break;
    case CUDA_R_16BF:
        input_dtype = 2;
        a_element_size = sizeof(uint16_t);
        b_element_size = sizeof(uint16_t);
        break;
    default:
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    c_element_size = c_type == CUDA_R_32F ? sizeof(float) : sizeof(uint16_t);
    output_dtype = c_type == CUDA_R_32F ? 0 : c_type == CUDA_R_16F ? 1 : 2;
    alpha_value = *(const float *)alpha;
    beta_value = *(const float *)beta;

    a_rows = transa == CUBLAS_OP_N ? m : k;
    a_columns = transa == CUBLAS_OP_N ? k : m;
    b_rows = transb == CUBLAS_OP_N ? k : n;
    b_columns = transb == CUBLAS_OP_N ? n : k;
    if (lda < (a_rows > 1 ? a_rows : 1) ||
        ldb < (b_rows > 1 ? b_rows : 1) ||
        ldc < (m > 1 ? m : 1))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0)
        return CUBLAS_STATUS_SUCCESS;

    if (!matrix_span(m, n, ldc, c_element_size, &c_bytes) ||
        !device_range_contains(device_c, c_bytes))
        return CUBLAS_STATUS_INVALID_VALUE;

    /* The cubin uses int indices for A and B. Reject layouts whose final
     * addressable element would narrow past INT_MAX inside the kernel. */
    if (alpha_value != 0.0f && k != 0) {
        if (!matrix_span(a_rows, a_columns, lda, a_element_size, &a_bytes) ||
            !matrix_span(b_rows, b_columns, ldb, b_element_size, &b_bytes) ||
            !device_range_contains(device_a, a_bytes) ||
            !device_range_contains(device_b, b_bytes) ||
            a_bytes / a_element_size - 1 > (size_t)INT_MAX ||
            b_bytes / b_element_size - 1 > (size_t)INT_MAX)
            return CUBLAS_STATUS_INVALID_VALUE;
    }

    op_a = transa == CUBLAS_OP_N ? 0 : 1;
    op_b = transb == CUBLAS_OP_N ? 0 : 1;
    grid_x = ((unsigned int)m + 15u) / 16u;
    grid_y = ((unsigned int)n + 15u) / 16u;
    {
        int kernel_m = m, kernel_n = n;
        int kernel_k = (alpha_value == 0.0f || k == 0) ? 0 : k;
        int kernel_lda = lda, kernel_ldb = ldb, kernel_ldc = ldc;
        float kernel_alpha = kernel_k == 0 ? 1.0f : alpha_value;
        float kernel_beta = beta_value;
        void *parameters[] = {
            &device_a, &device_b, &device_c,
            &kernel_m, &kernel_n, &kernel_k,
            &kernel_lda, &kernel_ldb, &kernel_ldc,
            &kernel_alpha, &kernel_beta,
            &op_a, &op_b, &input_dtype, &output_dtype
        };
        CUresult result = cuLaunchKernel(handle->gemm,
                                         grid_x, grid_y, 1,
                                         16, 16, 1,
                                         0, (CUstream)handle->stream, parameters, NULL);
        return map_driver_error(result);
    }
}

cublasStatus_t
cublasGemmEx(cublasHandle_t handle,
             cublasOperation_t transa,
             cublasOperation_t transb,
             int m,
             int n,
             int k,
             const void *alpha,
             const void *a,
             cudaDataType a_type,
             int lda,
             const void *b,
             cudaDataType b_type,
             int ldb,
             const void *beta,
             void *c,
             cudaDataType c_type,
             int ldc,
             cublasComputeType_t compute_type,
             cublasGemmAlgo_t algorithm)
{
    return gemm_ex(handle, transa, transb, m, n, k,
                   alpha, a, a_type, lda, b, b_type, ldb,
                   beta, c, c_type, ldc, compute_type, algorithm);
}

cublasStatus_t
cublasSgemm_v2(cublasHandle_t handle,
               cublasOperation_t transa,
               cublasOperation_t transb,
               int m,
               int n,
               int k,
               const float *alpha,
               const float *a,
               int lda,
               const float *b,
               int ldb,
               const float *beta,
               float *c,
               int ldc)
{
    return gemm_ex(handle, transa, transb, m, n, k,
                   alpha, a, CUDA_R_32F, lda,
                   b, CUDA_R_32F, ldb,
                   beta, c, CUDA_R_32F, ldc,
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

const char *
cublasGetStatusName(cublasStatus_t status)
{
    return status_name(status);
}

const char *
cublasGetStatusString(cublasStatus_t status)
{
    switch (status) {
    case CUBLAS_STATUS_SUCCESS: return "the operation completed successfully";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "cuBLAS handle or CUDA context is not initialized";
    case CUBLAS_STATUS_ALLOC_FAILED: return "host allocation failed";
    case CUBLAS_STATUS_INVALID_VALUE: return "an argument or device address is invalid";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "the operation is unsupported by this architecture";
    case CUBLAS_STATUS_MAPPING_ERROR: return "the device allocation could not be mapped";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "the GPU operation failed";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "an internal error occurred";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "the requested cuBLAS feature is unsupported";
    case CUBLAS_STATUS_LICENSE_ERROR: return "the requested feature requires a license";
    default: return "unknown cuBLAS status";
    }
}
