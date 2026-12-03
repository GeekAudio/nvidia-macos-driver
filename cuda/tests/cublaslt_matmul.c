#include <cuda.h>
#include <cublasLt.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { GUARD_ELEMENTS = 128, MAX_HEURISTICS = 4 };
static const float SENTINEL = 123.0f;

typedef struct {
    const char *name;
    int m, n, k, batches;
    cublasOperation_t trans_a, trans_b;
    cudaDataType input_type;
    int order_a, order_b, order_c, order_d;
    int64_t ld_a, ld_b, ld_c, ld_d;
    int64_t stride_a, stride_b, stride_c, stride_d;
    float alpha, beta;
} MatmulCase;

static uint16_t float_to_half(float value)
{
    union { float f; uint32_t u; } bits = { value };
    uint32_t sign = (bits.u >> 16) & 0x8000u;
    uint32_t exponent = (bits.u >> 23) & 0xffu;
    uint32_t mantissa = bits.u & 0x7fffffu;
    int half_exponent = (int)exponent - 127 + 15;
    if (exponent == 0xffu)
        return (uint16_t)(sign | 0x7c00u | (mantissa ? 0x0200u : 0u));
    if (half_exponent >= 31)
        return (uint16_t)(sign | 0x7c00u);
    if (half_exponent <= 0) {
        uint32_t shifted, remainder, halfway;
        if (half_exponent < -10)
            return (uint16_t)sign;
        mantissa |= 0x800000u;
        shifted = mantissa >> (14 - half_exponent);
        remainder = mantissa & ((1u << (14 - half_exponent)) - 1u);
        halfway = 1u << (13 - half_exponent);
        if (remainder > halfway || (remainder == halfway && (shifted & 1u)))
            shifted++;
        return (uint16_t)(sign | shifted);
    }
    uint32_t half_mantissa = mantissa >> 13;
    uint32_t remainder = mantissa & 0x1fffu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (half_mantissa & 1u))) {
        half_mantissa++;
        if (half_mantissa == 0x400u) {
            half_mantissa = 0;
            half_exponent++;
            if (half_exponent >= 31)
                return (uint16_t)(sign | 0x7c00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)half_exponent << 10) | half_mantissa);
}

static float half_to_float(uint16_t value)
{
    uint32_t sign = (uint32_t)(value & 0x8000u) << 16;
    uint32_t exponent = (value >> 10) & 0x1fu;
    uint32_t mantissa = value & 0x03ffu;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int unbiased = -14;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                unbiased--;
            }
            mantissa &= 0x03ffu;
            bits = sign | ((uint32_t)(unbiased + 127) << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    union { uint32_t u; float f; } result = { bits };
    return result.f;
}

static uint16_t float_to_bfloat16(float value)
{
    union { float f; uint32_t u; } bits = { value };
    uint32_t rounded = bits.u + 0x7fffu + ((bits.u >> 16) & 1u);
    return (uint16_t)(rounded >> 16);
}

static float bfloat16_to_float(uint16_t value)
{
    union { uint32_t u; float f; } result = { (uint32_t)value << 16 };
    return result.f;
}

static size_t element_size(cudaDataType type)
{
    return type == CUDA_R_32F ? sizeof(float) : sizeof(uint16_t);
}

static void store_value(void *base, cudaDataType type, size_t index, float value)
{
    if (type == CUDA_R_32F)
        ((float *)base)[index] = value;
    else if (type == CUDA_R_16F)
        ((uint16_t *)base)[index] = float_to_half(value);
    else
        ((uint16_t *)base)[index] = float_to_bfloat16(value);
}

static float load_value(const void *base, cudaDataType type, size_t index)
{
    if (type == CUDA_R_32F)
        return ((const float *)base)[index];
    if (type == CUDA_R_16F)
        return half_to_float(((const uint16_t *)base)[index]);
    return bfloat16_to_float(((const uint16_t *)base)[index]);
}

static const char *blas_status_name(cublasStatus_t status)
{
    switch (status) {
    case CUBLAS_STATUS_SUCCESS: return "SUCCESS";
    case CUBLAS_STATUS_INVALID_VALUE: return "INVALID_VALUE";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "NOT_SUPPORTED";
    case CUBLAS_STATUS_ALLOC_FAILED: return "ALLOC_FAILED";
    default: return "other";
    }
}

static int check_blas(cublasStatus_t status, const char *where)
{
    if (status == CUBLAS_STATUS_SUCCESS)
        return 1;
    fprintf(stderr, "%s failed: %s (%d)\n", where, blas_status_name(status), (int)status);
    return 0;
}

static int check_cuda(cudaError_t status, const char *where)
{
    if (status == cudaSuccess)
        return 1;
    fprintf(stderr, "%s failed: %s (%s)\n", where,
            cudaGetErrorName(status), cudaGetErrorString(status));
    return 0;
}

typedef cublasStatus_t (CUBLASWINAPI *lt_preference_set_signature)(
    cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t,
    const void *, size_t);
typedef cublasStatus_t (CUBLASWINAPI *lt_preference_get_signature)(
    cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t,
    void *, size_t, size_t *);

_Static_assert(_Generic(&cublasLtMatmulPreferenceSetAttribute,
                        lt_preference_set_signature: 1, default: 0),
               "cuBLASLt preference setter ABI");
_Static_assert(_Generic(&cublasLtMatmulPreferenceGetAttribute,
                        lt_preference_get_signature: 1, default: 0),
               "cuBLASLt preference getter ABI");

typedef struct {
    cublasLtMatmulPreference_t preference;
    cublasLtHandle_t handle;
    uint64_t expected_workspace;
    uint64_t observed_workspace;
    size_t size_written;
    cudaError_t device_status;
    cublasStatus_t set_status;
    cublasStatus_t get_status;
    cublasStatus_t destroy_status;
    cublasStatus_t handle_destroy_status;
} WorkerPreferenceProbe;

static void *worker_shared_preference(void *opaque)
{
    WorkerPreferenceProbe *probe = opaque;
    probe->device_status = cudaSetDevice(0);
    if (probe->device_status != cudaSuccess)
        return NULL;
    probe->set_status = cublasLtMatmulPreferenceSetAttribute(
        probe->preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &probe->expected_workspace, sizeof(probe->expected_workspace));
    probe->get_status = cublasLtMatmulPreferenceGetAttribute(
        probe->preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &probe->observed_workspace, sizeof(probe->observed_workspace),
        &probe->size_written);
    probe->destroy_status = cublasLtMatmulPreferenceDestroy(probe->preference);
    probe->handle_destroy_status = cublasLtDestroy(probe->handle);
    return NULL;
}

static int cross_thread_shared_registry_regression(void)
{
    WorkerPreferenceProbe probe = {
        .expected_workspace = UINT64_C(16384),
        .device_status = cudaErrorUnknown,
        .set_status = CUBLAS_STATUS_INTERNAL_ERROR,
        .get_status = CUBLAS_STATUS_INTERNAL_ERROR,
        .destroy_status = CUBLAS_STATUS_INTERNAL_ERROR,
        .handle_destroy_status = CUBLAS_STATUS_INTERNAL_ERROR,
    };
    pthread_t worker;
    cublasLtHandle_t handle = NULL;
    if (!check_blas(cublasLtMatmulPreferenceCreate(&probe.preference),
                    "main-thread preference create"))
        return 0;
    if (!check_blas(cublasLtCreate(&handle), "main-thread shared handle create")) {
        cublasLtMatmulPreferenceDestroy(probe.preference);
        return 0;
    }
    probe.handle = handle;

    if (pthread_create(&worker, NULL, worker_shared_preference, &probe) != 0) {
        fprintf(stderr, "pthread_create for shared cuBLASLt preference failed\n");
        cublasLtMatmulPreferenceDestroy(probe.preference);
        cublasLtDestroy(handle);
        return 0;
    }
    if (pthread_join(worker, NULL) != 0) {
        fprintf(stderr, "pthread_join for shared cuBLASLt preference failed\n");
        return 0;
    }
    if (probe.device_status != cudaSuccess ||
        probe.set_status != CUBLAS_STATUS_SUCCESS ||
        probe.get_status != CUBLAS_STATUS_SUCCESS ||
        probe.destroy_status != CUBLAS_STATUS_SUCCESS ||
        probe.handle_destroy_status != CUBLAS_STATUS_SUCCESS ||
        probe.size_written != sizeof(probe.expected_workspace) ||
        probe.observed_workspace != probe.expected_workspace) {
        fprintf(stderr, "cross-thread cuBLASLt ABI failed: device=%s set=%s get=%s preference_destroy=%s handle_destroy=%s bytes=%zu value=%llu\n",
                cudaGetErrorName(probe.device_status),
                blas_status_name(probe.set_status),
                blas_status_name(probe.get_status),
                blas_status_name(probe.destroy_status),
                blas_status_name(probe.handle_destroy_status),
                probe.size_written,
                (unsigned long long)probe.observed_workspace);
        return 0;
    }
    puts("PASS cuBLASLt cross-thread handle/preference ABI and registry lifetime");
    return 1;
}

static size_t matrix_index(int order, int64_t ld, int row, int col)
{
    if (order == CUBLASLT_ORDER_ROW)
        return ld == 0 ? (size_t)col : (size_t)row * (size_t)ld + (size_t)col;
    return ld == 0 ? (size_t)row : (size_t)col * (size_t)ld + (size_t)row;
}

static size_t matrix_span(int order, int rows, int cols, int64_t ld)
{
    if (ld == 0)
        return order == CUBLASLT_ORDER_ROW ? (size_t)cols : (size_t)rows;
    return (size_t)(order == CUBLASLT_ORDER_ROW ? rows : cols) * (size_t)ld;
}

static void physical_shape(const MatmulCase *c, char which, int *rows, int *cols,
                           int *order, int64_t *ld, int64_t *stride)
{
    if (which == 'A') {
        *rows = c->trans_a == CUBLAS_OP_N ? c->m : c->k;
        *cols = c->trans_a == CUBLAS_OP_N ? c->k : c->m;
        *order = c->order_a; *ld = c->ld_a; *stride = c->stride_a;
    } else if (which == 'B') {
        *rows = c->trans_b == CUBLAS_OP_N ? c->k : c->n;
        *cols = c->trans_b == CUBLAS_OP_N ? c->n : c->k;
        *order = c->order_b; *ld = c->ld_b; *stride = c->stride_b;
    } else {
        *rows = c->m; *cols = c->n;
        if (which == 'C') {
            *order = c->order_c; *ld = c->ld_c; *stride = c->stride_c;
        } else {
            *order = c->order_d; *ld = c->ld_d; *stride = c->stride_d;
        }
    }
}

static size_t allocation_elements(const MatmulCase *c, char which)
{
    int rows, cols, order;
    int64_t ld, stride;
    physical_shape(c, which, &rows, &cols, &order, &ld, &stride);
    size_t span = matrix_span(order, rows, cols, ld);
    return 2u * GUARD_ELEMENTS + (size_t)(c->batches - 1) * (size_t)stride + span;
}

static size_t operand_offset(const MatmulCase *c, char which, int batch, int row, int col)
{
    int rows, cols, order;
    int64_t ld, stride;
    physical_shape(c, which, &rows, &cols, &order, &ld, &stride);
    (void)rows; (void)cols;
    return (size_t)batch * (size_t)stride + matrix_index(order, ld, row, col);
}

static float a_value(int batch, int row, int col)
{
    return (float)(((batch * 7 + row * 3 + col * 5) % 23) - 11) / 16.0f;
}

static float b_value(int batch, int row, int col)
{
    return (float)(((batch * 5 + row * 7 + col * 2) % 19) - 9) / 16.0f;
}

static float c_value(int batch, int row, int col)
{
    return (float)(((batch * 3 + row * 5 + col * 7) % 17) - 8) / 32.0f;
}

static void fill_inputs(const MatmulCase *c, void *a, void *b)
{
    int a_batches = c->stride_a == 0 ? 1 : c->batches;
    int b_batches = c->stride_b == 0 ? 1 : c->batches;
    for (int batch = 0; batch < a_batches; batch++) {
        for (int i = 0; i < c->m; i++) {
            for (int k = 0; k < c->k; k++) {
                int row = c->trans_a == CUBLAS_OP_N ? i : k;
                int col = c->trans_a == CUBLAS_OP_N ? k : i;
                store_value(a, c->input_type, GUARD_ELEMENTS +
                            operand_offset(c, 'A', batch, row, col), a_value(batch, i, k));
            }
        }
    }
    for (int batch = 0; batch < b_batches; batch++) {
        for (int k = 0; k < c->k; k++) {
            for (int j = 0; j < c->n; j++) {
                int row = c->trans_b == CUBLAS_OP_N ? k : j;
                int col = c->trans_b == CUBLAS_OP_N ? j : k;
                store_value(b, c->input_type, GUARD_ELEMENTS +
                            operand_offset(c, 'B', batch, row, col), b_value(batch, k, j));
            }
        }
    }
}

static void fill_c_matrix(const MatmulCase *c, void *buffer, char which, int batch)
{
    int order = which == 'C' ? c->order_c : c->order_d;
    int64_t ld = which == 'C' ? c->ld_c : c->ld_d;
    int64_t stride = which == 'C' ? c->stride_c : c->stride_d;
    int rows = ld == 0 && order == CUBLASLT_ORDER_ROW ? 1 : c->m;
    int cols = ld == 0 && order == CUBLASLT_ORDER_COL ? 1 : c->n;
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            float value = c->beta == 0.0f ? NAN : c_value(batch, i, j);
            size_t index = GUARD_ELEMENTS + (size_t)batch * (size_t)stride +
                           matrix_index(order, ld, i, j);
            ((float *)buffer)[index] = value;
        }
    }
}

static const char *order_name(int order)
{
    if (order == CUBLASLT_ORDER_ROW) return "ROW";
    if (order == CUBLASLT_ORDER_COL) return "COL";
    return "OTHER";
}

static cublasLtMatrixLayout_t create_layout(const char *label, cudaDataType type,
                                             int rows, int cols,
                                             int order, int64_t ld, int batches,
                                             int64_t batch_stride)
{
    cublasLtMatrixLayout_t layout = NULL;
    cublasStatus_t status = cublasLtMatrixLayoutCreate(&layout, type, (uint64_t)rows,
                                                        (uint64_t)cols, ld);
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "layout %s create failed: %s (%d), rows=%d cols=%d ld=%lld order=%s(%d) type=%d batches=%d stride=%lld\n",
                label, blas_status_name(status), (int)status, rows, cols,
                (long long)ld, order_name(order), order, (int)type, batches,
                (long long)batch_stride);
        return NULL;
    }
    status = cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_ORDER,
                                               &order, sizeof(order));
    if (status == CUBLAS_STATUS_SUCCESS && batches > 1)
        status = cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                   &batches, sizeof(batches));
    if (status == CUBLAS_STATUS_SUCCESS && batches > 1)
        status = cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                   &batch_stride, sizeof(batch_stride));
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "layout %s attribute setup failed: %s (%d), rows=%d cols=%d ld=%lld order=%s(%d) type=%d batches=%d stride=%lld\n",
                label, blas_status_name(status), (int)status, rows, cols,
                (long long)ld, order_name(order), order, (int)type, batches,
                (long long)batch_stride);
        cublasLtMatrixLayoutDestroy(layout);
        return NULL;
    }
    return layout;
}

static cublasLtMatrixLayout_t create_operand_layout(const MatmulCase *c, char which)
{
    int rows, cols, order;
    int64_t ld, stride;
    physical_shape(c, which, &rows, &cols, &order, &ld, &stride);
    cudaDataType type = which == 'A' || which == 'B' ? c->input_type : CUDA_R_32F;
    char label[2] = { which, '\0' };
    return create_layout(label, type, rows, cols, order, ld, c->batches, stride);
}

static int set_transpose(cublasLtMatmulDesc_t op, cublasLtMatmulDescAttributes_t attr,
                         cublasOperation_t trans, const char *where)
{
    return check_blas(cublasLtMatmulDescSetAttribute(op, attr, &trans, sizeof(trans)), where);
}

static int run_case(cublasLtHandle_t handle, cudaStream_t stream, void *workspace,
                    size_t workspace_bytes, const MatmulCase *c)
{
    int passed = 0;
    size_t a_count = allocation_elements(c, 'A');
    size_t b_count = allocation_elements(c, 'B');
    size_t c_count = allocation_elements(c, 'C');
    size_t d_count = allocation_elements(c, 'D');
    size_t a_bytes = a_count * element_size(c->input_type);
    size_t b_bytes = b_count * element_size(c->input_type);
    size_t c_bytes = c_count * sizeof(float);
    size_t d_bytes = d_count * sizeof(float);
    void *host_a = malloc(a_bytes), *host_b = malloc(b_bytes);
    float *host_c = malloc(c_bytes), *host_d = malloc(d_bytes);
    void *check_a = malloc(a_bytes), *check_b = malloc(b_bytes);
    float *check_c = malloc(c_bytes), *baseline_d = malloc(d_bytes);
    void *device_a = NULL, *device_b = NULL, *device_c = NULL, *device_d = NULL;
    cublasLtMatrixLayout_t a_layout = NULL, b_layout = NULL, c_layout = NULL, d_layout = NULL;
    cublasLtMatrixLayout_t equal_d_layout = NULL, bad_b_layout = NULL, mixed_b_layout = NULL;
    cublasLtMatmulDesc_t op = NULL;
    cublasLtMatmulPreference_t preference = NULL;
    cublasLtMatmulHeuristicResult_t results[MAX_HEURISTICS];
    int result_count = 0;
    uint64_t max_workspace = (uint64_t)workspace_bytes;
    const float alpha = c->alpha, beta = c->beta;

    if (!host_a || !host_b || !host_c || !host_d || !check_a || !check_b ||
        !check_c || !baseline_d) {
        fprintf(stderr, "%s: host allocation failed\n", c->name);
        goto cleanup;
    }
    for (size_t i = 0; i < a_count; i++) store_value(host_a, c->input_type, i, SENTINEL);
    for (size_t i = 0; i < b_count; i++) store_value(host_b, c->input_type, i, SENTINEL);
    for (size_t i = 0; i < c_count; i++) host_c[i] = SENTINEL;
    for (size_t i = 0; i < d_count; i++) host_d[i] = SENTINEL;
    fill_inputs(c, host_a, host_b);
    for (int batch = 0; batch < c->batches; batch++)
        fill_c_matrix(c, host_c, 'C', batch);

    if (!check_cuda(cudaMalloc(&device_a, a_bytes), "cudaMalloc A") ||
        !check_cuda(cudaMalloc(&device_b, b_bytes), "cudaMalloc B") ||
        !check_cuda(cudaMalloc(&device_c, c_bytes), "cudaMalloc C") ||
        !check_cuda(cudaMalloc(&device_d, d_bytes), "cudaMalloc D") ||
        !check_cuda(cudaMemcpy(device_a, host_a, a_bytes, cudaMemcpyHostToDevice), "upload A") ||
        !check_cuda(cudaMemcpy(device_b, host_b, b_bytes, cudaMemcpyHostToDevice), "upload B") ||
        !check_cuda(cudaMemcpy(device_c, host_c, c_bytes, cudaMemcpyHostToDevice), "upload C") ||
        !check_cuda(cudaMemcpy(device_d, host_d, d_bytes, cudaMemcpyHostToDevice), "upload D"))
        goto cleanup;

    a_layout = create_operand_layout(c, 'A');
    b_layout = create_operand_layout(c, 'B');
    c_layout = create_operand_layout(c, 'C');
    d_layout = create_operand_layout(c, 'D');
    if (!a_layout || !b_layout || !c_layout || !d_layout)
        goto cleanup;
    if (!check_blas(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "matmul descriptor create") ||
        !set_transpose(op, CUBLASLT_MATMUL_DESC_TRANSA, c->trans_a, "transpose A") ||
        !set_transpose(op, CUBLASLT_MATMUL_DESC_TRANSB, c->trans_b, "transpose B") ||
        !check_blas(cublasLtMatmulPreferenceCreate(&preference), "preference create") ||
        !check_blas(cublasLtMatmulPreferenceSetAttribute(preference,
                                                         CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                         &max_workspace, sizeof(max_workspace)), "workspace preference"))
        goto cleanup;

    memset(results, 0, sizeof(results));
    if (!check_blas(cublasLtMatmulAlgoGetHeuristic(handle, op, a_layout, b_layout,
                                                    c_layout, d_layout, preference,
                                                    MAX_HEURISTICS, results, &result_count),
                    "matmul heuristic"))
        goto cleanup;
    if (result_count < 1 || results[0].state != CUBLAS_STATUS_SUCCESS ||
        results[0].workspaceSize > workspace_bytes) {
        fprintf(stderr, "%s: no usable heuristic (count=%d state=%s workspace=%zu)\n",
                c->name, result_count,
                result_count ? blas_status_name(results[0].state) : "none",
                result_count ? results[0].workspaceSize : 0);
        goto cleanup;
    }

    if (!check_blas(cublasLtMatmul(handle, op, &alpha,
                                   (char *)device_a + GUARD_ELEMENTS * element_size(c->input_type), a_layout,
                                   (char *)device_b + GUARD_ELEMENTS * element_size(c->input_type), b_layout,
                                   &beta, (char *)device_c + GUARD_ELEMENTS * sizeof(float), c_layout,
                                   (char *)device_d + GUARD_ELEMENTS * sizeof(float), d_layout,
                                   &results[0].algo, workspace, results[0].workspaceSize, stream), "matmul") ||
        !check_cuda(cudaStreamSynchronize(stream), "matmul stream sync") ||
        !check_cuda(cudaMemcpy(check_a, device_a, a_bytes, cudaMemcpyDeviceToHost), "download A") ||
        !check_cuda(cudaMemcpy(check_b, device_b, b_bytes, cudaMemcpyDeviceToHost), "download B") ||
        !check_cuda(cudaMemcpy(check_c, device_c, c_bytes, cudaMemcpyDeviceToHost), "download C") ||
        !check_cuda(cudaMemcpy(host_d, device_d, d_bytes, cudaMemcpyDeviceToHost), "download D"))
        goto cleanup;
    if (memcmp(check_a, host_a, a_bytes) != 0 || memcmp(check_b, host_b, b_bytes) != 0 ||
        memcmp(check_c, host_c, c_bytes) != 0) {
        fprintf(stderr, "%s: input/C buffer changed\n", c->name);
        goto cleanup;
    }

    for (int batch = 0; batch < c->batches; batch++) {
        for (int i = 0; i < c->m; i++) {
            for (int j = 0; j < c->n; j++) {
                float sum = 0.0f;
                for (int k = 0; k < c->k; k++) {
                    size_t ai = GUARD_ELEMENTS + operand_offset(c, 'A', c->stride_a ? batch : 0,
                                                                 c->trans_a == CUBLAS_OP_N ? i : k,
                                                                 c->trans_a == CUBLAS_OP_N ? k : i);
                    size_t bi = GUARD_ELEMENTS + operand_offset(c, 'B', c->stride_b ? batch : 0,
                                                                 c->trans_b == CUBLAS_OP_N ? k : j,
                                                                 c->trans_b == CUBLAS_OP_N ? j : k);
                    sum += load_value(host_a, c->input_type, ai) * load_value(host_b, c->input_type, bi);
                }
                float initial_c = 0.0f;
                if (beta != 0.0f) {
                    size_t ci = GUARD_ELEMENTS + (size_t)batch * (size_t)c->stride_c +
                                matrix_index(c->order_c, c->ld_c, c->ld_c == 0 ? 0 : i,
                                             c->ld_c == 0 && c->order_c == CUBLASLT_ORDER_COL ? 0 : j);
                    initial_c = host_c[ci];
                }
                float expected = alpha * sum + beta * initial_c;
                size_t di = GUARD_ELEMENTS + (size_t)batch * (size_t)c->stride_d +
                            matrix_index(c->order_d, c->ld_d, i, j);
                float actual = host_d[di];
                if (!isfinite(actual) || fabsf(actual - expected) > 3.0e-4f) {
                    fprintf(stderr, "%s: mismatch b=%d (%d,%d): expected %.8g got %.8g\n",
                            c->name, batch, i, j, expected, actual);
                    goto cleanup;
                }
            }
        }
    }
    memcpy(baseline_d, host_d, d_bytes);
    for (size_t index = 0; index < d_count; index++) {
        int active = 0;
        for (int batch = 0; batch < c->batches && !active; batch++) {
            for (int i = 0; i < c->m && !active; i++) {
                for (int j = 0; j < c->n; j++) {
                    size_t di = GUARD_ELEMENTS + (size_t)batch * (size_t)c->stride_d +
                                matrix_index(c->order_d, c->ld_d, i, j);
                    if (di == index) { active = 1; break; }
                }
            }
        }
        if (!active && host_d[index] != SENTINEL) {
            fprintf(stderr, "%s: D padding/guard changed at element %zu\n", c->name, index);
            goto cleanup;
        }
    }

    /* Table 1 only lists same-type A/B pairs; reuse this F16 case's live buffers and valid algo. */
    if (c->input_type == CUDA_R_16F && c->batches > 1) {
        int rows, cols, order;
        int64_t ld, stride;
        cublasLtMatmulHeuristicResult_t mixed_results[MAX_HEURISTICS];
        int mixed_count = 0;
        physical_shape(c, 'B', &rows, &cols, &order, &ld, &stride);
        mixed_b_layout = create_layout("unsupported B=BF16", CUDA_R_16BF,
                                       rows, cols, order, ld, c->batches, stride);
        if (!mixed_b_layout)
            goto cleanup;

        memset(mixed_results, 0, sizeof(mixed_results));
        cublasStatus_t mixed_heuristic = cublasLtMatmulAlgoGetHeuristic(handle, op, a_layout,
                                                                         mixed_b_layout, c_layout,
                                                                         d_layout, preference,
                                                                         MAX_HEURISTICS, mixed_results,
                                                                         &mixed_count);
        if (mixed_heuristic != CUBLAS_STATUS_NOT_SUPPORTED || mixed_count != 0) {
            fprintf(stderr, "%s: F16/BF16 heuristic returned %s count=%d; expected NOT_SUPPORTED/count=0\n",
                    c->name, blas_status_name(mixed_heuristic), mixed_count);
            goto cleanup;
        }
        cublasStatus_t mixed_status = cublasLtMatmul(handle, op, &alpha,
                                                      (char *)device_a + GUARD_ELEMENTS * element_size(c->input_type), a_layout,
                                                      (char *)device_b + GUARD_ELEMENTS * element_size(c->input_type), mixed_b_layout,
                                                      &beta, (char *)device_c + GUARD_ELEMENTS * sizeof(float), c_layout,
                                                      (char *)device_d + GUARD_ELEMENTS * sizeof(float), d_layout,
                                                      &results[0].algo, workspace, results[0].workspaceSize, stream);
        if (mixed_status != CUBLAS_STATUS_NOT_SUPPORTED && mixed_status != CUBLAS_STATUS_INVALID_VALUE) {
            fprintf(stderr, "%s: F16/BF16 matmul returned %s (%d), expected rejection\n",
                    c->name, blas_status_name(mixed_status), (int)mixed_status);
            goto cleanup;
        }
        if (!check_cuda(cudaStreamSynchronize(stream), "mixed-type rejected sync") ||
            !check_cuda(cudaMemcpy(host_d, device_d, d_bytes, cudaMemcpyDeviceToHost), "mixed-type D check") ||
            memcmp(host_d, baseline_d, d_bytes) != 0) {
            fprintf(stderr, "%s: rejected F16/BF16 matmul changed D\n", c->name);
            goto cleanup;
        }
        puts("PASS cuBLASLt rejects A=F16/B=BF16 heuristic and matmul without writing D");
    }

    /* Same-pointer in-place is valid only when C and D use the same descriptor handle. */
    equal_d_layout = create_layout("same-attribute C alias", CUDA_R_32F, c->m, c->n, c->order_d, c->ld_d,
                                   c->batches, c->stride_d);
    if (!equal_d_layout)
        goto cleanup;
    memcpy(host_d, baseline_d, d_bytes);
    if (c->batches == 1) {
        for (int i = 0; i < c->m; i++)
            for (int j = 0; j < c->n; j++)
                host_d[GUARD_ELEMENTS + matrix_index(c->order_d, c->ld_d, i, j)] = c_value(0, i, j);
    } else {
        for (int batch = 0; batch < c->batches; batch++) {
            int rows = c->ld_d == 0 && c->order_d == CUBLASLT_ORDER_ROW ? 1 : c->m;
            int cols = c->ld_d == 0 && c->order_d == CUBLASLT_ORDER_COL ? 1 : c->n;
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < cols; j++)
                    host_d[GUARD_ELEMENTS + (size_t)batch * (size_t)c->stride_d +
                           matrix_index(c->order_d, c->ld_d, i, j)] = c_value(batch, i, j);
        }
    }
    if (!check_cuda(cudaMemcpy(device_d, host_d, d_bytes, cudaMemcpyHostToDevice), "reset D for in-place") ||
        !check_blas(cublasLtMatmul(handle, op, &alpha,
                                   (char *)device_a + GUARD_ELEMENTS * element_size(c->input_type), a_layout,
                                   (char *)device_b + GUARD_ELEMENTS * element_size(c->input_type), b_layout,
                                   &beta, (char *)device_d + GUARD_ELEMENTS * sizeof(float), NULL,
                                   (char *)device_d + GUARD_ELEMENTS * sizeof(float), d_layout,
                                   &results[0].algo, workspace, results[0].workspaceSize, stream), "in-place matmul (omitted Cdesc)") ||
        !check_cuda(cudaStreamSynchronize(stream), "in-place stream sync") ||
        !check_cuda(cudaMemcpy(host_d, device_d, d_bytes, cudaMemcpyDeviceToHost), "download in-place D"))
        goto cleanup;
    for (int batch = 0; batch < c->batches; batch++) {
        for (int i = 0; i < c->m; i++) {
            for (int j = 0; j < c->n; j++) {
                float sum = 0.0f;
                for (int k = 0; k < c->k; k++) {
                    size_t ai = GUARD_ELEMENTS + operand_offset(c, 'A', c->stride_a ? batch : 0,
                                                                 c->trans_a == CUBLAS_OP_N ? i : k,
                                                                 c->trans_a == CUBLAS_OP_N ? k : i);
                    size_t bi = GUARD_ELEMENTS + operand_offset(c, 'B', c->stride_b ? batch : 0,
                                                                 c->trans_b == CUBLAS_OP_N ? k : j,
                                                                 c->trans_b == CUBLAS_OP_N ? j : k);
                    sum += load_value(host_a, c->input_type, ai) * load_value(host_b, c->input_type, bi);
                }
                float expected = alpha * sum + beta * c_value(batch, i, j);
                size_t di = GUARD_ELEMENTS + (size_t)batch * (size_t)c->stride_d +
                            matrix_index(c->order_d, c->ld_d, i, j);
                if (!isfinite(host_d[di]) || fabsf(host_d[di] - expected) > 3.0e-4f) {
                    fprintf(stderr, "%s: in-place mismatch at b=%d (%d,%d)\n", c->name, batch, i, j);
                    goto cleanup;
                }
            }
        }
    }
    for (size_t index = 0; index < d_count; index++) {
        int active = 0;
        for (int batch = 0; batch < c->batches && !active; batch++) {
            for (int i = 0; i < c->m && !active; i++) {
                for (int j = 0; j < c->n; j++) {
                    size_t di = GUARD_ELEMENTS + (size_t)batch * (size_t)c->stride_d +
                                matrix_index(c->order_d, c->ld_d, i, j);
                    if (di == index) { active = 1; break; }
                }
            }
        }
        if (!active && host_d[index] != SENTINEL) {
            fprintf(stderr, "%s: in-place D padding/guard changed at element %zu\n", c->name, index);
            goto cleanup;
        }
    }

    /* Same pointer with distinct, though identical, C/D descriptors must be rejected before writes. */
    memcpy(baseline_d, host_d, d_bytes);
    cublasStatus_t alias_status = cublasLtMatmul(handle, op, &alpha,
                                                  (char *)device_a + GUARD_ELEMENTS * element_size(c->input_type), a_layout,
                                                  (char *)device_b + GUARD_ELEMENTS * element_size(c->input_type), b_layout,
                                                  &beta, (char *)device_d + GUARD_ELEMENTS * sizeof(float), equal_d_layout,
                                                  (char *)device_d + GUARD_ELEMENTS * sizeof(float), d_layout,
                                                  &results[0].algo, workspace, results[0].workspaceSize, stream);
    if (alias_status != CUBLAS_STATUS_INVALID_VALUE) {
        fprintf(stderr, "%s: same-pointer/different-descriptor returned %s (%d), expected INVALID_VALUE\n",
                c->name, blas_status_name(alias_status), (int)alias_status);
        goto cleanup;
    }
    if (!check_cuda(cudaStreamSynchronize(stream), "rejected alias sync") ||
        !check_cuda(cudaMemcpy(host_d, device_d, d_bytes, cudaMemcpyDeviceToHost), "download rejected alias") ||
        memcmp(host_d, baseline_d, d_bytes) != 0) {
        fprintf(stderr, "%s: rejected alias partially wrote D\n", c->name);
        goto cleanup;
    }

    /* A mismatched K is rejected before any output write. The allocation includes room for this descriptor. */
    if (c->batches == 1 && c->input_type == CUDA_R_32F) {
        bad_b_layout = create_layout("invalid-shape B", c->input_type, c->k + 1, c->n, c->order_b,
                                     c->ld_b, 1, 0);
        if (!bad_b_layout)
            goto cleanup;
        for (size_t i = 0; i < d_count; i++) host_d[i] = SENTINEL;
        if (!check_cuda(cudaMemcpy(device_d, host_d, d_bytes, cudaMemcpyHostToDevice), "reset D for bad shape"))
            goto cleanup;
        cublasStatus_t bad_shape_status = cublasLtMatmul(handle, op, &alpha,
                                                          (char *)device_a + GUARD_ELEMENTS * element_size(c->input_type), a_layout,
                                                          (char *)device_b + GUARD_ELEMENTS * element_size(c->input_type), bad_b_layout,
                                                          &beta, (char *)device_c + GUARD_ELEMENTS * sizeof(float), c_layout,
                                                          (char *)device_d + GUARD_ELEMENTS * sizeof(float), d_layout,
                                                          &results[0].algo, workspace, results[0].workspaceSize, stream);
        if (bad_shape_status != CUBLAS_STATUS_INVALID_VALUE && bad_shape_status != CUBLAS_STATUS_NOT_SUPPORTED) {
            fprintf(stderr, "%s: bad K returned %s (%d)\n", c->name,
                    blas_status_name(bad_shape_status), (int)bad_shape_status);
            goto cleanup;
        }
        if (!check_cuda(cudaStreamSynchronize(stream), "bad-shape sync") ||
            !check_cuda(cudaMemcpy(host_d, device_d, d_bytes, cudaMemcpyDeviceToHost), "download bad-shape D"))
            goto cleanup;
        for (size_t i = 0; i < d_count; i++) {
            if (host_d[i] != SENTINEL) {
                fprintf(stderr, "%s: rejected bad shape wrote D at element %zu\n", c->name, i);
                goto cleanup;
            }
        }
    }

    printf("PASS cuBLASLt %s: shape %dx%dx%d batches=%d trans=%d/%d type=%d, heuristic+matmul, layouts/padding/guards, in-place and rejection\n",
           c->name, c->m, c->n, c->k, c->batches, (int)c->trans_a, (int)c->trans_b,
           (int)c->input_type);
    passed = 1;

cleanup:
    if (mixed_b_layout) cublasLtMatrixLayoutDestroy(mixed_b_layout);
    if (bad_b_layout) cublasLtMatrixLayoutDestroy(bad_b_layout);
    if (equal_d_layout) cublasLtMatrixLayoutDestroy(equal_d_layout);
    if (preference) cublasLtMatmulPreferenceDestroy(preference);
    if (op) cublasLtMatmulDescDestroy(op);
    if (d_layout) cublasLtMatrixLayoutDestroy(d_layout);
    if (c_layout) cublasLtMatrixLayoutDestroy(c_layout);
    if (b_layout) cublasLtMatrixLayoutDestroy(b_layout);
    if (a_layout) cublasLtMatrixLayoutDestroy(a_layout);
    if (device_d) check_cuda(cudaFree(device_d), "cudaFree D");
    if (device_c) check_cuda(cudaFree(device_c), "cudaFree C");
    if (device_b) check_cuda(cudaFree(device_b), "cudaFree B");
    if (device_a) check_cuda(cudaFree(device_a), "cudaFree A");
    free(baseline_d); free(check_c); free(check_b); free(check_a);
    free(host_d); free(host_c); free(host_b); free(host_a);
    return passed;
}

typedef struct {
    const char *name;
    int m, n, k, batches;
    int order;
    cudaDataType input_type;
    cudaDataType output_type;
    cudaDataType bias_type;
    uint32_t epilogue;
    int64_t bias_batch_stride;
    int set_bias_type;
    float alpha, beta;
} EpilogueCase;

static float epilogue_a_value(int batch, int row, int col)
{
    return (float)(((batch * 5 + row * 3 + col * 7) % 19) - 9) / 8.0f;
}

static float epilogue_b_value(int batch, int row, int col)
{
    return (float)(((batch * 7 + row * 5 + col * 2) % 17) - 8) / 8.0f;
}

static float epilogue_c_value(int batch, int row, int col)
{
    return (float)(((batch * 3 + row * 7 + col * 5) % 13) - 6) / 16.0f;
}

static float epilogue_bias_value(int batch, int row)
{
    return (float)(((batch * 11 + row * 3) % 17) - 8) / 8.0f;
}

static int epilogue_uses_bias(uint32_t epilogue)
{
    return epilogue == CUBLASLT_EPILOGUE_BIAS ||
           epilogue == CUBLASLT_EPILOGUE_RELU_BIAS ||
           epilogue == CUBLASLT_EPILOGUE_GELU_BIAS;
}

static int epilogue_uses_relu(uint32_t epilogue)
{
    return epilogue == CUBLASLT_EPILOGUE_RELU ||
           epilogue == CUBLASLT_EPILOGUE_RELU_BIAS;
}

static int run_epilogue_case(cublasLtHandle_t handle, cudaStream_t stream,
                             const EpilogueCase *c)
{
    int passed = 0;
    const int lda = c->order == CUBLASLT_ORDER_ROW ? c->k + 2 : c->m + 2;
    const int ldb = c->order == CUBLASLT_ORDER_ROW ? c->n + 1 : c->k + 1;
    const int ldc = c->order == CUBLASLT_ORDER_ROW ? c->n + 3 : c->m + 3;
    const int ldd = c->order == CUBLASLT_ORDER_ROW ? c->n + 4 : c->m + 4;
    const size_t a_span = matrix_span(c->order, c->m, c->k, lda);
    const size_t b_span = matrix_span(c->order, c->k, c->n, ldb);
    const size_t c_span = matrix_span(c->order, c->m, c->n, ldc);
    const size_t d_span = matrix_span(c->order, c->m, c->n, ldd);
    const size_t a_stride = a_span + 5u;
    const size_t b_stride = b_span + 7u;
    const size_t c_stride = c_span + 9u;
    const size_t d_stride = d_span + 11u;
    const size_t a_count = 2u * GUARD_ELEMENTS +
                           (size_t)(c->batches - 1) * a_stride + a_span;
    const size_t b_count = 2u * GUARD_ELEMENTS +
                           (size_t)(c->batches - 1) * b_stride + b_span;
    const size_t c_count = 2u * GUARD_ELEMENTS +
                           (size_t)(c->batches - 1) * c_stride + c_span;
    const size_t d_count = 2u * GUARD_ELEMENTS +
                           (size_t)(c->batches - 1) * d_stride + d_span;
    const size_t bias_stride = c->bias_batch_stride > 0
                                   ? (size_t)c->bias_batch_stride
                                   : 0u;
    const size_t bias_count = 2u * GUARD_ELEMENTS +
                              (size_t)(c->batches - 1) * bias_stride +
                              (size_t)c->m;
    const size_t a_bytes = a_count * element_size(c->input_type);
    const size_t b_bytes = b_count * element_size(c->input_type);
    const size_t c_bytes = c_count * element_size(c->output_type);
    const size_t d_bytes = d_count * element_size(c->output_type);
    const size_t bias_bytes = bias_count * element_size(c->bias_type);
    void *host_a = malloc(a_bytes), *host_b = malloc(b_bytes);
    void *host_c = malloc(c_bytes), *host_d = malloc(d_bytes);
    void *host_bias = malloc(bias_bytes);
    void *check_a = malloc(a_bytes), *check_b = malloc(b_bytes);
    void *check_c = malloc(c_bytes), *check_bias = malloc(bias_bytes);
    void *device_a = NULL, *device_b = NULL, *device_c = NULL, *device_d = NULL;
    void *device_bias = NULL;
    cublasLtMatrixLayout_t a_layout = NULL, b_layout = NULL;
    cublasLtMatrixLayout_t c_layout = NULL, d_layout = NULL;
    cublasLtMatmulDesc_t op = NULL;
    cublasLtMatmulPreference_t preference = NULL;
    cublasLtMatmulHeuristicResult_t result;
    int result_count = 0;
    const size_t element_c = element_size(c->output_type);
    const float alpha = c->alpha, beta = c->beta;
    const size_t bias_offset = GUARD_ELEMENTS * element_size(c->bias_type);
    const int is_biased = epilogue_uses_bias(c->epilogue);
    const int is_relu = epilogue_uses_relu(c->epilogue);
    const int is_gelu = c->epilogue == CUBLASLT_EPILOGUE_GELU ||
                        c->epilogue == CUBLASLT_EPILOGUE_GELU_BIAS;
    int saw_negative_relu_input = 0;
    int saw_nonnegative_relu_input = 0;

    if (!host_a || !host_b || !host_c || !host_d || !host_bias ||
        !check_a || !check_b || !check_c || !check_bias) {
        fprintf(stderr, "%s: host allocation failed\n", c->name);
        goto cleanup;
    }
    for (size_t i = 0; i < a_count; i++)
        store_value(host_a, c->input_type, i, SENTINEL);
    for (size_t i = 0; i < b_count; i++)
        store_value(host_b, c->input_type, i, SENTINEL);
    for (size_t i = 0; i < c_count; i++)
        store_value(host_c, c->output_type, i, SENTINEL);
    for (size_t i = 0; i < d_count; i++)
        store_value(host_d, c->output_type, i, SENTINEL);
    for (size_t i = 0; i < bias_count; i++)
        store_value(host_bias, c->bias_type, i, SENTINEL);

    for (int batch = 0; batch < c->batches; batch++) {
        for (int row = 0; row < c->m; row++) {
            for (int k = 0; k < c->k; k++) {
                const size_t index = GUARD_ELEMENTS +
                    (size_t)batch * a_stride + matrix_index(c->order, lda, row, k);
                store_value(host_a, c->input_type, index,
                            epilogue_a_value(batch, row, k));
            }
        }
        for (int k = 0; k < c->k; k++) {
            for (int col = 0; col < c->n; col++) {
                const size_t index = GUARD_ELEMENTS +
                    (size_t)batch * b_stride + matrix_index(c->order, ldb, k, col);
                store_value(host_b, c->input_type, index,
                            epilogue_b_value(batch, k, col));
            }
        }
        for (int row = 0; row < c->m; row++) {
            for (int col = 0; col < c->n; col++) {
                const size_t index = GUARD_ELEMENTS +
                    (size_t)batch * c_stride + matrix_index(c->order, ldc, row, col);
                store_value(host_c, c->output_type, index,
                            epilogue_c_value(batch, row, col));
            }
        }
    }
    for (int batch = 0; batch < (bias_stride ? c->batches : 1); batch++) {
        for (int row = 0; row < c->m; row++) {
            const size_t index = GUARD_ELEMENTS + (size_t)batch * bias_stride +
                                 (size_t)row;
            store_value(host_bias, c->bias_type, index,
                        epilogue_bias_value(batch, row));
        }
    }
    memcpy(check_a, host_a, a_bytes);
    memcpy(check_b, host_b, b_bytes);
    memcpy(check_c, host_c, c_bytes);
    memcpy(check_bias, host_bias, bias_bytes);

    if (!check_cuda(cudaMalloc(&device_a, a_bytes), "allocate epilogue A") ||
        !check_cuda(cudaMalloc(&device_b, b_bytes), "allocate epilogue B") ||
        !check_cuda(cudaMalloc(&device_c, c_bytes), "allocate epilogue C") ||
        !check_cuda(cudaMalloc(&device_d, d_bytes), "allocate epilogue D") ||
        !check_cuda(cudaMalloc(&device_bias, bias_bytes), "allocate epilogue bias") ||
        !check_cuda(cudaMemcpy(device_a, host_a, a_bytes, cudaMemcpyHostToDevice), "upload epilogue A") ||
        !check_cuda(cudaMemcpy(device_b, host_b, b_bytes, cudaMemcpyHostToDevice), "upload epilogue B") ||
        !check_cuda(cudaMemcpy(device_c, host_c, c_bytes, cudaMemcpyHostToDevice), "upload epilogue C") ||
        !check_cuda(cudaMemcpy(device_d, host_d, d_bytes, cudaMemcpyHostToDevice), "upload epilogue D") ||
        !check_cuda(cudaMemcpy(device_bias, host_bias, bias_bytes, cudaMemcpyHostToDevice), "upload epilogue bias"))
        goto cleanup;

    a_layout = create_layout("epilogue A", c->input_type, c->m, c->k,
                             c->order, lda, c->batches, (int64_t)a_stride);
    b_layout = create_layout("epilogue B", c->input_type, c->k, c->n,
                             c->order, ldb, c->batches, (int64_t)b_stride);
    c_layout = create_layout("epilogue C", c->output_type, c->m, c->n,
                             c->order, ldc, c->batches, (int64_t)c_stride);
    d_layout = create_layout("epilogue D", c->output_type, c->m, c->n,
                             c->order, ldd, c->batches, (int64_t)d_stride);
    if (!a_layout || !b_layout || !c_layout || !d_layout ||
        !check_blas(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F,
                                             CUDA_R_32F), "epilogue descriptor create"))
        goto cleanup;

    if (!check_blas(cublasLtMatmulPreferenceCreate(&preference), "epilogue preference create"))
        goto cleanup;
    uint64_t max_workspace = 0;
    if (!check_blas(cublasLtMatmulPreferenceSetAttribute(
                        preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                        &max_workspace, sizeof(max_workspace)),
                    "epilogue workspace preference"))
        goto cleanup;
    uint32_t epilogue = c->epilogue;
    if (!check_blas(cublasLtMatmulDescSetAttribute(
                        op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue,
                        sizeof(epilogue)), "set matmul epilogue"))
        goto cleanup;
    if (is_biased) {
        cublasStatus_t missing_bias = cublasLtMatmulAlgoGetHeuristic(
            handle, op, a_layout, b_layout, c_layout, d_layout, preference,
            1, &result, &result_count);
        if (missing_bias != CUBLAS_STATUS_INVALID_VALUE || result_count != 0) {
            fprintf(stderr, "%s: missing bias returned %s count=%d\n",
                    c->name, blas_status_name(missing_bias), result_count);
            goto cleanup;
        }
        void *bias_pointer = (char *)device_bias + bias_offset;
        if (!check_blas(cublasLtMatmulDescSetAttribute(
                           op, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                           &bias_pointer, sizeof(bias_pointer)), "set bias pointer"))
            goto cleanup;
        if (c->bias_batch_stride > 0 &&
            !check_blas(cublasLtMatmulDescSetAttribute(
                            op, CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE,
                            &c->bias_batch_stride,
                            sizeof(c->bias_batch_stride)), "set bias batch stride"))
            goto cleanup;
        if (c->set_bias_type) {
            int32_t bias_type = (int32_t)c->bias_type;
            if (!check_blas(cublasLtMatmulDescSetAttribute(
                                op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                                &bias_type, sizeof(bias_type)), "set bias data type"))
                goto cleanup;
        }
    }

    if (!check_blas(cublasLtMatmulAlgoGetHeuristic(
                        handle, op, a_layout, b_layout, c_layout, d_layout,
                        preference, 1, &result, &result_count),
                    "epilogue heuristic") ||
        result_count != 1 || result.state != CUBLAS_STATUS_SUCCESS ||
        result.workspaceSize != 0) {
        fprintf(stderr, "%s: expected one zero-workspace algorithm, got count=%d state=%s workspace=%zu\n",
                c->name, result_count,
                result_count ? blas_status_name(result.state) : "none",
                result_count ? result.workspaceSize : 0);
        goto cleanup;
    }
    if (!check_blas(cublasLtMatmul(
                       handle, op, &alpha,
                       (char *)device_a + GUARD_ELEMENTS * element_size(c->input_type), a_layout,
                       (char *)device_b + GUARD_ELEMENTS * element_size(c->input_type), b_layout,
                       &beta,
                       (char *)device_c + GUARD_ELEMENTS * element_c, c_layout,
                       (char *)device_d + GUARD_ELEMENTS * element_c, d_layout,
                       &result.algo, NULL, 0, stream), "epilogue matmul") ||
        !check_cuda(cudaStreamSynchronize(stream), "epilogue stream sync") ||
        !check_cuda(cudaMemcpy(host_d, device_d, d_bytes, cudaMemcpyDeviceToHost), "download epilogue D") ||
        !check_cuda(cudaMemcpy(check_a, device_a, a_bytes, cudaMemcpyDeviceToHost), "download epilogue A") ||
        !check_cuda(cudaMemcpy(check_b, device_b, b_bytes, cudaMemcpyDeviceToHost), "download epilogue B") ||
        !check_cuda(cudaMemcpy(check_c, device_c, c_bytes, cudaMemcpyDeviceToHost), "download epilogue C") ||
        !check_cuda(cudaMemcpy(check_bias, device_bias, bias_bytes, cudaMemcpyDeviceToHost), "download epilogue bias"))
        goto cleanup;
    if (memcmp(host_a, check_a, a_bytes) != 0 ||
        memcmp(host_b, check_b, b_bytes) != 0 ||
        memcmp(host_c, check_c, c_bytes) != 0 ||
        memcmp(host_bias, check_bias, bias_bytes) != 0) {
        fprintf(stderr, "%s: epilogue modified an input buffer\n", c->name);
        goto cleanup;
    }

    for (int batch = 0; batch < c->batches; batch++) {
        for (int row = 0; row < c->m; row++) {
            float bias_value = 0.0f;
            if (is_biased) {
                const size_t bi = GUARD_ELEMENTS +
                    (size_t)batch * bias_stride + (size_t)row;
                bias_value = load_value(host_bias, c->bias_type, bi);
            }
            for (int col = 0; col < c->n; col++) {
                float sum = 0.0f;
                for (int k = 0; k < c->k; k++) {
                    const size_t ai = GUARD_ELEMENTS + (size_t)batch * a_stride +
                                      matrix_index(c->order, lda, row, k);
                    const size_t bi = GUARD_ELEMENTS + (size_t)batch * b_stride +
                                      matrix_index(c->order, ldb, k, col);
                    sum += load_value(host_a, c->input_type, ai) *
                           load_value(host_b, c->input_type, bi);
                }
                const size_t ci = GUARD_ELEMENTS + (size_t)batch * c_stride +
                                  matrix_index(c->order, ldc, row, col);
                const size_t di = GUARD_ELEMENTS + (size_t)batch * d_stride +
                                  matrix_index(c->order, ldd, row, col);
                float value = c->alpha * sum +
                    c->beta * load_value(host_c, c->output_type, ci) + bias_value;
                if (is_gelu)
                    value = 0.5f * value * (1.0f + erff(value * 0.7071067811865475f));
                else if (is_relu) {
                    if (value < 0.0f)
                        saw_negative_relu_input = 1;
                    else
                        saw_nonnegative_relu_input = 1;
                    if (value < 0.0f)
                        value = 0.0f;
                }
                const float actual = load_value(host_d, c->output_type, di);
                const float tolerance = c->output_type == CUDA_R_32F ? 6.0e-5f :
                    (c->output_type == CUDA_R_16F ? 2.5e-3f : 1.5e-2f);
                if (!isfinite(actual) || fabsf(actual - value) > tolerance) {
                    fprintf(stderr, "%s: mismatch b=%d (%d,%d): expected %.8g got %.8g\n",
                            c->name, batch, row, col, value, actual);
                    goto cleanup;
                }
            }
        }
    }
    if (is_relu && (!saw_negative_relu_input || !saw_nonnegative_relu_input)) {
        fprintf(stderr, "%s: input values did not exercise both ReLU branches\n",
                c->name);
        goto cleanup;
    }
    for (size_t index = 0; index < d_count; index++) {
        int active = 0;
        for (int batch = 0; batch < c->batches && !active; batch++) {
            for (int row = 0; row < c->m && !active; row++) {
                for (int col = 0; col < c->n; col++) {
                    const size_t di = GUARD_ELEMENTS + (size_t)batch * d_stride +
                                      matrix_index(c->order, ldd, row, col);
                    if (di == index) {
                        active = 1;
                        break;
                    }
                }
            }
        }
        if (!active && load_value(host_d, c->output_type, index) != SENTINEL) {
            fprintf(stderr, "%s: D padding/guard changed at element %zu\n",
                    c->name, index);
            goto cleanup;
        }
    }
    printf("PASS cuBLASLt %s alpha/beta/type/layout/batch\n", c->name);
    passed = 1;

cleanup:
    if (preference) cublasLtMatmulPreferenceDestroy(preference);
    if (op) cublasLtMatmulDescDestroy(op);
    if (d_layout) cublasLtMatrixLayoutDestroy(d_layout);
    if (c_layout) cublasLtMatrixLayoutDestroy(c_layout);
    if (b_layout) cublasLtMatrixLayoutDestroy(b_layout);
    if (a_layout) cublasLtMatrixLayoutDestroy(a_layout);
    if (device_bias) check_cuda(cudaFree(device_bias), "free epilogue bias");
    if (device_d) check_cuda(cudaFree(device_d), "free epilogue D");
    if (device_c) check_cuda(cudaFree(device_c), "free epilogue C");
    if (device_b) check_cuda(cudaFree(device_b), "free epilogue B");
    if (device_a) check_cuda(cudaFree(device_a), "free epilogue A");
    free(check_bias); free(check_c); free(check_b); free(check_a);
    free(host_bias); free(host_d); free(host_c); free(host_b); free(host_a);
    return passed;
}


int main(void)
{
    cublasLtHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    void *workspace = NULL;
    const size_t workspace_bytes = 1u << 20;
    int ok = 0;
    MatmulCase cases[] = {
        {
            .name = "rank2-f32-transposed-pitched-out-of-place",
            .m = 19, .n = 13, .k = 11, .batches = 1,
            .trans_a = CUBLAS_OP_T, .trans_b = CUBLAS_OP_N,
            .input_type = CUDA_R_32F,
            .order_a = CUBLASLT_ORDER_ROW, .order_b = CUBLASLT_ORDER_COL,
            .order_c = CUBLASLT_ORDER_ROW, .order_d = CUBLASLT_ORDER_ROW,
            .ld_a = 22, .ld_b = 14, .ld_c = 16, .ld_d = 19,
            .stride_a = 0, .stride_b = 0, .stride_c = 0, .stride_d = 0,
            .alpha = 0.73f, .beta = -0.31f,
        },
        {
            .name = "rank2-f32-all-column-op-c",
            .m = 7, .n = 5, .k = 3, .batches = 1,
            .trans_a = CUBLAS_OP_C, .trans_b = CUBLAS_OP_C,
            .input_type = CUDA_R_32F,
            .order_a = CUBLASLT_ORDER_COL, .order_b = CUBLASLT_ORDER_COL,
            .order_c = CUBLASLT_ORDER_COL, .order_d = CUBLASLT_ORDER_COL,
            .ld_a = 5, .ld_b = 7, .ld_c = 9, .ld_d = 10,
            .stride_a = 0, .stride_b = 0, .stride_c = 0, .stride_d = 0,
            .alpha = 0.61f, .beta = 0.23f,
        },
        {
            .name = "rank3-f16-broadcast-a-c-ld0-beta0",
            .m = 9, .n = 7, .k = 5, .batches = 3,
            .trans_a = CUBLAS_OP_N, .trans_b = CUBLAS_OP_T,
            .input_type = CUDA_R_16F,
            .order_a = CUBLASLT_ORDER_ROW, .order_b = CUBLASLT_ORDER_COL,
            .order_c = CUBLASLT_ORDER_ROW, .order_d = CUBLASLT_ORDER_ROW,
            .ld_a = 8, .ld_b = 11, .ld_c = 0, .ld_d = 10,
            .stride_a = 0, .stride_b = 59, .stride_c = 10, .stride_d = 97,
            .alpha = 1.25f, .beta = 0.0f,
        },
        {
            .name = "rank3-bf16-broadcast-c-ld0-beta",
            .m = 9, .n = 7, .k = 5, .batches = 3,
            .trans_a = CUBLAS_OP_N, .trans_b = CUBLAS_OP_T,
            .input_type = CUDA_R_16BF,
            .order_a = CUBLASLT_ORDER_COL, .order_b = CUBLASLT_ORDER_ROW,
            .order_c = CUBLASLT_ORDER_ROW, .order_d = CUBLASLT_ORDER_ROW,
            .ld_a = 11, .ld_b = 7, .ld_c = 0, .ld_d = 11,
            .stride_a = 0, .stride_b = 53, .stride_c = 10, .stride_d = 105,
            .alpha = 0.91f, .beta = 0.42f,
        },
    };
    EpilogueCase epilogue_cases[] = {
        {
            .name = "relu-f32-row-major",
            .m = 7, .n = 5, .k = 4, .batches = 1,
            .order = CUBLASLT_ORDER_ROW,
            .input_type = CUDA_R_32F, .output_type = CUDA_R_32F,
            .bias_type = CUDA_R_32F, .epilogue = CUBLASLT_EPILOGUE_RELU,
            .alpha = -0.83f, .beta = 0.37f,
        },
        {
            .name = "bias-f16-row-major-batched",
            .m = 7, .n = 5, .k = 4, .batches = 2,
            .order = CUBLASLT_ORDER_ROW,
            .input_type = CUDA_R_16F, .output_type = CUDA_R_16F,
            .bias_type = CUDA_R_16F,
            .epilogue = CUBLASLT_EPILOGUE_BIAS,
            .bias_batch_stride = 10,
            .alpha = 0.67f, .beta = -0.42f,
        },
        {
            .name = "relu-bias-bf16-column-major-broadcast",
            .m = 7, .n = 5, .k = 4, .batches = 2,
            .order = CUBLASLT_ORDER_COL,
            .input_type = CUDA_R_16BF, .output_type = CUDA_R_16BF,
            .bias_type = CUDA_R_16BF,
            .epilogue = CUBLASLT_EPILOGUE_RELU_BIAS,
            .alpha = 0.91f, .beta = -0.23f,
        },
        {
            .name = "gelu-f32-column-major",
            .m = 7, .n = 5, .k = 4, .batches = 1,
            .order = CUBLASLT_ORDER_COL,
            .input_type = CUDA_R_32F, .output_type = CUDA_R_32F,
            .bias_type = CUDA_R_32F, .epilogue = CUBLASLT_EPILOGUE_GELU,
            .alpha = 0.73f, .beta = -0.31f,
        },
        {
            .name = "gelu-bias-f16-row-major-batched-f32-bias",
            .m = 7, .n = 5, .k = 4, .batches = 2,
            .order = CUBLASLT_ORDER_ROW,
            .input_type = CUDA_R_16F, .output_type = CUDA_R_16F,
            .bias_type = CUDA_R_32F,
            .epilogue = CUBLASLT_EPILOGUE_GELU_BIAS,
            .bias_batch_stride = 10, .set_bias_type = 1,
            .alpha = -0.67f, .beta = 0.42f,
        },
        {
            .name = "gelu-bias-bf16-column-major-broadcast-bias",
            .m = 7, .n = 5, .k = 4, .batches = 2,
            .order = CUBLASLT_ORDER_COL,
            .input_type = CUDA_R_16BF, .output_type = CUDA_R_16BF,
            .bias_type = CUDA_R_16BF,
            .epilogue = CUBLASLT_EPILOGUE_GELU_BIAS,
            .alpha = 0.91f, .beta = -0.23f,
        },
    };

    if (!check_cuda(cudaSetDevice(0), "initialize main CUDA context"))
        goto cleanup;
    if (!cross_thread_shared_registry_regression())
        goto cleanup;
    if (!check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create explicit stream") ||
        !check_blas(cublasLtCreate(&handle), "cublasLtCreate") ||
        !check_cuda(cudaMalloc(&workspace, workspace_bytes), "workspace allocation"))
        goto cleanup;
    ok = 1;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        if (!run_case(handle, stream, workspace, workspace_bytes, &cases[i])) {
            ok = 0;
            break;
        }
    }
    if (ok) {
        for (size_t i = 0; i < sizeof(epilogue_cases) / sizeof(epilogue_cases[0]); i++) {
            if (!run_epilogue_case(handle, stream, &epilogue_cases[i])) {
                ok = 0;
                break;
            }
        }
    }
cleanup:
    if (workspace) check_cuda(cudaFree(workspace), "workspace free");
    if (handle) check_blas(cublasLtDestroy(handle), "cublasLtDestroy");
    if (stream) check_cuda(cudaStreamDestroy(stream), "destroy stream");
    return ok ? 0 : 1;
}
