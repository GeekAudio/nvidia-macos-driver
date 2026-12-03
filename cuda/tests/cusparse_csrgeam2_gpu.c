#include "cusparse.h"
#include "cuda_runtime_api.h"
#include "cuComplex.h"

#include <limits.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

enum {
    MATRIX_ROWS = 2,
    MATRIX_COLS = 4,
    NNZ_A = 3,
    NNZ_B = 4,
    NNZ_C = 5,
    GUARD_ELEMENTS = 4
};

typedef enum {
    PRECISION_S,
    PRECISION_D,
    PRECISION_C,
    PRECISION_Z
} precision_t;

typedef union {
    float s[NNZ_C + GUARD_ELEMENTS];
    double d[NNZ_C + GUARD_ELEMENTS];
    cuComplex c[NNZ_C + GUARD_ELEMENTS];
    cuDoubleComplex z[NNZ_C + GUARD_ELEMENTS];
    max_align_t alignment;
    unsigned char bytes[(NNZ_C + GUARD_ELEMENTS) * sizeof(cuDoubleComplex)];
} value_storage;

static int check_cuda(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess)
        return 1;
    fprintf(stderr, "%s failed: %d\n", operation, (int)status);
    return 0;
}

static int check_sparse(cusparseStatus_t status, const char *operation)
{
    if (status == CUSPARSE_STATUS_SUCCESS)
        return 1;
    fprintf(stderr, "%s failed: %d\n", operation, (int)status);
    return 0;
}

static const char *precision_name(precision_t precision)
{
    switch (precision) {
    case PRECISION_S: return "S";
    case PRECISION_D: return "D";
    case PRECISION_C: return "C";
    case PRECISION_Z: return "Z";
    }
    return "?";
}

static size_t value_size(precision_t precision)
{
    switch (precision) {
    case PRECISION_S: return sizeof(float);
    case PRECISION_D: return sizeof(double);
    case PRECISION_C: return sizeof(cuComplex);
    case PRECISION_Z: return sizeof(cuDoubleComplex);
    }
    return 0;
}

static void *value_data(precision_t precision, value_storage *storage)
{
    switch (precision) {
    case PRECISION_S: return storage->s;
    case PRECISION_D: return storage->d;
    case PRECISION_C: return storage->c;
    case PRECISION_Z: return storage->z;
    }
    return NULL;
}

static void store_value(precision_t precision, value_storage *storage,
                        int index, double real, double imag)
{
    switch (precision) {
    case PRECISION_S:
        storage->s[index] = (float)real;
        break;
    case PRECISION_D:
        storage->d[index] = real;
        break;
    case PRECISION_C:
        storage->c[index].x = (float)real;
        storage->c[index].y = (float)imag;
        break;
    case PRECISION_Z:
        storage->z[index].x = real;
        storage->z[index].y = imag;
        break;
    }
}

static void load_value(precision_t precision, const value_storage *storage,
                       int index, double *real, double *imag)
{
    switch (precision) {
    case PRECISION_S:
        *real = storage->s[index];
        *imag = 0.0;
        break;
    case PRECISION_D:
        *real = storage->d[index];
        *imag = 0.0;
        break;
    case PRECISION_C:
        *real = storage->c[index].x;
        *imag = storage->c[index].y;
        break;
    case PRECISION_Z:
        *real = storage->z[index].x;
        *imag = storage->z[index].y;
        break;
    }
}

static int upload(void **device, const void *host, size_t bytes,
                  const char *operation)
{
    if (!check_cuda(cudaMalloc(device, bytes), operation))
        return 0;
    return check_cuda(cudaMemcpy(*device, host, bytes, cudaMemcpyHostToDevice),
                      operation);
}

#define BUFFER_SIZE_CALL(PREFIX, TYPE) \
    cusparse##PREFIX##csrgeam2_bufferSizeExt( \
        handle, MATRIX_ROWS, MATRIX_COLS, (const TYPE *)scalar_alpha, \
        descr_a, NNZ_A, (const TYPE *)d_values_a, d_row_a, d_col_a, \
        (const TYPE *)scalar_beta, descr_b, NNZ_B, \
        (const TYPE *)d_values_b, d_row_b, d_col_b, \
        descr_c, NULL, NULL, NULL, &workspace_bytes)

#define NUMERIC_CALL(PREFIX, TYPE) \
    cusparse##PREFIX##csrgeam2( \
        handle, MATRIX_ROWS, MATRIX_COLS, (const TYPE *)scalar_alpha, \
        descr_a, NNZ_A, (const TYPE *)d_values_a, d_row_a, d_col_a, \
        (const TYPE *)scalar_beta, descr_b, NNZ_B, \
        (const TYPE *)d_values_b, d_row_b, d_col_b, \
        descr_c, (TYPE *)d_values_c, d_row_c, d_col_c, workspace)

static int run_case(precision_t precision, int device_scalars,
                    int base_a, int base_b, int base_c)
{
    const int row_a[MATRIX_ROWS + 1] = {base_a, base_a + 2, base_a + 3};
    const int col_a[NNZ_A] = {base_a, base_a + 2, base_a + 1};
    const int row_b[MATRIX_ROWS + 1] = {base_b, base_b + 2, base_b + 4};
    const int col_b[NNZ_B] = {
        base_b, base_b + 1, base_b + 1, base_b + 3
    };
    const int expected_row_offsets[MATRIX_ROWS + 1] = {0, 3, 5};
    const int expected_col_offsets[NNZ_C] = {0, 1, 2, 1, 3};
    const double expected_real[4][NNZ_C] = {
        {11, 12, 4, 11, -9},
        {11, 12, 4, 11, -9},
        {8, 3, 3, 2, -1},
        {8, 3, 3, 2, -1}
    };
    const double expected_imag[4][NNZ_C] = {
        {0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0},
        {-2, -5, 4, -6, 5},
        {-2, -5, 4, -6, 5}
    };
    const int guard_int = 0x5a5a5a5a;
    const size_t element_bytes = value_size(precision);
    const size_t values_bytes = (NNZ_C + GUARD_ELEMENTS) * element_bytes;
    const size_t live_values_bytes = NNZ_C * element_bytes;
    const size_t guard_values_bytes = GUARD_ELEMENTS * element_bytes;
    value_storage values_a = {0}, values_b = {0}, values_c = {0};
    value_storage alpha_host = {0}, beta_host = {0};
    int host_rows[MATRIX_ROWS + 1 + GUARD_ELEMENTS];
    int host_columns[NNZ_C + GUARD_ELEMENTS];
    cusparseHandle_t handle = NULL;
    cusparseMatDescr_t descr_a = NULL, descr_b = NULL, descr_c = NULL;
    cudaStream_t stream = NULL;
    int *d_row_a = NULL, *d_col_a = NULL, *d_row_b = NULL, *d_col_b = NULL;
    int *d_row_c = NULL, *d_col_c = NULL;
    void *d_values_a = NULL, *d_values_b = NULL, *d_values_c = NULL;
    void *d_alpha = NULL, *d_beta = NULL, *workspace = NULL;
    void *scalar_alpha, *scalar_beta;
    size_t workspace_bytes = 0;
    int nnz_total = -1;
    int success = 0;
    int row;

    /* Inputs have sorted, unique columns per row. A and B overlap at two
     * coordinates; the expected result merges each shared coordinate once. */
    store_value(precision, &values_a, 0, 1, -1);
    store_value(precision, &values_a, 1, 2, 1);
    store_value(precision, &values_a, 2, -2, 0);
    store_value(precision, &values_b, 0, 3, 2);
    store_value(precision, &values_b, 1, 4, -1);
    store_value(precision, &values_b, 2, 5, 1);
    store_value(precision, &values_b, 3, -3, 2);
    if (precision == PRECISION_C || precision == PRECISION_Z) {
        store_value(precision, &alpha_host, 0, 2, 1);
        store_value(precision, &beta_host, 0, 1, -1);
    } else {
        store_value(precision, &alpha_host, 0, 2, 0);
        store_value(precision, &beta_host, 0, 3, 0);
    }
    scalar_alpha = value_data(precision, &alpha_host);
    scalar_beta = value_data(precision, &beta_host);

    if (!check_sparse(cusparseCreate(&handle), "cusparseCreate") ||
        !check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                    "create explicit stream") ||
        !check_sparse(cusparseSetStream(handle, stream), "set explicit stream") ||
        !check_sparse(cusparseCreateMatDescr(&descr_a), "create A descriptor") ||
        !check_sparse(cusparseCreateMatDescr(&descr_b), "create B descriptor") ||
        !check_sparse(cusparseCreateMatDescr(&descr_c), "create C descriptor") ||
        !check_sparse(cusparseSetMatIndexBase(
            descr_a, base_a ? CUSPARSE_INDEX_BASE_ONE : CUSPARSE_INDEX_BASE_ZERO),
            "set A index base") ||
        !check_sparse(cusparseSetMatIndexBase(
            descr_b, base_b ? CUSPARSE_INDEX_BASE_ONE : CUSPARSE_INDEX_BASE_ZERO),
            "set B index base") ||
        !check_sparse(cusparseSetMatIndexBase(
            descr_c, base_c ? CUSPARSE_INDEX_BASE_ONE : CUSPARSE_INDEX_BASE_ZERO),
            "set C index base"))
        goto cleanup;

    if (!upload((void **)&d_row_a, row_a, sizeof(row_a), "upload A rows") ||
        !upload((void **)&d_col_a, col_a, sizeof(col_a), "upload A columns") ||
        !upload(&d_values_a, value_data(precision, &values_a),
                NNZ_A * element_bytes, "upload A values") ||
        !upload((void **)&d_row_b, row_b, sizeof(row_b), "upload B rows") ||
        !upload((void **)&d_col_b, col_b, sizeof(col_b), "upload B columns") ||
        !upload(&d_values_b, value_data(precision, &values_b),
                NNZ_B * element_bytes, "upload B values") ||
        !check_cuda(cudaMalloc((void **)&d_row_c,
                sizeof(int) * (MATRIX_ROWS + 1 + GUARD_ELEMENTS)),
                "allocate C rows") ||
        !check_cuda(cudaMalloc((void **)&d_col_c,
                sizeof(int) * (NNZ_C + GUARD_ELEMENTS)),
                "allocate C columns") ||
        !check_cuda(cudaMalloc(&d_values_c, values_bytes), "allocate C values") ||
        !check_cuda(cudaMemset(d_row_c, 0x5a,
                sizeof(int) * (MATRIX_ROWS + 1 + GUARD_ELEMENTS)),
                "initialize C row guard") ||
        !check_cuda(cudaMemset(d_col_c, 0x5a,
                sizeof(int) * (NNZ_C + GUARD_ELEMENTS)),
                "initialize C column guard") ||
        !check_cuda(cudaMemset(d_values_c, 0xa5, values_bytes),
                "initialize C value guard") ||
        !check_cuda(cudaMalloc(&d_alpha, element_bytes), "allocate alpha") ||
        !check_cuda(cudaMalloc(&d_beta, element_bytes), "allocate beta"))
        goto cleanup;

    if (!check_cuda(cudaMemcpy(d_alpha, scalar_alpha, element_bytes,
                               cudaMemcpyHostToDevice), "upload alpha") ||
        !check_cuda(cudaMemcpy(d_beta, scalar_beta, element_bytes,
                               cudaMemcpyHostToDevice), "upload beta"))
        goto cleanup;
    if (device_scalars) {
        scalar_alpha = d_alpha;
        scalar_beta = d_beta;
    }

    if (!check_sparse(cusparseSetPointerMode(
            handle, device_scalars ? CUSPARSE_POINTER_MODE_DEVICE
                                   : CUSPARSE_POINTER_MODE_HOST),
            "set scalar pointer mode"))
        goto cleanup;
    switch (precision) {
    case PRECISION_S:
        if (!check_sparse(BUFFER_SIZE_CALL(S, float), "S bufferSizeExt"))
            goto cleanup;
        break;
    case PRECISION_D:
        if (!check_sparse(BUFFER_SIZE_CALL(D, double), "D bufferSizeExt"))
            goto cleanup;
        break;
    case PRECISION_C:
        if (!check_sparse(BUFFER_SIZE_CALL(C, cuComplex), "C bufferSizeExt"))
            goto cleanup;
        break;
    case PRECISION_Z:
        if (!check_sparse(BUFFER_SIZE_CALL(Z, cuDoubleComplex), "Z bufferSizeExt"))
            goto cleanup;
        break;
    }
    if (workspace_bytes &&
        !check_cuda(cudaMalloc(&workspace, workspace_bytes), "allocate workspace"))
        goto cleanup;

    /* The legacy nnz-total result is a host output. Keep this structural call
     * in host pointer mode, then restore the requested scalar mode for numeric. */
    if (!check_sparse(cusparseSetPointerMode(
            handle, CUSPARSE_POINTER_MODE_HOST), "set host nnz pointer mode") ||
        !check_sparse(cusparseXcsrgeam2Nnz(
            handle, MATRIX_ROWS, MATRIX_COLS,
            descr_a, NNZ_A, d_row_a, d_col_a,
            descr_b, NNZ_B, d_row_b, d_col_b,
            descr_c, d_row_c, &nnz_total, workspace), "csrgeam2Nnz") ||
        !check_cuda(cudaStreamSynchronize(stream), "synchronize nnz stream") ||
        nnz_total != NNZ_C) {
        fprintf(stderr, "csrgeam2Nnz returned %d, expected %d\n",
                nnz_total, NNZ_C);
        goto cleanup;
    }
    if (!check_sparse(cusparseSetPointerMode(
            handle, device_scalars ? CUSPARSE_POINTER_MODE_DEVICE
                                   : CUSPARSE_POINTER_MODE_HOST),
            "restore scalar pointer mode"))
        goto cleanup;

    switch (precision) {
    case PRECISION_S:
        if (!check_sparse(NUMERIC_CALL(S, float), "S numeric"))
            goto cleanup;
        break;
    case PRECISION_D:
        if (!check_sparse(NUMERIC_CALL(D, double), "D numeric"))
            goto cleanup;
        break;
    case PRECISION_C:
        if (!check_sparse(NUMERIC_CALL(C, cuComplex), "C numeric"))
            goto cleanup;
        break;
    case PRECISION_Z:
        if (!check_sparse(NUMERIC_CALL(Z, cuDoubleComplex), "Z numeric"))
            goto cleanup;
        break;
    }
    if (!check_cuda(cudaStreamSynchronize(stream), "synchronize numeric stream") ||
        !check_cuda(cudaMemcpy(host_rows, d_row_c, sizeof(host_rows),
                               cudaMemcpyDeviceToHost), "download C rows") ||
        !check_cuda(cudaMemcpy(host_columns, d_col_c, sizeof(host_columns),
                               cudaMemcpyDeviceToHost), "download C columns") ||
        !check_cuda(cudaMemcpy(values_c.bytes, d_values_c, values_bytes,
                               cudaMemcpyDeviceToHost), "download C values"))
        goto cleanup;

    for (row = 0; row <= MATRIX_ROWS; ++row) {
        const int expected = expected_row_offsets[row] + base_c;
        if (host_rows[row] != expected) {
            fprintf(stderr, "%s row[%d]=%d, expected %d\n",
                    precision_name(precision), row, host_rows[row], expected);
            goto cleanup;
        }
    }
    for (row = 0; row < NNZ_C; ++row) {
        double actual_real, actual_imag;
        const int expected_column = expected_col_offsets[row] + base_c;
        load_value(precision, &values_c, row, &actual_real, &actual_imag);
        if (host_columns[row] != expected_column ||
            actual_real != expected_real[precision][row] ||
            actual_imag != expected_imag[precision][row]) {
            fprintf(stderr,
                "%s output[%d]: col=%d value=(%.9g,%.9g), expected col=%d value=(%.9g,%.9g)\n",
                precision_name(precision), row, host_columns[row],
                actual_real, actual_imag, expected_column,
                expected_real[precision][row], expected_imag[precision][row]);
            goto cleanup;
        }
    }

    for (row = MATRIX_ROWS + 1; row < MATRIX_ROWS + 1 + GUARD_ELEMENTS; ++row) {
        if (host_rows[row] != guard_int) {
            fprintf(stderr, "%s overwrote C row guard[%d]\n",
                    precision_name(precision), row - MATRIX_ROWS - 1);
            goto cleanup;
        }
    }
    for (row = NNZ_C; row < NNZ_C + GUARD_ELEMENTS; ++row) {
        if (host_columns[row] != guard_int) {
            fprintf(stderr, "%s overwrote C column guard[%d]\n",
                    precision_name(precision), row - NNZ_C);
            goto cleanup;
        }
    }
    for (row = 0; row < (int)guard_values_bytes; ++row) {
        if (values_c.bytes[live_values_bytes + (size_t)row] != 0xa5) {
            fprintf(stderr, "%s overwrote C value guard byte[%d]\n",
                    precision_name(precision), row);
            goto cleanup;
        }
    }

    printf("CSRGEAM2 %s precision, %s scalars, bases A/B/C=%d/%d/%d passed\n",
           precision_name(precision), device_scalars ? "device" : "host",
           base_a, base_b, base_c);
    success = 1;

cleanup:
    if (stream)
        (void)cudaStreamSynchronize(stream);
    if (workspace) (void)cudaFree(workspace);
    if (d_beta) (void)cudaFree(d_beta);
    if (d_alpha) (void)cudaFree(d_alpha);
    if (d_values_c) (void)cudaFree(d_values_c);
    if (d_col_c) (void)cudaFree(d_col_c);
    if (d_row_c) (void)cudaFree(d_row_c);
    if (d_values_b) (void)cudaFree(d_values_b);
    if (d_col_b) (void)cudaFree(d_col_b);
    if (d_row_b) (void)cudaFree(d_row_b);
    if (d_values_a) (void)cudaFree(d_values_a);
    if (d_col_a) (void)cudaFree(d_col_a);
    if (d_row_a) (void)cudaFree(d_row_a);
    if (descr_c) (void)cusparseDestroyMatDescr(descr_c);
    if (descr_b) (void)cusparseDestroyMatDescr(descr_b);
    if (descr_a) (void)cusparseDestroyMatDescr(descr_a);
    if (handle) (void)cusparseDestroy(handle);
    if (stream) (void)cudaStreamDestroy(stream);
    return success;
}

int main(void)
{
    precision_t precision;
    int device_scalars;
    int case_number = 0;

    for (precision = PRECISION_S; precision <= PRECISION_Z; ++precision) {
        for (device_scalars = 0; device_scalars <= 1; ++device_scalars) {
            const int base_a = case_number & 1;
            const int base_b = 1 - base_a;
            const int base_c = (case_number >> 1) & 1;
            if (!run_case(precision, device_scalars,
                          base_a, base_b, base_c))
                return 1;
            ++case_number;
        }
    }
    return 0;
}

#undef BUFFER_SIZE_CALL
#undef NUMERIC_CALL
