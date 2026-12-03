#include "cusparse_test_util.h"
#include "cusparse_bsrmm_oracle.h"

enum { MB = 2, KB = 3, BLOCK = 2, NNZB = 4, M = MB * BLOCK,
       K = KB * BLOCK, N = 2,
       B_REFERENCE_COUNT = ((K + 1) * N > (N + 1) * K)
           ? (K + 1) * N : (N + 1) * K };

typedef struct {
    const char *name;
    bool fp64;
    bool device_scalars;
    int base;
    cusparseDirection_t direction;
    cusparseOperation_t operation_a;
    cusparseOperation_t operation_b;
    double alpha;
    double beta;
} BsrmmCase;

static const double block_values_row_major[NNZB * BLOCK * BLOCK] = {
    2, 1, 0, 3,
    1, -1, 2, 1,
    4, 0, 1, 2,
    0.5, 1, -2, 3
};

static size_t dense_index(size_t ld, size_t row, size_t column)
{
    return column * ld + row;
}

static void run_case(cusparseHandle_t handle, cudaStream_t stream,
                     const BsrmmCase *test)
{
    const bool transpose_a = test->operation_a != CUSPARSE_OPERATION_NON_TRANSPOSE;
    const bool transpose_b = test->operation_b != CUSPARSE_OPERATION_NON_TRANSPOSE;
    const int output_rows = transpose_a ? K : M;
    const int inner = transpose_a ? M : K;
    const int b_rows = transpose_b ? N : inner;
    const int b_columns = transpose_b ? inner : N;
    const int ldb = b_rows + 1;
    const int ldc = output_rows + 1;
    const size_t width = test->fp64 ? sizeof(double) : sizeof(float);
    const int row_offsets_host[MB + 1] = {
        test->base, test->base + 2, test->base + 4
    };
    const int column_indices_host[NNZB] = {
        test->base, test->base + 2, test->base + 1, test->base + 2
    };
    int row_offsets_storage[MB + 1], column_indices_storage[NNZB];
    for (int i = 0; i <= MB; ++i)
        write_index(row_offsets_storage, i, false, row_offsets_host[i]);
    for (int i = 0; i < NNZB; ++i)
        write_index(column_indices_storage, i, false, column_indices_host[i]);

    double block_values[NNZB * BLOCK * BLOCK];
    double b_reference[B_REFERENCE_COUNT];
    double c_reference[(M + K + 1) * N];
    const double guard = -7193.5;
    for (int i = 0; i < NNZB * BLOCK * BLOCK; ++i)
        block_values[i] = block_values_row_major[i];
    for (size_t i = 0; i < sizeof(b_reference) / sizeof(b_reference[0]); ++i)
        b_reference[i] = guard;
    for (size_t i = 0; i < sizeof(c_reference) / sizeof(c_reference[0]); ++i)
        c_reference[i] = guard;

    for (int row = 0; row < b_rows; ++row) {
        for (int column = 0; column < b_columns; ++column) {
            const int logical_row = transpose_b ? column : row;
            const int logical_column = transpose_b ? row : column;
            const int numerator = (logical_row * 5 + logical_column * 3) % 17 - 8;
            const double value = (double)numerator / 4.0;
            const size_t index = dense_index((size_t)ldb, (size_t)row,
                                             (size_t)column);
            b_reference[index] = test->fp64 ? value : (double)(float)value;
        }
    }
    for (int column = 0; column < N; ++column) {
        for (int row = 0; row < output_rows; ++row) {
            const double value = (double)((row * 3 + column * 7) % 13 - 6) / 8.0;
            c_reference[dense_index((size_t)ldc, (size_t)row,
                                    (size_t)column)] =
                test->fp64 ? value : (double)(float)value;
        }
    }

    void *values_host = calloc(NNZB * BLOCK * BLOCK, width);
    void *matrix_b_host = calloc((size_t)ldb * (size_t)b_columns, width);
    void *matrix_c_host = calloc((size_t)ldc * N, width);
    void *scalar_host = calloc(2, width);
    CHECK(values_host && matrix_b_host && matrix_c_host && scalar_host);
    for (int i = 0; i < NNZB * BLOCK * BLOCK; ++i)
        write_scalar(values_host, i, test->fp64, block_values[i]);
    for (int column = 0; column < b_columns; ++column) {
        for (int row = 0; row < ldb; ++row) {
            const size_t index = dense_index((size_t)ldb, (size_t)row,
                                             (size_t)column);
            write_scalar(matrix_b_host, (int)index, test->fp64,
                         b_reference[index]);
        }
    }
    for (int column = 0; column < N; ++column) {
        for (int row = 0; row < ldc; ++row) {
            const size_t index = dense_index((size_t)ldc, (size_t)row,
                                             (size_t)column);
            write_scalar(matrix_c_host, (int)index, test->fp64,
                         c_reference[index]);
        }
    }
    write_scalar(scalar_host, 0, test->fp64, test->alpha);
    write_scalar(scalar_host, 1, test->fp64, test->beta);

    void *device_rows = upload(row_offsets_storage, sizeof(row_offsets_storage));
    void *device_columns = upload(column_indices_storage, sizeof(column_indices_storage));
    void *device_values = upload(values_host, NNZB * BLOCK * BLOCK * width);
    void *device_b = upload(matrix_b_host, (size_t)ldb * b_columns * width);
    void *device_c = upload(matrix_c_host, (size_t)ldc * N * width);
    void *device_scalars = test->device_scalars ? upload(scalar_host, 2 * width) : NULL;
    const void *alpha = test->device_scalars ? device_scalars : scalar_host;
    const void *beta = test->device_scalars
        ? (const char *)device_scalars + width : (const char *)scalar_host + width;

    cusparseMatDescr_t descriptor = NULL;
    SPARSE(cusparseCreateMatDescr(&descriptor));
    SPARSE(cusparseSetMatType(descriptor, CUSPARSE_MATRIX_TYPE_GENERAL));
    SPARSE(cusparseSetMatIndexBase(descriptor,
        test->base ? CUSPARSE_INDEX_BASE_ONE : CUSPARSE_INDEX_BASE_ZERO));
    SPARSE(cusparseSetPointerMode(handle, test->device_scalars
        ? CUSPARSE_POINTER_MODE_DEVICE : CUSPARSE_POINTER_MODE_HOST));

    const cusparseStatus_t result = test->fp64
        ? cusparseDbsrmm(handle, test->direction, test->operation_a,
            test->operation_b, MB, N, KB, NNZB, (const double *)alpha, descriptor,
            device_values, device_rows, device_columns, BLOCK,
            device_b, ldb, (const double *)beta, device_c, ldc)
        : cusparseSbsrmm(handle, test->direction, test->operation_a,
            test->operation_b, MB, N, KB, NNZB, (const float *)alpha, descriptor,
            device_values, device_rows, device_columns, BLOCK,
            device_b, ldb, (const float *)beta, device_c, ldc);
    if (result != CUSPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "%s BSRMM: %s\n", test->name,
                cusparseGetErrorName(result));
        exit(EXIT_FAILURE);
    }

    nvk_bsrmm_cpu_problem oracle = {
        .block_rows = MB, .block_columns = KB, .block_dim = BLOCK,
        .block_nnz = NNZB, .index_base = test->base, .n = N,
        .direction = test->direction == CUSPARSE_DIRECTION_ROW
            ? NVK_BSRMM_ROW_BLOCKS : NVK_BSRMM_COLUMN_BLOCKS,
        .transpose_a = transpose_a, .transpose_b = transpose_b,
        .row_offsets = row_offsets_host, .column_indices = column_indices_host,
        .block_values = block_values, .matrix_b = b_reference,
        .leading_dimension_b = ldb, .alpha = test->alpha, .beta = test->beta,
        .matrix_c = c_reference, .leading_dimension_c = ldc
    };
    CHECK(nvk_cusparse_bsrmm_cpu_oracle(&oracle));
    CUDA(cudaStreamSynchronize(stream));
    void *actual = calloc((size_t)ldc * N, width);
    CHECK(actual != NULL);
    CUDA(cudaMemcpy(actual, device_c, (size_t)ldc * N * width,
                    cudaMemcpyDeviceToHost));
    const double tolerance = test->fp64 ? 1e-11 : 1e-5;
    for (int column = 0; column < N; ++column) {
        for (int row = 0; row < ldc; ++row) {
            const size_t index = dense_index((size_t)ldc, (size_t)row,
                                             (size_t)column);
            const double got = read_scalar(actual, (int)index, test->fp64);
            const double expected = c_reference[index];
            if (!(fabs(got - expected) <= tolerance * (1.0 + fabs(expected)))) {
                fprintf(stderr, "%s output[%d,%d]=%.17g expected %.17g\n",
                        test->name, row, column, got, expected);
                exit(EXIT_FAILURE);
            }
        }
    }

    const double invalid_before = read_scalar(actual, 0, test->fp64);
    const cusparseStatus_t invalid_ld = test->fp64
        ? cusparseDbsrmm(handle, test->direction, test->operation_a,
            test->operation_b, MB, N, KB, NNZB, (const double *)alpha, descriptor,
            device_values, device_rows, device_columns, BLOCK,
            device_b, ldb, (const double *)beta, device_c, output_rows - 1)
        : cusparseSbsrmm(handle, test->direction, test->operation_a,
            test->operation_b, MB, N, KB, NNZB, (const float *)alpha, descriptor,
            device_values, device_rows, device_columns, BLOCK,
            device_b, ldb, (const float *)beta, device_c, output_rows - 1);
    CHECK(invalid_ld == CUSPARSE_STATUS_INVALID_VALUE);
    CUDA(cudaMemcpy(actual, device_c, (size_t)ldc * N * width,
                    cudaMemcpyDeviceToHost));
    CHECK(read_scalar(actual, 0, test->fp64) == invalid_before);

    const cusparseStatus_t unsupported_block = test->fp64
        ? cusparseDbsrmm(handle, test->direction, test->operation_a,
            test->operation_b, MB, N, KB, NNZB, (const double *)alpha, descriptor,
            device_values, device_rows, device_columns, 1,
            device_b, ldb, (const double *)beta, device_c, ldc)
        : cusparseSbsrmm(handle, test->direction, test->operation_a,
            test->operation_b, MB, N, KB, NNZB, (const float *)alpha, descriptor,
            device_values, device_rows, device_columns, 1,
            device_b, ldb, (const float *)beta, device_c, ldc);
    CHECK(unsupported_block == CUSPARSE_STATUS_NOT_SUPPORTED);

    free(actual); free(values_host); free(matrix_b_host); free(matrix_c_host);
    free(scalar_host);
    CUDA(cudaFree(device_rows)); CUDA(cudaFree(device_columns));
    CUDA(cudaFree(device_values)); CUDA(cudaFree(device_b)); CUDA(cudaFree(device_c));
    if (device_scalars)
        CUDA(cudaFree(device_scalars));
    SPARSE(cusparseDestroyMatDescr(descriptor));
    SPARSE(cusparseSetPointerMode(handle, CUSPARSE_POINTER_MODE_HOST));
}

int main(void)
{
    const BsrmmCase cases[] = {
        {"fp32 row/base0 N,N host", false, false, 0,
         CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
         CUSPARSE_OPERATION_NON_TRANSPOSE, 0.75, 0.5},
        {"fp64 column/base1 T,T device", true, true, 1,
         CUSPARSE_DIRECTION_COLUMN, CUSPARSE_OPERATION_TRANSPOSE,
         CUSPARSE_OPERATION_TRANSPOSE, -0.5, 0.25}
    };
    cusparseHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    SPARSE(cusparseCreate(&handle));
    CUDA(cudaStreamCreate(&stream));
    SPARSE(cusparseSetStream(handle, stream));
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
        run_case(handle, stream, &cases[i]);
    SPARSE(cusparseDestroy(handle));
    CUDA(cudaStreamDestroy(stream));
    puts("cuSPARSE BSRMM GPU fixture: PASS");
    return 0;
}
