#include "cusparse_test_util.h"
#include "cusparse_sddmm_oracle.h"

enum { M = 3, K = 4, N = 2, NNZ = 3 };

typedef struct {
    const char *name;
    bool fp64, coo, device_scalars;
    bool wide_offsets, wide_indices;
    int base;
    cusparseOrder_t a_order, b_order;
    cusparseOperation_t op_a, op_b;
} SddmmCase;

static size_t dense_index(cusparseOrder_t order, size_t ld,
                          size_t row, size_t column)
{
    return order == CUSPARSE_ORDER_ROW ? row * ld + column : column * ld + row;
}

static void fill_dense(const SddmmCase *test, bool is_a, void *typed,
                       double *oracle, int64_t rows, int64_t columns,
                       int64_t ld, cusparseOrder_t order, int transposed)
{
    const size_t count = order == CUSPARSE_ORDER_ROW
        ? (size_t)rows * (size_t)ld : (size_t)columns * (size_t)ld;
    for (size_t i = 0; i < count; ++i) {
        write_scalar(typed, (int)i, test->fp64, NAN);
        oracle[i] = NAN;
    }
    for (int64_t row = 0; row < (is_a ? M : K); ++row) {
        for (int64_t column = 0; column < (is_a ? K : N); ++column) {
            const int64_t physical_row = transposed ? column : row;
            const int64_t physical_column = transposed ? row : column;
            const size_t index = dense_index(order, (size_t)ld,
                (size_t)physical_row, (size_t)physical_column);
            const int numerator = is_a
                ? (int)((row * 5 + column * 3) % 17) - 8
                : (int)((row * 7 + column * 2) % 19) - 9;
            const double value = (double)numerator / (is_a ? 11.0 : 13.0);
            write_scalar(typed, (int)index, test->fp64, value);
            oracle[index] = value;
        }
    }
}

static void run_case(cusparseHandle_t handle, cudaStream_t stream,
                     const SddmmCase *test)
{
    const bool ta = test->op_a != CUSPARSE_OPERATION_NON_TRANSPOSE;
    const bool tb = test->op_b != CUSPARSE_OPERATION_NON_TRANSPOSE;
    const int64_t a_rows = ta ? K : M, a_columns = ta ? M : K;
    const int64_t b_rows = tb ? N : K, b_columns = tb ? K : N;
    const cusparseIndexType_t offset_type = test->wide_offsets
        ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I;
    const cusparseIndexType_t index_type = test->wide_indices
        ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I;
    const cudaDataType type = test->fp64 ? CUDA_R_64F : CUDA_R_32F;
    const size_t width = test->fp64 ? sizeof(double) : sizeof(float);
    const size_t a_ld = (test->a_order == CUSPARSE_ORDER_ROW ? a_columns : a_rows) + 2;
    const size_t b_ld = (test->b_order == CUSPARSE_ORDER_ROW ? b_columns : b_rows) + 3;
    const size_t a_count = test->a_order == CUSPARSE_ORDER_ROW
        ? (size_t)a_rows * a_ld : (size_t)a_columns * a_ld;
    const size_t b_count = test->b_order == CUSPARSE_ORDER_ROW
        ? (size_t)b_rows * b_ld : (size_t)b_columns * b_ld;
    const double alpha_value = 1.25, beta_value = -0.5;
    const int64_t sparse_rows[NNZ] = {0, 0, 2};
    const int64_t sparse_columns[NNZ] = {0, 1, 1};
    double initial[NNZ] = {0.5, -0.75, 1.25};
    double expected[NNZ] = {0};
    void *a_host = calloc(a_count, width), *b_host = calloc(b_count, width);
    double *a_oracle = calloc(a_count, sizeof(double));
    double *b_oracle = calloc(b_count, sizeof(double));
    void *c_values_host = calloc(NNZ, width);
    void *scalar_host = calloc(2, width);
    CHECK(a_host && b_host && a_oracle && b_oracle && c_values_host && scalar_host);
    fill_dense(test, true, a_host, a_oracle, a_rows, a_columns, a_ld,
               test->a_order, ta);
    fill_dense(test, false, b_host, b_oracle, b_rows, b_columns, b_ld,
               test->b_order, tb);
    for (int i = 0; i < NNZ; ++i)
        write_scalar(c_values_host, i, test->fp64, initial[i]);
    write_scalar(scalar_host, 0, test->fp64, alpha_value);
    write_scalar(scalar_host, 1, test->fp64, beta_value);

    const size_t offset_width = test->wide_offsets ? sizeof(int64_t) : sizeof(int32_t);
    const size_t index_width = test->wide_indices ? sizeof(int64_t) : sizeof(int32_t);
    void *offsets_host = NULL, *row_host = NULL, *column_host = NULL;
    void *device_offsets = NULL, *device_rows = NULL, *device_columns = NULL;
    if (test->coo) {
        row_host = calloc(NNZ, index_width);
        column_host = calloc(NNZ, index_width);
        CHECK(row_host && column_host);
        for (int i = 0; i < NNZ; ++i) {
            write_index(row_host, i, test->wide_indices, (int)sparse_rows[i] + test->base);
            write_index(column_host, i, test->wide_indices,
                        (int)sparse_columns[i] + test->base);
        }
        device_rows = upload(row_host, NNZ * index_width);
        device_columns = upload(column_host, NNZ * index_width);
    } else {
        offsets_host = calloc(M + 1, offset_width);
        column_host = calloc(NNZ, index_width);
        CHECK(offsets_host && column_host);
        const int64_t offsets[M + 1] = {0, 2, 2, 3};
        for (int i = 0; i <= M; ++i)
            write_index(offsets_host, i, test->wide_offsets,
                        (int)offsets[i] + test->base);
        for (int i = 0; i < NNZ; ++i)
            write_index(column_host, i, test->wide_indices,
                        (int)sparse_columns[i] + test->base);
        device_offsets = upload(offsets_host, (M + 1) * offset_width);
        device_columns = upload(column_host, NNZ * index_width);
    }

    void *device_a = upload(a_host, a_count * width);
    void *device_b = upload(b_host, b_count * width);
    void *device_values = upload(c_values_host, NNZ * width);
    cusparseConstDnMatDescr_t a = NULL, b = NULL;
    SPARSE(cusparseCreateConstDnMat(&a, a_rows, a_columns, (int64_t)a_ld,
                                    device_a, type, test->a_order));
    SPARSE(cusparseCreateConstDnMat(&b, b_rows, b_columns, (int64_t)b_ld,
                                    device_b, type, test->b_order));
    cusparseSpMatDescr_t c = NULL;
    if (test->coo) {
        SPARSE(cusparseCreateCoo(&c, M, N, NNZ, device_rows, device_columns,
                                 device_values, index_type, test->base, type));
    } else {
        SPARSE(cusparseCreateCsr(&c, M, N, NNZ, device_offsets, device_columns,
                                 device_values, offset_type, index_type,
                                 test->base, type));
    }

    int64_t bad_rows = b_rows + 1;
    int64_t bad_ld = test->b_order == CUSPARSE_ORDER_ROW ? b_columns + 3 : bad_rows;
    cusparseConstDnMatDescr_t bad_b = NULL;
    SPARSE(cusparseCreateConstDnMat(&bad_b, bad_rows, b_columns, bad_ld,
                                    device_b, type, test->b_order));
    size_t invalid_buffer = 77;
    CHECK(cusparseSDDMM_bufferSize(handle, test->op_a, test->op_b,
        &alpha_value, a, bad_b, &beta_value, c, type,
        CUSPARSE_SDDMM_ALG_DEFAULT, &invalid_buffer) == CUSPARSE_STATUS_INVALID_VALUE);
    CHECK(invalid_buffer == 77);
    SPARSE(cusparseDestroyDnMat(bad_b));

    void *device_alpha = NULL, *device_beta = NULL;
    const void *alpha = scalar_host, *beta = (char *)scalar_host + width;
    if (test->device_scalars) {
        void *device_scalars = upload(scalar_host, 2 * width);
        device_alpha = device_scalars;
        device_beta = (char *)device_scalars + width;
        alpha = device_alpha;
        beta = device_beta;
        SPARSE(cusparseSetPointerMode(handle, CUSPARSE_POINTER_MODE_DEVICE));
    } else {
        SPARSE(cusparseSetPointerMode(handle, CUSPARSE_POINTER_MODE_HOST));
    }
    size_t buffer_size = SIZE_MAX;
    SPARSE(cusparseSDDMM_bufferSize(handle, test->op_a, test->op_b,
        alpha, a, b, beta, c, type, CUSPARSE_SDDMM_ALG_DEFAULT,
        &buffer_size));
    CHECK(buffer_size == 0);
    SPARSE(cusparseSDDMM_preprocess(handle, test->op_a, test->op_b,
        alpha, a, b, beta, c, type, CUSPARSE_SDDMM_ALG_DEFAULT, NULL));

    nvk_sddmm_cpu_problem oracle = {
        .rows = M, .columns = N, .shared = K, .nonzeros = NNZ,
        .a_rows = a_rows, .a_columns = a_columns, .a_ld = (int64_t)a_ld,
        .b_rows = b_rows, .b_columns = b_columns, .b_ld = (int64_t)b_ld,
        .a_order = test->a_order == CUSPARSE_ORDER_ROW
            ? NVK_SDDMM_ROW_MAJOR : NVK_SDDMM_COLUMN_MAJOR,
        .b_order = test->b_order == CUSPARSE_ORDER_ROW
            ? NVK_SDDMM_ROW_MAJOR : NVK_SDDMM_COLUMN_MAJOR,
        .a_transpose = ta, .b_transpose = tb,
        .a = a_oracle, .b = b_oracle,
        .sparse_rows = sparse_rows, .sparse_columns = sparse_columns,
        .initial_values = initial, .alpha = alpha_value, .beta = beta_value,
        .expected_values = expected
    };
    CHECK(nvk_cusparse_sddmm_cpu_oracle(&oracle));
    SPARSE(cusparseSDDMM(handle, test->op_a, test->op_b, alpha, a, b, beta, c,
                          type, CUSPARSE_SDDMM_ALG_DEFAULT, NULL));
    CUDA(cudaStreamSynchronize(stream));
    void *actual = calloc(NNZ, width);
    CHECK(actual != NULL);
    CUDA(cudaMemcpy(actual, device_values, NNZ * width, cudaMemcpyDeviceToHost));
    const double tolerance = test->fp64 ? 1e-11 : 1e-5;
    for (int i = 0; i < NNZ; ++i) {
        const double got = read_scalar(actual, i, test->fp64);
        if (!(fabs(got - expected[i]) <= tolerance * (1.0 + fabs(expected[i])))) {
            fprintf(stderr, "%s nz=%d got=%.17g expected=%.17g\n",
                    test->name, i, got, expected[i]);
            exit(EXIT_FAILURE);
        }
    }

    free(actual);
    free(a_host); free(b_host); free(a_oracle); free(b_oracle);
    free(c_values_host); free(scalar_host);
    free(offsets_host); free(row_host); free(column_host);
    CUDA(cudaFree(device_a)); CUDA(cudaFree(device_b)); CUDA(cudaFree(device_values));
    if (device_offsets) CUDA(cudaFree(device_offsets));
    if (device_rows) CUDA(cudaFree(device_rows));
    if (device_columns) CUDA(cudaFree(device_columns));
    if (device_alpha) CUDA(cudaFree(device_alpha));
    SPARSE(cusparseDestroySpMat(c));
    SPARSE(cusparseDestroyDnMat(a)); SPARSE(cusparseDestroyDnMat(b));
    SPARSE(cusparseSetPointerMode(handle, CUSPARSE_POINTER_MODE_HOST));
}

int main(void)
{
    const SddmmCase cases[] = {
        {"fp32 CSR T/N host", false, false, false, false, false, 0,
         CUSPARSE_ORDER_ROW, CUSPARSE_ORDER_COL,
         CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE,
         CUSPARSE_OPERATION_NON_TRANSPOSE},
        {"fp64 COO N/T device", true, true, true, false, true, 1,
         CUSPARSE_ORDER_COL, CUSPARSE_ORDER_ROW,
         CUSPARSE_OPERATION_NON_TRANSPOSE,
         CUSPARSE_OPERATION_TRANSPOSE},
        {"fp32 CSR T/T mixed indices", false, false, false, true, false, 1,
         CUSPARSE_ORDER_COL, CUSPARSE_ORDER_ROW,
         CUSPARSE_OPERATION_TRANSPOSE,
         CUSPARSE_OPERATION_TRANSPOSE}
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
    puts("cuSPARSE SDDMM GPU fixture: PASS");
    return 0;
}
