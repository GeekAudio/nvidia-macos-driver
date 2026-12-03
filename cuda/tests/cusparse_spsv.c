#include "cusparse_test_util.h"

typedef struct {
    const char *label;
    bool lower;
    bool transpose;
    bool fp64;
    bool unit_diagonal;
    bool device_alpha;
    bool wide_offsets;
    bool wide_indices;
    int base;
    bool update_values;
} Case;

enum { N = 7, MAX_NNZ = N * (N + 1) / 2 };

static double matrix_value(int row, int column, bool fp64, bool updated)
{
    if (row == column)
        return updated ? 2.0 + row * 0.125 : 4.0 + row * 0.25;
    double value = ((row * 5 + column * 3) % 7 - 3) / 16.0;
    if (updated)
        value *= 0.75;
    return fp64 ? value : (float)value;
}

static void expected_solution(const Case *test, const double *values,
                              const int *row_of_position, const int *columns,
                              const double *x, double alpha, double *expected)
{
    const bool effective_lower = test->lower != test->transpose;
    for (int step = 0; step < N; ++step) {
        const int row = effective_lower ? step : N - 1 - step;
        double sum = alpha * x[row];
        double diagonal = 0;
        for (int position = 0; position < MAX_NNZ; ++position) {
            const int source_row = row_of_position[position];
            const int source_column = columns[position];
            const int logical_row = test->transpose ? source_column : source_row;
            const int logical_column = test->transpose ? source_row : source_column;
            if (logical_row != row)
                continue;
            if (logical_column == row)
                diagonal += values[position];
            else if ((effective_lower && logical_column < row) ||
                     (!effective_lower && logical_column > row))
                sum -= values[position] * expected[logical_column];
        }
        expected[row] = test->unit_diagonal ? sum : sum / diagonal;
    }
}

static void run_case(cusparseHandle_t handle, const Case *test)
{
    const size_t width = test->fp64 ? sizeof(double) : sizeof(float);
    const size_t offset_width = test->wide_offsets ? sizeof(int64_t) : sizeof(int32_t);
    const size_t index_width = test->wide_indices ? sizeof(int64_t) : sizeof(int32_t);
    const cudaDataType type = test->fp64 ? CUDA_R_64F : CUDA_R_32F;
    const cusparseIndexType_t offset_type = test->wide_offsets ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I;
    const cusparseIndexType_t index_type = test->wide_indices ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I;
    const double alpha = -0.875;
    const float alpha32 = (float)alpha;
    const void *host_alpha = test->fp64 ? (const void *)&alpha : (const void *)&alpha32;
    const double guard = 32117.5;
    const double output_guard = -24971.25;
    void *offsets = calloc(N + 1, offset_width);
    void *indices = calloc(MAX_NNZ, index_width);
    void *values_host = calloc(MAX_NNZ, width);
    void *updated_host = calloc(MAX_NNZ, width);
    void *x_host = calloc(N, width);
    void *y_host = calloc(N + 2, width);
    double values_reference[MAX_NNZ], x_reference[N], expected[N];
    int row_of_position[MAX_NNZ], columns[MAX_NNZ];
    CHECK(offsets && indices && values_host && updated_host && x_host && y_host);

    int nnz = 0;
    for (int row = 0; row < N; ++row) {
        write_index(offsets, row, test->wide_offsets, nnz + test->base);
        const int first_column = test->lower ? 0 : row;
        const int last_column = test->lower ? row + 1 : N;
        for (int column = first_column; column < last_column; ++column) {
            columns[nnz] = column;
            row_of_position[nnz] = row;
            write_index(indices, nnz, test->wide_indices, column + test->base);
            values_reference[nnz] = matrix_value(row, column, test->fp64, false);
            write_scalar(values_host, nnz, test->fp64, values_reference[nnz]);
            const double updated = matrix_value(row, column, test->fp64, true);
            write_scalar(updated_host, nnz, test->fp64, updated);
            ++nnz;
        }
    }
    CHECK(nnz == MAX_NNZ);
    write_index(offsets, N, test->wide_offsets, nnz + test->base);
    for (int i = 0; i < N; ++i) {
        x_reference[i] = ((i * 11) % 17 - 8) / 9.0;
        write_scalar(x_host, i, test->fp64, x_reference[i]);
    }
    write_scalar(y_host, 0, test->fp64, guard);
    write_scalar(y_host, N + 1, test->fp64, guard);
    for (int i = 0; i < N; ++i)
        write_scalar(y_host, i + 1, test->fp64, output_guard);

    void *device_offsets = upload(offsets, (N + 1) * offset_width);
    void *device_indices = upload(indices, nnz * index_width);
    void *device_values = upload(values_host, nnz * width);
    void *device_updated = upload(updated_host, nnz * width);
    void *device_x = upload(x_host, N * width);
    void *device_y = upload(y_host, (N + 2) * width);
    void *device_alpha = NULL;
    if (test->device_alpha)
        device_alpha = upload(host_alpha, width);

    cusparseSpMatDescr_t matrix;
    SPARSE(cusparseCreateCsr(&matrix, N, N, nnz, device_offsets, device_indices,
        device_values, offset_type, index_type, test->base, type));
    cusparseFillMode_t fill = test->lower ? CUSPARSE_FILL_MODE_LOWER : CUSPARSE_FILL_MODE_UPPER;
    cusparseDiagType_t diagonal = test->unit_diagonal ? CUSPARSE_DIAG_TYPE_UNIT
                                                       : CUSPARSE_DIAG_TYPE_NON_UNIT;
    SPARSE(cusparseSpMatSetAttribute(matrix, CUSPARSE_SPMAT_FILL_MODE,
                                     &fill, sizeof(fill)));
    SPARSE(cusparseSpMatSetAttribute(matrix, CUSPARSE_SPMAT_DIAG_TYPE,
                                     &diagonal, sizeof(diagonal)));
    cusparseFillMode_t recorded_fill = CUSPARSE_FILL_MODE_UPPER;
    cusparseDiagType_t recorded_diagonal = CUSPARSE_DIAG_TYPE_UNIT;
    SPARSE(cusparseSpMatGetAttribute(matrix, CUSPARSE_SPMAT_FILL_MODE,
                                     &recorded_fill, sizeof(recorded_fill)));
    SPARSE(cusparseSpMatGetAttribute(matrix, CUSPARSE_SPMAT_DIAG_TYPE,
                                     &recorded_diagonal, sizeof(recorded_diagonal)));
    CHECK(recorded_fill == fill && recorded_diagonal == diagonal);
    CHECK(cusparseSpMatSetAttribute(matrix, CUSPARSE_SPMAT_FILL_MODE,
        &fill, sizeof(fill) - 1) == CUSPARSE_STATUS_INVALID_VALUE);

    cusparseConstDnVecDescr_t x;
    cusparseDnVecDescr_t y;
    SPARSE(cusparseCreateConstDnVec(&x, N, device_x, type));
    SPARSE(cusparseCreateDnVec(&y, N, (char *)device_y + width, type));
    SPARSE(cusparseSetPointerMode(handle, test->device_alpha
        ? CUSPARSE_POINTER_MODE_DEVICE : CUSPARSE_POINTER_MODE_HOST));

    const void *alpha_pointer = test->device_alpha ? device_alpha : host_alpha;
    cusparseSpSVDescr_t descriptor;
    SPARSE(cusparseSpSV_createDescr(&descriptor));
    size_t bytes = SIZE_MAX;
    SPARSE(cusparseSpSV_bufferSize(handle,
        test->transpose ? CUSPARSE_OPERATION_TRANSPOSE : CUSPARSE_OPERATION_NON_TRANSPOSE,
        alpha_pointer, matrix, x, y, type, CUSPARSE_SPSV_ALG_DEFAULT, descriptor, &bytes));
    CHECK(bytes == 0);
    CHECK(cusparseSpSV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        alpha_pointer, matrix, x, y, type, (cusparseSpSVAlg_t)99, descriptor,
        &bytes) == CUSPARSE_STATUS_NOT_SUPPORTED);
    CHECK(cusparseSpSV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        (const void *)(uintptr_t)1, matrix, x, y, type, CUSPARSE_SPSV_ALG_DEFAULT,
        descriptor, &bytes) == CUSPARSE_STATUS_INVALID_VALUE);
    CHECK(cusparseSpSV_solve(handle,
        test->transpose ? CUSPARSE_OPERATION_TRANSPOSE : CUSPARSE_OPERATION_NON_TRANSPOSE,
        alpha_pointer, matrix, x, y, type, CUSPARSE_SPSV_ALG_DEFAULT,
        descriptor) == CUSPARSE_STATUS_INVALID_VALUE);
    SPARSE(cusparseSpSV_analysis(handle,
        test->transpose ? CUSPARSE_OPERATION_TRANSPOSE : CUSPARSE_OPERATION_NON_TRANSPOSE,
        alpha_pointer, matrix, x, y, type, CUSPARSE_SPSV_ALG_DEFAULT,
        descriptor, (void *)(uintptr_t)1));

    const double *reference_values = values_reference;
    if (test->update_values) {
        CHECK(cusparseSpSV_updateMatrix(handle, descriptor, device_updated,
            CUSPARSE_SPSV_UPDATE_DIAGONAL) == CUSPARSE_STATUS_NOT_SUPPORTED);
        SPARSE(cusparseSpSV_updateMatrix(handle, descriptor, device_updated,
                                         CUSPARSE_SPSV_UPDATE_GENERAL));
        for (int position = 0; position < nnz; ++position)
            values_reference[position] = matrix_value(row_of_position[position],
                                                       columns[position], test->fp64, true);
        reference_values = values_reference;
    }

    expected_solution(test, reference_values, row_of_position, columns,
                      x_reference, alpha, expected);
    SPARSE(cusparseSpSV_solve(handle,
        test->transpose ? CUSPARSE_OPERATION_TRANSPOSE : CUSPARSE_OPERATION_NON_TRANSPOSE,
        alpha_pointer, matrix, x, y, type, CUSPARSE_SPSV_ALG_DEFAULT, descriptor));
    void *actual = calloc(N + 2, width);
    CHECK(actual != NULL);
    CUDA(cudaMemcpy(actual, device_y, (N + 2) * width, cudaMemcpyDeviceToHost));
    CHECK(read_scalar(actual, 0, test->fp64) == guard);
    CHECK(read_scalar(actual, N + 1, test->fp64) == guard);
    double max_error = 0;
    for (int i = 0; i < N; ++i) {
        const double got = read_scalar(actual, i + 1, test->fp64);
        const double error = fabs(got - expected[i]);
        const double tolerance = (test->fp64 ? 2e-12 : 4e-6) * fmax(1.0, fabs(expected[i]));
        if (!(error <= tolerance)) {
            fprintf(stderr, "%s row %d got %.17g expected %.17g\n",
                    test->label, i, got, expected[i]);
            exit(EXIT_FAILURE);
        }
        max_error = fmax(max_error, error);
    }
    printf("PASS cuSPARSE SpSV %s, n=%d nnz=%d max_abs_error=%.9g\n",
           test->label, N, nnz, max_error);

    SPARSE(cusparseSpSV_destroyDescr(descriptor));
    SPARSE(cusparseDestroyDnVec(y));
    SPARSE(cusparseDestroyDnVec(x));
    SPARSE(cusparseDestroySpMat(matrix));
    free(actual);
    CUDA(cudaFree(device_alpha));
    CUDA(cudaFree(device_y));
    CUDA(cudaFree(device_x));
    CUDA(cudaFree(device_updated));
    CUDA(cudaFree(device_values));
    CUDA(cudaFree(device_indices));
    CUDA(cudaFree(device_offsets));
    free(y_host);
    free(x_host);
    free(updated_host);
    free(values_host);
    free(indices);
    free(offsets);
}

int main(void)
{
    cusparseHandle_t handle;
    SPARSE(cusparseCreate(&handle));
    const Case cases[] = {
        {"lower f32 host alpha", true, false, false, false, false, false, false, 0, false},
        {"upper f32 transpose unit diagonal", false, true, false, true, true,
            true, false, 1, false},
        {"lower f64 device alpha wide indices", true, false, true, false, true,
            false, true, 0, true},
        {"upper f64 transpose unit diagonal", false, true, true, true, false,
            true, true, 1, false}
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
        run_case(handle, &cases[i]);
    SPARSE(cusparseSetPointerMode(handle, CUSPARSE_POINTER_MODE_HOST));
    SPARSE(cusparseDestroy(handle));
    return EXIT_SUCCESS;
}
