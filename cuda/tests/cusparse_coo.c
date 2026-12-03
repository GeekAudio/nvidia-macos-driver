#include "cusparse_test_util.h"

enum { Rows = 5, Columns = 4, Nonzeros = 8, DenseColumns = 3 };

static const int coordinate_rows[Nonzeros] = {3, 0, 2, 0, 4, 2, 0, 3};
static const int coordinate_columns[Nonzeros] = {1, 2, 3, 2, 0, 3, 1, 1};
static const double coordinate_values[Nonzeros] = {1.25, -2, 0.5, 0.75, -1.5, 2.25, 1, -0.25};

static void *device_indices(const int *source, size_t count, bool wide, int base)
{
    const size_t width = wide ? sizeof(int64_t) : sizeof(int32_t);
    void *host = calloc(count, width);
    CHECK(host != NULL || count == 0);
    for (size_t i = 0; i < count; ++i)
        write_index(host, (int)i, wide, source[i] + base);
    void *device = count ? upload(host, count * width) : NULL;
    free(host);
    return device;
}

static void *device_values(const double *source, size_t count, bool fp64)
{
    const size_t width = fp64 ? sizeof(double) : sizeof(float);
    void *host = calloc(count, width);
    CHECK(host != NULL || count == 0);
    for (size_t i = 0; i < count; ++i)
        write_scalar(host, (int)i, fp64, source[i]);
    void *device = count ? upload(host, count * width) : NULL;
    free(host);
    return device;
}

static void test_spmv(int base, bool wide, bool transpose, bool fp64,
                      bool device_scalars, bool empty)
{
    const int x_size = transpose ? Rows : Columns;
    const int y_size = transpose ? Columns : Rows;
    const size_t width = fp64 ? sizeof(double) : sizeof(float);
    const size_t nnz = empty ? 0 : Nonzeros;
    const cudaDataType type = fp64 ? CUDA_R_64F : CUDA_R_32F;
    const cusparseIndexType_t index_type = wide ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I;
    const double alpha = -0.625, beta = 0.375, guard = -9117.5;
    void *row_device = device_indices(coordinate_rows, nnz, wide, base);
    void *column_device = device_indices(coordinate_columns, nnz, wide, base);
    void *value_device = device_values(coordinate_values, nnz, fp64);
    void *x_host = calloc((size_t)x_size, width);
    void *y_host = calloc((size_t)y_size + 2, width);
    double expected[Rows > Columns ? Rows : Columns] = {0};
    CHECK(x_host && y_host);
    for (int i = 0; i < x_size; ++i)
        write_scalar(x_host, i, fp64, (i * 5 - 7) / 9.0);
    write_scalar(y_host, 0, fp64, guard);
    write_scalar(y_host, y_size + 1, fp64, guard);
    for (int i = 0; i < y_size; ++i) {
        const double prior = (i - 2) / 5.0;
        write_scalar(y_host, i + 1, fp64, prior);
        expected[i] = beta * prior;
    }
    for (size_t i = 0; i < nnz; ++i) {
        const int out = transpose ? coordinate_columns[i] : coordinate_rows[i];
        const int in = transpose ? coordinate_rows[i] : coordinate_columns[i];
        expected[out] += alpha * coordinate_values[i] * read_scalar(x_host, in, fp64);
    }

    void *x_device = upload(x_host, (size_t)x_size * width);
    void *y_all = upload(y_host, ((size_t)y_size + 2) * width);
    void *y_device = (char *)y_all + width;
    cusparseSpMatDescr_t matrix = NULL;
    cusparseConstSpMatDescr_t const_matrix = NULL;
    if (device_scalars && !empty) {
        SPARSE(cusparseCreateConstCoo(&const_matrix, Rows, Columns, (int64_t)nnz,
            row_device, column_device, value_device, index_type,
            (cusparseIndexBase_t)base, type));
    } else {
        SPARSE(cusparseCreateCoo(&matrix, Rows, Columns, (int64_t)nnz,
            NULL, NULL, NULL, index_type, (cusparseIndexBase_t)base, type));
        SPARSE(cusparseCooSetPointers(matrix, row_device, column_device, value_device));
        const_matrix = matrix;
    }
    cusparseConstDnVecDescr_t x;
    cusparseDnVecDescr_t y;
    SPARSE(cusparseCreateConstDnVec(&x, x_size, x_device, type));
    SPARSE(cusparseCreateDnVec(&y, y_size, y_device, type));

    if (!empty) {
        int64_t rows = 0, columns = 0, nonzeros = 0;
        const void *reported_rows = NULL, *reported_columns = NULL, *reported_values = NULL;
        cusparseIndexType_t reported_index_type = CUSPARSE_INDEX_16U;
        cusparseIndexBase_t reported_base = CUSPARSE_INDEX_BASE_ZERO;
        cudaDataType reported_type = CUDA_R_32F;
        if (matrix) {
            void *mutable_rows = NULL, *mutable_columns = NULL, *mutable_values = NULL;
            SPARSE(cusparseCooGet(matrix, &rows, &columns, &nonzeros, &mutable_rows,
                &mutable_columns, &mutable_values, &reported_index_type, &reported_base,
                &reported_type));
            reported_rows = mutable_rows;
            reported_columns = mutable_columns;
            reported_values = mutable_values;
        } else {
            SPARSE(cusparseConstCooGet(const_matrix, &rows, &columns, &nonzeros,
                &reported_rows, &reported_columns, &reported_values, &reported_index_type,
                &reported_base, &reported_type));
        }
        CHECK(rows == Rows && columns == Columns && nonzeros == (int64_t)nnz);
        CHECK(reported_rows == row_device && reported_columns == column_device &&
              reported_values == value_device && reported_index_type == index_type &&
              reported_base == (cusparseIndexBase_t)base && reported_type == type);
    }

    void *pinned = NULL, *scalar_device = NULL;
    CUDA(cudaMallocHost(&pinned, 2 * width));
    write_scalar(pinned, 0, fp64, alpha);
    write_scalar(pinned, 1, fp64, beta);
    const void *alpha_pointer = pinned;
    const void *beta_pointer = (char *)pinned + width;
    if (device_scalars) {
        CUDA(cudaMalloc(&scalar_device, 2 * width));
        CUDA(cudaMemcpy(scalar_device, pinned, 2 * width, cudaMemcpyHostToDevice));
        alpha_pointer = scalar_device;
        beta_pointer = (char *)scalar_device + width;
    }
    cusparseHandle_t handle;
    SPARSE(cusparseCreate(&handle));
    SPARSE(cusparseSetPointerMode(handle, device_scalars ? CUSPARSE_POINTER_MODE_DEVICE
                                                        : CUSPARSE_POINTER_MODE_HOST));
    size_t bytes = SIZE_MAX;
    const cusparseOperation_t operation = transpose ? CUSPARSE_OPERATION_TRANSPOSE
                                                     : CUSPARSE_OPERATION_NON_TRANSPOSE;
    const cusparseSpMVAlg_t algorithm = wide ? CUSPARSE_SPMV_COO_ALG2 : CUSPARSE_SPMV_COO_ALG1;
    SPARSE(cusparseSpMV_bufferSize(handle, operation, alpha_pointer, const_matrix, x,
                                   beta_pointer, y, type, algorithm, &bytes));
    CHECK(bytes == 0);
    SPARSE(cusparseSpMV_preprocess(handle, operation, alpha_pointer, const_matrix, x,
                                   beta_pointer, y, type, algorithm, NULL));
    SPARSE(cusparseSpMV(handle, operation, alpha_pointer, const_matrix, x,
                        beta_pointer, y, type, algorithm, NULL));
    CUDA(cudaDeviceSynchronize());
    void *actual = NULL;
    CUDA(cudaMallocHost(&actual, ((size_t)y_size + 2) * width));
    CUDA(cudaMemcpy(actual, y_all, ((size_t)y_size + 2) * width, cudaMemcpyDeviceToHost));
    CHECK(read_scalar(actual, 0, fp64) == guard);
    CHECK(read_scalar(actual, y_size + 1, fp64) == guard);
    for (int i = 0; i < y_size; ++i) {
        const double got = read_scalar(actual, i + 1, fp64);
        CHECK(fabs(got - expected[i]) <= (fp64 ? 1e-12 : 2e-6));
    }
    printf("PASS cuSPARSE COO SpMV %s base=%d %s%s\n",
           transpose ? "transpose" : "non-transpose", base,
           fp64 ? "f64" : "f32", empty ? " empty" : "");

    SPARSE(cusparseDestroy(handle));
    SPARSE(cusparseDestroyDnVec(y));
    SPARSE(cusparseDestroyDnVec(x));
    SPARSE(cusparseDestroySpMat(const_matrix));
    CUDA(cudaFreeHost(actual));
    CUDA(cudaFreeHost(pinned));
    if (scalar_device) CUDA(cudaFree(scalar_device));
    CUDA(cudaFree(y_all));
    CUDA(cudaFree(x_device));
    if (row_device) CUDA(cudaFree(row_device));
    if (column_device) CUDA(cudaFree(column_device));
    if (value_device) CUDA(cudaFree(value_device));
    free(x_host);
    free(y_host);
}

static size_t dense_location(cusparseOrder_t order, size_t ld, size_t row, size_t column)
{
    return order == CUSPARSE_ORDER_ROW ? row * ld + column : column * ld + row;
}

static void test_spmm(int base, bool transpose_a, bool transpose_b, bool fp64,
                      cusparseOrder_t b_order, cusparseOrder_t c_order)
{
    const int out_rows = transpose_a ? Columns : Rows;
    const int inner = transpose_a ? Rows : Columns;
    const int b_rows = transpose_b ? DenseColumns : inner;
    const int b_columns = transpose_b ? inner : DenseColumns;
    const size_t b_ld = (size_t)(b_order == CUSPARSE_ORDER_ROW ? b_columns : b_rows) + 2;
    const size_t c_ld = (size_t)(c_order == CUSPARSE_ORDER_ROW ? DenseColumns : out_rows) + 3;
    const size_t b_storage = b_ld * (size_t)(b_order == CUSPARSE_ORDER_ROW ? b_rows : b_columns);
    const size_t c_storage = c_ld * (size_t)(c_order == CUSPARSE_ORDER_ROW ? out_rows : DenseColumns);
    const size_t width = fp64 ? sizeof(double) : sizeof(float);
    const cudaDataType type = fp64 ? CUDA_R_64F : CUDA_R_32F;
    const cusparseIndexType_t index_type = fp64 ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I;
    const double alpha = 0.875, beta = -0.25, guard = -3891.25;
    double dense_a[Rows][Columns] = {{0}};
    for (int i = 0; i < Nonzeros; ++i)
        dense_a[coordinate_rows[i]][coordinate_columns[i]] += coordinate_values[i];

    void *b_host = calloc(b_storage, width);
    void *c_host = calloc(c_storage, width);
    double expected[Rows > Columns ? Rows : Columns][DenseColumns] = {{0}};
    CHECK(b_host && c_host);
    for (int row = 0; row < b_rows; ++row)
        for (int column = 0; column < b_columns; ++column)
            write_scalar(b_host, (int)dense_location(b_order, b_ld, row, column), fp64,
                         (row * 7 - column * 3 + 2) / 11.0);
    for (size_t i = 0; i < c_storage; ++i)
        write_scalar(c_host, i, fp64, guard);
    for (int row = 0; row < out_rows; ++row)
        for (int column = 0; column < DenseColumns; ++column) {
            const double prior = (row - column + 1) / 7.0;
            write_scalar(c_host, (int)dense_location(c_order, c_ld, row, column), fp64, prior);
            double product = 0;
            for (int k = 0; k < inner; ++k) {
                const int a_row = transpose_a ? k : row;
                const int a_column = transpose_a ? row : k;
                const int b_row = transpose_b ? column : k;
                const int b_column = transpose_b ? k : column;
                product += dense_a[a_row][a_column] *
                           read_scalar(b_host, (int)dense_location(b_order, b_ld, b_row, b_column), fp64);
            }
            expected[row][column] = alpha * product + beta * prior;
        }

    void *row_device = device_indices(coordinate_rows, Nonzeros, fp64, base);
    void *column_device = device_indices(coordinate_columns, Nonzeros, fp64, base);
    void *value_device = device_values(coordinate_values, Nonzeros, fp64);
    void *b_device = upload(b_host, b_storage * width);
    void *c_device = upload(c_host, c_storage * width);
    cusparseSpMatDescr_t matrix;
    cusparseConstDnMatDescr_t b;
    cusparseDnMatDescr_t c;
    SPARSE(cusparseCreateCoo(&matrix, Rows, Columns, Nonzeros, row_device, column_device,
                            value_device, index_type, (cusparseIndexBase_t)base, type));
    SPARSE(cusparseCreateConstDnMat(&b, b_rows, b_columns, (int64_t)b_ld, b_device,
                                    type, b_order));
    SPARSE(cusparseCreateDnMat(&c, out_rows, DenseColumns, (int64_t)c_ld, c_device,
                               type, c_order));
    cusparseHandle_t handle;
    SPARSE(cusparseCreate(&handle));
    void *pinned = NULL;
    CUDA(cudaMallocHost(&pinned, 2 * width));
    write_scalar(pinned, 0, fp64, alpha);
    write_scalar(pinned, 1, fp64, beta);
    size_t bytes = SIZE_MAX;
    const cusparseOperation_t op_a = transpose_a ? CUSPARSE_OPERATION_TRANSPOSE
                                                 : CUSPARSE_OPERATION_NON_TRANSPOSE;
    const cusparseOperation_t op_b = transpose_b ? CUSPARSE_OPERATION_TRANSPOSE
                                                 : CUSPARSE_OPERATION_NON_TRANSPOSE;
    SPARSE(cusparseSpMM_bufferSize(handle, op_a, op_b, pinned, matrix, b,
                                   (char *)pinned + width, c, type,
                                   CUSPARSE_SPMM_COO_ALG1, &bytes));
    CHECK(bytes == 0);
    SPARSE(cusparseSpMM_preprocess(handle, op_a, op_b, pinned, matrix, b,
                                   (char *)pinned + width, c, type,
                                   CUSPARSE_SPMM_COO_ALG1, NULL));
    SPARSE(cusparseSpMM(handle, op_a, op_b, pinned, matrix, b, (char *)pinned + width,
                        c, type, CUSPARSE_SPMM_COO_ALG1, NULL));
    CUDA(cudaDeviceSynchronize());
    void *actual = NULL;
    CUDA(cudaMallocHost(&actual, c_storage * width));
    CUDA(cudaMemcpy(actual, c_device, c_storage * width, cudaMemcpyDeviceToHost));
    for (int row = 0; row < out_rows; ++row)
        for (int column = 0; column < DenseColumns; ++column) {
            const size_t position = dense_location(c_order, c_ld, row, column);
            const double got = read_scalar(actual, (int)position, fp64);
            CHECK(fabs(got - expected[row][column]) <= (fp64 ? 1e-12 : 3e-6));
        }
    if (c_order == CUSPARSE_ORDER_ROW) {
        for (int row = 0; row < out_rows; ++row)
            for (size_t column = DenseColumns; column < c_ld; ++column)
                CHECK(read_scalar(actual, (int)dense_location(c_order, c_ld, row, column), fp64) == guard);
    } else {
        for (int column = 0; column < DenseColumns; ++column)
            for (size_t row = out_rows; row < c_ld; ++row)
                CHECK(read_scalar(actual, (int)dense_location(c_order, c_ld, row, column), fp64) == guard);
    }
    printf("PASS cuSPARSE COO SpMM %s%s base=%d %s\n",
           transpose_a ? "transpose-A" : "non-transpose-A",
           transpose_b ? " transpose-B" : "", base, fp64 ? "f64" : "f32");

    SPARSE(cusparseDestroy(handle));
    SPARSE(cusparseDestroyDnMat(c));
    SPARSE(cusparseDestroyDnMat(b));
    SPARSE(cusparseDestroySpMat(matrix));
    CUDA(cudaFreeHost(actual));
    CUDA(cudaFreeHost(pinned));
    CUDA(cudaFree(c_device));
    CUDA(cudaFree(b_device));
    CUDA(cudaFree(value_device));
    CUDA(cudaFree(column_device));
    CUDA(cudaFree(row_device));
    free(c_host);
    free(b_host);
}

int main(void)
{
    test_spmv(0, false, false, false, false, false);
    test_spmv(1, true, true, true, true, false);
    test_spmv(0, false, false, false, false, true);
    test_spmm(0, false, false, false, CUSPARSE_ORDER_ROW, CUSPARSE_ORDER_ROW);
    test_spmm(1, true, true, true, CUSPARSE_ORDER_COL, CUSPARSE_ORDER_COL);
    test_spmm(0, true, false, false, CUSPARSE_ORDER_ROW, CUSPARSE_ORDER_COL);
    return EXIT_SUCCESS;
}
