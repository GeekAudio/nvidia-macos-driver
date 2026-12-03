#include "cusparse_test_util.h"

enum { M = 23, K = 19, N = 17, Batch = 3, MaxMinor = M, GuardElements = 4 };

typedef struct {
    const char *name;
    cusparseFormat_t format;
    cusparseOperation_t op_a, op_b;
    cusparseOrder_t b_order, c_order;
    cusparseSpMMAlg_t algorithm;
    int a_batches, b_batches, c_batches, base;
    bool wide_offsets, wide_indices, fp64, device_scalars, empty;
} Case;

static size_t location(cusparseOrder_t order, size_t ld, size_t row, size_t col)
{
    return order == CUSPARSE_ORDER_ROW ? row * ld + col : col * ld + row;
}

static void *allocate_host(size_t count, size_t width)
{
    void *pointer = calloc(count, width);
    CHECK(pointer != NULL);
    return pointer;
}

static void run_case(cusparseHandle_t handle, cudaStream_t transfer, cudaStream_t stream,
                     const Case *test)
{
    const bool transpose_a = test->op_a != CUSPARSE_OPERATION_NON_TRANSPOSE;
    const bool transpose_b = test->op_b != CUSPARSE_OPERATION_NON_TRANSPOSE;
    const bool csr = test->format == CUSPARSE_FORMAT_CSR;
    const int m = transpose_a ? K : M, k = transpose_a ? M : K;
    const int a_lines = csr ? M : K, a_minor = csr ? K : M;
    const int br = transpose_b ? N : k, bc = transpose_b ? k : N;
    const size_t b_ld = (test->b_order == CUSPARSE_ORDER_COL ? br : bc) + 3;
    const size_t c_ld = (test->c_order == CUSPARSE_ORDER_COL ? m : N) + 5;
    const size_t b_stride = b_ld * (test->b_order == CUSPARSE_ORDER_COL ? bc : br) + 7;
    const size_t c_stride = c_ld * (test->c_order == CUSPARSE_ORDER_COL ? N : m) + 11;
    const size_t offset_stride = a_lines + 3;
    const size_t nz_stride = 5 * a_lines + 13;
    const size_t c_storage_count = GuardElements * 2 + c_stride * test->c_batches;
    const size_t width = test->fp64 ? sizeof(double) : sizeof(float);
    const size_t offset_width = test->wide_offsets ? sizeof(int64_t) : sizeof(int32_t);
    const size_t index_width = test->wide_indices ? sizeof(int64_t) : sizeof(int32_t);
    const cudaDataType type = test->fp64 ? CUDA_R_64F : CUDA_R_32F;
    const cusparseIndexType_t offset_type = test->wide_offsets ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I;
    const cusparseIndexType_t index_type = test->wide_indices ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I;
    const double alpha = -0.75, beta = test->device_scalars ? 0.375 : 0.0;
    const double guard = -94731.5;
    void *offsets = allocate_host(offset_stride * test->a_batches, offset_width);
    void *indices = allocate_host(nz_stride * test->a_batches, index_width);
    void *values = allocate_host(nz_stride * test->a_batches, width);
    void *b_host = allocate_host(b_stride * test->b_batches, width);
    void *c_host = allocate_host(c_storage_count, width);
    double *expected = allocate_host(c_storage_count, sizeof(double));
    double dense[Batch][M][K] = {{{0}}};
    int nnz = 0;

    for (int batch = 0; batch < test->a_batches; ++batch) {
        nnz = 0;
        for (int line = 0; line < a_lines; ++line) {
            write_index(offsets, batch * offset_stride + line, test->wide_offsets, nnz + test->base);
            int length = test->empty ? 0 : line % 5;
            for (int i = 0; i < length; ++i) {
                const int minor = (5 * line + 3 * (length - i) + batch) % a_minor;
                const size_t index = batch * nz_stride + nnz++;
                write_index(indices, index, test->wide_indices, minor + test->base);
                write_scalar(values, index, test->fp64, ((line * 7 + i * 3 + batch * 5) % 23 - 11) / 13.0);
                dense[batch][csr ? line : minor][csr ? minor : line] += read_scalar(values, index, test->fp64);
            }
        }
        write_index(offsets, batch * offset_stride + a_lines, test->wide_offsets, nnz + test->base);
    }
    for (int batch = 0; batch < test->b_batches; ++batch) {
        for (size_t i = 0; i < b_stride; ++i)
            write_scalar(b_host, batch * b_stride + i, test->fp64, NAN);
        for (int row = 0; row < br; ++row)
            for (int col = 0; col < bc; ++col)
                write_scalar(b_host, batch * b_stride + location(test->b_order, b_ld, row, col),
                    test->fp64, ((row * 3 + col * 5 + batch * 11) % 29 - 14) / 17.0);
    }
    for (size_t i = 0; i < c_storage_count; ++i) {
        write_scalar(c_host, i, test->fp64, guard);
        expected[i] = guard;
    }
    for (int batch = 0; batch < test->c_batches; ++batch)
        for (int row = 0; row < m; ++row)
            for (int col = 0; col < N; ++col) {
                const size_t target = GuardElements + batch * c_stride +
                                      location(test->c_order, c_ld, row, col);
                write_scalar(c_host, target, test->fp64, beta == 0 ? NAN : (row + 2 * col - batch) / 19.0);
                double product = 0;
                for (int i = 0; i < k; ++i) {
                    const double a = dense[batch % test->a_batches][transpose_a ? i : row][transpose_a ? row : i];
                    const size_t b = (batch % test->b_batches) * b_stride +
                        location(test->b_order, b_ld, transpose_b ? col : i, transpose_b ? i : col);
                    product += a * read_scalar(b_host, b, test->fp64);
                }
                const double prior = beta == 0 ? 0 : beta * read_scalar(c_host, target, test->fp64);
                expected[target] = alpha * product + prior;
            }

    void *d_offsets = nnz ? upload(offsets, offset_stride * test->a_batches * offset_width) : NULL;
    void *d_indices = nnz ? upload(indices, nz_stride * test->a_batches * index_width) : NULL;
    void *d_values = nnz ? upload(values, nz_stride * test->a_batches * width) : NULL;
    void *d_b = upload(b_host, b_stride * test->b_batches * width);
    void *d_c = upload(c_host, c_storage_count * width);
    void *c_start = (char *)d_c + GuardElements * width;

    cusparseSpMatDescr_t a_mutable = NULL;
    cusparseConstSpMatDescr_t a;
    if (csr) {
        SPARSE(cusparseCreateCsr(&a_mutable, M, K, nnz, d_offsets, d_indices, d_values,
                                offset_type, index_type, test->base, type));
        SPARSE(cusparseCsrSetStridedBatch(a_mutable, test->a_batches, offset_stride, nz_stride));
        a = a_mutable;
    } else {
        SPARSE(cusparseCreateConstCsc(&a, M, K, nnz, d_offsets, d_indices, d_values,
                                     offset_type, index_type, test->base, type));
    }
    int batches = 0;
    SPARSE(cusparseSpMatGetStridedBatch(a, &batches));
    CHECK(batches == test->a_batches);

    cusparseDnMatDescr_t b_mutable = NULL, c;
    cusparseConstDnMatDescr_t b;
    if (test->b_batches > 1) {
        SPARSE(cusparseCreateDnMat(&b_mutable, br, bc, b_ld, d_b, type, test->b_order));
        SPARSE(cusparseDnMatSetStridedBatch(b_mutable, test->b_batches, b_stride));
        b = b_mutable;
    } else {
        SPARSE(cusparseCreateConstDnMat(&b, br, bc, b_ld, d_b, type, test->b_order));
    }
    SPARSE(cusparseCreateDnMat(&c, m, N, c_ld, NULL, type, test->c_order));
    SPARSE(cusparseDnMatSetValues(c, c_start));
    SPARSE(cusparseDnMatSetStridedBatch(c, test->c_batches, c_stride));
    int64_t rows, cols, ld, stride;
    const void *recorded_values;
    cudaDataType recorded_type;
    cusparseOrder_t order;
    SPARSE(cusparseConstDnMatGet(b, &rows, &cols, &ld, &recorded_values, &recorded_type, &order));
    CHECK(rows == br && cols == bc && ld == (int64_t)b_ld && recorded_values == d_b &&
          recorded_type == type && order == test->b_order);
    SPARSE(cusparseDnMatGetStridedBatch(c, &batches, &stride));
    CHECK(batches == test->c_batches && stride == (int64_t)c_stride);

    void *upload_scalars = NULL, *device_scalars = NULL, *actual = NULL;
    CUDA(cudaMallocHost(&upload_scalars, 2 * width));
    CUDA(cudaMallocHost(&actual, c_storage_count * width));
    write_scalar(upload_scalars, 0, test->fp64, alpha);
    write_scalar(upload_scalars, 1, test->fp64, beta);
    const void *alpha_arg = upload_scalars, *beta_arg = (char *)upload_scalars + width;
    cudaEvent_t ready, finished;
    CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    CUDA(cudaEventCreateWithFlags(&finished, cudaEventDisableTiming));
    if (test->device_scalars) {
        CUDA(cudaMalloc(&device_scalars, 2 * width));
        CUDA(cudaMemcpyAsync(device_scalars, upload_scalars, 2 * width, cudaMemcpyHostToDevice, transfer));
        CUDA(cudaEventRecord(ready, transfer));
        CUDA(cudaStreamWaitEvent(stream, ready, 0));
        alpha_arg = device_scalars;
        beta_arg = (char *)device_scalars + width;
    }
    SPARSE(cusparseSetPointerMode(handle, test->device_scalars ? CUSPARSE_POINTER_MODE_DEVICE
                                                               : CUSPARSE_POINTER_MODE_HOST));
    size_t bytes = SIZE_MAX;
    SPARSE(cusparseSpMM_bufferSize(handle, test->op_a, test->op_b, alpha_arg, a, b,
                                  beta_arg, c, type, test->algorithm, &bytes));
    CHECK(bytes == 0);
    void *workspace;
    CUDA(cudaMalloc(&workspace, bytes));
    CHECK(workspace == NULL);
    SPARSE(cusparseSpMM_preprocess(handle, test->op_a, test->op_b, alpha_arg, a, b, beta_arg,
                                  c, type, test->algorithm, workspace));
    if (test->c_batches > 1) {
        SPARSE(cusparseDnMatSetStridedBatch(c, test->c_batches, 1));
        CHECK(cusparseSpMM(handle, test->op_a, test->op_b, alpha_arg, a, b, beta_arg,
                            c, type, test->algorithm, workspace) == CUSPARSE_STATUS_INVALID_VALUE);
        SPARSE(cusparseDnMatSetStridedBatch(c, test->c_batches, c_stride));
    }
    SPARSE(cusparseDnMatSetValues(c, (char *)d_c + (c_storage_count - 1) * width));
    CHECK(cusparseSpMM(handle, test->op_a, test->op_b, alpha_arg, a, b, beta_arg,
                        c, type, test->algorithm, workspace) == CUSPARSE_STATUS_INVALID_VALUE);
    SPARSE(cusparseDnMatSetValues(c, c_start));
    SPARSE(cusparseSpMM(handle, test->op_a, test->op_b, alpha_arg, a, b, beta_arg,
                        c, type, test->algorithm, workspace));
    CUDA(cudaEventRecord(finished, stream));
    CUDA(cudaStreamWaitEvent(transfer, finished, 0));
    CUDA(cudaMemcpyAsync(actual, d_c, c_storage_count * width, cudaMemcpyDeviceToHost, transfer));
    CUDA(cudaStreamSynchronize(transfer));
    double max_error = 0;
    for (size_t i = 0; i < c_storage_count; ++i) {
        const double value = read_scalar(actual, i, test->fp64);
        if (expected[i] == guard) {
            CHECK(value == guard);
            continue;
        }
        const double error = fabs(value - expected[i]);
        if (!(error <= (test->fp64 ? 1e-12 : 3e-6))) {
            fprintf(stderr, "%s index %zu got %.17g expected %.17g\n", test->name, i, value, expected[i]);
            exit(EXIT_FAILURE);
        }
        max_error = fmax(max_error, error);
    }
    if (test->algorithm == CUSPARSE_SPMM_CSR_ALG3) {
        void *repeat = allocate_host(c_storage_count, width);
        CUDA(cudaMemcpy(d_c, c_host, c_storage_count * width, cudaMemcpyHostToDevice));
        SPARSE(cusparseSpMM(handle, test->op_a, test->op_b, alpha_arg, a, b, beta_arg,
                            c, type, test->algorithm, workspace));
        CUDA(cudaStreamSynchronize(stream));
        CUDA(cudaMemcpy(repeat, d_c, c_storage_count * width, cudaMemcpyDeviceToHost));
        CHECK(memcmp(actual, repeat, c_storage_count * width) == 0);
        free(repeat);
    }
    printf("PASS cuSPARSE SpMM %s, %d batches, %d results, max_abs_error=%.9g\n",
           test->name, test->c_batches, m * N * test->c_batches, max_error);

    SPARSE(cusparseDestroyDnMat(c));
    SPARSE(cusparseDestroyDnMat(b));
    SPARSE(cusparseDestroySpMat(a));
    CUDA(cudaEventDestroy(ready));
    CUDA(cudaEventDestroy(finished));
    CUDA(cudaFreeHost(actual));
    CUDA(cudaFreeHost(upload_scalars));
    if (device_scalars) CUDA(cudaFree(device_scalars));
    if (d_values) CUDA(cudaFree(d_values));
    if (d_indices) CUDA(cudaFree(d_indices));
    if (d_offsets) CUDA(cudaFree(d_offsets));
    CUDA(cudaFree(d_b));
    CUDA(cudaFree(d_c));
    free(offsets);
    free(indices);
    free(values);
    free(b_host);
    free(c_host);
    free(expected);
}

int main(void)
{
    const cusparseOperation_t nt = CUSPARSE_OPERATION_NON_TRANSPOSE;
    const cusparseOperation_t tr = CUSPARSE_OPERATION_TRANSPOSE;
    const cusparseOperation_t ct = CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE;
    const cusparseOrder_t row = CUSPARSE_ORDER_ROW, col = CUSPARSE_ORDER_COL;
    const cusparseFormat_t csr = CUSPARSE_FORMAT_CSR, csc = CUSPARSE_FORMAT_CSC;
    const cusparseSpMMAlg_t def = CUSPARSE_SPMM_ALG_DEFAULT;
    const Case tests[] = {
        {"CSR f32 deterministic", csr, nt, nt, row, col, CUSPARSE_SPMM_CSR_ALG3,
            1, 1, 1, 0, false, false, false, false, false},
        {"CSR f64 A broadcast, B transposed", csr, nt, tr, col, row, CUSPARSE_SPMM_CSR_ALG1,
            1, Batch, Batch, 1, true, false, true, true, false},
        {"CSR f32 B broadcast, A transposed", csr, tr, nt, row, col, CUSPARSE_SPMM_CSR_ALG2,
            Batch, 1, Batch, 0, false, true, false, true, false},
        {"CSR f64 paired batches, both transposed", csr, ct, tr, col, col, def,
            Batch, Batch, Batch, 1, true, true, true, true, false},
        {"CSC f32 A broadcast, B conjugate transpose", csc, nt, ct, row, row, def,
            1, Batch, Batch, 1, true, false, false, true, false},
        {"CSC f64 transposed, column-major B", csc, tr, nt, col, row, def,
            1, 1, 1, 0, false, true, true, false, false},
        {"empty CSR f32, B broadcast", csr, tr, tr, row, col, def,
            Batch, 1, Batch, 0, false, false, false, true, true}
    };
    cusparseHandle_t handle;
    cudaStream_t upload_stream, compute_stream;
    SPARSE(cusparseCreate(&handle));
    CUDA(cudaStreamCreateWithFlags(&upload_stream, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
    SPARSE(cusparseSetStream(handle, compute_stream));
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); ++i)
        run_case(handle, upload_stream, compute_stream, &tests[i]);
    SPARSE(cusparseDestroy(handle));
    CUDA(cudaStreamDestroy(compute_stream));
    CUDA(cudaStreamDestroy(upload_stream));
    return EXIT_SUCCESS;
}
