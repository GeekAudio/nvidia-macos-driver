#include <cuda_runtime_api.h>
#include <cusparse.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

#define CUDA(call) do { \
    cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        fprintf(stderr, "line %d: %s: %s\n", __LINE__, #call, cudaGetErrorString(status)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

#define SPARSE(call) do { \
    cusparseStatus_t status = (call); \
    if (status != CUSPARSE_STATUS_SUCCESS) { \
        fprintf(stderr, "line %d: %s: %s\n", __LINE__, #call, cusparseGetErrorName(status)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

typedef struct {
    const char *label;
    cusparseFormat_t format;
    cusparseOperation_t op;
    cusparseSpMVAlg_t algorithm;
    int base;
    bool wide_offsets, wide_indices, fp64, device_scalars, empty;
} Case;

static void write_scalar(void *data, int i, bool fp64, double value)
{
    if (fp64)
        ((double *)data)[i] = value;
    else
        ((float *)data)[i] = (float)value;
}

static double read_scalar(const void *data, int i, bool fp64)
{
    return fp64 ? ((const double *)data)[i] : ((const float *)data)[i];
}

static void write_index(void *data, int i, bool wide, int value)
{
    if (wide)
        ((int64_t *)data)[i] = value;
    else
        ((int32_t *)data)[i] = value;
}

static void *upload(const void *values, size_t bytes)
{
    void *device = NULL;
    CUDA(cudaMalloc(&device, bytes));
    CUDA(cudaMemcpy(device, values, bytes, cudaMemcpyHostToDevice));
    return device;
}

static void run_case(cusparseHandle_t handle, cudaStream_t upload_stream,
                     cudaStream_t compute_stream, const Case *test)
{
    enum { M = 257, N = 193, MaxNonzeros = 5 * M };
    const bool csc = test->format == CUSPARSE_FORMAT_CSC;
    const bool transposed = test->op != CUSPARSE_OPERATION_NON_TRANSPOSE;
    const int physical_rows = csc ? N : M, physical_cols = csc ? M : N;
    const int x_size = transposed ? M : N, y_size = transposed ? N : M;
    const size_t width = test->fp64 ? sizeof(double) : sizeof(float);
    const size_t offset_width = test->wide_offsets ? sizeof(int64_t) : sizeof(int32_t);
    const size_t index_width = test->wide_indices ? sizeof(int64_t) : sizeof(int32_t);
    const cudaDataType type = test->fp64 ? CUDA_R_64F : CUDA_R_32F;
    const cusparseIndexType_t offset_type = test->wide_offsets ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I;
    const cusparseIndexType_t index_type = test->wide_indices ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I;
    const double alpha = -0.75, beta = test->device_scalars ? 0.375 : 0.0;
    const double guard = -47983.25;
    void *offsets = calloc(physical_rows + 1, offset_width);
    void *indices = calloc(MaxNonzeros, index_width);
    void *values = calloc(MaxNonzeros, width);
    void *x_host = calloc(x_size, width);
    void *y_host = calloc(y_size + 2, width);
    double expected[M];
    CHECK(offsets && indices && values && x_host && y_host);

    for (int i = 0; i < x_size; ++i)
        write_scalar(x_host, i, test->fp64, ((i * 29) % 39 - 19) / 13.0);
    write_scalar(y_host, 0, test->fp64, guard);
    write_scalar(y_host, y_size + 1, test->fp64, guard);
    for (int i = 0; i < y_size; ++i) {
        write_scalar(y_host, i + 1, test->fp64, beta ? (i % 11 - 5) / 7.0 : NAN);
        expected[i] = beta ? beta * read_scalar(y_host, i + 1, test->fp64) : 0;
    }

    int nnz = 0;
    for (int row = 0; row < physical_rows; ++row) {
        write_index(offsets, row, test->wide_offsets, nnz + test->base);
        int row_length = test->empty ? 0 : row % 5;
        if (!test->empty && row == 7)
            row_length = physical_cols - 1;
        for (int i = 0; i < row_length; ++i) {
            const int col = (17 * row + 29 * (row_length - i)) % physical_cols;
            const int logical_row = csc ? col : row;
            const int logical_col = csc ? row : col;
            const int x_i = transposed ? logical_row : logical_col;
            const int y_i = transposed ? logical_col : logical_row;
            write_index(indices, nnz, test->wide_indices, col + test->base);
            write_scalar(values, nnz, test->fp64, ((row * 7 + i * 13) % 27 - 13) / 17.0);
            expected[y_i] += alpha * read_scalar(values, nnz, test->fp64) *
                             read_scalar(x_host, x_i, test->fp64);
            ++nnz;
        }
    }
    write_index(offsets, physical_rows, test->wide_offsets, nnz + test->base);
    void *device_offsets = nnz ? upload(offsets, (physical_rows + 1) * offset_width) : NULL;
    void *device_indices = nnz ? upload(indices, nnz * index_width) : NULL;
    void *device_values = nnz ? upload(values, nnz * width) : NULL;
    void *device_x = upload(x_host, x_size * width);
    void *device_y = upload(y_host, (y_size + 2) * width);
    void *y_values = (char *)device_y + width;
    cusparseSpMatDescr_t mutable_matrix = NULL;
    cusparseConstSpMatDescr_t matrix = NULL;
    if (csc) {
        SPARSE(cusparseCreateConstCsc(&matrix, M, N, nnz, device_offsets, device_indices,
                                    device_values, offset_type, index_type, test->base, type));
    } else {
        SPARSE(cusparseCreateCsr(&mutable_matrix, M, N, nnz, NULL, NULL, NULL,
                                offset_type, index_type, test->base, type));
        if (nnz)
            SPARSE(cusparseCsrSetPointers(mutable_matrix, device_offsets, device_indices, device_values));
        matrix = mutable_matrix;
    }
    cusparseConstDnVecDescr_t x;
    cusparseDnVecDescr_t y;
    SPARSE(cusparseCreateConstDnVec(&x, x_size, device_x, type));
    SPARSE(cusparseCreateDnVec(&y, y_size, NULL, type));
    SPARSE(cusparseDnVecSetValues(y, y_values));

    int64_t m = 0, n = 0, nonzeros = 0, dense_size = 0;
    cusparseIndexBase_t base;
    cusparseFormat_t format;
    cudaDataType dense_type;
    const void *dense_values;
    SPARSE(cusparseSpMatGetSize(matrix, &m, &n, &nonzeros));
    SPARSE(cusparseSpMatGetIndexBase(matrix, &base));
    SPARSE(cusparseSpMatGetFormat(matrix, &format));
    SPARSE(cusparseConstDnVecGet(x, &dense_size, &dense_values, &dense_type));
    CHECK(m == M && n == N && nonzeros == nnz && (int)base == test->base && format == test->format);
    CHECK(dense_size == x_size && dense_values == device_x && dense_type == type);

    const void *recorded_offsets, *recorded_indices, *recorded_values;
    cusparseIndexType_t recorded_offset_type, recorded_index_type;
    cudaDataType recorded_type;
    if (csc) {
        SPARSE(cusparseConstCscGet(matrix, &m, &n, &nonzeros, &recorded_offsets,
            &recorded_indices, &recorded_values, &recorded_offset_type, &recorded_index_type, &base, &recorded_type));
    } else {
        SPARSE(cusparseConstCsrGet(matrix, &m, &n, &nonzeros, &recorded_offsets,
            &recorded_indices, &recorded_values, &recorded_offset_type, &recorded_index_type, &base, &recorded_type));
    }
    CHECK(m == M && n == N && nonzeros == nnz && (int)base == test->base);
    CHECK(recorded_offsets == device_offsets && recorded_indices == device_indices &&
          recorded_values == device_values && recorded_offset_type == offset_type &&
          recorded_index_type == index_type && recorded_type == type);

    void *too_short = upload(y_host, width);
    cusparseDnVecDescr_t invalid_output;
    SPARSE(cusparseCreateDnVec(&invalid_output, y_size, too_short, type));
    void *pinned = NULL, *scalars_device = NULL;
    CUDA(cudaMallocHost(&pinned, 2 * width));
    write_scalar(pinned, 0, test->fp64, alpha);
    write_scalar(pinned, 1, test->fp64, beta);
    const void *alpha_ptr = pinned, *beta_ptr = (char *)pinned + width;
    cudaEvent_t ready = NULL, done = NULL;
    CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    CUDA(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    if (test->device_scalars) {
        CUDA(cudaMalloc(&scalars_device, 2 * width));
        CUDA(cudaMemcpyAsync(scalars_device, pinned, 2 * width, cudaMemcpyHostToDevice, upload_stream));
        CUDA(cudaEventRecord(ready, upload_stream));
        CUDA(cudaStreamWaitEvent(compute_stream, ready, 0));
        alpha_ptr = scalars_device;
        beta_ptr = (char *)scalars_device + width;
    }
    SPARSE(cusparseSetPointerMode(handle, test->device_scalars
                                 ? CUSPARSE_POINTER_MODE_DEVICE : CUSPARSE_POINTER_MODE_HOST));
    size_t bytes = SIZE_MAX;
    SPARSE(cusparseSpMV_bufferSize(handle, test->op, alpha_ptr, matrix, x, beta_ptr,
                                  y, type, test->algorithm, &bytes));
    CHECK(bytes == 0);
    void *workspace = (void *)(uintptr_t)1;
    CUDA(cudaMalloc(&workspace, bytes));
    CHECK(workspace == NULL);
    SPARSE(cusparseSpMV_preprocess(handle, test->op, alpha_ptr, matrix, x, beta_ptr,
                                  y, type, test->algorithm, workspace));

    CHECK(cusparseSpMV(handle, test->op, alpha_ptr, matrix, x, beta_ptr,
                      invalid_output, type, test->algorithm, NULL) == CUSPARSE_STATUS_INVALID_VALUE);
    if (nnz && x_size >= y_size) {
        SPARSE(cusparseDnVecSetValues(invalid_output, device_x));
        CHECK(cusparseSpMV(handle, test->op, alpha_ptr, matrix, x, beta_ptr,
                          invalid_output, type, test->algorithm, NULL) == CUSPARSE_STATUS_INVALID_VALUE);
    }
    CHECK(cusparseSpMV(handle, test->op, (const void *)(uintptr_t)1, matrix, x,
                      beta_ptr, y, type, test->algorithm, NULL) == CUSPARSE_STATUS_INVALID_VALUE);
    SPARSE(cusparseDestroyDnVec(invalid_output));

    SPARSE(cusparseSpMV(handle, test->op, alpha_ptr, matrix, x, beta_ptr,
                        y, type, test->algorithm, workspace));
    CUDA(cudaEventRecord(done, compute_stream));
    CUDA(cudaStreamWaitEvent(upload_stream, done, 0));
    void *actual = NULL;
    CUDA(cudaMallocHost(&actual, (y_size + 2) * width));
    CUDA(cudaMemcpyAsync(actual, device_y, (y_size + 2) * width,
                         cudaMemcpyDeviceToHost, upload_stream));
    CUDA(cudaStreamSynchronize(upload_stream));
    CHECK(read_scalar(actual, 0, test->fp64) == guard);
    CHECK(read_scalar(actual, y_size + 1, test->fp64) == guard);
    double max_error = 0;
    for (int i = 0; i < y_size; ++i) {
        const double value = read_scalar(actual, i + 1, test->fp64);
        const double error = fabs(value - expected[i]);
        const double tolerance = (test->fp64 ? 1e-12 : 2e-6) * fmax(1.0, fabs(expected[i]));
        if (!(error <= tolerance)) {
            fprintf(stderr, "%s index %d got %.17g expected %.17g\n",
                    test->label, i, value, expected[i]);
            exit(EXIT_FAILURE);
        }
        max_error = fmax(max_error, error);
    }
    printf("PASS cuSPARSE %s, %d values, %d nonzeros, max_abs_error=%.9g\n",
           test->label, y_size, nnz, max_error);

    SPARSE(cusparseDestroyDnVec(y));
    SPARSE(cusparseDestroyDnVec(x));
    SPARSE(cusparseDestroySpMat(matrix));
    CUDA(cudaEventDestroy(done));
    CUDA(cudaEventDestroy(ready));
    CUDA(cudaFreeHost(actual));
    CUDA(cudaFreeHost(pinned));
    CUDA(cudaFree(too_short));
    if (scalars_device) CUDA(cudaFree(scalars_device));
    if (device_offsets) CUDA(cudaFree(device_offsets));
    if (device_indices) CUDA(cudaFree(device_indices));
    if (device_values) CUDA(cudaFree(device_values));
    CUDA(cudaFree(device_x));
    CUDA(cudaFree(device_y));
    free(offsets);
    free(indices);
    free(values);
    free(x_host);
    free(y_host);
}

int main(void)
{
    cusparseHandle_t handle;
    SPARSE(cusparseCreate(&handle));
    int version = 0;
    SPARSE(cusparseGetVersion(handle, &version));
    CHECK(version == CUSPARSE_VERSION);
    cudaStream_t upload_stream, compute_stream, selected;
    CUDA(cudaStreamCreateWithFlags(&upload_stream, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
    SPARSE(cusparseSetStream(handle, compute_stream));
    SPARSE(cusparseGetStream(handle, &selected));
    CHECK(selected == compute_stream);
    const Case cases[] = {
        {"CSR f32 dot host scalar", CUSPARSE_FORMAT_CSR, CUSPARSE_OPERATION_NON_TRANSPOSE,
            CUSPARSE_SPMV_CSR_ALG2, 0, false, false, false, false, false},
        {"CSR f32 transpose device scalar", CUSPARSE_FORMAT_CSR, CUSPARSE_OPERATION_TRANSPOSE,
            CUSPARSE_SPMV_CSR_ALG1, 1, true, false, false, true, false},
        {"CSR f64 dot device scalar", CUSPARSE_FORMAT_CSR, CUSPARSE_OPERATION_NON_TRANSPOSE,
            CUSPARSE_SPMV_ALG_DEFAULT, 1, false, true, true, true, false},
        {"CSR f64 conjugate transpose host scalar", CUSPARSE_FORMAT_CSR, CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE,
            CUSPARSE_SPMV_CSR_ALG2, 0, true, true, true, false, false},
        {"CSC f32 dot device scalar", CUSPARSE_FORMAT_CSC, CUSPARSE_OPERATION_NON_TRANSPOSE,
            CUSPARSE_SPMV_ALG_DEFAULT, 1, false, true, false, true, false},
        {"CSC f64 transpose host scalar", CUSPARSE_FORMAT_CSC, CUSPARSE_OPERATION_TRANSPOSE,
            CUSPARSE_SPMV_CSR_ALG1, 0, true, false, true, false, false},
        {"empty CSR f32 transpose device scalar", CUSPARSE_FORMAT_CSR, CUSPARSE_OPERATION_TRANSPOSE,
            CUSPARSE_SPMV_ALG_DEFAULT, 0, false, false, false, true, true}
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
        run_case(handle, upload_stream, compute_stream, &cases[i]);
    SPARSE(cusparseSetStream(handle, NULL));
    SPARSE(cusparseDestroy(handle));
    CUDA(cudaStreamDestroy(compute_stream));
    CUDA(cudaStreamDestroy(upload_stream));
    return EXIT_SUCCESS;
}
