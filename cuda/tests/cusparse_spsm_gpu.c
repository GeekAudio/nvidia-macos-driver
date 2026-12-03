#include "cusparse_test_util.h"
#include "cusparse_spsm_oracle.h"

typedef struct {
    const char *label;
    bool fp64;
    bool transpose_a;
    bool transpose_b;
    bool device_alpha;
    bool wide_indices;
    int base;
    bool row_major;
    bool in_place;
} SpSMCase;

enum { ROWS = 3, RHS = 2, NNZ = 6 };

static size_t matrix_index(cusparseOrder_t order, int row, int column, int64_t ld)
{
    return order == CUSPARSE_ORDER_ROW
        ? (size_t)row * ld + column : (size_t)column * ld + row;
}

static void run_case(cusparseHandle_t handle, cudaStream_t stream,
                     const SpSMCase *test)
{
    const cudaDataType type = test->fp64 ? CUDA_R_64F : CUDA_R_32F;
    const size_t width = test->fp64 ? sizeof(double) : sizeof(float);
    const size_t index_width = test->wide_indices ? sizeof(int64_t) : sizeof(int32_t);
    const cusparseIndexType_t index_type = test->wide_indices
        ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I;
    const cusparseOperation_t op_a = test->transpose_a
        ? CUSPARSE_OPERATION_TRANSPOSE : CUSPARSE_OPERATION_NON_TRANSPOSE;
    const cusparseOperation_t op_b = test->transpose_b
        ? CUSPARSE_OPERATION_TRANSPOSE : CUSPARSE_OPERATION_NON_TRANSPOSE;
    const double alpha64 = test->fp64 ? -0.5 : 0.75;
    const float alpha32 = (float)alpha64;
    const void *host_alpha = test->fp64 ? (const void *)&alpha64
                                        : (const void *)&alpha32;
    const double values[] = {2, 1, 3, -1, 2, 4};
    int64_t b_rows = test->transpose_b ? RHS : ROWS;
    int64_t b_columns = test->transpose_b ? ROWS : RHS;
    const cusparseOrder_t b_order = test->transpose_b || test->row_major
        ? CUSPARSE_ORDER_ROW : CUSPARSE_ORDER_COL;
    const cusparseOrder_t c_order = test->row_major
        ? CUSPARSE_ORDER_ROW : CUSPARSE_ORDER_COL;
    const int64_t b_ld = (b_order == CUSPARSE_ORDER_ROW ? b_columns : b_rows) + 1;
    const int64_t c_ld = (c_order == CUSPARSE_ORDER_ROW ? RHS : ROWS) + 1;
    const size_t b_count = (size_t)b_ld *
        (b_order == CUSPARSE_ORDER_ROW ? b_rows : b_columns);
    const size_t c_count = (size_t)c_ld * (test->row_major ? ROWS : RHS);
    void *offsets_host = calloc(ROWS + 1, index_width);
    void *indices_host = calloc(NNZ, index_width);
    double b_reference[ROWS * (RHS + 1)] = {0};
    double expected[(ROWS + 1) * RHS] = {0};
    void *b_host = calloc(b_count, width);
    void *c_host = calloc(c_count, width);
    CHECK(offsets_host && indices_host && b_host && c_host);
    const double output_guard = -3197.25;
    for (size_t i = 0; i < b_count; ++i)
        write_scalar(b_host, (int)i, test->fp64, output_guard);
    for (size_t i = 0; i < c_count; ++i)
        write_scalar(c_host, (int)i, test->fp64, output_guard);
    const int row_offsets[] = {0, 1, 3, 6};
    const int column_indices[] = {0, 0, 1, 0, 1, 2};
    for (int i = 0; i <= ROWS; ++i)
        write_index(offsets_host, i, test->wide_indices,
                    row_offsets[i] + test->base);
    for (int i = 0; i < NNZ; ++i)
        write_index(indices_host, i, test->wide_indices,
                    column_indices[i] + test->base);

    const double rhs_values[ROWS][RHS] = {{2, -1}, {4, 3}, {6, 5}};
    for (int row = 0; row < ROWS; ++row) {
        for (int rhs = 0; rhs < RHS; ++rhs) {
            const size_t index = test->transpose_b
                ? matrix_index(b_order, rhs, row, b_ld)
                : matrix_index(b_order, row, rhs, b_ld);
            b_reference[index] = test->fp64
                ? rhs_values[row][rhs] : (double)(float)rhs_values[row][rhs];
            write_scalar(b_host, (int)index, test->fp64, b_reference[index]);
        }
    }

    const void *device_offsets = upload(offsets_host, (ROWS + 1) * index_width);
    const void *device_indices = upload(indices_host, NNZ * index_width);
    void *values_host = calloc(NNZ, width);
    CHECK(values_host != NULL);
    for (int i = 0; i < NNZ; ++i)
        write_scalar(values_host, i, test->fp64,
                     test->fp64 ? values[i] : (double)(float)values[i]);
    void *device_values = upload(values_host, NNZ * width);
    void *device_b = upload(b_host, b_count * width);
    void *device_c = test->in_place ? device_b : upload(c_host, c_count * width);
    void *device_alpha = test->device_alpha ? upload(host_alpha, width) : NULL;

    cusparseSpMatDescr_t matrix_a;
    SPARSE(cusparseCreateCsr(&matrix_a, ROWS, ROWS, NNZ,
        (void *)device_offsets, (void *)device_indices, device_values,
        index_type, index_type, test->base, type));
    cusparseFillMode_t fill = CUSPARSE_FILL_MODE_LOWER;
    cusparseDiagType_t diagonal = CUSPARSE_DIAG_TYPE_NON_UNIT;
    SPARSE(cusparseSpMatSetAttribute(matrix_a, CUSPARSE_SPMAT_FILL_MODE,
                                     &fill, sizeof(fill)));
    SPARSE(cusparseSpMatSetAttribute(matrix_a, CUSPARSE_SPMAT_DIAG_TYPE,
                                     &diagonal, sizeof(diagonal)));

    cusparseConstDnMatDescr_t matrix_b;
    cusparseDnMatDescr_t matrix_c;
    SPARSE(cusparseCreateConstDnMat(&matrix_b, b_rows, b_columns, b_ld,
        device_b, type, b_order));
    SPARSE(cusparseCreateDnMat(&matrix_c, ROWS, RHS, c_ld,
        device_c, type, c_order));
    SPARSE(cusparseSetPointerMode(handle, test->device_alpha
        ? CUSPARSE_POINTER_MODE_DEVICE : CUSPARSE_POINTER_MODE_HOST));
    const void *alpha = test->device_alpha ? device_alpha : host_alpha;

    cusparseSpSMDescr_t descriptor;
    SPARSE(cusparseSpSM_createDescr(&descriptor));
    size_t workspace_bytes = SIZE_MAX;
    SPARSE(cusparseSpSM_bufferSize(handle, op_a, op_b, alpha, matrix_a,
        matrix_b, matrix_c, type, CUSPARSE_SPSM_ALG_DEFAULT, descriptor,
        &workspace_bytes));
    CHECK(workspace_bytes == (test->row_major ? 2 * ROWS * width : 0));
    void *workspace = NULL;
    if (workspace_bytes)
        CUDA(cudaMalloc(&workspace, workspace_bytes));
    CHECK(cusparseSpSM_solve(handle, op_a, op_b, alpha, matrix_a, matrix_b,
        matrix_c, type, CUSPARSE_SPSM_ALG_DEFAULT, descriptor)
        == CUSPARSE_STATUS_INVALID_VALUE);

    cusparseDnMatDescr_t bad_c;
    SPARSE(cusparseCreateDnMat(&bad_c, ROWS - 1, RHS, c_ld,
        device_c, type, c_order));
    CHECK(cusparseSpSM_bufferSize(handle, op_a, op_b, alpha, matrix_a,
        matrix_b, bad_c, type, CUSPARSE_SPSM_ALG_DEFAULT, descriptor,
        &workspace_bytes) == CUSPARSE_STATUS_INVALID_VALUE);
    SPARSE(cusparseDestroyDnMat(bad_c));

    if (workspace_bytes)
        CHECK(cusparseSpSM_analysis(handle, op_a, op_b, alpha, matrix_a,
            matrix_b, matrix_c, type, CUSPARSE_SPSM_ALG_DEFAULT, descriptor, NULL)
            == CUSPARSE_STATUS_INVALID_VALUE);
    SPARSE(cusparseSpSM_analysis(handle, op_a, op_b, alpha, matrix_a,
        matrix_b, matrix_c, type, CUSPARSE_SPSM_ALG_DEFAULT, descriptor, workspace));

    const int64_t offsets_ref[] = {test->base, test->base + 1,
                                   test->base + 3, test->base + 6};
    const int64_t indices_ref[] = {test->base, test->base, test->base + 1,
        test->base, test->base + 1, test->base + 2};
    double values_ref[NNZ];
    for (int i = 0; i < NNZ; ++i)
        values_ref[i] = test->fp64 ? values[i] : (double)(float)values[i];
    nvk_spsm_cpu_problem reference = {
        .rows = ROWS, .rhs_count = RHS, .nnz = NNZ,
        .index_base = test->base, .lower = 1,
        .transpose_a = test->transpose_a,
        .transpose_b = test->transpose_b,
        .offsets = offsets_ref, .indices = indices_ref, .a_values = values_ref,
        .b_values = b_reference, .b_rows = b_rows, .b_columns = b_columns,
        .b_ld = b_ld,
        .b_order = b_order == CUSPARSE_ORDER_ROW
            ? NVK_SPSM_ROW_MAJOR : NVK_SPSM_COLUMN_MAJOR,
        .alpha = test->fp64 ? alpha64 : alpha32,
        .solution = expected, .solution_ld = ROWS + 1
    };
    CHECK(nvk_cusparse_spsm_cpu_oracle(&reference));
    SPARSE(cusparseSpSM_solve(handle, op_a, op_b, alpha, matrix_a, matrix_b,
        matrix_c, type, CUSPARSE_SPSM_ALG_DEFAULT, descriptor));
    CUDA(cudaStreamSynchronize(stream));
    void *actual = calloc(c_count, width);
    CHECK(actual != NULL);
    CUDA(cudaMemcpy(actual, device_c, c_count * width, cudaMemcpyDeviceToHost));
    for (int major = 0; major < (test->row_major ? ROWS : RHS); ++major) {
        const int guard_index = (int)((major + 1) * c_ld - 1);
        CHECK(read_scalar(actual, guard_index, test->fp64) == output_guard);
    }
    double max_error = 0;
    for (int rhs = 0; rhs < RHS; ++rhs) {
        for (int row = 0; row < ROWS; ++row) {
            const size_t index = matrix_index(c_order, row, rhs, c_ld);
            const size_t reference_index = (size_t)rhs * (ROWS + 1) + (size_t)row;
            const double got = read_scalar(actual, (int)index, test->fp64);
            const double error = fabs(got - expected[reference_index]);
            const double tolerance = test->fp64 ? 1e-11 : 2e-5;
            if (!(error <= tolerance)) {
                fprintf(stderr, "%s rhs=%d row=%d got %.17g expected %.17g\n",
                    test->label, rhs, row, got, expected[reference_index]);
                exit(EXIT_FAILURE);
            }
            if (error > max_error)
                max_error = error;
        }
    }
    printf("PASS cuSPARSE SpSM %s max_abs_error=%.9g\n",
           test->label, max_error);

    SPARSE(cusparseSpSM_destroyDescr(descriptor));
    SPARSE(cusparseDestroyDnMat(matrix_c));
    SPARSE(cusparseDestroyDnMat(matrix_b));
    SPARSE(cusparseDestroySpMat(matrix_a));
    free(actual);
    CUDA(cudaFree(device_alpha));
    CUDA(cudaFree(workspace));
    if (!test->in_place)
        CUDA(cudaFree(device_c));
    CUDA(cudaFree(device_b));
    CUDA(cudaFree(device_values));
    CUDA(cudaFree((void *)device_indices));
    CUDA(cudaFree((void *)device_offsets));
    free(values_host);
    free(indices_host);
    free(offsets_host);
    free(c_host);
    free(b_host);
}

int main(void)
{
    cusparseHandle_t handle;
    cudaStream_t stream;
    SPARSE(cusparseCreate(&handle));
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    SPARSE(cusparseSetStream(handle, stream));
    const SpSMCase cases[] = {
        {"f32 lower host-alpha opB=N", false, false, false, false, false, 0, false, false},
        {"f64 lower transpose device-alpha opB=T base1 i64",
            true, true, true, true, true, 1, false, false},
        {"f64 row-major staged host-alpha",
            true, false, false, false, false, 0, true, false},
        {"f32 row-major in-place device-alpha",
            false, false, false, true, false, 0, true, true}
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
        run_case(handle, stream, &cases[i]);
    SPARSE(cusparseSetPointerMode(handle, CUSPARSE_POINTER_MODE_HOST));
    SPARSE(cusparseDestroy(handle));
    CUDA(cudaStreamDestroy(stream));
    return EXIT_SUCCESS;
}
