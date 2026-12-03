#include "cusparse_test_util.h"
#include "cusparse_bsrsv2_oracle.h"

static cusparseStatus_t query_buffer_size(
    bool fp64, cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t descr, void *values, const int *rows,
    const int *columns, int block_dim, bsrsv2Info_t info, int *bytes)
{
  return fp64
      ? cusparseDbsrsv2_bufferSize(handle, direction, operation, mb, nnzb,
            descr, (double *)values, rows, columns, block_dim, info, bytes)
      : cusparseSbsrsv2_bufferSize(handle, direction, operation, mb, nnzb,
            descr, (float *)values, rows, columns, block_dim, info, bytes);
}

static cusparseStatus_t analyze(
    bool fp64, cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t descr, const void *values, const int *rows,
    const int *columns, int block_dim, bsrsv2Info_t info,
    cusparseSolvePolicy_t policy, void *buffer)
{
  return fp64
      ? cusparseDbsrsv2_analysis(handle, direction, operation, mb, nnzb,
            descr, (const double *)values, rows, columns, block_dim, info,
            policy, buffer)
      : cusparseSbsrsv2_analysis(handle, direction, operation, mb, nnzb,
            descr, (const float *)values, rows, columns, block_dim, info,
            policy, buffer);
}

static cusparseStatus_t solve(
    bool fp64, cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb, const void *alpha,
    const cusparseMatDescr_t descr, const void *values, const int *rows,
    const int *columns, int block_dim, bsrsv2Info_t info, const void *rhs,
    void *solution, cusparseSolvePolicy_t policy, void *buffer)
{
  return fp64
      ? cusparseDbsrsv2_solve(handle, direction, operation, mb, nnzb,
            (const double *)alpha, descr, (const double *)values, rows,
            columns, block_dim, info, (const double *)rhs,
            (double *)solution, policy, buffer)
      : cusparseSbsrsv2_solve(handle, direction, operation, mb, nnzb,
            (const float *)alpha, descr, (const float *)values, rows,
            columns, block_dim, info, (const float *)rhs,
            (float *)solution, policy, buffer);
}

static void compare_result(const char *name, const void *solution,
                           bool fp64, const double *expected, int count)
{
  for (int i = 0; i < count; ++i) {
    const double actual = read_scalar(solution, i, fp64);
    const double tolerance = fp64 ? 1e-11 : 2e-5;
    if (fabs(actual - expected[i]) > tolerance) {
      fprintf(stderr, "%s[%d]=%.17g expected %.17g\n", name, i,
              actual, expected[i]);
      exit(EXIT_FAILURE);
    }
  }
}

static void run_matrix_case(
    cusparseHandle_t handle, cudaStream_t stream, const char *name,
    bool fp64, bool device_pointer_mode, int mb, int nnzb, int block_dim,
    int base, cusparseFillMode_t fill_mode, cusparseDiagType_t diag_type,
    const int *host_rows, const int *host_columns,
    const double *host_values, const double *host_rhs, double alpha_value)
{
  const int vector_count = mb * block_dim;
  const size_t width = fp64 ? sizeof(double) : sizeof(float);
  const size_t value_count = (size_t)nnzb * block_dim * block_dim;
  int *row_storage = calloc((size_t)mb + 1u, sizeof(*row_storage));
  int *column_storage = nnzb
      ? calloc((size_t)nnzb, sizeof(*column_storage)) : NULL;
  void *host_values_typed = value_count ? calloc(value_count, width) : NULL;
  void *host_rhs_typed = calloc((size_t)vector_count, width);
  void *host_solution_typed = calloc((size_t)vector_count, width);
  CHECK(row_storage && (!nnzb || column_storage) &&
        (!value_count || host_values_typed) && host_rhs_typed &&
        host_solution_typed);
  for (int i = 0; i <= mb; ++i)
    write_index(row_storage, i, false, host_rows[i]);
  for (int i = 0; i < nnzb; ++i)
    write_index(column_storage, i, false, host_columns[i]);
  for (size_t i = 0; i < value_count; ++i)
    write_scalar(host_values_typed, (int)i, fp64, host_values[i]);
  for (int i = 0; i < vector_count; ++i)
    write_scalar(host_rhs_typed, i, fp64, host_rhs[i]);

  void *device_rows = upload(row_storage, (size_t)(mb + 1) * sizeof(int));
  void *device_columns = nnzb
      ? upload(column_storage, (size_t)nnzb * sizeof(int)) : NULL;
  void *device_values = value_count
      ? upload(host_values_typed, value_count * width) : NULL;
  void *device_rhs = upload(host_rhs_typed, (size_t)vector_count * width);
  void *device_solution = NULL;
  CUDA(cudaMalloc(&device_solution, (size_t)vector_count * width));
  CUDA(cudaMemset(device_solution, 0xA5, (size_t)vector_count * width));

  cusparseMatDescr_t descriptor = NULL;
  SPARSE(cusparseCreateMatDescr(&descriptor));
  SPARSE(cusparseSetMatType(descriptor, CUSPARSE_MATRIX_TYPE_GENERAL));
  SPARSE(cusparseSetMatIndexBase(descriptor, base
      ? CUSPARSE_INDEX_BASE_ONE : CUSPARSE_INDEX_BASE_ZERO));
  SPARSE(cusparseSetMatFillMode(descriptor, fill_mode));
  SPARSE(cusparseSetMatDiagType(descriptor, diag_type));

  bsrsv2Info_t info = NULL;
  SPARSE(cusparseCreateBsrsv2Info(&info));
  int buffer_size = 0;
  SPARSE(query_buffer_size(fp64, handle, CUSPARSE_DIRECTION_ROW,
      CUSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, descriptor,
      device_values, device_rows, device_columns, block_dim, info,
      &buffer_size));
  CHECK(buffer_size >= 128 && (buffer_size & 127) == 0);
  void *buffer = NULL;
  CUDA(cudaMalloc(&buffer, (size_t)buffer_size));

  SPARSE(cusparseSetPointerMode(handle, device_pointer_mode
      ? CUSPARSE_POINTER_MODE_DEVICE : CUSPARSE_POINTER_MODE_HOST));
  float alpha_f32 = (float)alpha_value;
  double alpha_f64 = alpha_value;
  void *alpha_device = NULL;
  const void *alpha = fp64 ? (const void *)&alpha_f64
                           : (const void *)&alpha_f32;
  if (device_pointer_mode) {
    CUDA(cudaMalloc(&alpha_device, width));
    CUDA(cudaMemcpy(alpha_device, alpha, width, cudaMemcpyHostToDevice));
    alpha = alpha_device;
  }

  SPARSE(analyze(fp64, handle, CUSPARSE_DIRECTION_ROW,
      CUSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, descriptor,
      device_values, device_rows, device_columns, block_dim, info,
      CUSPARSE_SOLVE_POLICY_NO_LEVEL, buffer));
  SPARSE(solve(fp64, handle, CUSPARSE_DIRECTION_ROW,
      CUSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, alpha, descriptor,
      device_values, device_rows, device_columns, block_dim, info,
      device_rhs, device_solution, CUSPARSE_SOLVE_POLICY_NO_LEVEL, buffer));

  int expected_pivot = -1;
  nvk_bsrsv2_cpu_problem oracle = {
      .mb = mb, .nnzb = nnzb, .block_dim = block_dim, .index_base = base,
      .direction = 0, .operation = 0,
      .fill_mode = fill_mode == CUSPARSE_FILL_MODE_LOWER ? 0 : 1,
      .diag_type = diag_type == CUSPARSE_DIAG_TYPE_UNIT ? 1 : 0,
      .row_offsets = host_rows, .column_indices = host_columns,
      .block_values = host_values, .rhs = host_rhs, .alpha = alpha_value,
      .solution = (double *)calloc((size_t)vector_count, sizeof(double))
  };
  CHECK(oracle.solution != NULL);
  CHECK(nvk_cusparse_bsrsv2_cpu_oracle(&oracle));
  expected_pivot = oracle.structural_pivot;
  if (oracle.numerical_pivot >= 0 &&
      (expected_pivot < 0 || oracle.numerical_pivot < expected_pivot))
    expected_pivot = oracle.numerical_pivot;

  int pivot_host = -999;
  int *pivot_device = NULL;
  int *pivot_pointer = &pivot_host;
  if (device_pointer_mode) {
    CUDA(cudaMalloc((void **)&pivot_device, sizeof(*pivot_device)));
    pivot_pointer = pivot_device;
  }
  const cusparseStatus_t pivot_status =
      cusparseXbsrsv2_zeroPivot(handle, info, pivot_pointer);
  CHECK(pivot_status == (expected_pivot < 0
      ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_ZERO_PIVOT));
  if (device_pointer_mode)
    CUDA(cudaMemcpy(&pivot_host, pivot_device, sizeof(pivot_host),
                    cudaMemcpyDeviceToHost));
  CHECK(pivot_host == expected_pivot);

  CUDA(cudaStreamSynchronize(stream));
  CUDA(cudaMemcpy(host_solution_typed, device_solution,
      (size_t)vector_count * width, cudaMemcpyDeviceToHost));
  compare_result(name, host_solution_typed, fp64, oracle.solution,
                 vector_count);

  free(oracle.solution);
  free(host_values_typed);
  free(host_rhs_typed);
  free(host_solution_typed);
  free(row_storage);
  free(column_storage);
  if (pivot_device)
    CUDA(cudaFree(pivot_device));
  if (alpha_device)
    CUDA(cudaFree(alpha_device));
  CUDA(cudaFree(buffer));
  SPARSE(cusparseDestroyBsrsv2Info(info));
  SPARSE(cusparseDestroyMatDescr(descriptor));
  CUDA(cudaFree(device_solution));
  CUDA(cudaFree(device_rhs));
  if (device_values)
    CUDA(cudaFree(device_values));
  if (device_columns)
    CUDA(cudaFree(device_columns));
  CUDA(cudaFree(device_rows));
}

int main(void)
{
  cudaStream_t stream = NULL;
  CUDA(cudaStreamCreate(&stream));
  cusparseHandle_t handle = NULL;
  SPARSE(cusparseCreate(&handle));
  SPARSE(cusparseSetStream(handle, stream));

  const int dense_rows[] = {1, 2, 4};
  const int dense_columns[] = {1, 1, 2};
  const double dense_values[] = {
      0, 2, 1, 3,  /* D00 has both triangle halves and forces LU row swap. */
      1, 2, 3, 4,  /* Full off-diagonal block, not scalar-triangle masked. */
      2, 1, 0, 3
  };
  const double dense_rhs[] = {-4, -5, 1, 4};
  run_matrix_case(handle, stream, "FP32 dense base-one host alpha",
      false, false, 2, 3, 2, 1, CUSPARSE_FILL_MODE_LOWER,
      CUSPARSE_DIAG_TYPE_NON_UNIT, dense_rows, dense_columns,
      dense_values, dense_rhs, 2.0);
  run_matrix_case(handle, stream, "FP64 dense base-one device alpha",
      true, true, 2, 3, 2, 1, CUSPARSE_FILL_MODE_LOWER,
      CUSPARSE_DIAG_TYPE_NON_UNIT, dense_rows, dense_columns,
      dense_values, dense_rhs, 2.0);

  const int sparse_rows[] = {1, 2, 2};
  const int sparse_columns[] = {1};
  const double sparse_values[] = {2, 0, 0, 3};
  const double sparse_rhs[] = {2, 6, 7, 8};
  run_matrix_case(handle, stream, "FP32 structural pivot",
      false, false, 2, 1, 2, 1, CUSPARSE_FILL_MODE_LOWER,
      CUSPARSE_DIAG_TYPE_NON_UNIT, sparse_rows, sparse_columns,
      sparse_values, sparse_rhs, 1.0);

  const int unit_rows[] = {0, 0, 1};
  const int unit_columns[] = {0};
  const double unit_values[] = {1, 2, 3, 4};
  const double unit_rhs[] = {1, 2, 3, 4};
  run_matrix_case(handle, stream, "FP64 unit diagonal blocks absent",
      true, true, 2, 1, 2, 0, CUSPARSE_FILL_MODE_LOWER,
      CUSPARSE_DIAG_TYPE_UNIT, unit_rows, unit_columns,
      unit_values, unit_rhs, 1.0);

  const int singular_rows[] = {1, 2};
  const int singular_columns[] = {1};
  const double singular_values[] = {1, 2, 2, 4};
  const double singular_rhs[] = {3, 6};
  run_matrix_case(handle, stream, "FP32 numerical pivot in dense block",
      false, false, 1, 1, 2, 1, CUSPARSE_FILL_MODE_LOWER,
      CUSPARSE_DIAG_TYPE_NON_UNIT, singular_rows, singular_columns,
      singular_values, singular_rhs, 1.0);

  SPARSE(cusparseDestroy(handle));
  CUDA(cudaStreamDestroy(stream));
  puts("cuSPARSE BSRsv2 S/D dense-block GPU fixture: PASS");
  return 0;
}
