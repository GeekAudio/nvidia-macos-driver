#include "cusparse_test_util.h"

/* Cover valid element alignment without requiring alignment to a full matrix. */
static void *matrix_data(void *allocation, size_t width, size_t bytes) {
  const uintptr_t base = (uintptr_t)allocation;
  return base % bytes ? allocation : (char *)allocation + width;
}

typedef struct {
  double real;
  double imag;
} TestComplex;

static void write_complex(void *data, int index, bool fp64,
                          TestComplex value) {
  if (fp64) {
    cuDoubleComplex *typed = data;
    typed[index].x = value.real;
    typed[index].y = value.imag;
  } else {
    cuComplex *typed = data;
    typed[index].x = (float)value.real;
    typed[index].y = (float)value.imag;
  }
}

static TestComplex read_complex(const void *data, int index, bool fp64) {
  if (fp64) {
    const cuDoubleComplex *typed = data;
    return (TestComplex){typed[index].x, typed[index].y};
  }
  const cuComplex *typed = data;
  return (TestComplex){typed[index].x, typed[index].y};
}

static void run_real_case(
    cusparseHandle_t handle, bool fp64, bool device_alpha,
    cusparseDirection_t direction, int base, cusparseOperation_t trans_x,
    const int *host_rows, const int *host_columns, int mb, int n,
    int nnzb, int block_dim, const double *host_values,
    const double *host_rhs, const double *expected, double alpha_value) {
  const int rows = mb * block_dim;
  const size_t width = fp64 ? sizeof(double) : sizeof(float);
  const size_t value_count = (size_t)nnzb * block_dim * block_dim;
  const size_t rhs_count = (size_t)rows * (size_t)n;
  void *typed_values = calloc(value_count, width);
  void *typed_rhs = calloc(rhs_count, width);
  void *typed_solution = calloc(rhs_count, width);
  int *row_storage = calloc((size_t)mb + 1u, sizeof(*row_storage));
  int *column_storage = nnzb
      ? calloc((size_t)nnzb, sizeof(*column_storage)) : NULL;
  CHECK(typed_values && typed_rhs && typed_solution && row_storage &&
        (!nnzb || column_storage));
  for (int i = 0; i <= mb; ++i)
    write_index(row_storage, i, false, host_rows[i]);
  for (int i = 0; i < nnzb; ++i)
    write_index(column_storage, i, false, host_columns[i]);
  for (size_t i = 0; i < value_count; ++i)
    write_scalar(typed_values, (int)i, fp64, host_values[i]);
  for (size_t i = 0; i < rhs_count; ++i)
    write_scalar(typed_rhs, (int)i, fp64, host_rhs[i]);

  void *device_rows = upload(row_storage, (size_t)(mb + 1) * sizeof(int));
  void *device_columns = upload(column_storage, (size_t)nnzb * sizeof(int));
  void *device_values = upload(typed_values, value_count * width);
  const size_t matrix_bytes = rhs_count * width;
  void *rhs_allocation = NULL;
  void *solution_allocation = NULL;
  CUDA(cudaMalloc(&rhs_allocation, matrix_bytes + width));
  CUDA(cudaMalloc(&solution_allocation, matrix_bytes + width));
  void *device_rhs = matrix_data(rhs_allocation, width, matrix_bytes);
  void *device_solution = matrix_data(solution_allocation, width, matrix_bytes);
  CHECK((uintptr_t)device_rhs % width == 0);
  CHECK((uintptr_t)device_solution % width == 0);
  CHECK((uintptr_t)device_rhs % matrix_bytes != 0);
  CHECK((uintptr_t)device_solution % matrix_bytes != 0);
  CUDA(cudaMemcpy(device_rhs, typed_rhs, matrix_bytes, cudaMemcpyHostToDevice));

  cusparseMatDescr_t descriptor = NULL;
  SPARSE(cusparseCreateMatDescr(&descriptor));
  SPARSE(cusparseSetMatType(descriptor, CUSPARSE_MATRIX_TYPE_GENERAL));
  SPARSE(cusparseSetMatIndexBase(descriptor, base
      ? CUSPARSE_INDEX_BASE_ONE : CUSPARSE_INDEX_BASE_ZERO));
  SPARSE(cusparseSetMatFillMode(descriptor, CUSPARSE_FILL_MODE_LOWER));
  SPARSE(cusparseSetMatDiagType(descriptor, CUSPARSE_DIAG_TYPE_NON_UNIT));

  bsrsm2Info_t info = NULL;
  SPARSE(cusparseCreateBsrsm2Info(&info));
  int buffer_bytes = 0;
  if (fp64)
    SPARSE(cusparseDbsrsm2_bufferSize(handle, direction,
        CUSPARSE_OPERATION_NON_TRANSPOSE, trans_x, mb, n, nnzb,
        descriptor, device_values, device_rows, device_columns,
        block_dim, info, &buffer_bytes));
  else
    SPARSE(cusparseSbsrsm2_bufferSize(handle, direction,
        CUSPARSE_OPERATION_NON_TRANSPOSE, trans_x, mb, n, nnzb,
        descriptor, device_values, device_rows, device_columns,
        block_dim, info, &buffer_bytes));
  CHECK(buffer_bytes >= 128 && (buffer_bytes & 127) == 0);
  void *buffer = NULL;
  CUDA(cudaMalloc(&buffer, (size_t)buffer_bytes));

  SPARSE(cusparseSetPointerMode(handle, device_alpha
      ? CUSPARSE_POINTER_MODE_DEVICE : CUSPARSE_POINTER_MODE_HOST));
  float alpha_f32 = (float)alpha_value;
  double alpha_f64 = alpha_value;
  void *alpha_device = NULL;
  const void *alpha = fp64 ? (const void *)&alpha_f64
                           : (const void *)&alpha_f32;
  if (device_alpha) {
    CUDA(cudaMalloc(&alpha_device, width));
    CUDA(cudaMemcpy(alpha_device, alpha, width, cudaMemcpyHostToDevice));
    alpha = alpha_device;
  }

  if (fp64)
    SPARSE(cusparseDbsrsm2_analysis(handle, direction,
        CUSPARSE_OPERATION_NON_TRANSPOSE, trans_x, mb, n, nnzb,
        descriptor, device_values, device_rows, device_columns,
        block_dim, info, CUSPARSE_SOLVE_POLICY_NO_LEVEL, buffer));
  else
    SPARSE(cusparseSbsrsm2_analysis(handle, direction,
        CUSPARSE_OPERATION_NON_TRANSPOSE, trans_x, mb, n, nnzb,
        descriptor, device_values, device_rows, device_columns,
        block_dim, info, CUSPARSE_SOLVE_POLICY_NO_LEVEL, buffer));
  const int leading = trans_x == CUSPARSE_OPERATION_NON_TRANSPOSE ? rows : n;
  if (fp64)
    SPARSE(cusparseDbsrsm2_solve(handle, direction,
        CUSPARSE_OPERATION_NON_TRANSPOSE, trans_x, mb, n, nnzb,
        (const double *)alpha, descriptor, device_values, device_rows,
        device_columns, block_dim, info, device_rhs, leading,
        device_solution, leading, CUSPARSE_SOLVE_POLICY_NO_LEVEL, buffer));
  else
    SPARSE(cusparseSbsrsm2_solve(handle, direction,
        CUSPARSE_OPERATION_NON_TRANSPOSE, trans_x, mb, n, nnzb,
        (const float *)alpha, descriptor, device_values, device_rows,
        device_columns, block_dim, info, device_rhs, leading,
        device_solution, leading, CUSPARSE_SOLVE_POLICY_NO_LEVEL, buffer));

  int pivot = -999;
  int *pivot_device = NULL;
  int *pivot_pointer = &pivot;
  if (device_alpha) {
    CUDA(cudaMalloc((void **)&pivot_device, sizeof(*pivot_device)));
    pivot_pointer = pivot_device;
  }
  CHECK(cusparseXbsrsm2_zeroPivot(handle, info, pivot_pointer) ==
        CUSPARSE_STATUS_SUCCESS);
  if (device_alpha)
    CUDA(cudaMemcpy(&pivot, pivot_device, sizeof(pivot),
                    cudaMemcpyDeviceToHost));
  CHECK(pivot == -1);
  CUDA(cudaMemcpy(typed_solution, device_solution, rhs_count * width,
                  cudaMemcpyDeviceToHost));
  const double tolerance = fp64 ? 1e-10 : 3e-5;
  for (int row = 0; row < rows; ++row)
    for (int column = 0; column < n; ++column) {
      const int offset = trans_x == CUSPARSE_OPERATION_NON_TRANSPOSE
          ? column * leading + row : row * leading + column;
      const double actual = read_scalar(typed_solution, offset, fp64);
      const double want = expected[row * n + column];
      if (!(fabs(actual - want) <= tolerance)) {
        fprintf(stderr, "BSRSM2 real result[%d,%d]=%.17g, expected %.17g\n",
                row, column, actual, want);
        exit(EXIT_FAILURE);
      }
    }

  if (pivot_device)
    CUDA(cudaFree(pivot_device));
  if (alpha_device)
    CUDA(cudaFree(alpha_device));
  CUDA(cudaFree(buffer));
  SPARSE(cusparseDestroyBsrsm2Info(info));
  SPARSE(cusparseDestroyMatDescr(descriptor));
  CUDA(cudaFree(solution_allocation));
  CUDA(cudaFree(rhs_allocation));
  CUDA(cudaFree(device_values));
  CUDA(cudaFree(device_columns));
  CUDA(cudaFree(device_rows));
  free(typed_values);
  free(typed_rhs);
  free(typed_solution);
  free(row_storage);
  free(column_storage);
}

static void run_complex_case(
    cusparseHandle_t handle, bool fp64, bool device_alpha,
    cusparseDirection_t direction, const int *host_rows,
    const int *host_columns, int mb, int n, int nnzb, int block_dim,
    const TestComplex *host_values, const TestComplex *host_rhs,
    const TestComplex *expected, TestComplex alpha_value) {
  const int rows = mb * block_dim;
  const size_t width = fp64 ? sizeof(cuDoubleComplex) : sizeof(cuComplex);
  const size_t value_count = (size_t)nnzb * block_dim * block_dim;
  const size_t rhs_count = (size_t)rows * (size_t)n;
  void *typed_values = calloc(value_count, width);
  void *typed_rhs = calloc(rhs_count, width);
  void *typed_solution = calloc(rhs_count, width);
  int *row_storage = calloc((size_t)mb + 1u, sizeof(*row_storage));
  int *column_storage = nnzb
      ? calloc((size_t)nnzb, sizeof(*column_storage)) : NULL;
  CHECK(typed_values && typed_rhs && typed_solution && row_storage &&
        (!nnzb || column_storage));
  for (int i = 0; i <= mb; ++i)
    write_index(row_storage, i, false, host_rows[i]);
  for (int i = 0; i < nnzb; ++i)
    write_index(column_storage, i, false, host_columns[i]);
  for (size_t i = 0; i < value_count; ++i)
    write_complex(typed_values, (int)i, fp64, host_values[i]);
  for (size_t i = 0; i < rhs_count; ++i)
    write_complex(typed_rhs, (int)i, fp64, host_rhs[i]);

  void *device_rows = upload(row_storage, (size_t)(mb + 1) * sizeof(int));
  void *device_columns = upload(column_storage, (size_t)nnzb * sizeof(int));
  void *device_values = upload(typed_values, value_count * width);
  const size_t matrix_bytes = rhs_count * width;
  void *rhs_allocation = NULL;
  void *solution_allocation = NULL;
  CUDA(cudaMalloc(&rhs_allocation, matrix_bytes + width));
  CUDA(cudaMalloc(&solution_allocation, matrix_bytes + width));
  void *device_rhs = matrix_data(rhs_allocation, width, matrix_bytes);
  void *device_solution = matrix_data(solution_allocation, width, matrix_bytes);
  CHECK((uintptr_t)device_rhs % width == 0);
  CHECK((uintptr_t)device_solution % width == 0);
  CHECK((uintptr_t)device_rhs % matrix_bytes != 0);
  CHECK((uintptr_t)device_solution % matrix_bytes != 0);
  CUDA(cudaMemcpy(device_rhs, typed_rhs, matrix_bytes, cudaMemcpyHostToDevice));

  cusparseMatDescr_t descriptor = NULL;
  SPARSE(cusparseCreateMatDescr(&descriptor));
  SPARSE(cusparseSetMatType(descriptor, CUSPARSE_MATRIX_TYPE_GENERAL));
  SPARSE(cusparseSetMatIndexBase(descriptor, CUSPARSE_INDEX_BASE_ZERO));
  SPARSE(cusparseSetMatFillMode(descriptor, CUSPARSE_FILL_MODE_LOWER));
  SPARSE(cusparseSetMatDiagType(descriptor, CUSPARSE_DIAG_TYPE_NON_UNIT));
  bsrsm2Info_t info = NULL;
  SPARSE(cusparseCreateBsrsm2Info(&info));
  int buffer_bytes = 0;
  if (fp64)
    SPARSE(cusparseZbsrsm2_bufferSize(handle, direction,
        CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE,
        mb, n, nnzb, descriptor, device_values, device_rows,
        device_columns, block_dim, info, &buffer_bytes));
  else
    SPARSE(cusparseCbsrsm2_bufferSize(handle, direction,
        CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE,
        mb, n, nnzb, descriptor, device_values, device_rows,
        device_columns, block_dim, info, &buffer_bytes));
  CHECK(buffer_bytes >= 128 && (buffer_bytes & 127) == 0);
  void *buffer = NULL;
  CUDA(cudaMalloc(&buffer, (size_t)buffer_bytes));

  void *typed_alpha = calloc(1, width);
  CHECK(typed_alpha != NULL);
  write_complex(typed_alpha, 0, fp64, alpha_value);
  void *alpha_device = NULL;
  const void *alpha = typed_alpha;
  SPARSE(cusparseSetPointerMode(handle, device_alpha
      ? CUSPARSE_POINTER_MODE_DEVICE : CUSPARSE_POINTER_MODE_HOST));
  if (device_alpha) {
    CUDA(cudaMalloc(&alpha_device, width));
    CUDA(cudaMemcpy(alpha_device, typed_alpha, width, cudaMemcpyHostToDevice));
    alpha = alpha_device;
  }
  if (fp64)
    SPARSE(cusparseZbsrsm2_analysis(handle, direction,
        CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE,
        mb, n, nnzb, descriptor, device_values, device_rows,
        device_columns, block_dim, info, CUSPARSE_SOLVE_POLICY_NO_LEVEL,
        buffer));
  else
    SPARSE(cusparseCbsrsm2_analysis(handle, direction,
        CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE,
        mb, n, nnzb, descriptor, device_values, device_rows,
        device_columns, block_dim, info, CUSPARSE_SOLVE_POLICY_NO_LEVEL,
        buffer));
  if (fp64)
    SPARSE(cusparseZbsrsm2_solve(handle, direction,
        CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE,
        mb, n, nnzb, (const cuDoubleComplex *)alpha, descriptor,
        device_values, device_rows, device_columns, block_dim, info,
        device_rhs, n, device_solution, n,
        CUSPARSE_SOLVE_POLICY_NO_LEVEL, buffer));
  else
    SPARSE(cusparseCbsrsm2_solve(handle, direction,
        CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE,
        mb, n, nnzb, (const cuComplex *)alpha, descriptor,
        device_values, device_rows, device_columns, block_dim, info,
        device_rhs, n, device_solution, n,
        CUSPARSE_SOLVE_POLICY_NO_LEVEL, buffer));

  int pivot = -999;
  int *pivot_device = NULL;
  int *pivot_pointer = &pivot;
  if (device_alpha) {
    CUDA(cudaMalloc((void **)&pivot_device, sizeof(*pivot_device)));
    pivot_pointer = pivot_device;
  }
  CHECK(cusparseXbsrsm2_zeroPivot(handle, info, pivot_pointer) ==
        CUSPARSE_STATUS_SUCCESS);
  if (device_alpha)
    CUDA(cudaMemcpy(&pivot, pivot_device, sizeof(pivot),
                    cudaMemcpyDeviceToHost));
  CHECK(pivot == -1);
  CUDA(cudaMemcpy(typed_solution, device_solution, rhs_count * width,
                  cudaMemcpyDeviceToHost));
  const double tolerance = fp64 ? 1e-10 : 4e-4;
  for (int row = 0; row < rows; ++row)
    for (int column = 0; column < n; ++column) {
      const TestComplex actual = read_complex(
          typed_solution, row * n + column, fp64);
      const TestComplex want = expected[row * n + column];
      if (!(fabs(actual.real - want.real) <= tolerance &&
            fabs(actual.imag - want.imag) <= tolerance)) {
        fprintf(stderr,
            "BSRSM2 complex result[%d,%d]=(%g,%g), expected (%g,%g)\n",
            row, column, actual.real, actual.imag, want.real, want.imag);
        exit(EXIT_FAILURE);
      }
    }

  if (pivot_device)
    CUDA(cudaFree(pivot_device));
  if (alpha_device)
    CUDA(cudaFree(alpha_device));
  free(typed_alpha);
  CUDA(cudaFree(buffer));
  SPARSE(cusparseDestroyBsrsm2Info(info));
  SPARSE(cusparseDestroyMatDescr(descriptor));
  CUDA(cudaFree(solution_allocation));
  CUDA(cudaFree(rhs_allocation));
  CUDA(cudaFree(device_values));
  CUDA(cudaFree(device_columns));
  CUDA(cudaFree(device_rows));
  free(typed_values);
  free(typed_rhs);
  free(typed_solution);
  free(row_storage);
  free(column_storage);
}

int main(void) {
  cudaStream_t stream = NULL;
  CUDA(cudaStreamCreate(&stream));
  cusparseHandle_t handle = NULL;
  SPARSE(cusparseCreate(&handle));
  SPARSE(cusparseSetStream(handle, stream));

  const int real_rows[] = {1, 2, 4};
  const int real_columns[] = {1, 1, 2};
  const double real_values_row[] = {
      0, 2, 1, 3,  1, 2, 3, 4,  2, 1, 0.5, 3
  };
  const double real_values_column[] = {
      0, 1, 2, 3,  1, 3, 2, 4,  2, 0.5, 1, 3
  };
  const double real_rhs_column[] = {
      1, 3, 2, -2,  2, -1, 0, 3,  -1, 4, 5, 1
  };
  const double real_expected[] = {
      3.0, -8.0, 11.0,
      1.0, 2.0, -1.0,
      2.5454545454545454, -1.8181818181818183, 5.454545454545454,
      -6.090909090909091, 7.636363636363637, -9.909090909090908
  };
  run_real_case(handle, false, false, CUSPARSE_DIRECTION_ROW, 1,
      CUSPARSE_OPERATION_NON_TRANSPOSE, real_rows, real_columns,
      2, 3, 3, 2, real_values_row, real_rhs_column,
      real_expected, 2.0);
  run_real_case(handle, true, true, CUSPARSE_DIRECTION_COLUMN, 1,
      CUSPARSE_OPERATION_NON_TRANSPOSE, real_rows, real_columns,
      2, 3, 3, 2, real_values_column, real_rhs_column,
      real_expected, 2.0);

  const int complex_rows[] = {0, 1, 3};
  const int complex_columns[] = {0, 0, 1};
  const TestComplex complex_values[] = {
      {0, 0}, {1, -1}, {2, 1}, {3, 0.5},
      {1, 1}, {3, 0.5}, {2, -1}, {4, -2},
      {2, -1}, {0.5, -0.25}, {1, 2}, {3, 1}
  };
  const TestComplex complex_rhs_row[] = {
      {1, 1}, {2, -1}, {3, 2}, {4, 3},
      {-1, 2}, {0.5, -1}, {2, 0}, {-3, 1}
  };
  const TestComplex complex_expected[] = {
      {-0.25, 0.625}, {-1.6875, 1.3125},
      {0.25, 0.25}, {0.5, -0.25},
      {-1.052, -0.286}, {0.225, 0.425},
      {0.161, -0.677}, {0.525, -0.675}
  };
  run_complex_case(handle, false, false, CUSPARSE_DIRECTION_COLUMN,
      complex_rows, complex_columns, 2, 2, 3, 2, complex_values,
      complex_rhs_row, complex_expected, (TestComplex){0.5, 0.25});
  run_complex_case(handle, true, true, CUSPARSE_DIRECTION_COLUMN,
      complex_rows, complex_columns, 2, 2, 3, 2, complex_values,
      complex_rhs_row, complex_expected, (TestComplex){0.5, 0.25});

  SPARSE(cusparseDestroy(handle));
  CUDA(cudaStreamDestroy(stream));
  puts("BSRSM2 GPU fixture passed");
  return 0;
}
