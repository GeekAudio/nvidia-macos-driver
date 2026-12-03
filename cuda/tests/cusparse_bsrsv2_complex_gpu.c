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

static void *upload(const void *values, size_t bytes)
{
  void *device = NULL;
  CUDA(cudaMalloc(&device, bytes));
  CUDA(cudaMemcpy(device, values, bytes, cudaMemcpyHostToDevice));
  return device;
}

typedef struct {
  double real;
  double imag;
} TestComplex;

static void write_complex(void *data, int index, bool fp64, TestComplex value)
{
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

static TestComplex read_complex(const void *data, int index, bool fp64)
{
  if (fp64) {
    const cuDoubleComplex *typed = data;
    return (TestComplex){typed[index].x, typed[index].y};
  }
  const cuComplex *typed = data;
  return (TestComplex){typed[index].x, typed[index].y};
}

static cusparseStatus_t complex_buffer_size(
    bool fp64, cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t descr, void *values, const int *rows,
    const int *columns, int block_dim, bsrsv2Info_t info, size_t *bytes)
{
  if (fp64)
    return cusparseZbsrsv2_bufferSizeExt(handle, direction, operation, mb,
        nnzb, descr, (cuDoubleComplex *)values, rows, columns, block_dim,
        info, bytes);
  int size = 0;
  const cusparseStatus_t status = cusparseCbsrsv2_bufferSize(handle, direction,
      operation, mb, nnzb, descr, (cuComplex *)values, rows, columns,
      block_dim, info, &size);
  if (status == CUSPARSE_STATUS_SUCCESS)
    *bytes = (size_t)size;
  return status;
}

static cusparseStatus_t complex_analysis(
    bool fp64, cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t descr, const void *values, const int *rows,
    const int *columns, int block_dim, bsrsv2Info_t info,
    cusparseSolvePolicy_t policy, void *buffer)
{
  return fp64
      ? cusparseZbsrsv2_analysis(handle, direction, operation, mb, nnzb,
            descr, (const cuDoubleComplex *)values, rows, columns, block_dim,
            info, policy, buffer)
      : cusparseCbsrsv2_analysis(handle, direction, operation, mb, nnzb,
            descr, (const cuComplex *)values, rows, columns, block_dim, info,
            policy, buffer);
}

static cusparseStatus_t complex_solve(
    bool fp64, cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb, const void *alpha,
    const cusparseMatDescr_t descr, const void *values, const int *rows,
    const int *columns, int block_dim, bsrsv2Info_t info, const void *rhs,
    void *solution, cusparseSolvePolicy_t policy, void *buffer)
{
  return fp64
      ? cusparseZbsrsv2_solve(handle, direction, operation, mb, nnzb,
            (const cuDoubleComplex *)alpha, descr,
            (const cuDoubleComplex *)values, rows, columns, block_dim, info,
            (const cuDoubleComplex *)rhs, (cuDoubleComplex *)solution,
            policy, buffer)
      : cusparseCbsrsv2_solve(handle, direction, operation, mb, nnzb,
            (const cuComplex *)alpha, descr, (const cuComplex *)values, rows,
            columns, block_dim, info, (const cuComplex *)rhs,
            (cuComplex *)solution, policy, buffer);
}

static void run_case(
    cusparseHandle_t handle, cudaStream_t stream, const char *name,
    bool fp64, bool device_pointer_mode, int mb, int nnzb, int block_dim,
    int base, cusparseFillMode_t fill_mode, cusparseOperation_t operation,
    const int *host_rows, const int *host_columns,
    const TestComplex *host_values, const TestComplex *host_rhs,
    TestComplex alpha_value, const TestComplex *expected_solution,
    int expected_pivot)
{
  const int vector_count = mb * block_dim;
  const size_t width = fp64 ? sizeof(cuDoubleComplex) : sizeof(cuComplex);
  const size_t value_count = (size_t)nnzb * block_dim * block_dim;
  void *typed_values = value_count ? calloc(value_count, width) : NULL;
  void *typed_rhs = calloc((size_t)vector_count, width);
  void *typed_solution = calloc((size_t)vector_count, width);
  CHECK((!value_count || typed_values) && typed_rhs && typed_solution);
  for (size_t i = 0; i < value_count; ++i)
    write_complex(typed_values, (int)i, fp64, host_values[i]);
  for (int i = 0; i < vector_count; ++i)
    write_complex(typed_rhs, i, fp64, host_rhs[i]);

  void *device_rows = upload(host_rows, (size_t)(mb + 1) * sizeof(int));
  void *device_columns = nnzb
      ? upload(host_columns, (size_t)nnzb * sizeof(int)) : NULL;
  void *device_values = value_count
      ? upload(typed_values, value_count * width) : NULL;
  void *device_rhs = upload(typed_rhs, (size_t)vector_count * width);
  void *device_solution = NULL;
  CUDA(cudaMalloc(&device_solution, (size_t)vector_count * width));
  CUDA(cudaMemset(device_solution, 0xA5, (size_t)vector_count * width));

  cusparseMatDescr_t descriptor = NULL;
  SPARSE(cusparseCreateMatDescr(&descriptor));
  SPARSE(cusparseSetMatType(descriptor, CUSPARSE_MATRIX_TYPE_GENERAL));
  SPARSE(cusparseSetMatIndexBase(descriptor, base
      ? CUSPARSE_INDEX_BASE_ONE : CUSPARSE_INDEX_BASE_ZERO));
  SPARSE(cusparseSetMatFillMode(descriptor, fill_mode));
  SPARSE(cusparseSetMatDiagType(descriptor, CUSPARSE_DIAG_TYPE_NON_UNIT));

  bsrsv2Info_t info = NULL;
  SPARSE(cusparseCreateBsrsv2Info(&info));
  size_t buffer_size = 0;
  SPARSE(complex_buffer_size(fp64, handle, CUSPARSE_DIRECTION_ROW, operation,
      mb, nnzb, descriptor, device_values, device_rows, device_columns,
      block_dim, info, &buffer_size));
  CHECK(buffer_size >= 128 && (buffer_size & 127u) == 0);
  void *buffer = NULL;
  CUDA(cudaMalloc(&buffer, buffer_size));

  SPARSE(cusparseSetPointerMode(handle, device_pointer_mode
      ? CUSPARSE_POINTER_MODE_DEVICE : CUSPARSE_POINTER_MODE_HOST));
  void *typed_alpha = calloc(1, width);
  CHECK(typed_alpha != NULL);
  write_complex(typed_alpha, 0, fp64, alpha_value);
  void *device_alpha = NULL;
  const void *alpha = typed_alpha;
  if (device_pointer_mode) {
    CUDA(cudaMalloc(&device_alpha, width));
    CUDA(cudaMemcpy(device_alpha, typed_alpha, width,
                    cudaMemcpyHostToDevice));
    alpha = device_alpha;
  }

  SPARSE(complex_analysis(fp64, handle, CUSPARSE_DIRECTION_ROW, operation,
      mb, nnzb, descriptor, device_values, device_rows, device_columns,
      block_dim, info, CUSPARSE_SOLVE_POLICY_NO_LEVEL, buffer));
  SPARSE(complex_solve(fp64, handle, CUSPARSE_DIRECTION_ROW, operation,
      mb, nnzb, alpha, descriptor, device_values, device_rows,
      device_columns, block_dim, info, device_rhs, device_solution,
      CUSPARSE_SOLVE_POLICY_NO_LEVEL, buffer));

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
  CUDA(cudaMemcpy(typed_solution, device_solution,
      (size_t)vector_count * width, cudaMemcpyDeviceToHost));
  const double tolerance = fp64 ? 1e-10 : 4e-4;
  for (int i = 0; i < vector_count; ++i) {
    const TestComplex actual = read_complex(typed_solution, i, fp64);
    if (fabs(actual.real - expected_solution[i].real) > tolerance ||
        fabs(actual.imag - expected_solution[i].imag) > tolerance) {
      fprintf(stderr, "%s[%d]=(%g,%g), expected (%g,%g)\n", name, i,
          actual.real, actual.imag,
          expected_solution[i].real, expected_solution[i].imag);
      exit(EXIT_FAILURE);
    }
  }

  free(typed_values);
  free(typed_rhs);
  free(typed_solution);
  free(typed_alpha);
  if (pivot_device)
    CUDA(cudaFree(pivot_device));
  if (device_alpha)
    CUDA(cudaFree(device_alpha));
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

  const int lower_rows[] = {1, 2, 4};
  const int lower_columns[] = {1, 1, 2};
  const TestComplex lower_values[] = {
      {0, 0}, {2, 1}, {1, -1}, {3, 0.5},
      {1, 1}, {2, -1}, {3, 0.5}, {4, -2},
      {2, -1}, {1, 2}, {0.5, -0.25}, {3, 1}
  };
  const TestComplex lower_rhs[] = {
      {-2.5, 0}, {-0.25, 2}, {-2.5, 7.5}, {4, 14.875}
  };
  const TestComplex lower_expected[] = {
      {2.25, 2}, {-1, 1.125}, {0.125, -1.5}, {3, 0.25}
  };
  run_case(handle, stream, "C32 lower non-transpose base-one", false, true,
      2, 3, 2, 1, CUSPARSE_FILL_MODE_LOWER,
      CUSPARSE_OPERATION_NON_TRANSPOSE, lower_rows, lower_columns,
      lower_values, lower_rhs, (TestComplex){1.25, -0.5},
      lower_expected, -1);

  const int upper_rows[] = {0, 2, 3};
  const int upper_columns[] = {0, 1, 1};
  const TestComplex upper_values[] = {
      {0, 0}, {2, 1}, {1, -1}, {3, 0.5},
      {0.5, 1}, {1, -2}, {2, 0.25}, {-1, 1.5},
      {2, -1}, {1, 2}, {0.5, -0.25}, {3, 1}
  };
  const TestComplex upper_rhs[] = {
      {-1.5, -0.5}, {1.25, 5}, {3.375, 0.75}, {4.25, 4}
  };
  const TestComplex upper_expected[] = {
      {-3, -0.375}, {0.1875, -1.5}, {0.75, 1.3125}, {-2.625, 1.5}
  };
  run_case(handle, stream, "Z64 upper conjugate-transpose base-zero", true,
      false, 2, 3, 2, 0, CUSPARSE_FILL_MODE_UPPER,
      CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE, upper_rows, upper_columns,
      upper_values, upper_rhs, (TestComplex){-0.75, 1.125},
      upper_expected, -1);

  const int singular_rows[] = {1, 2};
  const int singular_columns[] = {1};
  const TestComplex singular_values[] = {
      {1, 1}, {2, 0}, {2, 2}, {4, 0}
  };
  const TestComplex singular_rhs[] = {{1, 2}, {3, -1}};
  const TestComplex singular_expected[] = {{0, 0}, {0, 0}};
  run_case(handle, stream, "Z64 complex numerical pivot", true, false,
      1, 1, 2, 1, CUSPARSE_FILL_MODE_LOWER,
      CUSPARSE_OPERATION_NON_TRANSPOSE, singular_rows, singular_columns,
      singular_values, singular_rhs, (TestComplex){1, 0},
      singular_expected, 2);

  SPARSE(cusparseDestroy(handle));
  CUDA(cudaStreamDestroy(stream));
  puts("cuSPARSE BSRsv2 C/Z complex dense-block GPU fixture: PASS");
  return 0;
}
